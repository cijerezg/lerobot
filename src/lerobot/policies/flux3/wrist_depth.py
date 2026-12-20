"""Near-field wrist depth conditioning aligned 1-to-1 with FLUX 3 wrist RGB patches via 4D RoPE.

Supports two modes (``config.wrist_depth_mode``):

1. ``"rope_stem"`` (multi-snapshot RoPE-native 3D pointmap stem, e.g. ``[-2, -1, 0]`` s):
   Raw wrist depth ``(B, T_d, H, W)`` (uint16, 0.1 mm/level, 0 = hole, 480x640 D405)
     -> back-project at native ``(H, W)`` rays + rigid ``cam -> tool`` extrinsics (Option 1: local tool frame at snapshot t)
     -> signed-log fingertip compression around ``(0, 0, 0)`` (``log_scale_m = 2 cm``) + near-field validity mask ``[x_log, y_log, z_log, valid]``
     -> nearest-neighbor sample onto ``(coarse_h * 32, coarse_w * 32)`` (416x416, zero cross-edge flying pixels, exact RGB ray match)
     -> strictly local non-overlapping ``padding=0`` sub-patchify (32x32 -> 2x2 quadrants of 16x16 px)
     -> RoPE Block 1: 4D RoPE self-attention over ``(T_d * 26 * 26)`` sub-patches at fractional RGB coords ``(t, h +- 0.25, w +- 0.25, l=1)``
     -> 2x2 quadrant fold onto exact integer Wrist RGB grid ``(t, h, w=13..25, l=1)``
     -> RoPE Block 2: 4D RoPE self-attention over ``(T_d * 13 * 13)`` tokens + ``Linear(coarse_dim, hidden_size)`` (gain=0.1) + ``t=0`` AdaLN modulation.

2. ``"legacy"`` (single-frame 52x52 binned MLP ``WristDepthHead``, retained for backward compatibility).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING

from einops import rearrange
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from .f3.positional import times_to_ids
from .f3.transformer import Attention, QKNorm, RMSNorm, SiLUActivation, apply_rope

if TYPE_CHECKING:
    from .configuration_flux3 import Flux3Config

# Batch dictionary keys consumed by Flux3Policy._depth_conditioning.
WRIST_DEPTH_GRID = "observation.wrist_depth_grid"  # legacy pre-binned (B, fine_h, fine_w, 4)
WRIST_DEPTH_FRAMES = "observation.wrist_depth_frames"  # pre-sampled (B, T_d, px_h, px_w) uint16/int32/float32

WRIST_DEPTH_MODES = ("legacy", "rope_stem")
PATCH_PIXELS: int = 32  # VideoVAE spatial downsample factor (1 RGB latent token = 32x32 canvas pixels)
ROPE_STEM_PATCH_DIM: int = 4 * PATCH_PIXELS * PATCH_PIXELS  # 4096 floats per (t, h, w) patch token

# Factory D405 640x480 z16 intrinsics and B601 wrist-camera -> gripper-tip rigid transform
# (tool = R @ cam + T, metres; +z = along fingers, +x = jaw-to-jaw, origin = fingertip midpoint).
DEFAULT_D405_INTRINSICS: tuple[float, float, float, float] = (394.9832, 394.9832, 322.5604, 238.6966)
DEFAULT_D405_HW: tuple[int, int] = (480, 640)
DEFAULT_CAM_TO_TOOL_R: tuple[tuple[float, float, float], ...] = (
    (-0.9976, 0.0042, -0.0698),
    (0.0177, -0.9506, -0.3099),
    (-0.0677, -0.3104, 0.9482),
)
DEFAULT_CAM_TO_TOOL_T: tuple[float, float, float] = (0.0081, 0.0504, -0.054)

DEPTH_UNITS_M: float = 1e-4  # D405 Z16 raw uint16 -> metres
DEFAULT_LOG_SCALE_M: float = 0.02  # 2 cm characteristic scale around fingertips
CENTROID_SCALE_M: float = 0.10  # 100 mm = 1.0
RELIEF_SCALE_M: float = 0.01  # 10 mm = 1.0 (a 4 mm nut height step -> 0.4)
RELIEF_CLIP: float = 5.0
FOURIER_NUM_WAVELENGTHS: int = 8
FOURIER_LAMBDA_MAX_MM: float = 250.0
FOURIER_LAMBDA_MIN_MM: float = 5.0

_RAY_CACHE: dict[tuple, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
_PIXEL_RAY_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}


def wrist_depth_feature_dim(
    subgrid: int = 4,
    num_wavelengths: int = FOURIER_NUM_WAVELENGTHS,
    *,
    mode: str = "legacy",
) -> int:
    """Per-token input width: 116 for legacy (subgrid=4), or 4096 (4x32x32) for ``rope_stem``."""
    if mode == "rope_stem":
        return ROPE_STEM_PATCH_DIM
    return 4 + 6 * num_wavelengths + 4 * (subgrid * subgrid)


def wrist_camera_grid(config: Flux3Config) -> tuple[int, int, int]:
    """Return ``(coarse_h, coarse_w, w_offset)`` of ``wrist_depth_camera`` on the snapshot latent canvas."""
    cameras = list(config.camera_order)
    if config.wrist_depth_camera not in cameras:
        raise ValueError(
            f"wrist_depth_camera {config.wrist_depth_camera!r} not in camera_order {cameras}"
        )
    cam_idx = cameras.index(config.wrist_depth_camera)
    lat_h, lat_w = config.latent_hw
    if config.camera_layout == "single":
        return lat_h, lat_w, 0
    if config.camera_layout == "side_by_side":
        n_cams = len(cameras)
        if lat_w % n_cams != 0:
            raise ValueError(
                f"use_wrist_depth requires latent width {lat_w} divisible by camera count {n_cams}"
            )
        w_cam = lat_w // n_cams
        return lat_h, w_cam, cam_idx * w_cam
    raise ValueError(
        f"use_wrist_depth supports 'single' or 'side_by_side' camera_layout, got {config.camera_layout!r}"
    )


def wrist_depth_observation_key(config: Flux3Config) -> str:
    """Canonical runtime/probe observation key for raw wrist depth (e.g. ``observation.depth.wrist``)."""
    role = config.wrist_depth_camera.rsplit(".", 1)[-1]
    return f"observation.depth.{role}"


def _cached_pixel_rays(
    px_h: int,
    px_w: int,
    src_h: int,
    src_w: int,
    intrinsics,
    cam_to_tool_r,
    cam_to_tool_t,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Native ``(src_h, src_w)`` D405 rays sampled by nearest-neighbor onto ``(px_h, px_w)`` and rotated to tool frame."""
    intr_t = tuple(float(x) for x in intrinsics)
    rot_t = tuple(tuple(float(x) for x in row) for row in cam_to_tool_r)
    trans_t = tuple(float(x) for x in cam_to_tool_t)
    key = (px_h, px_w, src_h, src_w, intr_t, rot_t, trans_t, device)
    hit = _PIXEL_RAY_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_PIXEL_RAY_CACHE) > 16:
        _PIXEL_RAY_CACHE.clear()
    fx, fy, cx, cy = intr_t
    # Exact integer source coordinates used by F.interpolate(..., mode="nearest")
    v_src = ((torch.arange(px_h, device=device, dtype=torch.int64) * src_h) // px_h).float()
    u_src = ((torch.arange(px_w, device=device, dtype=torch.int64) * src_w) // px_w).float()
    vv, uu = torch.meshgrid(v_src, u_src, indexing="ij")
    rays = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)], dim=-1)
    rot = torch.tensor(rot_t, device=device, dtype=torch.float32)
    trans = torch.tensor(trans_t, device=device, dtype=torch.float32)
    ray_rot = (rays @ rot.T).contiguous()  # (px_h, px_w, 3)
    _PIXEL_RAY_CACHE[key] = (ray_rot, trans)
    return _PIXEL_RAY_CACHE[key]


def wrist_depth_pointmap_tokens(
    depth: Tensor,
    *,
    coarse_hw: tuple[int, int] = (13, 13),
    n_depth_steps: int = 1,
    z_min_m: float = 0.04,
    z_max_m: float = 0.25,
    log_scale_m: float = DEFAULT_LOG_SCALE_M,
    intrinsics: tuple[float, float, float, float] = DEFAULT_D405_INTRINSICS,
    cam_to_tool_r: tuple[tuple[float, float, float], ...] = DEFAULT_CAM_TO_TOOL_R,
    cam_to_tool_t: tuple[float, float, float] = DEFAULT_CAM_TO_TOOL_T,
    depth_units_m: float = DEPTH_UNITS_M,
    orig_hw: tuple[int, int] | None = None,
) -> Tensor:
    """Convert raw wrist depth ``(B, [T_d,] H, W)`` into patch-aligned ``(B, T_d * ch * cw, 4 * 32 * 32)`` tokens.

    Each ``32x32`` patch holds ``[x_log, y_log, z_log, valid]`` in the snapshot's own calibrated fingertip frame,
    sampled via nearest-neighbor so depth discontinuities never blend into flying pixels.
    """
    if depth.ndim == 2:
        depth = depth.unsqueeze(0).unsqueeze(0)
    elif depth.ndim == 3:
        depth = depth.unsqueeze(1)
    elif depth.ndim != 4:
        raise ValueError(f"Expected depth (H, W), (B, H, W), or (B, T, H, W), got {tuple(depth.shape)}")

    if depth.shape[1] == 1 and n_depth_steps > 1:
        depth = depth.expand(-1, n_depth_steps, -1, -1)
    if depth.shape[1] != n_depth_steps:
        raise ValueError(
            f"Expected {n_depth_steps} wrist depth snapshot(s) along dim 1, got {tuple(depth.shape)}"
        )

    b, t_d, h, w = depth.shape
    ch, cw = coarse_hw
    px_h, px_w = ch * PATCH_PIXELS, cw * PATCH_PIXELS
    device = depth.device

    if (h, w) == (px_h, px_w):
        src_h, src_w = orig_hw if orig_hw is not None else DEFAULT_D405_HW
        depth_px = depth.to(torch.float32)
    else:
        src_h, src_w = orig_hw if orig_hw is not None else (h, w)
        depth_px = F.interpolate(
            depth.reshape(b * t_d, 1, h, w).to(torch.float32),
            size=(px_h, px_w),
            mode="nearest",
        ).reshape(b, t_d, px_h, px_w)

    ray_rot, trans = _cached_pixel_rays(
        px_h, px_w, src_h, src_w, intrinsics, cam_to_tool_r, cam_to_tool_t, device
    )
    metres = depth_px * float(depth_units_m)
    valid = (metres >= z_min_m) & (metres <= z_max_m)
    vf = valid.to(torch.float32)
    pts = metres.unsqueeze(-1) * ray_rot[None, None] + trans[None, None, None, None]

    denom = math.log(1.0 + float(z_max_m) / float(log_scale_m))
    pts_log = (pts.sign() * torch.log1p(pts.abs() / float(log_scale_m)) / denom).clamp(-1.0, 1.0)
    pts_log = pts_log * vf.unsqueeze(-1)
    feat = torch.cat([pts_log, vf.unsqueeze(-1)], dim=-1)  # (B, T_d, px_h, px_w, 4)

    # Pack each (32x32x4) spatial cell strictly into its own (t, h, w) token row (row-major: t outer, h, w inner).
    return (
        feat.view(b, t_d, ch, PATCH_PIXELS, cw, PATCH_PIXELS, 4)
        .permute(0, 1, 2, 4, 6, 3, 5)
        .reshape(b, t_d * ch * cw, ROPE_STEM_PATCH_DIM)
    )


def _cached_geometry(
    height: int,
    width: int,
    fine_h: int,
    fine_w: int,
    intrinsics,
    cam_to_tool_r,
    cam_to_tool_t,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    intr_t = tuple(float(x) for x in intrinsics)
    rot_t = tuple(tuple(float(x) for x in row) for row in cam_to_tool_r)
    trans_t = tuple(float(x) for x in cam_to_tool_t)
    key = (height, width, fine_h, fine_w, intr_t, rot_t, trans_t, device)
    hit = _RAY_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_RAY_CACHE) > 16:
        _RAY_CACHE.clear()
    fx, fy, cx, cy = intr_t
    v, u = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.int64),
        torch.arange(width, device=device, dtype=torch.int64),
        indexing="ij",
    )
    rays = torch.stack(
        [(u.float() - cx) / fx, (v.float() - cy) / fy, torch.ones_like(u, dtype=torch.float32)],
        dim=-1,
    ).reshape(-1, 3)
    rot = torch.tensor(rot_t, device=device, dtype=torch.float32)
    trans = torch.tensor(trans_t, device=device, dtype=torch.float32)
    ray_rot = rays @ rot.T  # (H*W, 3): (rays * z) @ R^T = z * (rays @ R^T)
    cell = (((v * fine_h) // height) * fine_w + ((u * fine_w) // width)).reshape(-1)
    counts = torch.bincount(cell, minlength=fine_h * fine_w).to(torch.float32).clamp(min=1.0)
    inv_pixels = 1.0 / counts
    _RAY_CACHE[key] = (ray_rot, trans, cell, inv_pixels)
    return _RAY_CACHE[key]


def fine_tool_grid(
    depth: Tensor,
    *,
    coarse_hw: tuple[int, int] = (13, 13),
    subgrid: int = 4,
    z_min_m: float = 0.04,
    z_max_m: float = 0.25,
    intrinsics: tuple[float, float, float, float] = DEFAULT_D405_INTRINSICS,
    cam_to_tool_r: tuple[tuple[float, float, float], ...] = DEFAULT_CAM_TO_TOOL_R,
    cam_to_tool_t: tuple[float, float, float] = DEFAULT_CAM_TO_TOOL_T,
    depth_units_m: float = DEPTH_UNITS_M,
) -> Tensor:
    """Back-project raw wrist depth into ``(B, coarse_h * subgrid, coarse_w * subgrid, 4)`` tool-frame bins."""
    if depth.ndim == 2:
        depth = depth.unsqueeze(0)
    elif depth.ndim == 4:
        if depth.shape[1] != 1:
            raise ValueError(f"Expected single-channel depth (B, 1, H, W), got {tuple(depth.shape)}")
        depth = depth.squeeze(1)
    if depth.ndim != 3:
        raise ValueError(f"Expected depth (H, W), (B, H, W), or (B, 1, H, W), got {tuple(depth.shape)}")

    b, h, w = depth.shape
    fine_h, fine_w = coarse_hw[0] * subgrid, coarse_hw[1] * subgrid
    n_bins = fine_h * fine_w
    device = depth.device
    ray_rot, trans, cell, inv_pixels = _cached_geometry(
        h, w, fine_h, fine_w, intrinsics, cam_to_tool_r, cam_to_tool_t, device
    )

    metres = depth.reshape(b, -1).to(torch.float32) * float(depth_units_m)
    valid = (metres >= z_min_m) & (metres <= z_max_m)
    vf = valid.to(torch.float32)
    pts = (metres[..., None] * ray_rot[None, :, :] + trans[None, None, :]) * vf[..., None]

    total = torch.zeros((b, n_bins, 3), device=device, dtype=torch.float32).index_add_(1, cell, pts)
    count = torch.zeros((b, n_bins), device=device, dtype=torch.float32).index_add_(1, cell, vf)
    mean_xyz = total / count.clamp(min=1.0)[..., None]
    valid_frac = count * inv_pixels[None, :]
    return torch.cat([mean_xyz, valid_frac[..., None]], dim=-1).view(b, fine_h, fine_w, 4)


def fourier_encode_mm(
    coords_mm: Tensor,
    *,
    lambda_max_mm: float = FOURIER_LAMBDA_MAX_MM,
    lambda_min_mm: float = FOURIER_LAMBDA_MIN_MM,
    num_wavelengths: int = FOURIER_NUM_WAVELENGTHS,
) -> Tensor:
    """Geometric sin/cos ladder over metric positions: ``(..., 3) -> (..., 6 * num_wavelengths)``."""
    device = coords_mm.device
    ratio = lambda_min_mm / lambda_max_mm
    steps = torch.arange(num_wavelengths, device=device, dtype=torch.float32) / max(num_wavelengths - 1, 1)
    wavelengths = lambda_max_mm * (ratio**steps)
    angles = (2.0 * torch.pi) * coords_mm.to(torch.float32).unsqueeze(-1) / wavelengths
    return torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)


def fold_wrist_depth_tokens(
    grid: Tensor,
    *,
    coarse_hw: tuple[int, int] = (13, 13),
    subgrid: int = 4,
    num_wavelengths: int = FOURIER_NUM_WAVELENGTHS,
) -> Tensor:
    """Fold ``(B, coarse_h * sub, coarse_w * sub, 4)`` into ``(B, coarse_h * coarse_w, D_in)`` wrist tokens."""
    ch, cw = coarse_hw
    expected_hw = (ch * subgrid, cw * subgrid)
    if grid.ndim != 4 or tuple(grid.shape[1:3]) != expected_hw or grid.shape[-1] != 4:
        raise ValueError(f"Expected wrist depth grid (B, {expected_hw[0]}, {expected_hw[1]}, 4), got {tuple(grid.shape)}")

    b = grid.shape[0]
    n_tokens = ch * cw
    k_sub = subgrid * subgrid
    cells = (
        grid.to(torch.float32)
        .view(b, ch, subgrid, cw, subgrid, 4)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(b, n_tokens, k_sub, 4)
    )
    sub_xyz = cells[..., :3]
    sub_w = cells[..., 3].clamp(0.0, 1.0)

    w_sum = sub_w.sum(dim=-1)
    cell_valid = w_sum / float(k_sub)
    has_valid = w_sum > 0.0
    valid_mask = has_valid.to(torch.float32).unsqueeze(-1)

    centroid = (sub_xyz * sub_w.unsqueeze(-1)).sum(dim=-2) / w_sum.clamp(min=1e-6).unsqueeze(-1)
    centroid = centroid * valid_mask

    pe = fourier_encode_mm(centroid * 1000.0, num_wavelengths=num_wavelengths) * valid_mask
    g = torch.cat([centroid / CENTROID_SCALE_M, cell_valid.unsqueeze(-1), pe], dim=-1)

    sub_ok = (sub_w > 0.0).to(torch.float32).unsqueeze(-1)
    delta = ((sub_xyz - centroid.unsqueeze(-2)) / RELIEF_SCALE_M).clamp(-RELIEF_CLIP, RELIEF_CLIP) * sub_ok
    f = torch.cat([delta, sub_w.unsqueeze(-1)], dim=-1).reshape(b, n_tokens, k_sub * 4)
    return torch.cat([g, f], dim=-1)


def wrist_depth_ids(
    config: Flux3Config,
    batch_size: int,
    device: torch.device,
    *,
    offsets_frames: Sequence[int] | None = None,
) -> Tensor:
    """4D RoPE position IDs ``(B, T_d * ch * cw, 4)`` at ``(t, h=0..H-1, w=w_off..w_off+W-1, l=1)``."""
    ch, cw, w_offset = wrist_camera_grid(config)
    offs = list(config.wrist_depth_offsets if offsets_frames is None else offsets_frames)
    times_s = torch.tensor(offs, device=device, dtype=torch.float32) / float(config.fps)
    t_coords = times_to_ids(times_s).to(device=device, dtype=torch.int64)
    h_coords = torch.arange(ch, device=device, dtype=torch.int64)
    w_coords = torch.arange(w_offset, w_offset + cw, device=device, dtype=torch.int64)
    l_coords = torch.ones(1, device=device, dtype=torch.int64)
    ids_1 = torch.cartesian_prod(t_coords, h_coords, w_coords, l_coords)  # row-major (t outer, h, w inner)
    return ids_1.unsqueeze(0).expand(batch_size, -1, -1).contiguous()


class _DepthRoPEBlock(nn.Module):
    """Pre-norm self-attention + SwiGLU block operating directly in FLUX 3's 4D RoPE space."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 3.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"Depth RoPE block dim {dim} must be divisible by num_heads {num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        mlp_hidden = int(dim * mlp_ratio)

        self.pre_norm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.norm = QKNorm(head_dim)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.mlp_in = nn.Linear(dim, 2 * mlp_hidden, bias=False)
        self.mlp_act = SiLUActivation()
        self.mlp_out = nn.Linear(mlp_hidden, dim, bias=False)
        self.attention = Attention()
        self.attn_mode = "torch"

    def forward(self, x: Tensor, pe: Tensor) -> Tensor:
        x_norm = self.pre_norm(x)
        q = rearrange(self.q_proj(x_norm), "B L (H D) -> B H L D", H=self.num_heads)
        k = rearrange(self.k_proj(x_norm), "B L (H D) -> B H L D", H=self.num_heads)
        v = rearrange(self.v_proj(x_norm), "B L (H D) -> B H L D", H=self.num_heads)
        q, k = self.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        attn = self.attention(q, k, v, self.attn_mode)
        mlp = self.mlp_out(self.mlp_act(self.mlp_in(x_norm)))
        return x + self.attn_out(attn) + mlp


class WristDepthRoPEStem(nn.Module):
    """2-block spatio-temporal 4D RoPE depth stem locked to FLUX 3's Wrist RGB coordinate grid."""

    is_rope_stem: bool = True

    def __init__(
        self,
        in_dim: int,
        hidden_size: int,
        num_heads: int = 24,
        seed: int = 0,
    ):
        super().__init__()
        if in_dim != ROPE_STEM_PATCH_DIM:
            raise ValueError(f"WristDepthRoPEStem expects in_dim={ROPE_STEM_PATCH_DIM}, got {in_dim}")
        pe_dim = hidden_size // num_heads
        sub_heads = min(4, num_heads)
        coarse_heads = min(8, num_heads)
        sub_dim = sub_heads * pe_dim
        coarse_dim = coarse_heads * pe_dim

        self.in_dim = in_dim
        self.hidden_size = hidden_size
        self.pe_dim = pe_dim
        self.sub_heads = sub_heads
        self.coarse_heads = coarse_heads
        self.sub_dim = sub_dim
        self.coarse_dim = coarse_dim

        # Strictly local non-overlapping patchify inside each 32x32 RGB cell -> 2x2 sub-patches (16x16 px each).
        self.conv1 = nn.Conv2d(4, 64, kernel_size=4, stride=4, padding=0, bias=True)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv2d(64, sub_dim, kernel_size=4, stride=4, padding=0, bias=True)

        self.block1 = _DepthRoPEBlock(sub_dim, sub_heads, mlp_ratio=2.0)
        self.merge_norm = RMSNorm(4 * sub_dim)
        self.merge_proj = nn.Linear(4 * sub_dim, coarse_dim, bias=False)
        self.block2 = _DepthRoPEBlock(coarse_dim, coarse_heads, mlp_ratio=3.0)

        self.out_norm = RMSNorm(coarse_dim)
        self.out_layer = nn.Linear(coarse_dim, hidden_size, bias=True)
        self.mod = nn.Parameter(torch.zeros(3, hidden_size))
        self.reset_parameters(seed=seed)

    def reset_parameters(self, seed: int = 0) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for name, module in self.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    w = torch.empty_like(module.weight, device="cpu", dtype=torch.float32)
                    gain = 0.1 if name == "out_layer" else 1.0
                    nn.init.xavier_uniform_(w, gain=gain, generator=gen)
                    module.weight.copy_(w.to(device=module.weight.device, dtype=module.weight.dtype))
                    if module.bias is not None:
                        if name == "conv2":
                            # Non-zero base sub-patch embedding (~RMS 0.05, matching valid sub-patch activations)
                            # so empty 16x16 depth sub-patches and wrist_depth_dropout samples never hit the
                            # 0-vector singularity across the stem's 4 chained RMSNorms + QKNorms + DiT LayerNorm.
                            b = torch.randn(module.bias.shape, generator=gen, device="cpu", dtype=torch.float32) * 0.05
                            module.bias.copy_(b.to(device=module.bias.device, dtype=module.bias.dtype))
                        else:
                            module.bias.zero_()
                elif isinstance(module, RMSNorm):
                    module.scale.fill_(1.0)
            self.mod.zero_()
            self.mod[2].fill_(1.0)

    @staticmethod
    def _subpatch_ids(coarse_ids: Tensor, ch: int, cw: int) -> Tensor:
        """Expand ``(B, T_d * ch * cw, 4)`` parent RGB IDs into ``(B, T_d * 2*ch * 2*cw, 4)`` quadrant-center IDs."""
        b, n_tok, _ = coarse_ids.shape
        t_d = n_tok // (ch * cw)
        grid = coarse_ids.to(torch.float32).view(b, t_d, ch, cw, 4)
        # 2x2 sub-quadrants (dr in {0, 1}, dc in {0, 1}) sit at (h - 0.25 + 0.5*dr, w - 0.25 + 0.5*dc)
        sub = grid[:, :, :, None, :, None, :].expand(b, t_d, ch, 2, cw, 2, 4).clone()
        dr = torch.tensor([-0.25, 0.25], device=coarse_ids.device, dtype=torch.float32).view(1, 1, 1, 2, 1, 1)
        dc = torch.tensor([-0.25, 0.25], device=coarse_ids.device, dtype=torch.float32).view(1, 1, 1, 1, 1, 2)
        sub[..., 1] = sub[..., 1] + dr
        sub[..., 2] = sub[..., 2] + dc
        return sub.reshape(b, t_d * 2 * ch * 2 * cw, 4)

    def forward(
        self,
        x: Tensor,
        ids: Tensor | None = None,
        pe_embedder: nn.Module | None = None,
        *,
        pe_coarse: Tensor | None = None,
        run_block=None,
    ) -> Tensor:
        if ids is None or pe_embedder is None:
            raise ValueError("WristDepthRoPEStem.forward requires 4D RoPE ids and pe_embedder")
        b, n_tok, d = x.shape
        if d != ROPE_STEM_PATCH_DIM:
            raise ValueError(f"Expected packed patch dim {ROPE_STEM_PATCH_DIM}, got {d}")

        ch = int(ids[0, :, 1].max().item() - ids[0, :, 1].min().item()) + 1
        cw = int(ids[0, :, 2].max().item() - ids[0, :, 2].min().item()) + 1
        if n_tok % (ch * cw) != 0:
            raise ValueError(f"Depth token count {n_tok} is not a multiple of camera grid {ch}x{cw}")
        t_d = n_tok // (ch * cw)
        call_block = run_block if run_block is not None else (lambda blk, *a: blk(*a))

        patches = x.reshape(b * n_tok, 4, PATCH_PIXELS, PATCH_PIXELS)
        sub_feat = self.conv2(self.act1(self.conv1(patches)))  # (B * T_d * ch * cw, sub_dim, 2, 2)
        x_sub = (
            sub_feat.view(b, t_d, ch, cw, self.sub_dim, 2, 2)
            .permute(0, 1, 2, 5, 3, 6, 4)
            .reshape(b, t_d * 2 * ch * 2 * cw, self.sub_dim)
        )

        pe_sub = pe_embedder(self._subpatch_ids(ids, ch, cw))
        x_sub = call_block(self.block1, x_sub, pe_sub)

        x_quad = (
            x_sub.view(b, t_d, ch, 2, cw, 2, self.sub_dim)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .reshape(b, n_tok, 4 * self.sub_dim)
        )
        x_coarse = self.merge_proj(self.merge_norm(x_quad))

        if pe_coarse is None:
            pe_coarse = pe_embedder(ids)
        x_coarse = call_block(self.block2, x_coarse, pe_coarse)
        return self.out_layer(self.out_norm(x_coarse))


class WristDepthHead(nn.Module):
    """Legacy projection + t=0 joint-block AdaLN modulation for near-field wrist depth tokens."""

    is_rope_stem: bool = False

    def __init__(self, in_dim: int, hidden_size: int, mlp_hidden_dim: int = 1024, seed: int = 0):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_size = hidden_size
        self.mlp_hidden_dim = mlp_hidden_dim
        self.in_layer = nn.Linear(in_dim, mlp_hidden_dim, bias=True)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(mlp_hidden_dim, hidden_size, bias=True)
        self.mod = nn.Parameter(torch.zeros(3, hidden_size))
        self.reset_parameters(seed=seed)

    def reset_parameters(self, seed: int = 0) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        w_in = torch.empty_like(self.in_layer.weight, device="cpu", dtype=torch.float32)
        w_out = torch.empty_like(self.out_layer.weight, device="cpu", dtype=torch.float32)
        nn.init.xavier_uniform_(w_in, generator=gen)
        nn.init.xavier_uniform_(w_out, gain=0.1, generator=gen)
        with torch.no_grad():
            self.in_layer.weight.copy_(w_in.to(device=self.in_layer.weight.device, dtype=self.in_layer.weight.dtype))
            self.in_layer.bias.zero_()
            self.out_layer.weight.copy_(w_out.to(device=self.out_layer.weight.device, dtype=self.out_layer.weight.dtype))
            self.out_layer.bias.zero_()
            self.mod.zero_()
            self.mod[2].fill_(1.0)

    def forward(self, x: Tensor, ids: Tensor | None = None, pe_embedder: nn.Module | None = None) -> Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


def build_wrist_depth_module(
    in_dim: int,
    hidden_size: int,
    *,
    mode: str = "legacy",
    num_heads: int = 24,
    seed: int = 0,
) -> nn.Module:
    if mode == "rope_stem":
        return WristDepthRoPEStem(in_dim, hidden_size, num_heads=num_heads, seed=seed)
    if mode == "legacy":
        return WristDepthHead(in_dim, hidden_size, seed=seed)
    raise ValueError(f"Unknown wrist_depth_mode {mode!r}; choose from {WRIST_DEPTH_MODES}")
