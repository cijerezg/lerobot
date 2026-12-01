"""Near-field wrist depth -> 13x13 tool-frame tokens aligned 1-to-1 with FLUX 3 wrist RGB patches.

Pipeline for one wrist depth frame (uint16, 0.1 mm/level, 0 = hole, 480x640 D405):

  depth (B, H, W)
    -> near-field gate (z_min_m <= z_cam <= z_max_m) + rigid camera->tool transform
    -> exact fractional bin into (coarse_h * sub, coarse_w * sub) [52 x 52 for 13 x 13 x 4]
    -> fold each (sub x sub) [4 x 4] window into its parent (coarse_h, coarse_w) [13 x 13] token:
         g (52 floats): valid-weighted tool-frame centroid (x, y, z) / 0.1m + cell_valid
                        + 8-wavelength sin/cos Fourier PE (5 mm .. 250 mm), zeroed when empty
         f (64 floats): recentered (dx, dy, dz) / 0.01m + sub_valid for all 16 sub-patches
    -> WristDepthHead: Linear(116, 1024) -> SiLU -> zero-init Linear(1024, 3072), plus learned
       t=0 single-stream modulation (3, 3072) initialized from ``video_cond`` at flow t=0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from .configuration_flux3 import Flux3Config

# Batch dictionary keys consumed by Flux3Policy._depth_conditioning.
WRIST_DEPTH_GRID = "observation.wrist_depth_grid"  # pre-binned (B, fine_h, fine_w, 4) float16/float32

# Factory D405 640x480 z16 intrinsics and B601 wrist-camera -> gripper-tip rigid transform
# (tool = R @ cam + T, metres; +z = along fingers, +x = jaw-to-jaw, origin = fingertip midpoint).
DEFAULT_D405_INTRINSICS: tuple[float, float, float, float] = (394.9832, 394.9832, 322.5604, 238.6966)
DEFAULT_CAM_TO_TOOL_R: tuple[tuple[float, float, float], ...] = (
    (-0.9976, 0.0042, -0.0698),
    (0.0177, -0.9506, -0.3099),
    (-0.0677, -0.3104, 0.9482),
)
DEFAULT_CAM_TO_TOOL_T: tuple[float, float, float] = (0.0081, 0.0504, -0.054)

DEPTH_UNITS_M: float = 1e-4  # D405 Z16 raw uint16 -> metres
CENTROID_SCALE_M: float = 0.10  # 100 mm = 1.0
RELIEF_SCALE_M: float = 0.01  # 10 mm = 1.0 (a 4 mm nut height step -> 0.4)
RELIEF_CLIP: float = 5.0
FOURIER_NUM_WAVELENGTHS: int = 8
FOURIER_LAMBDA_MAX_MM: float = 250.0
FOURIER_LAMBDA_MIN_MM: float = 5.0

_RAY_CACHE: dict[tuple, tuple[Tensor, Tensor, Tensor, Tensor]] = {}


def wrist_depth_feature_dim(subgrid: int = 4, num_wavelengths: int = FOURIER_NUM_WAVELENGTHS) -> int:
    """Per-token input width: 4 (centroid + valid) + 6 * wavelengths + 4 * subgrid^2 (116 for subgrid=4)."""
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
    """Back-project raw wrist depth into ``(B, coarse_h * subgrid, coarse_w * subgrid, 4)`` tool-frame bins.

    Each bin stores ``[mean_x_m, mean_y_m, mean_z_m, valid_fraction]`` over near-field pixels
    ``z_min_m <= z_cam <= z_max_m`` falling inside that exact fractional sub-rectangle of the wrist image.
    """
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


def wrist_depth_ids(config: Flux3Config, batch_size: int, device: torch.device) -> Tensor:
    """4D RoPE position IDs ``(B, coarse_h * coarse_w, 4)`` at ``(t=0, h=0..H-1, w=w_off..w_off+W-1, l=1)``."""
    ch, cw, w_offset = wrist_camera_grid(config)
    h_coords = torch.arange(ch, device=device, dtype=torch.int64)
    w_coords = torch.arange(w_offset, w_offset + cw, device=device, dtype=torch.int64)
    t_coords = torch.zeros(1, device=device, dtype=torch.int64)
    l_coords = torch.ones(1, device=device, dtype=torch.int64)
    ids_1 = torch.cartesian_prod(t_coords, h_coords, w_coords, l_coords)  # row-major (h outer, w inner)
    return ids_1.unsqueeze(0).expand(batch_size, -1, -1).contiguous()


class WristDepthHead(nn.Module):
    """Fresh projection + t=0 joint-block AdaLN modulation for near-field wrist depth tokens."""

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

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))
