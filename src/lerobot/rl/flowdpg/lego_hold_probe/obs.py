"""Critic observation encoder from RAW frames (sim captures or decoded real frames).

Mirrors ``ChainedCriticDataset._gather_observation_dict`` + ``load_or_build_root_vae_latents`` +
``load_or_build_root_depth_frames_cache`` exactly, but starting from in-memory arrays:

* state:  ``[pos(7), torque(7)]`` (gripper torque causally smoothed, ``include_velocity=False``) at
  ``cfg.obs_offsets_frames`` -> quantile-normalized -> ``pack_state_conditioning``.
* images: 640x480 RGB -> cv2 INTER_LINEAR to ``cfg.image_storage_size`` -> ``compose_canvas`` ->
  ``VideoVAE.encode_task`` -> crop ``latent_hw`` (bf16) at ``cfg.image_offsets_frames``.
* depth:  uint16 0.1 mm wrist depth -> nearest-neighbour index sampling to ``(ch*32, cw*32)`` ->
  ``wrist_depth_pointmap_tokens`` at ``cfg.wrist_depth_offsets_frames``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor

from lerobot.policies.flux3.f3.packing import compose_canvas
from lerobot.policies.flux3.wrist_depth import PATCH_PIXELS, wrist_depth_ids, wrist_depth_pointmap_tokens
from lerobot.rl.flowdpg.config import Flux3CriticConfig
from lerobot.rl.flowdpg.dataset import _DepthIdsCfgShim
from lerobot.rl.flowdpg.modeling_critic import pack_cached_video_snapshots, pack_state_conditioning
from lerobot.utils.gripper_torque import smooth_gripper_torque


@dataclass
class RawHistory:
    """Consecutive 30 Hz frames; index ``-1`` is "now". Missing history is clamped to frame 0 (episode start)."""

    top: np.ndarray  # (N, 480, 640, 3) uint8
    wrist: np.ndarray  # (N, 480, 640, 3) uint8
    wrist_depth: np.ndarray  # (N, 480, 640) uint16 (0.1 mm)
    pos: np.ndarray  # (N, 7) follower deg
    torque: np.ndarray  # (N, 7) N*m (raw, gripper smoothing applied here)
    torque_is_smoothed: bool = False

    def __len__(self) -> int:
        return int(self.pos.shape[0])

    def idx(self, offset: int) -> int:
        return int(np.clip(len(self) - 1 + int(offset), 0, len(self) - 1))


def state_rows(h: RawHistory) -> np.ndarray:
    tq = h.torque.astype(np.float64).copy()
    if not h.torque_is_smoothed:
        tq = np.stack([smooth_gripper_torque(j) for j in tq.T], axis=1)
    return np.concatenate([h.pos.astype(np.float32), tq.astype(np.float32)], axis=1)


def _norm_state(st: np.ndarray, cfg: Flux3CriticConfig) -> np.ndarray:
    q01 = np.asarray(cfg.normalization_stats["state"]["q01"], dtype=np.float32)
    q99 = np.asarray(cfg.normalization_stats["state"]["q99"], dtype=np.float32)
    span = np.maximum(q99 - q01, 1.0e-6)
    return np.clip(2.0 * (st - q01) / span - 1.0, -cfg.normalization_clip, cfg.normalization_clip).astype(np.float32)


@torch.no_grad()
def encode_rgb_snapshots(vae: Any, h: RawHistory, cfg: Flux3CriticConfig, device: torch.device) -> Tensor:
    """``(1, T_snap, 96, H_lat, W_lat)`` bf16 latents identical to the training cache path."""
    th, tw = int(cfg.image_storage_size[0]), int(cfg.image_storage_size[1])
    lat_h, lat_w = cfg.latent_hw
    cams = []
    for key in cfg.camera_keys:
        role = key.rsplit(".", 1)[-1]
        src = getattr(h, role)
        frames = []
        for off in cfg.image_offsets_frames:
            rgb = src[h.idx(off)]
            if rgb.shape[:2] != (th, tw):
                rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
            frames.append(np.transpose(rgb, (2, 0, 1)))
        cams.append(torch.from_numpy(np.stack(frames)).to(device).float().div_(255.0))
    cams_5d = torch.stack(cams, dim=0)  # (n_cams, T_snap, 3, H, W)
    canvases = compose_canvas(cams_5d, cfg.camera_layout, cfg.canvas_hw)  # (3, T_snap, Hc, Wc)
    clips = canvases.permute(1, 0, 2, 3).unsqueeze(2).contiguous().to(torch.bfloat16)  # (T_snap, 3, 1, Hc, Wc)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        lat = vae.encode_task(clips)
    lat = lat[:, :, 0, :lat_h, :lat_w].contiguous().to(torch.bfloat16)  # (T_snap, 96, h, w)
    return lat.unsqueeze(0)


def depth_window_u16(h: RawHistory, cfg: Flux3CriticConfig) -> tuple[np.ndarray, tuple[int, int]]:
    ch, cw, _ = cfg.wrist_coarse_hw
    px_h, px_w = ch * PATCH_PIXELS, cw * PATCH_PIXELS
    src_h, src_w = h.wrist_depth.shape[1:3]
    v_idx = (np.arange(px_h, dtype=np.int64) * src_h) // px_h
    u_idx = (np.arange(px_w, dtype=np.int64) * src_w) // px_w
    rows = [h.wrist_depth[h.idx(off)][v_idx[:, None], u_idx[None, :]] for off in cfg.wrist_depth_offsets_frames]
    return np.stack(rows, axis=0).astype(np.uint16), (int(src_h), int(src_w))


@torch.no_grad()
def build_obs_inputs(
    h: RawHistory,
    cfg: Flux3CriticConfig,
    vae: Any,
    device: torch.device,
    *,
    latents: Tensor | None = None,
) -> dict[str, Tensor]:
    """Non-text critic inputs for one state (B=1)."""
    st = state_rows(h)
    win = np.stack([st[h.idx(o)] for o in cfg.obs_offsets_frames], axis=0)[None]  # (1, H_obs, 14)
    obs_kw: dict[str, Tensor] = {}
    obs_kw.update(
        pack_state_conditioning(
            torch.from_numpy(_norm_state(win, cfg)).to(device),
            fps=cfg.fps,
            obs_offsets_frames=cfg.obs_offsets_frames,
            split_state_tokens=cfg.split_state_tokens,
            split_state_groups=cfg.split_state_groups,
            action_scale=cfg.action_scale,
        )
    )
    lat = latents if latents is not None else encode_rgb_snapshots(vae, h, cfg, device)
    obs_kw.update(pack_cached_video_snapshots(lat.to(device), fps=cfg.fps, image_offsets_frames=cfg.image_offsets_frames))
    if cfg.use_wrist_depth:
        ch, cw, _ = cfg.wrist_coarse_hw
        d_u16, orig_hw = depth_window_u16(h, cfg)
        raw = torch.from_numpy(d_u16[None].astype(np.int32)).to(device)
        obs_kw["x_depth_cond"] = wrist_depth_pointmap_tokens(
            raw,
            coarse_hw=(ch, cw),
            n_depth_steps=len(cfg.wrist_depth_offsets_frames),
            z_min_m=cfg.wrist_depth_z_min_m,
            z_max_m=cfg.wrist_depth_z_max_m,
            log_scale_m=cfg.wrist_depth_log_scale_m,
            intrinsics=tuple(cfg.wrist_depth_intrinsics),  # type: ignore[arg-type]
            cam_to_tool_r=tuple(tuple(r) for r in cfg.wrist_depth_cam_to_tool_r),  # type: ignore[arg-type]
            cam_to_tool_t=tuple(cfg.wrist_depth_cam_to_tool_t),  # type: ignore[arg-type]
            orig_hw=orig_hw,
        )
        obs_kw["x_depth_cond_ids"] = wrist_depth_ids(_DepthIdsCfgShim(cfg), 1, device)  # type: ignore[arg-type]
    return obs_kw
