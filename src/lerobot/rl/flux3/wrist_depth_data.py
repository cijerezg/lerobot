"""Causal per-root wrist depth loader and cache for ``flux3_rl``.

Supports both:
* ``rope_stem`` mode: disk-backed ``np.memmap`` ``uint16`` frames ``[N_pngs, ch * 32, cw * 32]`` sampled via
  exact PyTorch nearest-neighbor indices from the native D405 PNGs (0 GB pinned RAM, exact 0.1 mm precision)
  plus ``orig_hw`` metadata and ``depth_window_rows`` for multi-snapshot lookbacks (e.g. ``[-2, -1, 0]`` s).
* ``legacy`` mode: compact ``52x52x4`` ``float16`` tool-frame grid cache.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from lerobot.policies.flux3.wrist_depth import PATCH_PIXELS, fine_tool_grid, wrist_camera_grid

DEFAULT_CACHE_DIR = "outputs/cache/flux3_wrist_depth_v1"
MAX_CAUSAL_GAP_FRAMES = 6  # <=200 ms at 30 Hz (10 Hz depth_stride=3 has nominal gap 0..2)

_EPISODE_DEPTH_FRAMES: dict[tuple[str, str, int], list[int]] = {}


def wrist_depth_role(policy_cfg) -> str:
    return str(policy_cfg.wrist_depth_camera).rsplit(".", 1)[-1]


def episode_depth_frames(root: str | Path, depth_role: str, episode_index: int) -> list[int]:
    """Sorted recorded frame indices under ``{root}/depth/{depth_role}.depth/episode-{ep:06d}/``."""
    key = (str(Path(root).resolve()), depth_role, int(episode_index))
    hit = _EPISODE_DEPTH_FRAMES.get(key)
    if hit is not None:
        return hit
    ep_dir = Path(root) / "depth" / f"{depth_role}.depth" / f"episode-{int(episode_index):06d}"
    if not ep_dir.is_dir():
        raise FileNotFoundError(f"Missing wrist depth directory: {ep_dir}")
    frames = sorted(int(p.stem.split("-")[1]) for p in ep_dir.glob("frame-*.png"))
    if not frames:
        raise FileNotFoundError(f"No frame-*.png files in {ep_dir}")
    _EPISODE_DEPTH_FRAMES[key] = frames
    return frames


def resolve_causal_depth_frame(
    recorded_frames: list[int] | np.ndarray,
    frame_index: int,
    *,
    max_gap: int = MAX_CAUSAL_GAP_FRAMES,
) -> int:
    """Latest recorded depth frame ``<= frame_index`` (held at ``recorded_frames[0]`` at episode start)."""
    pos = bisect_right(recorded_frames, int(frame_index)) - 1
    if pos < 0:
        pos = 0
    chosen = int(recorded_frames[pos])
    if abs(int(frame_index) - chosen) > max_gap:
        raise FileNotFoundError(
            f"Nearest causal depth PNG frame-{chosen:06d}.png is {abs(int(frame_index) - chosen)} frames "
            f"from requested frame {frame_index} (max_gap={max_gap})"
        )
    return pos


def load_causal_wrist_depth_png(
    root: str | Path,
    episode_index: int,
    frame_index: int,
    *,
    depth_role: str = "wrist",
    max_gap: int = MAX_CAUSAL_GAP_FRAMES,
) -> np.ndarray:
    """Read the latest recorded 16-bit wrist depth PNG ``<= frame_index`` in ``episode_index``."""
    frames = episode_depth_frames(root, depth_role, episode_index)
    pos = resolve_causal_depth_frame(frames, frame_index, max_gap=max_gap)
    chosen = frames[pos]
    path = Path(root) / "depth" / f"{depth_role}.depth" / f"episode-{int(episode_index):06d}" / f"frame-{chosen:06d}.png"
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to decode 16-bit depth PNG: {path}")
    return img


def load_causal_wrist_depth_window(
    root: str | Path,
    episode_index: int,
    frame_index: int,
    offsets_frames: Sequence[int],
    *,
    depth_role: str = "wrist",
    max_gap: int = MAX_CAUSAL_GAP_FRAMES,
) -> np.ndarray:
    """Read ``[len(offsets_frames), H, W]`` uint16 causal wrist depth PNGs at ``max(frame_index + off, 0)``."""
    return np.stack(
        [
            load_causal_wrist_depth_png(
                root,
                episode_index,
                max(int(frame_index) + int(off), 0),
                depth_role=depth_role,
                max_gap=max_gap,
            )
            for off in offsets_frames
        ],
        axis=0,
    )


def depth_window_rows(
    frame_to_row: np.ndarray,
    episodes: np.ndarray,
    offsets_frames: Sequence[int],
) -> np.ndarray:
    """Build ``[N_frames, len(offsets_frames)]`` int32 depth row indices clipped to each episode's bounds."""
    starts = np.flatnonzero(np.diff(episodes, prepend=episodes[0] - 1))
    ends = np.append(starts[1:], len(episodes)) - 1
    lengths = ends - starts + 1
    first = np.repeat(starts, lengths)
    last = np.repeat(ends, lengths)
    idx = np.arange(len(frame_to_row), dtype=np.int64)[:, None] + np.asarray(offsets_frames, dtype=np.int64)[None, :]
    clipped = np.clip(idx, first[:, None], last[:, None])
    return frame_to_row[clipped].astype(np.int32, copy=False)


def _read_png_path(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to decode 16-bit depth PNG: {path}")
    return img


def _collect_root_depth_pngs(root_path: Path, df: pd.DataFrame, role: str) -> tuple[list[str], np.ndarray]:
    episodes = df["episode_index"].to_numpy(dtype=np.int64)
    frames = df["frame_index"].to_numpy(dtype=np.int64)
    png_paths: list[str] = []
    frame_to_row = np.empty(len(df), dtype=np.int32)
    for ep in np.unique(episodes).tolist():
        recorded = episode_depth_frames(root_path, role, int(ep))
        rec_arr = np.asarray(recorded, dtype=np.int64)
        mask = episodes == ep
        ep_frames = frames[mask]
        pos = np.searchsorted(rec_arr, ep_frames, side="right") - 1
        pos = np.maximum(pos, 0)
        gaps = np.abs(ep_frames - rec_arr[pos])
        max_gap_found = int(gaps.max()) if len(gaps) else 0
        if max_gap_found > MAX_CAUSAL_GAP_FRAMES:
            bad = int(ep_frames[int(gaps.argmax())])
            raise FileNotFoundError(
                f"{root_path} episode {ep}: frame {bad} is {max_gap_found} frames from nearest causal depth PNG"
            )
        base_row = len(png_paths)
        ep_dir = root_path / "depth" / f"{role}.depth" / f"episode-{int(ep):06d}"
        png_paths.extend(str(ep_dir / f"frame-{fr:06d}.png") for fr in recorded)
        frame_to_row[mask] = (base_row + pos).astype(np.int32)
    return png_paths, frame_to_row


def _cache_signature(df: pd.DataFrame, policy_cfg, coarse_hw: tuple[int, int]) -> str:
    mode = str(getattr(policy_cfg, "wrist_depth_mode", "legacy"))
    if mode == "rope_stem":
        payload = {
            "v": 2,
            "mode": "rope_stem",
            "n_frames": int(len(df)),
            "ep_sum": int(df["episode_index"].to_numpy(dtype=np.int64).sum()),
            "fr_sum": int(df["frame_index"].to_numpy(dtype=np.int64).sum()),
            "px_hw": [int(coarse_hw[0] * PATCH_PIXELS), int(coarse_hw[1] * PATCH_PIXELS)],
        }
    else:
        payload = {
            "v": 1,
            "n_frames": int(len(df)),
            "ep_sum": int(df["episode_index"].to_numpy(dtype=np.int64).sum()),
            "fr_sum": int(df["frame_index"].to_numpy(dtype=np.int64).sum()),
            "coarse_hw": list(coarse_hw),
            "subgrid": int(policy_cfg.wrist_depth_subgrid),
            "z_min_m": round(float(policy_cfg.wrist_depth_z_min_m), 6),
            "z_max_m": round(float(policy_cfg.wrist_depth_z_max_m), 6),
            "intrinsics": [round(float(x), 5) for x in policy_cfg.wrist_depth_intrinsics],
            "cam_to_tool_r": [[round(float(x), 6) for x in row] for row in policy_cfg.wrist_depth_cam_to_tool_r],
            "cam_to_tool_t": [round(float(x), 6) for x in policy_cfg.wrist_depth_cam_to_tool_t],
        }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def load_or_build_root_depth_frames_cache(
    root: str | Path,
    policy_cfg,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    batch_size: int = 256,
) -> tuple[np.memmap, np.ndarray, tuple[int, int]]:
    """Return ``(frames_u16_memmap [N_pngs, px_h, px_w], frame_to_row [N_frames] int32, orig_hw)`` for ``rope_stem``."""
    root_path = Path(root)
    files = sorted(root_path.glob("data/*/*.parquet"))
    df = (
        pd.concat((pd.read_parquet(f, columns=["index", "episode_index", "frame_index"]) for f in files))
        .sort_values("index")
        .reset_index(drop=True)
    )
    ch, cw, _ = wrist_camera_grid(policy_cfg)
    coarse_hw = (ch, cw)
    px_h, px_w = ch * PATCH_PIXELS, cw * PATCH_PIXELS
    sig = _cache_signature(df, policy_cfg, coarse_hw)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{root_path.name}_frames_{sig}.npz"
    mmap_path = out_dir / f"{root_path.name}_frames_{sig}.u16.bin"

    if meta_path.is_file() and mmap_path.is_file():
        with np.load(meta_path) as meta:
            frame_to_row = meta["frame_to_row"].astype(np.int32, copy=False)
            n_pngs = int(meta["n_pngs"])
            orig_hw_arr = meta["orig_hw"]
            orig_hw = (int(orig_hw_arr[0]), int(orig_hw_arr[1]))
        expected_bytes = n_pngs * px_h * px_w * 2
        if len(frame_to_row) == len(df) and mmap_path.stat().st_size == expected_bytes:
            mmap = np.memmap(mmap_path, dtype=np.uint16, mode="r", shape=(n_pngs, px_h, px_w))
            logging.info(
                f"[FLUX3_DEPTH] Loaded wrist depth memmap {mmap_path.name}: "
                f"{n_pngs} PNGs ({expected_bytes / 1e6:.1f} MB, orig_hw={orig_hw})"
            )
            return mmap, frame_to_row, orig_hw

    role = wrist_depth_role(policy_cfg)
    png_paths, frame_to_row = _collect_root_depth_pngs(root_path, df, role)
    n_pngs = len(png_paths)
    first_img = _read_png_path(png_paths[0])
    src_h, src_w = int(first_img.shape[0]), int(first_img.shape[1])
    v_idx = (np.arange(px_h, dtype=np.int64) * src_h) // px_h
    u_idx = (np.arange(px_w, dtype=np.int64) * src_w) // px_w

    tmp_mmap_path = out_dir / f".{mmap_path.name}.pid{os.getpid()}.tmp"
    tmp_meta_path = out_dir / f".{meta_path.stem}.pid{os.getpid()}.npz"
    logging.info(
        f"[FLUX3_DEPTH] Building wrist depth memmap for {root_path.name} "
        f"({n_pngs} PNGs, {src_h}x{src_w} -> {px_h}x{px_w} uint16)..."
    )
    mmap_w = np.memmap(tmp_mmap_path, dtype=np.uint16, mode="w+", shape=(n_pngs, px_h, px_w))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, n_pngs, batch_size):
            end = min(start + batch_size, n_pngs)
            imgs = list(pool.map(_read_png_path, png_paths[start:end]))
            stacked = np.stack(imgs, axis=0)
            mmap_w[start:end] = stacked[:, v_idx[:, None], u_idx[None, :]]
    mmap_w.flush()
    del mmap_w
    np.savez(
        tmp_meta_path,
        frame_to_row=frame_to_row,
        n_pngs=np.int64(n_pngs),
        orig_hw=np.asarray([src_h, src_w], dtype=np.int32),
    )
    os.replace(tmp_mmap_path, mmap_path)
    os.replace(tmp_meta_path, meta_path)
    mmap = np.memmap(mmap_path, dtype=np.uint16, mode="r", shape=(n_pngs, px_h, px_w))
    logging.info(
        f"[FLUX3_DEPTH] Saved {mmap_path.name} ({mmap.nbytes / 1e6:.1f} MB)"
    )
    return mmap, frame_to_row, (src_h, src_w)


def load_or_build_root_depth_cache(
    root: str | Path,
    policy_cfg,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    device: str | torch.device | None = None,
    batch_size: int = 256,
) -> tuple[torch.Tensor, np.ndarray]:
    """Return ``(grids_fp16 [N_pngs, fine_h, fine_w, 4], frame_to_row [N_frames] int32)`` for legacy depth."""
    root_path = Path(root)
    files = sorted(root_path.glob("data/*/*.parquet"))
    df = (
        pd.concat((pd.read_parquet(f, columns=["index", "episode_index", "frame_index"]) for f in files))
        .sort_values("index")
        .reset_index(drop=True)
    )
    ch, cw, _ = wrist_camera_grid(policy_cfg)
    coarse_hw = (ch, cw)
    sig = _cache_signature(df, policy_cfg, coarse_hw)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{root_path.name}_{sig}.npz"

    if cache_path.is_file():
        with np.load(cache_path) as data:
            grids = torch.from_numpy(data["grids"])
            frame_to_row = data["frame_to_row"].astype(np.int32, copy=False)
        if len(frame_to_row) == len(df):
            logging.info(
                f"[FLUX3_DEPTH] Loaded wrist depth cache {cache_path.name}: "
                f"{len(grids)} PNGs ({grids.nbytes / 1e6:.1f} MB)"
            )
            return grids, frame_to_row

    role = wrist_depth_role(policy_cfg)
    png_paths, frame_to_row = _collect_root_depth_pngs(root_path, df, role)

    compute_dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    sub = int(policy_cfg.wrist_depth_subgrid)
    fine_h, fine_w = ch * sub, cw * sub
    grids_np = np.empty((len(png_paths), fine_h, fine_w, 4), dtype=np.float16)

    logging.info(
        f"[FLUX3_DEPTH] Building wrist depth cache for {root_path.name} "
        f"({len(png_paths)} PNGs -> {fine_h}x{fine_w} tool grid on {compute_dev})..."
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(png_paths), batch_size):
            end = min(start + batch_size, len(png_paths))
            imgs = list(pool.map(_read_png_path, png_paths[start:end]))
            raw_t = torch.from_numpy(np.stack(imgs, axis=0).astype(np.int32)).to(compute_dev)
            with torch.no_grad():
                g = fine_tool_grid(
                    raw_t,
                    coarse_hw=coarse_hw,
                    subgrid=sub,
                    z_min_m=float(policy_cfg.wrist_depth_z_min_m),
                    z_max_m=float(policy_cfg.wrist_depth_z_max_m),
                    intrinsics=tuple(policy_cfg.wrist_depth_intrinsics),
                    cam_to_tool_r=tuple(tuple(r) for r in policy_cfg.wrist_depth_cam_to_tool_r),
                    cam_to_tool_t=tuple(policy_cfg.wrist_depth_cam_to_tool_t),
                )
            grids_np[start:end] = g.to(torch.float16).cpu().numpy()

    tmp_path = out_dir / f".{cache_path.stem}.pid{os.getpid()}.npz"
    np.savez(tmp_path, grids=grids_np, frame_to_row=frame_to_row)
    os.replace(tmp_path, cache_path)
    logging.info(
        f"[FLUX3_DEPTH] Saved {cache_path.name} ({grids_np.nbytes / 1e6:.1f} MB)"
    )
    return torch.from_numpy(grids_np), frame_to_row
