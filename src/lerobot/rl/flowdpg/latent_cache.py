"""Disk-backed ``bfloat16`` memmap cache of 1-frame VideoVAE snapshot latents for FlowDPG critic training.

Pre-encodes every frame's ``416x832`` ``(top | wrist)`` canvas through FLUX 3's frozen ``VideoVAE.encode_task``
into ``(N_frames, 96, H_lat, W_lat)`` ``bfloat16`` (stored as ``uint16`` memmap, ~64.9 KB/frame = 12.76 GB
across all 196,614 frames of ``lego1..4 + val``).

Benefits:
* Bit-identical to ``pack_camera_snapshots`` (``compose_canvas`` -> ``vae.encode_task`` -> ``lat[..., :H, :W]``).
* Eliminates loading ``VideoVAE`` onto GPU during critic training (~10 GiB VRAM saved).
* Eliminates redundant VAE encoding across ``s_t``, ``s_{t+60}``, and ``s_{t+30}`` (~2-3x faster training steps).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor

from lerobot.policies.flux3.f3.packing import compose_canvas
from lerobot.policies.flux3.f3.video_vae import load_video_vae
from lerobot.rl.flowdpg.config import Flux3CriticConfig

logger = logging.getLogger(__name__)


def _latent_cache_signature(root_path: Path, n_frames: int, cfg: Flux3CriticConfig) -> str:
    payload = {
        "v": 1,
        "root_name": root_path.name,
        "n_frames": int(n_frames),
        "camera_keys": list(cfg.camera_keys),
        "camera_layout": str(cfg.camera_layout),
        "canvas_hw": list(cfg.canvas_hw),
        "latent_hw": list(cfg.latent_hw),
        "image_storage_size": list(cfg.image_storage_size),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def find_rgb_memmap_dir(root: str | Path, n_frames: int, cfg: Flux3CriticConfig) -> Path | None:
    """Locate a matching RGB ``ReplayBuffer`` memmap cache directory under ``cfg.buffer_cache_dir``."""
    cache_root = Path(cfg.buffer_cache_dir)
    if not cache_root.is_dir():
        return None
    resolved_target = str(Path(root).resolve())
    fallback_candidates: list[Path] = []
    for meta_path in sorted(cache_root.glob("*/metadata.json")):
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            continue
        if int(meta.get("num_transitions", -1)) != int(n_frames):
            continue
        if int(meta.get("image_stride", 1)) != 1:
            continue
        image_keys = set(meta.get("image_keys", ()))
        if not all(cam in image_keys for cam in cfg.camera_keys):
            continue
        ds_root = meta.get("dataset_root")
        if ds_root and str(Path(ds_root).resolve()) == resolved_target:
            return meta_path.parent
        fallback_candidates.append(meta_path.parent)
    if len(fallback_candidates) == 1:
        return fallback_candidates[0]
    return None


def _open_rgb_memmaps(memmap_dir: Path, camera_keys: list[str], n_frames: int) -> dict[str, np.memmap]:
    meta = json.loads((memmap_dir / "metadata.json").read_text())
    out: dict[str, np.memmap] = {}
    for cam in camera_keys:
        safe = cam.replace("/", "_")
        dtype = np.dtype(meta["dtypes"][safe])
        shape = (n_frames, *meta["shapes"][safe])
        out[cam] = np.memmap(str(memmap_dir / f"{safe}.bin"), dtype=dtype, mode="r", shape=shape)
    return out


def _decode_video_frames_fallback(root_path: Path, camera_keys: list[str], n_frames: int, target_hw: tuple[int, int]) -> dict[str, np.ndarray]:
    """Decode MP4 videos directly via PyAV/OpenCV when a root has no prebuilt ReplayBuffer RGB memmap.

    Honors ``meta/episodes/**/*.parquet`` ``chunk_index``, ``file_index``, and ``from_timestamp`` so
    LeRobot v3 roots that pack multiple episodes into shared MP4 files decode the exact episode slice.
    """
    import av
    import pandas as pd

    files = sorted(root_path.glob("data/*/*.parquet"))
    df = pd.concat((pd.read_parquet(f, columns=["index", "episode_index", "frame_index"]) for f in files)).sort_values("index").reset_index(drop=True)
    if len(df) != n_frames:
        raise RuntimeError(f"Expected {n_frames} frames in {root_path}, found {len(df)}")

    info = json.loads((root_path / "meta" / "info.json").read_text())
    fps = float(info.get("fps", 30.0))
    video_tpl = info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    chunks_size = int(info.get("chunks_size", 1000))

    ep_meta_files = sorted((root_path / "meta" / "episodes").rglob("*.parquet"))
    ep_meta_df = (
        pd.concat((pd.read_parquet(p) for p in ep_meta_files), ignore_index=True).set_index("episode_index")
        if ep_meta_files
        else None
    )

    th, tw = int(target_hw[0]), int(target_hw[1])
    arrays = {cam: np.empty((n_frames, 3, th, tw), dtype=np.uint8) for cam in camera_keys}

    for ep in np.unique(df["episode_index"].to_numpy(dtype=np.int64)).tolist():
        mask = (df["episode_index"].to_numpy(dtype=np.int64) == ep)
        global_idxs = np.flatnonzero(mask)
        frame_idxs = df["frame_index"].to_numpy(dtype=np.int64)[mask]
        ep_chunk = int(ep) // chunks_size

        for cam in camera_keys:
            pre = f"videos/{cam}"
            if (
                ep_meta_df is not None
                and int(ep) in ep_meta_df.index
                and f"{pre}/file_index" in ep_meta_df.columns
                and f"{pre}/from_timestamp" in ep_meta_df.columns
            ):
                erow = ep_meta_df.loc[int(ep)]
                v_chunk = int(erow[f"{pre}/chunk_index"])
                v_file = int(erow[f"{pre}/file_index"])
                t0 = float(erow[f"{pre}/from_timestamp"])
                mp4_v3 = root_path / pre / f"chunk-{v_chunk:03d}" / f"file-{v_file:03d}.mp4"
                if mp4_v3.is_file():
                    wanted = dict(zip(frame_idxs.tolist(), global_idxs.tolist(), strict=True))
                    max_f = int(frame_idxs.max())
                    with av.open(str(mp4_v3)) as container:
                        stream = container.streams.video[0]
                        tb = float(stream.time_base)
                        container.seek(int(max(t0 - 0.5, 0.0) / tb), stream=stream, backward=True)
                        f_i = 0
                        for frame in container.decode(stream):
                            if frame.pts is None or float(frame.pts * tb) < t0 - (0.5 / fps):
                                continue
                            g_i = wanted.get(f_i)
                            if g_i is not None:
                                rgb = frame.to_ndarray(format="rgb24")
                                if (rgb.shape[0], rgb.shape[1]) != (th, tw):
                                    rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
                                arrays[cam][g_i] = np.transpose(rgb, (2, 0, 1))
                            f_i += 1
                            if f_i > max_f:
                                break
                        if f_i <= max_f:
                            raise RuntimeError(
                                f"Premature EOF at episode-local frame {f_i}/{max_f} reading {mp4_v3} (t0={t0:.3f}s)"
                            )
                    continue

            candidates = [
                root_path / video_tpl.format(episode_chunk=ep_chunk, video_key=cam, episode_index=int(ep)),
                root_path / "videos" / cam / f"chunk-{ep_chunk:03d}" / f"file-{int(ep):03d}.mp4",
            ]
            mp4 = next((c for c in candidates if c.is_file()), None)
            if mp4 is None:
                from lerobot.datasets.lerobot_dataset import LeRobotDataset

                ds = LeRobotDataset(repo_id=root_path.name, root=root_path, video_backend="pyav")
                for i in range(n_frames):
                    item = ds[i]
                    for c_key in camera_keys:
                        img = item[c_key]
                        if img.dtype != torch.uint8:
                            img = (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
                        img_resized = torch.nn.functional.interpolate(
                            img[None].float(), size=(th, tw), mode="bilinear", align_corners=False
                        )[0].round().clamp(0, 255).to(torch.uint8)
                        arrays[c_key][i] = img_resized.cpu().numpy()
                return arrays

            cap = cv2.VideoCapture(str(mp4))
            wanted = dict(zip(frame_idxs.tolist(), global_idxs.tolist(), strict=True))
            max_f = int(frame_idxs.max())
            for f_i in range(max_f + 1):
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Premature EOF at frame {f_i} reading {mp4}")
                g_i = wanted.get(f_i)
                if g_i is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if (rgb.shape[0], rgb.shape[1]) != (th, tw):
                        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
                    arrays[cam][g_i] = np.transpose(rgb, (2, 0, 1))
            cap.release()
    return arrays


def open_vae_latent_memmap(mmap_path: Path, n_frames: int, latent_hw: tuple[int, int]) -> np.memmap:
    """Open ``(n_frames, 96, H_lat, W_lat)`` ``uint16`` (raw ``bfloat16`` bit pattern) read-only memmap."""
    return np.memmap(str(mmap_path), dtype=np.uint16, mode="r", shape=(n_frames, 96, latent_hw[0], latent_hw[1]))


def gather_snapshot_latents(
    mmap_u16: np.memmap,
    frame_indices: np.ndarray,
    device: torch.device | str,
) -> Tensor:
    """Gather ``[*frame_indices.shape, 96, H_lat, W_lat]`` ``bfloat16`` tensor from the ``uint16`` memmap."""
    flat = frame_indices.reshape(-1)
    raw_u16 = np.asarray(mmap_u16[flat], dtype=np.uint16).copy()
    t_bf16 = torch.from_numpy(raw_u16).view(torch.bfloat16)
    out_shape = (*frame_indices.shape, *mmap_u16.shape[1:])
    return t_bf16.reshape(out_shape).to(device=device, non_blocking=True)


@torch.no_grad()
def load_or_build_root_vae_latents(
    root: str | Path,
    n_frames: int,
    cfg: Flux3CriticConfig,
    *,
    vae: Any | None = None,
    encode_batch_size: int = 32,
    device: str | torch.device = "cuda",
    require_existing: bool = False,
) -> tuple[np.memmap, Path]:
    """Load existing 1-frame VideoVAE snapshot latent memmap for ``root``, or build it atomically."""
    root_path = Path(root)
    lat_h, lat_w = cfg.latent_hw
    sig = _latent_cache_signature(root_path, n_frames, cfg)
    cache_dir = Path(cfg.vae_latent_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mmap_path = cache_dir / f"{root_path.name}_vae_{sig}.bf16.bin"
    meta_path = cache_dir / f"{root_path.name}_vae_{sig}.json"

    expected_bytes = int(n_frames) * 96 * int(lat_h) * int(lat_w) * 2
    if mmap_path.is_file() and meta_path.is_file() and mmap_path.stat().st_size == expected_bytes:
        return open_vae_latent_memmap(mmap_path, n_frames, (lat_h, lat_w)), mmap_path

    if require_existing:
        raise FileNotFoundError(
            f"Missing pre-encoded VideoVAE snapshot cache {mmap_path} for {root_path}. "
            "Build it once GPU is free."
        )

    owns_vae = vae is None
    if vae is None:
        logger.info("[VAELatentCache] Loading frozen VideoVAE from %s onto %s", cfg.video_vae_id, device)
        vae = load_video_vae(cfg.video_vae_id, device=device, compile_model=False)

    rgb_dir = find_rgb_memmap_dir(root_path, n_frames, cfg)
    if rgb_dir is not None:
        logger.info("[VAELatentCache] Reading uint8 RGB frames for %s from %s", root_path.name, rgb_dir)
        rgb_sources: dict[str, Any] = _open_rgb_memmaps(rgb_dir, cfg.camera_keys, n_frames)
    else:
        logger.info("[VAELatentCache] No RGB memmap found for %s; decoding MP4 videos", root_path.name)
        rgb_sources = _decode_video_frames_fallback(root_path, cfg.camera_keys, n_frames, cfg.image_storage_size)

    tmp_path = cache_dir / f".{root_path.name}_vae_{sig}.bf16.bin.tmp.{os.getpid()}"
    out_mm = np.memmap(str(tmp_path), dtype=np.uint16, mode="w+", shape=(n_frames, 96, lat_h, lat_w))

    dev = torch.device(device)
    try:
        for start in range(0, n_frames, encode_batch_size):
            end = min(start + encode_batch_size, n_frames)
            b = end - start
            # Stack (n_cams, B, 3, H, W) uint8 -> float [0, 1] -> compose_canvas (3, B, Hc, Wc) in [-1, 1]
            cams_batch = []
            for cam in cfg.camera_keys:
                arr = np.asarray(rgb_sources[cam][start:end])
                t_cam = torch.from_numpy(arr.copy()).to(device=dev)
                if t_cam.dtype == torch.uint8:
                    t_cam = t_cam.float().div_(255.0)
                else:
                    t_cam = t_cam.float()
                cams_batch.append(t_cam)
            cams_5d = torch.stack(cams_batch, dim=0)  # (n_cams, B, 3, H, W)
            canvases = compose_canvas(cams_5d, cfg.camera_layout, cfg.canvas_hw)  # (3, B, Hc, Wc) in [-1, 1]
            # Convert to (B, 3, T=1, Hc, Wc) bf16 for batched vae.encode_task
            clips = canvases.permute(1, 0, 2, 3).unsqueeze(2).contiguous().to(torch.bfloat16)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                lat = vae.encode_task(clips)  # (B, 96, 1, H_pad, W_pad)
            lat_cropped = lat[:, :, 0, :lat_h, :lat_w].contiguous().to(torch.bfloat16)
            out_mm[start:end] = lat_cropped.view(torch.uint16).cpu().numpy()
            if (start // encode_batch_size) % 50 == 0 or end == n_frames:
                logger.info("[VAELatentCache] %s: encoded %d / %d frames", root_path.name, end, n_frames)

        out_mm.flush()
        del out_mm
        os.replace(tmp_path, mmap_path)
        meta_path.write_text(
            json.dumps(
                {
                    "root": str(root_path),
                    "num_frames": int(n_frames),
                    "shape": [int(n_frames), 96, int(lat_h), int(lat_w)],
                    "dtype": "bfloat16_as_uint16",
                    "signature": sig,
                },
                indent=2,
            )
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if owns_vae:
            del vae
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return open_vae_latent_memmap(mmap_path, n_frames, (lat_h, lat_w)), mmap_path
