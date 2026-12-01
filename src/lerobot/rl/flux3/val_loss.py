"""Held-out flow-matching validation loss for ``flux3_rl``, pre-packed once at startup.

Matches ``molmoact2/val_loss.py``:
* **Sampled and packed once at construction.** Video decoding, canvas composition, frozen Video VAE
  encoding, action/state window normalization, and frozen Qwen3-VL text encoding are paid once before
  step 0. Cached tensors live in CPU RAM (~330 MB at 512 windows on a 416x832 canvas), so each
  ``log_freq`` call is pure ``no_grad`` DiT forward passes.
* **Stratified timesteps and seeded noise.** Action timesteps sit on the stratified quantile grid of
  ``Logistic(0, width)`` with ``rational_time_shift(..., shift)``, video timesteps sit on the stratified
  quantile grid of ``sigmoid(Normal(video_logit_mean, video_logit_std))``, and noise is drawn once from
  a seeded generator. Changes between steps come solely from the DiT weights moving.
* **Deployment/eval regime.** Augmentation, caption dropout, and conditioning-latent noise are off,
  and ``video_loss_weight`` stays fixed across backbone-freeze warmup so ``val_loss_actor`` is a
  stationary yardstick from step 0 through cooldown.
"""

from __future__ import annotations

from collections import defaultdict
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as F_vision

from lerobot.datasets.video_utils import decode_video_frames
from lerobot.policies.flux3.f3 import VEC_DIM, packing
from lerobot.policies.flux3.wrist_depth import WRIST_DEPTH_GRID
from lerobot.probes.objective import flow_timestep_grid
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.rl_flux3 import SPEED_LEVELS, render_caption
from lerobot.rl.flux3.wrist_depth_data import load_or_build_root_depth_cache
from lerobot.rl.offline_dataset_utils import (
    _idx_to_subtask_name,
    _subtask_indices_from_windows,
    resolve_task_strings,
)
from lerobot.utils.constants import ACTION, OBS_STATE


def _read_schedule_columns(root: Path) -> pd.DataFrame:
    files = sorted(root.glob("data/*/*.parquet"))
    columns = ["index", "episode_index", "timestamp", "task_index"]
    return pd.concat(pd.read_parquet(f, columns=columns) for f in files).sort_values("index").reset_index(drop=True)


def _subtask_indices(val_dataset, n: int) -> torch.Tensor | None:
    hf = getattr(val_dataset, "hf_dataset", None)
    if hf is not None and hasattr(hf, "column_names"):
        for col in ("subtask_index", "complementary_info.subtask_index"):
            if col in hf.column_names:
                vals = hf.select_columns([col]).with_format(None)[:][col]
                return torch.as_tensor(vals, dtype=torch.long)
    return _subtask_indices_from_windows(val_dataset, n)


def _prepare_storage_images(frames: torch.Tensor, policy_cfg) -> torch.Tensor:
    """Match ``ReplayBuffer._prepare_image_for_storage`` + ``Flux3Trainer.build_training_batch`` (/ 255)."""
    if frames.dtype == torch.uint8:
        frames = frames.float() / 255.0
    else:
        frames = frames.float()
    storage_hw = list(policy_cfg.image_storage_size)
    if list(frames.shape[-2:]) != storage_hw:
        frames = F_vision.resize(frames, storage_hw)
    if getattr(policy_cfg, "image_storage_dtype", "uint8") == "uint8":
        frames = (frames * 255.0).round().clamp(0.0, 255.0).to(torch.uint8).float() / 255.0
    return frames


class ValLoss:
    """Fixed held-out FLUX 3 sample, VAE/text-packed once, re-scored on demand."""

    def __init__(
        self,
        val_dataset,
        policy,
        preprocessor,
        cfg,
        device,
        n_frames: int = 512,
        batch_size: int | None = None,
    ):
        self._device = torch.device(device)
        self._policy_cfg = cfg.policy
        self._batches: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[str], int]] = []
        self._contexts: dict[str, torch.Tensor] = {}

        policy_cfg = cfg.policy
        batch_size = int(batch_size or cfg.batch_size)
        probe_cfg = getattr(cfg, "probe_parameters", None)
        seed = int(
            getattr(probe_cfg, "random_seed", None)
            if probe_cfg is not None and getattr(probe_cfg, "random_seed", None) is not None
            else (getattr(cfg, "seed", 0) or 0)
        )

        root = Path(val_dataset.root)
        frames = windows.read_frames(root)
        sched = _read_schedule_columns(root)
        n = len(frames)

        speed = windows.speed_levels(root, n)
        mistake = windows.mistakes(root, n)
        subtask_idx = _subtask_indices(val_dataset, n)
        if subtask_idx is None or (subtask_idx < 0).any() or (speed < 0).any():
            n_sub = n if subtask_idx is None else int((subtask_idx < 0).sum())
            raise ValueError(
                f"{root}: {n_sub} frames without a subtask, {int((speed < 0).sum())} without a speed level"
            )

        state_windows = windows.windows(
            windows.states(frames),
            frames,
            policy_cfg.obs_offsets if policy_cfg.conditioning == "history" else [0],
        )
        action_offsets = (
            range(-policy_cfg.n_obs_steps, policy_cfg.chunk_size)
            if policy_cfg.conditioning == "history"
            else range(policy_cfg.chunk_size)
        )
        command_windows = windows.windows(
            np.stack(frames[ACTION]).astype(np.float32),
            frames,
            action_offsets,
        )

        if policy_cfg.conditioning == "history":
            future_offsets = [1 + k for k in range(0, policy_cfg.chunk_size, policy_cfg.future_video_stride)]
            image_offsets = list(policy_cfg.obs_offsets) + future_offsets
        else:
            future_offsets = list(range(1, policy_cfg.window_frames))
            image_offsets = list(range(policy_cfg.window_frames))
        max_future = max(future_offsets[-1], policy_cfg.chunk_size - 1)

        first, last = windows.episode_bounds(frames)
        valid_indices = np.flatnonzero(np.arange(n) + max_future <= last)
        if len(valid_indices) == 0:
            raise ValueError(f"{root}: no complete {max_future + 1}-frame windows in validation dataset")

        if len(valid_indices) > n_frames:
            sample_indices = valid_indices[np.linspace(0, len(valid_indices) - 1, n_frames, dtype=int)]
        else:
            sample_indices = valid_indices

        total_samples = len(sample_indices)
        n_episodes = int(len(np.unique(frames.episode_index.to_numpy()[sample_indices])))

        task_idx_tensor = torch.as_tensor(sched["task_index"].to_numpy()[sample_indices], dtype=torch.long)
        tasks = resolve_task_strings(
            {"complementary_info": {"task_index": task_idx_tensor}},
            val_dataset,
            policy_cfg.task,
            total_samples,
        )
        subtask_names = _idx_to_subtask_name(val_dataset)
        captions_all = [
            render_caption(
                task,
                subtask_names[int(subtask_idx[idx])],
                bool(mistake[idx]),
                SPEED_LEVELS[int(speed[idx])],
            )
            for task, idx in zip(tasks, sample_indices.tolist(), strict=True)
        ]

        rng = torch.Generator().manual_seed(seed)
        action_grid = torch.from_numpy(flow_timestep_grid(policy_cfg, total_samples)).float()
        all_action_t = action_grid[torch.randperm(total_samples, generator=rng)]
        if policy_cfg.separate_timesteps:
            from scipy.stats import norm as norm_dist

            q = (np.arange(total_samples) + 0.5) / total_samples
            video_grid = torch.sigmoid(
                torch.from_numpy(norm_dist.ppf(q)).float() * float(policy_cfg.video_logit_std)
                + float(policy_cfg.video_logit_mean)
            )
            all_video_t = video_grid[torch.randperm(total_samples, generator=rng)]
        else:
            all_video_t = all_action_t

        timestamps_col = sched["timestamp"].to_numpy(dtype=np.float64)
        episodes_col = sched["episode_index"].to_numpy(dtype=np.int64)
        video_backend = getattr(getattr(cfg, "dataset", None), "video_backend", None)
        has_videos = bool(getattr(getattr(val_dataset, "meta", None), "video_keys", None))
        val_depth_grids: torch.Tensor | None = None
        if getattr(policy_cfg, "use_wrist_depth", False):
            depth_table, frame_to_row = load_or_build_root_depth_cache(root, policy_cfg, device=self._device)
            val_depth_grids = depth_table[torch.from_numpy(frame_to_row[sample_indices]).long()]

        was_training = policy.training
        policy.eval()
        try:
            with torch.no_grad():
                for start in range(0, total_samples, batch_size):
                    end = min(start + batch_size, total_samples)
                    idxs = sample_indices[start:end]
                    nb = len(idxs)
                    frame_grid = np.clip(
                        idxs[:, None] + np.asarray(image_offsets, dtype=np.int64)[None, :],
                        first[idxs, None],
                        last[idxs, None],
                    )
                    unique_frames, inv = np.unique(frame_grid, return_inverse=True)
                    cam_videos = self._decode_camera_windows(
                        val_dataset,
                        root,
                        unique_frames,
                        inv.reshape(frame_grid.shape),
                        episodes_col,
                        timestamps_col,
                        video_backend,
                        has_videos,
                    )
                    state_slice = (
                        state_windows[idxs, 0]
                        if policy_cfg.conditioning == "frame"
                        else state_windows[idxs]
                    )
                    raw_batch = {
                        "task": captions_all[start:end],
                        OBS_STATE: torch.as_tensor(state_slice),
                        ACTION: torch.as_tensor(command_windows[idxs]),
                        **cam_videos,
                    }
                    if val_depth_grids is not None:
                        raw_batch[WRIST_DEPTH_GRID] = val_depth_grids[start:end]
                    batch = preprocessor(raw_batch)
                    cams = policy._cameras(batch)
                    state, past_actions = policy._conditioning_inputs(batch)
                    actions = policy._flip(batch[ACTION].float()).to(self._device)
                    selected_captions = policy._captions(batch, nb, training=False)

                    groups: dict[int, list[int]] = defaultdict(list)
                    for i, cap in enumerate(selected_captions):
                        if cap not in self._contexts:
                            self._contexts[cap] = policy._context(cap, self._device)[0].detach().cpu()
                        groups[int(self._contexts[cap].shape[1])].append(i)

                    batch_action_t = all_action_t[start:end]
                    batch_video_t = all_video_t[start:end]
                    for group_idxs in groups.values():
                        videos = torch.stack(
                            [
                                packing.materialize_video(
                                    cams[i],
                                    None,
                                    self._device,
                                    layout=policy_cfg.camera_layout,
                                    canvas_hw=policy_cfg.canvas_hw,
                                )
                                for i in group_idxs
                            ]
                        )
                        video_packed = {
                            k: v.detach().cpu()
                            for k, v in policy.packer.pack_video(
                                policy_cfg, policy.frozen.video_vae, videos, targets=True
                            ).items()
                        }
                        action_packed = {
                            k: v.detach().cpu()
                            for k, v in policy.packer.pack_actions(
                                policy_cfg,
                                state[group_idxs].to(self._device),
                                past_actions[group_idxs].to(self._device) if past_actions is not None else None,
                                actions[group_idxs],
                            ).items()
                        }
                        kwargs_cpu, targets_cpu = packing.build_forward_kwargs(
                            video_packed,
                            action_packed,
                            {},
                            batch_video_t[group_idxs].cpu(),
                            policy.modality,
                            rng,
                            action_timesteps=batch_action_t[group_idxs].cpu(),
                            conditioning_noise_max=0.0,
                        )
                        if getattr(policy_cfg, "use_wrist_depth", False):
                            depth_packed = {
                                k: v.detach().cpu()
                                for k, v in policy._depth_conditioning(
                                    batch, group_idxs, self._device, apply_dropout=False
                                ).items()
                            }
                            kwargs_cpu.update(depth_packed)
                        group_caps = [selected_captions[i] for i in group_idxs]
                        self._batches.append((kwargs_cpu, targets_cpu, group_caps, len(group_idxs)))
        finally:
            policy.train(was_training)

        self._total = sum(count for _, _, _, count in self._batches)
        logging.info(
            f"[VAL_LOSS] {self._total} frames over {n_episodes} episode(s), "
            f"{len(self._batches)} forwards of <={batch_size} ({len(self._contexts)} unique captions)"
        )

    def _decode_camera_windows(
        self,
        val_dataset,
        root: Path,
        unique_frames: np.ndarray,
        gather_idx: np.ndarray,
        episodes_col: np.ndarray,
        timestamps_col: np.ndarray,
        video_backend: str | None,
        has_videos: bool,
    ) -> dict[str, torch.Tensor]:
        policy_cfg = self._policy_cfg
        gather_t = torch.from_numpy(gather_idx).long()
        out: dict[str, torch.Tensor] = {}

        if not has_videos:
            rows = [val_dataset[int(idx)] for idx in unique_frames.tolist()]
            for cam in policy_cfg.camera_order:
                stacked = _prepare_storage_images(torch.stack([r[cam] for r in rows]), policy_cfg)
                out[cam] = stacked[gather_t]
            return out

        ep_of_unique = episodes_col[unique_frames]
        unique_eps = np.unique(ep_of_unique)
        for cam in policy_cfg.camera_order:
            prepared_parts: list[torch.Tensor] = []
            order_parts: list[np.ndarray] = []
            for ep_idx in unique_eps.tolist():
                pos = np.flatnonzero(ep_of_unique == ep_idx)
                f_idxs = unique_frames[pos]
                ep_meta = val_dataset.meta.episodes[int(ep_idx)]
                from_ts = float(ep_meta[f"videos/{cam}/from_timestamp"])
                query_ts = [from_ts + float(timestamps_col[idx]) for idx in f_idxs.tolist()]
                video_path = root / val_dataset.meta.get_video_file_path(int(ep_idx), cam)
                decoded = decode_video_frames(
                    video_path,
                    query_ts,
                    val_dataset.tolerance_s,
                    backend=video_backend,
                    return_uint8=True,
                )
                if decoded.ndim == 3:
                    decoded = decoded[None]
                prepared_parts.append(_prepare_storage_images(decoded, policy_cfg))
                order_parts.append(pos)

            if len(prepared_parts) == 1:
                table = prepared_parts[0]
            else:
                h, w = prepared_parts[0].shape[-2:]
                table = torch.empty((len(unique_frames), 3, h, w), dtype=torch.float32)
                for part, pos in zip(prepared_parts, order_parts, strict=True):
                    table[torch.from_numpy(pos).long()] = part
            out[cam] = table[gather_t]
        return out

    @torch.no_grad()
    def __call__(self, policy) -> dict[str, float]:
        """Mean held-out actor loss, action flow MSE, and video flow MSE over the fixed sample."""
        policy_cfg = self._policy_cfg
        was_training = policy.training
        policy.eval()
        loss_actor_sum = 0.0
        action_mse_sum = 0.0
        video_mse_sum = 0.0
        try:
            for kwargs_cpu, targets_cpu, group_caps, count in self._batches:
                ctx = torch.cat([self._contexts[c] for c in group_caps], dim=0).to(self._device)
                on_device_kwargs = {k: v.to(self._device) for k, v in kwargs_cpu.items()}
                on_device_kwargs.update(packing.pack_text(ctx, VEC_DIM))
                on_device_targets = {k: v.to(self._device) for k, v in targets_cpu.items()}
                pred = policy.dit(**policy._cast_inputs(on_device_kwargs))
                losses = packing.flow_loss(
                    pred,
                    on_device_targets,
                    policy.modality,
                    policy_cfg.action_loss_weight,
                    policy_cfg.video_loss_weight,
                    reduction=policy_cfg.loss_reduction,
                    channel_weights=policy_cfg.action_channel_weights,
                )
                w = count / self._total
                loss_actor_sum += float(losses["loss"].item()) * w
                action_mse_sum += float(losses["action_mse"].item()) * w
                video_mse_sum += float(losses["video_mse"].item()) * w
        finally:
            policy.train(was_training)

        return {
            "val_loss_actor": loss_actor_sum,
            "val_action_mse": action_mse_sum,
            "val_video_mse": video_mse_sum,
        }
