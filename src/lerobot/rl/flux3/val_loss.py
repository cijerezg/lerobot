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
from lerobot.policies.flux3.f3 import (
    VEC_DIM,
    batched_prc_audio,
    batched_prc_vid,
    packing,
    sampling,
    times_to_ids,
)
from lerobot.policies.flux3.torque_head import FUTURE_TORQUE, pack_torque_samples
from lerobot.policies.flux3.wrist_depth import WRIST_DEPTH_FRAMES, WRIST_DEPTH_GRID
from lerobot.probes.objective import flow_timestep_grid
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.inference import COMMAND_HISTORY
from lerobot.rl.flux3.rl_flux3 import (
    MOTION_LEVELS,
    QUALITY_LEVELS,
    SPEED_LEVEL_ALIASES,
    SPEED_LEVELS,
    render_caption,
)
from lerobot.rl.flux3.wrist_depth_data import (
    depth_window_rows,
    load_or_build_root_depth_cache,
    load_or_build_root_depth_frames_cache,
)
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


_SWAP_FACTORS_ORDER = ("image", "depth", "state", "velocity", "torque", "subtask", "motion", "subtask_motion")


def _parse_targeted_swap_pairs(
    spec: str,
    n_frames: int,
    stride: int,
    *,
    use_wrist_depth: bool,
    state_dim: int,
    action_dim: int,
    enabled_factors: set[str],
    caption_include_motion: bool = False,
) -> list[tuple[int, int, str]]:
    """Parse ``group=anchor:donor,...`` into targeted single-factor ``(anchor, donor, factor)`` contrasts."""
    grid = np.arange(0, n_frames, max(int(stride), 1), dtype=np.int64)
    if len(grid) == 0:
        return []

    def snap(idx: int) -> int:
        pos = int(np.searchsorted(grid, idx))
        if pos <= 0:
            return int(grid[0])
        if pos >= len(grid):
            return int(grid[-1])
        before, after = int(grid[pos - 1]), int(grid[pos])
        return before if abs(idx - before) <= abs(after - idx) else after

    def factor_supported(f: str) -> bool:
        if f == "subtask_motion":
            if not caption_include_motion:
                return False
            if enabled_factors and not (
                "subtask_motion" in enabled_factors or {"subtask", "motion"} <= enabled_factors
            ):
                return False
            return True
        if enabled_factors and f not in enabled_factors:
            return False
        if f == "depth":
            return bool(use_wrist_depth)
        if f == "velocity":
            return state_dim >= 3 * action_dim
        if f == "torque":
            return state_dim >= 2 * action_dim
        if f == "motion":
            return bool(caption_include_motion)
        return f in ("image", "state", "subtask")

    raw_pairs: list[tuple[int, int, str]] = []
    skipped_oob = 0
    for raw in spec.split(","):
        item = raw.strip()
        if not item or ":" not in item:
            continue
        if "=" in item:
            group, pair_s = item.split("=", 1)
            group = group.strip()
        else:
            group, pair_s = "image", item
        a_s, d_s = pair_s.strip().split(":", 1)
        a_i, d_i = int(a_s), int(d_s)
        if not (0 <= a_i < n_frames and 0 <= d_i < n_frames):
            skipped_oob += 1
            continue
        raw_pairs.append((snap(a_i), snap(d_i), group))

    if skipped_oob:
        logging.warning(
            f"[VAL_SWAP] Skipped {skipped_oob} input_swap_pairs outside val dataset range [0, {n_frames})"
        )

    has_explicit_depth = any(g == "depth" for _, _, g in raw_pairs)
    has_explicit_tm = any(g == "subtask_motion" for _, _, g in raw_pairs)
    contrasts: list[tuple[int, int, str]] = []
    for anchor, donor, group in raw_pairs:
        if factor_supported(group):
            contrasts.append((anchor, donor, group))
        if group == "image" and not has_explicit_depth and factor_supported("depth"):
            contrasts.append((anchor, donor, "depth"))
        if group == "subtask" and not has_explicit_tm and factor_supported("subtask_motion"):
            contrasts.append((anchor, donor, "subtask_motion"))
    return contrasts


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
        self._swap_batches: list[tuple[dict[str, torch.Tensor], list[str], list[int]]] = []
        self._swap_factor_rows: dict[str, list[tuple[int, int]]] = {}
        self._swap_num_rows: int = 0
        self._swap_video_0: torch.Tensor | None = None
        self._swap_video_ids: torch.Tensor | None = None
        self._swap_action_0: torch.Tensor | None = None
        self._swap_action_ids: torch.Tensor | None = None
        self._swap_torque_0: torch.Tensor | None = None
        self._swap_torque_ids: torch.Tensor | None = None

        policy_cfg = cfg.policy
        batch_size = int(batch_size or cfg.batch_size)
        probe_cfg = getattr(cfg, "probe_parameters", None)
        seed = int(
            getattr(probe_cfg, "random_seed", None)
            if probe_cfg is not None and getattr(probe_cfg, "random_seed", None) is not None
            else (getattr(cfg, "seed", 0) or 0)
        )

        root = Path(val_dataset.root)
        inc_vel = policy_cfg.include_velocity
        frames = windows.read_frames(root, include_velocity=inc_vel)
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

        predict_torque = bool(getattr(policy_cfg, "predict_torque", False))
        state_arr = windows.states(frames, include_velocity=inc_vel)
        state_windows = windows.windows(
            state_arr,
            frames,
            policy_cfg.obs_offsets if policy_cfg.conditioning == "history" else [0],
        )
        torque_windows = (
            windows.windows(
                state_arr[:, -policy_cfg.action_dim :],
                frames,
                range(1, policy_cfg.chunk_size + 1),
            )
            if predict_torque
            else None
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
            image_offsets = list(policy_cfg.image_obs_offsets) + future_offsets
        else:
            future_offsets = list(range(1, policy_cfg.window_frames))
            image_offsets = list(range(policy_cfg.window_frames))
        max_future = max(
            future_offsets[-1],
            policy_cfg.chunk_size if predict_torque else policy_cfg.chunk_size - 1,
        )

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
        inc_qual = bool(getattr(policy_cfg, "caption_include_quality", False))
        inc_spd = bool(getattr(policy_cfg, "caption_include_speed", True))
        inc_mot = bool(getattr(policy_cfg, "caption_include_motion", False))
        qual_flags = windows.quality_levels(root, n) if inc_qual else None
        mot_flags = windows.motion_levels(root, n) if inc_mot else None
        if mot_flags is not None and (mot_flags < 0).any():
            raise ValueError(f"{root}: {int((mot_flags < 0).sum())} frames without a motion level")
        captions_all = [
            render_caption(
                task,
                subtask_names[int(subtask_idx[idx])],
                bool(mistake[idx]),
                SPEED_LEVELS[int(speed[idx])],
                quality=(QUALITY_LEVELS[int(qual_flags[idx])] if qual_flags is not None else None),
                include_speed=inc_spd,
                motion=(MOTION_LEVELS[int(mot_flags[idx])] if mot_flags is not None else None),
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
        val_depth_frames_u16: np.ndarray | None = None
        val_depth_orig_hw: tuple[int, int] | None = None
        depth_table: torch.Tensor | None = None
        depth_mmap: np.memmap | None = None
        depth_win_rows_all: np.ndarray | None = None
        frame_to_row: np.ndarray | None = None
        is_rope_depth = getattr(policy_cfg, "wrist_depth_mode", "legacy") == "rope_stem"
        if getattr(policy_cfg, "use_wrist_depth", False):
            if is_rope_depth:
                depth_mmap, frame_to_row, val_depth_orig_hw = load_or_build_root_depth_frames_cache(root, policy_cfg)
                depth_win_rows_all = depth_window_rows(
                    frame_to_row,
                    episodes_col,
                    policy_cfg.wrist_depth_offsets,
                )
                val_depth_frames_u16 = np.asarray(depth_mmap[depth_win_rows_all[sample_indices]])
            else:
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
                    if torque_windows is not None:
                        raw_batch[FUTURE_TORQUE] = torch.as_tensor(torque_windows[idxs])
                    if val_depth_grids is not None:
                        raw_batch[WRIST_DEPTH_GRID] = val_depth_grids[start:end]
                    elif val_depth_frames_u16 is not None:
                        raw_batch[WRIST_DEPTH_FRAMES] = torch.from_numpy(
                            val_depth_frames_u16[start:end].astype(np.int32)
                        )
                        if val_depth_orig_hw is not None:
                            raw_batch["observation.wrist_depth_orig_hw"] = torch.tensor(
                                val_depth_orig_hw, dtype=torch.int64
                            )
                    batch = preprocessor(raw_batch)
                    cams = policy._cameras(batch)
                    state, past_actions = policy._conditioning_inputs(batch)
                    actions = policy._flip(batch[ACTION].float()).to(self._device)
                    torques = batch[FUTURE_TORQUE].float().to(self._device) if predict_torque else None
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
                        torque_packed = (
                            {
                                k: v.detach().cpu()
                                for k, v in packing.pack_torque_targets(policy_cfg, torques[group_idxs]).items()
                            }
                            if torques is not None
                            else None
                        )
                        kwargs_cpu, targets_cpu = packing.build_forward_kwargs(
                            video_packed,
                            action_packed,
                            {},
                            batch_video_t[group_idxs].cpu(),
                            policy.modality,
                            rng,
                            action_timesteps=batch_action_t[group_idxs].cpu(),
                            conditioning_noise_max=0.0,
                            torque=torque_packed,
                        )
                        if getattr(policy_cfg, "use_wrist_depth", False):
                            depth_packed = {
                                k: (
                                    v.to(policy.dtype_).detach().cpu()
                                    if v.is_floating_point()
                                    else v.detach().cpu()
                                )
                                for k, v in policy._depth_conditioning(
                                    batch, group_idxs, self._device, apply_dropout=False
                                ).items()
                            }
                            kwargs_cpu.update(depth_packed)
                        group_caps = [selected_captions[i] for i in group_idxs]
                        self._batches.append((kwargs_cpu, targets_cpu, group_caps, len(group_idxs)))

                self._init_quick_input_swap(
                    val_dataset=val_dataset,
                    root=root,
                    policy=policy,
                    preprocessor=preprocessor,
                    cfg=cfg,
                    probe_cfg=probe_cfg,
                    batch_size=batch_size,
                    n=n,
                    first=first,
                    last=last,
                    sched=sched,
                    subtask_idx=subtask_idx,
                    subtask_names=subtask_names,
                    mot_flags=mot_flags,
                    state_windows=state_windows,
                    command_windows=command_windows,
                    depth_table=depth_table,
                    frame_to_row=frame_to_row,
                    depth_mmap=depth_mmap,
                    depth_win_rows_all=depth_win_rows_all,
                    val_depth_orig_hw=val_depth_orig_hw,
                    episodes_col=episodes_col,
                    timestamps_col=timestamps_col,
                    video_backend=video_backend,
                    has_videos=has_videos,
                )
        finally:
            if hasattr(preprocessor, "reset"):
                preprocessor.reset()
            policy.train(was_training)

        self._total = sum(count for _, _, _, count in self._batches)
        logging.info(
            f"[VAL_LOSS] {self._total} frames over {n_episodes} episode(s), "
            f"{len(self._batches)} forwards of <={batch_size} ({len(self._contexts)} unique captions)"
        )

    def _init_quick_input_swap(
        self,
        *,
        val_dataset,
        root: Path,
        policy,
        preprocessor,
        cfg,
        probe_cfg,
        batch_size: int,
        n: int,
        first: np.ndarray,
        last: np.ndarray,
        sched: pd.DataFrame,
        subtask_idx: torch.Tensor,
        subtask_names: dict[int, str],
        mot_flags: np.ndarray | None,
        state_windows: np.ndarray,
        command_windows: np.ndarray,
        depth_table: torch.Tensor | None,
        frame_to_row: np.ndarray | None,
        depth_mmap: np.memmap | None,
        depth_win_rows_all: np.ndarray | None,
        val_depth_orig_hw: tuple[int, int] | None,
        episodes_col: np.ndarray,
        timestamps_col: np.ndarray,
        video_backend: str | None,
        has_videos: bool,
    ) -> None:
        if probe_cfg is None or not bool(getattr(probe_cfg, "enable_input_swap", False)):
            return
        pairs_spec = str(getattr(probe_cfg, "input_swap_pairs", "") or "").strip()
        if not pairs_spec:
            return

        policy_cfg = self._policy_cfg
        factors_raw = str(getattr(probe_cfg, "input_swap_factors", "") or "")
        enabled_factors = {f.strip() for f in factors_raw.split(",") if f.strip()}
        contrasts = _parse_targeted_swap_pairs(
            pairs_spec,
            n,
            int(getattr(policy_cfg, "image_stride", 1)),
            use_wrist_depth=bool(getattr(policy_cfg, "use_wrist_depth", False)),
            state_dim=int(policy_cfg.state_dim),
            action_dim=int(policy_cfg.action_dim),
            enabled_factors=enabled_factors,
            caption_include_motion=bool(getattr(policy_cfg, "caption_include_motion", False)),
        )
        if not contrasts:
            return

        unique_idxs = np.array(sorted({idx for a, d, _ in contrasts for idx in (a, d)}), dtype=np.int64)
        idx_to_local = {int(g): i for i, g in enumerate(unique_idxs.tolist())}
        m = len(unique_idxs)

        obs_img_offsets = [0] if policy_cfg.conditioning == "frame" else list(policy_cfg.image_obs_offsets)
        obs_frame_grid = np.clip(
            unique_idxs[:, None] + np.asarray(obs_img_offsets, dtype=np.int64)[None, :],
            first[unique_idxs, None],
            last[unique_idxs, None],
        )
        unique_vid_frames, inv_vid = np.unique(obs_frame_grid, return_inverse=True)
        cam_obs_videos = self._decode_camera_windows(
            val_dataset,
            root,
            unique_vid_frames,
            inv_vid.reshape(obs_frame_grid.shape),
            episodes_col,
            timestamps_col,
            video_backend,
            has_videos,
        )

        swap_task_idx = torch.as_tensor(sched["task_index"].to_numpy()[unique_idxs], dtype=torch.long)
        swap_tasks = resolve_task_strings(
            {"complementary_info": {"task_index": swap_task_idx}},
            val_dataset,
            getattr(policy_cfg, "task", ""),
            m,
        )
        raw_eval_speed = str(getattr(policy_cfg, "eval_speed", "fast"))
        eval_speed = SPEED_LEVEL_ALIASES.get(raw_eval_speed, raw_eval_speed)
        inc_qual_ev = bool(getattr(policy_cfg, "caption_include_quality", False))
        eval_qual = str(getattr(policy_cfg, "eval_quality", "high")) if inc_qual_ev else None
        inc_spd_ev = bool(getattr(policy_cfg, "caption_include_speed", True))
        inc_mot_ev = bool(getattr(policy_cfg, "caption_include_motion", False))
        eval_captions = [
            render_caption(
                task,
                subtask_names[int(subtask_idx[idx])],
                False,
                eval_speed,
                quality=eval_qual,
                include_speed=inc_spd_ev,
                motion=(
                    MOTION_LEVELS[int(mot_flags[idx])]
                    if (inc_mot_ev and mot_flags is not None)
                    else (str(getattr(policy_cfg, "eval_motion", "neutral")) if inc_mot_ev else None)
                ),
            )
            for task, idx in zip(swap_tasks, unique_idxs.tolist(), strict=True)
        ]

        state_slice = (
            state_windows[unique_idxs, 0] if policy_cfg.conditioning == "frame" else state_windows[unique_idxs]
        )
        raw_obs_batch: dict[str, object] = {
            "task": eval_captions,
            OBS_STATE: torch.as_tensor(state_slice),
            **cam_obs_videos,
        }
        if policy_cfg.conditioning == "history":
            raw_obs_batch[COMMAND_HISTORY] = torch.as_tensor(
                command_windows[unique_idxs, : policy_cfg.n_obs_steps]
            )
        if depth_table is not None and frame_to_row is not None:
            raw_obs_batch[WRIST_DEPTH_GRID] = depth_table[torch.from_numpy(frame_to_row[unique_idxs]).long()]
        elif depth_mmap is not None and depth_win_rows_all is not None:
            raw_obs_batch[WRIST_DEPTH_FRAMES] = torch.from_numpy(
                np.asarray(depth_mmap[depth_win_rows_all[unique_idxs]]).astype(np.int32)
            )
            if val_depth_orig_hw is not None:
                raw_obs_batch["observation.wrist_depth_orig_hw"] = torch.tensor(
                    val_depth_orig_hw, dtype=torch.int64
                )

        obs_batch = preprocessor(raw_obs_batch)
        cams_m = policy._cameras(obs_batch)
        if policy_cfg.conditioning == "frame":
            cams_m = cams_m[:, :, :1]
        states_m, past_m = policy._conditioning_inputs(obs_batch)
        states_cpu = states_m.detach().cpu()
        past_cpu = past_m.detach().cpu() if past_m is not None else None
        selected_eval_caps = policy._captions(obs_batch, m, training=False)

        for cap in selected_eval_caps:
            if cap not in self._contexts:
                self._contexts[cap] = policy._context(cap, self._device)[0].detach().cpu()
        guidance_v = float(policy_cfg.guidance_scale)
        guidance_a = (
            guidance_v if policy_cfg.guidance_scale_action is None else float(policy_cfg.guidance_scale_action)
        )
        if (guidance_v != 1.0 or guidance_a != 1.0) and "" not in self._contexts:
            self._contexts[""] = policy._context("", self._device)[0].detach().cpu()

        vid_cond_parts: list[dict[str, torch.Tensor]] = []
        for s in range(0, m, batch_size):
            e = min(s + batch_size, m)
            vids = torch.stack(
                [
                    packing.materialize_video(
                        cams_m[i],
                        None,
                        self._device,
                        layout=policy_cfg.camera_layout,
                        canvas_hw=policy_cfg.canvas_hw,
                    )
                    for i in range(s, e)
                ]
            )
            part = policy.packer.pack_video(policy_cfg, policy.frozen.video_vae, vids, targets=False)
            vid_cond_parts.append({k: v.detach().cpu() for k, v in part.items()})
        vid_cond_all = {
            k: torch.cat([p[k] for p in vid_cond_parts], dim=0) for k in vid_cond_parts[0]
        }

        depth_cond_all: dict[str, torch.Tensor] | None = None
        if getattr(policy_cfg, "use_wrist_depth", False):
            d_part = policy._depth_conditioning(obs_batch, list(range(m)), self._device, apply_dropout=False)
            depth_cond_all = {
                k: (v.to(policy.dtype_).detach().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in d_part.items()
            }

        ck = f"x_{policy.modality}_cond"
        d_act = int(policy_cfg.action_dim)
        row_vids: list[torch.Tensor] = []
        row_vid_ids: list[torch.Tensor] = []
        row_acts: list[torch.Tensor] = []
        row_act_ids: list[torch.Tensor] = []
        row_depths: list[torch.Tensor] = []
        row_depth_ids: list[torch.Tensor] = []
        row_caps: list[str] = []

        def append_row(v_loc: int, d_loc: int | None, st_1: torch.Tensor, pa_1: torch.Tensor | None, cap: str) -> int:
            r_idx = len(row_caps)
            row_vids.append(vid_cond_all["x_video_cond"][v_loc : v_loc + 1])
            row_vid_ids.append(vid_cond_all["x_video_cond_ids"][v_loc : v_loc + 1])
            act_p = policy.packer.pack_actions(
                policy_cfg,
                st_1.to(self._device),
                pa_1.to(self._device) if pa_1 is not None else None,
                targets=False,
            )
            row_acts.append(act_p[ck].detach().cpu())
            row_act_ids.append(act_p[f"{ck}_ids"].detach().cpu())
            if depth_cond_all is not None and d_loc is not None:
                row_depths.append(depth_cond_all["x_depth_cond"][d_loc : d_loc + 1])
                row_depth_ids.append(depth_cond_all["x_depth_cond_ids"][d_loc : d_loc + 1])
            row_caps.append(cap)
            return r_idx

        anchor_row_map: dict[int, int] = {}
        factor_rows: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for anchor, donor, factor in contrasts:
            a_loc = idx_to_local[anchor]
            d_loc = idx_to_local[donor]
            if anchor not in anchor_row_map:
                anchor_row_map[anchor] = append_row(
                    a_loc,
                    a_loc if depth_cond_all is not None else None,
                    states_cpu[a_loc : a_loc + 1],
                    past_cpu[a_loc : a_loc + 1] if past_cpu is not None else None,
                    selected_eval_caps[a_loc],
                )
            anch_r = anchor_row_map[anchor]

            v_src = d_loc if factor == "image" else a_loc
            dep_src = (d_loc if factor == "depth" else a_loc) if depth_cond_all is not None else None
            st_swap = states_cpu[a_loc : a_loc + 1].clone()
            pa_swap = past_cpu[a_loc : a_loc + 1].clone() if past_cpu is not None else None
            if factor == "state":
                st_swap[:, :, :d_act] = states_cpu[d_loc : d_loc + 1, :, :d_act]
                if pa_swap is not None and past_cpu is not None:
                    pa_swap = past_cpu[d_loc : d_loc + 1].clone()
            elif factor == "velocity":
                st_swap[:, :, d_act : 2 * d_act] = states_cpu[d_loc : d_loc + 1, :, d_act : 2 * d_act]
            elif factor == "torque":
                trq_start = 2 * d_act if int(policy_cfg.state_dim) >= 3 * d_act else d_act
                st_swap[:, :, trq_start : trq_start + d_act] = states_cpu[
                    d_loc : d_loc + 1, :, trq_start : trq_start + d_act
                ]

            swap_cap = selected_eval_caps[a_loc]
            if factor in ("subtask", "motion", "subtask_motion"):
                sub_src = donor if factor in ("subtask", "subtask_motion") else anchor
                mot_src = donor if factor in ("motion", "subtask_motion") else anchor
                swap_cap = render_caption(
                    swap_tasks[a_loc],
                    subtask_names[int(subtask_idx[sub_src])],
                    False,
                    eval_speed,
                    quality_high=(True if inc_qual_ev else None),
                    include_speed=inc_spd_ev,
                    motion=(
                        MOTION_LEVELS[int(mot_flags[mot_src])]
                        if (inc_mot_ev and mot_flags is not None)
                        else (str(getattr(policy_cfg, "eval_motion", "neutral")) if inc_mot_ev else None)
                    ),
                )
                if swap_cap not in self._contexts:
                    self._contexts[swap_cap] = policy._context(swap_cap, self._device)[0].detach().cpu()

            swap_r = append_row(v_src, dep_src, st_swap, pa_swap, swap_cap)
            factor_rows[factor].append((anch_r, swap_r))

        cap_groups: dict[int, list[int]] = defaultdict(list)
        for r_i, cap in enumerate(row_caps):
            cap_groups[int(self._contexts[cap].shape[1])].append(r_i)

        for r_idxs in cap_groups.values():
            for s in range(0, len(r_idxs), batch_size):
                sub = r_idxs[s : s + batch_size]
                cond_cpu = {
                    "x_video_cond": torch.cat([row_vids[i] for i in sub], dim=0),
                    "x_video_cond_ids": torch.cat([row_vid_ids[i] for i in sub], dim=0),
                    ck: torch.cat([row_acts[i] for i in sub], dim=0),
                    f"{ck}_ids": torch.cat([row_act_ids[i] for i in sub], dim=0),
                }
                if row_depths:
                    cond_cpu["x_depth_cond"] = torch.cat([row_depths[i] for i in sub], dim=0)
                    cond_cpu["x_depth_cond_ids"] = torch.cat([row_depth_ids[i] for i in sub], dim=0)
                self._swap_batches.append((cond_cpu, [row_caps[i] for i in sub], sub))

        n_pred = policy.packer.predicted_latent_frames(policy_cfg)
        noise_rng = torch.Generator().manual_seed(int(policy_cfg.inference_seed))
        drawn_video = torch.randn(
            1, packing.LATENT_CHANNELS, n_pred, *policy_cfg.future_latent_hw, generator=noise_rng
        )
        drawn_action = torch.randn(1, policy_cfg.action_dim, policy_cfg.chunk_size, generator=noise_rng)
        drawn_torque = (
            torch.randn(1, policy_cfg.action_dim, policy_cfg.chunk_size, generator=noise_rng)
            if bool(getattr(policy_cfg, "predict_torque", False))
            else None
        )
        x_video_0, x_video_ids = batched_prc_vid(drawn_video, policy.packer.predicted_video_times(policy_cfg, 1))
        x_video_ids = packing.future_grid_ids(policy_cfg, x_video_ids)
        x_action_0, x_action_ids = batched_prc_audio(
            drawn_action, times_to_ids(policy.packer.action_times(policy_cfg, 1))
        )

        self._swap_video_0 = x_video_0.float().cpu()
        self._swap_video_ids = x_video_ids.cpu()
        self._swap_action_0 = x_action_0.float().cpu()
        self._swap_action_ids = x_action_ids.cpu()
        if drawn_torque is not None:
            x_torque_0, x_torque_ids = pack_torque_samples(drawn_torque, policy_cfg)
            self._swap_torque_0 = x_torque_0.float().cpu()
            self._swap_torque_ids = x_torque_ids.cpu()
        self._swap_factor_rows = {f: factor_rows[f] for f in _SWAP_FACTORS_ORDER if factor_rows.get(f)}
        self._swap_num_rows = len(row_caps)

        counts_str = ", ".join(f"{f}={len(pairs)}" for f, pairs in self._swap_factor_rows.items())
        logging.info(
            f"[VAL_SWAP] Pre-packed Option-A input swap: {len(contrasts)} contrasts ({counts_str}), "
            f"{self._swap_num_rows} rows across {len(self._swap_batches)} batches of <={batch_size}"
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
        predict_torque = bool(getattr(policy_cfg, "predict_torque", False))
        was_training = policy.training
        policy.eval()
        loss_actor_sum = 0.0
        action_mse_sum = 0.0
        video_mse_sum = 0.0
        torque_mse_sum = 0.0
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
                    torque_weight=getattr(policy_cfg, "torque_loss_weight", 0.0),
                    torque_channel_weights=getattr(policy_cfg, "torque_channel_weights", None),
                )
                w = count / self._total
                loss_actor_sum += float(losses["loss"].item()) * w
                action_mse_sum += float(losses["action_mse"].item()) * w
                video_mse_sum += float(losses["video_mse"].item()) * w
                if "torque_mse" in losses:
                    torque_mse_sum += float(losses["torque_mse"].item()) * w
            swap_metrics = self._eval_quick_input_swap(policy)
        finally:
            policy.train(was_training)

        result = {
            "val_loss_actor": loss_actor_sum,
            "val_action_mse": action_mse_sum,
            "val_video_mse": video_mse_sum,
        }
        if predict_torque:
            result["val_torque_mse"] = torque_mse_sum
        result.update(swap_metrics)
        return result

    def _eval_quick_input_swap(self, policy) -> dict[str, float]:
        if (
            not self._swap_batches
            or self._swap_video_0 is None
            or self._swap_video_ids is None
            or self._swap_action_0 is None
            or self._swap_action_ids is None
        ):
            return {}

        policy_cfg = self._policy_cfg
        dev = self._device
        mdt = policy.dtype_
        m = policy.modality
        ak, ck = f"x_{m}", f"x_{m}_cond"
        act_guidance = (
            float(policy_cfg.guidance_scale)
            if policy_cfg.guidance_scale_action is None
            else float(policy_cfg.guidance_scale_action)
        )
        guidance = {
            "x_video": float(policy_cfg.guidance_scale),
            ak: act_guidance,
        }
        has_swap_torque = self._swap_torque_0 is not None and self._swap_torque_ids is not None
        if has_swap_torque:
            guidance["x_torque"] = act_guidance
        use_cfg = any(g != 1.0 for g in guidance.values())

        all_chunks = torch.empty(
            (self._swap_num_rows, policy_cfg.chunk_size, policy_cfg.action_dim), dtype=torch.float32
        )
        for cond_cpu, group_caps, row_idxs in self._swap_batches:
            b = len(row_idxs)
            flow = {
                "x_video": self._swap_video_0.expand(b, -1, -1).clone().to(dev),
                ak: self._swap_action_0.expand(b, -1, -1).clone().to(dev),
            }
            fixed: dict[str, torch.Tensor] = {
                "x_video_ids": self._swap_video_ids.expand(b, -1, -1).to(dev),
                f"{ak}_ids": self._swap_action_ids.expand(b, -1, -1).to(dev),
                "x_video_cond": cond_cpu["x_video_cond"].to(dev, mdt),
                "x_video_cond_ids": cond_cpu["x_video_cond_ids"].to(dev),
                "x_video_cond_timesteps": torch.zeros(b, cond_cpu["x_video_cond"].shape[1], device=dev),
                ck: cond_cpu[ck].to(dev, mdt),
                f"{ck}_ids": cond_cpu[f"{ck}_ids"].to(dev),
                f"{ck}_timesteps": torch.zeros(b, cond_cpu[ck].shape[1], device=dev),
                "vector": torch.zeros(b, VEC_DIM, device=dev, dtype=mdt),
            }
            if has_swap_torque and self._swap_torque_0 is not None and self._swap_torque_ids is not None:
                flow["x_torque"] = self._swap_torque_0.expand(b, -1, -1).clone().to(dev)
                fixed["x_torque_ids"] = self._swap_torque_ids.expand(b, -1, -1).to(dev)
            if "x_depth_cond" in cond_cpu:
                fixed["x_depth_cond"] = cond_cpu["x_depth_cond"].to(dev, mdt)
                fixed["x_depth_cond_ids"] = cond_cpu["x_depth_cond_ids"].to(dev)

            ctx = torch.cat([self._contexts[c] for c in group_caps], dim=0).to(dev, mdt)
            ctx_ids = packing.pack_text(ctx, VEC_DIM)["ctx_ids"]
            ctx_c = (ctx, ctx_ids)
            if use_cfg:
                uc = self._contexts[""].expand(b, -1, -1).contiguous().to(dev, mdt)
                uc_ids = packing.pack_text(uc, VEC_DIM)["ctx_ids"]
                ctx_uc = (uc, uc_ids)
            else:
                ctx_uc = None

            def _tick_to_float(val) -> float:
                return float(val) / 1000.0 if isinstance(val, torch.Tensor) and not val.is_floating_point() else float(val)

            def predict(samples: dict[str, torch.Tensor], t) -> dict[str, torch.Tensor]:
                if isinstance(t, dict):
                    t_vid = _tick_to_float(t["x_video"])
                    t_act = _tick_to_float(t[ak])
                else:
                    t_vid = t_act = _tick_to_float(t)
                timesteps = {
                    "x_video_timesteps": torch.full((b, samples["x_video"].shape[1]), t_vid, device=dev),
                    f"{ak}_timesteps": torch.full((b, policy_cfg.chunk_size), t_act, device=dev),
                }
                if "x_torque" in samples:
                    t_trq = _tick_to_float(t["x_torque"]) if isinstance(t, dict) else t_act
                    timesteps["x_torque_timesteps"] = torch.full((b, policy_cfg.chunk_size), t_trq, device=dev)
                model_in = {k: v.to(mdt) for k, v in samples.items()}
                if ctx_uc is None:
                    pred = policy.dit(
                        **model_in,
                        **fixed,
                        **timesteps,
                        ctx=ctx_c[0],
                        ctx_ids=ctx_c[1],
                        timesteps_ctx=torch.zeros(ctx_c[0].shape[:2], device=dev),
                    )
                    pred = {k: pred[k] for k in model_in}
                else:
                    pred = sampling.cfg_two_pass(policy.dit, model_in, fixed, timesteps, ctx_uc, ctx_c, guidance)
                return {k: v.float() for k, v in pred.items()}

            shift_v = float(policy_cfg.sampler_shift)
            shift_a = shift_v if policy_cfg.sampler_shift_action is None else float(policy_cfg.sampler_shift_action)
            if shift_a == shift_v:
                shift_arg: float | dict[str, float] = shift_v
            else:
                shift_arg = {"x_video": shift_v, ak: shift_a}
                if "x_torque" in flow:
                    shift_arg["x_torque"] = shift_a
            if policy_cfg.sampler == "cosmos_unipc":
                out = sampling.cosmos_unipc_order2(
                    flow, predict, n_steps=policy_cfg.num_inference_steps, shift=shift_arg
                )
            else:
                out = sampling.euler(
                    flow, predict, n_steps=policy_cfg.num_inference_steps, alpha=shift_arg
                )

            chunks = policy._flip(out[ak].float() / policy_cfg.action_scale).cpu()
            all_chunks[torch.tensor(row_idxs, dtype=torch.long)] = chunks

        metrics: dict[str, float] = {}
        for factor, row_pairs in self._swap_factor_rows.items():
            rms_vals = [
                float((all_chunks[swap_r] - all_chunks[anch_r]).square().mean().sqrt().item())
                for anch_r, swap_r in row_pairs
            ]
            metrics[f"val_swap_{factor}"] = float(np.mean(rms_vals))
        return metrics
