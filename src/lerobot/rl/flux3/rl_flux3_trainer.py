"""Trainer seam for flux3_rl: finetune of the FLUX 3 Action base in the offline loop (actor only)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as F_vision
from torch import nn

from lerobot.policies.flux3 import Flux3Policy, make_flux3_pre_post_processors
from lerobot.policies.flux3.torque_head import FUTURE_TORQUE
from lerobot.policies.flux3.wrist_depth import WRIST_DEPTH_FRAMES, WRIST_DEPTH_GRID, wrist_depth_observation_key
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.inference import COMMAND_HISTORY, Flux3RuntimePolicy, chunk_postprocessor, state_window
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
    _idx_to_task_name,
    _install_buffer_column,
    get_offline_dataset_sources,
    resolve_task_strings,
)
from lerobot.rl.rl_trainer import Trainer
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.transition import move_transition_to_device

# Buffer columns of one frame's training window.
STATE_WINDOW = "flux3_state_window"  # [n_obs_steps, 14 or 21]
COMMAND_WINDOW = "flux3_command_window"  # [n_obs_steps + chunk_size, 7], absolute commands
TORQUE_WINDOW = "flux3_torque_window"  # [chunk_size, 7], future smoothed motor torque (t+1 .. t+chunk_size)
MISTAKE = "flux3_mistake"
SPEED = "flux3_speed"
QUALITY_HIGH = "flux3_quality_high"
QUALITY_LEVEL = "flux3_quality_level"
MOTION = "flux3_motion"
WRIST_DEPTH_ROW = "flux3_wrist_depth_row"  # int32 row(s) into Flux3Trainer depth cache


class Flux3Trainer(Trainer):
    def __init__(self) -> None:
        super().__init__()
        self._depth_chunks: list[torch.Tensor] = []
        self._depth_grid_table: torch.Tensor | None = None
        self._depth_mmaps: list[tuple[int, int, np.memmap]] = []
        self._depth_orig_hw: tuple[int, int] | None = None
        self._depth_row_offset: int = 0
        self._observed_captions: set[str] = set()
        self._vocabulary_dataset: Any = None

    def make_policy(self, cfg) -> nn.Module:
        online_enabled = bool(getattr(getattr(cfg, "online_rounds", None), "enabled", False))
        policy_cls = Flux3RuntimePolicy if online_enabled else Flux3Policy
        if cfg.policy.pretrained_path:
            saved = json.loads((Path(cfg.policy.pretrained_path) / "config.json").read_text())
            cfg.policy.normalization_stats = saved["normalization_stats"]
            return policy_cls.from_pretrained(cfg.policy.pretrained_path, config=cfg.policy).to(cfg.policy.device)
        roots = [source.root for source in get_offline_dataset_sources(cfg)]
        stats = windows.normalization_stats(
            roots,
            cfg.policy.delta_absolute_dims,
            action_representation=cfg.policy.action_representation,
            chunk_size=cfg.policy.chunk_size,
            include_velocity=cfg.policy.include_velocity,
        )
        cfg.policy.normalization_stats = stats
        for stream, q in stats.items():
            q01, q99 = np.asarray(q["q01"]), np.asarray(q["q99"])
            if q01.ndim == 2:
                logging.info(f"[FLUX3] {stream} t=0  q01 {np.round(q01[0], 2).tolist()}  q99 {np.round(q99[0], 2).tolist()}")
                logging.info(f"[FLUX3] {stream} t=-1 q01 {np.round(q01[-1], 2).tolist()}  q99 {np.round(q99[-1], 2).tolist()}")
            else:
                logging.info(f"[FLUX3] {stream} q01 {np.round(q01, 2).tolist()}")
                logging.info(f"[FLUX3] {stream} q99 {np.round(q99, 2).tolist()}")
        return policy_cls(cfg.policy).to(cfg.policy.device)

    def make_processors(self, cfg, dataset=None, is_main_process: bool = True) -> tuple:
        return make_flux3_pre_post_processors(cfg.policy)

    def sync_subtask_vocabulary(self, preprocessor, dataset, is_main_process: bool = True) -> None:
        self._vocabulary_dataset = dataset

    def freeze_model(self, policy: nn.Module, cfg) -> None:
        if hasattr(policy, "apply_freeze"):
            frozen = policy.apply_freeze()
            if frozen:
                n_total = sum(p.numel() for p in policy.parameters())
                n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
                n_frozen = n_total - n_train
                logging.info(
                    f"[FLUX3] Permanently froze {len(frozen)} DiT tensors "
                    f"({n_frozen / 1e9:.2f}B / {n_total / 1e9:.2f}B; {n_train / 1e9:.2f}B trainable)"
                )

    def get_optimizer_groups(self, policy: nn.Module, cfg) -> list[dict]:
        # one optimizer, two parameter groups: the trunk, and the fresh heads at their own rate
        return [{"name": "policy", "lr": cfg.policy.optimizer_lr, "params": policy.get_optim_params()}]

    def _gather_depth_memmap_frames(self, global_rows: np.ndarray) -> np.ndarray:
        """Gather ``[*global_rows.shape, px_h, px_w]`` uint16 frames across registered root memmaps."""
        flat = global_rows.reshape(-1)
        if not self._depth_mmaps:
            raise RuntimeError("No wrist depth memmaps prepared")
        _, _, first_mm = self._depth_mmaps[0]
        px_h, px_w = first_mm.shape[1], first_mm.shape[2]
        out = np.empty((len(flat), px_h, px_w), dtype=np.uint16)
        for lo, hi, mm in self._depth_mmaps:
            mask = (flat >= lo) & (flat < hi)
            if mask.any():
                out[mask] = mm[flat[mask] - lo]
        return out.reshape(*global_rows.shape, px_h, px_w)

    def prepare_buffer(self, buffer, cfg) -> None:
        policy_cfg = cfg.policy
        root = buffer.dataset.root
        inc_vel = policy_cfg.include_velocity
        frames = windows.read_frames(root, include_velocity=inc_vel)
        n = len(frames)
        speed = windows.speed_levels(root, n)
        subtask = buffer.complementary_info["subtask_index"][:n]
        if (speed < 0).any() or (subtask < 0).any():
            raise ValueError(
                f"{root}: {int((subtask < 0).sum())} frames without a subtask, {int((speed < 0).sum())} without a speed level"
            )
        state_arr = windows.states(frames, include_velocity=inc_vel)
        state_window_arr = windows.windows(state_arr, frames, policy_cfg.obs_offsets)
        command_window = windows.windows(
            np.stack(frames[ACTION]).astype(np.float32),
            frames,
            range(-policy_cfg.n_obs_steps, policy_cfg.chunk_size),
        )
        mistake_arr = windows.mistakes(root, n)
        _install_buffer_column(buffer, STATE_WINDOW, torch.as_tensor(state_window_arr), fill_value=0)
        _install_buffer_column(buffer, COMMAND_WINDOW, torch.as_tensor(command_window), fill_value=0)
        if getattr(policy_cfg, "predict_torque", False):
            torque_window_arr = windows.windows(
                state_arr[:, -policy_cfg.action_dim :],
                frames,
                range(1, policy_cfg.chunk_size + 1),
            )
            _install_buffer_column(buffer, TORQUE_WINDOW, torch.as_tensor(torque_window_arr), fill_value=0)
        _install_buffer_column(buffer, MISTAKE, torch.as_tensor(mistake_arr), fill_value=False)
        _install_buffer_column(buffer, SPEED, torch.as_tensor(speed))

        inc_qual = bool(getattr(policy_cfg, "caption_include_quality", False))
        inc_spd = bool(getattr(policy_cfg, "caption_include_speed", True))
        inc_mot = bool(getattr(policy_cfg, "caption_include_motion", False))
        qual_arr = windows.quality_levels(root, n) if inc_qual else None
        if qual_arr is not None:
            _install_buffer_column(buffer, QUALITY_LEVEL, torch.as_tensor(qual_arr), fill_value=1)
        mot_arr = windows.motion_levels(root, n) if inc_mot else None
        if mot_arr is not None:
            if (mot_arr < 0).any():
                raise ValueError(f"{root}: {int((mot_arr < 0).sum())} frames without a motion level")
            _install_buffer_column(buffer, MOTION, torch.as_tensor(mot_arr), fill_value=0)

        # Record observed captions in this buffer so _warm_and_offload_text_encoder warms only realized prompts
        # rather than the full (subtasks x quality x speed x 27-motion) Cartesian explosion.
        # complementary_info["task_index"] / ["subtask_index"] are remapped into the collection-wide
        # vocabulary dataset (sources[0]), not buffer.dataset's local table.
        vocab_dataset = getattr(buffer, "vocabulary_dataset", None) or self._vocabulary_dataset or buffer.dataset
        task_map = _idx_to_task_name(vocab_dataset)
        subtask_map = _idx_to_subtask_name(vocab_dataset)
        task_col = buffer.complementary_info.get("task_index")
        t_list = task_col[:n].tolist() if task_col is not None else [0] * n
        s_list = subtask.tolist()
        seen_tuples = set(
            zip(
                t_list,
                s_list,
                mistake_arr.tolist(),
                speed.tolist(),
                qual_arr.tolist() if qual_arr is not None else [None] * n,
                mot_arr.tolist() if mot_arr is not None else [None] * n,
                strict=True,
            )
        )
        for t_i, s_i, m_b, sp_i, q_i, mo_i in seen_tuples:
            task_txt = task_map.get(int(t_i), str(policy_cfg.task))
            sub_txt = subtask_map[int(s_i)]
            self._observed_captions.add(
                render_caption(
                    task_txt,
                    sub_txt,
                    bool(m_b),
                    SPEED_LEVELS[int(sp_i)],
                    quality=(QUALITY_LEVELS[int(q_i)] if inc_qual and q_i is not None else None),
                    include_speed=inc_spd,
                    motion=(MOTION_LEVELS[int(mo_i)] if inc_mot and mo_i is not None else None),
                )
            )

        if getattr(policy_cfg, "use_wrist_depth", False):
            if getattr(policy_cfg, "wrist_depth_mode", "legacy") == "rope_stem":
                mmap, frame_to_row, orig_hw = load_or_build_root_depth_frames_cache(root, policy_cfg)
                if self._depth_orig_hw is None:
                    self._depth_orig_hw = orig_hw
                win_rows = depth_window_rows(
                    frame_to_row,
                    frames["episode_index"].to_numpy(dtype=np.int64),
                    policy_cfg.wrist_depth_offsets,
                )
                lo = int(self._depth_row_offset)
                hi = lo + int(len(mmap))
                self._depth_row_offset = hi
                self._depth_mmaps.append((lo, hi, mmap))
                _install_buffer_column(buffer, WRIST_DEPTH_ROW, torch.from_numpy(win_rows) + lo, fill_value=lo)
            else:
                grids, frame_to_row = load_or_build_root_depth_cache(root, policy_cfg, device=policy_cfg.device)
                global_rows = torch.from_numpy(frame_to_row.astype(np.int32)) + int(self._depth_row_offset)
                self._depth_row_offset += int(len(grids))
                self._depth_chunks.append(grids)
                self._depth_grid_table = torch.cat(self._depth_chunks, dim=0)
                _install_buffer_column(buffer, WRIST_DEPTH_ROW, global_rows, fill_value=-1)
        buffer.use_drq = False
        if policy_cfg.conditioning == "history" and getattr(buffer, "history_offsets", None):
            expected_img_back = [-o for o in policy_cfg.image_obs_offsets[:-1]]
            for cam in policy_cfg.camera_order:
                actual_back = buffer.history_offsets.get(cam)
                if actual_back != expected_img_back:
                    raise ValueError(
                        f"Buffer history_offsets[{cam!r}]={actual_back} disagrees with "
                        f"policy image_obs_offsets lookback {expected_img_back}; update memory.history_offsets_seconds."
                    )
        # the future frames the video target keeps: +1, +1 + stride, ...
        future = [1 + k for k in range(0, policy_cfg.chunk_size, policy_cfg.future_video_stride)]
        buffer.configure_future_images(future, policy_cfg.camera_order, require_valid=True)
        if not getattr(getattr(cfg, "diverse", None), "enabled", False):
            # Stage async prefetch in CPU RAM without unused next_state frames; update_actor transfers one micro-batch at a time.
            buffer.device = "cpu"
            buffer.include_next_state = False

    def build_training_batch(
        self, raw_batch: dict, observations: dict, actions, advantage, preprocessor, dataset, cfg
    ) -> dict[str, Any]:
        info = raw_batch["complementary_info"]
        batch_size = len(info[SPEED])
        tasks = resolve_task_strings(raw_batch, dataset, cfg.policy.task, batch_size)
        subtasks = _idx_to_subtask_name(dataset)
        inc_qual = bool(getattr(cfg.policy, "caption_include_quality", False))
        inc_spd = bool(getattr(cfg.policy, "caption_include_speed", True))
        inc_mot = bool(getattr(cfg.policy, "caption_include_motion", False))
        if inc_qual and QUALITY_LEVEL in info:
            qual_list = [QUALITY_LEVELS[int(q)] for q in info[QUALITY_LEVEL].tolist()]
        elif inc_qual and QUALITY_HIGH in info:
            qual_list = ["high" if bool(q) else "neutral" for q in info[QUALITY_HIGH].tolist()]
        else:
            qual_list = [None] * batch_size
        mot_list = info[MOTION].tolist() if (inc_mot and MOTION in info) else [None] * batch_size
        batch: dict[str, Any] = {
            "task": [
                render_caption(
                    task,
                    subtasks[subtask],
                    mistake,
                    SPEED_LEVELS[speed],
                    quality=q,
                    include_speed=inc_spd,
                    motion=(MOTION_LEVELS[int(mo)] if inc_mot and mo is not None else None),
                )
                for task, subtask, mistake, speed, q, mo in zip(
                    tasks,
                    info["subtask_index"].tolist(),
                    info[MISTAKE].tolist(),
                    info[SPEED].tolist(),
                    qual_list,
                    mot_list,
                    strict=True,
                )
            ],
            OBS_STATE: info[STATE_WINDOW],
            ACTION: info[COMMAND_WINDOW],
        }
        if getattr(cfg.policy, "predict_torque", False):
            batch[FUTURE_TORQUE] = info[TORQUE_WINDOW]
        for camera in cfg.policy.camera_order:
            # the observations oldest first, then the future frames: [B, T, 3, H, W] in [0, 1]
            video = torch.cat(
                [observations[f"history.{camera}"], observations[camera][:, None], info[f"future.{camera}"]],
                dim=1,
            )
            batch[camera] = video.float() / 255
        if getattr(cfg.policy, "use_wrist_depth", False):
            dev = info[WRIST_DEPTH_ROW].device
            if getattr(cfg.policy, "wrist_depth_mode", "legacy") == "rope_stem":
                rows_np = info[WRIST_DEPTH_ROW].detach().cpu().numpy().astype(np.int64, copy=False)
                frames_u16 = self._gather_depth_memmap_frames(rows_np)
                batch[WRIST_DEPTH_FRAMES] = torch.from_numpy(frames_u16.astype(np.int32)).to(dev)
                if self._depth_orig_hw is not None:
                    batch["observation.wrist_depth_orig_hw"] = torch.tensor(
                        self._depth_orig_hw, dtype=torch.int64, device=dev
                    )
            else:
                if self._depth_grid_table is None:
                    raise RuntimeError("use_wrist_depth=True but Flux3Trainer._depth_grid_table was not prepared")
                rows = info[WRIST_DEPTH_ROW].long().cpu()
                batch[WRIST_DEPTH_GRID] = self._depth_grid_table[rows].to(dev)
        batch = preprocessor(batch)
        # a window that reaches past the end of its episode is left out of the loss
        batch["action_is_pad"] = ~info["future_visual_valid"]
        return batch

    def actor_forward(self, policy: nn.Module, batch: dict, advantage, cfg) -> dict[str, Any]:
        try:
            loss, metrics = policy.forward(batch, release_cameras=True)
        except TypeError:
            loss, metrics = policy.forward(batch)
        return {"loss_actor": loss, **metrics}

    def _collect_warm_captions(self, dataset, cfg) -> list[str]:
        tasks = sorted(set(_idx_to_task_name(dataset).values()) | {str(cfg.policy.task)})
        inc_qual = bool(getattr(cfg.policy, "caption_include_quality", False))
        inc_spd = bool(getattr(cfg.policy, "caption_include_speed", True))
        inc_mot = bool(getattr(cfg.policy, "caption_include_motion", False))
        captions = {""}
        if self._observed_captions:
            captions.update(self._observed_captions)
            eval_subs = set(getattr(cfg.policy, "eval_subtasks", None) or ())
            eval_home = getattr(cfg.policy, "eval_home_subtask", None)
            if eval_home:
                eval_subs.add(str(eval_home))
            eval_mots = {str(getattr(cfg.policy, "eval_motion", "neutral"))}
            if getattr(cfg.policy, "eval_subtask_motions", None):
                eval_mots.update(str(m) for m in cfg.policy.eval_subtask_motions)
            if getattr(cfg.policy, "eval_home_motion", None):
                eval_mots.add(str(cfg.policy.eval_home_motion))
            mot_opts = tuple(sorted(eval_mots)) if inc_mot else (None,)
            eval_spd = SPEED_LEVEL_ALIASES.get(
                str(getattr(cfg.policy, "eval_speed", "fast")),
                str(getattr(cfg.policy, "eval_speed", "fast")),
            )
            eval_qual = str(getattr(cfg.policy, "eval_quality", "high")) if inc_qual else None
            for task in tasks:
                for subtask in sorted(eval_subs):
                    for mo in mot_opts:
                        captions.add(
                            render_caption(
                                task,
                                subtask,
                                False,
                                eval_spd,
                                quality=eval_qual,
                                include_speed=inc_spd,
                                motion=mo,
                            )
                        )
        else:
            subtasks_set = set(_idx_to_subtask_name(dataset).values())
            subtasks_set.update(getattr(cfg.policy, "eval_subtasks", None) or ())
            eval_home = getattr(cfg.policy, "eval_home_subtask", None)
            if eval_home:
                subtasks_set.add(str(eval_home))
            qual_opts = QUALITY_LEVELS if inc_qual else (None,)
            spd_opts = SPEED_LEVELS if inc_spd else (SPEED_LEVELS[0],)
            mot_opts = MOTION_LEVELS if inc_mot else (None,)
            for task in tasks:
                for subtask in sorted(subtasks_set):
                    for mistake in (False, True):
                        for q_opt in qual_opts:
                            for speed in spd_opts:
                                for mo in mot_opts:
                                    captions.add(
                                        render_caption(
                                            task,
                                            subtask,
                                            mistake,
                                            speed,
                                            quality=q_opt,
                                            include_speed=inc_spd,
                                            motion=mo,
                                        )
                                    )
        return sorted(captions)

    def warm_training_policy(
        self, raw_policy: Flux3Policy, dataset, device, cfg, *, offload_now: bool = True
    ) -> None:
        target_dev = torch.device(device)
        if getattr(cfg.policy, "compile_training", False) and target_dev.type == "cuda":
            raw_policy.enable_training_compile()
        if getattr(cfg.policy, "offload_text_encoder", False) and not raw_policy.frozen.text_encoder_offloaded:
            captions = self._collect_warm_captions(dataset, cfg)
            raw_policy.warm_text_contexts(captions, target_dev)
            if offload_now:
                raw_policy.offload_text_encoder()
            stem_note = " (3072-wide frozen text stem)" if raw_policy._prestem_ctx_cache else ""
            off_note = " and offloaded text encoder/stem to CPU" if offload_now else ""
            logging.info(
                f"[FLUX3] Pre-warmed {len(captions)} captions on {target_dev}{stem_note}{off_note}"
            )

    def _warm_and_offload_text_encoder(self, raw_policy: Flux3Policy, dataset, device, cfg) -> None:
        target_dev = torch.device(device)
        captions = self._collect_warm_captions(dataset, cfg)
        raw_policy.warm_text_contexts(captions, target_dev)
        raw_policy.offload_text_encoder()
        stem_note = " + frozen text stem" if raw_policy._text_stem_offloaded else ""
        logging.info(
            f"[FLUX3] Pre-warmed {len(captions)} captions on {target_dev} and offloaded text_encoder{stem_note} to CPU"
        )

    def warm_new_captions(self, raw_policy: Flux3Policy, dataset, device, cfg) -> None:
        """Warm any newly observed online round captions into ``raw_policy._ctx_cache``."""
        if not getattr(cfg.policy, "offload_text_encoder", False):
            return
        captions = self._collect_warm_captions(dataset, cfg)
        before = len(raw_policy._ctx_cache)
        raw_policy.warm_text_contexts(captions, torch.device(device))
        added = len(raw_policy._ctx_cache) - before
        if added > 0:
            logging.info("[FLUX3] Pre-warmed %d new online caption(s) into context cache.", added)

    def update_actor(
        self, policy, optimizers, online_iter, offline_iter, preprocessor, dataset, device, cfg, **kwargs
    ) -> dict[str, Any]:
        runtime = kwargs["training_runtime"]
        steps = int(cfg.policy.gradient_accumulation_steps)
        optimizer = optimizers["policy"]
        raw_policy = runtime.unwrap_model(policy)
        if getattr(cfg.policy, "offload_text_encoder", False) and not raw_policy.frozen.text_encoder_offloaded:
            self._warm_and_offload_text_encoder(raw_policy, dataset, device, cfg)
        freeze_steps = int(getattr(cfg.policy, "scheduler_freeze_backbone_steps", 0))
        should_freeze = (
            freeze_steps > 0
            and kwargs["optimization_step"] <= freeze_steps
            and optimizer.param_groups[0]["lr"] == 0.0
            and runtime.num_processes == 1
        )
        if hasattr(raw_policy, "set_backbone_frozen") and raw_policy._backbone_frozen != should_freeze:
            raw_policy.set_backbone_frozen(should_freeze)
            state_label = "frozen (head calibration)" if should_freeze else "unfrozen (joint training)"
            logging.info(f"[FLUX3] Step {kwargs['optimization_step']}: trunk {state_label}")
        optimizer.zero_grad()
        totals = {"loss_actor": 0.0, "video_mse": 0.0, "action_mse": 0.0, "n_valid_windows": 0.0}
        for _ in range(steps):
            raw = move_transition_to_device(next(online_iter), device)
            batch = self.build_training_batch(raw, raw["state"], None, None, preprocessor, dataset, cfg)
            del raw
            out = self.actor_forward(policy, batch, None, cfg)
            del batch
            runtime.backward(out["loss_actor"] / steps)
            totals["loss_actor"] += out.pop("loss_actor").item() / steps
            for key in out:
                totals[key] = totals.get(key, 0.0) + float(out[key]) / steps
        params = [p for p in runtime.unwrap_model(policy).parameters() if p.requires_grad]
        totals["actor_grad_norm"] = runtime.clip_grad_norm_(params, cfg.policy.optimizer_grad_clip_norm).item()
        optimizer.step()
        return totals

    _CONSOLE_KEYS = (
        "loss_actor",
        "val_loss_actor",
        "action_mse",
        "val_action_mse",
        "video_mse",
        "val_video_mse",
        "torque_mse",
        "val_torque_mse",
        "val_swap_image",
        "val_swap_depth",
        "val_swap_state",
        "val_swap_velocity",
        "val_swap_torque",
        "actor_grad_norm",
        "n_valid_windows",
    )

    def log_metrics(
        self,
        training_infos: dict,
        step: int,
        aim_logger,
        _policy: nn.Module,
    ) -> None:
        parts = [
            f"{key} {training_infos[key]:.4f}"
            for key in self._CONSOLE_KEYS
            if isinstance(training_infos.get(key), (int, float))
        ]
        if parts:
            logging.info(f"[FLUX3] step={step}  " + "  ".join(parts))
        super().log_metrics(training_infos, step, aim_logger, _policy)

    # -- not part of the actor-only finetune ----------------------------------------------------------
    def update_critic(self, *_, **__):
        raise NotImplementedError("flux3_rl has no critic; set skip_critic: true")

    def update_target_networks(self, policy: nn.Module) -> None:
        pass

    # -- run time (rl/rtc_actor_runtime.py) -------------------------------------------------------------
    def make_inference_policy(self, cfg) -> nn.Module:
        return Flux3RuntimePolicy.from_pretrained(cfg.policy.pretrained_path, config=cfg.policy)

    def make_inference_processors(self, cfg) -> tuple:
        # the quantiles of the training roots, saved with the checkpoint's config
        saved = json.loads((Path(cfg.policy.pretrained_path) / "config.json").read_text())
        cfg.policy.normalization_stats = saved["normalization_stats"]
        preprocessor, postprocessor = self.make_processors(cfg)
        return preprocessor, chunk_postprocessor(postprocessor)

    def wrap_inference_postprocessor(self, postprocessor):
        return chunk_postprocessor(postprocessor)

    def build_inference_batch(self, observation: dict, task_str: str, cfg, **context) -> dict[str, Any]:
        """The training batch's inputs from the runtime's observation (batch of 1, history windows oldest first)."""
        policy_cfg = cfg.policy
        inc_vel = policy_cfg.include_velocity
        velocities = context.get("velocities") or []
        torques = context.get("torques") or []
        if not torques:  # warm-up, before the first reading
            torques = [[0.0] * policy_cfg.action_dim]
        if inc_vel and not velocities:
            velocities = [[0.0] * policy_cfg.action_dim]
        positions = torch.cat([observation[f"history.{OBS_STATE}"], observation[OBS_STATE][:, None]], dim=1)
        state = state_window(
            positions[0].float().cpu().numpy(),
            velocities,
            torques,
            policy_cfg.obs_offsets,
            include_velocity=inc_vel,
        )
        last_action = context["last_action"]
        if last_action is None:  # no command yet: the arm holds its position
            last_action = observation[OBS_STATE]
        inc_qual = bool(getattr(policy_cfg, "caption_include_quality", False))
        inc_spd = bool(getattr(policy_cfg, "caption_include_speed", True))
        inc_mot = bool(getattr(policy_cfg, "caption_include_motion", False))
        motion_str: str | None = None
        if inc_mot:
            meta = context.get("subtask_metadata") or context.get("metadata") or {}
            motion_str = str(
                meta.get("motion")
                or context.get("motion")
                or getattr(policy_cfg, "eval_motion", "neutral")
            )
        eval_spd = SPEED_LEVEL_ALIASES.get(
            str(getattr(policy_cfg, "eval_speed", "neutral")),
            str(getattr(policy_cfg, "eval_speed", "neutral")),
        )
        eval_qual = str(getattr(policy_cfg, "eval_quality", "high")) if inc_qual else None
        batch = {
            "task": [
                render_caption(
                    task_str,
                    context["subtask"],
                    False,
                    eval_spd,
                    quality=eval_qual,
                    include_speed=inc_spd,
                    motion=motion_str,
                )
            ],
            OBS_STATE: torch.as_tensor(state)[None],
            COMMAND_HISTORY: last_action.float().reshape(1, 1, -1).repeat(1, policy_cfg.n_obs_steps, 1),
        }
        for camera in policy_cfg.camera_order:
            video = torch.cat([observation[f"history.{camera}"], observation[camera][:, None]], dim=1)
            # the buffer's resize (ReplayBuffer._prepare_image_for_storage)
            batch[camera] = F_vision.resize(video[0].float(), list(policy_cfg.image_storage_size))[None]
        if getattr(policy_cfg, "use_wrist_depth", False):
            depth_key = wrist_depth_observation_key(policy_cfg)
            if depth_key not in observation:
                raise KeyError(f"use_wrist_depth=True requires {depth_key!r} in runtime observation")
            raw_d = torch.as_tensor(observation[depth_key], dtype=torch.float32)
            if raw_d.ndim == 2:
                raw_d = raw_d.unsqueeze(0)
            role = policy_cfg.wrist_depth_camera.rsplit(".", 1)[-1]
            hist_depth_key = f"history.depth.{role}.depth"
            if policy_cfg.n_wrist_depth_steps > 1 and hist_depth_key in observation:
                hist_d = torch.as_tensor(observation[hist_depth_key], dtype=torch.float32)
                if hist_d.ndim == 5 and hist_d.shape[2] == 1:
                    hist_d = hist_d.squeeze(2)
                elif hist_d.ndim == 3:
                    hist_d = hist_d.unsqueeze(0)
                cur_3d = raw_d.squeeze(1) if raw_d.ndim == 4 else raw_d
                raw_d = torch.cat([hist_d, cur_3d[:, None]], dim=1)
            batch[depth_key] = raw_d
        return context["preprocessor"](batch)

    def critic_value_for_logging(self, policy, transition, device, cfg) -> float | None:
        return None

    def push_weights(self, policy: nn.Module, parameters_queue) -> None:
        from lerobot.transport.utils import state_to_bytes
        from lerobot.utils.transition import move_state_dict_to_device

        trainable = {name: param for name, param in policy.named_parameters() if param.requires_grad}
        parameters_queue.put(state_to_bytes({"policy": move_state_dict_to_device(trainable, "cpu")}))
