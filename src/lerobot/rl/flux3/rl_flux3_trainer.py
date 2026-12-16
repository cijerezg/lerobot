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
from lerobot.policies.flux3.wrist_depth import WRIST_DEPTH_GRID, wrist_depth_observation_key
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.inference import COMMAND_HISTORY, Flux3RuntimePolicy, chunk_postprocessor, state_window
from lerobot.rl.flux3.rl_flux3 import SPEED_LEVELS, render_caption
from lerobot.rl.flux3.wrist_depth_data import load_or_build_root_depth_cache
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
STATE_WINDOW = "flux3_state_window"  # [n_obs_steps, 21]
COMMAND_WINDOW = "flux3_command_window"  # [n_obs_steps + chunk_size, 7], absolute commands
MISTAKE = "flux3_mistake"
SPEED = "flux3_speed"
QUALITY_HIGH = "flux3_quality_high"
WRIST_DEPTH_ROW = "flux3_wrist_depth_row"  # int32 row into Flux3Trainer._depth_grid_table


class Flux3Trainer(Trainer):
    def __init__(self) -> None:
        super().__init__()
        self._depth_chunks: list[torch.Tensor] = []
        self._depth_grid_table: torch.Tensor | None = None
        self._depth_row_offset: int = 0
    def make_policy(self, cfg) -> nn.Module:
        if cfg.policy.pretrained_path:
            saved = json.loads((Path(cfg.policy.pretrained_path) / "config.json").read_text())
            cfg.policy.normalization_stats = saved["normalization_stats"]
            return Flux3Policy.from_pretrained(cfg.policy.pretrained_path, config=cfg.policy).to(cfg.policy.device)
        roots = [source.root for source in get_offline_dataset_sources(cfg)]
        stats = windows.normalization_stats(
            roots,
            cfg.policy.delta_absolute_dims,
            action_representation=cfg.policy.action_representation,
            chunk_size=cfg.policy.chunk_size,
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
        return Flux3Policy(cfg.policy).to(cfg.policy.device)

    def make_processors(self, cfg, dataset=None, is_main_process: bool = True) -> tuple:
        return make_flux3_pre_post_processors(cfg.policy)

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

    def prepare_buffer(self, buffer, cfg) -> None:
        policy_cfg = cfg.policy
        root = buffer.dataset.root
        frames = windows.read_frames(root)
        n = len(frames)
        speed = windows.speed_levels(root, n)
        subtask = buffer.complementary_info["subtask_index"][:n]
        if (speed < 0).any() or (subtask < 0).any():
            raise ValueError(
                f"{root}: {int((subtask < 0).sum())} frames without a subtask, {int((speed < 0).sum())} without a speed level"
            )
        state_window = windows.windows(windows.states(frames), frames, policy_cfg.obs_offsets)
        command_window = windows.windows(
            np.stack(frames[ACTION]).astype(np.float32),
            frames,
            range(-policy_cfg.n_obs_steps, policy_cfg.chunk_size),
        )
        _install_buffer_column(buffer, STATE_WINDOW, torch.as_tensor(state_window), fill_value=0)
        _install_buffer_column(buffer, COMMAND_WINDOW, torch.as_tensor(command_window), fill_value=0)
        _install_buffer_column(buffer, MISTAKE, torch.as_tensor(windows.mistakes(root, n)), fill_value=False)
        _install_buffer_column(buffer, SPEED, torch.as_tensor(speed))
        if getattr(policy_cfg, "caption_include_quality", False):
            _install_buffer_column(buffer, QUALITY_HIGH, torch.as_tensor(windows.quality_high(root, n)), fill_value=False)
        if getattr(policy_cfg, "use_wrist_depth", False):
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
        buffer.configure_future_images(future, policy_cfg.camera_order)

    def build_training_batch(
        self, raw_batch: dict, observations: dict, actions, advantage, preprocessor, dataset, cfg
    ) -> dict[str, Any]:
        info = raw_batch["complementary_info"]
        batch_size = len(info[SPEED])
        tasks = resolve_task_strings(raw_batch, dataset, cfg.policy.task, batch_size)
        subtasks = _idx_to_subtask_name(dataset)
        inc_qual = bool(getattr(cfg.policy, "caption_include_quality", False))
        inc_spd = bool(getattr(cfg.policy, "caption_include_speed", True))
        qual_list = info[QUALITY_HIGH].tolist() if (inc_qual and QUALITY_HIGH in info) else [None] * batch_size
        batch = {
            "task": [
                render_caption(
                    task,
                    subtasks[subtask],
                    mistake,
                    SPEED_LEVELS[speed],
                    quality_high=(bool(q) if inc_qual and q is not None else None),
                    include_speed=inc_spd,
                )
                for task, subtask, mistake, speed, q in zip(
                    tasks,
                    info["subtask_index"].tolist(),
                    info[MISTAKE].tolist(),
                    info[SPEED].tolist(),
                    qual_list,
                    strict=True,
                )
            ],
            OBS_STATE: info[STATE_WINDOW],
            ACTION: info[COMMAND_WINDOW],
        }
        for camera in cfg.policy.camera_order:
            # the observations oldest first, then the future frames: [B, T, 3, H, W] in [0, 1]
            video = torch.cat(
                [observations[f"history.{camera}"], observations[camera][:, None], info[f"future.{camera}"]],
                dim=1,
            )
            batch[camera] = video.float() / 255
        if getattr(cfg.policy, "use_wrist_depth", False):
            if self._depth_grid_table is None:
                raise RuntimeError("use_wrist_depth=True but Flux3Trainer._depth_grid_table was not prepared")
            rows = info[WRIST_DEPTH_ROW].long().cpu()
            batch[WRIST_DEPTH_GRID] = self._depth_grid_table[rows].to(info[WRIST_DEPTH_ROW].device)
        batch = preprocessor(batch)
        # a window that reaches past the end of its episode is left out of the loss
        batch["action_is_pad"] = ~info["future_visual_valid"]
        return batch

    def actor_forward(self, policy: nn.Module, batch: dict, advantage, cfg) -> dict[str, Any]:
        loss, metrics = policy.forward(batch)
        return {"loss_actor": loss, **metrics}

    def _warm_and_offload_text_encoder(self, raw_policy: Flux3Policy, dataset, device, cfg) -> None:
        target_dev = torch.device(device)
        tasks = sorted(set(_idx_to_task_name(dataset).values()) | {str(cfg.policy.task)})
        subtasks_set = set(_idx_to_subtask_name(dataset).values())
        subtasks_set.update(getattr(cfg.policy, "eval_subtasks", None) or ())
        eval_home = getattr(cfg.policy, "eval_home_subtask", None)
        if eval_home:
            subtasks_set.add(str(eval_home))
        inc_qual = bool(getattr(cfg.policy, "caption_include_quality", False))
        inc_spd = bool(getattr(cfg.policy, "caption_include_speed", True))
        qual_opts = (False, True) if inc_qual else (None,)
        spd_opts = SPEED_LEVELS if inc_spd else (SPEED_LEVELS[0],)
        captions = {""}
        for task in tasks:
            for subtask in sorted(subtasks_set):
                for mistake in (False, True):
                    for q_opt in qual_opts:
                        for speed in spd_opts:
                            captions.add(
                                render_caption(
                                    task,
                                    subtask,
                                    mistake,
                                    speed,
                                    quality_high=q_opt,
                                    include_speed=inc_spd,
                                )
                            )
        for cap in sorted(captions):
            raw_policy._context(cap, target_dev)
        raw_policy.offload_text_encoder()
        logging.info(
            f"[FLUX3] Pre-warmed {len(captions)} captions on {target_dev} and offloaded text_encoder to CPU"
        )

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
                totals[key] += float(out[key]) / steps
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

    def build_inference_batch(self, observation: dict, task_str: str, cfg, **context) -> dict[str, Any]:
        """The training batch's inputs from the runtime's observation (batch of 1, history windows oldest first).

        context: preprocessor, subtask, velocities / torques (raw readings of the episode's last control steps),
        last_action (the command before now, None at the start of an episode).
        """
        policy_cfg = cfg.policy
        velocities = context["velocities"]
        torques = context["torques"]
        if not velocities:  # warm-up, before the first reading
            velocities = torques = [[0.0] * policy_cfg.action_dim]
        positions = torch.cat([observation[f"history.{OBS_STATE}"], observation[OBS_STATE][:, None]], dim=1)
        state = state_window(positions[0].float().cpu().numpy(), velocities, torques, policy_cfg.obs_offsets)
        last_action = context["last_action"]
        if last_action is None:  # no command yet: the arm holds its position
            last_action = observation[OBS_STATE]
        inc_qual = bool(getattr(policy_cfg, "caption_include_quality", False))
        inc_spd = bool(getattr(policy_cfg, "caption_include_speed", True))
        batch = {
            "task": [
                render_caption(
                    task_str,
                    context["subtask"],
                    False,
                    policy_cfg.eval_speed,
                    quality_high=(True if inc_qual else None),
                    include_speed=inc_spd,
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
            batch[depth_key] = raw_d
        return context["preprocessor"](batch)

    def critic_value_for_logging(self, policy, transition, device, cfg) -> float | None:
        return None

    def push_weights(self, policy: nn.Module, parameters_queue) -> None:
        from lerobot.transport.utils import state_to_bytes
        from lerobot.utils.transition import move_state_dict_to_device

        trainable = {name: param for name, param in policy.named_parameters() if param.requires_grad}
        parameters_queue.put(state_to_bytes({"policy": move_state_dict_to_device(trainable, "cpu")}))
