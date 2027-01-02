# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Round-based online rollout/correction collection + dual-buffer flow training on top of ``rl_offline``.

Architecture:
  - One resident policy + optimizer stays on GPU across the entire session (no CPU/disk weight swapping).
  - ``OnlineRoundCollector`` keeps the robot, leader arm, cameras, and Rerun connection alive across
    rounds, running ``rtc_inference_worker`` + ``rtc_env_worker`` during each collection round and
    idling safely at the parked rest pose during each gradient burst.
  - Each collection round writes a finalized ``LeRobotDataset`` root at
    ``{output_dir}/online_rounds/round_{r:03d}/raw_dataset``, converts it to a rubric-compatible
    ``annotated_dataset`` root via ``online_annotation.py``, and appends a CPU-RAM ``ReplayBuffer``
    to the ``New Buffer`` pool while keeping the disk-memmapped ``Main Buffer`` intact.
  - ``DualBufferMixer`` draws mixed micro-batches (``online_ratio`` from ``New Buffer``,
    ``1 - online_ratio`` from ``Main Buffer``) for any ``online_batch_size >= 2``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import logging
import os
import queue
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pandas as pd
import torch
from termcolor import colored
from torch import nn

from lerobot.common.train_utils import get_step_checkpoint_dir
from lerobot.datasets.diverse_actor_selection import on_canonical_roles
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.rl.buffer import BatchTransition, ReplayBuffer, concatenate_variable_dim_batch_transitions
from lerobot.rl.gym_manipulator import make_processors, make_robot_env
from lerobot.rl.inference_video import EpisodeVideos
from lerobot.rl.offline_dataset_utils import (
    OfflineDatasetSource,
    buffer_state_keys,
    get_offline_dataset_sources,
    get_offline_dataset_weights,
    load_metadata_rows,
    load_offline_dataset,
    materialize_dataset_labels,
)
from lerobot.rl.online_annotation import (
    RoundAnnotationResult,
    annotate_online_round,
    export_session_dataset_and_snippet,
    maybe_run_annotation_gate,
    reference_speed_cutpoints,
)
from lerobot.rl.online_recorder import OnlineEpisodeRecorder
from lerobot.rl.rtc_actor_runtime import (
    RTCSharedState,
    _close_robot_hardware,
    _rerun_log_worker,
    _rig_history_offsets,
    _sim_delay_steps,
    _stop_rerun_worker,
    _validate_inference_action_routing,
    rtc_env_worker,
    rtc_inference_worker,
)
from lerobot.rl.subtask_console import make_subtask_console
from lerobot.rl.utils import step_named_schedulers
from lerobot.utils.constants import TRAINING_STATE_DIR

logger = logging.getLogger(__name__)


def _concat_aligned_batches(left: BatchTransition, right: BatchTransition) -> BatchTransition:
    """Intersect ``state`` and ``next_state`` keys before variable-dim batch concatenation."""
    for field_name in ("state", "next_state"):
        left_d = left.get(field_name) or {}
        right_d = right.get(field_name) or {}
        if left_d.keys() != right_d.keys():
            shared = [k for k in left_d if k in right_d]
            left[field_name] = {k: left_d[k] for k in shared}
            right[field_name] = {k: right_d[k] for k in shared}
    return concatenate_variable_dim_batch_transitions(left, right)
@dataclasses.dataclass
class RoundCollectionOutput:
    """Raw dataset recorded during one collection round, plus operator flags."""

    round_index: int
    round_dir: Path
    raw_root: Path
    episodes_completed: int
    frames_recorded: int
    discarded_episodes: set[int]
    stop_session_requested: bool
    wall_seconds: float
    hardware_fault: bool = False


OPTIMIZER_STATE_FILENAME = "optimizer_state.pt"


def save_online_optimizer_state(
    checkpoint_dir: Path,
    *,
    step: int,
    optimizers: dict[str, torch.optim.Optimizer],
    schedulers: dict[str, Any],
    online_lr_scaled: bool,
    keep_only_latest: bool = True,
) -> Path:
    """Atomically write optimizer, RNG generator, and scheduler state for clean crash/cable resume."""
    state_dir = Path(checkpoint_dir) / TRAINING_STATE_DIR
    state_dir.mkdir(parents=True, exist_ok=True)
    dst = state_dir / OPTIMIZER_STATE_FILENAME
    tmp = state_dir / f"{OPTIMIZER_STATE_FILENAME}.tmp"
    payload = {
        "step": int(step),
        "online_lr_scaled": bool(online_lr_scaled),
        "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
        "rng_generators": {
            name: opt.generator.get_state().cpu()
            for name, opt in optimizers.items()
            if hasattr(opt, "generator") and opt.generator is not None
        },
        "schedulers": {name: sch.state_dict() for name, sch in schedulers.items() if sch is not None},
    }
    torch.save(payload, tmp)
    os.replace(tmp, dst)

    if keep_only_latest:
        ckpts_parent = Path(checkpoint_dir).resolve().parent
        cur_resolved = Path(checkpoint_dir).resolve()
        if ckpts_parent.is_dir():
            for sibling in ckpts_parent.iterdir():
                if sibling.is_symlink() or not sibling.is_dir():
                    continue
                if sibling.resolve() == cur_resolved:
                    continue
                old_opt = sibling / TRAINING_STATE_DIR / OPTIMIZER_STATE_FILENAME
                if old_opt.is_file():
                    with contextlib.suppress(OSError):
                        old_opt.unlink()
    logger.info("[ONLINE_ROUNDS] Saved optimizer & scheduler state -> %s", dst)
    return dst


def load_online_optimizer_state(
    checkpoint_dir: Path,
    *,
    optimizers: dict[str, torch.optim.Optimizer],
    schedulers: dict[str, Any],
    respect_current_schedule: bool = False,
) -> tuple[int, bool]:
    """Restore optimizer moments, stochastic-rounding RNG, scheduler state, and step from ``checkpoint_dir``.

    When ``respect_current_schedule=True`` (standalone ``rl_offline`` step extensions like 100 -> 150 -> 200),
    each scheduler keeps the newly configured ``base_lrs`` and ``lr_lambdas`` (reflecting updated
    ``offline_steps``, ``scheduler_cooldown_steps``, or ``optimizer_lr``) and recomputes each param
    group's active ``lr`` at the restored ``last_epoch``.
    """
    state_dir = Path(checkpoint_dir) / TRAINING_STATE_DIR
    opt_path = state_dir / OPTIMIZER_STATE_FILENAME
    if opt_path.is_file():
        payload = torch.load(opt_path, map_location="cpu", weights_only=False)
        saved_step = int(payload["step"])
        online_lr_scaled = bool(payload.get("online_lr_scaled", False))
        fresh_base_lrs = {
            name: list(sch.base_lrs)
            for name, sch in schedulers.items()
            if sch is not None and hasattr(sch, "base_lrs")
        }
        fresh_opt_lrs = {
            name: [float(pg["lr"]) for pg in opt.param_groups]
            for name, opt in optimizers.items()
        }
        for name, opt_sd in (payload.get("optimizers") or {}).items():
            if name in optimizers:
                optimizers[name].load_state_dict(opt_sd)
                if respect_current_schedule and name not in schedulers and name in fresh_opt_lrs:
                    for pg, lr_val in zip(optimizers[name].param_groups, fresh_opt_lrs[name], strict=False):
                        pg["lr"] = lr_val
        for name, gen_state in (payload.get("rng_generators") or {}).items():
            opt = optimizers.get(name)
            if opt is not None and hasattr(opt, "generator") and opt.generator is not None:
                opt.generator.set_state(gen_state.cpu())
        for name, sch_sd in (payload.get("schedulers") or {}).items():
            if name in schedulers and schedulers[name] is not None:
                sch = schedulers[name]
                sch.load_state_dict(sch_sd)
                if respect_current_schedule and name in fresh_base_lrs and hasattr(sch, "lr_lambdas"):
                    sch.base_lrs = fresh_base_lrs[name]
                    values = [
                        base_lr * lmbda(sch.last_epoch)
                        for lmbda, base_lr in zip(sch.lr_lambdas, sch.base_lrs, strict=False)
                    ]
                    for pg, lr_val in zip(sch.optimizer.param_groups, values, strict=False):
                        pg["lr"] = float(lr_val)
                    sch._last_lr = [float(pg["lr"]) for pg in sch.optimizer.param_groups]
        logger.info(
            "[ONLINE_ROUNDS] Restored optimizer & scheduler state from %s (step=%d, online_lr_scaled=%s).",
            opt_path,
            saved_step,
            online_lr_scaled,
        )
        return saved_step, online_lr_scaled

    step_path = state_dir / "training_state.pt"
    if step_path.is_file():
        payload = torch.load(step_path, map_location="cpu", weights_only=False)
        saved_step = int(payload.get("step", 0))
        for _ in range(saved_step):
            step_named_schedulers(schedulers, *tuple(schedulers.keys()))
        logger.warning(
            "[ONLINE_ROUNDS] No %s at %s; resumed weights & scheduler at step=%d with fresh optimizer moments.",
            OPTIMIZER_STATE_FILENAME,
            state_dir,
            saved_step,
        )
        return saved_step, False

    return 0, False


class DualBufferMixer:
    """Mixes batches between the Main Buffer (offline sources) and New Buffer (online rounds).

    Unlike ``make_combined_offline_iterator`` (which requires ``batch_size >= len(buffers)``),
    each side draws buffer assignments via multinomial sampling over its source weights, so
    small online micro-batches (e.g. ``B=8`` or ``B=16``) work across any number of offline
    roots and online rounds.
    """

    def __init__(
        self,
        offline_buffers: list[ReplayBuffer],
        offline_weights: list[float],
        *,
        online_ratio: float = 0.5,
        recency_decay: float = 1.0,
        max_online_rounds: int | None = 16,
        action_chunk_size: int = 60,
        seed: int = 42,
    ) -> None:
        if not offline_buffers:
            raise ValueError("DualBufferMixer requires at least one offline (Main) buffer.")
        if len(offline_buffers) != len(offline_weights):
            raise ValueError(
                f"Expected {len(offline_buffers)} offline weights, got {len(offline_weights)}."
            )
        self.offline_buffers = list(offline_buffers)
        self.offline_weights = [float(w) for w in offline_weights]
        self.online_ratio = float(online_ratio)
        self.recency_decay = float(recency_decay)
        self.max_online_rounds = max_online_rounds
        self.action_chunk_size = int(action_chunk_size)
        self.rng = np.random.default_rng(seed)

        self._online_entries: deque[tuple[int, ReplayBuffer, int]] = deque(
            maxlen=max_online_rounds if (max_online_rounds is not None and max_online_rounds > 0) else None
        )
        self.total_offline_sampled: int = 0
        self.total_online_sampled: int = 0

    @property
    def num_online_buffers(self) -> int:
        return len(self._online_entries)

    @property
    def total_online_frames(self) -> int:
        return sum(int(len(buf)) for _, buf, _ in self._online_entries)

    @property
    def total_online_valid_anchors(self) -> int:
        return sum(int(anchors) for _, _, anchors in self._online_entries)

    def add_online_buffer(self, round_index: int, buffer: ReplayBuffer, valid_anchors: int) -> None:
        if valid_anchors <= 0:
            raise ValueError("Cannot add an online buffer with 0 valid anchors to DualBufferMixer.")
        for pos, (r_idx, _, _) in enumerate(self._online_entries):
            if r_idx == int(round_index):
                self._online_entries[pos] = (int(round_index), buffer, int(valid_anchors))
                return
        self._online_entries.append((int(round_index), buffer, int(valid_anchors)))

    def active_round_indices(self) -> list[int]:
        return [r_idx for r_idx, _, _ in self._online_entries]

    def _online_weights(self) -> list[float]:
        n = len(self._online_entries)
        weights: list[float] = []
        for idx, (_, _, anchors) in enumerate(self._online_entries):
            age = n - 1 - idx  # 0 for newest round
            w = float(max(1, anchors)) * (self.recency_decay ** age)
            weights.append(w)
        return weights

    def _sample_pool(
        self,
        buffers: list[ReplayBuffer],
        weights: list[float],
        count: int,
    ) -> BatchTransition:
        if count <= 0:
            raise ValueError(f"Pool sample count must be positive, got {count}.")
        if len(buffers) == 1:
            return buffers[0].sample(count, action_chunk_size=self.action_chunk_size)

        probs = np.asarray(weights, dtype=np.float64)
        total = float(probs.sum())
        if total <= 0:
            probs = np.full(len(buffers), 1.0 / len(buffers), dtype=np.float64)
        else:
            probs = probs / total

        counts = self.rng.multinomial(count, probs)
        batch: BatchTransition | None = None
        for buf, k in zip(buffers, counts, strict=True):
            k_int = int(k)
            if k_int <= 0:
                continue
            part = buf.sample(k_int, action_chunk_size=self.action_chunk_size)
            batch = part if batch is None else _concat_aligned_batches(batch, part)
        assert batch is not None
        return batch

    def sample(self, batch_size: int) -> BatchTransition:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if not self._online_entries or batch_size == 1:
            self.total_offline_sampled += batch_size
            return self._sample_pool(self.offline_buffers, self.offline_weights, batch_size)

        n_online = min(batch_size - 1, max(1, round(batch_size * self.online_ratio)))
        n_offline = batch_size - n_online

        offline_batch = self._sample_pool(self.offline_buffers, self.offline_weights, n_offline)
        online_buffers = [buf for _, buf, _ in self._online_entries]
        online_batch = self._sample_pool(online_buffers, self._online_weights(), n_online)

        self.total_offline_sampled += n_offline
        self.total_online_sampled += n_online
        return _concat_aligned_batches(offline_batch, online_batch)

    def get_iterator(self, batch_size: int):
        while True:
            yield self.sample(batch_size)


class _ParkedRoundKeyWatcher:
    """Global key hook for round-level controls, active ONLY while the arm is parked between episodes."""

    def __init__(
        self,
        shared_state: RTCSharedState,
        *,
        train_now_key: str = "t",
        discard_last_key: str = "k",
        stop_session_key: str = "m",
    ) -> None:
        self.shared_state = shared_state
        self.train_now_key = (train_now_key or "").lower()
        self.discard_last_key = (discard_last_key or "").lower()
        self.stop_session_key = (stop_session_key or "").lower()
        self.train_now_event = threading.Event()
        self.stop_session_event = threading.Event()
        self._lock = threading.Lock()
        self.discarded_episodes: set[int] = set()
        self._latest_completed_ep: int | None = None
        self._listener = None

    def note_completed_episode(self, ep_idx: int) -> None:
        with self._lock:
            self._latest_completed_ep = int(ep_idx)

    def snapshot_discarded(self) -> set[int]:
        with self._lock:
            return set(self.discarded_episodes)

    def handle_char(self, char: str | None) -> None:
        if not char or self.shared_state.episode_active:
            return
        c = char.lower()
        if self.train_now_key and c == self.train_now_key:
            logger.info("[ONLINE_ROUNDS] '%s' pressed while parked -> ending collection round to start training.", c)
            self.train_now_event.set()
        elif self.stop_session_key and c == self.stop_session_key:
            logger.info("[ONLINE_ROUNDS] '%s' pressed while parked -> ending online rounds session.", c)
            self.stop_session_event.set()
            self.train_now_event.set()
        elif self.discard_last_key and c == self.discard_last_key:
            with self._lock:
                ep = self._latest_completed_ep
                if ep is None:
                    logger.info("[ONLINE_ROUNDS] '%s' pressed, but no completed episode in this round yet.", c)
                    return
                if ep in self.discarded_episodes:
                    self.discarded_episodes.remove(ep)
                    logger.info("[ONLINE_ROUNDS] Restored episode %d into New Buffer training set.", ep)
                else:
                    self.discarded_episodes.add(ep)
                    logger.info(
                        "[ONLINE_ROUNDS] Marked episode %d to SKIP training buffer (press '%s' again to restore).",
                        ep,
                        c,
                    )

    def start(self) -> None:
        try:
            from pynput import keyboard

            def _on_press(key) -> None:
                with contextlib.suppress(Exception):
                    self.handle_char(getattr(key, "char", None))

            self._listener = keyboard.Listener(on_press=_on_press)
            self._listener.start()
        except Exception as exc:
            logger.warning("[ONLINE_ROUNDS] pynput round key watcher unavailable (%s); using auto-thresholds.", exc)

    def stop(self) -> None:
        if self._listener is not None:
            with contextlib.suppress(Exception):
                self._listener.stop()
            self._listener = None


class OnlineRoundCollector:
    """Persistent robot/teleop/camera environment shared across all online collection rounds."""

    def __init__(self, cfg, trainer, device: torch.device) -> None:
        self.cfg = cfg
        self.trainer = trainer
        self.device = device
        self.online_env = None
        self.teleop_device = None
        self.env_processor = None
        self.action_processor = None
        self.rerun_enabled = bool(getattr(cfg, "use_rerun", False))
        self._rerun_initialized = False
        self._rerun_step: int = 0
        self._opened = False

    def open(self) -> None:
        if self._opened:
            return
        cfg = self.cfg
        if getattr(cfg.policy, "rtc_config", None) is None:
            cfg.policy.rtc_config = RTCConfig()
        cfg.policy.rtc_config.enabled = True

        if self.rerun_enabled and not self._rerun_initialized:
            import rerun as rr
            from lerobot.utils.visualization_utils import reset_rerun_session_state

            reset_rerun_session_state()
            os.environ.setdefault("RERUN_FLUSH_NUM_BYTES", "8000")
            if getattr(cfg, "rerun_save", False):
                rr.init("lerobot_rtc_online_rounds", spawn=False)
                rr.save(str(Path(cfg.output_dir) / "rerun.rrd"))
            else:
                memory_limit = os.getenv("LEROBOT_RERUN_MEMORY_LIMIT", "25%")
                rr.init("lerobot_rtc_online_rounds", spawn=False)
                rr.spawn(memory_limit=memory_limit)
            self._rerun_initialized = True
            self._rerun_step = 0

        send_actions_to_robot = bool(getattr(cfg, "inference_send_actions_to_robot", True))
        if not send_actions_to_robot:
            logger.warning(
                "[ONLINE_ROUNDS] SAFETY MODE: follower actions are disabled; routing actions to leader feedback."
            )
        self.online_env, self.teleop_device = make_robot_env(
            cfg=cfg.env,
            send_actions_to_robot=send_actions_to_robot,
        )
        try:
            if not send_actions_to_robot:
                _validate_inference_action_routing(self.online_env, self.teleop_device)
            self.env_processor, self.action_processor = make_processors(
                self.online_env, self.teleop_device, cfg.env, str(self.device)
            )
            if _sim_delay_steps(cfg) is not None:
                self.online_env.reset_time_s = 0.0
        except Exception:
            _close_robot_hardware(self.online_env, self.teleop_device, "ONLINE_ROUNDS_SETUP")
            self.online_env = None
            self.teleop_device = None
            raise
        self._opened = True

    def close(self) -> None:
        if not self._opened:
            return
        _close_robot_hardware(self.online_env, self.teleop_device, "ONLINE_ROUNDS")
        self.online_env = None
        self.teleop_device = None
        self._opened = False

    def _drain_stale_teleop_events(self) -> None:
        if self.teleop_device is not None and callable(getattr(self.teleop_device, "get_teleop_events", None)):
            with contextlib.suppress(Exception):
                _ = self.teleop_device.get_teleop_events()

    def collect_round(
        self,
        *,
        round_index: int,
        round_dir: Path,
        policy: nn.Module,
        preprocessor,
        inference_postprocessor,
        shutdown_event,
    ) -> RoundCollectionOutput:
        """Run RTC rollout + human intervention recording for Round ``round_index``."""
        self.open()
        cfg = self.cfg
        rounds_cfg = cfg.online_rounds
        round_dir.mkdir(parents=True, exist_ok=True)
        raw_root = round_dir / "raw_dataset"
        if raw_root.exists():
            aborted_dst = round_dir / f"raw_dataset_aborted_{int(time.time())}"
            logger.warning(
                "[ONLINE_ROUNDS] Moving stale %s from prior interrupted attempt -> %s",
                raw_root,
                aborted_dst,
            )
            shutil.move(str(raw_root), str(aborted_dst))

        # Free training gradients/activations before starting 30 Hz RTC rollout.
        for param in policy.parameters():
            param.grad = None
        policy.eval()
        if hasattr(policy, "reset"):
            policy.reset()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self._drain_stale_teleop_events()

        shared = RTCSharedState()
        shared.set_rerun_step(self._rerun_step)
        shared.running = not (shutdown_event is not None and shutdown_event.is_set())
        shared.wrap_subtasks = bool(getattr(rounds_cfg, "cycle_subtasks", True))
        shared.policy_names = [f"online_round_{round_index:03d}"]
        memory_cfg = getattr(cfg.policy, "memory", None)
        history_offsets = _rig_history_offsets(
            ReplayBuffer._normalize_history_offsets(
                memory_cfg.history_offsets(cfg.env.fps) if memory_cfg is not None else None
            ),
            cfg,
        )
        shared.configure_history(history_offsets)

        recorder = OnlineEpisodeRecorder(
            self.online_env.robot,
            root=raw_root,
            fps=cfg.env.fps,
            task=cfg.policy.task,
            depth_stride=getattr(cfg.policy, "image_stride", 1),
        )
        sim_clock = _sim_delay_steps(cfg) is not None
        videos = None
        if getattr(cfg, "record_inference_videos", False):
            videos = EpisodeVideos(
                round_dir / "videos", cfg.inference_video_views, cfg.env.fps, block=sim_clock
            )
        action_queue = ActionQueue(policy.config.rtc_config)
        subtask_console = make_subtask_console(cfg, self.trainer, preprocessor, shared)
        auto_subtasks = getattr(self.online_env.robot, "subtask_scorer", None)

        rerun_queue = queue.Queue(maxsize=2) if self.rerun_enabled else None
        rerun_thread = None
        if rerun_queue is not None:
            rerun_thread = Thread(
                target=_rerun_log_worker,
                args=(rerun_queue, shared, subtask_console.home if subtask_console is not None else None),
                daemon=True,
                name=f"rerun_round_{round_index:03d}",
            )
            rerun_thread.start()

        key_watcher = _ParkedRoundKeyWatcher(
            shared,
            train_now_key=rounds_cfg.train_now_key,
            discard_last_key=rounds_cfg.discard_last_episode_key,
            stop_session_key=rounds_cfg.stop_session_key,
        )

        policies = [(policy, preprocessor, inference_postprocessor)]
        inf_thread = Thread(
            target=rtc_inference_worker,
            args=(
                policy,
                self.trainer,
                preprocessor,
                inference_postprocessor,
                shared,
                action_queue,
                None,
                self.device,
                cfg,
                None,
            ),
            kwargs={"policies": policies},
            daemon=True,
            name=f"rtc_inf_r{round_index:03d}",
        )
        env_thread = Thread(
            target=rtc_env_worker,
            args=(
                self.online_env,
                self.env_processor,
                self.action_processor,
                action_queue,
                shared,
                self.teleop_device,
                None,
                None,
                cfg,
                inference_postprocessor,
            ),
            kwargs={
                "standalone": True,
                "policy": policy,
                "trainer": self.trainer,
                "rerun_queue": rerun_queue,
                "recorder": recorder,
                "auto_subtasks": auto_subtasks,
                "step_reward": getattr(self.online_env.robot, "step_reward", None),
                "videos": videos,
            },
            daemon=True,
            name=f"rtc_env_r{round_index:03d}",
        )

        target_frames = int(round(float(rounds_cfg.collect_seconds) * float(cfg.env.fps)))
        target_eps = rounds_cfg.episodes_per_round
        ep_frame_counts: dict[int, int] = {}
        prev_total_frames = 0
        last_seen_counter = 0
        t_round_start = time.time()

        logger.info(colored("=" * 72, "cyan", attrs=["bold"]))
        logger.info(
            colored(
                f"[ONLINE ROUND {round_index}] COLLECTION PHASE — "
                f"target={rounds_cfg.collect_seconds:.0f}s ({target_frames} frames)"
                + (f" or {target_eps} eps" if target_eps else "")
                + f" | parked keys: [{rounds_cfg.train_now_key}]=train now, "
                f"[{rounds_cfg.discard_last_episode_key}]=skip last ep, "
                f"[{rounds_cfg.stop_session_key}]=end session",
                "cyan",
                attrs=["bold"],
            )
        )
        logger.info(colored("=" * 72, "cyan", attrs=["bold"]))

        prev_cudnn_bench = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True
        hardware_fault = False
        try:
            if subtask_console is not None and auto_subtasks is None:
                subtask_console.start()
            if auto_subtasks is None:
                key_watcher.start()

            env_thread.start()
            time.sleep(0.5)
            inf_thread.start()

            while shared.running:
                if shutdown_event is not None and shutdown_event.is_set():
                    shared.running = False
                    break
                if not env_thread.is_alive():
                    logger.error(
                        "[ONLINE_ROUNDS] RTC env worker exited unexpectedly (robot/camera fault) in round %d.",
                        round_index,
                    )
                    hardware_fault = True
                    shared.running = False
                    break
                if not inf_thread.is_alive():
                    logger.error(
                        "[ONLINE_ROUNDS] RTC inference worker exited unexpectedly in round %d.",
                        round_index,
                    )
                    hardware_fault = True
                    shared.running = False
                    break
                robot_cams = getattr(getattr(self.online_env, "robot", None), "cameras", None)
                if isinstance(robot_cams, dict):
                    dead_cam = next(
                        (
                            cname
                            for cname, cam in robot_cams.items()
                            if getattr(cam, "is_connected", False)
                            and getattr(cam, "thread", None) is not None
                            and not cam.thread.is_alive()
                        ),
                        None,
                    )
                    if dead_cam is not None:
                        logger.error(
                            "[ONLINE_ROUNDS] Camera %r background read thread died in round %d.",
                            dead_cam,
                            round_index,
                        )
                        hardware_fault = True
                        shared.running = False
                        break

                # Track newly saved & parked episodes only AFTER shared.episode_counter increments
                # (which occurs in rtc_env_worker after _return_to_rest + recorder.save_episode).
                cur_counter = int(shared.episode_counter)
                if not shared.episode_active and cur_counter > last_seen_counter:
                    total_now = (
                        int(recorder.dataset.meta.total_frames)
                        if recorder.dataset is not None
                        else prev_total_frames
                    )
                    for ep_i in range(last_seen_counter, cur_counter):
                        # When 1 episode finishes per tick, exact delta is this episode's length.
                        ep_len = max(0, total_now - prev_total_frames) if ep_i == cur_counter - 1 else 0
                        ep_frame_counts[ep_i] = ep_len
                        key_watcher.note_completed_episode(ep_i)
                    prev_total_frames = total_now
                    last_seen_counter = cur_counter

                    discarded = key_watcher.snapshot_discarded()
                    kept_eps = cur_counter - len(discarded)
                    kept_frames = sum(n_f for ep_i, n_f in ep_frame_counts.items() if ep_i not in discarded)
                    logger.info(
                        "[ONLINE ROUND %d] Parked after episode %d: kept=%d eps, %.1fs (%d/%d frames).",
                        round_index,
                        cur_counter - 1,
                        kept_eps,
                        kept_frames / max(1.0, float(cfg.env.fps)),
                        kept_frames,
                        target_frames,
                    )

                if not shared.episode_active:
                    discarded = key_watcher.snapshot_discarded()
                    kept_eps = last_seen_counter - len(discarded)
                    kept_frames = sum(n_f for ep_i, n_f in ep_frame_counts.items() if ep_i not in discarded)

                    hit_time = target_frames > 0 and kept_frames >= target_frames and kept_eps >= 1
                    hit_eps = target_eps is not None and kept_eps >= target_eps
                    hit_manual = key_watcher.train_now_event.is_set()
                    if hit_time or hit_eps or hit_manual:
                        reason = (
                            "operator hotkey"
                            if hit_manual
                            else (f"collect_seconds ({kept_frames} frames)" if hit_time else f"episodes ({kept_eps})")
                        )
                        logger.info(
                            "[ONLINE ROUND %d] Ending collection (%s). Finalizing round dataset...",
                            round_index,
                            reason,
                        )
                        shared.running = False
                        break

                time.sleep(0.15)
        finally:
            shared.running = False
            key_watcher.stop()
            if subtask_console is not None:
                subtask_console.stop()
            inf_thread.join(timeout=5.0)
            while env_thread.is_alive():
                env_thread.join(timeout=10.0)
                if env_thread.is_alive():
                    logger.info("[ONLINE_ROUNDS] Waiting for env worker to finish parking / saving episode...")
            _stop_rerun_worker(rerun_queue, rerun_thread)
            self._rerun_step = max(self._rerun_step, shared.get_rerun_step())
            torch.backends.cudnn.benchmark = prev_cudnn_bench
            if bool(getattr(rounds_cfg, "close_hardware_between_rounds", True)) or hardware_fault:
                logger.info(
                    "[ONLINE ROUND %d] Closing cameras & parked robot hardware before annotation / GPU training.",
                    round_index,
                )
                with contextlib.suppress(Exception):
                    self.close()

        total_eps = int(recorder.dataset.meta.total_episodes) if recorder.dataset is not None else 0
        total_frames = int(recorder.dataset.meta.total_frames) if recorder.dataset is not None else 0
        return RoundCollectionOutput(
            round_index=round_index,
            round_dir=round_dir,
            raw_root=raw_root,
            episodes_completed=total_eps,
            frames_recorded=total_frames,
            discarded_episodes=key_watcher.snapshot_discarded(),
            stop_session_requested=key_watcher.stop_session_event.is_set(),
            wall_seconds=time.time() - t_round_start,
            hardware_fault=hardware_fault,
        )


def ingest_annotated_round_buffer(
    annot_result: RoundAnnotationResult,
    *,
    round_index: int,
    cfg,
    trainer,
    raw_policy: nn.Module,
    preprocessor,
    main_dataset,
    device: torch.device,
    storage_device: torch.device,
    history_offsets: dict[str, list[int]] | None,
    memory_cfg,
) -> tuple[ReplayBuffer, int] | None:
    """Load ``annot_result.annotated_root`` into a CPU-RAM ``ReplayBuffer`` ready for ``trainer.update_actor``."""
    if annot_result.annotated_root is None or annot_result.num_frames_kept <= 0:
        return None

    fallback_repo_id = str(getattr(cfg.dataset, "repo_id", None) or "local/online_round")
    source = OfflineDatasetSource(
        name=f"online_round_{round_index:03d}",
        root=str(annot_result.annotated_root),
        repo_id=fallback_repo_id,
        weight=float(max(1, annot_result.num_frames_kept)),
        normalization_source=False,
        sampling_group="online",
    )
    dataset = load_offline_dataset(cfg, source)
    state_keys = buffer_state_keys(cfg, dataset)
    buffer = ReplayBuffer.from_lerobot_dataset(
        dataset,
        device=str(device),
        state_keys=state_keys,
        storage_device=str(storage_device),
        optimize_memory=True,
        reward_normalization_constant=float(getattr(cfg.policy, "reward_normalization_constant", 1.0)),
        terminal_failure_reward=float(getattr(cfg.policy, "terminal_failure_reward", -1.0)),
        cache_dir=None,  # decode fresh videos directly into CPU-RAM uint8 buffer
        image_storage_dtype=getattr(cfg.policy, "image_storage_dtype", "uint8"),
        image_storage_size=getattr(cfg.policy, "image_storage_size", None),
        image_stride=int(getattr(cfg.policy, "image_stride", 1)),
        history_offsets=history_offsets,
        num_workers=0,  # single-process decode avoids fork() inside multi-threaded CUDA/Rerun/USB process
    )
    materialize_dataset_labels(
        buffer,
        dataset,
        main_dataset,
        source_index=10_000 + round_index,
        is_main_process=True,
        require_depth_gripper_event_labels=bool(
            getattr(getattr(cfg.policy, "depth_gripper_event_loss", None), "enabled", False)
        ),
        embodiment=source.embodiment,
        gripper_torque=getattr(cfg.policy, "gripper_torque", None),
        velocity=getattr(cfg.policy, "velocity", False),
        tip_target=getattr(cfg.policy, "tip_target", False),
    )
    buffer.dataset = dataset
    buffer.offline_source = source
    if memory_cfg is not None and memory_cfg.metadata_enabled:
        buffer.materialize_metadata(*load_metadata_rows(dataset.root))

    if on_canonical_roles(cfg.policy.input_features):
        from lerobot.rl.data_sources.diverse_integration import align_rebot_buffers, sample_spec_from_config

        buffer = align_rebot_buffers(
            [buffer],
            getattr(cfg, "diverse", None),
            sample_spec_from_config(cfg),
            is_main_process=True,
        )[0]

    critic_reward_mode = str(getattr(cfg.policy, "critic_reward_mode", "episode"))
    critic_mistake_penalty = float(getattr(cfg.policy, "critic_mistake_penalty", 0.0))
    buffer.configure_critic_rewards(
        critic_reward_mode,
        critic_mistake_penalty,
        bootstrap_subtasks=bool(getattr(cfg.policy, "advantage_bootstrap_subtasks", False)),
    )
    future_cfg = getattr(cfg.policy, "future_visual_loss", None)
    if future_cfg is not None and future_cfg.enabled:
        source_fps = float(getattr(dataset, "fps", cfg.env.fps))
        offset = round(future_cfg.horizon_seconds * source_fps)
        buffer.configure_future_images(
            offset, [key for key in buffer.states if key.startswith("observation.images.")]
        )

    trainer.prepare_buffer(buffer, cfg)
    buffer.set_sample_mask(annot_result.sample_mask)

    chunk_size = int(getattr(cfg.policy, "n_action_steps", getattr(cfg.policy, "chunk_size", 60)))
    valid_anchors = buffer.count_valid_anchors(action_chunk_size=chunk_size)
    if valid_anchors <= 0:
        logger.warning(
            "[ONLINE_ROUNDS] Round %d buffer has 0 valid %d-frame anchors after sample_filter=%r; skipping ingestion.",
            round_index,
            chunk_size,
            cfg.online_rounds.sample_filter,
        )
        return None

    trainer.sync_subtask_vocabulary(preprocessor, main_dataset, is_main_process=True)
    if hasattr(trainer, "warm_new_captions"):
        trainer.warm_new_captions(raw_policy, main_dataset, device, cfg)

    logger.info(
        "[ONLINE_ROUNDS] Ingested round %d into New Buffer: %d frames, %d valid anchors (interventions=%d frames).",
        round_index,
        len(buffer),
        valid_anchors,
        annot_result.num_intervention_frames,
    )
    return buffer, valid_anchors


def _scale_optimizer_and_scheduler_lrs(
    optimizers: dict[str, torch.optim.Optimizer],
    schedulers: dict[str, Any],
    scale: float,
) -> None:
    if abs(scale - 1.0) < 1e-8:
        return
    for name, opt in optimizers.items():
        for group in opt.param_groups:
            group["lr"] = float(group["lr"]) * scale
            if "initial_lr" in group:
                group["initial_lr"] = float(group["initial_lr"]) * scale
        sched = schedulers.get(name)
        if sched is not None and hasattr(sched, "base_lrs"):
            sched.base_lrs = [float(lr) * scale for lr in sched.base_lrs]
    logger.info("[ONLINE_ROUNDS] Scaled online optimizer/scheduler LRs by %.3fx.", scale)


def run_online_rounds(
    *,
    cfg,
    trainer,
    policy: nn.Module,
    raw_policy: nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    schedulers: dict[str, Any],
    preprocessor,
    postprocessor,
    offline_buffers: list[ReplayBuffer],
    offline_dataset,
    val_loss,
    aim_logger,
    shutdown_event,
    runtime,
    optimization_step: int,
    save_checkpoint_fn,
    online_lr_already_scaled: bool = False,
) -> int:
    """Execute alternating online rollout rounds and dual-buffer flow-loss gradient bursts."""
    if runtime.num_processes != 1:
        raise ValueError("online_rounds requires single-process execution (num_processes == 1).")
    if not bool(getattr(cfg, "skip_critic", True)):
        raise ValueError("online_rounds flow-loss training requires skip_critic: true.")

    rounds_cfg = cfg.online_rounds
    device = runtime.device
    storage_device = torch.device(cfg.policy.storage_device)
    output_dir = Path(cfg.output_dir)
    rounds_root = output_dir / "online_rounds"
    rounds_root.mkdir(parents=True, exist_ok=True)

    memory_cfg = getattr(cfg.policy, "memory", None)
    history_offsets = memory_cfg.history_offsets(cfg.env.fps) if memory_cfg is not None else None
    chunk_size = int(getattr(cfg.policy, "n_action_steps", getattr(cfg.policy, "chunk_size", 60)))

    offline_roots = [s.root for s in get_offline_dataset_sources(cfg) if s.root]
    speed_cuts = reference_speed_cutpoints(offline_roots)

    mixer = DualBufferMixer(
        offline_buffers=offline_buffers,
        offline_weights=get_offline_dataset_weights(cfg),
        online_ratio=rounds_cfg.online_ratio,
        recency_decay=rounds_cfg.recency_decay,
        max_online_rounds=rounds_cfg.max_online_rounds_in_memory,
        action_chunk_size=chunk_size,
        seed=int(cfg.seed or 42) + 7919,
    )

    online_batch_size = int(rounds_cfg.online_batch_size or cfg.batch_size)
    orig_grad_accum = int(getattr(cfg.policy, "gradient_accumulation_steps", 1))
    online_grad_accum = int(rounds_cfg.online_gradient_accumulation_steps or orig_grad_accum)
    clip_grad_norm_value = float(getattr(cfg.policy, "optimizer_grad_clip_norm", 1.0))
    log_freq = max(1, int(cfg.log_freq))
    raw_val_loss_freq = getattr(cfg, "val_loss_freq", None)
    val_loss_freq = int(raw_val_loss_freq) if raw_val_loss_freq is not None else log_freq

    if not online_lr_already_scaled:
        _scale_optimizer_and_scheduler_lrs(optimizers, schedulers, float(rounds_cfg.online_lr_scale))
    online_lr_scaled = True
    inference_postprocessor = trainer.wrap_inference_postprocessor(postprocessor)

    annotated_round_roots: list[Path] = []
    round_records: dict[int, tuple[RoundAnnotationResult, float]] = {}
    collector = OnlineRoundCollector(cfg=cfg, trainer=trainer, device=device)
    save_every_n = max(1, int(getattr(rounds_cfg, "save_every_n_rounds", 1)))
    save_opt_state = bool(getattr(rounds_cfg, "save_optimizer_state", True))
    keep_latest_opt = bool(getattr(rounds_cfg, "keep_only_latest_optimizer_state", True))
    last_saved_step = optimization_step

    def _save_online_checkpoint(step_now: int, *, force: bool = False) -> None:
        nonlocal last_saved_step
        if not (cfg.save_checkpoint and rounds_cfg.save_after_each_round):
            return
        last_link = output_dir / "checkpoints" / "last"
        need_weights = (step_now > last_saved_step) or (force and not last_link.exists())
        total_label = max(int(cfg.policy.offline_steps), step_now, 100_000)
        ckpt_dir = get_step_checkpoint_dir(output_dir, total_label, step_now)
        if need_weights:
            save_checkpoint_fn(
                cfg=cfg,
                step=step_now,
                total_steps=total_label,
                policy=raw_policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
            )
            trainer.save_training_state(ckpt_dir / TRAINING_STATE_DIR)
            last_saved_step = step_now
        elif force and last_link.exists():
            ckpt_dir = last_link.resolve()

        if save_opt_state and (need_weights or (force and not (ckpt_dir / TRAINING_STATE_DIR / OPTIMIZER_STATE_FILENAME).is_file())):
            save_online_optimizer_state(
                ckpt_dir,
                step=step_now,
                optimizers=optimizers,
                schedulers=schedulers,
                online_lr_scaled=online_lr_scaled,
                keep_only_latest=keep_latest_opt,
            )
        if need_weights:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def _annot_mtime(root: Path) -> float:
        sw = root / "meta" / "subtask_windows.json"
        return sw.stat().st_mtime if sw.is_file() else 0.0

    def _load_existing_annotated_root(r_idx: int, annot_dir: Path, raw_dir: Path) -> RoundAnnotationResult:
        info_prev = json.loads((annot_dir / "meta" / "info.json").read_text())
        n_prev = int(info_prev["total_frames"])
        n_eps = int(info_prev.get("total_episodes", 1))
        mk_prev = pd.read_parquet(annot_dir / "meta" / "mistakes.parquet")
        mk_flags = np.zeros(n_prev, dtype=bool)
        for row in mk_prev.itertuples():
            mk_flags[int(row.from_index) : int(row.to_index)] = True
        mask = np.ones(n_prev, dtype=bool) if rounds_cfg.sample_filter == "all" else (~mk_flags)
        return RoundAnnotationResult(
            raw_root=raw_dir,
            annotated_root=annot_dir,
            sample_mask=mask,
            num_episodes_raw=n_eps,
            num_episodes_kept=n_eps,
            num_frames_raw=n_prev,
            num_frames_kept=n_prev,
            num_intervention_frames=0,
            num_mistake_frames=int(mk_flags.sum()),
            num_high_quality_frames=0,
            num_mask_eligible_frames=int(mask.sum()),
            subtasks_seen=[],
        )

    start_round_idx = 1
    if bool(getattr(rounds_cfg, "resume_from_last", False)):
        for r_dir in sorted(rounds_root.glob("round_*")):
            if not (r_dir.is_dir() and (r_dir / "round_summary.json").is_file()):
                continue
            try:
                r_num = int(r_dir.name.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            annot_dir = r_dir / "annotated_dataset"
            if (annot_dir / "meta" / "info.json").is_file():
                prev_res = _load_existing_annotated_root(r_num, annot_dir, r_dir / "raw_dataset")
                ing_prev = ingest_annotated_round_buffer(
                    prev_res,
                    round_index=r_num,
                    cfg=cfg,
                    trainer=trainer,
                    raw_policy=raw_policy,
                    preprocessor=preprocessor,
                    main_dataset=offline_dataset,
                    device=device,
                    storage_device=storage_device,
                    history_offsets=history_offsets,
                    memory_cfg=memory_cfg,
                )
                if ing_prev is not None:
                    mixer.add_online_buffer(r_num, ing_prev[0], ing_prev[1])
                    round_records[r_num] = (prev_res, _annot_mtime(annot_dir))
                    annotated_round_roots.append(annot_dir)
            start_round_idx = max(start_round_idx, r_num + 1)
        logger.info(
            "[ONLINE_ROUNDS] Resumed %d completed online round(s) (%d frames, %d valid anchors); starting at round %d (step=%d).",
            mixer.num_online_buffers,
            mixer.total_online_frames,
            mixer.total_online_valid_anchors,
            start_round_idx,
            optimization_step,
        )

    def _refresh_modified_rounds() -> None:
        """Hot-reload any in-memory online round buffer whose annotated_dataset was revised on disk."""
        active = set(mixer.active_round_indices())
        refreshed = False
        for prev_r, (prev_annot, prev_mtime) in list(round_records.items()):
            if prev_r not in active or prev_annot.annotated_root is None or not prev_annot.annotated_root.is_dir():
                continue
            cur_mtime = _annot_mtime(prev_annot.annotated_root)
            if cur_mtime <= prev_mtime:
                continue
            info_now = json.loads((prev_annot.annotated_root / "meta" / "info.json").read_text())
            n_now = int(info_now["total_frames"])
            mk_now = pd.read_parquet(prev_annot.annotated_root / "meta" / "mistakes.parquet")
            mk_flags = np.zeros(n_now, dtype=bool)
            for row in mk_now.itertuples():
                mk_flags[int(row.from_index) : int(row.to_index)] = True
            new_mask = np.ones(n_now, dtype=bool) if rounds_cfg.sample_filter == "all" else (~mk_flags)
            updated_annot = dataclasses.replace(
                prev_annot,
                num_frames_kept=n_now,
                num_mistake_frames=int(mk_flags.sum()),
                num_mask_eligible_frames=int(new_mask.sum()),
                sample_mask=new_mask,
            )
            re_ingested = ingest_annotated_round_buffer(
                updated_annot,
                round_index=prev_r,
                cfg=cfg,
                trainer=trainer,
                raw_policy=raw_policy,
                preprocessor=preprocessor,
                main_dataset=offline_dataset,
                device=device,
                storage_device=storage_device,
                history_offsets=history_offsets,
                memory_cfg=memory_cfg,
            )
            if re_ingested is not None:
                mixer.add_online_buffer(prev_r, re_ingested[0], re_ingested[1])
                round_records[prev_r] = (updated_annot, cur_mtime)
                refreshed = True
                logger.info("[ONLINE_ROUNDS] Hot-reloaded revised labels for round %d into New Buffer.", prev_r)
        if refreshed and annotated_round_roots:
            with contextlib.suppress(Exception):
                export_session_dataset_and_snippet(
                    annotated_round_roots,
                    output_dir=output_dir,
                    job_name=str(cfg.job_name or "online"),
                    merge_dataset=bool(rounds_cfg.merge_session_dataset),
                )

    def _salvage_partial_round(col_out_partial: RoundCollectionOutput, r_dir: Path) -> None:
        if col_out_partial.frames_recorded <= 0 or not (col_out_partial.raw_root / "meta" / "info.json").is_file():
            return
        try:
            salvaged = annotate_online_round(
                col_out_partial.raw_root,
                r_dir / "annotated_dataset",
                cfg=cfg,
                reference_speed_cuts=speed_cuts,
                excluded_episodes=col_out_partial.discarded_episodes,
            )
            if salvaged.annotated_root is not None:
                annotated_round_roots.append(salvaged.annotated_root)
                logger.info(
                    "[ONLINE_ROUNDS] Salvaged %d recorded frames from interrupted round %d -> %s",
                    salvaged.num_frames_kept,
                    col_out_partial.round_index,
                    salvaged.annotated_root,
                )
        except Exception as exc:
            logger.warning("[ONLINE_ROUNDS] Could not auto-annotate partial round %d: %s", col_out_partial.round_index, exc)

    def _prompt_interactive_hardware_retry(round_num: int, reason: str) -> bool:
        if not bool(getattr(rounds_cfg, "interactive_hardware_retry", True)):
            return False
        if shutdown_event is not None and shutdown_event.is_set():
            return False
        if sys.stdin is None or not sys.stdin.isatty():
            return False
        prompt = (
            f"\n[ONLINE_ROUNDS] Hardware issue in round {round_num} ({reason}). "
            f"Checkpoint & optimizer state are safely saved at step={optimization_step}.\n"
            f"  -> Check/replug USB or camera cables and press ENTER to retry round {round_num} in-place, "
            f"or type 'q' + ENTER to exit cleanly: "
        )
        try:
            ans = input(prompt)
        except (EOFError, KeyboardInterrupt):
            return False
        return ans.strip().lower() not in {"q", "quit", "exit", "m"}

    try:
        round_idx = start_round_idx
        while round_idx <= int(rounds_cfg.max_rounds):
            if shutdown_event is not None and shutdown_event.is_set():
                _save_online_checkpoint(optimization_step, force=True)
                break

            round_dir = rounds_root / f"round_{round_idx:03d}"
            stale_raw = round_dir / "raw_dataset"
            if stale_raw.exists():
                aborted_dst = round_dir / f"raw_dataset_aborted_{int(time.time() * 1000)}"
                logger.warning(
                    "[ONLINE_ROUNDS] Moving stale %s from prior interrupted attempt -> %s",
                    stale_raw,
                    aborted_dst,
                )
                shutil.move(str(stale_raw), str(aborted_dst))
            try:
                col_out = collector.collect_round(
                    round_index=round_idx,
                    round_dir=round_dir,
                    policy=raw_policy,
                    preprocessor=preprocessor,
                    inference_postprocessor=inference_postprocessor,
                    shutdown_event=shutdown_event,
                )
            except Exception as exc:
                logger.error(
                    "[ONLINE_ROUNDS] Exception during round %d collection (%s). Saving emergency checkpoint at step=%d.",
                    round_idx,
                    exc,
                    optimization_step,
                )
                with contextlib.suppress(Exception):
                    collector.close()
                _save_online_checkpoint(optimization_step, force=True)
                if _prompt_interactive_hardware_retry(round_idx, str(exc)):
                    continue
                break

            if col_out.hardware_fault:
                logger.error(
                    "[ONLINE_ROUNDS] Hardware/worker fault in round %d — salvaging recorded frames and saving checkpoint at step=%d.",
                    round_idx,
                    optimization_step,
                )
                with contextlib.suppress(Exception):
                    collector.close()
                _salvage_partial_round(col_out, round_dir)
                _save_online_checkpoint(optimization_step, force=True)
                if _prompt_interactive_hardware_retry(round_idx, "camera/robot worker exited"):
                    continue
                break

            if shutdown_event is not None and shutdown_event.is_set():
                logger.info("[ONLINE_ROUNDS] Shutdown requested during round %d collection; saving checkpoint.", round_idx)
                _salvage_partial_round(col_out, round_dir)
                _save_online_checkpoint(optimization_step, force=True)
                break

            # Annotate & export this round's raw recording into a standard ReBot root on disk.
            if rounds_cfg.annotation_mode == "agy_llm":
                from lerobot.rl.online_llm_annotation import annotate_online_round_with_llm

                annot_res = annotate_online_round_with_llm(
                    col_out.raw_root,
                    round_dir=round_dir,
                    annotated_root=round_dir / "annotated_dataset",
                    cfg=cfg,
                    excluded_episodes=col_out.discarded_episodes,
                    shutdown_event=shutdown_event,
                )
            else:
                annot_res = annotate_online_round(
                    col_out.raw_root,
                    round_dir / "annotated_dataset",
                    cfg=cfg,
                    reference_speed_cuts=speed_cuts,
                    excluded_episodes=col_out.discarded_episodes,
                )
                annot_res = maybe_run_annotation_gate(
                    annot_res,
                    round_dir=round_dir,
                    cfg=cfg,
                    shutdown_event=shutdown_event,
                )
            if shutdown_event is not None and shutdown_event.is_set():
                _save_online_checkpoint(optimization_step, force=True)
                break

            ingested = ingest_annotated_round_buffer(
                annot_res,
                round_index=round_idx,
                cfg=cfg,
                trainer=trainer,
                raw_policy=raw_policy,
                preprocessor=preprocessor,
                main_dataset=offline_dataset,
                device=device,
                storage_device=storage_device,
                history_offsets=history_offsets,
                memory_cfg=memory_cfg,
            )
            if ingested is not None:
                round_buf, valid_anchors = ingested
                mixer.add_online_buffer(round_idx, round_buf, valid_anchors)
                if annot_res.annotated_root is not None:
                    round_records[round_idx] = (annot_res, _annot_mtime(annot_res.annotated_root))
                    annotated_round_roots.append(annot_res.annotated_root)
                    try:
                        export_session_dataset_and_snippet(
                            annotated_round_roots,
                            output_dir=output_dir,
                            job_name=str(cfg.job_name or "online"),
                            merge_dataset=bool(rounds_cfg.merge_session_dataset),
                        )
                    except Exception as exc:
                        logger.warning("[ONLINE_ROUNDS] Failed to update merged session dataset: %s", exc)

            _refresh_modified_rounds()

            if col_out.stop_session_requested and ingested is None:
                _save_online_checkpoint(optimization_step)
                logger.info(
                    "[ONLINE_ROUNDS] Session stop requested before recording round %d; exiting cleanly.",
                    round_idx,
                )
                break

            if mixer.num_online_buffers == 0:
                if col_out.stop_session_requested:
                    break
                logger.warning(
                    "[ONLINE_ROUNDS] New Buffer is still empty after round %d; skipping training burst.",
                    round_idx,
                )
                round_idx += 1
                continue

            # ── Gradient burst phase ──────────────────────────────────────────
            train_budget_s = (
                float(rounds_cfg.train_seconds)
                if (rounds_cfg.train_seconds is not None and rounds_cfg.train_seconds > 0)
                else None
            )
            max_steps = (
                int(rounds_cfg.max_steps_per_round)
                if rounds_cfg.max_steps_per_round is not None
                else (1_000_000 if train_budget_s is not None else int(rounds_cfg.steps_per_round))
            )

            logger.info(colored("=" * 72, "green", attrs=["bold"]))
            budget_desc = (
                f"{train_budget_s:.0f}s (~{train_budget_s / 60.0:.1f} min)"
                if train_budget_s is not None
                else f"{max_steps} steps"
            )
            logger.info(
                colored(
                    f"[ONLINE ROUND {round_idx}] TRAINING PHASE — budget={budget_desc} | "
                    f"batch={online_batch_size}x{online_grad_accum} (online_ratio={rounds_cfg.online_ratio:.2f}) | "
                    f"New Buffer={mixer.total_online_frames} frames ({mixer.total_online_valid_anchors} anchors, "
                    f"{mixer.num_online_buffers} rounds)",
                    "green",
                    attrs=["bold"],
                )
            )
            logger.info(colored("=" * 72, "green", attrs=["bold"]))

            policy.train()
            raw_policy.train()
            mixed_iter = mixer.get_iterator(batch_size=online_batch_size)
            cfg.policy.gradient_accumulation_steps = online_grad_accum

            round_steps = 0
            round_losses: list[float] = []
            t_train_start = time.time()
            try:
                while round_steps < max_steps:
                    if shutdown_event is not None and shutdown_event.is_set():
                        break
                    if (
                        train_budget_s is not None
                        and round_steps >= 1
                        and (time.time() - t_train_start) >= train_budget_s
                    ):
                        break

                    t_step = time.time()
                    training_infos = trainer.update_actor(
                        policy=policy,
                        optimizers=optimizers,
                        online_iter=mixed_iter,
                        offline_iter=None,
                        preprocessor=preprocessor,
                        dataset=offline_dataset,
                        device=device,
                        cfg=cfg,
                        dataset_repo_id=None,
                        gradient_accumulation_steps=online_grad_accum,
                        clip_grad_norm_value=clip_grad_norm_value,
                        cast_to_bf16_fn=None,
                        optimization_step=optimization_step,
                        training_runtime=runtime,
                    )
                    step_named_schedulers(schedulers, "policy", "depth")
                    dt_step = time.time() - t_step
                    step_hz = 1.0 / (dt_step + 1e-9)

                    if isinstance(training_infos.get("loss_actor"), (int, float)):
                        round_losses.append(float(training_infos["loss_actor"]))

                    is_round_first = round_steps == 0
                    should_eval_val_loss = val_loss is not None and (optimization_step % val_loss_freq == 0)
                    should_log = (
                        (optimization_step % log_freq == 0)
                        or should_eval_val_loss
                        or is_round_first
                        or (round_steps % 10 == 0)
                    )
                    if should_log:
                        training_infos["offline_buffer_size"] = sum(len(b) for b in offline_buffers)
                        training_infos["online_buffer_size"] = mixer.total_online_frames
                        training_infos["online_valid_anchors"] = mixer.total_online_valid_anchors
                        training_infos["online_round"] = round_idx
                        for group_name, scheduler in schedulers.items():
                            training_infos[f"lr/{group_name}"] = scheduler.get_last_lr()[0]
                        if group_name_opt := optimizers.get("policy"):
                            training_infos.setdefault("lr/policy", float(group_name_opt.param_groups[0]["lr"]))
                        training_infos["Optimization step"] = optimization_step
                        if should_eval_val_loss:
                            training_infos.update(val_loss(raw_policy))
                        trainer.log_metrics(
                            training_infos=training_infos,
                            step=optimization_step,
                            aim_logger=aim_logger,
                            _policy=raw_policy,
                        )

                    if aim_logger is not None:
                        aim_logger.log_dict(
                            {
                                "Optimization frequency loop [Hz]": step_hz,
                                "Online round": round_idx,
                                "Online buffer frames": mixer.total_online_frames,
                                "Optimization step": optimization_step,
                            },
                            mode="train",
                            custom_step_key="Optimization step",
                        )

                    optimization_step += 1
                    round_steps += 1
            finally:
                cfg.policy.gradient_accumulation_steps = orig_grad_accum
                # Release ~12.4 GB gradients right after the burst so VRAM is clear for next rollout / save.
                for param in raw_policy.parameters():
                    param.grad = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            train_wall_s = time.time() - t_train_start
            round_summary = {
                "round": round_idx,
                "optimization_step_end": optimization_step,
                "round_grad_steps": round_steps,
                "collect_wall_s": round(col_out.wall_seconds, 2),
                "train_wall_s": round(train_wall_s, 2),
                "loss_first": round(round_losses[0], 5) if round_losses else None,
                "loss_last": round(round_losses[-1], 5) if round_losses else None,
                "loss_mean": round(float(np.mean(round_losses)), 5) if round_losses else None,
                "online_buffer_frames": mixer.total_online_frames,
                "online_valid_anchors": mixer.total_online_valid_anchors,
                "annotation": annot_res.to_dict(),
            }
            (round_dir / "round_summary.json").write_text(json.dumps(round_summary, indent=2))
            logger.info(
                "[ONLINE ROUND %d] Finished %d grad steps in %.1fs (step=%d, loss %s -> %s).",
                round_idx,
                round_steps,
                train_wall_s,
                optimization_step,
                f"{round_losses[0]:.4f}" if round_losses else "n/a",
                f"{round_losses[-1]:.4f}" if round_losses else "n/a",
            )

            is_last_round = col_out.stop_session_requested or (round_idx == int(rounds_cfg.max_rounds))
            if round_steps > 0 and ((round_idx % save_every_n == 0) or is_last_round):
                _save_online_checkpoint(optimization_step)

            if col_out.stop_session_requested:
                logger.info("[ONLINE_ROUNDS] Session stop requested; exiting cleanly after round %d.", round_idx)
                break
            round_idx += 1
    except Exception:
        logger.exception(
            "[ONLINE_ROUNDS] Unhandled exception at step=%d; attempting emergency checkpoint save before exit.",
            optimization_step,
        )
        with contextlib.suppress(Exception):
            _save_online_checkpoint(optimization_step, force=True)
        raise
    finally:
        with contextlib.suppress(Exception):
            collector.close()
        if annotated_round_roots:
            with contextlib.suppress(Exception):
                export_session_dataset_and_snippet(
                    annotated_round_roots,
                    output_dir=output_dir,
                    job_name=str(cfg.job_name or "online"),
                    merge_dataset=bool(rounds_cfg.merge_session_dataset),
                )

    return optimization_step
