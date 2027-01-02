from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import queue
from pathlib import Path
import threading
import time
import traceback
from collections import deque
from threading import Thread

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.latency_tracker import LatencyTracker
from lerobot.processor import TransitionKey
from lerobot.rl.actor import push_transitions_to_transport_queue
from lerobot.rl.buffer import ReplayBuffer, assemble_history_windows
from lerobot.rl.inference_video import EpisodeVideos
from lerobot.rl.online_recorder import OnlineEpisodeRecorder
from lerobot.rl.gym_manipulator import (
    create_transition,
    make_processors,
    make_robot_env,
    step_env_and_process_transition,
)
from lerobot.rl.inference_utils import bound_policy_actions, convert_env_obs_to_policy_format
from lerobot.rl.queue import get_last_item_from_queue
from lerobot.rl.rl_trainer import Trainer
from lerobot.rl.subtask_console import (
    format_subtask_markdown,
    make_subtask_console,
    subtask_hud_snapshot,
)
from lerobot.rl.utils import save_video_with_critic_overlay
from lerobot.rollout.inference.rtc import _normalize_prev_actions_length
from lerobot.teleoperators.utils import TeleopEvents, TeleopFeedbackError
from lerobot.transport.utils import bytes_to_state_dict, python_object_to_bytes
from lerobot.utils.action_smoothing import apply_butterworth_filter
from lerobot.utils.constants import ACTION, OBS_IMAGES
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.gripper_torque import (
    GRIPPER_TORQUE_KEY,
    GRIPPER_TORQUE_WEIGHTS,
    gripper_torque_levels,
    smooth_gripper_torque,
)
from lerobot.utils.motor_velocity import VELOCITY_SUFFIX, VELOCITY_WEIGHTS, smooth_velocity
from lerobot.utils.random_utils import set_seed
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.transition import Transition, move_state_dict_to_device, move_transition_to_device

logger = logging.getLogger(__name__)


def _has_anchor_decode(postprocessor) -> bool:
    """True when the postprocessor contains an AnchorDecodeStep (molmoact2 anchor/delta path)."""
    return any(
        getattr(step, "_registry_name", None) == "anchor_decode"
        for step in getattr(postprocessor, "steps", [])
    )


def _action_dim(cfg) -> int:
    if hasattr(cfg.policy, "action_dim"):
        return int(cfg.policy.action_dim)
    action_feat = getattr(cfg.policy, "output_features", {}).get("action")
    if action_feat is not None and getattr(action_feat, "shape", None):
        return int(action_feat.shape[0])
    return int(next(iter(cfg.policy.output_features.values())).shape[0])


_JOINT_ORDER = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_yaw.pos", "wrist_roll.pos", "gripper.pos",
]


def _raw_joint_action(online_env, action_dim: int, device) -> torch.Tensor:
    if hasattr(online_env, "get_raw_joint_positions"):
        raw_joints = online_env.get_raw_joint_positions()
        vals = [float(raw_joints.get(k, 0.0)) for k in _JOINT_ORDER[:action_dim]]
        if len(vals) < action_dim:
            vals.extend([0.0] * (action_dim - len(vals)))
        return torch.tensor(vals, dtype=torch.float32, device=device)
    return torch.zeros(action_dim, dtype=torch.float32, device=device)


def _wait_for_first_chunk(action_queue, shared_state, fps: float, timeout_s: float = 5.0) -> None:
    """Hold the executor until the inference thread has landed a chunk. Otherwise an
    episode start, or a return from intervention, opens with one chunk latency of
    starvation steps (11 of the first 92 steps on 2026-09-04), each snapping the target
    to the raw pose."""
    deadline = time.perf_counter() + timeout_s
    while shared_state.running and action_queue.empty() and time.perf_counter() < deadline:
        time.sleep(1.0 / fps)
    if action_queue.empty():
        logger.warning("[RTC_ENV] No chunk within %.1fs; stepping with the starvation fallback.", timeout_s)


def _teleop_supports_feedback(teleop_device) -> bool:
    """Whether a teleoperator can safely receive position targets."""
    return (
        teleop_device is not None
        and bool(getattr(teleop_device, "feedback_features", {}))
        and callable(getattr(teleop_device, "send_feedback", None))
        and callable(getattr(teleop_device, "enable_torque", None))
        and callable(getattr(teleop_device, "disable_torque", None))
    )


def _validate_inference_action_routing(online_env, teleop_device) -> None:
    """Fail before episode startup unless follower actions can be routed to the leader exactly."""
    if not _teleop_supports_feedback(teleop_device):
        raise RuntimeError(
            "inference_send_actions_to_robot=false requires an actuated teleoperator with "
            "feedback_features, enable_torque(), and disable_torque()"
        )
    if not hasattr(online_env, "get_last_requested_joint_targets"):
        raise RuntimeError(
            "inference_send_actions_to_robot=false requires the real-robot RobotEnv action target path"
        )

    expected_keys = set(online_env.robot.action_features)
    feedback_keys = set(teleop_device.feedback_features)
    if feedback_keys != expected_keys:
        raise RuntimeError(
            "leader feedback joints do not exactly match follower action joints: "
            f"missing={sorted(expected_keys - feedback_keys)}, "
            f"extra={sorted(feedback_keys - expected_keys)}"
        )


def _close_robot_hardware(online_env, teleop_device, log_prefix: str) -> None:
    """Best-effort shutdown with the actuated teleoperator unloaded first."""
    try:
        if teleop_device is not None and getattr(teleop_device, "is_connected", False):
            teleop_device.disconnect()
    except Exception:
        logger.error("[%s] Teleoperator disconnect failed:\n%s", log_prefix, traceback.format_exc())
    try:
        online_env.close()
    except Exception:
        logger.error("[%s] Robot environment close failed:\n%s", log_prefix, traceback.format_exc())


_LEADER_CATCHUP_DEG_PER_S = 30.0  # 1.0 raw deg/tick at 30 Hz (ceiling is 8.0 raw deg/tick)
_LEADER_GRIPPER_STEP_MULTIPLIER = 3.0  # gripper direction scale is 6:1 follower:raw deg


def _step_leader_shadow(
    current: dict[str, float],
    target: dict[str, float],
    fps: float,
    deg_per_s: float = _LEADER_CATCHUP_DEG_PER_S,
) -> tuple[dict[str, float], bool]:
    """Advance ``current`` leader feedback pose one control tick toward ``target`` below the step ceiling."""
    base_step = max(1e-3, deg_per_s / max(float(fps), 1.0))
    next_pos: dict[str, float] = {}
    converged = True
    for key, dst in target.items():
        dst_val = float(dst)
        src_val = float(current.get(key, dst_val))
        limit = base_step * (_LEADER_GRIPPER_STEP_MULTIPLIER if key.endswith("gripper.pos") else 1.0)
        diff = dst_val - src_val
        if abs(diff) > limit:
            next_pos[key] = src_val + math.copysign(limit, diff)
            converged = False
        else:
            next_pos[key] = dst_val
    return next_pos, converged


def _current_leader_pose(teleop_device) -> dict[str, float] | None:
    """Read the leader's latest known joint pose without an extra UART poll when cached."""
    if teleop_device is None:
        return None
    cached = getattr(teleop_device, "last_action", None)
    if isinstance(cached, dict) and cached:
        return {k: float(v) for k, v in cached.items() if k.endswith(".pos")}
    getter = getattr(teleop_device, "get_action", None)
    if callable(getter):
        raw = getter()
        if isinstance(raw, dict):
            return {k: float(v) for k, v in raw.items() if k.endswith(".pos")}
    return None


def _is_relative_action_policy(cfg, policy=None) -> bool:
    p_cfg = getattr(policy, "config", None) or getattr(cfg, "policy", None)
    encoding = getattr(p_cfg, "action_encoding", None) or getattr(p_cfg, "action_representation", "absolute")
    return encoding in {"anchor", "delta"}


def _ramp_leader(teleop_device, target: dict[str, float], fps: float, deg_per_s: float = 20.0) -> None:
    """Move the actuated leader onto `target` ({joint}.pos -> follower degrees).

    Linear, one send_feedback per control tick, so the gap never reaches the driver's
    per-step ceiling (a fault, not a clip). Call after enable_torque(). Approaches the
    follower's pose before an episode; descends to the park pose after it in safety mode.
    """
    target = {k: float(v) for k, v in target.items()}
    current = {k: float(v) for k, v in teleop_device.get_action().items() if k in target}
    gap = max(abs(target[k] - current[k]) for k in current)
    steps = max(int(fps), math.ceil(fps * gap / deg_per_s))
    logger.info("[RTC_ENV] Leader ramp: largest gap %.1f deg, %.1f s", gap, steps / fps)
    for step in range(1, steps + 1):
        t = step / steps
        teleop_device.send_feedback({k: current[k] + (target[k] - current[k]) * t for k in current})
        precise_sleep(1.0 / fps)


def _return_to_rest(
    online_env,
    teleop_device,
    fps: float,
    leader_torqued: bool,
    on_step=None,
    leader_shadow_pos: dict[str, float] | None = None,
) -> None:
    """Both arms to the follower's park pose; the leader is released there.

    `on_step`, when given, gets each ramp target after the leader (the actor records the park with it).

    Follower: `park()` (freeze, descent at park_deg_per_s, arrival check); torque stays on,
    so it holds the rest pose until the next episode. The leader rides the same ramp
    through park's per-tick hook, which also keeps its feedback watchdog fed. In safety
    mode (follower not commanded) only the leader ramps. A leader that faults during the
    descent stays where the fault unloaded it; the follower still parks.
    """
    robot = online_env.robot
    leader_alive = leader_torqued
    shadow_pos = dict(leader_shadow_pos) if leader_shadow_pos is not None else None

    def feed_leader(target: dict[str, float]) -> None:
        nonlocal leader_alive, shadow_pos
        if not leader_alive:
            return
        try:
            if shadow_pos is not None:
                shadow_pos, converged = _step_leader_shadow(shadow_pos, target, fps)
                send_target = target if converged else shadow_pos
                if converged:
                    shadow_pos = None
            else:
                send_target = target
            teleop_device.send_feedback(send_target)
        except TeleopFeedbackError as error:
            leader_alive = False
            logger.error("[RTC_ENV] Leader dropped out of the descent: %s", error)

    def tick(target: dict[str, float]) -> None:
        feed_leader(target)
        if on_step is not None:
            on_step(target)

    if online_env.send_actions_to_robot:
        try:
            robot.park(on_step=tick)
        except RuntimeError:
            logger.error("[RTC_ENV] Follower did not reach the rest pose; torque stays on:\n%s", traceback.format_exc())
    elif leader_alive:
        park_pose = {f"{name}.pos": pos for name, pos in robot.config.park_pose.items()}
        try:
            _ramp_leader(teleop_device, park_pose, fps)
        except TeleopFeedbackError as error:
            logger.error("[RTC_ENV] Leader dropped out of the descent: %s", error)
    if leader_torqued:
        teleop_device.disable_torque()


def _reads_depth(cfg) -> bool:
    """The policy reads raw depth at inference: point-map tokens, tip adapter, or FLUX 3 wrist depth."""
    return (
        getattr(cfg.policy, "pointmap_config", None) is not None
        or getattr(cfg.policy, "tip_target", False)
        or bool(getattr(cfg.policy, "use_wrist_depth", False))
    )


def _obs_with_depth(policy_obs: dict, env_obs: dict, cfg) -> dict:
    """Carry raw {cam}.depth from the env observation into the inference observation under the
    canonical observation.depth.{cam} key (convert_env_obs_to_policy_format drops depth; values
    stay raw — the point-map builder consumes metric depth). Gated on what the POLICY reads
    (_reads_depth), not the camera's use_depth. Returns a shallow copy when depth is added so the caller's dict
    (also used for transition storage / episode logs) stays depth-free.
    """
    if not _reads_depth(cfg):
        return policy_obs
    depth = {
        f"observation.depth.{key[: -len('.depth')]}": val
        for key, val in env_obs.items()
        if isinstance(key, str) and key.endswith(".depth")
    }
    return {**policy_obs, **depth} if depth else policy_obs


def _rig_history_offsets(history_offsets: dict[str, list[int]] | None, cfg) -> dict[str, list[int]] | None:
    """history_keys name every canonical role; keep the ones this rig serves (the prune
    align_rebot_buffer applies to the replay). The policy side pads the absent roles."""
    merged = dict(history_offsets) if history_offsets is not None else {}
    policy_cfg = getattr(cfg, "policy", None)
    if (
        policy_cfg is not None
        and bool(getattr(policy_cfg, "use_wrist_depth", False))
        and int(getattr(policy_cfg, "n_wrist_depth_steps", 1)) > 1
    ):
        role = str(policy_cfg.wrist_depth_camera).rsplit(".", 1)[-1]
        depth_hist_key = f"depth.{role}.depth"
        if depth_hist_key not in merged:
            merged[depth_hist_key] = [-int(o) for o in policy_cfg.wrist_depth_offsets[:-1]]
    if not merged:
        return None
    env = cfg.env
    served = {env.features_map.get(key, key) for key in env.features} | {ACTION}
    for cam, camera in getattr(env.robot, "cameras", {}).items():
        if getattr(camera, "use_depth", False):
            image_key = f"{OBS_IMAGES}.{cam}"
            served.add(f"depth.{env.features_map.get(image_key, image_key).rsplit('.', 1)[-1]}.depth")
    kept = {key: offsets for key, offsets in merged.items() if key in served}
    dropped = sorted(set(merged) - set(kept))
    if dropped:
        logger.info("[RTC] no rig column for history keys %s; skipped", dropped)
    return kept or None


def _sim_delay_steps(cfg) -> int | None:
    """The sim clock's fixed RTC delay in control steps (robots/rebot_b601_sim ``inference_delay_steps``):
    the env and inference workers run in lockstep and the env executes exactly this many queued actions
    per chunk computed. None = wall clock (the hardware path)."""
    return getattr(getattr(cfg.env, "robot", None), "inference_delay_steps", None)


class RTCSharedState:
    """Thread-safe state manager for the RTC actor runtime."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_obs: dict | None = None
        self.is_intervening = False
        self.handover_epoch: int = 0
        self.pending_handover: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self.episode_active = False
        # Operator freeze (console key f): the follower holds its last target, the leader
        # holds with it, the policy idles and nothing is recorded until the next press.
        self.frozen = False
        self.contact_haptics_enabled = True
        # Resident policies (console keys o/p): the inference worker rebinds to
        # policies[active_policy] every cycle. A swap is accepted only while frozen, so
        # the unfreeze reset (policy.reset + queue clear) lands on the new model.
        self.active_policy = 0
        self.policy_names: list[str] = []
        self.history_offsets: dict[str, list[int]] | None = None
        self.history_entries: deque | None = None
        # Gripper torque of the last control steps, oldest first (the prompt level's input).
        self.gripper_torques: deque = deque(maxlen=len(GRIPPER_TORQUE_WEIGHTS))
        # Motor velocities of the last control steps, oldest first (the prompt tokens' input).
        self.velocities: deque = deque(maxlen=len(VELOCITY_WEIGHTS))
        # Torques of all motors of the last control steps, oldest first, and the last executed
        # action (None = none yet in this episode): inputs of policies that read them (flux3).
        self.torques: deque = deque(maxlen=len(VELOCITY_WEIGHTS))
        self.last_action: torch.Tensor | None = None
        # Current subtask: decoded by the high-level query, or walked by the operator
        # console through subtask_script (the rollout's steps in order, cursor 0 on
        # episode reset; empty = decode path). A script entry is (text, index) or
        # (text, index, metadata): the per-step prompt metadata (precision, contact)
        # latched with the step and merged over the constant metadata each cycle.
        self.current_subtask_name: str | None = None
        self.current_subtask_index: int = -1
        self.current_subtask_metadata: dict = {}
        self.subtask_script: list[tuple] = []
        self.subtask_cursor: int = 0
        self.wrap_subtasks: bool = False
        self.policy_reset_requested = False
        self.update_parameters_requested = False
        self.running = True
        self.env_wait_time = 0.0
        self.env_steps = 0
        self.env_active_time_total = 0.0
        self.env_action_get_time = 0.0
        self.env_step_time = 0.0
        self.env_robot_step_time = 0.0
        self.env_obs_proc_time = 0.0
        self.env_action_proc_time = 0.0
        self.env_post_step_time = 0.0
        self.env_move_cpu_time = 0.0
        self.env_rerun_time = 0.0
        self.queue_starvation_count = 0
        self.inference_wait_time = 0.0
        self.inference_count = 0
        self.inference_latencies: list[float] = []
        self.inference_preprocess_time = 0.0
        self.inference_model_time = 0.0
        self.inference_postprocess_time = 0.0
        self.current_step = 0
        self.rerun_step = 0
        self.cached_subtask_tokens: torch.Tensor | None = None
        self.cached_subtask_masks: torch.Tensor | None = None
        self.current_subtask_text = ""
        self.episode_counter = 0
        self.is_logging_episode = False
        self.params_loaded_event = threading.Event()
        self.params_loaded_event.set()
        self.policy_ready_event = threading.Event()
        # Sim clock: the env worker steps only on grants from the inference worker (sim_grant = steps it may
        # still take, sim_done = steps taken since the last grant), so the policy sees the same delay whatever
        # the wall clock does.
        self.sim_grant = 0
        self.sim_done = 0
        self.sim_cv = threading.Condition(self.lock)

    def add_env_wait_time(self, wait_time: float) -> None:
        with self.lock:
            self.env_wait_time += wait_time
            self.env_steps += 1

    def add_inference_wait_time(self, wait_time: float) -> None:
        with self.lock:
            self.inference_wait_time += wait_time

    def add_inference_latency(self, latency: float) -> None:
        with self.lock:
            self.inference_count += 1
            self.inference_latencies.append(latency)

    def add_inference_breakdown(self, preprocess: float, model: float, postprocess: float) -> None:
        with self.lock:
            self.inference_preprocess_time += preprocess
            self.inference_model_time += model
            self.inference_postprocess_time += postprocess

    def add_env_step_breakdown(self, action_get: float, step: float) -> None:
        with self.lock:
            self.env_action_get_time += action_get
            self.env_step_time += step

    def add_env_step_detail(self, robot_step: float, obs_proc: float, action_proc: float = 0.0) -> None:
        with self.lock:
            self.env_robot_step_time += robot_step
            self.env_obs_proc_time += obs_proc
            self.env_action_proc_time += action_proc

    def add_env_post_step_detail(self, post_step: float, move_cpu: float, rerun: float) -> None:
        with self.lock:
            self.env_post_step_time += post_step
            self.env_move_cpu_time += move_cpu
            self.env_rerun_time += rerun

    def add_queue_starvation(self) -> None:
        with self.lock:
            self.queue_starvation_count += 1

    def get_and_reset_metrics(self) -> dict:
        with self.lock:
            metrics = {
                "env_wait_time": self.env_wait_time,
                "env_steps": self.env_steps,
                "inference_wait_time": self.inference_wait_time,
                "env_active_time": self.env_active_time_total,
                "inference_count": self.inference_count,
                "inference_latencies": list(self.inference_latencies),
                "inference_preprocess_time": self.inference_preprocess_time,
                "inference_model_time": self.inference_model_time,
                "inference_postprocess_time": self.inference_postprocess_time,
                "env_action_get_time": self.env_action_get_time,
                "env_step_time": self.env_step_time,
                "env_robot_step_time": self.env_robot_step_time,
                "env_obs_proc_time": self.env_obs_proc_time,
                "env_action_proc_time": self.env_action_proc_time,
                "env_post_step_time": self.env_post_step_time,
                "env_move_cpu_time": self.env_move_cpu_time,
                "env_rerun_time": self.env_rerun_time,
                "queue_starvation_count": self.queue_starvation_count,
            }
            self.env_wait_time = 0.0
            self.env_steps = 0
            self.env_active_time_total = 0.0
            self.env_action_get_time = 0.0
            self.env_step_time = 0.0
            self.env_robot_step_time = 0.0
            self.env_obs_proc_time = 0.0
            self.env_action_proc_time = 0.0
            self.env_post_step_time = 0.0
            self.env_move_cpu_time = 0.0
            self.env_rerun_time = 0.0
            self.queue_starvation_count = 0
            self.inference_wait_time = 0.0
            self.inference_count = 0
            self.inference_latencies = []
            self.inference_preprocess_time = 0.0
            self.inference_model_time = 0.0
            self.inference_postprocess_time = 0.0
            return metrics

    def update_observation(self, obs: dict, is_intervening: bool) -> None:
        with self.lock:
            self.latest_obs = dict(obs)
            if self.is_intervening != is_intervening:
                self.handover_epoch += 1
            self.is_intervening = is_intervening

    def get_latest_observation(self) -> dict | None:
        with self.lock:
            return dict(self.latest_obs) if self.latest_obs is not None else None

    def set_last_action(self, action: torch.Tensor | None) -> None:
        with self.lock:
            self.last_action = action.clone() if action is not None else None

    def get_last_action(self) -> torch.Tensor | None:
        with self.lock:
            return self.last_action.clone() if self.last_action is not None else None

    def set_intervention(self, status: bool) -> None:
        with self.lock:
            if self.is_intervening != status:
                self.handover_epoch += 1
            self.is_intervening = status

    def intervention_snapshot(self) -> tuple[bool, int]:
        with self.lock:
            return self.is_intervening, self.handover_epoch

    def set_pending_handover(self, from_action: torch.Tensor, current_state: torch.Tensor | None) -> None:
        with self.lock:
            self.pending_handover = (
                from_action.detach().cpu().clone(),
                current_state.detach().cpu().clone() if current_state is not None else None,
            )

    def clear_pending_handover(self) -> None:
        with self.lock:
            self.pending_handover = None

    def consume_pending_handover(self) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        with self.lock:
            item = self.pending_handover
            self.pending_handover = None
            return item

    def set_episode_active(self, status: bool) -> None:
        with self.lock:
            self.episode_active = status
            self.sim_cv.notify_all()

    def toggle_freeze(self) -> bool:
        with self.lock:
            self.frozen = not self.frozen
            return self.frozen

    def toggle_contact_haptics(self) -> bool:
        with self.lock:
            self.contact_haptics_enabled = not self.contact_haptics_enabled
            return self.contact_haptics_enabled

    def select_policy(self, index: int) -> str:
        """Console keys o/p. Returns the operator log line."""
        with self.lock:
            if index >= len(self.policy_names):
                return f"no model {index} loaded"
            if not self.frozen:
                return f"model {index} ignored: freeze first (f), then select"
            self.active_policy = index
            return f"model {index} ({self.policy_names[index]}) active on unfreeze"

    def request_reset(self) -> None:
        with self.lock:
            self.policy_reset_requested = True

    def check_and_clear_reset(self) -> bool:
        with self.lock:
            if self.policy_reset_requested:
                self.policy_reset_requested = False
                return True
            return False

    def request_parameter_update(self) -> None:
        with self.lock:
            self.update_parameters_requested = True
        self.params_loaded_event.clear()

    def check_and_clear_parameter_update(self) -> bool:
        with self.lock:
            if self.update_parameters_requested:
                self.update_parameters_requested = False
                return True
            return False

    def update_subtask_cache(self, tokens: torch.Tensor, masks: torch.Tensor) -> None:
        with self.lock:
            self.cached_subtask_tokens = tokens.clone()
            self.cached_subtask_masks = masks.clone()

    def configure_history(self, history_offsets: dict[str, list[int]] | None) -> None:
        """Enable short-term memory: the env worker pushes one completed (state, action)
        entry per control step; the deque holds exactly the largest lookback distance."""
        self.history_offsets = history_offsets
        if history_offsets is not None:
            max_back = max(offsets[0] for offsets in history_offsets.values())
            self.history_entries = deque(maxlen=max_back)
            # The readings reach as far back as the history, plus the smoothing's own lookback.
            self.velocities = deque(maxlen=max_back + len(VELOCITY_WEIGHTS))
            self.torques = deque(maxlen=max_back + len(VELOCITY_WEIGHTS))

    def update_subtask(self, name: str, index: int, metadata: dict | None = None) -> None:
        with self.lock:
            self.current_subtask_name = name
            self.current_subtask_index = index
            self.current_subtask_metadata = dict(metadata or {})

    def subtask_snapshot(self) -> tuple[str | None, int]:
        with self.lock:
            return self.current_subtask_name, self.current_subtask_index

    def subtask_metadata_snapshot(self) -> dict:
        """Per-step prompt metadata latched with the current step ({} = none)."""
        with self.lock:
            return dict(self.current_subtask_metadata)

    def set_motion_phrase(self, phrase: str) -> str:
        """Thread-safe oracle hook (human console or LLM controller) to set the active motion label."""
        from lerobot.rl.flux3.rl_flux3 import MOTION_TO_INDEX

        if phrase not in MOTION_TO_INDEX:
            raise ValueError(f"Unknown motion phrase {phrase!r}; expected one of 27 canonical (FB, LR, UD) phrases")
        with self.lock:
            self.current_subtask_metadata["motion"] = phrase
            return phrase

    def set_motion_axes(self, fb: int, lr: int, ud: int) -> str:
        """Thread-safe oracle hook to set motion from (-1/0/+1) (FB, LR, UD) signs."""
        from lerobot.annotation.rebot.motion_labels import motion_phrase

        phrase = motion_phrase((int(np.clip(fb, -1, 1)), int(np.clip(lr, -1, 1)), int(np.clip(ud, -1, 1))))
        with self.lock:
            self.current_subtask_metadata["motion"] = phrase
            return phrase

    def set_subtask_script(self, script: list[tuple]) -> None:
        with self.lock:
            self.subtask_script = list(script)
            self._seek_subtask(0)

    def advance_subtask(self, delta: int) -> int:
        """Move the script cursor by delta (wrapping when ``wrap_subtasks`` is set, else clamped); returns cursor."""
        with self.lock:
            n = len(self.subtask_script)
            if n == 0:
                return 0
            if self.wrap_subtasks:
                next_cursor = (self.subtask_cursor + delta) % n
            else:
                next_cursor = min(max(self.subtask_cursor + delta, 0), n - 1)
            self._seek_subtask(next_cursor)
            return self.subtask_cursor

    def clear_subtask_state(self) -> None:
        with self.lock:
            self._seek_subtask(0)

    def _seek_subtask(self, cursor: int) -> None:
        # Lock held by the caller. No script (decode path) leaves the clause blank.
        self.subtask_cursor = cursor
        if self.subtask_script:
            entry = self.subtask_script[cursor]
            self.current_subtask_name, self.current_subtask_index = entry[0], entry[1]
            self.current_subtask_metadata = dict(entry[2]) if len(entry) > 2 else {}
        else:
            self.current_subtask_name, self.current_subtask_index = None, -1
            self.current_subtask_metadata = {}

    def push_history(self, entry: dict) -> None:
        with self.lock:
            self.history_entries.append(entry)

    def clear_history(self) -> None:
        with self.lock:
            if self.history_entries is not None:
                self.history_entries.clear()

    def push_gripper_torque(self, torque: float) -> None:
        with self.lock:
            self.gripper_torques.append(torque)

    def clear_gripper_torques(self) -> None:
        with self.lock:
            self.gripper_torques.clear()

    def gripper_torque_snapshot(self) -> list[float]:
        with self.lock:
            return list(self.gripper_torques)

    def push_velocity(self, velocity: list[float]) -> None:
        with self.lock:
            self.velocities.append(velocity)

    def clear_velocities(self) -> None:
        with self.lock:
            self.velocities.clear()

    def push_torque(self, torque: list[float]) -> None:
        with self.lock:
            self.torques.append(torque)

    def clear_torques(self) -> None:
        with self.lock:
            self.torques.clear()

    def torque_snapshot(self) -> list[list[float]]:
        with self.lock:
            return list(self.torques)

    def velocity_snapshot(self) -> list[list[float]]:
        with self.lock:
            return list(self.velocities)

    def history_snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.history_entries)

    def sim_grant_steps(self, steps: int) -> None:
        """Inference worker: let the env worker take ``steps`` steps (a leftover grant of an ended episode is dropped)."""
        with self.sim_cv:
            self.sim_grant = steps
            self.sim_done = 0
            self.sim_cv.notify_all()

    def sim_wait_steps(self, steps: int) -> bool:
        """Inference worker: block until the env has taken the granted steps; False when the episode ended first."""
        with self.sim_cv:
            while self.sim_done < steps and self.episode_active and self.running:
                self.sim_cv.wait(0.1)
            return self.sim_done >= steps

    def sim_take_step(self) -> bool:
        """Env worker: block until a step is granted; False when the runtime stopped."""
        with self.sim_cv:
            while self.sim_grant == 0 and self.running:
                self.sim_cv.wait(0.1)
            if not self.running:
                return False
            self.sim_grant -= 1
            return True

    def sim_step_done(self) -> None:
        with self.sim_cv:
            self.sim_done += 1
            self.sim_cv.notify_all()

    def get_rerun_step(self) -> int:
        with self.lock:
            return int(self.rerun_step)

    def set_rerun_step(self, step: int) -> None:
        with self.lock:
            self.rerun_step = max(0, int(step))

    def next_rerun_step(self) -> int:
        with self.lock:
            step = int(self.rerun_step)
            self.rerun_step = step + 1
            return step


def _extract_rerun_camera_preview(online_env, cfg) -> dict | None:
    """Read live RGB + depth frames from ``online_env`` without commanding the robot or logging scalars."""
    read_raw = getattr(online_env, "read_raw_observation", None)
    if not callable(read_raw):
        return None
    raw_obs = read_raw()
    if not isinstance(raw_obs, dict):
        return None
    features_map = getattr(getattr(cfg, "env", None), "features_map", None) or {}
    obs_log: dict = {}
    pixels = raw_obs.get("pixels")
    if isinstance(pixels, dict):
        for cam_key, img in pixels.items():
            if img is None:
                continue
            mapped_full = features_map.get(f"{OBS_IMAGES}.{cam_key}", f"{OBS_IMAGES}.{cam_key}")
            role = mapped_full.removeprefix(f"{OBS_IMAGES}.")
            obs_log[role] = img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
    for key, val in raw_obs.items():
        if isinstance(key, str) and key.endswith(".depth") and val is not None:
            cam_key = key[: -len(".depth")]
            mapped_full = features_map.get(f"{OBS_IMAGES}.{cam_key}", f"{OBS_IMAGES}.{cam_key}")
            role = mapped_full.removeprefix(f"{OBS_IMAGES}.")
            obs_log[f"{role}.depth"] = (
                val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
            )
    return obs_log or None


def _push_rerun_camera_preview(online_env, cfg, shared_state: RTCSharedState, rerun_queue) -> bool:
    """Best-effort live camera preview frame during idle/reset/parked phases."""
    if rerun_queue is None:
        return False
    try:
        obs_preview = _extract_rerun_camera_preview(online_env, cfg)
        if not obs_preview:
            return False
        fps = max(1.0, float(cfg.env.fps))
        r_step = shared_state.next_rerun_step()
        try:
            rerun_queue.put_nowait((r_step, r_step / fps, obs_preview, None))
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                rerun_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                rerun_queue.put_nowait((r_step, r_step / fps, obs_preview, None))
        return True
    except Exception:
        logger.debug("[RERUN] idle camera preview skipped", exc_info=True)
        return False


def _enqueue_rerun_clear(rerun_queue, shared_state: RTCSharedState, fps: float) -> None:
    """Drain stale frames and schedule a monotonic timeline Clear right before an episode rollout starts."""
    if rerun_queue is None:
        return
    while True:
        try:
            rerun_queue.get_nowait()
        except queue.Empty:
            break
    clear_step = shared_state.next_rerun_step()
    with contextlib.suppress(queue.Full):
        rerun_queue.put_nowait(("clear", clear_step / max(1.0, float(fps))))


def _stop_rerun_worker(rerun_queue, rerun_thread: Thread | None, timeout: float = 2.0) -> None:
    """Flush remaining queued Rerun events and stop the background log worker cleanly."""
    if rerun_queue is not None:
        try:
            rerun_queue.put_nowait(None)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                rerun_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                rerun_queue.put_nowait(None)
    if rerun_thread is not None:
        rerun_thread.join(timeout=timeout)


def _rerun_log_worker(q, shared_state=None, home_entry=None) -> None:
    """Daemon thread: drains the rerun queue and logs via log_rerun_data — same entity naming
    as teleop/record (observation.{cam}, observation.{cam}.depth, observation/action.{joint}.pos)
    plus an optional /subtask Markdown sidebar when subtasks are configured. Never touches
    action_queue or logging handlers, and never blocks the env or inference loops."""
    import rerun as rr
    import rerun.blueprint as rrb

    import lerobot.utils.visualization_utils as viz_utils
    from lerobot.utils.visualization_utils import log_rerun_data, reset_rerun_blueprint_state

    reset_rerun_blueprint_state()
    has_subtask_hud = False
    if shared_state is not None:
        snap0 = subtask_hud_snapshot(shared_state)
        has_subtask_hud = bool(snap0[0] or snap0[2])
    subtask_view = rrb.TextDocumentView(origin="/subtask", name="Subtask") if has_subtask_hud else None
    last_snap = None
    episode_start_t_s: float | None = viz_utils._last_rerun_time_s
    time_offset: float = 0.0

    if has_subtask_hud:
        try:
            snap = subtask_hud_snapshot(shared_state)
            md = format_subtask_markdown(snap, home_entry=home_entry)
            rr.log("/subtask", rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN), static=True)
            if not viz_utils._has_camera_blueprint:
                rr.send_blueprint(subtask_view)
            last_snap = snap
        except Exception:
            logger.exception("[RERUN] initial subtask HUD log failed (worker keeps running)")

    while True:
        if has_subtask_hud and (shared_state is None or shared_state.running):
            snap = subtask_hud_snapshot(shared_state)
            if snap != last_snap:
                try:
                    md = format_subtask_markdown(snap, home_entry=home_entry)
                    rr.log("/subtask", rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN), static=True)
                    last_snap = snap
                except Exception:
                    logger.exception("[RERUN] subtask HUD update failed (worker keeps running)")
        try:
            item = q.get(timeout=0.1)
        except queue.Empty:
            if shared_state is not None and not shared_state.running:
                break
            continue
        if item is None:
            break
        is_clear = item == "clear" or (isinstance(item, tuple) and len(item) == 2 and item[0] == "clear")
        if is_clear:
            req_t = float(item[1]) if isinstance(item, tuple) else None
            prev_t = viz_utils._last_rerun_time_s
            if req_t is not None:
                t_clear = req_t + time_offset
                if prev_t is not None and t_clear <= prev_t:
                    t_clear = prev_t + (1.0 / 30.0 if req_t < prev_t - 1e-9 else 1e-4)
                    time_offset = t_clear - req_t
            else:
                t_clear = (prev_t + 1e-3) if prev_t is not None else 0.0
            try:
                # rr.set_time is thread-local in Rerun SDK: set "time" explicitly on this worker
                # thread before logging Clear so multi-round worker threads clear on "time".
                rr.set_time("time", duration=t_clear)
                rr.log("/", rr.Clear(recursive=True))
                viz_utils._last_rerun_time_s = t_clear
                episode_start_t_s = t_clear
                reset_rerun_blueprint_state()
                last_snap = None
            except Exception:
                logger.exception("[RERUN] clear failed (worker keeps running)")
            continue
        step, raw_t_s, observation, action = item
        raw_t = float(raw_t_s)
        t_s = raw_t + time_offset
        prev_t = viz_utils._last_rerun_time_s
        if prev_t is not None and t_s <= prev_t:
            t_s = prev_t + (1.0 / 30.0 if raw_t < prev_t - 1e-9 else 1e-4)
            time_offset = t_s - raw_t
        try:
            rr.set_time("time", duration=t_s)  # seconds of control time: the viewer then plays at 1x (a bare step sequence played ~8x)
            viz_utils._last_rerun_time_s = t_s
            log_rerun_data(
                observation=observation,
                action=action,
                compress_images=True,
                static_images=False,
                sidebar_view=subtask_view,
                plot_start_time_s=episode_start_t_s,
            )  # JPEG: a raw-image .rrd grew 26 GB in 3 sim episodes; time-indexed so a saved .rrd replays
        except Exception:
            logger.exception("[RERUN] logging failed for step %s (worker keeps running)", step)


def pull_new_policy_weights(policy: nn.Module, parameters_queue, device: torch.device) -> None:
    if parameters_queue is None:
        return
    bytes_state_dict = get_last_item_from_queue(parameters_queue, block=False)
    if bytes_state_dict is None:
        return
    logger.info("[RTC_ACTOR] Loading new parameters from Learner.")
    state_dicts = bytes_to_state_dict(bytes_state_dict)
    actor_state_dict = move_state_dict_to_device(state_dicts["policy"], device=device)
    if hasattr(policy, "actor"):
        policy.actor.load_state_dict(actor_state_dict, strict=False)
    else:
        policy.load_state_dict(actor_state_dict, strict=False)
    logger.info("[RTC_ACTOR] Parameters loaded.")


def align_prev_actions(
    prev_actions: torch.Tensor,
    anchor_old: torch.Tensor,
    anchor_now: torch.Tensor,
    action_encoding: str,
    chunk_size: int,
    normalizer,
) -> torch.Tensor:
    """Re-align leftover normalized actions when anchor state changes.

    Operates entirely in the model's encoded-delta frame: uses the normalizer for
    both directions (inverse to unnormalize, forward to renormalize). anchor_old
    and anchor_now must be in the same frame as the normalizer stats.
    """
    n_left = prev_actions.shape[0]
    action_dim = prev_actions.shape[1]
    offset = chunk_size - n_left

    if action_encoding == "delta" and offset > 0:
        return prev_actions

    right_padded = torch.zeros(chunk_size, action_dim, device=prev_actions.device, dtype=prev_actions.dtype)
    right_padded[offset:] = prev_actions
    # Batched [1, T, D] through the normalizer: per-row stats read the batch axis from
    # dim 0, and a bare [T, D] chunk would be gathered as T samples.
    d_abs = normalizer._normalize_action(right_padded[None], inverse=True)[0]

    dev = d_abs.device
    delta_s = anchor_old.squeeze(0).to(dev) - anchor_now.squeeze(0).to(dev)
    abs_dims = {d % action_dim for d in getattr(normalizer, "absolute_dims", [])}
    rel_dims = [d for d in range(action_dim) if d not in abs_dims]
    if action_encoding == "anchor":
        d_abs[offset:, rel_dims] += delta_s[rel_dims]
    else:
        d_abs[0, rel_dims] += delta_s[rel_dims]

    left_padded = torch.zeros(chunk_size, action_dim, device=dev, dtype=d_abs.dtype)
    left_padded[:n_left] = d_abs[offset:]
    return normalizer._normalize_action(left_padded[None], inverse=False)[0][:n_left]


def encode_processed_anchor_leftover(
    proc_left_over: torch.Tensor,
    anchor_now: torch.Tensor,
    chunk_size: int,
    normalizer,
) -> torch.Tensor:
    """Encode post-Butterworth robot-space leftover actions directly as anchor deltas from ``anchor_now``."""
    n_left = min(proc_left_over.shape[0], chunk_size)
    action_dim = proc_left_over.shape[1]
    dev = proc_left_over.device
    d_now = proc_left_over[:n_left].clone().to(dtype=torch.float32)
    anc = anchor_now.squeeze(0).to(device=dev, dtype=torch.float32)
    abs_dims = {d % action_dim for d in getattr(normalizer, "absolute_dims", [])}
    rel_dims = [d for d in range(action_dim) if d not in abs_dims]
    d_now[:, rel_dims] -= anc[None, rel_dims]
    padded = torch.zeros(chunk_size, action_dim, device=dev, dtype=torch.float32)
    padded[:n_left] = d_now
    return normalizer._normalize_action(padded[None], inverse=False)[0][:n_left]


def _resolve_prev_actions_and_anchor(
    *,
    prev_actions: torch.Tensor | None,
    action_queue: ActionQueue,
    latest_obs: dict,
    policy,
    preprocessor=None,
    stats_rows: dict | None = None,
    proc_left_over: torch.Tensor | None = None,
    anchor_old_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return (prev_actions, anchor_now) ready for the next RTC inference call.

    Aligns prev_actions to the current anchor when the encoded delta references
    a stale s_0. For molmoact2 (pipeline ends in v2.1) both anchors are mapped
    into v2.1 before being subtracted, so delta_s matches the normalizer frame.
    Returns (prev_actions, None) for absolute encoding or when OBS_STATE is missing.
    """
    action_encoding = getattr(policy.config, "action_encoding", None) or getattr(
        policy.config, "action_representation", "absolute"
    )
    anchor_now = None
    if action_encoding not in {"anchor", "delta"}:
        return prev_actions, anchor_now

    from lerobot.utils.constants import OBS_STATE

    if OBS_STATE not in latest_obs:
        return prev_actions, anchor_now

    # The chunk is the policy's padded width, the state is the rig's own; zero-fill the
    # pad columns, what the unified layout step padded the training anchor with.
    anchor_now = latest_obs[OBS_STATE]
    width = int(policy.config.output_features[ACTION].shape[-1])
    anchor_now = torch.nn.functional.pad(anchor_now, (0, width - anchor_now.shape[-1]))
    anchor_old = anchor_old_override if anchor_old_override is not None else action_queue.anchor_state
    if prev_actions is None or anchor_old is None:
        return prev_actions, anchor_now

    try:
        proc = preprocessor if preprocessor is not None else getattr(policy, "preprocessor", None)
        normalizer = next(
            step
            for step in reversed(getattr(proc, "steps", []))
            if callable(getattr(step, "_normalize_action", None))
        )
    except Exception:
        logger.warning("[RTC] Could not find action normalizer; skipping leftover alignment.")
        return prev_actions, anchor_now

    logger.debug(
        "[RTC] Alignment offset: %.3f",
        (anchor_old.to(anchor_now.device) - anchor_now).norm().item(),
    )
    # Per-row stats: the leftover is unnormalized and renormalized with the row the
    # batch was normalized with (stats_rows = the batch's index columns).
    context = getattr(normalizer, "_with_embodiment_indices", None)
    with (
        context({TransitionKey.COMPLEMENTARY_DATA: stats_rows})
        if context is not None and stats_rows
        else contextlib.nullcontext()
    ):
        # Direct robot-frame anchor policies (e.g. flux3_rl: action_representation="anchor",
        # action_encoding=None) can guide directly from the post-Butterworth queued commands
        # so RTC tracks the exact filtered trajectory being executed by the robot.
        if (
            proc_left_over is not None
            and getattr(policy.config, "action_representation", None) == "anchor"
            and getattr(policy.config, "action_encoding", None) is None
        ):
            aligned = encode_processed_anchor_leftover(
                proc_left_over=proc_left_over,
                anchor_now=anchor_now,
                chunk_size=policy.config.chunk_size,
                normalizer=normalizer,
            )
        else:
            aligned = align_prev_actions(
                prev_actions=prev_actions,
                anchor_old=anchor_old,
                anchor_now=anchor_now,
                action_encoding=action_encoding,
                chunk_size=policy.config.chunk_size,
                normalizer=normalizer,
            )
    return aligned, anchor_now


def rtc_inference_worker(
    policy: nn.Module,
    trainer: Trainer,
    preprocessor,
    postprocessor,
    shared_state: RTCSharedState,
    action_queue: ActionQueue,
    parameters_queue,
    device: torch.device,
    cfg,
    post_inference_hook=None,
    policies: list[tuple] | None = None,
) -> None:
    """Background inference worker using RTC ActionQueue semantics.

    ``policies`` ([(policy, preprocessor, postprocessor), ...], optional) are the resident
    models; each cycle runs ``policies[shared_state.active_policy]``. Default: the single
    ``policy``/``preprocessor``/``postprocessor`` passed positionally.

    ``post_inference_hook(latest_obs)`` (optional) is called once per cycle, in
    this thread, after the action chunk is merged. It runs in-thread on purpose:
    some policies' attention/probe capture flips process-global state and patches
    modules the live forward also uses, so it must not overlap inference.
    """
    try:
        logger.info("[RTC_INFERENCE] Thread started.")
        if policies is None:
            policies = [(policy, preprocessor, postprocessor)]
        for policy, preprocessor, _ in policies:
            _warmup_policy(policy, trainer, preprocessor, cfg, device, shared_state)
        shared_state.policy_ready_event.set()
        latency_tracker = LatencyTracker()
        inference_step = 0
        execution_horizon = policy.config.rtc_config.execution_horizon
        time_per_chunk = 1.0 / cfg.env.fps
        sim_delay = _sim_delay_steps(cfg)
        if sim_delay is not None:
            logger.info(
                "[RTC_INFERENCE] Sim clock: fixed inference delay %d steps (%.0f ms at %d fps); the env runs in lockstep.",
                sim_delay, sim_delay * time_per_chunk * 1000, cfg.env.fps,
            )
        task_str = cfg.policy.task
        action_dim = _action_dim(cfg)
        # Operator-fed subtasks REPLACE generation: the console latches the current
        # step into shared_state, so the clause is still rendered but never decoded.
        operator_subtasks = bool(getattr(cfg.policy, "eval_subtasks", None))
        subtask_enabled = operator_subtasks or int(getattr(cfg.policy, "subtask_max_new_tokens", 0)) > 0
        subtask_interval = float(getattr(cfg.policy, "subtask_regeneration_interval", 1.0))
        last_subtask_time: float | None = None
        last_inferred_subtask: str | None = None
        last_inferred_motion: str | None = None
        motion_enabled = bool(getattr(cfg.policy, "caption_include_motion", False))
        last_guided_epoch: int = -1
        # Metadata steering at inference = prompt the best behavior (π0.7: quality 5,
        # no mistakes, speed 5 = the fast bucket of speed_annotate.py's fixed edges).
        # Precision/contact follow the operator's step and are merged in per cycle.
        inference_metadata = _constant_inference_metadata(cfg)

        while shared_state.running:
            policy, preprocessor, postprocessor = policies[shared_state.active_policy]
            if shared_state.check_and_clear_parameter_update():
                if parameters_queue is not None:
                    pull_new_policy_weights(policy, parameters_queue, device)
                shared_state.params_loaded_event.set()

            if not shared_state.episode_active:
                time.sleep(0.01)
                continue

            if shared_state.check_and_clear_reset():
                if hasattr(policy, "reset"):
                    policy.reset()
                last_subtask_time = None
                last_inferred_subtask = None
                last_inferred_motion = None
                last_guided_epoch = -1
                continue

            if shared_state.frozen:
                time.sleep(0.01)
                continue

            intervening_at_start, epoch_at_start = shared_state.intervention_snapshot()

            rtc_cfg = policy.config.rtc_config
            execution_horizon = rtc_cfg.execution_horizon
            blend_horizon = rtc_cfg.blend_horizon if rtc_cfg.blend_horizon is not None else execution_horizon
            replan_steps = rtc_cfg.replan_steps

            safety_delay = sim_delay if sim_delay is not None else math.ceil(latency_tracker.p95() / time_per_chunk)
            model_delay = (
                sim_delay
                if sim_delay is not None
                else (
                    max(0, round(latency_tracker.p50() / time_per_chunk))
                    if len(latency_tracker) > 0
                    else safety_delay
                )
            )
            subtask_changed = (
                subtask_enabled
                and operator_subtasks
                and last_inferred_subtask is not None
                and shared_state.subtask_snapshot()[0] != last_inferred_subtask
            )
            motion_changed = (
                motion_enabled
                and last_inferred_motion is not None
                and shared_state.subtask_metadata_snapshot().get("motion") != last_inferred_motion
            )
            needs_post_handover_replan = (not intervening_at_start) and (last_guided_epoch != epoch_at_start)
            safe_idle = action_queue.qsize() - (execution_horizon + safety_delay)
            if subtask_changed or motion_changed or intervening_at_start or needs_post_handover_replan:
                idle_steps = 0
            elif replan_steps is not None:
                target_launch_idx = max(0, replan_steps - model_delay)
                idle_steps = min(safe_idle, target_launch_idx - action_queue.get_action_index())
            else:
                idle_steps = safe_idle

            if sim_delay is not None:
                # Lockstep: the env runs ahead to where the wall-clock worker would start its next cycle.
                if not action_queue.empty() and idle_steps > 0:
                    wait_start = time.perf_counter()
                    shared_state.sim_grant_steps(idle_steps)
                    finished = shared_state.sim_wait_steps(idle_steps)
                    shared_state.add_inference_wait_time(time.perf_counter() - wait_start)
                    if not finished:
                        continue
            elif not action_queue.empty() and idle_steps > 0:
                wait_start = time.perf_counter()
                time.sleep(0.01)
                shared_state.add_inference_wait_time(time.perf_counter() - wait_start)
                continue

            latest_obs = shared_state.get_latest_observation()
            if latest_obs is None:
                time.sleep(0.01)
                continue

            # observation.depth.* is not an input_feature; it is only present when the env worker
            # injected it (pointmap_config set), so carrying it through keeps inference depth-aware.
            obs_filtered = {
                k: v
                for k, v in latest_obs.items()
                if k in cfg.policy.input_features or k.startswith("observation.depth.")
            }
            if shared_state.history_offsets is not None:
                # Expose current depth under the buffer-canonical key so the
                # episode-start fallback (empty deque) can repeat it.
                current = dict(latest_obs)
                for k, v in latest_obs.items():
                    if k.startswith("observation.depth."):
                        current[f"depth.{k.removeprefix('observation.depth.')}.depth"] = v.unsqueeze(0)
                obs_filtered.update(
                    assemble_history_windows(
                        shared_state.history_snapshot(),
                        shared_state.history_offsets,
                        current,
                        action_dim,
                    )
                )
            robot_type = cfg.env.robot.type if hasattr(cfg.env, "robot") else ""

            current_time = time.perf_counter()
            # The regeneration cadence runs on the sim clock (control steps) under the sim clock.
            clock_now = shared_state.current_step * time_per_chunk if sim_delay is not None else current_time
            with torch.no_grad():
                # Subtask generation at cadence (two-prompt design). Runs in THIS
                # thread — generation is not safe against a concurrent worker.
                if subtask_enabled and not operator_subtasks and (
                    last_subtask_time is None
                    or (clock_now - last_subtask_time) >= subtask_interval
                ):
                    raw_text, subtask_name, subtask_index = trainer.generate_subtask_text(
                        policy, obs_filtered, task_str, cfg, preprocessor=preprocessor,
                    )
                    shared_state.update_subtask(subtask_name, subtask_index)
                    last_subtask_time = clock_now
                    if subtask_index < 0:
                        logger.warning("[RTC_INFERENCE] Subtask snap missed vocab: %r", raw_text)

                current_subtask, _ = shared_state.subtask_snapshot()
                cycle_subtask_metadata = shared_state.subtask_metadata_snapshot()
                cycle_metadata = _merge_subtask_metadata(inference_metadata, shared_state)
                t_preproc_start = time.perf_counter()
                processed_batch = trainer.build_inference_batch(
                    obs_filtered,
                    task_str,
                    cfg,
                    preprocessor=preprocessor,
                    robot_type=robot_type,
                    subtask=current_subtask if subtask_enabled else None,
                    metadata=cycle_metadata,
                    subtask_metadata=cycle_subtask_metadata,
                    gripper_torque_level=_gripper_torque_level(shared_state, cfg),
                    velocity=_velocity(shared_state, cfg),
                    velocities=shared_state.velocity_snapshot(),
                    torques=shared_state.torque_snapshot(),
                    last_action=shared_state.get_last_action(),
                    policy=policy,
                )
                t_preproc_end = time.perf_counter()

                action_index_before, prev_actions, proc_left_over, queue_anchor = action_queue.snapshot()
                if intervening_at_start:
                    # While the operator drives the arm, do not lock new chunks to an unexecuted
                    # policy trajectory; sample fresh from the live human observation instead.
                    prev_actions = None
                    proc_left_over = None
                prev_actions, anchor_now = _resolve_prev_actions_and_anchor(
                    prev_actions=prev_actions,
                    action_queue=action_queue,
                    latest_obs=latest_obs,
                    policy=policy,
                    preprocessor=preprocessor,
                    stats_rows={
                        k: processed_batch[k]
                        for k in ("embodiment_index", "action_layout_id")
                        if k in processed_batch
                    },
                    proc_left_over=proc_left_over,
                    anchor_old_override=queue_anchor,
                )
                inference_delay = model_delay
                # Guide the delay prefix (weight 1) plus blend_horizon ramp steps after the expected splice index.
                # Decoupling blend_horizon from replan_steps lets us replan fast on long chunks without locking
                # the entire leftover tail to the previous chunk.
                guided_steps = blend_horizon + inference_delay
                if prev_actions is not None:
                    guided_steps = min(guided_steps, prev_actions.shape[0])
                    prev_actions = _normalize_prev_actions_length(prev_actions, target_steps=guided_steps)
                last_inferred_subtask = current_subtask
                if motion_enabled:
                    last_inferred_motion = cycle_subtask_metadata.get("motion")
                during_steps = 0
                if sim_delay is not None:
                    # The env executes the delay's worth of queued actions while the chunk is computed. An empty
                    # queue is the episode start, where the env holds for the first chunk (_wait_for_first_chunk).
                    during_steps = 0 if action_queue.empty() else sim_delay
                    shared_state.sim_grant_steps(during_steps)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                torch.compiler.cudagraph_mark_step_begin()
                t_gpu_start = time.perf_counter()
                actions_chunk = policy.predict_action_chunk(
                    processed_batch,
                    inference_delay=inference_delay,
                    prev_chunk_left_over=prev_actions,
                    execution_horizon=guided_steps,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_gpu_end = time.perf_counter()

                cached_tokens = getattr(policy, "_cached_subtask_tokens", None)
                cached_masks = getattr(policy, "_cached_subtask_masks", None)
                if cached_tokens is not None and cached_masks is not None:
                    shared_state.update_subtask_cache(cached_tokens[0].cpu(), cached_masks[0].cpu())

                original_actions = actions_chunk.squeeze(0).clone()[..., :action_dim]
                action_encoding = getattr(policy.config, "action_encoding", "absolute")

                # Keep original_actions normalized for RTC leftovers. The queue's
                # processed_actions are robot-space actions, matching the PI05
                # reference path before filtering/clamping and env execution.
                if (
                    postprocessor is not None
                    and anchor_now is not None
                    and action_encoding in {"anchor", "delta"}
                    and _has_anchor_decode(postprocessor)
                ):
                    # molmoact2: thread the anchor through the postprocessor so
                    # AnchorDecodeStep reconstructs the absolute action for the robot.
                    from lerobot.policies.molmoact2.anchor_encoding import (
                        ANCHOR_KEY,
                        EMBODIMENT_INDEX_KEY,
                    )
                    anchor_sq = anchor_now.squeeze(0) if anchor_now.dim() > 1 else anchor_now
                    # Batched [1, T, D]: per-row stats read the batch axis from dim 0, and a
                    # bare [T, D] chunk would be gathered as T samples.
                    payload = {
                        ACTION: original_actions.unsqueeze(0),
                        ANCHOR_KEY: anchor_sq.to(original_actions.device),
                    }
                    # Per-embodiment stats: the unnormalizer must gather the same row the
                    # preprocessor used, else the robot receives another robot's scale.
                    if EMBODIMENT_INDEX_KEY in processed_batch:
                        payload[EMBODIMENT_INDEX_KEY] = processed_batch[EMBODIMENT_INDEX_KEY]
                    # A layout-keyed stats artifact selects its row by action_layout_id instead;
                    # the adapter carries the nested complementary dict through verbatim.
                    if "action_layout_id" in processed_batch:
                        payload[TransitionKey.COMPLEMENTARY_DATA] = {
                            "action_layout_id": processed_batch["action_layout_id"]
                        }
                    processed_actions = postprocessor(payload).squeeze(0)
                else:
                    unnormalized_actions = (
                        postprocessor(original_actions)
                        if postprocessor is not None
                        else original_actions.clone()
                    )
                    if anchor_now is not None and action_encoding in {"anchor", "delta"}:
                        anchor_sq = anchor_now.squeeze(0) if anchor_now.dim() > 1 else anchor_now
                        if action_encoding == "anchor":
                            raw_robot_actions = unnormalized_actions + anchor_sq.to(unnormalized_actions.device)[None, :]
                        else:
                            raw_robot_actions = torch.cumsum(unnormalized_actions, dim=0) + anchor_sq.to(unnormalized_actions.device)[None, :]
                    else:
                        raw_robot_actions = unnormalized_actions
                if (
                    postprocessor is not None
                    and anchor_now is not None
                    and action_encoding in {"anchor", "delta"}
                    and _has_anchor_decode(postprocessor)
                ):
                    raw_robot_actions = processed_actions

            new_latency = time.perf_counter() - current_time
            new_delay = sim_delay if sim_delay is not None else math.ceil(new_latency / time_per_chunk)
            latency_tracker.add(new_latency)
            shared_state.add_inference_latency(new_latency)

            dt_preproc = t_preproc_end - t_preproc_start
            dt_gpu = t_gpu_end - t_gpu_start
            dt_post = new_latency - dt_preproc - dt_gpu
            shared_state.add_inference_breakdown(dt_preproc, dt_gpu, dt_post)
            inference_step += 1
            logger.debug(
                "[RTC_INFERENCE] chunk latency %.3fs [pre=%.3f gpu=%.3f post=%.3f] delay=%d model_delay=%d qsize=%d",
                new_latency, dt_preproc, dt_gpu, dt_post, new_delay, inference_delay, action_queue.qsize(),
            )

            if sim_delay is not None and not shared_state.sim_wait_steps(during_steps):
                continue  # the episode ended under this chunk

            current_index = action_queue.get_action_index()
            actions_consumed = max(0, current_index - action_index_before)
            effective_delay = min(new_delay, actions_consumed)

            if shared_state.policy_reset_requested:
                continue

            intervening_now, epoch_now = shared_state.intervention_snapshot()
            if intervening_at_start and not intervening_now and epoch_now != epoch_at_start:
                # Operator released while this unguided chunk was mid-flight. If the warm queue
                # already has enough blended runway for one guided replan cycle, drop this
                # unguided chunk and immediately launch an RTC-guided chunk onto the active blend.
                if action_queue.qsize() > new_delay + execution_horizon:
                    logger.debug(
                        "[RTC_INFERENCE] Dropping unguided mid-handover chunk (qsize=%d); replanning with RTC guidance.",
                        action_queue.qsize(),
                    )
                    continue

            with torch.no_grad():
                exclude_dims = tuple(getattr(policy.config, "delta_absolute_dims", ()))
                smoothed_actions = apply_butterworth_filter(raw_robot_actions, exclude_dims=exclude_dims)
                if proc_left_over is not None and effective_delay > 0:
                    end_hist = min(effective_delay, proc_left_over.shape[0])
                    hist_len = min(12, end_hist)
                    if hist_len > 0 and raw_robot_actions.shape[0] > effective_delay:
                        hist = proc_left_over[end_hist - hist_len : end_hist].to(raw_robot_actions)
                        stitched = torch.cat([hist, raw_robot_actions[effective_delay:]], dim=0)
                        if stitched.shape[0] > 9:
                            smoothed_actions = smoothed_actions.clone()
                            smoothed_actions[effective_delay:] = apply_butterworth_filter(
                                stitched, exclude_dims=exclude_dims
                            )[hist_len:]
                processed_actions = bound_policy_actions(smoothed_actions, latest_obs, policy)

            handover_ref = None
            keep_handover_ref = False
            if intervening_now:
                if intervening_at_start and _is_relative_action_policy(cfg, policy):
                    from lerobot.utils.constants import OBS_STATE

                    ref_src = anchor_now if anchor_now is not None else latest_obs.get(OBS_STATE)
                    handover_ref = ref_src.detach().cpu() if ref_src is not None else None
                elif not intervening_at_start:
                    keep_handover_ref = True

            action_queue.merge(
                original_actions=original_actions.detach().cpu(),
                processed_actions=processed_actions.detach().cpu(),
                real_delay=effective_delay,
                action_index_before_inference=action_index_before,
                anchor_state=anchor_now.detach().cpu() if anchor_now is not None else None,
                handover_ref_state=handover_ref,
                keep_handover_ref=keep_handover_ref,
            )

            if not intervening_now:
                pending = shared_state.consume_pending_handover()
                if pending is not None:
                    from_act, rel_state = pending
                    blend_s = float(getattr(cfg, "inference_handover_blend_s", 0.30))
                    blend_steps = 0 if blend_s <= 0 else max(1, round(blend_s * cfg.env.fps))
                    action_queue.handover_blend(
                        from_act,
                        current_state=rel_state,
                        blend_steps=blend_steps,
                        abs_dims=exclude_dims,
                        clamp_fn=lambda ch: bound_policy_actions(ch.to(processed_actions.device), latest_obs, policy)
                        .detach()
                        .cpu(),
                    )
                if not intervening_at_start and epoch_now == epoch_at_start:
                    last_guided_epoch = epoch_now

            if post_inference_hook is not None:
                # Must never kill the action loop — the hook self-throttles and
                # swallows its own errors, but guard here too.
                try:
                    post_inference_hook(latest_obs)
                except Exception:
                    logger.warning("[RTC_INFERENCE] post_inference_hook failed:\n%s", traceback.format_exc())

        logger.info("[RTC_INFERENCE] Thread shut down.")
    except Exception:
        logger.error("[RTC_INFERENCE] Fatal:\n%s", traceback.format_exc())


def _make_contact_haptics(online_env, teleop_device, shared_state: RTCSharedState):
    """Build 102HD contact/stall haptics estimator for human interventions (matches lerobot_record)."""
    robot = getattr(online_env, "robot", None)
    t_cfg = getattr(teleop_device, "config", None)
    if (
        robot is not None
        and teleop_device is not None
        and getattr(t_cfg, "variant", None) == "102HD"
        and callable(getattr(teleop_device, "apply_haptics", None))
        and callable(getattr(teleop_device, "clear_haptics", None))
    ):
        initial_on = bool(getattr(t_cfg, "contact_haptics", True))
        shared_state.contact_haptics_enabled = initial_on
        from lerobot.teleoperators.rebot_102_leader.contact_haptics import RebotContactHaptics

        r_cfg = getattr(robot, "config", None)
        haptics = RebotContactHaptics(
            t_cfg,
            follower_position_kp=getattr(r_cfg, "position_kp", None),
            follower_pos_vel_velocity=getattr(r_cfg, "pos_vel_velocity", None),
        )
        logger.info(
            "[RTC_ENV] 102HD contact haptics ready for human intervention (enabled=%s, mode=%s, gain=%g; [c] toggles when motion keys are off).",
            initial_on,
            getattr(t_cfg, "haptic_mode", "hybrid"),
            float(getattr(t_cfg, "haptic_gain", 1.0)),
        )
        return haptics
    return None


def rtc_env_worker(
    online_env,
    env_processor,
    action_processor,
    action_queue: ActionQueue,
    shared_state: RTCSharedState,
    teleop_device,
    transitions_queue,
    interactions_queue,
    cfg,
    postprocessor=None,
    *,
    standalone: bool = False,
    policy: nn.Module | None = None,
    trainer: Trainer | None = None,
    rerun_queue=None,
    recorder: OnlineEpisodeRecorder | None = None,
    auto_subtasks=None,
    step_reward=None,
    videos: EpisodeVideos | None = None,
) -> None:
    """Environment interaction worker copied from the tested PI05 RTC path."""
    _ = postprocessor  # queued actions are already postprocessed in rtc_inference_worker
    if step_reward is None:
        step_reward = getattr(getattr(online_env, "robot", None), "step_reward", None)
    leader_torqued = False  # our own enable/release bookkeeping; the leader unloads itself on faults
    try:
        logger.info("[RTC_ENV] Thread started.")
        action_interval = 1.0 / cfg.env.fps
        sim_clock = _sim_delay_steps(cfg) is not None
        action_dim = _action_dim(cfg)
        teleop_feedback_supported = _teleop_supports_feedback(teleop_device)
        contact_haptics = _make_contact_haptics(online_env, teleop_device, shared_state)
        haptics_was_active = False
        haptics_applied_in_step = False
        frozen = False

        def _clear_active_haptics(*, full_reset: bool = True) -> None:
            nonlocal haptics_was_active
            if contact_haptics is None:
                return
            if haptics_was_active:
                with contextlib.suppress(Exception):
                    teleop_device.clear_haptics()
                haptics_was_active = False
            if full_reset:
                contact_haptics.reset()
            elif hasattr(contact_haptics, "reset_intervention"):
                contact_haptics.reset_intervention()

        def _apply_haptics_now(sent_targets: dict[str, float] | None, obs_for_haptics: dict | None) -> None:
            nonlocal haptics_was_active, haptics_applied_in_step
            if contact_haptics is None or frozen:
                return
            if not shared_state.contact_haptics_enabled:
                _clear_active_haptics(full_reset=False)
                haptics_applied_in_step = True
                return
            if not bool(getattr(teleop_device, "action_is_fresh", True)):
                # Skip differentiation on an isolated 20 ms UART monitor miss without clearing active resistance.
                haptics_applied_in_step = True
                return
            raw_leader_act = getattr(teleop_device, "last_action", None)
            if not (isinstance(raw_leader_act, dict) and isinstance(obs_for_haptics, dict) and isinstance(sent_targets, dict)):
                _clear_active_haptics(full_reset=False)
                return
            haptic_out = contact_haptics.step(
                leader_action=raw_leader_act,
                follower_action=sent_targets,
                observation=obs_for_haptics,
            )
            try:
                teleop_device.apply_haptics(
                    damping_mw=haptic_out.damping_mw,
                    spring_targets=haptic_out.spring_targets,
                )
                haptics_was_active = haptic_out.is_active
                haptics_applied_in_step = True
            except TeleopFeedbackError:
                shared_state.contact_haptics_enabled = False
                contact_haptics.reset()
                haptics_was_active = False
                haptics_applied_in_step = True
                logger.exception(
                    "[RTC_ENV] Leader contact haptics faulted; disabling haptics and continuing."
                )

        if contact_haptics is not None and hasattr(online_env, "post_send_action_callback"):
            def _on_post_send_action(sent_targets: dict[str, float], pre_step_obs: dict | None) -> None:
                if bool(getattr(teleop_device, "is_intervening", False)):
                    _apply_haptics_now(sent_targets, pre_step_obs)

            online_env.post_send_action_callback = _on_post_send_action

        was_intervening = False
        was_frozen = False
        leader_shadow_target: dict[str, float] | None = None
        _blend_s = float(getattr(cfg, "inference_handover_blend_s", 0.30))
        handover_blend_steps = 0 if _blend_s <= 0 else max(1, round(_blend_s * cfg.env.fps))
        sum_reward_episode = 0.0
        episode_intervention_steps = 0
        episode_total_steps = 0
        transitions_to_send: list[Transition] = []
        interaction_step = 0
        video_logging_cameras = list(getattr(cfg, "video_logging_cameras", ["top", "side"]))
        episode_log_buffer: list[dict] = []
        last_action: torch.Tensor | None = None
        episode_logging_freq = int(getattr(cfg, "episode_logging_freq", 0) or 0)
        shared_state.is_logging_episode = (episode_logging_freq > 0 and shared_state.episode_counter % episode_logging_freq == 0)
        can_preview_idle = (
            not sim_clock
            and bool(getattr(cfg, "use_rerun", False))
            and rerun_queue is not None
            and callable(getattr(online_env, "read_raw_observation", None))
            and bool(getattr(getattr(online_env, "robot", None), "cameras", None))
        )

        while shared_state.running and not shared_state.policy_ready_event.wait(timeout=0.1):
            pass
        if not shared_state.running:
            return
        logger.info("[ACTOR] Press '2' to start episode.")
        next_idle_preview_t = 0.0
        while shared_state.running:
            if teleop_device.get_teleop_events().get(TeleopEvents.START_EPISODE, False):
                break
            if can_preview_idle and time.monotonic() >= next_idle_preview_t:
                _push_rerun_camera_preview(online_env, cfg, shared_state, rerun_queue)
                next_idle_preview_t = time.monotonic() + 0.25
            time.sleep(0.1)
        if not shared_state.running:
            return

        obs, info = online_env.reset()
        env_processor.reset()
        action_processor.reset()
        if can_preview_idle:
            _push_rerun_camera_preview(online_env, cfg, shared_state, rerun_queue)

        raw_obs = obs
        transition = create_transition(observation=obs, info=info)
        transition[TransitionKey.COMPLEMENTARY_DATA] = {"subtask": [""] * (len(obs) if isinstance(obs, list) else 1)}
        transition = env_processor(transition)

        policy_fmt_obs = convert_env_obs_to_policy_format(transition[TransitionKey.OBSERVATION])
        _push_gripper_torque(shared_state, online_env)
        shared_state.update_observation(
            _obs_with_depth(policy_fmt_obs, transition[TransitionKey.OBSERVATION], cfg), False
        )
        if not standalone:
            shared_state.request_parameter_update()

            logger.info("[ACTOR] Loading new params, please wait before episode starts...")
            while shared_state.running:
                if shared_state.params_loaded_event.wait(timeout=0.5):
                    break
            logger.info("[ACTOR] Params loaded. Starting episode.")
        # Same ordering as the in-loop episode start: active before the approach so the
        # first chunk computes during it, then hold until it has landed.
        shared_state.set_episode_active(True)
        if teleop_feedback_supported:
            teleop_device.enable_torque()
            leader_torqued = True
            _ramp_leader(teleop_device, online_env.get_raw_joint_positions(), cfg.env.fps)
        _wait_for_first_chunk(action_queue, shared_state, cfg.env.fps)
        if getattr(cfg, "use_rerun", False) and rerun_queue is not None and shared_state.get_rerun_step() > 0:
            _enqueue_rerun_clear(rerun_queue, shared_state, cfg.env.fps)

        while shared_state.running:
            if not shared_state.episode_active:
                logger.info("[ACTOR] Episode ended. Press '2' on the keyboard to start the next episode...")
                next_idle_preview_t = 0.0
                while shared_state.running:
                    if teleop_device.get_teleop_events().get(TeleopEvents.START_EPISODE, False):
                        break
                    if can_preview_idle and time.monotonic() >= next_idle_preview_t:
                        _push_rerun_camera_preview(online_env, cfg, shared_state, rerun_queue)
                        next_idle_preview_t = time.monotonic() + 0.25
                    time.sleep(0.1)
                if not shared_state.running:
                    break

                logger.info("[ACTOR] Starting next episode.")

                obs, info = online_env.reset()
                env_processor.reset()
                action_processor.reset()
                _clear_active_haptics()
                if can_preview_idle:
                    _push_rerun_camera_preview(online_env, cfg, shared_state, rerun_queue)
                action_queue.clear()
                shared_state.clear_history()
                shared_state.clear_gripper_torques()
                shared_state.clear_velocities()
                shared_state.clear_torques()
                shared_state.set_last_action(None)
                shared_state.clear_subtask_state()
                shared_state.request_reset()
                if not standalone:
                    shared_state.request_parameter_update()
                was_intervening = False
                was_frozen = False
                leader_shadow_target = None
                shared_state.clear_pending_handover()
                shared_state.frozen = False
                last_action = None
                episode_log_buffer = []

                # Seed short-term memory + velocity/torque buffers when the sim scene executed a pre-roll trajectory
                # (e.g. 2.0 s synthetic table-lift -> carry history on lego_hold scenes).
                sim_robot = getattr(online_env, "robot", None)
                preroll_obs = getattr(sim_robot, "preroll_observations", None)
                if preroll_obs:
                    preroll_acts = getattr(sim_robot, "preroll_actions_deg", None) or []
                    for pre_idx, pre_raw in enumerate(preroll_obs):
                        if GRIPPER_TORQUE_KEY in pre_raw:
                            shared_state.push_gripper_torque(float(pre_raw[GRIPPER_TORQUE_KEY]))
                        pre_vel = [float(v) for k, v in pre_raw.items() if isinstance(k, str) and k.endswith(VELOCITY_SUFFIX)]
                        if pre_vel:
                            shared_state.push_velocity(pre_vel)
                        pre_trq = [float(v) for k, v in pre_raw.items() if isinstance(k, str) and k.endswith(".torque")]
                        if pre_trq:
                            shared_state.push_torque(pre_trq)
                        if shared_state.history_offsets is not None:
                            pre_tr = create_transition(observation=pre_raw, info={})
                            pre_tr[TransitionKey.COMPLEMENTARY_DATA] = {"subtask": [""]}
                            pre_tr = env_processor(pre_tr)
                            pre_fmt = convert_env_obs_to_policy_format(pre_tr[TransitionKey.OBSERVATION])
                            entry = {}
                            for hk in shared_state.history_offsets:
                                if hk == ACTION:
                                    if pre_idx < len(preroll_acts):
                                        entry[hk] = torch.as_tensor(preroll_acts[pre_idx][:action_dim], dtype=torch.float32).reshape(1, -1)
                                    else:
                                        entry[hk] = torch.zeros((1, action_dim), dtype=torch.float32)
                                elif hk.startswith("depth."):
                                    entry[hk] = pre_tr[TransitionKey.OBSERVATION][hk.removeprefix("depth.")].unsqueeze(0)
                                else:
                                    entry[hk] = pre_fmt[hk]
                            shared_state.push_history(entry)
                    env_processor.reset()

                raw_obs = obs
                transition = create_transition(observation=obs, info=info)
                transition[TransitionKey.COMPLEMENTARY_DATA] = {"subtask": [""] * (len(obs) if isinstance(obs, list) else 1)}
                transition = env_processor(transition)
                policy_fmt_obs = convert_env_obs_to_policy_format(transition[TransitionKey.OBSERVATION])
                _push_gripper_torque(shared_state, online_env)
                shared_state.update_observation(
                    _obs_with_depth(policy_fmt_obs, transition[TransitionKey.OBSERVATION], cfg), False
                )

                if not standalone:
                    logger.info("[ACTOR] Loading new params, please wait before episode starts...")
                    while shared_state.running:
                        if shared_state.params_loaded_event.wait(timeout=0.5):
                            break
                    logger.info("[ACTOR] Params loaded. Starting episode.")
                # Active BEFORE the leader approach: the observation is already published and
                # the follower does not move during the approach, so the first chunk computes
                # during that second instead of after it.
                shared_state.set_episode_active(True)
                if teleop_feedback_supported:
                    teleop_device.enable_torque()
                    leader_torqued = True
                    _ramp_leader(teleop_device, online_env.get_raw_joint_positions(), cfg.env.fps)
                _wait_for_first_chunk(action_queue, shared_state, cfg.env.fps)
                if getattr(cfg, "use_rerun", False) and rerun_queue is not None and shared_state.get_rerun_step() > 0:
                    _enqueue_rerun_clear(rerun_queue, shared_state, cfg.env.fps)

            grant_wait = 0.0
            if sim_clock:
                wait_start = time.perf_counter()
                if not shared_state.sim_take_step():
                    break
                grant_wait = time.perf_counter() - wait_start
                if recorder is None and videos is None and not getattr(cfg, "use_rerun", False):
                    # The policy reads the observation only after a grant's last step; with nothing recording,
                    # the images of the steps before it are not rendered (the sim robot repeats its last ones).
                    online_env.robot.skip_render = shared_state.sim_grant > 0
            start_time = time.perf_counter()

            # Freeze (console key f): hold the last executed target; the per-tick leader
            # feedback below keeps the leader on its (stationary) pose. Unfreeze resets
            # the policy and waits for a fresh chunk because frozen pauses inference and
            # the scene may have been rearranged by hand.
            frozen = shared_state.frozen and not was_intervening
            if was_frozen and not frozen:
                logger.info("[RTC_ENV] Unfrozen, resetting policy/queue")
                shared_state.clear_pending_handover()
                leader_shadow_target = None
                shared_state.request_reset()
                action_queue.clear()
                _wait_for_first_chunk(action_queue, shared_state, cfg.env.fps)
            elif frozen and not was_frozen:
                _clear_active_haptics()
                logger.info("[RTC_ENV] Frozen: follower and leader hold, nothing is recorded. Press f to resume.")
            was_frozen = frozen

            _t_action_start = time.perf_counter()
            if was_intervening:
                action = last_action if last_action is not None else _raw_joint_action(online_env, action_dim, "cpu")
            elif frozen:
                action = last_action if last_action is not None else _raw_joint_action(online_env, action_dim, "cpu")
            else:
                action = action_queue.get()
                if action is not None:
                    action = action[..., :action_dim]
                else:
                    shared_state.add_queue_starvation()
                    # Hold the last executed target rather than snapping to the raw pose: with
                    # a frozen follower (safety mode) the raw pose is the episode-start pose,
                    # and the snap is a >8 raw-deg step that trips the leader's ceiling.
                    action = last_action if last_action is not None else _raw_joint_action(online_env, action_dim, "cpu")
            _t_action_end = time.perf_counter()

            _t_step_start = time.perf_counter()
            _step_timings: dict = {}
            leader_fault: TeleopFeedbackError | None = None
            haptics_applied_in_step = False
            pre_step_raw_obs = (
                online_env.get_raw_observation() if hasattr(online_env, "get_raw_observation") else None
            )
            try:
                new_transition = step_env_and_process_transition(
                    env=online_env,
                    transition=transition,
                    action=action,
                    env_processor=env_processor,
                    action_processor=action_processor,
                    timings=_step_timings,
                )
            except TeleopFeedbackError as error:
                # The leader read raised inside the action pipeline, before env.step: the
                # follower did not move. Close the episode on the current state.
                leader_fault = error
                new_transition = transition.copy()
                new_transition[TransitionKey.REWARD] = 0.0
                new_transition[TransitionKey.DONE] = False
                new_transition[TransitionKey.TRUNCATED] = True
                new_transition[TransitionKey.INFO] = {}
                new_transition[TransitionKey.COMPLEMENTARY_DATA] = {}
            _t_step_end = time.perf_counter()
            shared_state.add_env_step_detail(
                robot_step=_step_timings.get("robot_step", 0.0),
                obs_proc=_step_timings.get("obs_proc", 0.0),
                action_proc=_step_timings.get("action_proc", 0.0),
            )
            _t_post_step_start = time.perf_counter()

            if TransitionKey.COMPLEMENTARY_DATA not in new_transition:
                new_transition[TransitionKey.COMPLEMENTARY_DATA] = {}
            if "subtask" not in new_transition[TransitionKey.COMPLEMENTARY_DATA]:
                new_transition[TransitionKey.COMPLEMENTARY_DATA]["subtask"] = [""] * (
                    len(new_transition[TransitionKey.OBSERVATION])
                    if isinstance(new_transition[TransitionKey.OBSERVATION], list)
                    else 1
                )

            executed_action = new_transition[TransitionKey.COMPLEMENTARY_DATA].get("teleop_action", action)
            # A teleop override is the rig's own width; the policy's chunk (and the buffer's
            # action column) is the padded layout width. Zero-fill the pad columns.
            executed_action = torch.nn.functional.pad(executed_action, (0, action_dim - executed_action.shape[-1]))
            last_action = executed_action
            shared_state.set_last_action(executed_action)
            reward = new_transition[TransitionKey.REWARD]
            done = new_transition.get(TransitionKey.DONE, False)
            truncated = new_transition.get(TransitionKey.TRUNCATED, False)

            sum_reward_episode += float(reward)
            episode_total_steps += 1
            if reward > 0:
                logger.info("[ACTOR] Received transition with reward: %s", reward)

            intervention_info = new_transition[TransitionKey.INFO]
            is_intervening = intervention_info.get(TeleopEvents.IS_INTERVENTION, False)

            info_success = intervention_info.get(TeleopEvents.SUCCESS, False)
            info_terminate = intervention_info.get(TeleopEvents.TERMINATE_EPISODE, False)
            if done or truncated or info_success or info_terminate:
                logger.info(
                    "[ACTOR EPISODE_END_DEBUG] step=%s | done=%s truncated=%s | success=%s terminate=%s | reward=%s",
                    episode_total_steps, done, truncated, info_success, info_terminate, reward,
                )

            if is_intervening:
                episode_intervention_steps += 1
                if contact_haptics is not None and not frozen and leader_fault is None and not haptics_applied_in_step:
                    obs_for_haptics = (
                        online_env.get_pre_step_raw_observation()
                        if hasattr(online_env, "get_pre_step_raw_observation")
                        else pre_step_raw_obs
                    )
                    if obs_for_haptics is None and hasattr(online_env, "get_raw_observation"):
                        obs_for_haptics = online_env.get_raw_observation()
                    sent_targets = (
                        online_env.get_last_sent_joint_targets()
                        if hasattr(online_env, "get_last_sent_joint_targets")
                        else None
                    )
                    if sent_targets is None and hasattr(online_env, "get_last_requested_joint_targets"):
                        req = online_env.get_last_requested_joint_targets()
                        if isinstance(req, dict):
                            sent_targets = {
                                k: (float(v.item()) if isinstance(v, torch.Tensor) else float(v))
                                for k, v in req.items()
                            }
                    if sent_targets is None and hasattr(getattr(online_env, "robot", None), "action_features"):
                        act_vec = executed_action.detach().float().cpu().reshape(-1)
                        sent_targets = {
                            key: float(val)
                            for key, val in zip(online_env.robot.action_features, act_vec, strict=False)
                        }
                    _apply_haptics_now(sent_targets, obs_for_haptics)
            elif not was_intervening:
                if contact_haptics is not None:
                    _clear_active_haptics(full_reset=False)
                    obs_passive = (
                        online_env.get_pre_step_raw_observation()
                        if hasattr(online_env, "get_pre_step_raw_observation")
                        else pre_step_raw_obs
                    )
                    if isinstance(obs_passive, dict) and hasattr(contact_haptics, "observe_passive"):
                        contact_haptics.observe_passive(obs_passive)
                # Skipped on the release tick: key 5 already re-torqued the leader holding its own
                # pose, and the follower can sit past the per-step ceiling. Subsequent ticks slew
                # leader_shadow_target smoothly onto the follower without blocking policy execution.
                if not getattr(online_env, "send_actions_to_robot", True):
                    requested_targets = online_env.get_last_requested_joint_targets()
                    feedback = {
                        key: value.item() if isinstance(value, torch.Tensor) else float(value)
                        for key, value in (requested_targets or {}).items()
                    }
                else:
                    feedback = {}
                    for key, value in new_transition[TransitionKey.OBSERVATION].items():
                        if key.endswith(".pos"):
                            feedback[key] = value.item() if isinstance(value, torch.Tensor) else float(value)
                if feedback and teleop_feedback_supported and leader_fault is None:
                    if leader_shadow_target is not None:
                        leader_shadow_target, converged = _step_leader_shadow(
                            leader_shadow_target, feedback, cfg.env.fps
                        )
                        send_feedback = feedback if converged else leader_shadow_target
                        if converged:
                            leader_shadow_target = None
                    else:
                        send_feedback = feedback
                    try:
                        teleop_device.send_feedback(send_feedback)
                    except TeleopFeedbackError as error:
                        leader_fault = error
            if leader_fault is not None:
                # The fault already unloaded the leader. End the episode cleanly (frames kept,
                # follower parks) instead of killing the worker; the next episode start's
                # enable_torque() re-raises if the leader is still dead.
                logger.error("[RTC_ENV] Leader faulted and unloaded; ending the episode: %s", leader_fault)
                truncated = True
                leader_torqued = False

            with shared_state.lock:
                cached_tokens = shared_state.cached_subtask_tokens
                cached_masks = shared_state.cached_subtask_masks
                if cached_tokens is not None and cached_masks is not None:
                    subtask_tokens = cached_tokens.clone()
                    subtask_masks = cached_masks.clone()
                else:
                    max_len = int(getattr(cfg.policy, "max_decoding_steps", 0))
                    subtask_tokens = torch.zeros(max_len, dtype=torch.long)
                    subtask_masks = torch.zeros(max_len, dtype=torch.bool)

            # The generated subtask rides the buffer's canonical column so online
            # transitions look exactly like annotated offline frames to the learner.
            subtask_name_now, subtask_idx_now = shared_state.subtask_snapshot()
            complementary_info = {
                "discrete_penalty": torch.tensor([
                    new_transition[TransitionKey.COMPLEMENTARY_DATA].get("discrete_penalty", 0.0)
                ]),
                TeleopEvents.IS_INTERVENTION.value: torch.tensor([float(is_intervening)], dtype=torch.float32),
                "subtask_index": torch.tensor([subtask_idx_now], dtype=torch.long),
            }
            # Only carry subtask tensors when the policy actually generates them
            # (pi05: max_decoding_steps>0). Empty (0,) tensors would later trip
            # compute_episode_stats during buffer→dataset serialization.
            if subtask_tokens.numel() > 0:
                complementary_info["subtask_tokens"] = subtask_tokens
                complementary_info["subtask_masks"] = subtask_masks

            # Carry raw CURRENT-state depth into the buffer under the offline cache's key
            # (depth.{cam}.depth) so online/offline batches concatenate without padding and the
            # trainer/sampler treat both identically (incl. next_depth.* for the critic target).
            # Pulled from the unfiltered transition so depth stays aligned with `state`; gated on
            # the policy's pointmap_config, not the camera's use_depth (mirrors rl/actor.py).
            if getattr(cfg.policy, "pointmap_config", None) is not None:
                for key, val in transition[TransitionKey.OBSERVATION].items():
                    if isinstance(key, str) and key.endswith(".depth"):
                        complementary_info[f"depth.{key}"] = val

            observation = convert_env_obs_to_policy_format(transition[TransitionKey.OBSERVATION])
            next_observation = convert_env_obs_to_policy_format(new_transition[TransitionKey.OBSERVATION])

            # Short-term memory: one completed (state, action) entry per control step,
            # the same (state, action, depth) this frame gets in the learner buffer.
            # Depth uses the buffer's canonical complementary key (depth.{cam}.depth),
            # pulled unbatched from the unfiltered transition like the block above.
            if shared_state.history_offsets is not None and not frozen:
                entry = {}
                for k in shared_state.history_offsets:
                    if k == ACTION:
                        entry[k] = executed_action[..., :action_dim].reshape(1, -1)
                    elif k.startswith("depth."):
                        entry[k] = transition[TransitionKey.OBSERVATION][k.removeprefix("depth.")].unsqueeze(0)
                    else:
                        entry[k] = observation[k]
                shared_state.push_history(entry)
            # Images go on-wire as uint8 to match the offline buffer's uint8 storage
            # (so online/offline batches concatenate) and to shrink the gRPC payload 4x.
            state_send = {k: v.mul(255).clamp(0, 255).to(torch.uint8) if "image" in k else v for k, v in observation.items()}
            next_state_send = {k: v.mul(255).clamp(0, 255).to(torch.uint8) if "image" in k else v for k, v in next_observation.items()}
            transition_to_send = Transition(
                state=state_send,
                action=executed_action[..., :action_dim],
                reward=reward,
                next_state=next_state_send,
                done=done,
                truncated=truncated,
                complementary_info=complementary_info,
            )
            _t_move_cpu_start = time.perf_counter()
            transition_cpu = move_transition_to_device(transition_to_send, "cpu")
            _t_move_cpu_end = time.perf_counter()
            if not standalone:
                transitions_to_send.append(transition_cpu)

            if recorder is not None and not frozen:
                recorder.add_frame(
                    raw_obs, executed_action,
                    is_intervention=is_intervening, subtask_index=subtask_idx_now, subtask=subtask_name_now or "",
                    policy_index=shared_state.active_policy,
                )
            if videos is not None and not frozen:
                videos.put(raw_obs)
            if recorder is not None or videos is not None:
                raw_obs = online_env.get_raw_observation()

            next_policy_fmt_obs = next_observation
            if standalone and shared_state.is_logging_episode and not frozen:
                episode_log_buffer.append({
                    "obs": {
                        k: (transition_cpu["next_state"][k].clone() if "image" in k
                            else v.detach().cpu().clone())
                        for k, v in next_policy_fmt_obs.items()
                    },
                    "action": transition_cpu[ACTION].detach().cpu().clone() if isinstance(transition_cpu.get(ACTION), torch.Tensor) else transition_cpu.get(ACTION),
                    "reward": float(reward),
                    "done": bool(done),
                    "subtask_text": "",
                })
            _t_rerun_start = time.perf_counter()
            if getattr(cfg, "use_rerun", False) and rerun_queue is not None:
                # Bare robot keys (top, top.depth, {joint}.pos) — log_rerun_data namespaces them to
                # the same observation.*/action.* entities teleop/record show, so the viewer layout
                # matches teleop. Actions are the executed v3-frame joint targets.
                obs_log: dict = {}
                for key, val in next_policy_fmt_obs.items():
                    if "image" in key:
                        val_np = val[0].cpu().numpy() if val.ndim == 4 else val.cpu().numpy()
                        obs_log[key.removeprefix("observation.images.")] = val_np.transpose(1, 2, 0)
                for key, val in new_transition[TransitionKey.OBSERVATION].items():
                    if isinstance(key, str) and key.endswith(".depth"):
                        obs_log[key] = val.cpu().numpy() if isinstance(val, torch.Tensor) else val
                if hasattr(online_env, "get_raw_joint_positions"):
                    raw = online_env.get_raw_joint_positions()
                    obs_log.update({j_name: float(j_val) for j_name, j_val in raw.items()})
                if hasattr(online_env, "get_raw_observation"):
                    raw = online_env.get_raw_observation()
                    obs_log.update({key: float(val) for key, val in raw.items() if key.endswith(".torque")})
                act_np = executed_action.detach().float().cpu().numpy().reshape(-1)[:action_dim]
                act_log = {name: float(v) for name, v in zip(_JOINT_ORDER, act_np, strict=False)}
                r_step = shared_state.next_rerun_step()
                with contextlib.suppress(queue.Full):
                    rerun_queue.put_nowait((r_step, r_step / cfg.env.fps, obs_log, act_log))
            _t_rerun_end = time.perf_counter()

            if not frozen:
                _push_gripper_torque(shared_state, online_env)

            if was_intervening != is_intervening:
                from lerobot.utils.constants import OBS_STATE

                is_rel_policy = _is_relative_action_policy(cfg, policy)
                state_now = next_policy_fmt_obs.get(OBS_STATE) if is_rel_policy else None
                if is_intervening:
                    leader_shadow_target = None
                    shared_state.clear_pending_handover()
                    action_queue.set_handover_ref_state(
                        state_now.detach().cpu() if state_now is not None else None
                    )
                    logger.info("[RTC_ENV] Intervention started: keeping background inference warm.")
                else:
                    abs_dims = tuple(getattr(cfg.policy, "delta_absolute_dims", ()))
                    clamp_fn = (
                        (lambda ch, obs=next_policy_fmt_obs: bound_policy_actions(ch, obs, policy))
                        if policy is not None
                        else None
                    )
                    blended = action_queue.handover_blend(
                        executed_action.detach().cpu(),
                        current_state=state_now.detach().cpu() if state_now is not None else None,
                        blend_steps=handover_blend_steps,
                        abs_dims=abs_dims,
                        clamp_fn=clamp_fn,
                    )
                    if blended:
                        shared_state.clear_pending_handover()
                    else:
                        shared_state.set_pending_handover(executed_action, state_now)
                    if teleop_feedback_supported:
                        leader_shadow_target = _current_leader_pose(teleop_device)
                    if shared_state.frozen:
                        # Operator froze while intervening: reset and idle on transition out.
                        shared_state.clear_pending_handover()
                        shared_state.request_reset()
                        action_queue.clear()
                    logger.info(
                        "[RTC_ENV] Intervention released: warm queue blended=%s (%d steps, %.0f ms), qsize=%d",
                        blended,
                        handover_blend_steps,
                        handover_blend_steps * 1000.0 / max(float(cfg.env.fps), 1.0),
                        action_queue.qsize(),
                    )
                    _clear_active_haptics()
                was_intervening = is_intervening

            shared_state.update_observation(
                _obs_with_depth(next_policy_fmt_obs, new_transition[TransitionKey.OBSERVATION], cfg),
                is_intervening,
            )
            transition = new_transition
            interaction_step += 1
            shared_state.current_step = interaction_step
            if step_reward is not None and not frozen:
                rl_row = step_reward.step()
                rl_row["subtask"] = subtask_name_now or ""
            if auto_subtasks is not None:  # sim: the body poses walk the subtask script (robots/rebot_b601_sim/tasks.py scorer)
                want = auto_subtasks.poll()
                if want != shared_state.subtask_cursor:
                    cursor = shared_state.advance_subtask(want - shared_state.subtask_cursor)
                    why = auto_subtasks.events[-1]["why"] if auto_subtasks.events else "resync"
                    logger.info("[SUBTASK] auto %s -> [%d/%d] %s", why, cursor + 1, len(shared_state.subtask_script), shared_state.subtask_script[cursor][0])
                if bool(getattr(cfg.policy, "caption_include_motion", False)) and hasattr(auto_subtasks, "motion_oracle"):
                    shared_state.set_motion_phrase(auto_subtasks.motion_oracle())
            if sim_clock:
                shared_state.sim_step_done()

            if done or truncated:
                logger.info(
                    "[ACTOR] Global step %s: Episode ended. reward=%s | done=%s truncated=%s | success=%s terminate=%s",
                    interaction_step, sum_reward_episode, done, truncated, info_success, info_terminate,
                )
                shared_state.set_episode_active(False)
                rl_rows_snapshot = list(step_reward.rows) if step_reward is not None else None
                rl_summary = step_reward.episode_summary() if step_reward is not None else None
                if auto_subtasks is not None:
                    # Snapshot before the park: the sim's park resets the scene and with it the scorer.
                    episode_record = dict(
                        episode=shared_state.episode_counter,
                        success=bool(info_success),
                        reward=auto_subtasks.reward,
                        stage=auto_subtasks.stage_name,
                        events=list(auto_subtasks.events),
                        **(auto_subtasks.episode_extra() if hasattr(auto_subtasks, "episode_extra") else {}),
                        **({"rl": rl_summary} if rl_summary else {}),
                    )
                record_park = None
                if info_success and (recorder is not None or videos is not None):
                    # Key 1 ends the episode at the rest pose: the park's frames ride along, each one
                    # the observation before the tick plus the ramp target as the executed action.
                    def record_park(target: dict[str, float], subtask_index=subtask_idx_now, subtask=subtask_name_now or "") -> None:
                        nonlocal raw_obs
                        action = torch.tensor([target[key] for key in online_env.robot.action_features])
                        if recorder is not None:
                            recorder.add_frame(
                                raw_obs, action,
                                is_intervention=False, subtask_index=subtask_index, subtask=subtask,
                                policy_index=shared_state.active_policy,
                            )
                        if videos is not None:
                            videos.put(raw_obs)
                        raw_obs = online_env.read_raw_observation()

                _clear_active_haptics()
                _return_to_rest(
                    online_env,
                    teleop_device,
                    cfg.env.fps,
                    leader_torqued,
                    on_step=record_park,
                    leader_shadow_pos=leader_shadow_target if not is_intervening else None,
                )
                leader_torqued = False
                leader_shadow_target = None
                if can_preview_idle:
                    _push_rerun_camera_preview(online_env, cfg, shared_state, rerun_queue)
                if recorder is not None:
                    recorder.save_episode(episode_success=bool(info_success))
                if videos is not None:
                    scene_label = getattr(getattr(cfg.env, "robot", None), "scene", None) or getattr(cfg, "job_name", "sim")
                    ep_num = shared_state.episode_counter
                    reward_title = (
                        f"{scene_label} ep{ep_num}: return {rl_summary['ret']:+.3f} "
                        f"(reach {rl_summary['reach']:+.3f}, bonus {rl_summary['bonus']:+.3f}, tip {rl_summary['min_d_tip_cm']:.1f}cm)"
                        if rl_summary
                        else f"{scene_label} ep{ep_num}"
                    )
                    videos.end_episode(reward_rows=rl_rows_snapshot, reward_title=reward_title)
                if rl_rows_snapshot:
                    rl_path = Path(cfg.output_dir) / f"rl_rewards_ep{shared_state.episode_counter}.json"
                    rl_path.write_text(
                        json.dumps(
                            rl_rows_snapshot,
                            default=lambda o: o.item() if isinstance(o, np.generic) else o.tolist(),
                        )
                    )
                if auto_subtasks is not None:
                    events_path = Path(cfg.output_dir) / "subtask_events.json"
                    past = json.loads(events_path.read_text()) if events_path.exists() else []
                    events_path.write_text(json.dumps(past + [episode_record], indent=1))

                if standalone:
                    if shared_state.is_logging_episode:
                        log_dir = os.path.join(
                            cfg.output_dir,
                            "logging_episodes",
                            f"episode_{shared_state.episode_counter:06d}",
                        )
                        _finalize_rtc_inference_log(
                            episode_log_buffer=episode_log_buffer,
                            trainer=trainer,
                            policy=policy,
                            cfg=cfg,
                            log_dir=log_dir,
                            episode_counter=shared_state.episode_counter,
                            video_logging_cameras=video_logging_cameras,
                        )
                        episode_log_buffer = []

                    shared_state.episode_counter += 1
                    shared_state.is_logging_episode = (
                        episode_logging_freq > 0
                        and shared_state.episode_counter % episode_logging_freq == 0
                    )
                    transitions_to_send = []
                else:
                    if transitions_to_send:
                        push_transitions_to_transport_queue(transitions_to_send, transitions_queue)
                        transitions_to_send = []

                    intervention_rate = episode_intervention_steps / max(episode_total_steps, 1)
                    interactions_queue.put(
                        python_object_to_bytes({
                            "Episodic reward": sum_reward_episode,
                            "Interaction step": interaction_step,
                            "Episode intervention": int(episode_intervention_steps > 0),
                            "Intervention rate": intervention_rate,
                        })
                    )

                sum_reward_episode = 0.0
                episode_intervention_steps = 0
                episode_total_steps = 0

            _t_post_step_end = time.perf_counter()
            shared_state.add_env_post_step_detail(
                post_step=_t_post_step_end - _t_post_step_start,
                move_cpu=_t_move_cpu_end - _t_move_cpu_start,
                rerun=_t_rerun_end - _t_rerun_start,
            )

            dt_s = time.perf_counter() - start_time
            shared_state.env_active_time_total += dt_s
            shared_state.add_env_step_breakdown(
                action_get=_t_action_end - _t_action_start,
                step=_t_step_end - _t_step_start,
            )
            if sim_clock:
                shared_state.add_env_wait_time(grant_wait)
            else:
                shared_state.add_env_wait_time(max(0.0, action_interval - dt_s))
                precise_sleep(max(0.0, action_interval - dt_s))

        logger.info("[RTC_ENV] Thread shut down.")
    except Exception as exc:
        logger.error("[RTC_ENV] Fatal exception: %s", exc)
        logger.error(traceback.format_exc())
    finally:
        if contact_haptics is not None and haptics_was_active:
            with contextlib.suppress(Exception):
                teleop_device.clear_haptics()
            haptics_was_active = False
        if shared_state.episode_active:
            try:
                _return_to_rest(online_env, teleop_device, cfg.env.fps, leader_torqued)
            except Exception:
                logger.error("[RTC_ENV] Return to rest failed:\n%s", traceback.format_exc())
            shared_state.set_episode_active(False)
        if recorder is not None:
            recorder.finalize()
        if videos is not None:
            videos.close()




def _save_log_image(value: torch.Tensor, path: str) -> None:
    img = value.detach().cpu()
    while img.ndim > 3 and img.shape[0] == 1:
        img = img.squeeze(0)
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = img.permute(1, 2, 0)
    if img.ndim not in (2, 3):
        return
    img_np = img.numpy()
    if img_np.dtype != np.uint8:
        if np.nanmax(img_np) <= 5.0:
            img_np = img_np * 255.0
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    if img_np.ndim == 3 and img_np.shape[-1] == 1:
        img_np = img_np[..., 0]
    Image.fromarray(img_np).save(path)


def _finalize_rtc_inference_log(
    *,
    episode_log_buffer: list[dict],
    trainer: Trainer | None,
    policy: nn.Module | None,
    cfg,
    log_dir: str,
    episode_counter: int,
    video_logging_cameras: list[str],
) -> None:
    if not episode_log_buffer:
        return

    os.makedirs(log_dir, exist_ok=True)
    critic_values: list[float] = []
    critic_subsample = max(1, int(getattr(cfg, "critic_subsample", 1) or 1))

    logger.info("[RTC_INFERENCE] Saving %d frames for episode %d", len(episode_log_buffer), episode_counter)
    for step_idx, frame in enumerate(episode_log_buffer):
        for key, value in frame["obs"].items():
            if "image" not in key or not isinstance(value, torch.Tensor):
                continue
            camera_name = key.split(".")[-1]
            if camera_name not in video_logging_cameras:
                continue
            _save_log_image(value, os.path.join(log_dir, f"step_{step_idx:06d}_{camera_name}.png"))

    if trainer is not None and policy is not None:
        logger.info("[RTC_INFERENCE] Running local critic values for episode %d", episode_counter)
        with torch.no_grad():
            for step_idx in range(0, len(episode_log_buffer), critic_subsample):
                frame = episode_log_buffer[step_idx]
                action = frame.get("action")
                if not isinstance(action, torch.Tensor):
                    action_dim = _action_dim(cfg)
                    action = torch.zeros(action_dim, dtype=torch.float32)
                # episode_log_buffer stores images as uint8; critic preprocessor
                # expects float32 in [0, 1], so convert image keys on the fly.
                obs_f32 = {
                    k: (v.float() / 255.0
                        if "image" in k and isinstance(v, torch.Tensor) and v.dtype == torch.uint8
                        else v)
                    for k, v in frame["obs"].items()
                }
                transition = Transition(
                    state=obs_f32,
                    action=action,
                    reward=float(frame.get("reward", 0.0)),
                    next_state=obs_f32,
                    done=bool(frame.get("done", False)),
                    truncated=False,
                    complementary_info={},
                )
                try:
                    value = trainer.critic_value_for_logging(
                        policy=policy,
                        transition=transition,
                        device=str(cfg.policy.device),
                        cfg=cfg,
                    )
                except Exception as exc:
                    logger.warning("[RTC_INFERENCE] Critic logging failed at step %d: %s", step_idx, exc)
                    value = None
                if value is not None:
                    critic_values.append(float(value))

    with open(os.path.join(log_dir, "critic_values.json"), "w") as f:
        json.dump(critic_values, f)

    if critic_values:
        plt.figure(figsize=(10, 5))
        plt.plot(critic_values)
        plt.title(f"Critic Values - Episode {episode_counter}")
        plt.xlabel("Step")
        plt.ylabel("Value")
        plt.grid(True)
        plt.savefig(os.path.join(log_dir, "critic_plot.png"))
        plt.close()

    try:
        save_video_with_critic_overlay(
            log_dir,
            critic_values,
            camera_names=video_logging_cameras,
            fps=cfg.env.fps,
            subtask_texts=[frame.get("subtask_text", "") for frame in episode_log_buffer],
            subsample=critic_subsample,
        )
        logger.info("[RTC_INFERENCE] Video generated for episode %d", episode_counter)
    except Exception as exc:
        logger.error("[RTC_INFERENCE] Failed to generate video: %s", exc)



def _warmup_observation(cfg, history_offsets: dict[str, list[int]] | None, action_dim: int) -> dict:
    """A deployment-shaped observation: this rig's cameras and state under their canonical
    names (roles the rig lacks stay absent), raw depth where the policy reads it, and the
    history windows of an episode start. The prompt, presence masks and history stack then
    match the live batch, so the kernels warmed are the ones the episode runs."""
    env = cfg.env
    obs = {}
    for key, feature in env.features.items():
        name = env.features_map.get(key, key)
        if name in cfg.policy.input_features:
            obs[name] = torch.zeros(1, *feature.shape, dtype=torch.float32)
    if _reads_depth(cfg):
        for cam, camera in getattr(env.robot, "cameras", {}).items():
            if getattr(camera, "use_depth", False):
                image_key = f"{OBS_IMAGES}.{cam}"
                role = env.features_map.get(image_key, image_key).rsplit(".", 1)[-1]
                obs[f"observation.depth.{role}"] = torch.zeros(camera.height, camera.width, dtype=torch.uint16)
    if history_offsets is not None:
        current = dict(obs)
        for key, value in obs.items():
            if key.startswith("observation.depth."):
                current[f"depth.{key.removeprefix('observation.depth.')}.depth"] = value.unsqueeze(0)
        obs.update(assemble_history_windows([], history_offsets, current, action_dim))
    return obs


def _push_gripper_torque(shared_state: RTCSharedState, online_env) -> None:
    """Add the gripper torque and the motor velocities of the env's last reset/step to the prompt inputs."""
    if not hasattr(online_env, "get_raw_observation"):
        return
    raw = online_env.get_raw_observation()
    if GRIPPER_TORQUE_KEY in raw:
        shared_state.push_gripper_torque(float(raw[GRIPPER_TORQUE_KEY]))
    # Motor order, the order of the dataset's observation.velocity column.
    velocity = [float(value) for key, value in raw.items() if isinstance(key, str) and key.endswith(VELOCITY_SUFFIX)]
    if velocity:
        shared_state.push_velocity(velocity)
    torque = [float(value) for key, value in raw.items() if isinstance(key, str) and key.endswith(".torque")]
    if torque:
        shared_state.push_torque(torque)


def _velocity(shared_state: RTCSharedState, cfg) -> list[float] | None:
    """Smoothed motor velocities (deg/s) over the last control steps; None = off or no reading yet."""
    velocities = shared_state.velocity_snapshot()
    if not getattr(cfg.policy, "velocity", False) or not velocities:
        return None
    return smooth_velocity(np.array(velocities))[-1].tolist()


def _gripper_torque_level(shared_state: RTCSharedState, cfg) -> int:
    """Prompt level of the gripper torque over the last control steps; 0 = off or no reading yet."""
    gripper_torque = getattr(cfg.policy, "gripper_torque", None)
    torques = shared_state.gripper_torque_snapshot()
    if gripper_torque is None or gripper_torque.levels <= 0 or not torques:
        return 0
    smoothed = smooth_gripper_torque(np.array(torques))[-1:]
    level = gripper_torque_levels(smoothed, gripper_torque.levels, gripper_torque.low, gripper_torque.high)
    return int(level[0])


def _constant_inference_metadata(cfg) -> dict | None:
    """Quality 5, no mistakes, speed 5 when metadata steering is on, else None."""
    memory_cfg = getattr(cfg.policy, "memory", None)
    if memory_cfg is None or not memory_cfg.metadata_enabled:
        return None
    return {"quality": 5, "mistake": False, "speed": 5}


def _merge_subtask_metadata(constants: dict | None, shared_state: RTCSharedState) -> dict | None:
    """The constants plus the step's precision/contact (only keys the script sets).
    Metadata off stays None; no per-step keys leaves the constants unchanged."""
    if constants is None:
        return None
    return {**constants, **shared_state.subtask_metadata_snapshot()}


def _build_inference_policy(cfg, trainer, device, should_init_critic: bool) -> tuple:
    """Policy + processors from ``cfg.policy.pretrained_path``, on ``device``, compiled when asked."""
    logger.info("[RTC_INFERENCE] Building policy and processors from %s...", cfg.policy.pretrained_path)
    policy = trainer.make_inference_policy(cfg)
    if should_init_critic and not hasattr(policy, "critic"):
        init_critic = getattr(policy, "init_critic", None)
        if callable(init_critic):
            init_critic()
    policy = policy.to(device).eval()
    preprocessor, postprocessor = trainer.make_inference_processors(cfg)
    policy.preprocessor = preprocessor
    policy.postprocessor = postprocessor

    if getattr(cfg.policy, "torch_compile", False):
        import torch._dynamo as _dynamo
        _dynamo.config.suppress_errors = True
        try:
            action_expert = policy._action_expert()
            action_expert.forward_with_context = torch.compile(
                action_expert.forward_with_context,
                mode="reduce-overhead",
                fullgraph=False,
            )
            logger.info("[RTC_INFERENCE] torch.compile applied to action expert.")
        except Exception as e:
            logger.warning("[RTC_INFERENCE] Could not compile action expert: %s", e)
    if getattr(policy.config, "rtc_config", None) is None or not policy.config.rtc_config.enabled:
        raise RuntimeError("RTC inference requires policy.config.rtc_config.enabled=True")
    return policy, preprocessor, postprocessor


def _warmup_policy(policy, trainer, preprocessor, cfg, device, shared_state: RTCSharedState, n_calls: int = 2) -> None:
    """First forwards on a deployment-shaped batch before the operator can start an
    episode: lazy CUDA init, cudnn autotune and (when enabled) compile/graph capture land
    here instead of in the first chunk, where they starve the queue. A failure here is the
    failure the first chunk would have hit, so it raises before any episode starts."""
    logger.info("[RTC_INFERENCE] Warming up policy (%d calls) - please wait...", n_calls + 1)
    execution_horizon = policy.config.rtc_config.execution_horizon
    action_dim = _action_dim(cfg)
    subtask, _ = shared_state.subtask_snapshot()
    batch = trainer.build_inference_batch(
        _warmup_observation(cfg, shared_state.history_offsets, action_dim),
        cfg.policy.task,
        cfg,
        preprocessor=preprocessor,
        robot_type=cfg.env.robot.type if hasattr(cfg.env, "robot") else "",
        subtask=subtask,
        metadata=_merge_subtask_metadata(_constant_inference_metadata(cfg), shared_state),
        subtask_metadata=shared_state.subtask_metadata_snapshot(),
        velocities=[],
        torques=[],
        last_action=None,
        policy=policy,
    )
    dummy_prev = torch.zeros(execution_horizon, action_dim, device=device, dtype=torch.float32)
    with torch.no_grad():
        # No-prefix calls (first chunk of an episode), then one with a leftover prefix.
        for i, prev in enumerate([None] * n_calls + [dummy_prev]):
            if device.type == "cuda":
                torch.cuda.synchronize()
            torch.compiler.cudagraph_mark_step_begin()
            policy.predict_action_chunk(
                batch, inference_delay=0, prev_chunk_left_over=prev, execution_horizon=execution_horizon
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            logger.info("[RTC_INFERENCE] Warmup call %d/%d complete.", i + 1, n_calls + 1)
    if hasattr(policy, "reset"):
        policy.reset()
    logger.info("[RTC_INFERENCE] Warmup done. Policy is ready.")


def act_with_policy_rtc_inference(
    cfg,
    trainer: Trainer,
    shutdown_event,
    post_inference_hook_factory=None,
) -> None:
    """Run standalone generic inference with the shared RTC ActionQueue runtime.

    ``post_inference_hook_factory(policy, preprocessor, postprocessor, device, cfg)``
    (optional) is called once after the policy + processors are built; it returns
    a ``hook(latest_obs)`` callable (or None) run in the inference thread each
    cycle. Used by inference_w_attn to stream live attention maps.
    """
    set_seed(cfg.seed)
    device_name = getattr(cfg.policy, "actor_device", None) or cfg.policy.device
    device = get_safe_torch_device(device_name, log=True)
    cfg.policy.device = str(device)

    if getattr(cfg.policy, "rtc_config", None) is None:
        cfg.policy.rtc_config = RTCConfig()
    cfg.policy.rtc_config.enabled = True

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    rerun_queue = None
    rerun_thread = None
    if getattr(cfg, "use_rerun", False):
        import rerun as rr
        from lerobot.utils.visualization_utils import reset_rerun_session_state

        reset_rerun_session_state()
        os.environ.setdefault("RERUN_FLUSH_NUM_BYTES", "8000")
        # Fresh app id (was "lerobot_inference"): the viewer caches blueprints per app id, and the
        # old id's blueprint predates the teleop-style entity naming (would render black panels).
        if getattr(cfg, "rerun_save", False):
            rr.init("lerobot_rtc_inference", spawn=False)
            rr.save(str(Path(cfg.output_dir) / "rerun.rrd"))
        else:
            memory_limit = os.getenv("LEROBOT_RERUN_MEMORY_LIMIT", "25%")
            rr.init("lerobot_rtc_inference", spawn=False)
            rr.spawn(memory_limit=memory_limit)
        rerun_queue = queue.Queue(maxsize=2)

    should_init_critic = not bool(getattr(cfg, "skip_critic", False)) and int(getattr(cfg, "episode_logging_freq", 0) or 0) > 0
    policy, preprocessor, postprocessor = _build_inference_policy(cfg, trainer, device, should_init_critic)
    policies = [(policy, preprocessor, postprocessor)]
    policy_names = [str(cfg.policy.pretrained_path)]
    alt_path = getattr(cfg, "inference_alt_checkpoint_path", None)
    if alt_path is not None:
        # Model 1 (console key p). Same policy config, so the architecture matches by
        # construction; its own processor stats, else _saved_processor_path would fall
        # back to another checkpoint's silently.
        alt_path = Path(alt_path).expanduser().resolve()
        if not (alt_path / "policy_preprocessor.json").is_file():
            raise FileNotFoundError(f"inference_alt_checkpoint_path has no policy_preprocessor.json: {alt_path}")
        primary_path = cfg.policy.pretrained_path
        cfg.policy.pretrained_path = alt_path
        policies.append(_build_inference_policy(cfg, trainer, device, should_init_critic=False))
        cfg.policy.pretrained_path = primary_path
        policy_names.append(str(alt_path))

    logger.info("[RTC_INFERENCE] Setting up environment...")
    send_actions_to_robot = bool(getattr(cfg, "inference_send_actions_to_robot", True))
    if not send_actions_to_robot:
        logger.warning(
            "[RTC_INFERENCE] SAFETY MODE: follower actions are disabled; "
            "observations are still read and requested actions are routed to teleoperator feedback."
        )
    online_env, teleop_device = make_robot_env(
        cfg=cfg.env,
        send_actions_to_robot=send_actions_to_robot,
    )
    try:
        if not send_actions_to_robot:
            _validate_inference_action_routing(online_env, teleop_device)
        env_processor, action_processor = make_processors(
            online_env, teleop_device, cfg.env, cfg.policy.device
        )

        shared = RTCSharedState()
        shared.running = not shutdown_event.is_set()
        shared.wrap_subtasks = bool(getattr(getattr(cfg, "online_rounds", None), "cycle_subtasks", False))
        shared.policy_names = policy_names
        memory_cfg = getattr(cfg.policy, "memory", None)
        history_offsets = _rig_history_offsets(
            ReplayBuffer._normalize_history_offsets(
                memory_cfg.history_offsets(cfg.env.fps) if memory_cfg is not None else None
            ),
            cfg,
        )
        shared.configure_history(history_offsets)
        recorder = None
        if getattr(cfg, "record_inference_dataset", True):
            recorder = OnlineEpisodeRecorder(
                online_env.robot,
                root=Path(cfg.output_dir) / "inference_dataset",
                fps=cfg.env.fps,
                task=cfg.policy.task,
                # Depth PNGs land on the cache's read grid; a policy without a stride gets every frame.
                depth_stride=getattr(cfg.policy, "image_stride", 1),
            )
        sim_clock = _sim_delay_steps(cfg) is not None
        if sim_clock:
            online_env.reset_time_s = 0.0  # the sim resets its scene in park(); no operator reset window
        videos = None
        if getattr(cfg, "record_inference_videos", False):
            videos = EpisodeVideos(Path(cfg.output_dir) / "videos", cfg.inference_video_views, cfg.env.fps, block=sim_clock)
        # Leader trace CSV muted 2026-09-13 (per-read targets/raw/mA/status); uncomment when
        # debugging the leader.
        # if _teleop_supports_feedback(teleop_device):
        #     teleop_device.start_trace(Path(cfg.output_dir) / "leader_trace.csv")
        action_queue = ActionQueue(policy.config.rtc_config)

        # Operator subtask console: the scripted steps, indexed against the checkpoint
        # vocabulary where they match (else -1) for the buffer's subtask_index column.
        subtask_console = make_subtask_console(cfg, trainer, preprocessor, shared)
        if rerun_queue is not None:
            rerun_thread = Thread(
                target=_rerun_log_worker,
                args=(rerun_queue, shared, subtask_console.home if subtask_console is not None else None),
                daemon=True,
                name="rerun_log",
            )
            rerun_thread.start()
        auto_subtasks = getattr(online_env.robot, "subtask_scorer", None)  # sim robot with auto_subtasks: no console keys needed
        if len(policies) > 1 and (subtask_console is None or auto_subtasks is not None):
            raise RuntimeError("inference_alt_checkpoint_path needs the operator console (policy.eval_subtasks) for the o/p keys")

        post_inference_hook = None
        if post_inference_hook_factory is not None:
            post_inference_hook = post_inference_hook_factory(
                policy, preprocessor, postprocessor, device, cfg
            )

        inf_thread = Thread(
            target=rtc_inference_worker,
            args=(
                policy,
                trainer,
                preprocessor,
                postprocessor,
                shared,
                action_queue,
                None,
                device,
                cfg,
                post_inference_hook,
            ),
            kwargs={"policies": policies},
            daemon=True,
            name="rtc_inference",
        )
        env_thread = Thread(
            target=rtc_env_worker,
            args=(
                online_env,
                env_processor,
                action_processor,
                action_queue,
                shared,
                teleop_device,
                None,
                None,
                cfg,
                postprocessor,
            ),
            kwargs={
                "standalone": True,
                "policy": policy,
                "trainer": trainer,
                "rerun_queue": rerun_queue,
                "recorder": recorder,
                "auto_subtasks": auto_subtasks,
                "step_reward": getattr(online_env.robot, "step_reward", None),
                "videos": videos,
            },
            daemon=True,
            name="rtc_env",
        )
    except Exception:
        _close_robot_hardware(online_env, teleop_device, "RTC_INFERENCE_SETUP")
        raise

    try:
        if subtask_console is not None and auto_subtasks is None:  # auto subtasks: no global key hook (any typed 'n' moved the cursor)
            subtask_console.start()
        env_thread.start()
        time.sleep(1.0)
        inf_thread.start()

        start_time = time.time()
        next_metrics_time = time.monotonic() + 20.0
        logger.info("[RTC_INFERENCE] Threads running. Supervisor loop active.")
        while not shutdown_event.is_set():
            if shutdown_event.wait(1.0):
                break
            if not env_thread.is_alive():
                raise RuntimeError("RTC environment worker exited unexpectedly")
            if not inf_thread.is_alive():
                raise RuntimeError("RTC inference worker exited unexpectedly")
            if time.monotonic() < next_metrics_time:
                continue
            next_metrics_time += 20.0

            q_size = action_queue.qsize()
            teleop_stat = "ON" if shared.is_intervening else "OFF"
            metrics = shared.get_and_reset_metrics()
            env_steps = max(1, metrics["env_steps"])
            inf_count = max(1, metrics["inference_count"])
            avg_env_active = metrics["env_active_time"] / env_steps
            avg_env_wait = metrics["env_wait_time"] / env_steps
            avg_action_get = metrics["env_action_get_time"] / env_steps
            avg_env_step = metrics["env_step_time"] / env_steps
            avg_robot_step = metrics["env_robot_step_time"] / env_steps
            avg_obs_proc = metrics["env_obs_proc_time"] / env_steps
            avg_action_proc = metrics["env_action_proc_time"] / env_steps
            avg_post_step = metrics["env_post_step_time"] / env_steps
            avg_pre = metrics["inference_preprocess_time"] / inf_count
            avg_model = metrics["inference_model_time"] / inf_count
            avg_post = metrics["inference_postprocess_time"] / inf_count
            inf_lats = metrics["inference_latencies"]
            lat_str = f"avg={sum(inf_lats)/len(inf_lats):.3f}s max={max(inf_lats):.3f}s" if inf_lats else "N/A"

            logger.info(
                "[MAIN LOG] Queue Buffer Length: %s | Teleop Intervention: %s | Runtime: %ss",
                q_size, teleop_stat, int(time.time() - start_time),
            )
            logger.info(
                "[metrics/inference] cycles=%d | sleep=%.2fs | preprocess=%.1fms | model=%.1fms | post=%.1fms | total=%s",
                metrics["inference_count"], metrics["inference_wait_time"],
                avg_pre * 1000, avg_model * 1000, avg_post * 1000, lat_str,
            )
            logger.info(
                "[metrics/env] steps=%d | action_get=%.1fms | env_step=%.1fms (action_proc=%.1fms robot_step=%.1fms obs_proc=%.1fms) | active=%.1fms | sleep=%.1fms | starved=%d | post_step=%.1fms | episode=%s",
                metrics["env_steps"], avg_action_get * 1000, avg_env_step * 1000,
                avg_action_proc * 1000, avg_robot_step * 1000, avg_obs_proc * 1000,
                avg_env_active * 1000, avg_env_wait * 1000, metrics["queue_starvation_count"],
                avg_post_step * 1000, "ACTIVE" if shared.episode_active else "IDLE",
            )
    except Exception:
        logger.error("[RTC_INFERENCE] Orchestrator error:\n%s", traceback.format_exc())
    finally:
        shutdown_event.set()
        shared.running = False
        if subtask_console is not None:
            subtask_console.stop()
        inf_thread.join(timeout=5.0)
        while env_thread.is_alive():
            # The env worker may be returning the arms to rest or saving the episode; the
            # hardware close below must not race it. Ctrl-\ twice forces an exit.
            env_thread.join(timeout=10.0)
            if env_thread.is_alive():
                logger.info("[RTC_INFERENCE] Waiting for the env worker (return to rest / episode save)...")
        _stop_rerun_worker(rerun_queue, rerun_thread)
        _close_robot_hardware(online_env, teleop_device, "RTC_INFERENCE")
        logger.info("[RTC_INFERENCE] Shutdown complete.")

def act_with_policy_rtc(
    cfg,
    trainer: Trainer,
    shutdown_event,
    parameters_queue,
    transitions_queue,
    interactions_queue,
) -> None:
    """Run the generic online actor using the tested RTC ActionQueue runtime."""
    set_seed(cfg.seed)
    device_name = getattr(cfg.policy, "actor_device", None) or cfg.policy.device
    device = get_safe_torch_device(device_name, log=True)
    cfg.policy.device = str(device)

    if getattr(cfg.policy, "rtc_config", None) is None:
        cfg.policy.rtc_config = RTCConfig()
    cfg.policy.rtc_config.enabled = True

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logger.info("[RTC_ACTOR] Building actor policy and processors...")
    policy = trainer.make_actor_policy(cfg).to(device).eval()
    preprocessor, postprocessor = trainer.make_processors(cfg)
    policy.preprocessor = preprocessor
    policy.postprocessor = postprocessor

    if getattr(cfg.policy, "torch_compile", False):
        import torch._dynamo as _dynamo
        _dynamo.config.suppress_errors = True
        try:
            action_expert = policy._action_expert()
            action_expert.forward_with_context = torch.compile(
                action_expert.forward_with_context,
                mode="reduce-overhead",
                fullgraph=False,
            )
            logger.info("[RTC_ACTOR] torch.compile applied to action expert.")
        except Exception as e:
            logger.warning("[RTC_ACTOR] Could not compile action expert: %s", e)

    if getattr(policy.config, "rtc_config", None) is None or not policy.config.rtc_config.enabled:
        raise RuntimeError("RTC runtime requires policy.config.rtc_config.enabled=True")

    logger.info("[RTC_ACTOR] Setting up environment...")
    online_env, teleop_device = make_robot_env(cfg=cfg.env)
    env_processor, action_processor = make_processors(
        online_env, teleop_device, cfg.env, cfg.policy.device
    )

    shared = RTCSharedState()
    shared.running = not shutdown_event.is_set()
    memory_cfg = getattr(cfg.policy, "memory", None)
    shared.configure_history(
        _rig_history_offsets(
            ReplayBuffer._normalize_history_offsets(
                memory_cfg.history_offsets(cfg.env.fps) if memory_cfg is not None else None
            ),
            cfg,
        )
    )
    action_queue = ActionQueue(policy.config.rtc_config)

    inf_thread = Thread(
        target=rtc_inference_worker,
        args=(policy, trainer, preprocessor, postprocessor, shared, action_queue, parameters_queue, device, cfg),
        daemon=True,
        name="rtc_inference",
    )
    env_thread = Thread(
        target=rtc_env_worker,
        args=(
            online_env, env_processor, action_processor, action_queue, shared,
            teleop_device, transitions_queue, interactions_queue, cfg, postprocessor,
        ),
        daemon=True,
        name="rtc_env",
    )

    try:
        env_thread.start()
        time.sleep(1.0)
        inf_thread.start()

        logger.info("[RTC_ACTOR] Supervisor loop active.")
        t_start = time.time()
        while not shutdown_event.is_set():
            if shutdown_event.wait(5):
                break
            q_size = action_queue.qsize()
            teleop_stat = "ON" if shared.is_intervening else "OFF"
            episode_stat = "ON" if shared.episode_active else "OFF"
            metrics = shared.get_and_reset_metrics()
            env_steps = max(1, metrics["env_steps"])
            inf_lats = metrics.get("inference_latencies", [])
            if inf_lats:
                lat_str = f"avg={sum(inf_lats)/len(inf_lats):.3f}s min={min(inf_lats):.3f}s max={max(inf_lats):.3f}s"
            else:
                lat_str = "N/A"
            logger.info(
                "[RTC_ACTOR] runtime=%ss q=%s teleop=%s episode=%s env_steps=%s avg_env_active=%.4fs chunk_latency=%s",
                int(time.time() - t_start), q_size, teleop_stat, episode_stat,
                metrics["env_steps"], metrics["env_active_time"] / env_steps, lat_str,
            )
    except Exception:
        logger.error("[RTC_ACTOR] Orchestrator error:\n%s", traceback.format_exc())
    finally:
        shutdown_event.set()
        shared.running = False
        for t in (inf_thread, env_thread):
            t.join(timeout=5.0)
        try:
            if teleop_device is not None and getattr(teleop_device, "is_connected", False):
                teleop_device.disconnect()
        except Exception:
            logger.warning("[RTC_ACTOR] Teleop disconnect failed:\n%s", traceback.format_exc())
        with contextlib.suppress(Exception):
            online_env.close()
        logger.info("[RTC_ACTOR] Shutdown complete.")
