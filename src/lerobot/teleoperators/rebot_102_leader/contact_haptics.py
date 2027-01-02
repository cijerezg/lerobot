#!/usr/bin/env python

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

"""Contact and stall haptic feedback estimator for the 102HD leader + B601 follower.

The leader stays completely unloaded (`STOP_UNLOAD`) during normal free-space motion and applies
gentle per-joint resistance only when the B601 follower is physically restricted, detected via
two complementary channels:

1. **Gravity-invariant kinematic stall (velocity deficit):** compares expected follower speed
   from the Damiao `POS_VEL` outer P-loop against actual motor speed. Catches hard stops, lateral
   collisions, and `FORCE_POS` gripper object grasps without false-triggering during fast
   free-space sweeps (where tracking lag is large but follower speed matches `pos_vel_velocity`).
2. **Gravity-compensated contact torque residual:** on vertical presses (e.g. seating a Lego piece
   onto a board or touching the table), the Damiao inner PI speed loop (`KI_ASR`) winds up large
   contact torque (`5-14 N*m`) while elastic compliance lets joint error stay `< 1 deg`. We
   subtract the planar URDF-axis gravity + stiction curve (plus a slow free-air stiction trim that
   freezes on slowdown/contact) so downward presses that unload and cross zero motor torque still
   produce a clean monotone contact signal.

Reversing the leader away from the obstacle unloads that joint on the very next tick so backing
out of contact has zero drag.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config_rebot_102_leader import RebotArm102LeaderConfig

PROXIMAL_GRAVITY_JOINTS = frozenset({"shoulder_pan", "shoulder_lift", "elbow_flex"})

# Damiao gearbox ratios and torque mapping ranges (gains_2026-11-13.csv).
_GEAR_RATIO: dict[str, float] = {
    "shoulder_pan": 40.0,
    "shoulder_lift": 40.0,
    "elbow_flex": 40.0,
    "wrist_flex": 10.0,
    "wrist_yaw": 10.0,
    "wrist_roll": 10.0,
    "gripper": 10.0,
}
_DEFAULT_KP_APR: dict[str, float] = {
    "shoulder_pan": 216.0,
    "shoulder_lift": 216.0,
    "elbow_flex": 216.0,
    "wrist_flex": 54.0,
    "wrist_yaw": 54.0,
    "wrist_roll": 54.0,
    "gripper": 54.0,
}
_DEFAULT_VMAX_DEG_S: dict[str, float] = {
    "shoulder_pan": 50.0,
    "shoulder_lift": 50.0,
    "elbow_flex": 50.0,
    "wrist_flex": 50.0,
    "wrist_yaw": 50.0,
    "wrist_roll": 50.0,
    "gripper": 180.0,
}
_TORQUE_WRAP_MAX_NM: dict[str, float] = {
    "shoulder_pan": 28.0,
    "shoulder_lift": 28.0,
    "elbow_flex": 28.0,
    "wrist_flex": 10.0,
    "wrist_yaw": 10.0,
    "wrist_roll": 10.0,
    "gripper": 10.0,
}

# Planar serial-link gravity + friction model (Huber-IRLS fitted on 149k frames of
# rebot_teleop_2026-12-13-lego-cut-v1, cross-checked on 2026-12-06-small-objects-cut-v1).
# Pitch angles follow ReBot_Arm_DM.urdf axes: p1 = -q_lift, p2 = p1 + q_elbow, p3 = p2 + q_wrist_flex.
# Basis: [1, sin(p1), cos(p1), sin(p2), cos(p2), sin(p3), cos(p3)], plus [tanh(v/2.5), v/25.0].
_GRAV_COEFS: dict[str, tuple[float, ...]] = {
    "shoulder_pan": (1.281, 0.361, 0.059, 0.174, -0.400, -1.101, -0.830),
    "shoulder_lift": (0.991, 6.492, -8.901, -4.591, 4.291, -2.607, 1.728),
    "elbow_flex": (20.951, -10.425, 1.965, -5.739, -22.351, 6.290, -1.596),
    "wrist_flex": (3.065, -1.130, 0.274, -1.381, -2.817, 1.057, -1.764),
    "wrist_yaw": (0.947, 0.220, -0.078, -0.620, -0.671, -0.182, -0.084),
    "wrist_roll": (0.057, 0.043, -0.046, 0.008, 0.081, -0.129, -0.035),
}
_VEL_COEFS: dict[str, tuple[float, float]] = {
    "shoulder_pan": (1.695, -1.156),
    "shoulder_lift": (2.637, -2.092),
    "elbow_flex": (2.248, -1.936),
    "wrist_flex": (0.136, -0.002),
    "wrist_yaw": (0.185, -0.109),
    "wrist_roll": (0.155, -0.034),
}

# Contact torque residual deadband and full-scale thresholds (N*m).
_TAU_DEAD_NM: dict[str, float] = {
    "shoulder_pan": 1.80,
    "shoulder_lift": 3.80,
    "elbow_flex": 3.20,
    "wrist_flex": 0.55,
    "wrist_yaw": 0.45,
    "wrist_roll": 0.28,
    "gripper": 0.35,
}
_TAU_FULL_NM: dict[str, float] = {
    "shoulder_pan": 4.00,
    "shoulder_lift": 9.00,
    "elbow_flex": 7.00,
    "wrist_flex": 1.50,
    "wrist_yaw": 1.10,
    "wrist_roll": 0.70,
    "gripper": 1.45,
}

# Kinematic stall thresholds (deg and deg/s).
_ERR_STALL_DEG: dict[str, float] = {
    "shoulder_pan": 2.2,
    "shoulder_lift": 2.5,
    "elbow_flex": 2.5,
    "wrist_flex": 2.2,
    "wrist_yaw": 2.2,
    "wrist_roll": 2.5,
    "gripper": 6.0,
}
_ERR_SPAN_DEG: dict[str, float] = {
    "shoulder_pan": 3.0,
    "shoulder_lift": 3.5,
    "elbow_flex": 3.5,
    "wrist_flex": 3.0,
    "wrist_yaw": 3.0,
    "wrist_roll": 3.5,
    "gripper": 14.0,
}
_VEL_STALL_CAP_DEG_S: dict[str, float] = {
    "shoulder_pan": 3.5,
    "shoulder_lift": 3.5,
    "elbow_flex": 3.5,
    "wrist_flex": 3.5,
    "wrist_yaw": 3.5,
    "wrist_roll": 3.5,
    "gripper": 8.0,
}
_RELEASE_VEL_DEG_S: dict[str, float] = {
    "shoulder_pan": 5.0,
    "shoulder_lift": 5.0,
    "elbow_flex": 5.0,
    "wrist_flex": 5.0,
    "wrist_yaw": 5.0,
    "wrist_roll": 5.0,
    "gripper": 18.0,
}

_ONSET_TICKS = 2  # ~67 ms at 30 Hz: skips 1-frame acceleration/deceleration transients
_PARK_ELBOW_DEG = 12.0
_PARK_LIFT_DEG = 25.0


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass(frozen=True)
class HapticOutput:
    """Per-tick leader haptic commands and normalized per-joint contact scores."""

    damping_mw: dict[str, int] = field(default_factory=dict)
    spring_targets: dict[str, tuple[float, int]] = field(default_factory=dict)
    levels: dict[str, float] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return bool(self.damping_mw or self.spring_targets)


class RebotContactHaptics:
    """Stateful 30 Hz contact/stall detector mapping follower effort + velocity to 102HD haptics."""

    def __init__(
        self,
        leader_config: RebotArm102LeaderConfig,
        *,
        follower_position_kp: Mapping[str, float] | None = None,
        follower_pos_vel_velocity: float | list[float] | None = None,
    ) -> None:
        self.leader_config = leader_config
        self.motor_names = list(leader_config.joint_ids)

        kp_table = dict(_DEFAULT_KP_APR)
        if follower_position_kp is not None:
            kp_table.update(follower_position_kp)
        self._kp_rate = {
            name: kp_table.get(name, 54.0) / _GEAR_RATIO.get(name, 10.0) for name in self.motor_names
        }

        self._vmax = dict(_DEFAULT_VMAX_DEG_S)
        if isinstance(follower_pos_vel_velocity, (int, float)):
            for name in self.motor_names:
                self._vmax[name] = float(follower_pos_vel_velocity)
        elif isinstance(follower_pos_vel_velocity, list):
            for idx, name in enumerate(self.motor_names):
                if idx < len(follower_pos_vel_velocity):
                    self._vmax[name] = float(follower_pos_vel_velocity[idx])

        self._last_time: float | None = None
        self._prev_leader_pos: dict[str, float] = {}
        self._leader_vel_ema: dict[str, float] = {}
        self._unwrapped_torque: dict[str, float] = {}
        self._adapt_bias: dict[str, float] = dict.fromkeys(self.motor_names, 0.0)
        self._stall_ticks: dict[str, int] = dict.fromkeys(self.motor_names, 0)
        self._torque_ticks: dict[str, int] = dict.fromkeys(self.motor_names, 0)

    def reset(self) -> None:
        """Clear temporal state on episode start, freeze, park, precision resync, or toggle."""
        self._last_time = None
        self._prev_leader_pos.clear()
        self._leader_vel_ema.clear()
        self._unwrapped_torque.clear()
        for name in self.motor_names:
            self._adapt_bias[name] = 0.0
            self._stall_ticks[name] = 0
            self._torque_ticks[name] = 0

    def reset_intervention(self) -> None:
        """Clear leader-side velocity/onset state on handover while keeping warm follower torque trim."""
        self._last_time = None
        self._prev_leader_pos.clear()
        self._leader_vel_ema.clear()
        for name in self.motor_names:
            self._stall_ticks[name] = 0
            self._torque_ticks[name] = 0

    def observe_passive(self, observation: Mapping[str, Any]) -> None:
        """Track follower torque unwrapping and free-space stiction trim while policy drives autonomously."""
        for name in self.motor_names:
            if (
                f"{name}.pos" not in observation
                or f"{name}.vel" not in observation
                or f"{name}.torque" not in observation
            ):
                return
        q = {name: float(observation[f"{name}.pos"]) for name in self.motor_names}
        v = {name: float(observation[f"{name}.vel"]) for name in self.motor_names}
        tau = {
            name: self._unwrap_torque(name, float(observation[f"{name}.torque"]))
            for name in self.motor_names
        }
        in_park_cradle = (
            abs(q.get("elbow_flex", 0.0)) < _PARK_ELBOW_DEG
            and abs(q.get("shoulder_lift", 0.0)) < _PARK_LIFT_DEG
        )
        p1 = -math.radians(q["shoulder_lift"])
        p2 = p1 + math.radians(q["elbow_flex"])
        p3 = p2 + math.radians(q["wrist_flex"])
        phi = (
            1.0,
            math.sin(p1),
            math.cos(p1),
            math.sin(p2),
            math.cos(p2),
            math.sin(p3),
            math.cos(p3),
        )
        for name in self.motor_names:
            if name == "gripper":
                continue
            vel_j = v[name]
            tau_dead = _TAU_DEAD_NM[name]
            cg = _GRAV_COEFS[name]
            cv0, cv1 = _VEL_COEFS[name]
            tau_grav = sum(c * f for c, f in zip(cg, phi, strict=True))
            tau_hat = tau_grav + cv0 * math.tanh(vel_j / 2.5) + cv1 * (vel_j / 25.0)
            raw_res = tau[name] - tau_hat
            bias = self._adapt_bias[name]
            if not in_park_cradle and abs(vel_j) > 4.0 and abs(raw_res - bias) < 0.85 * tau_dead:
                self._adapt_bias[name] = _clamp(0.96 * bias + 0.04 * raw_res, -0.75 * tau_dead, 0.75 * tau_dead)

    def _unwrap_torque(self, name: str, raw_torque: float) -> float:
        tmax = _TORQUE_WRAP_MAX_NM.get(name, 10.0)
        prev = self._unwrapped_torque.get(name)
        if prev is None or (abs(raw_torque) < 0.4 * tmax and abs(prev) < 0.6 * tmax):
            self._unwrapped_torque[name] = raw_torque
            return raw_torque
        period = 2.0 * tmax
        turns = round((prev - raw_torque) / period)
        unwrapped = raw_torque + turns * period
        self._unwrapped_torque[name] = unwrapped
        return unwrapped

    def step(
        self,
        leader_action: Mapping[str, float],
        follower_action: Mapping[str, float],
        observation: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> HapticOutput:
        """Compute per-joint leader damping / soft-spring resistance for one control tick."""
        for name in self.motor_names:
            if (
                f"{name}.pos" not in observation
                or f"{name}.vel" not in observation
                or f"{name}.torque" not in observation
                or f"{name}.pos" not in leader_action
                or f"{name}.pos" not in follower_action
            ):
                return HapticOutput()

        ts = time.monotonic() if now is None else now
        dt = 1.0 / 30.0 if self._last_time is None else _clamp(ts - self._last_time, 1e-3, 0.25)
        self._last_time = ts

        q = {name: float(observation[f"{name}.pos"]) for name in self.motor_names}
        v = {name: float(observation[f"{name}.vel"]) for name in self.motor_names}
        tau = {
            name: self._unwrap_torque(name, float(observation[f"{name}.torque"]))
            for name in self.motor_names
        }

        in_park_cradle = (
            abs(q.get("elbow_flex", 0.0)) < _PARK_ELBOW_DEG
            and abs(q.get("shoulder_lift", 0.0)) < _PARK_LIFT_DEG
        )

        p1 = -math.radians(q["shoulder_lift"])
        p2 = p1 + math.radians(q["elbow_flex"])
        p3 = p2 + math.radians(q["wrist_flex"])
        phi = (
            1.0,
            math.sin(p1),
            math.cos(p1),
            math.sin(p2),
            math.cos(p2),
            math.sin(p3),
            math.cos(p3),
        )

        damping_mw: dict[str, int] = {}
        spring_targets: dict[str, tuple[float, int]] = {}
        levels: dict[str, float] = {}

        mode = self.leader_config.haptic_mode
        gain = self.leader_config.haptic_gain

        for name in self.motor_names:
            leader_pos = float(leader_action[f"{name}.pos"])
            cmd_pos = float(follower_action[f"{name}.pos"])
            prev_l = self._prev_leader_pos.get(name, leader_pos)
            inst_l_vel = (leader_pos - prev_l) / dt
            self._prev_leader_pos[name] = leader_pos
            l_vel = 0.5 * self._leader_vel_ema.get(name, inst_l_vel) + 0.5 * inst_l_vel
            self._leader_vel_ema[name] = l_vel

            err = cmd_pos - q[name]
            vel_j = v[name]
            tau_j = tau[name]
            tau_dead = _TAU_DEAD_NM[name]
            tau_full = _TAU_FULL_NM[name]

            if name == "gripper":
                tau_res = tau_j - 0.12 * math.tanh(vel_j / 5.0)
            else:
                cg = _GRAV_COEFS[name]
                cv0, cv1 = _VEL_COEFS[name]
                tau_grav = sum(c * f for c, f in zip(cg, phi, strict=True))
                tau_hat = tau_grav + cv0 * math.tanh(vel_j / 2.5) + cv1 * (vel_j / 25.0)
                raw_res = tau_j - tau_hat
                bias = self._adapt_bias[name]
                # Adapt stiction/payload trim only during unobstructed free-space motion;
                # freeze it when slowing down or entering contact.
                if (
                    not in_park_cradle
                    and abs(vel_j) > 4.0
                    and abs(raw_res - bias) < 0.85 * tau_dead
                ):
                    bias = _clamp(0.96 * bias + 0.04 * raw_res, -0.75 * tau_dead, 0.75 * tau_dead)
                    self._adapt_bias[name] = bias
                tau_res = raw_res - bias

            # Channel 1: kinematic stall (follower velocity far below POS_VEL target).
            err_stall = _ERR_STALL_DEG[name]
            v_exp = _clamp(self._kp_rate[name] * err, -self._vmax[name], self._vmax[name])
            stalled_now = (
                (name == "gripper" or not in_park_cradle)
                and abs(err) >= err_stall
                and abs(vel_j) <= min(_VEL_STALL_CAP_DEG_S[name], 0.25 * abs(v_exp))
            )
            if stalled_now:
                self._stall_ticks[name] += 1
            else:
                self._stall_ticks[name] = 0
            s_stall = (
                _clamp((abs(err) - err_stall) / _ERR_SPAN_DEG[name], 0.0, 1.0)
                if self._stall_ticks[name] >= _ONSET_TICKS
                else 0.0
            )

            # Channel 2: quasi-static contact torque residual (table/board press or object pinch).
            if name == "gripper":
                torque_contact_now = err > 2.0 and abs(vel_j) < 12.0 and tau_res > tau_dead
                if torque_contact_now:
                    self._torque_ticks[name] += 1
                else:
                    self._torque_ticks[name] = 0
                s_tau = (
                    _clamp((tau_res - tau_dead) / (tau_full - tau_dead), 0.0, 1.0)
                    if self._torque_ticks[name] >= _ONSET_TICKS
                    else 0.0
                )
                dir_tau = 1.0
            else:
                torque_contact_now = (
                    not in_park_cradle and abs(vel_j) < 8.0 and abs(tau_res) > tau_dead
                )
                if torque_contact_now:
                    self._torque_ticks[name] += 1
                else:
                    self._torque_ticks[name] = 0
                s_tau = (
                    _clamp((abs(tau_res) - tau_dead) / (tau_full - tau_dead), 0.0, 1.0)
                    if self._torque_ticks[name] >= _ONSET_TICKS
                    else 0.0
                )
                dir_tau = 1.0 if tau_res >= 0.0 else -1.0

            if s_stall >= s_tau and s_stall > 0.0:
                level = s_stall
                push_dir = 1.0 if err >= 0.0 else -1.0
            elif s_tau > 0.0:
                level = s_tau
                push_dir = dir_tau
            else:
                level = 0.0
                push_dir = 0.0

            # Instant one-way release: backing the leader away from the obstacle drops to 0.
            if level > 0.0 and push_dir != 0.0 and (l_vel * push_dir) < -_RELEASE_VEL_DEG_S[name]:
                level = 0.0
                self._stall_ticks[name] = 0
                self._torque_ticks[name] = 0

            levels[name] = level
            if level <= 0.0:
                continue

            use_damping = mode == "damping" or (
                mode == "hybrid" and name in PROXIMAL_GRAVITY_JOINTS
            )
            if use_damping:
                min_mw = self.leader_config.haptic_damping_min_mw
                max_mw = self.leader_config.haptic_damping_max_mw.get(name, min_mw)
                power_mw = max(1, int(round(gain * (min_mw + level * max(0, max_mw - min_mw)))))
                damping_mw[name] = power_mw
            else:
                min_mw = self.leader_config.haptic_spring_min_mw
                max_mw = self.leader_config.haptic_spring_max_mw.get(name, min_mw)
                power_mw = max(1, int(round(gain * (min_mw + level * max(0, max_mw - min_mw)))))
                scale = abs(self.leader_config.joint_directions[name])
                pullback_deg = self.leader_config.haptic_spring_pullback_raw_deg * scale
                lo, hi = self.leader_config.joint_ranges[name]
                target_deg = _clamp(leader_pos - push_dir * pullback_deg, float(lo), float(hi))
                spring_targets[name] = (target_deg, power_mw)

        return HapticOutput(damping_mw=damping_mw, spring_targets=spring_targets, levels=levels)
