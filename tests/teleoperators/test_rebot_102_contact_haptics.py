from __future__ import annotations

import math
import struct

import pytest

from lerobot.teleoperators.rebot_102_leader.config_rebot_102_leader import RebotArm102LeaderConfig
from lerobot.teleoperators.rebot_102_leader.contact_haptics import RebotContactHaptics
from lerobot.teleoperators.rebot_102_leader.hd_controller import (
    STOP_UNLOAD,
    SYNC_MULTITURN_BY_INTERVAL,
    LeaderFeedbackError,
    RebotArm102HDController,
)
from tests.teleoperators.test_rebot_102_hd_controller import _controller


def _free_air_torque(q_lift_deg: float, q_elbow_deg: float, q_wflex_deg: float) -> dict[str, float]:
    """Evaluate the fitted free-air static gravity curve so tests start from realistic hover loads."""
    from lerobot.teleoperators.rebot_102_leader.contact_haptics import _GRAV_COEFS

    p1 = -math.radians(q_lift_deg)
    p2 = p1 + math.radians(q_elbow_deg)
    p3 = p2 + math.radians(q_wflex_deg)
    phi = (1.0, math.sin(p1), math.cos(p1), math.sin(p2), math.cos(p2), math.sin(p3), math.cos(p3))
    out = {
        name: sum(c * f for c, f in zip(cg, phi, strict=True)) for name, cg in _GRAV_COEFS.items()
    }
    out["gripper"] = 0.05
    return out


def _pose_obs(
    q: dict[str, float],
    vel: dict[str, float] | None = None,
    torque: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    vel = vel or {}
    base_tau = _free_air_torque(q["shoulder_lift"], q["elbow_flex"], q["wrist_flex"])
    if torque:
        base_tau.update(torque)
    action = {f"{k}.pos": v for k, v in q.items()}
    obs: dict[str, float] = {}
    for k, pos in q.items():
        obs[f"{k}.pos"] = pos
        obs[f"{k}.vel"] = vel.get(k, 0.0)
        obs[f"{k}.torque"] = base_tau[k]
    return action, obs


def _hover_pose() -> dict[str, float]:
    return {
        "shoulder_pan": 0.0,
        "shoulder_lift": -115.0,
        "elbow_flex": -82.0,
        "wrist_flex": 28.0,
        "wrist_yaw": 0.0,
        "wrist_roll": 0.0,
        "gripper": -45.0,
    }


def test_free_air_hover_and_fast_sweep_stay_completely_relaxed() -> None:
    cfg = RebotArm102LeaderConfig(port="/dev/null", variant="102HD", contact_haptics=True)
    haptics = RebotContactHaptics(cfg)
    q = _hover_pose()

    # 1. Static hover under ~10 N*m gravity torque on shoulder_lift: completely unloaded.
    act, obs = _pose_obs(q)
    for step_idx in range(5):
        out = haptics.step(act, act, obs, now=step_idx / 30.0)
        assert not out.is_active

    # 2. Fast free-space sweep: 15 deg tracking lag, but follower is moving at 48 deg/s.
    lead_act = dict(act)
    lead_act["shoulder_lift.pos"] = q["shoulder_lift"] - 15.0
    lead_act["elbow_flex.pos"] = q["elbow_flex"] - 12.0
    _, fast_obs = _pose_obs(q, vel={"shoulder_lift": -48.0, "elbow_flex": -45.0})
    for step_idx in range(5, 10):
        out = haptics.step(lead_act, lead_act, fast_obs, now=step_idx / 30.0)
        assert not out.is_active


def test_downward_table_press_unloading_gravity_triggers_damping_and_releases_on_pullback() -> None:
    cfg = RebotArm102LeaderConfig(
        port="/dev/null",
        variant="102HD",
        contact_haptics=True,
        haptic_mode="hybrid",
    )
    haptics = RebotContactHaptics(cfg)
    q = _hover_pose()
    hover_tau = _free_air_torque(q["shoulder_lift"], q["elbow_flex"], q["wrist_flex"])
    assert hover_tau["shoulder_lift"] > 8.0  # upward gravity-holding torque in free air

    # Pressing down on the Lego board: position error is tiny (-0.4 deg), while table supports the
    # arm's weight so shoulder_lift torque drops from ~+10 N*m down to +1.0 N*m (smaller |tau|!).
    press_act = {f"{k}.pos": v for k, v in q.items()}
    press_act["shoulder_lift.pos"] = q["shoulder_lift"] - 0.4
    press_act["wrist_flex.pos"] = q["wrist_flex"] + 0.3
    _, press_obs = _pose_obs(
        q,
        vel={"shoulder_lift": -0.3, "wrist_flex": 0.2},
        torque={
            "shoulder_lift": 1.0,  # unloaded from ~+10 N*m -> ~-9 N*m contact residual
            "wrist_flex": hover_tau["wrist_flex"] + 1.2,
        },
    )

    # Tick 1: onset debounce holds off single-frame spikes.
    out1 = haptics.step(press_act, press_act, press_obs, now=0.0)
    assert not out1.is_active

    # Tick 2: sustained contact engages damping on shoulder_lift and soft spring on wrist_flex.
    out2 = haptics.step(press_act, press_act, press_obs, now=1 / 30)
    assert "shoulder_lift" in out2.damping_mw
    assert out2.damping_mw["shoulder_lift"] >= cfg.haptic_damping_min_mw
    assert "wrist_flex" in out2.spring_targets
    wflex_target, wflex_power = out2.spring_targets["wrist_flex"]
    # Pushing wrist_flex in +deg (downward) -> spring pulls back in -deg (upward).
    assert wflex_target < press_act["wrist_flex.pos"]
    assert wflex_power >= cfg.haptic_spring_min_mw

    # Tick 3: operator reverses leader upward (away from table) -> immediate zero-drag release.
    lift_off_act = dict(press_act)
    lift_off_act["shoulder_lift.pos"] += 0.5  # +15 deg/s away from -1 push
    lift_off_act["wrist_flex.pos"] -= 0.5  # -15 deg/s away from +1 push
    out3 = haptics.step(lift_off_act, lift_off_act, press_obs, now=2 / 30)
    assert "shoulder_lift" not in out3.damping_mw
    assert "wrist_flex" not in out3.spring_targets


def test_gripper_grasp_and_precision_mode_use_local_leader_pullback() -> None:
    cfg = RebotArm102LeaderConfig(
        port="/dev/null",
        variant="102HD",
        contact_haptics=True,
        haptic_mode="spring",
        haptic_spring_pullback_raw_deg=4.0,
    )
    haptics = RebotContactHaptics(cfg)
    q = _hover_pose()

    # Precision mode: raw leader wrist_flex is at +60 deg while 0.25x scaled follower is at +28 deg,
    # and follower stalls 4 deg short of its +32 deg scaled target; gripper squeezes a Lego brick
    # at -40 deg while leader closes to -20 deg.
    leader_act = {f"{k}.pos": v for k, v in q.items()}
    leader_act["wrist_flex.pos"] = 60.0
    leader_act["gripper.pos"] = -20.0

    follower_act = {f"{k}.pos": v for k, v in q.items()}
    follower_act["wrist_flex.pos"] = 32.0  # +4 deg error vs follower at 28.0
    follower_act["gripper.pos"] = -20.0  # +20 deg closing error vs brick at -40.0

    _, obs = _pose_obs(
        {**q, "gripper": -40.0},
        vel={"wrist_flex": 0.2, "gripper": 0.4},
        torque={"gripper": 1.2},
    )

    haptics.step(leader_act, follower_act, obs, now=0.0)
    out = haptics.step(leader_act, follower_act, obs, now=1 / 30)

    # wrist_flex pullback stays local to raw leader pose (60 - 4 = 56 deg), NOT follower pose (28 deg)!
    assert out.spring_targets["wrist_flex"][0] == pytest.approx(56.0)
    # gripper (-6x direction scale): +1 closing push -> pullback toward open (-20 - 4*6 = -44 deg).
    assert out.spring_targets["gripper"][0] == pytest.approx(-44.0)


def test_wrist_torque_wraparound_at_10nm_does_not_flip_contact_sign() -> None:
    cfg = RebotArm102LeaderConfig(
        port="/dev/null",
        variant="102HD",
        contact_haptics=True,
        haptic_mode="spring",
    )
    haptics = RebotContactHaptics(cfg)
    q = _hover_pose()
    act, obs1 = _pose_obs(q, torque={"wrist_flex": -9.2})
    # Next tick crosses -10.0 N*m Damiao 4310 TMAX boundary and wraps to +9.5 N*m (-10.5 unwrapped).
    _, obs2 = _pose_obs(q, torque={"wrist_flex": 9.5})

    haptics.step(act, act, obs1, now=0.0)
    out = haptics.step(act, act, obs2, now=1 / 30)
    # Contact torque is strongly negative -> push_dir = -1 -> pullback target > leader_pos.
    assert out.spring_targets["wrist_flex"][0] > act["wrist_flex.pos"]


def test_park_cradle_suppresses_arm_contact_haptics() -> None:
    cfg = RebotArm102LeaderConfig(port="/dev/null", variant="102HD", contact_haptics=True)
    haptics = RebotContactHaptics(cfg)
    park_q = dict.fromkeys(cfg.joint_ids, 0.0)
    act, obs = _pose_obs(park_q, torque={"wrist_flex": 3.0, "elbow_flex": 5.0})

    haptics.step(act, act, obs, now=0.0)
    out = haptics.step(act, act, obs, now=1 / 30)
    assert not out.is_active


def test_hd_controller_apply_haptics_selective_commands_and_release() -> None:
    controller, ctrl, _ = _controller()
    damping_calls: list[tuple[int, int]] = []
    ctrl.set_damping = lambda sid, power: damping_calls.append((sid, power))

    # 1. Free space: zero packets sent on the bus.
    controller.apply_haptics({}, {})
    assert damping_calls == []
    assert ctrl.sync_commands == []
    assert ctrl.stop_commands == []

    # 2. Hybrid contact on shoulder_lift (damping) + gripper (spring at -44 deg -> +7.3 raw deg).
    controller.apply_haptics(
        damping_mw={"shoulder_lift": 1100},
        spring_targets={"gripper": (-44.0, 500)},
    )
    assert damping_calls == [(controller.config.joint_ids["shoulder_lift"], 1100)]
    assert len(ctrl.sync_commands) == 1
    cmd, count, payload = ctrl.sync_commands[-1]
    assert cmd == SYNC_MULTITURN_BY_INTERVAL
    assert count == 1
    sid, raw_x10, interval_ms, acc_ms, dec_ms, power_mw = struct.unpack("<BlLHHH", payload[0])
    assert sid == controller.config.joint_ids["gripper"]
    assert raw_x10 == round((-44.0 / -6.0) * 10)
    assert (interval_ms, acc_ms, dec_ms, power_mw) == (100, 50, 50, 500)
    assert ctrl.stop_commands == []

    # 3. Release gripper while keeping shoulder_lift damped -> ONLY gripper gets STOP_UNLOAD.
    damping_calls.clear()
    ctrl.sync_commands.clear()
    controller.apply_haptics(damping_mw={"shoulder_lift": 900}, spring_targets={})
    assert ctrl.stop_commands == [(controller.config.joint_ids["gripper"], STOP_UNLOAD, 0x00)]
    assert damping_calls == [(controller.config.joint_ids["shoulder_lift"], 900)]
    assert ctrl.sync_commands == []

    # 4. clear_haptics unloads the remaining active joint and further calls send zero packets.
    ctrl.stop_commands.clear()
    controller.clear_haptics()
    assert ctrl.stop_commands == [(controller.config.joint_ids["shoulder_lift"], STOP_UNLOAD, 0x00)]
    ctrl.stop_commands.clear()
    controller.clear_haptics()
    assert ctrl.stop_commands == []


def test_hd_controller_overcurrent_faults_during_active_haptics() -> None:
    controller, ctrl, _ = _controller(feedback_max_current_ma=1500, feedback_current_timeout_s=0.2)
    ctrl.set_damping = lambda sid, power: None
    controller.apply_haptics(damping_mw={"elbow_flex": 1200})

    elbow_id = controller.config.joint_ids["elbow_flex"]
    ctrl.servos[elbow_id].current = 1800
    controller.read_positions()
    # Advance past timeout by backdating _current_since.
    controller._current_since["elbow_flex"] -= 0.25
    with pytest.raises(LeaderFeedbackError, match="elbow_flex remained at 1800 mA"):
        controller.read_positions()
    assert ctrl.stop_commands[-1] == (0xFF, STOP_UNLOAD, 0x00)


def test_hd_controller_haptics_work_during_rtc_intervention_and_unload_on_resume() -> None:
    controller, ctrl, _ = _controller(feedback_max_current_ma=1500, feedback_current_timeout_s=0.2)
    damping_calls: list[tuple[int, int]] = []
    ctrl.set_damping = lambda sid, power: damping_calls.append((sid, power))

    # 1. Autonomous policy shadowing engaged -> apply_haptics is blocked (rigid shadowing owns servos).
    controller.enable_torque()
    ctrl.sync_commands.clear()
    controller.apply_haptics(damping_mw={"shoulder_lift": 1100}, spring_targets={"gripper": (-44.0, 500)})
    assert damping_calls == []
    assert ctrl.sync_commands == []

    # 2. Human presses '5' to intervene -> rigid torque unloads, and contact haptics become active!
    controller._handle_key_char("5")
    assert controller.is_intervening is True
    assert controller._feedback_enabled is False
    ctrl.stop_commands.clear()

    controller.apply_haptics(damping_mw={"shoulder_lift": 1100}, spring_targets={"gripper": (-44.0, 500)})
    assert damping_calls == [(controller.config.joint_ids["shoulder_lift"], 1100)]
    assert len(ctrl.sync_commands) == 1

    # 3. Human presses '5' again to hand back to policy -> haptics block immediately while resume is pending,
    # and the next fresh read_positions() unloads active haptic joints before engaging hold torque!
    damping_calls.clear()
    ctrl.sync_commands.clear()
    controller._handle_key_char("5")
    assert controller._resume_requested is True
    controller.apply_haptics(damping_mw={"shoulder_lift": 1100})
    assert damping_calls == []

    controller.read_positions()
    assert controller.is_intervening is False
    assert controller._feedback_enabled is True
    unloaded_ids = [sid for sid, mode, _ in ctrl.stop_commands if mode == STOP_UNLOAD]
    assert controller.config.joint_ids["shoulder_lift"] in unloaded_ids
    assert controller.config.joint_ids["gripper"] in unloaded_ids


def test_passive_observation_and_reset_intervention_preserve_bias_and_unwrap() -> None:
    cfg = RebotArm102LeaderConfig(port="/dev/null", variant="102HD", contact_haptics=True)
    haptics = RebotContactHaptics(cfg)
    q = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -45.0,
        "elbow_flex": -90.0,
        "wrist_flex": -30.0,
        "wrist_yaw": 0.0,
        "wrist_roll": 0.0,
        "gripper": -30.0,
    }
    # Free-space motion (|vel| > 4 deg/s) with moderate stiction residual warms _adapt_bias
    # and seeds torque unwrap state during autonomous policy execution.
    act, obs_free = _pose_obs(q, vel={"wrist_yaw": 12.0}, torque={"wrist_flex": -9.2})
    obs_free["wrist_yaw.torque"] += 0.30
    for _ in range(15):
        haptics.observe_passive(obs_free)
    warm_bias = haptics._adapt_bias["wrist_yaw"]
    assert abs(warm_bias) > 0.05
    assert haptics._unwrapped_torque["wrist_flex"] == pytest.approx(-9.2)

    # Handover reset clears leader velocity/onset counters WITHOUT wiping _adapt_bias or _unwrapped_torque.
    haptics._stall_ticks["wrist_yaw"] = 3
    haptics._prev_leader_pos["wrist_yaw"] = 10.0
    haptics.reset_intervention()
    assert haptics._stall_ticks["wrist_yaw"] == 0
    assert "wrist_yaw" not in haptics._prev_leader_pos
    assert haptics._adapt_bias["wrist_yaw"] == pytest.approx(warm_bias)
    assert haptics._unwrapped_torque["wrist_flex"] == pytest.approx(-9.2)

    # Takeover on a wrapped Damiao 4310 torque (+9.5 raw == -10.5 unwrapped) unwraps cleanly with right sign!
    _, obs_wrapped = _pose_obs(q, torque={"wrist_flex": 9.5})
    haptics.step(act, act, obs_wrapped, now=0.0)
    out = haptics.step(act, act, obs_wrapped, now=1 / 30)
    assert out.spring_targets["wrist_flex"][0] > act["wrist_flex.pos"]


def test_takeover_confirms_per_joint_unload_on_first_haptic_tick() -> None:
    controller, ctrl, _ = _controller()
    ctrl.set_damping = lambda sid, power: None

    controller.enable_torque()
    controller._handle_key_char("5")
    ctrl.stop_commands.clear()

    # Even in free space (empty damping/springs), the first post-takeover apply_haptics confirms
    # per-joint STOP_UNLOAD across all 7 joint servos so none stay mid-shadow-trajectory, then goes silent.
    controller.apply_haptics({}, {})
    assert [sid for sid, mode, _ in ctrl.stop_commands if mode == STOP_UNLOAD] == [
        controller.config.joint_ids[name] for name in controller.motor_names
    ]
    ctrl.stop_commands.clear()
    controller.apply_haptics({}, {})
    assert ctrl.stop_commands == []

