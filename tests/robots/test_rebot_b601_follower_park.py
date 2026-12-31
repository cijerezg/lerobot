import math
from types import SimpleNamespace

import pytest

from lerobot.robots.rebot_b601_follower import rebot_b601_follower as module
from lerobot.robots.rebot_b601_follower.config_rebot_b601_follower import RebotB601FollowerRobotConfig
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


class _FakeMotor:
    def __init__(self, pos_deg: float, moves: bool) -> None:
        self.pos_deg = pos_deg
        self.moves = moves
        self.sent: list[float] = []
        self.calls: list[str] = []
        self.params_f32: dict[int, float] = {}

    def request_feedback(self) -> None:
        pass

    status = 1  # Damiao ERR nibble: enabled

    def get_state(self):
        return SimpleNamespace(pos=math.radians(self.pos_deg), vel=math.radians(3.0), torq=0.25, status_code=self.status)

    def ensure_mode(self, mode) -> None:
        self.calls.append("ensure_mode")

    def damiao_write_param_f32(self, param_id: int, value: float) -> None:
        self.params_f32[param_id] = float(value)

    def damiao_get_param_f32(self, param_id: int) -> float:
        return self.params_f32.get(param_id, 0.0)

    def _target(self, pos_rad: float) -> None:
        self.sent.append(math.degrees(pos_rad))
        if self.moves:
            self.pos_deg = math.degrees(pos_rad)

    def send_pos_vel(self, pos, vlim) -> None:
        self._target(pos)

    def send_force_pos(self, pos, vlim, ratio) -> None:
        self._target(pos)

    def disable(self) -> None:
        self.calls.append("disable")

    def clear_error(self) -> None:
        self.calls.append("clear_error")

    def close(self) -> None:
        self.calls.append("close")


class _FakeBus:
    def __init__(self) -> None:
        self.closed = False

    def enable_all(self) -> None:
        pass

    def poll_feedback_once(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


START = {
    "shoulder_pan": 40.0, "shoulder_lift": -90.0, "elbow_flex": -120.0, "wrist_flex": 30.0,
    "wrist_yaw": 10.0, "wrist_roll": -20.0, "gripper": -200.0,
}


def _robot(monkeypatch, moves: bool, torque: bool = True):
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    robot = module.RebotB601Follower(RebotB601FollowerRobotConfig(port="/dev/null", id="park_test"))
    robot.bus = _FakeBus()
    robot.motors = {name: _FakeMotor(START[name], moves) for name in robot.motor_names}
    robot._torque_enabled = torque
    return robot


def _rate(robot, name):
    elbow = robot.config.park_elbow_deg_per_s  # the wrist rides the elbow's clock into the bend
    special = {"gripper": robot.config.park_gripper_deg_per_s, "elbow_flex": elbow, "wrist_flex": elbow}
    return special.get(name, robot.config.park_deg_per_s)


def test_park_freezes_then_descends_within_rate_and_arrives(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    robot.park()
    fps = module._PARK_FPS
    for name, motor in robot.motors.items():
        rate = _rate(robot, name)
        assert motor.sent[0] == pytest.approx(START[name])
        steps = [b - a for a, b in zip(motor.sent, motor.sent[1:])]
        assert max(abs(s) for s in steps) <= rate / fps + 1e-6
        assert motor.sent[-1] == pytest.approx(robot.config.park_pose[name])


def test_park_elbow_lands_first_with_the_wrist_bent(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    seen: list[dict[str, float]] = []
    robot.park(on_step=seen.append)
    landed = next(i for i, a in enumerate(seen) if a["elbow_flex.pos"] == pytest.approx(0.0))
    assert landed + 1 == math.ceil(module._PARK_FPS * 120 / robot.config.park_elbow_deg_per_s)
    assert seen[landed]["wrist_flex.pos"] == pytest.approx(robot.config.park_wrist_bend_deg)
    assert abs(seen[landed]["shoulder_lift.pos"]) > 20


def test_park_from_the_park_pose_does_not_bend_the_wrist(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    for motor in robot.motors.values():
        motor.pos_deg = 0.0
    robot.park()
    assert robot.motors["wrist_flex"].sent == pytest.approx([0.0] * len(robot.motors["wrist_flex"].sent))


def test_disconnect_releases_only_after_arrival(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    robot.disconnect()
    for motor in robot.motors.values():
        assert motor.calls == ["disable", "clear_error", "close"]
    assert robot.bus is None


def test_disconnect_keeps_torque_when_arm_does_not_arrive(monkeypatch):
    robot = _robot(monkeypatch, moves=False)
    robot.disconnect()
    for motor in robot.motors.values():
        assert motor.calls == ["close"]


def test_disconnect_with_torque_already_off_does_not_park(monkeypatch):
    robot = _robot(monkeypatch, moves=True, torque=False)
    robot.disconnect()
    for motor in robot.motors.values():
        assert motor.sent == []
        assert motor.calls == ["disable", "clear_error", "close"]


def test_park_on_step_receives_every_ramp_target(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    seen: list[dict[str, float]] = []
    robot.park(on_step=seen.append)
    # one call per ramp tick after the freeze command (not a ramp target), plus the settle
    # ticks of the single arrival check an instantly-arriving arm needs
    settle_ticks = int(module._PARK_FPS * module._PARK_SETTLE_CHECK_SEC)
    assert len(seen) == len(robot.motors["shoulder_pan"].sent) - 1
    assert set(seen[0]) == {f"{name}.pos" for name in robot.motor_names}
    assert all(abs(seen[-1][f"{name}.pos"] - robot.config.park_pose[name]) < 1e-9 for name in robot.motor_names)
    ramp = len(seen) - settle_ticks
    assert all(abs(seen[i][f"{name}.pos"] - robot.motors[name].sent[i + 1]) < 1e-9
               for i in range(ramp) for name in robot.motor_names)
    assert all(seen[i] == seen[-1] for i in range(ramp, len(seen)))


class _PingMotor(_FakeMotor):
    """A motor that answers the liveness register read unless it is in `dead`; a motor in
    `flaky` misses one ping and answers the retry, and `flaky_counts` misses N pings."""

    dead: set[str] = set()
    flaky: set[str] = set()
    flaky_counts: dict[str, int] = {}

    def __init__(self, name: str) -> None:
        super().__init__(START[name], moves=True)
        self.name = name
        self.pings = 0

    def damiao_get_param_u32(self, rid, timeout_ms):
        self.pings += 1
        if self.name in self.dead:
            raise module.CallError("get_register_u32 failed: timeout")
        if self.flaky_counts.get(self.name, 0) > 0:
            self.flaky_counts[self.name] -= 1
            raise module.CallError("get_register_u32 failed: timeout")
        if self.name in self.flaky:
            self.flaky.discard(self.name)
            raise module.CallError("get_register_u32 failed: timeout")
        return 1


def test_get_observation_pings_one_motor_per_call_round_robin(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    _PingMotor.dead = set()
    robot.motors = {name: _PingMotor(name) for name in robot.motor_names}
    for _ in range(2 * len(robot.motor_names)):
        robot.get_observation()
    assert [m.pings for m in robot.motors.values()] == [2] * len(robot.motor_names)


def test_get_observation_reports_vel_and_torque_as_their_own_dataset_columns(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    _PingMotor.dead = set()
    robot.motors = {name: _PingMotor(name) for name in robot.motor_names}
    obs = robot.get_observation()
    assert {name: obs[f"{name}.torque"] for name in robot.motor_names} == dict.fromkeys(robot.motor_names, 0.25)
    assert all(abs(obs[f"{name}.vel"] - 3.0) < 1e-9 for name in robot.motor_names)
    features = hw_to_dataset_features(robot.observation_features, "observation")
    assert features["observation.state"]["names"] == [f"{name}.pos" for name in robot.motor_names]
    assert features["observation.velocity"]["names"] == [f"{name}.vel" for name in robot.motor_names]
    assert features["observation.effort"]["names"] == [f"{name}.torque" for name in robot.motor_names]
    frame = build_dataset_frame(features, obs, prefix="observation")
    assert frame["observation.state"].shape == frame["observation.velocity"].shape == (len(robot.motor_names),)
    assert frame["observation.effort"].tolist() == [0.25] * len(robot.motor_names)


def test_get_observation_names_the_motor_that_stops_answering(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    _PingMotor.dead = set()
    robot.motors = {name: _PingMotor(name) for name in robot.motor_names}
    for _ in range(3):
        robot.get_observation()  # pan, lift, elbow answered
    _PingMotor.dead = {"wrist_yaw", "wrist_roll", "gripper"}
    robot.get_observation()  # wrist_flex still answers
    with pytest.raises(RuntimeError, match="wrist_yaw stopped answering"):
        robot.get_observation()


def test_get_observation_tolerates_a_single_missed_ping(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    _PingMotor.dead = set()
    _PingMotor.flaky_counts = {}
    _PingMotor.flaky = {"shoulder_pan"}
    robot.motors = {name: _PingMotor(name) for name in robot.motor_names}
    robot.get_observation()  # pan misses once, answers the retry
    assert robot.motors["shoulder_pan"].pings == 2
    assert [m.pings for m in list(robot.motors.values())[1:]] == [0] * (len(robot.motor_names) - 1)
    robot.get_observation()  # round robin moved on to lift
    assert robot.motors["shoulder_lift"].pings == 1


def test_get_observation_tolerates_burst_of_three_missed_pings(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    _PingMotor.dead = set()
    _PingMotor.flaky = set()
    _PingMotor.flaky_counts = {"shoulder_lift": 3}
    robot.motors = {name: _PingMotor(name) for name in robot.motor_names}
    robot.get_observation()  # shoulder_pan OK
    robot.get_observation()  # shoulder_lift misses 3x, answers on attempt 4/5
    assert robot.motors["shoulder_lift"].pings == 4
    _PingMotor.flaky_counts = {}


def test_connect_names_the_silent_motor(monkeypatch):
    class _Bus(_FakeBus):
        def add_damiao_motor(self, send_id, recv_id, model):
            return _PingMotor(next(n for n, (s, _r) in cfg.motor_can_ids.items() if s == send_id))

    cfg = RebotB601FollowerRobotConfig(port="/dev/null", id="park_test")
    monkeypatch.setattr(module, "MotorBridgeController", SimpleNamespace(from_dm_serial=lambda **_: _Bus()))
    _PingMotor.dead = {"shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"}
    robot = module.RebotB601Follower(cfg)
    with pytest.raises(RuntimeError, match="shoulder_lift stopped answering"):
        robot.connect(calibrate=False)


def test_get_observation_kills_on_a_motor_that_is_not_enabled(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    _PingMotor.dead = set()
    robot.motors = {name: _PingMotor(name) for name in robot.motor_names}
    robot.get_observation()
    robot.motors["gripper"].status = 0  # rebooted: answers CAN, ignores commands
    with pytest.raises(RuntimeError, match="gripper reports status 0x0"):
        robot.get_observation()
    robot.motors["gripper"].status = 9  # undervoltage fault
    with pytest.raises(RuntimeError, match="gripper reports status 0x9"):
        robot.get_observation()


def test_configure_confirms_every_motor_enabled(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    robot.configure()
    assert all("ensure_mode" in m.calls for m in robot.motors.values())
    robot.motors["wrist_yaw"].status = 0
    with pytest.raises(RuntimeError, match="wrist_yaw reports status 0x0"):
        robot.configure()


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_park_callback_rate_and_sent_actions(monkeypatch, fps):
    robot = _robot(monkeypatch, moves=True)
    seen = []
    robot.park(on_step=seen.append, fps=fps)
    ramp_ticks = max(
        math.ceil(fps * 90 / robot.config.park_deg_per_s),
        math.ceil(fps * 120 / robot.config.park_elbow_deg_per_s)
        + math.ceil(fps * abs(robot.config.park_wrist_bend_deg) / robot.config.park_deg_per_s),
    )
    assert len(seen) == ramp_ticks + math.ceil(fps * module._PARK_SETTLE_CHECK_SEC)
    for name, motor in robot.motors.items():
        assert [action[f"{name}.pos"] for action in seen] == pytest.approx(motor.sent[1:])
        assert max(abs(b - a) for a, b in zip(motor.sent, motor.sent[1:])) <= _rate(robot, name) / fps + 1e-6


def test_park_rejects_invalid_fps_before_moving(monkeypatch):
    robot = _robot(monkeypatch, moves=True)
    for fps in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="fps"):
            robot.park(fps=fps)
    assert not any(motor.sent for motor in robot.motors.values())
