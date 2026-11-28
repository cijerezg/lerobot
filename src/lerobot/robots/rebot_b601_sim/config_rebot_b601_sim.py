from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig
from ..rebot_b601_follower.config_rebot_b601_follower import RebotB601FollowerConfig

# The follower's defaults are the single source for the park pose and the soft limits.
_FOLLOWER = RebotB601FollowerConfig(port="")


@CameraConfig.register_subclass("mujoco")
@dataclass
class MujocoCameraConfig(CameraConfig):
    """One rendered view: ``camera`` is the MJCF ``<camera name=...>``; ``use_depth`` adds ``{cam}.depth``.
    ``background`` (image path, this camera's size) composites the render SIMPLER-style: the real image
    supplies everything attached to the world body, the sim supplies every other body (robot, free objects)."""

    camera: str
    use_depth: bool = False
    # A relative path resolves against the scene file's directory (scenes/<layout>/background_top.png).
    background: str | None = None
    background_feather_px: int = 2
    # Per-channel affine colour correction of the render (real = gain * sim + offset, fitted on real frames), applied
    # before the composite so the real background stays untouched.
    color_gain: list[float] | None = None
    color_offset: list[float] | None = None
    # Composite: when set, only these free bodies (the task objects, inpainted out of the background) and the robot are
    # always rendered; every other free body (clutter) keeps the real background pixels until it moves (> 3 mm or 1 deg
    # from its settled start pose). None = every free body is rendered.
    render_always: list[str] | None = None
    # Composite: static (world-body) geoms rendered instead of the real background pixels, by geom name, e.g. the table
    # (`table`, `table_top`): the sim table is then one texture in this view too, with no real clutter left in it.
    render_static: list[str] | None = None
    # Per-channel gain on the render_static pixels after color_gain/offset (the table texture is authored in the wrist
    # camera's colours; the top camera sees the wood lighter and less saturated).
    render_static_gain: list[float] | None = None


@RobotConfig.register_subclass("rebot_b601_sim")
@dataclass
class RebotB601SimRobotConfig(RobotConfig):
    """MuJoCo stand-in for the reBot B601-DM follower (lerobot/robots/rebot_b601_sim)."""

    # A layout name under robots/rebot_b601_sim/scenes/<name>/scene.xml (the tasks.py registry; README there), or a
    # path to such a file (it includes the DM robot and names the cameras below).
    scene: str
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # One send_action advances 1/fps s of physics in `substeps` steps (probes/action_trace_sim defaults).
    fps: int = 30
    substeps: int = 17
    gravcomp: bool = True
    # Per-joint slew of the commanded target in deg/s, the follower's POS_VEL velocity
    # (config_rl.yaml: [40]*6 + [180]). None drives the position actuators with the raw target,
    # the executor action_trace_sim measured against (sim lag about half the real lag).
    pos_vel_velocity: list[float] | None = None
    # Joint zero correction in follower degrees, one per motor: MJCF angle = follower angle + offset. None = no correction.
    # At the real tube grasps the uncorrected model holds the fingertip pads 22-52 mm above the table (mean 35; they
    # straddle a 10 mm tube); -3.43 on shoulder_lift puts them at 8 mm with 4.5 mm spread (41 grasps of the three tube
    # roots, scripts/sim_builders/tube_peg/README.md).
    joint_zero_offset_deg: list[float] | None = None
    # Force limit of each finger actuator in N; None = the MJCF's (1904 N, never reached). The rigid tube of the tube
    # layouts stays in the pads up to about 10 N per finger (scripts/sim_builders/tube_peg/verify_tube_peg.py).
    gripper_force_cap: float | None = None
    # The real arm gives way when the fingers press on the table (about 2 N per mm of command, the joints still reach the
    # commanded angles); the MJCF arm is rigid and its servos answer the same commands with 3-4 times the torque. A value
    # here lets the whole arm tip about two horizontal hinges under it (N*m/rad each, with base_flex_damping N*m*s/rad);
    # gravity does not load them (gravcomp). None = rigid. scripts/sim_builders/arm_torque/replay_arm_torque.py.
    base_flex: float | None = None
    base_flex_damping: float = 15.0
    # Episodes to run before the robot stops the process (SIGINT, the operator's Ctrl-C); None = unbounded.
    episodes: int | None = None
    # Subtask cursor and staged reward from the MuJoCo state (tasks.py scorer of the scene) instead of the operator console.
    auto_subtasks: bool = False
    # Sim clock (rl/rtc_actor_runtime): the env steps in lockstep with the inference worker instead of at wall-clock fps,
    # and the policy's RTC delay is fixed at this many control steps (the env executes exactly that many queued actions
    # while a chunk is computed). 6 = the local wall-clock sim eval's p95 cycle latency, 0.18 s at 30 fps (RTX PRO 6000,
    # mix40 10-18 ckpt 1200 bottle_basket log of 2026-10-22); the real-robot rollouts on the same machine run at 0.30 s
    # (9 steps). Several eval processes can then share one GPU without changing the policy's regime. None = wall clock.
    inference_delay_steps: int | None = 6
    park_pose: dict[str, float] = field(default_factory=lambda: dict(_FOLLOWER.park_pose))
    park_deg_per_s: float = _FOLLOWER.park_deg_per_s
    park_elbow_deg_per_s: float = _FOLLOWER.park_elbow_deg_per_s
    park_wrist_bend_deg: float = _FOLLOWER.park_wrist_bend_deg
    park_gripper_deg_per_s: float = _FOLLOWER.park_gripper_deg_per_s
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(_FOLLOWER.joint_limits))
