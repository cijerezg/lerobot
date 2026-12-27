"""MuJoCo stand-in for the reBot B601-DM follower: the recreated scene behind the same Robot seam.

``RobotEnv`` only calls ``get_observation()`` / ``send_action()``; the RTC runtime adds ``park()`` at
the episode end. One ``send_action`` advances ``1/fps`` s of physics through the position actuators
(the executor of ``probes/action_trace_sim.execute``). ``get_observation`` renders every configured
camera from the MJCF camera it names, plus ``{cam}.depth`` (uint16, 0.1 mm per level, D405 range)
where ``use_depth`` is set: the keys and dtypes the real follower emits. State and action are
degrees in the follower's motor order; ``to_qpos`` / ``from_qpos`` map them onto the 8-slot MJCF
configuration with the constants of ``action_trace_sim``.
"""

import logging
import math
import os
import signal
import threading
from functools import cached_property
from pathlib import Path

import cv2
import mujoco
import numpy as np

from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..rebot_b601_follower.config_rebot_b601_follower import park_ramp
from ..robot import Robot
from .config_rebot_b601_sim import RebotB601SimRobotConfig
from .rewards import StepReward
from .scorer import TaskScorer
from .tasks import task_for

logger = logging.getLogger(__name__)

# Set by park() after the configured number of episodes; sim_autostart stops starting episodes.
STOP_EPISODES = threading.Event()

# Packaged layouts: scenes/<name>/scene.xml (+ background_top.png, materials/), shared robot include and table texture.
SCENES_DIR = Path(__file__).resolve().parent / "scenes"


def scene_path(scene: str) -> Path:
    """A layout name resolves under SCENES_DIR; anything ending in .xml is a path as given."""
    return Path(scene) if scene.endswith(".xml") else SCENES_DIR / scene / "scene.xml"

ARM_DOF = 6
GRIPPER_IDX = 6
NQ_ROBOT = 8
# Dataset gripper units: follower degrees in [-270.0, 0], 0 = closed; mapped onto the two coupled
# finger slides in [0, 0.033] m (66 mm max opening, calibrated to real wrist silhouettes and object widths).
GRIPPER_DEG_OPEN = -270.0
GRIPPER_SLIDE_OPEN = 0.033
# Finger travel per motor radian: the two finger forces (N) times this, halved, are the motor torque (N*m).
GRIPPER_M_PER_RAD = GRIPPER_SLIDE_OPEN / math.radians(-GRIPPER_DEG_OPEN)
ARM_BODIES = ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_end", "gripper_left", "gripper_right")
# Depth sidecar units and the real sidecar's effective range (scripts/sim_builders/real2sim scene_render.py).
DEPTH_UNITS_M = 1e-4
DEPTH_MIN_M = 0.07
DEPTH_MAX_M = 2.5
BASE_FLEX_POS = (0.0, 0.0, 0.14)  # config.base_flex: the two hinges under the arm, at the height of the shoulder_lift axis
START_RUN_IN_S = 0.3  # a start velocity (scene numeric start_vel): the arm moves at it for this long before the start pose


def to_qpos(action_deg: np.ndarray) -> np.ndarray:
    slide = float(action_deg[GRIPPER_IDX]) / GRIPPER_DEG_OPEN * GRIPPER_SLIDE_OPEN
    slide = float(np.clip(slide, 0.0, GRIPPER_SLIDE_OPEN))
    return np.concatenate([np.deg2rad(action_deg[:ARM_DOF]), [slide, slide]])


def from_qpos(qpos: np.ndarray) -> np.ndarray:
    gripper = float(qpos[ARM_DOF]) / GRIPPER_SLIDE_OPEN * GRIPPER_DEG_OPEN
    return np.concatenate([np.rad2deg(qpos[:ARM_DOF]), [gripper]])


def depth_sidecar(depth_m: np.ndarray) -> np.ndarray:
    kept = np.where((depth_m >= DEPTH_MIN_M) & (depth_m <= DEPTH_MAX_M), depth_m, 0.0)
    return np.round(kept / DEPTH_UNITS_M).astype(np.uint16)


def twin_spec(scene, gravcomp: bool = True, base_flex: float | None = None, base_flex_damping: float = 15.0) -> mujoco.MjSpec:
    """The scene file as the sim robot steps it (config fields of the same names)."""
    spec = mujoco.MjSpec.from_file(str(scene))
    if gravcomp:
        for name in ARM_BODIES:
            spec.body(name).gravcomp = 1.0
    # Folded at the park pose the forearm sits 1 cm inside the base links (joint zero correction); as a contact the arm
    # servos push against it with up to 17 N*m, where the follower's motors read about 0.
    for name in ("link1", "link2"):
        spec.add_exclude(bodyname1=name, bodyname2="link4")
    if base_flex is not None:
        base = spec.body("base_link")
        base.gravcomp = 1.0
        spec.add_exclude(bodyname1="world", bodyname2="base_link")  # the base stands on the desk; as a contact it holds the hinges still
        for axis in ((1, 0, 0), (0, 1, 0)):
            base.add_joint(name=f"base_flex_{'xy'[axis[1]]}", type=mujoco.mjtJoint.mjJNT_HINGE, pos=BASE_FLEX_POS, axis=axis,
                           stiffness=base_flex, damping=base_flex_damping)
    return spec


class RebotB601Sim(Robot):
    config_class = RebotB601SimRobotConfig
    name = "rebot_b601_sim"

    def __init__(self, config: RebotB601SimRobotConfig):
        super().__init__(config)
        self.config = config
        self.motor_names = list(config.joint_limits)
        self.cameras = dict(config.cameras)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self._q0 = 0
        self._ctrl_deg = np.zeros(len(self.motor_names))
        # MJCF joint angle = follower degrees + this (config.joint_zero_offset_deg); states and actions stay follower degrees.
        self._zero_deg = np.zeros(len(self.motor_names)) if config.joint_zero_offset_deg is None else np.asarray(config.joint_zero_offset_deg, dtype=float)
        # Mean velocity over the last control tick in deg/s. The instantaneous qvel at the tick end misses the gripper:
        # its actuator reaches a new target within the tick and is at rest again when the observation is read.
        self._vel_deg = np.zeros(len(self.motor_names))
        # GL contexts are thread-bound: RobotEnv renders once at setup on the main thread, then
        # every frame from the env worker, so each thread owns its renderers.
        self._local = threading.local()
        # Set by the runtime before a step whose images nobody reads (sim clock, no recording): the next
        # get_observation returns the last rendered images instead of rendering. Rendering shares the GPU with the model.
        self.skip_render = False
        self._frames: dict[str, np.ndarray] = {}
        self.episodes_done = 0
        self.subtask_scorer: TaskScorer | None = None
        self.step_reward: StepReward | None = None
        self._start_deg: np.ndarray | None = None
        self._start_qpos_deg: np.ndarray | None = None
        self._start_vel: np.ndarray | None = None
        self._preroll_deg: np.ndarray | None = None
        self.preroll_observations: list[dict] = []
        self.preroll_actions_deg: list[np.ndarray] = []
        self._backgrounds: dict[str, np.ndarray] = {}

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.motor_names}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {cam: (config.height, config.width, 3) for cam, config in self.config.cameras.items()}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        # .vel (deg/s) and .torque (N*m): the follower's keys (observation.velocity / observation.effort).
        return {
            **self._motors_ft,
            **{f"{motor}.vel": float for motor in self.motor_names},
            **{f"{motor}.torque": float for motor in self.motor_names},
            **self._cameras_ft,
        }

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.model is not None

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        scene = scene_path(self.config.scene)
        spec = twin_spec(scene, self.config.gravcomp, self.config.base_flex, self.config.base_flex_damping)
        self.model = spec.compile()
        self.model.opt.timestep = 1.0 / (self.config.fps * self.config.substeps)
        self._fingers = [self.model.actuator("joint_left").id, self.model.actuator("joint_right").id]
        if self.config.gripper_force_cap is not None:
            self.model.actuator_forcerange[self._fingers] = (-self.config.gripper_force_cap, self.config.gripper_force_cap)
        self.data = mujoco.MjData(self.model)
        self._q0 = int(self.model.jnt_qposadr[self.model.joint("joint1").id])
        self._arm_dofs = [int(self.model.jnt_dofadr[self.model.joint(f"joint{i}").id]) for i in range(1, ARM_DOF + 1)]
        # A start layout's scene carries the arm's start pose (<custom><numeric name="start_deg">, follower degrees per motor;
        # scripts/sim_builders/tube_peg/build_tube_starts.py). None = every episode starts at the park pose.
        start = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "start_deg")
        self._start_deg = None if start < 0 else self.model.numeric_data[self.model.numeric_adr[start] :][: len(self.motor_names)].copy()
        # Optional initial qpos override (<numeric name="start_qpos_deg">): e.g. held-brick starts open the fingers
        # slightly on tick 0 to avoid overlapping the brick while ctrl=start_deg immediately pinches it during settle.
        start_qpos = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "start_qpos_deg")
        self._start_qpos_deg = None if start_qpos < 0 else self.model.numeric_data[self.model.numeric_adr[start_qpos] :][: len(self.motor_names)].copy()
        # ... and may carry the arm's velocity there (<numeric name="start_vel">, deg/s per motor;
        # scripts/sim_builders/small_objects/build_small_starts.py): the episode starts with the arm moving through the start pose.
        vel = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "start_vel")
        self._start_vel = None if vel < 0 else self.model.numeric_data[self.model.numeric_adr[vel] :][: len(self.motor_names)].copy()
        preroll = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, "preroll_deg")
        if preroll >= 0:
            n_mot = len(self.motor_names)
            n_floats = int(self.model.numeric_size[preroll])
            raw_pre = self.model.numeric_data[self.model.numeric_adr[preroll] : self.model.numeric_adr[preroll] + n_floats].copy()
            self._preroll_deg = raw_pre.reshape(-1, n_mot)
        else:
            self._preroll_deg = None
        for cam, config in self.config.cameras.items():
            if config.background is not None:
                background = scene.parent / config.background  # absolute paths pass through the join unchanged
                self._backgrounds[cam] = cv2.cvtColor(cv2.imread(str(background)), cv2.COLOR_BGR2RGB)
        self._dynamic_geom = self.model.geom_bodyid != 0
        self._static_geom = {cam: np.isin(np.arange(self.model.ngeom), [self.model.geom(n).id for n in (c.render_static or [])]) for cam, c in self.config.cameras.items()}
        free = [b for b in range(self.model.nbody) if self.model.body_jntnum[b] > 0 and self.model.jnt_type[self.model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
        always = {self.model.body(n).id for c in self.config.cameras.values() for n in (c.render_always or [])}
        self._lazy_bodies = [b for b in free if b not in always] if always else []
        self.subtask_scorer = task_for(self.config.scene).scorer(self.model, self.data, lambda: float(self._present_deg()[GRIPPER_IDX])) if self.config.auto_subtasks else None
        if self.config.auto_subtasks:
            sr = StepReward(self.model, self.data, self.config.fps)
            self.step_reward = sr if sr.objects else None
        self._reset_scene()
        logger.info(f"{self} loaded {scene} (timestep {self.model.opt.timestep * 1e3:.2f} ms).")

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def _reset_scene(self) -> None:
        """Objects back to their MJCF poses, arm at qpos0 (the park pose) or at the scene's start pose, targets holding it.
        With a start velocity the arm settles START_RUN_IN_S of that velocity before the start pose and its targets then run
        to the start pose at that velocity, so the episode's first observation has the arm moving.
        With ``preroll_deg`` (T x 7), the arm settles holding the object at ``preroll_deg[0]`` and steps the T-tick synthetic
        trajectory into ``self.preroll_observations`` so episode start has a full causal 2 s history window."""
        mujoco.mj_resetData(self.model, self.data)
        self.preroll_observations = []
        self.preroll_actions_deg = []
        self._ctrl_deg = from_qpos(self._qpos_robot())  # qpos0 read as follower degrees: the park pose
        if self._preroll_deg is not None:
            self._ctrl_deg = self._preroll_deg[0].copy()
        elif self._start_deg is not None:
            self._ctrl_deg = self._start_deg.copy()
        if self._start_vel is not None and self._preroll_deg is None:
            self._ctrl_deg = self._start_deg - self._start_vel * START_RUN_IN_S
        self._qpos_robot()[:] = to_qpos((self._start_qpos_deg if self._start_qpos_deg is not None else self._ctrl_deg) + self._zero_deg)
        self.data.ctrl[:] = to_qpos(self._ctrl_deg + self._zero_deg)
        self._vel_deg = np.zeros(len(self.motor_names))
        mujoco.mj_forward(self.model, self.data)
        # let the objects settle (neighbours placed from the image overlap by a few mm and push apart) before the start
        # poses are taken: the composite renders a clutter body only once it has moved from here
        for _ in range(int(0.5 / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        if self._preroll_deg is not None:
            total_pre = len(self._preroll_deg)
            for idx, cmd_deg in enumerate(self._preroll_deg):
                lookback = total_pre - idx  # 60 .. 1
                self.send_action({f"{name}.pos": float(v) for name, v in zip(self.motor_names, cmd_deg, strict=True)})
                # Render RGB/depth on every 15-tick (0.5 s) history boundary + first/last frame; reuse cached frames between
                self.skip_render = bool(self._frames) and (lookback % 15 != 0) and (idx not in (0, total_pre - 1))
                self.preroll_observations.append(self.get_observation())
                self.preroll_actions_deg.append(cmd_deg.copy())
        elif self._start_vel is not None:
            ticks = round(START_RUN_IN_S * self.config.fps)
            for _ in range(ticks):
                before = self._present_deg()
                for _ in range(self.config.substeps):
                    self._ctrl_deg = self._ctrl_deg + self._start_vel * self.model.opt.timestep
                    self.data.ctrl[:] = to_qpos(self._ctrl_deg + self._zero_deg)
                    mujoco.mj_step(self.model, self.data)
            self._vel_deg = (self._present_deg() - before) * self.config.fps
        self._start_xpos = self.data.xpos.copy(); self._start_xquat = self.data.xquat.copy()
        if self.subtask_scorer is not None:
            self.subtask_scorer.reset()
        if self.step_reward is not None:
            self.step_reward.reset()

    def _qpos_robot(self) -> np.ndarray:
        return self.data.qpos[self._q0 : self._q0 + NQ_ROBOT]

    def _present_deg(self) -> np.ndarray:
        return from_qpos(self._qpos_robot()) - self._zero_deg

    def _present_torque(self) -> np.ndarray:
        """Motor torques in N*m, as the follower reports them. Arm: the actuator torque plus the gravity load that gravcomp
        takes off the actuators (qfrc_gravcomp; the twin's gravity torque matches the real one with gain 0.92-1.18 on
        shoulder_lift / elbow_flex / wrist_flex, scripts/sim_builders/arm_torque). Gripper: the finger forces as the motor
        torque, positive = squeezing (the follower's sign)."""
        force = self.data.actuator_force
        return np.concatenate([force[:ARM_DOF] + self.data.qfrc_gravcomp[self._arm_dofs], [-force[self._fingers].sum() * GRIPPER_M_PER_RAD / 2]])

    def _renderer(self, cam: str) -> mujoco.Renderer:
        renderers = getattr(self._local, "renderers", None)
        if renderers is None:
            renderers = self._local.renderers = {}
        if cam not in renderers:
            config = self.config.cameras[cam]
            renderers[cam] = mujoco.Renderer(self.model, config.height, config.width)
        return renderers[cam]

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs_dict = {f"{motor}.pos": float(pos) for motor, pos in zip(self.motor_names, self._present_deg(), strict=True)}
        obs_dict.update({f"{motor}.vel": float(vel) for motor, vel in zip(self.motor_names, self._vel_deg, strict=True)})
        obs_dict.update({f"{motor}.torque": float(torque) for motor, torque in zip(self.motor_names, self._present_torque(), strict=True)})
        if self.skip_render:
            self.skip_render = False
            return obs_dict | self._frames
        for cam, config in self.config.cameras.items():
            renderer = self._renderer(cam)
            renderer.update_scene(self.data, config.camera)
            obs_dict[cam] = renderer.render()
            if config.color_gain is not None:
                obs_dict[cam] = np.clip(obs_dict[cam] * np.asarray(config.color_gain) + np.asarray(config.color_offset or [0.0, 0.0, 0.0]), 0, 255).astype(np.uint8)
            if cam in self._backgrounds:
                obs_dict[cam] = self._composite(cam, renderer, config, obs_dict[cam], self._backgrounds[cam])
            if config.use_depth:
                renderer.enable_depth_rendering()
                renderer.update_scene(self.data, config.camera)
                obs_dict[f"{cam}.depth"] = depth_sidecar(renderer.render())
                renderer.disable_depth_rendering()
        self._frames = {key: value for key, value in obs_dict.items() if not key.endswith((".pos", ".vel", ".torque"))}
        return obs_dict

    def _composite(self, cam: str, renderer: mujoco.Renderer, config, rgb: np.ndarray, background: np.ndarray) -> np.ndarray:
        """Sim pixels of the dynamic bodies (and the camera's render_static geoms) over the real background, mask edge feathered."""
        renderer.enable_segmentation_rendering()
        renderer.update_scene(self.data, config.camera)
        geom = renderer.render()[:, :, 0]
        renderer.disable_segmentation_rendering()
        render = self._dynamic_geom | self._static_geom[cam]
        for b in self._lazy_bodies:  # real pixels until the body leaves its start pose
            moved = np.linalg.norm(self.data.xpos[b] - self._start_xpos[b]) > 0.003 or abs(float(np.dot(self.data.xquat[b], self._start_xquat[b]))) < np.cos(np.deg2rad(1.0))
            if not moved:
                render[self.model.geom_bodyid == b] = False
        mask = ((geom >= 0) & render[np.clip(geom, 0, None)]).astype(np.uint8)
        if config.render_static_gain is not None:
            static = (geom >= 0) & self._static_geom[cam][np.clip(geom, 0, None)]
            rgb = rgb.copy(); rgb[static] = np.clip(rgb[static] * np.asarray(config.render_static_gain), 0, 255).astype(np.uint8)
        # 3x3 opening: silhouette edges of the free bodies come back labelled with robot geom ids (thin stray lines)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32)
        if config.background_feather_px > 0:
            mask = cv2.GaussianBlur(mask, (0, 0), config.background_feather_px)
        return (mask[:, :, None] * rgb + (1.0 - mask[:, :, None]) * background).astype(np.uint8)

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Set the joint targets in degrees and advance one control tick of physics."""
        goal_pos = {key.removesuffix(".pos"): float(val) for key, val in action.items() if key.endswith(".pos")}
        for motor_name, (min_limit, max_limit) in self.config.joint_limits.items():
            goal_pos[motor_name] = max(min_limit, min(max_limit, goal_pos[motor_name]))
        goal_deg = np.array([goal_pos[name] for name in self.motor_names])
        slew = None if self.config.pos_vel_velocity is None else np.asarray(self.config.pos_vel_velocity) * self.model.opt.timestep
        before = self._present_deg()
        for _ in range(self.config.substeps):
            self._ctrl_deg = goal_deg if slew is None else self._ctrl_deg + np.clip(goal_deg - self._ctrl_deg, -slew, slew)
            self.data.ctrl[:] = to_qpos(self._ctrl_deg + self._zero_deg)
            mujoco.mj_step(self.model, self.data)
        self._vel_deg = (self._present_deg() - before) * self.config.fps
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}

    @check_if_not_connected
    def park(self, on_step=None) -> None:
        """Descend to config.park_pose along the follower's park_ramp (elbow first with the wrist bent,
        the rest at config.park_deg_per_s), then put the scene back to its
        start pose. This is the sim's episode boundary: the runtime parks the follower at every
        episode end, and the next episode starts from the reset scene. `on_step` gets each ramp
        target like the follower's park. After config.episodes parks the process gets SIGINT.
        """
        present = self._present_deg()
        for tick in park_ramp(dict(zip(self.motor_names, present, strict=True)), self.config, self.config.fps):
            sent = self.send_action({f"{name}.pos": tick[name] for name in self.motor_names})
            if on_step is not None:
                on_step(sent)
        self._reset_scene()
        self.episodes_done += 1
        logger.info(f"{self} parked and reset the scene after episode {self.episodes_done}.")
        if self.config.episodes is not None and self.episodes_done >= self.config.episodes:
            logger.info(f"{self} ran its {self.config.episodes} episodes; stopping the process.")
            STOP_EPISODES.set()
            os.kill(os.getpid(), signal.SIGINT)

    @check_if_not_connected
    def disconnect(self) -> None:
        for renderer in getattr(self._local, "renderers", {}).values():
            renderer.close()
        self._local = threading.local()
        self.model = None
        self.data = None
        logger.info(f"{self} disconnected.")
