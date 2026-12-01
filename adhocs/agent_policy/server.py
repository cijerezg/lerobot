#!/usr/bin/env python
"""Session server for an LLM agent that controls the reBot B601 through tool calls (sim rig or the real follower).

The agent runs `robot_client.py <session> <command> ['<json-args>']`; the client drops
`<session>/bridge/req_<n>.json` and waits for `resp_<n>.json`, which this process writes. The command set
is the one of Agent as Policy (agp/README_interface_real.md there): state, frames, deproject, move_ee,
move_delta, move_joints, home, gripper. README_interface.md in this folder is the agent's description of it.

    uv run python lerobot/adhocs/agent_policy/server.py --session outputs/analysis/agent_policy_<date>/<name> --scene die_cup_left_p1
    uv run python lerobot/adhocs/agent_policy/server.py --session outputs/analysis/agent_policy_<date>/<name> --rig real
    uv run python lerobot/adhocs/agent_policy/server.py --session outputs/analysis/agent_policy_<date>/<name> --rig real --motion

Units: follower degrees for joints, metres in the arm's base frame (z up, table at the rig's table_z), quaternions
scalar first. The tool frame sits at the grasp point between the finger pads: +z out of the fingers,
y the jaw axis. Every move is planned completely (stepwise IK, joint limits, table clearance) before the
first target is sent; a refused move leaves the arm where it is.
"""

import argparse
import json
import math
import shutil
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.rebot_b601_follower.kinematics import RebotKinematics
from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import GRIPPER_DEG_OPEN, RebotB601Sim
from lerobot.robots.rebot_b601_sim.tasks import task_for

HERE = Path(__file__).resolve().parent
URDF_NOMESH = "lerobot/src/lerobot/robots/rebot_b601_follower/urdf/reBot-DevArm_fixend_nomesh.urdf"
ARM_DOF = 6
FPS = 30

# Tool frame in the URDF's end_link frame: end_link x runs along the fingers, y is the jaw axis, and the pad
# centres sit 7.2 mm behind its origin (MJCF pad geoms). With this choice the tool pointing straight down at
# wrist_roll 0 is the rotation (w, x, y, z) = (0, 1, 0, 0).
END_TO_TOOL = np.eye(4)
END_TO_TOOL[:3, :3] = [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
END_TO_TOOL[:3, 3] = [-0.0072, 0, 0]
TOOL_TO_END = np.linalg.inv(END_TO_TOOL)
GRIPPER_WIDTH_OPEN_M = 0.064  # inner pad distance at GRIPPER_DEG_OPEN (-270 deg -> 66 mm slide)

HULL_CLEARANCE_M = -0.002  # lowest point of the moving links against the table; the pads touch it at a grasp
LINEAR_M_S = 0.05
ROTATION_DEG_S = 20.0
JOINT_DEG_S = 30.0
MAX_MOVE_M = 0.25
IK_STEP_M = 0.005
IK_STEP_DEG = 2.0
IK_TOLERANCE = (1.0, 0.5)  # mm, deg
SETTLE_TOLERANCE = (4.0, 2.0)  # mm, deg
# Wrist camera overlooking the table: tool at (0.18, 0, 0.30), tilted 45 deg forward.
OBSERVE_DEG = np.array([0.0, -37.3, -71.1, 75.4, 0.0, 0.0])
RECORD_EVERY = 3  # control ticks per video frame
# Real arm: a move stops when a joint's torque changes by more than this (N*m) within TORQUE_WINDOW ticks. Table
# contact loads shoulder_lift / elbow_flex / wrist_flex by about 7 / 5 / 1 N*m at 20 N (arm torque note 2026-11-26).
# Starting a move steps the elbow by up to 3 N*m, and lifting it off the park rest by 3.7 (real_motion_01).
TORQUE_STEP_NM = np.array([4.0, 5.0, 5.0, 1.5, 1.5, 1.5])
TORQUE_WINDOW = 9
BACK_OFF_TICKS = 15
MOTIONS = ("move_ee", "move_delta", "move_joints", "home", "gripper")
# The wrist camera in end_link, from the calibrated MJCF camera (scenes/rebot_b601_dm_photo.xml, body gripper_end
# = end_link): position, and MuJoCo's quaternion turned to the image convention (z forward, y down).
END_TO_WRIST = np.eye(4)
END_TO_WRIST[:3, :3] = Rotation.from_quat([-0.384085, 0.496543, 0.590901, -0.506714]).as_matrix() @ np.diag([1.0, -1.0, -1.0])
END_TO_WRIST[:3, 3] = [-0.07219, 0.01598, 0.05494]


class Refused(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Translation (mm) and rotation (deg) between two 4x4 poses."""
    angle = np.linalg.norm(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec())
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1e3), float(np.degrees(angle))


def pose_dict(pose: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return {
        "position": dict(zip("xyz", np.round(pose[:3, 3], 4).tolist(), strict=True)),
        "rotation": dict(zip("wxyz", np.round([w, x, y, z], 4).tolist(), strict=True)),
    }


def pose_matrix(position: dict, rotation: dict) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat([rotation["x"], rotation["y"], rotation["z"], rotation["w"]]).as_matrix()
    pose[:3, 3] = [position["x"], position["y"], position["z"]]
    return pose


class SimRig:
    """The MuJoCo robot of config_rl_sim.yaml with the scene's task scorer and a top-camera video."""

    name = "sim"
    motion = True
    table_z = 0.0

    def __init__(self, scene: str, session: Path):
        block = yaml.safe_load(Path("config_rl_sim.yaml").read_text())["env"]["robot"]
        cameras = {name: MujocoCameraConfig(**{k: v for k, v in cam.items() if k != "type"}) for name, cam in block["cameras"].items()}
        cameras["top"].height, cameras["top"].width = 960, 1280  # a 16 mm die is 8 px wide at 640 x 480
        self.task = task_for(scene)
        fields = {k: v for k, v in block.items() if k not in ("type", "id", "cameras", "scene", "episodes", "auto_subtasks")}
        fields.update(dict(self.task.robot))
        self.robot = RebotB601Sim(RebotB601SimRobotConfig(scene=scene, cameras=cameras, **fields))
        self.robot.connect()
        self.names = self.robot.motor_names
        self.limits = np.array(list(self.robot.config.joint_limits.values()))[:ARM_DOF]
        self.zero_deg = self.robot._zero_deg[:ARM_DOF]
        self.scorer = self.task.scorer(self.robot.model, self.robot.data, lambda: float(self.joints()[ARM_DOF]))
        self.stage = None
        self.ticks = 0
        self.label = ""
        self.video_path = session / "top_raw.mp4"
        self.video = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS / RECORD_EVERY, (640, 480))

    def joints(self) -> np.ndarray:
        return self.robot._present_deg()

    def velocity(self) -> np.ndarray:
        return self.robot._vel_deg

    def torque(self) -> np.ndarray:
        return self.robot._present_torque()

    def send(self, target_deg: np.ndarray) -> None:
        """One control tick."""
        self.robot.send_action({f"{name}.pos": float(value) for name, value in zip(self.names, target_deg, strict=True)})
        self.scorer.poll()
        if self.scorer.stage_name != self.stage:
            self.stage = self.scorer.stage_name
            print(f"[scorer] t={self.scorer.t:.1f}s stage {self.stage} reward {self.scorer.reward}", flush=True)
        if self.ticks % RECORD_EVERY == 0:
            renderer = self.robot._renderer("top")
            renderer.update_scene(self.robot.data, self.robot.config.cameras["top"].camera)
            frame = cv2.resize(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR), (640, 480), interpolation=cv2.INTER_AREA)
            cv2.putText(frame, self.label[:90], (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            self.video.write(frame)
        self.ticks += 1

    def capture(self, end_pose: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
        """Images of both cameras (RGB, wrist depth in metres) and each camera's intrinsics and pose in the base frame."""
        obs = self.robot.get_observation()
        images = {"wrist": obs["wrist"], "top": obs["top"], "wrist_depth": obs["wrist.depth"].astype(np.float32) * 1e-4}
        calib = {}
        for name, config in self.robot.config.cameras.items():
            cam = self.robot.model.camera(config.camera).id
            focal = 0.5 * config.height / math.tan(math.radians(self.robot.model.cam_fovy[cam]) / 2)
            pose = np.eye(4)
            # MuJoCo cameras look along -z with +y up; the saved pose is the usual image convention (z forward, y down).
            pose[:3, :3] = self.robot.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            pose[:3, 3] = self.robot.data.cam_xpos[cam]
            calib[name] = {
                "intrinsics": [[focal, 0, config.width / 2], [0, focal, config.height / 2], [0, 0, 1]],
                "pose": pose_dict(pose),
                "image_size": [config.width, config.height],
            }
        return images, calib

    def close(self) -> dict:
        self.video.release()
        clip = self.video_path.with_name("top.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.video_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True)
        self.video_path.unlink()
        return {"stage": self.scorer.stage_name, "reward": self.scorer.reward, "stages": [s[0] for s in self.scorer.STAGES], "sim_seconds": round(self.scorer.t, 1)}


class RealRig:
    """The follower of config_rl.yaml. Without `motion` torque goes off right after connect, the arm is limp and posed
    by hand, and no target is ever sent. With it the arm holds the pose it is connected in, and close() parks it
    (the driver's park). calib_real.json holds the wrist camera's pose in end_link (calib_wrist.py) and the table height."""

    name = "real"

    def __init__(self, session: Path, motion: bool):
        import pyrealsense2 as rs

        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
        from lerobot.robots.rebot_b601_follower import RebotB601Follower, RebotB601FollowerRobotConfig

        block = yaml.safe_load(Path("config_rl.yaml").read_text())["env"]["robot"]
        wrist, top = ({k: v for k, v in block["cameras"][name].items() if k != "type"} for name in ("wrist", "top"))
        top["index_or_path"] = Path(top["index_or_path"])
        cameras = {"wrist": RealSenseCameraConfig(**wrist), "top": OpenCVCameraConfig(**top)}
        self.robot = RebotB601Follower(RebotB601FollowerRobotConfig(cameras=cameras, **{k: v for k, v in block.items() if k not in ("type", "cameras")}))
        self.robot.connect(calibrate=False)
        self.names = self.robot.motor_names
        self.motion = motion
        if motion:
            self.robot.send_action({f"{name}.pos": float(value) for name, value in zip(self.names, self.joints(), strict=True)})
        else:
            self.robot.disable_torque()
        self.recent_torque = []
        self.last_send = 0.0
        self.ticks = (session / "ticks.jsonl").open("a")
        self.limits = np.array(list(self.robot.config.joint_limits.values()))[:ARM_DOF]
        self.zero_deg = np.array(yaml.safe_load(Path("config_rl_sim.yaml").read_text())["env"]["robot"]["joint_zero_offset_deg"])[:ARM_DOF]
        self.task = None
        self.label = ""
        profile = self.robot.cameras["wrist"].rs_profile
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.wrist_k = [[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]]
        calib = json.loads((HERE / "calib_real.json").read_text())
        self.end_to_wrist = np.array(calib["end_to_wrist"])
        self.table_z = calib["table_z"]
        print(f"wrist: depth scale {self.depth_scale}, K {self.wrist_k}, distortion {intrinsics.model} {intrinsics.coeffs}", flush=True)

    def joints(self) -> np.ndarray:
        present = self.robot._present_pos()
        return np.array([present[name] for name in self.names])

    def velocity(self) -> np.ndarray:
        return np.array([self.robot._present_vel[name] for name in self.names])

    def torque(self) -> np.ndarray:
        return np.array([self.robot._present_torque[name] for name in self.names])

    def send(self, target_deg: np.ndarray) -> None:
        """One control tick at FPS; raises CONTACT when an arm joint's torque steps."""
        if time.perf_counter() - self.last_send > 0.2:  # a new command
            self.recent_torque = []
        time.sleep(max(0.0, self.last_send + 1 / FPS - time.perf_counter()))
        self.last_send = time.perf_counter()
        self.robot.send_action({f"{name}.pos": float(value) for name, value in zip(self.names, target_deg, strict=True)})
        joints, torque = self.joints(), self.torque()
        self.ticks.write(json.dumps({"wall": time.time(), "target": np.round(target_deg, 2).tolist(), "joints": np.round(joints, 2).tolist(), "torque": np.round(torque, 3).tolist()}) + "\n")
        self.recent_torque = self.recent_torque[-(TORQUE_WINDOW - 1) :] + [torque[:ARM_DOF]]
        step = np.abs(torque[:ARM_DOF] - self.recent_torque[0])
        if (step > TORQUE_STEP_NM).any():
            self.recent_torque = []
            raise Refused("CONTACT", f"torque stepped on {[n for n, bad in zip(self.names, step > TORQUE_STEP_NM, strict=False) if bad]} ({np.round(step, 2).tolist()} N*m)")

    def capture(self, end_pose: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
        cams = self.robot.cameras
        images = {"wrist": cams["wrist"].read_latest(), "top": cams["top"].read_latest(), "wrist_depth": cams["wrist"].read_latest_depth().astype(np.float32) * self.depth_scale}
        return images, {"wrist": {"intrinsics": self.wrist_k, "pose": pose_dict(end_pose @ self.end_to_wrist), "image_size": [images["wrist"].shape[1], images["wrist"].shape[0]]}}

    def close(self) -> dict:
        self.ticks.close()
        self.robot.disconnect()
        return {}


class Server:
    def __init__(self, session: Path, rig: SimRig | RealRig):
        self.session = session
        self.rig = rig
        self.kin = RobotKinematics(URDF_NOMESH, "end_link", [f"joint{i}" for i in range(1, ARM_DOF + 1)])
        self.hulls = RebotKinematics()
        self.limits = rig.limits
        self.target = rig.joints().copy()  # the held command, all 7 motors
        self.captures = 0
        self.commands = {
            "status": self.status, "help": self.help, "state": self.state, "frames": self.frames, "deproject": self.deproject,
            "move_ee": self.move_ee, "move_delta": self.move_delta, "move_joints": self.move_joints, "home": self.home, "gripper": self.gripper,
        }

    # Kinematics. The URDF's joint angle is the follower's plus the zero correction (config joint_zero_offset_deg).
    def fk(self, arm_deg: np.ndarray) -> np.ndarray:
        return self.kin.forward_kinematics(arm_deg + self.rig.zero_deg) @ END_TO_TOOL

    def cartesian_path(self, goal: np.ndarray) -> np.ndarray:
        """Joint targets, one per control tick, of the straight line from the held command to `goal`."""
        start = self.fk(self.target[:ARM_DOF])
        distance_mm, angle = pose_error(start, goal)
        if distance_mm > MAX_MOVE_M * 1e3:
            raise Refused("TOO_FAR", f"the target is {distance_mm / 1e3:.3f} m from the current pose; a single move may travel {MAX_MOVE_M} m")
        knots = max(1, math.ceil(max(distance_mm / 1e3 / IK_STEP_M, angle / IK_STEP_DEG)))
        slerp = Slerp([0, 1], Rotation.from_matrix([start[:3, :3], goal[:3, :3]]))
        arm = self.target[:ARM_DOF]
        waypoints = [arm]
        for i in range(1, knots + 1):
            pose = np.eye(4)
            pose[:3, :3] = slerp(i / knots).as_matrix()
            pose[:3, 3] = start[:3, 3] + (goal[:3, 3] - start[:3, 3]) * i / knots
            arm = self.kin.inverse_kinematics(arm + self.rig.zero_deg, pose @ TOOL_TO_END, 1.0, 1.0, 3) - self.rig.zero_deg
            miss = pose_error(self.fk(arm), pose)
            if miss[0] > IK_TOLERANCE[0] or miss[1] > IK_TOLERANCE[1]:
                raise Refused("IK_FAILED", f"no joint solution {i / knots:.0%} of the way along the line (at {np.round(pose[:3, 3], 3).tolist()})")
            waypoints.append(arm)
        seconds = max(distance_mm / 1e3 / LINEAR_M_S, angle / ROTATION_DEG_S, 1 / FPS)
        return self.resample(np.array(waypoints), seconds)

    def joint_path(self, goal_deg: np.ndarray) -> np.ndarray:
        start = self.target[:ARM_DOF]
        seconds = max(float(np.abs(goal_deg - start).max()) / JOINT_DEG_S, 1 / FPS)
        return self.resample(np.array([start, goal_deg]), seconds)

    def resample(self, waypoints: np.ndarray, seconds: float) -> np.ndarray:
        ticks = math.ceil(1.5 * seconds * FPS)  # eased start and stop; 1.5 x the time keeps the peak speed
        u = np.linspace(0, 1, ticks + 1)[1:]
        at = (3 * u**2 - 2 * u**3) * (len(waypoints) - 1)
        path = np.stack([np.interp(at, np.arange(len(waypoints)), waypoints[:, j]) for j in range(ARM_DOF)], axis=1)
        low = (path < self.limits[:, 0]).any(axis=0) | (path > self.limits[:, 1]).any(axis=0)
        if low.any():
            raise Refused("JOINT_LIMIT", f"the path leaves the joint limits of {[n for n, bad in zip(self.rig.names, low, strict=False) if bad]}")
        heights, links = self.hulls.min_height(path + self.rig.zero_deg)
        now = self.hulls.min_height((self.target[:ARM_DOF] + self.rig.zero_deg)[None])[0][0]
        worst = int(heights.argmin())
        if heights[worst] < min(self.rig.table_z + HULL_CLEARANCE_M, now - 0.001):
            raise Refused("TABLE", f"link {links[worst]} would reach z = {heights[worst]:.3f} m, below the table (z = {self.rig.table_z})")
        return path

    def run(self, path: np.ndarray) -> None:
        for i, arm in enumerate(path):
            self.target[:ARM_DOF] = arm
            try:
                self.rig.send(self.target)
            except Refused as e:  # contact: go back along the path already travelled and hold there
                self.target[:ARM_DOF] = path[max(0, i - BACK_OFF_TICKS)]
                for _ in range(2 * BACK_OFF_TICKS):
                    try:
                        self.rig.send(self.target)
                    except Refused:  # the torque steps again when the contact lets go
                        pass
                raise Refused(e.code, f"{e} {i / len(path):.0%} of the way; the arm went back {BACK_OFF_TICKS / FPS:.1f} s along its path and holds") from e
        self.settle()

    def settle(self, seconds: float = 1.5) -> None:
        still = 0
        for _ in range(int(seconds * FPS)):
            self.rig.send(self.target)
            still = still + 1 if np.abs(self.rig.velocity()).max() < 1.0 else 0
            if still >= 5:
                break

    def moved(self, goal: np.ndarray | None = None) -> dict:
        pose = self.fk(self.rig.joints()[:ARM_DOF])
        out = {"ok": True, "ee_pose": pose_dict(pose), "joints_deg": np.round(self.rig.joints()[:ARM_DOF], 2).tolist()}
        if goal is not None:
            miss = pose_error(pose, goal)
            out["target_error_mm"] = round(miss[0], 2)
            if miss[0] > SETTLE_TOLERANCE[0] or miss[1] > SETTLE_TOLERANCE[1]:
                out.update(ok=False, error_code="SETTLE_MISS", error=f"the arm stopped {miss[0]:.1f} mm / {miss[1]:.1f} deg from the target; something is in the way")
        return out

    # Commands
    def status(self, args: dict) -> dict:
        return {"ok": True, "rig": self.rig.name, "motion_enabled": self.rig.motion, "captures": self.captures}

    def help(self, args: dict) -> dict:
        return {"ok": True, "commands": sorted(self.commands), "doc": "README_interface.md"}

    def state(self, args: dict) -> dict:
        joints = self.rig.joints()
        pose = self.fk(joints[:ARM_DOF])
        fraction = float(joints[ARM_DOF] / GRIPPER_DEG_OPEN)
        return {
            "ok": True,
            "joints_deg": dict(zip(self.rig.names[:ARM_DOF], np.round(joints[:ARM_DOF], 2).tolist(), strict=True)),
            "ee_pose": pose_dict(pose),
            "tool_axis": np.round(pose[:3, 2], 3).tolist(),
            "jaw_axis": np.round(pose[:3, 1], 3).tolist(),
            "gripper_fraction": round(fraction, 3),
            "gripper_width_m": round(fraction * GRIPPER_WIDTH_OPEN_M, 4),
            "torque_nm": dict(zip(self.rig.names, np.round(self.rig.torque(), 2).tolist(), strict=True)),
        }

    def frames(self, args: dict) -> dict:
        joints = self.rig.joints()
        images, calib = self.rig.capture(self.kin.forward_kinematics(joints[:ARM_DOF] + self.rig.zero_deg))
        self.captures += 1
        stem = f"frames/{self.captures:04d}"
        out = {"ok": True, "capture": self.captures}
        for cam in args.get("cams", ["wrist", "top"]):
            cv2.imwrite(str(self.session / f"{stem}_{cam}.png"), cv2.cvtColor(images[cam], cv2.COLOR_RGB2BGR))
            out[cam] = f"{stem}_{cam}.png"
        if args.get("depth", True):
            np.save(self.session / f"{stem}_wrist_depth.npy", images["wrist_depth"])
            out["wrist_depth"] = f"{stem}_wrist_depth.npy"
        calib["_meta"] = {"joints_deg": joints[:ARM_DOF].tolist(), "ee_pose": pose_dict(self.fk(joints[:ARM_DOF])), "gripper_fraction": float(joints[ARM_DOF] / GRIPPER_DEG_OPEN)}
        (self.session / f"{stem}_calib.json").write_text(json.dumps(calib, indent=1))
        out["calib"] = f"{stem}_calib.json"
        return out

    def deproject(self, args: dict) -> dict:
        stem = f"frames/{int(args['capture']):04d}"
        cam = {"side": "top"}.get(args["cam"], args["cam"])
        calib = json.loads((self.session / f"{stem}_calib.json").read_text())
        if cam not in calib:
            raise Refused("NOT_CALIBRATED", f"the {cam} camera has no calibration yet")
        calib = calib[cam]
        pose = pose_matrix(calib["pose"]["position"], calib["pose"]["rotation"])
        u, v = float(args["u"]), float(args["v"])
        ray = np.linalg.inv(np.array(calib["intrinsics"])) @ [u, v, 1.0]
        if "plane_z" in args:
            direction = pose[:3, :3] @ ray
            point = pose[:3, 3] + direction * (float(args["plane_z"]) - pose[2, 3]) / direction[2]
            return {"ok": True, "point": np.round(point, 4).tolist(), "from": "plane"}
        if cam != "wrist":
            raise Refused("BAD_ARGS", "the top camera has no depth; pass plane_z")
        depth = np.load(self.session / f"{stem}_wrist_depth.npy")
        patch = depth[max(0, round(v) - 2) : round(v) + 3, max(0, round(u) - 2) : round(u) + 3]
        if not (patch > 0).any():
            raise Refused("NO_DEPTH", "no valid depth around that pixel")
        z = float(np.median(patch[patch > 0]))
        return {"ok": True, "point": np.round(pose[:3, 3] + pose[:3, :3] @ (ray * z), 4).tolist(), "depth_m": round(z, 4), "from": "depth"}

    def move_ee(self, args: dict) -> dict:
        goal = pose_matrix(args["position"], args["rotation"])
        self.run(self.cartesian_path(goal))
        return self.moved(goal)

    def move_delta(self, args: dict) -> dict:
        goal = self.fk(self.target[:ARM_DOF])
        goal[:3, 3] += np.array(args.get("dpos", [0, 0, 0]), dtype=float)
        goal[:3, :3] = Rotation.from_euler("xyz", args.get("drot_deg", [0, 0, 0]), degrees=True).as_matrix() @ goal[:3, :3]
        self.run(self.cartesian_path(goal))
        return self.moved(goal)

    def move_joints(self, args: dict) -> dict:
        goal = np.array(args["joints"], dtype=float)
        if goal.shape != (ARM_DOF,):
            raise Refused("BAD_ARGS", f"joints must be {ARM_DOF} angles in degrees")
        self.run(self.joint_path(goal))
        return self.moved(self.fk(goal))

    def home(self, args: dict) -> dict:
        self.run(self.joint_path(OBSERVE_DEG))
        return self.moved(self.fk(OBSERVE_DEG))

    def gripper(self, args: dict) -> dict:
        action = args["action"]
        fraction = {"open": 1.0, "close": 0.0}[action] if isinstance(action, str) else float(np.clip(action, 0.0, 1.0))
        self.target[ARM_DOF] = fraction * GRIPPER_DEG_OPEN
        self.settle(3.0)
        measured = float(self.rig.joints()[ARM_DOF] / GRIPPER_DEG_OPEN)
        return {"ok": True, "fraction": round(measured, 3), "width_m": round(measured * GRIPPER_WIDTH_OPEN_M, 4)}

    def handle(self, request: dict) -> dict:
        before = self.rig.joints().tolist()
        self.rig.label = f"{request['cmd']} {json.dumps(request['args'])}"
        try:
            if request["cmd"] in MOTIONS and not self.rig.motion:
                raise Refused("MOTION_DISABLED", "this session is read-only")
            response = self.commands[request["cmd"]](request["args"])
        except Refused as e:
            response = {"ok": False, "error_code": e.code, "error": str(e)}
        except (KeyError, ValueError, TypeError, FileNotFoundError) as e:
            response = {"ok": False, "error_code": "BAD_ARGS", "error": f"{type(e).__name__}: {e}"}
        with (self.session / "actions.jsonl").open("a") as f:
            record = {"id": request["id"], "cmd": request["cmd"], "args": request["args"], "ok": response["ok"], "error_code": response.get("error_code"),
                      "joints_before": before, "joints_after": self.rig.joints().tolist(), "wall": time.time()}
            f.write(json.dumps(record) + "\n")
        return response

    def serve(self) -> None:
        bridge = self.session / "bridge"
        stop = []
        signal.signal(signal.SIGINT, lambda *_: stop.append(1))
        signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
        print("status: SERVING", flush=True)
        try:
            self.loop(bridge, stop)
        finally:  # the real arm parks and releases also when a command crashed
            result = self.rig.close()
        (self.session / "result.json").write_text(json.dumps(result, indent=1))
        print(f"result: {result}", flush=True)

    def loop(self, bridge: Path, stop: list) -> None:
        while not stop:
            pending = sorted(p for p in bridge.glob("req_*.json") if not (bridge / p.name.replace("req_", "resp_")).exists())
            if not pending:
                time.sleep(0.05)
                continue
            request = json.loads(pending[0].read_text())
            response = self.handle(request)
            tmp = bridge / "resp.tmp"
            tmp.write_text(json.dumps(response))
            tmp.replace(bridge / pending[0].name.replace("req_", "resp_"))
            print(f"[{request['id']}] {request['cmd']} {json.dumps(request['args'])} -> {'ok' if response['ok'] else response['error_code']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--rig", choices=["sim", "real"], default="sim")
    parser.add_argument("--scene")
    parser.add_argument("--motion", action="store_true", help="real rig: keep torque on and accept moves")
    args = parser.parse_args()
    for sub in ("bridge", "frames", "scratch"):
        (args.session / sub).mkdir(parents=True, exist_ok=True)
    for name in ("robot_client.py", "README_interface.md"):
        shutil.copy(HERE / name, args.session / name)
    Server(args.session, SimRig(args.scene, args.session) if args.rig == "sim" else RealRig(args.session, args.motion)).serve()


if __name__ == "__main__":
    main()
