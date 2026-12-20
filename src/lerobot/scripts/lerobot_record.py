# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""
Records a dataset via teleoperation.  This is a pure data-collection
tool — no policy inference.  For deploying trained policies, use
``lerobot-rollout`` instead.

For the ReBot B601 follower, press H while recording to park and end the episode.
The return motion (including RGB/depth) is recorded. With --teleop.variant=102HD,
the leader follows the park ramp and is released after arrival, F freezes/unfreezes
both arms, P scales arm motion for precision alignment, and contact haptics (toggle
with C) keeps the leader unloaded in free space while adding light resistance when
the follower stalls or presses against an obstacle. The follower holds during reset;
an encoder-only leader must be returned to the matching pose by hand.
Right/left arrows and Escape retain their normal end/re-record/stop controls.

Requires: pip install 'lerobot[core_scripts]'  (includes dataset + hardware + viz extras)

Example:

```shell
lerobot-record \\
    --robot.type=so100_follower \\
    --robot.port=/dev/tty.usbmodem58760431541 \\
    --robot.cameras="{laptop: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \\
    --robot.id=black \\
    --teleop.type=so100_leader \\
    --teleop.port=/dev/tty.usbmodem58760431551 \\
    --teleop.id=blue \\
    --dataset.repo_id=<my_username>/<my_dataset_name> \\
    --dataset.num_episodes=2 \\
    --dataset.single_task="Grab the cube" \\
    --dataset.streaming_encoding=true \\
    --dataset.encoder_threads=2 \\
    --display_data=true
```

Example recording with bimanual so100:
```shell
lerobot-record \\
  --robot.type=bi_so_follower \\
  --robot.left_arm_config.port=/dev/tty.usbmodem5A460822851 \\
  --robot.right_arm_config.port=/dev/tty.usbmodem5A460814411 \\
  --robot.id=bimanual_follower \\
  --robot.left_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
    top: {"type": "opencv", "index_or_path": 3, "width": 640, "height": 480, "fps": 30},
  }' --robot.right_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
    front: {"type": "opencv", "index_or_path": 4, "width": 640, "height": 480, "fps": 30},
  }' \\
  --teleop.type=bi_so_leader \\
  --teleop.left_arm_config.port=/dev/tty.usbmodem5A460852721 \\
  --teleop.right_arm_config.port=/dev/tty.usbmodem5A460819811 \\
  --teleop.id=bimanual_leader \\
  --display_data=true \\
  --dataset.repo_id=${HF_USER}/bimanual-so-handover-cube \\
  --dataset.num_episodes=25 \\
  --dataset.single_task="Grab and handover the red cube to the other arm" \\
  --dataset.streaming_encoding=true \\
  --dataset.encoder_threads=2
```

Example recording with custom video encoding parameters:
```shell
lerobot-record \\
    --robot.type=so100_follower \\
    --robot.port=/dev/tty.usbmodem58760431541 \\
    --robot.cameras="{laptop: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \\
    --robot.id=black \\
    --teleop.type=so100_leader \\
    --teleop.port=/dev/tty.usbmodem58760431551 \\
    --teleop.id=blue \\
    --dataset.repo_id=<my_username>/<my_dataset_name> \\
    --dataset.num_episodes=2 \\
    --dataset.single_task="Grab the cube" \\
    --dataset.streaming_encoding=true \\
    --dataset.encoder_threads=2 \\
    --dataset.camera_encoder.vcodec=h264 \\
    --dataset.camera_encoder.preset=fast \\
    --dataset.camera_encoder.extra_options={"tune": "film", "profile:v": "high", "bf": 2} \\
    --display_data=true
```
"""

import logging
import math
import time
from dataclasses import asdict, dataclass
from pprint import pformat

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.reachy2_camera import Reachy2CameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.common.control_utils import (
    init_keyboard_listener,
    is_headless,
    sanity_check_dataset_robot_compatibility,
)
from lerobot.configs import parser
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
    safe_stop_image_writer,
)
from lerobot.datasets.depth_writer import write_depth
from lerobot.datasets.utils import ROBOT_CONTROL_PATH
from lerobot.processor import (
    RobotAction,
    RobotObservation,
    RobotProcessorPipeline,
    make_default_processors,
)
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_so_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    rebot_b601_follower,
    bi_rebot_b601_follower,
    reachy2,
    so_follower,
    unitree_g1 as unitree_g1_robot,
)
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_so_leader,
    homunculus,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    openarm_mini,
    rebot_102_leader,
    bi_rebot_102_leader,
    reachy2_teleoperator,
    so_leader,
    unitree_g1,
)
from lerobot.teleoperators.keyboard import KeyboardTeleop
from lerobot.teleoperators.utils import TeleopFeedbackError
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.io_utils import write_json
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import (
    init_logging,
    log_say,
)
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data


@dataclass
class RecordConfig:
    robot: RobotConfig
    dataset: DatasetRecordConfig
    # Teleoperator to control the robot (required)
    teleop: TeleoperatorConfig | None = None
    # Display all cameras on screen
    display_data: bool = False
    # Display data on a remote Rerun server
    display_ip: str | None = None
    # Port of the remote Rerun server
    display_port: int | None = None
    # Whether to  display compressed images in Rerun
    display_compressed_images: bool = False
    # Use vocal synthesis to read events.
    play_sounds: bool = True
    # Resume recording on an existing dataset.
    resume: bool = False

    def __post_init__(self):
        if self.teleop is None:
            raise ValueError(
                "A teleoperator is required for recording. "
                "Use --teleop.type=... to specify one. "
                "For policy-based deployment, use lerobot-rollout instead."
            )


""" --------------- record_loop() data flow --------------------------
       [ Robot ]
           V
     [ robot.get_observation() ] ---> raw_obs
           V
     [ robot_observation_processor ] ---> processed_obs
           V
     [ Teleoperator ]
     |
     |  [teleop.get_action] -> raw_action
     |          |
     |          V
     | [teleop_action_processor]
     |          |
     '---> processed_teleop_action
                               V
                  [ robot_action_processor ] --> robot_action_to_send
                               V
                    [ robot.send_action() ] -- (Robot Executes)
                               V
                    ( Save to Dataset )
                               V
                  ( Rerun Log / Loop Wait )
"""


class _HomeInterrupted(Exception):
    """An existing recording hotkey interrupted the return motion."""


def _park_and_record(
    robot: rebot_b601_follower.RebotB601Follower,
    teleop: Teleoperator | list[Teleoperator] | None,
    events: dict,
    fps: int,
    dataset: LeRobotDataset,
    robot_observation_processor: RobotProcessorPipeline,
    single_task: str | None,
    display_data: bool,
    display_compressed_images: bool,
    depth_stride: int,
) -> RobotAction:
    """Record the existing ReBot park routine, then return the pose to hold at reset."""

    def on_step(action):
        if events["exit_early"] or events["stop_recording"]:
            raise _HomeInterrupted
        obs = robot.get_observation()
        obs_processed = robot_observation_processor(obs)
        observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)
        action_frame = build_dataset_frame(dataset.features, action, prefix=ACTION)
        dataset.add_frame({**observation_frame, **action_frame, "task": single_task})
        write_depth(dataset, obs, depth_stride)
        if display_data:
            log_rerun_data(
                observation=obs_processed, action=action, compress_images=display_compressed_images
            )

    mirror_leader = (
        isinstance(teleop, rebot_102_leader.RebotArm102Leader) and teleop.config.variant == "102HD"
    )
    leader_alive = mirror_leader

    def feed_leader(action):
        nonlocal leader_alive
        if leader_alive:
            try:
                teleop.send_feedback(action)
            except TeleopFeedbackError:
                leader_alive = False
                logging.exception("Leader feedback fault; continuing to park the follower.")

    def park_step(action):
        feed_leader(action)
        on_step(action)

    logging.info("Returning home; recording the park motion until arrival is confirmed.")
    try:
        if mirror_leader:
            # Hold the follower and smoothly close any tracking gap before mirroring.
            obs = robot.get_observation()
            target = {key: obs[key] for key in robot.action_features}
            robot.send_action(target)
            try:
                teleop.enable_torque()
                current = teleop.get_action()
                gap = max(abs(target[key] - current[key]) for key in target)
                steps = max(math.ceil(fps), math.ceil(fps * gap / robot.config.park_deg_per_s))
                for step in range(1, steps + 1):
                    tick_start = time.perf_counter()
                    if events["exit_early"] or events["stop_recording"]:
                        raise _HomeInterrupted
                    t = step / steps
                    feed_leader({key: current[key] + (target[key] - current[key]) * t for key in target})
                    on_step(target)
                    precise_sleep(max(0.0, 1 / fps - (time.perf_counter() - tick_start)))
                    if not leader_alive:
                        break
            except TeleopFeedbackError:
                leader_alive = False
                logging.exception("Leader could not engage feedback; parking the follower alone.")
        robot.park(on_step=park_step, fps=fps)
    except _HomeInterrupted:
        # Cancel the in-flight target, then preserve normal stop/re-record semantics.
        events["exit_early"] = False
        obs = robot.get_observation()
        hold_position = {key: obs[key] for key in robot.action_features}
        robot.send_action(hold_position)
        logging.info("Return home interrupted by recording hotkey; holding current position.")
        return hold_position
    finally:
        events["return_home"] = False
        if mirror_leader:
            teleop.disable_torque()
    logging.info(
        "Home reached. Leader released; episode ended."
        if mirror_leader
        else "Home reached. Episode ended; return the leader to home before the next episode."
    )
    return {f"{name}.pos": value for name, value in robot.config.park_pose.items()}


def _hold_frozen(
    robot: Robot,
    teleop: rebot_102_leader.RebotArm102Leader,
    events: dict,
    fps: int,
    teleop_action_processor: RobotProcessorPipeline,
    robot_action_processor: RobotProcessorPipeline,
    robot_observation_processor: RobotProcessorPipeline,
    display_data: bool,
    display_compressed_images: bool,
) -> None:
    """Hold the follower and the leader at the leader's current pose until F or another hotkey."""
    hold = teleop.get_action()
    logging.info("Frozen: follower and leader hold, nothing is recorded. Press F to resume.")
    try:
        teleop.enable_torque()
        while events["frozen"] and not (
            events["exit_early"] or events["stop_recording"] or events["return_home"]
        ):
            tick_start = time.perf_counter()
            teleop.send_feedback(hold)
            obs = robot.get_observation()
            robot.send_action(robot_action_processor((teleop_action_processor((hold, obs)), obs)))
            if display_data:
                log_rerun_data(
                    observation=robot_observation_processor(obs),
                    action=hold,
                    compress_images=display_compressed_images,
                )
            precise_sleep(max(0.0, 1 / fps - (time.perf_counter() - tick_start)))
    except TeleopFeedbackError:
        logging.exception("Leader feedback fault; unfreezing.")
    finally:
        events["frozen"] = False
        teleop.disable_torque()
    logging.info("Unfrozen: leader released, recording resumes.")


def _resync_leader(
    robot: rebot_b601_follower.RebotB601Follower,
    teleop: rebot_102_leader.RebotArm102Leader,
    target: RobotAction,
    fps: int,
    teleop_action_processor: RobotProcessorPipeline,
    robot_action_processor: RobotProcessorPipeline,
) -> None:
    """Leave precision mode: hold the follower at its target and drive the leader onto it.

    Nothing is recorded; 1:1 teleoperation then resumes without a jump.
    """
    current = teleop.get_action()
    gap = max(abs(target[key] - current[key]) for key in target)
    steps = max(math.ceil(fps / 2), math.ceil(fps * gap / robot.config.park_deg_per_s))
    logging.info("Precision mode off: leader moves onto the follower, nothing is recorded.")
    try:
        teleop.enable_torque()
        for step in range(1, steps + 1):
            tick_start = time.perf_counter()
            t = step / steps
            teleop.send_feedback({key: current[key] + (target[key] - current[key]) * t for key in target})
            obs = robot.get_observation()
            robot.send_action(robot_action_processor((teleop_action_processor((target, obs)), obs)))
            precise_sleep(max(0.0, 1 / fps - (time.perf_counter() - tick_start)))
    except TeleopFeedbackError:
        logging.exception("Leader feedback fault; the follower returns to the leader at its own rate.")
    finally:
        teleop.disable_torque()
    logging.info("Normal mode: leader released, recording resumes.")


@safe_stop_image_writer
def record_loop(
    robot: Robot,
    events: dict,
    fps: int,
    teleop_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs after teleop
    robot_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs before robot
    robot_observation_processor: RobotProcessorPipeline[
        RobotObservation, RobotObservation
    ],  # runs after robot
    dataset: LeRobotDataset | None = None,
    teleop: Teleoperator | list[Teleoperator] | None = None,
    control_time_s: int | None = None,
    single_task: str | None = None,
    display_data: bool = False,
    display_compressed_images: bool = False,
    depth_stride: int = 1,
    hold_position: RobotAction | None = None,
) -> RobotAction | None:
    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")

    teleop_arm = teleop_keyboard = None
    if isinstance(teleop, list):
        teleop_keyboard = next((t for t in teleop if isinstance(t, KeyboardTeleop)), None)
        teleop_arm = next(
            (
                t
                for t in teleop
                if isinstance(
                    t,
                    (
                        so_leader.SO100Leader
                        | so_leader.SO101Leader
                        | koch_leader.KochLeader
                        | omx_leader.OmxLeader
                    ),
                )
            ),
            None,
        )

        if not (teleop_arm and teleop_keyboard and len(teleop) == 2 and robot.name == "lekiwi_client"):
            raise ValueError(
                "For multi-teleop, the list must contain exactly one KeyboardTeleop and one arm teleoperator. Currently only supported for LeKiwi robot."
            )

    control_interval = 1 / fps

    contact_haptics: rebot_102_leader.RebotContactHaptics | None = None
    if (
        isinstance(robot, rebot_b601_follower.RebotB601Follower)
        and isinstance(teleop, rebot_102_leader.RebotArm102Leader)
        and isinstance(teleop.config, rebot_102_leader.RebotArm102LeaderConfig)
        and teleop.config.variant == "102HD"
        and hold_position is None
    ):
        contact_haptics = rebot_102_leader.RebotContactHaptics(
            teleop.config,
            follower_position_kp=getattr(robot.config, "position_kp", None),
            follower_pos_vel_velocity=getattr(robot.config, "pos_vel_velocity", None),
        )
    haptics_was_active = False

    no_action_count = 0
    timestamp = 0
    start_episode_t = time.perf_counter()
    precision_anchor = None  # leader pose at precision-mode entry
    precision_target = None  # last scaled action sent in precision mode
    try:
        while timestamp < control_time_s:
            start_loop_t = time.perf_counter()

            if events.get("precision") and hold_position is not None:
                # The follower is parked: nothing to scale.
                events["precision"] = False

            # P again, or any hotkey that hands the follower back to the raw leader pose, leaves precision mode.
            if precision_anchor is not None and (
                not events["precision"]
                or events.get("frozen")
                or events["exit_early"]
                or events.get("return_home")
            ):
                if contact_haptics is not None:
                    if haptics_was_active:
                        teleop.clear_haptics()
                        haptics_was_active = False
                    contact_haptics.reset()
                events["precision"] = False
                precision_anchor = None
                _resync_leader(
                    robot=robot,
                    teleop=teleop,
                    target=precision_target,
                    fps=fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                )
                # Resync time does not count toward the episode.
                start_episode_t += time.perf_counter() - start_loop_t
                continue

            if events["exit_early"]:
                events["exit_early"] = False
                break

            if events.get("frozen"):
                if hold_position is not None:
                    # The follower is parked and the leader is free: nothing to freeze.
                    events["frozen"] = False
                else:
                    if contact_haptics is not None:
                        if haptics_was_active:
                            teleop.clear_haptics()
                            haptics_was_active = False
                        contact_haptics.reset()
                    _hold_frozen(
                        robot=robot,
                        teleop=teleop,
                        events=events,
                        fps=fps,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        display_data=display_data,
                        display_compressed_images=display_compressed_images,
                    )
                    # Frozen time does not count toward the episode.
                    start_episode_t += time.perf_counter() - start_loop_t
                    continue

            if events.get("return_home"):
                events["return_home"] = False
                if dataset is not None and isinstance(robot, rebot_b601_follower.RebotB601Follower):
                    if contact_haptics is not None:
                        if haptics_was_active:
                            teleop.clear_haptics()
                            haptics_was_active = False
                        contact_haptics.reset()
                    return _park_and_record(
                        robot=robot,
                        teleop=teleop,
                        events=events,
                        fps=fps,
                        dataset=dataset,
                        robot_observation_processor=robot_observation_processor,
                        single_task=single_task,
                        display_data=display_data,
                        display_compressed_images=display_compressed_images,
                        depth_stride=depth_stride,
                    )

            # Get robot observation
            obs = robot.get_observation()

            # Applies a pipeline to the raw robot observation, default is IdentityProcessor
            obs_processed = robot_observation_processor(obs)

            if dataset is not None:
                observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)

            # Get action from teleop
            raw_leader_act: RobotAction | None = None
            if hold_position is not None:
                # Keep the follower parked while the user resets the scene and leader.
                action_values = hold_position
                robot_action_to_send = hold_position
            elif isinstance(teleop, Teleoperator):
                act = teleop.get_action()
                raw_leader_act = act
                if robot.name == "unitree_g1":
                    teleop.send_feedback(obs)

                if precision_anchor is None and events.get("precision"):
                    precision_anchor = act
                    logging.info("Precision mode on. Press P to leave.")
                # The anchor is the mode: a P pressed mid-tick takes effect at the top of the next
                # tick, through the resync.
                if precision_anchor is not None:
                    scale = teleop.config.precision_scale
                    act = {
                        key: value
                        if key == "gripper.pos"
                        else precision_anchor[key] + scale * (value - precision_anchor[key])
                        for key, value in act.items()
                    }
                    precision_target = act

                # Applies a pipeline to the raw teleop action, default is IdentityProcessor
                act_processed_teleop = teleop_action_processor((act, obs))
                action_values = act_processed_teleop
                robot_action_to_send = robot_action_processor((act_processed_teleop, obs))

            elif isinstance(teleop, list):
                arm_action = teleop_arm.get_action()
                arm_action = {f"arm_{k}": v for k, v in arm_action.items()}
                keyboard_action = teleop_keyboard.get_action()
                base_action = robot._from_keyboard_to_base_action(keyboard_action)
                act = {**arm_action, **base_action} if len(base_action) > 0 else arm_action
                act_processed_teleop = teleop_action_processor((act, obs))
                action_values = act_processed_teleop
                robot_action_to_send = robot_action_processor((act_processed_teleop, obs))
            else:
                no_action_count += 1
                if no_action_count == 1 or no_action_count % 10 == 0:
                    logging.warning(
                        "No teleoperator provided, skipping action generation. "
                        "This is likely to happen when resetting the environment without a teleop device. "
                        "The robot won't be at its rest position at the start of the next episode."
                    )
                continue

            # Send action to robot
            # Action can eventually be clipped using `max_relative_target`,
            # so action actually sent is saved in the dataset. action = postprocessor.process(action)
            # TODO(steven, pepijn, adil): we should use a pipeline step to clip the action, so the sent action is the action that we input to the robot.
            _sent_action = robot.send_action(robot_action_to_send)

            if contact_haptics is not None and raw_leader_act is not None:
                haptics_on = events.get("contact_haptics", teleop.config.contact_haptics)
                if haptics_on:
                    haptic_out = contact_haptics.step(
                        leader_action=raw_leader_act,
                        follower_action=_sent_action,
                        observation=obs,
                    )
                    try:
                        teleop.apply_haptics(
                            damping_mw=haptic_out.damping_mw,
                            spring_targets=haptic_out.spring_targets,
                        )
                        haptics_was_active = haptic_out.is_active
                    except TeleopFeedbackError:
                        events["contact_haptics"] = False
                        contact_haptics.reset()
                        haptics_was_active = False
                        logging.exception("Leader contact haptics faulted; disabling haptics and continuing.")
                elif haptics_was_active:
                    teleop.clear_haptics()
                    contact_haptics.reset()
                    haptics_was_active = False
                else:
                    contact_haptics.reset()

            # Write to dataset
            if dataset is not None:
                action_frame = build_dataset_frame(dataset.features, action_values, prefix=ACTION)
                frame = {**observation_frame, **action_frame, "task": single_task}
                dataset.add_frame(frame)
                write_depth(dataset, obs, depth_stride)  # PNG16 depth alongside the dataset (uint16-preserving), post-add for correct indices

            if display_data:
                log_rerun_data(
                    observation=obs_processed, action=action_values, compress_images=display_compressed_images
                )

            dt_s = time.perf_counter() - start_loop_t

            sleep_time_s: float = control_interval - dt_s
            if sleep_time_s < 0:
                logging.warning(
                    f"Record loop is running slower ({1 / dt_s:.1f} Hz) than the target FPS ({fps} Hz). Dataset frames might be dropped and robot control might be unstable. Common causes are: 1) Camera FPS not keeping up 2) Policy inference taking too long 3) CPU starvation"
                )

            precise_sleep(max(sleep_time_s, 0.0))

            timestamp = time.perf_counter() - start_episode_t
    finally:
        if contact_haptics is not None and haptics_was_active:
            teleop.clear_haptics()

    if precision_anchor is not None:
        # The episode timed out in precision mode: the next loop starts 1:1.
        events["precision"] = False
        _resync_leader(
            robot=robot,
            teleop=teleop,
            target=precision_target,
            fps=fps,
            teleop_action_processor=teleop_action_processor,
            robot_action_processor=robot_action_processor,
        )


@parser.wrap()
def record(
    cfg: RecordConfig,
    teleop_action_processor: RobotProcessorPipeline | None = None,
    robot_action_processor: RobotProcessorPipeline | None = None,
    robot_observation_processor: RobotProcessorPipeline | None = None,
) -> LeRobotDataset:
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        init_rerun(session_name="recording", ip=cfg.display_ip, port=cfg.display_port)
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None

    # Fall back to identity pipelines when the caller doesn't supply processors.
    if (
        teleop_action_processor is None
        or robot_action_processor is None
        or robot_observation_processor is None
    ):
        _t, _r, _o = make_default_processors()
        teleop_action_processor = teleop_action_processor or _t
        robot_action_processor = robot_action_processor or _r
        robot_observation_processor = robot_observation_processor or _o

    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(
                action=robot.action_features
            ),  # TODO(steven, pepijn): in future this should be come from teleop or policy
            use_videos=cfg.dataset.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.dataset.video,
        ),
    )

    dataset = None
    listener = None

    try:
        if cfg.resume:
            num_cameras = len(robot.cameras) if hasattr(robot, "cameras") else 0
            dataset = LeRobotDataset.resume(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                camera_encoder=cfg.dataset.camera_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
                image_writer_processes=cfg.dataset.num_image_writer_processes if num_cameras > 0 else 0,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras
                if num_cameras > 0
                else 0,
            )
            sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, dataset_features)
        else:
            # Reject eval_ prefix — for policy evaluation use lerobot-rollout
            repo_name = cfg.dataset.repo_id.split("/", 1)[-1]
            if repo_name.startswith("eval_"):
                raise ValueError(
                    "Dataset names starting with 'eval_' are reserved for policy evaluation. "
                    "lerobot-record is for data collection only. Use lerobot-rollout for policy deployment."
                )
            cfg.dataset.stamp_repo_id()
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=cfg.dataset.root,
                robot_type=robot.name,
                features=dataset_features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * len(robot.cameras),
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                camera_encoder=cfg.dataset.camera_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )
            if hasattr(robot, "control_settings"):
                write_json(robot.control_settings, dataset.root / ROBOT_CONTROL_PATH)

        robot.connect()
        if teleop is not None:
            teleop.connect()

        enable_return_home = isinstance(robot, rebot_b601_follower.RebotB601Follower)
        # Freeze needs a leader that can hold its pose, else the follower jumps on unfreeze.
        enable_freeze = (
            isinstance(teleop, rebot_102_leader.RebotArm102Leader) and teleop.config.variant == "102HD"
        )
        enable_contact_haptics = enable_freeze and enable_return_home
        listener, events = init_keyboard_listener(
            enable_return_home=enable_return_home,
            enable_freeze=enable_freeze,
            # Precision needs the same leader: it is driven back onto the follower on exit.
            enable_precision=enable_freeze and enable_return_home,
            enable_contact_haptics=enable_contact_haptics,
            initial_contact_haptics=enable_contact_haptics and teleop.config.contact_haptics,
        )
        if enable_return_home:
            logging.info(
                "Recording controls: H = park and end episode, right = end, left = re-record, Esc = stop."
            )
        if enable_freeze:
            logging.info("F = freeze/unfreeze (follower and leader hold, nothing is recorded).")
        if enable_freeze and enable_return_home:
            logging.info(
                f"P = precision mode on/off (follower moves {teleop.config.precision_scale}x the leader,"
                " gripper 1:1)."
            )
        if enable_contact_haptics:
            state_str = "on" if teleop.config.contact_haptics else "off"
            logging.info(
                f"C = contact haptics on/off (currently {state_str}, "
                f"mode={teleop.config.haptic_mode}, gain={teleop.config.haptic_gain:g})."
            )

        if not cfg.dataset.streaming_encoding:
            logging.info(
                "Streaming encoding is disabled. If you have capable hardware, consider enabling it for way faster episode saving. --dataset.streaming_encoding=true --dataset.encoder_threads=2 # --dataset.camera_encoder.vcodec=auto. More info in the documentation: https://huggingface.co/docs/lerobot/streaming_video_encoding"
            )

        with VideoEncodingManager(dataset, save_partial_episode=True):
            recorded_episodes = 0
            while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
                log_say(f"Recording episode {dataset.num_episodes}", cfg.play_sounds)
                hold_position = record_loop(
                    robot=robot,
                    events=events,
                    fps=cfg.dataset.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    teleop=teleop,
                    dataset=dataset,
                    control_time_s=cfg.dataset.episode_time_s,
                    single_task=cfg.dataset.single_task,
                    display_data=cfg.display_data,
                    display_compressed_images=display_compressed_images,
                    depth_stride=cfg.dataset.depth_stride,
                )

                # Execute a few seconds without recording to give time to manually reset the environment
                # Skip reset for the last episode to be recorded
                if not events["stop_recording"] and (
                    (recorded_episodes < cfg.dataset.num_episodes - 1) or events["rerecord_episode"]
                ):
                    log_say("Reset the environment", cfg.play_sounds)
                    if hold_position is not None:
                        logging.info(
                            "Follower holding. Reset the scene and return the leader to the matching pose "
                            "before the reset timer expires (right arrow skips the remaining reset time)."
                        )

                    record_loop(
                        robot=robot,
                        events=events,
                        fps=cfg.dataset.fps,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        teleop=teleop,
                        control_time_s=cfg.dataset.reset_time_s,
                        single_task=cfg.dataset.single_task,
                        display_data=cfg.display_data,
                        hold_position=hold_position,
                    )

                if events["rerecord_episode"]:
                    log_say("Re-record episode", cfg.play_sounds)
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    continue

                dataset.save_episode()
                recorded_episodes += 1
    finally:
        log_say("Stop recording", cfg.play_sounds, blocking=True)

        if dataset:
            dataset.finalize()

        if robot.is_connected:
            robot.disconnect()
        if teleop and teleop.is_connected:
            teleop.disconnect()

        if not is_headless() and listener:
            listener.stop()

        if cfg.dataset.push_to_hub:
            if dataset and dataset.num_episodes > 0:
                dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
            else:
                logging.warning("No episodes saved — skipping push to hub")

        log_say("Exiting", cfg.play_sounds)
    return dataset


def main():
    register_third_party_plugins()
    record()


if __name__ == "__main__":
    main()
