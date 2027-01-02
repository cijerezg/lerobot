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

import logging
import time
from typing import TYPE_CHECKING

from lerobot.motors import MotorCalibration
from lerobot.types import RobotAction
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.import_utils import _motorbridge_smart_servo_available, require_package

from ..teleoperator import Teleoperator
from ..utils import TeleopEvents
from .config_rebot_102_leader import RebotArm102LeaderTeleopConfig
from .mapping import raw_to_position, unwrap_raw

if TYPE_CHECKING:
    from .hd_controller import RebotArm102HDController

if TYPE_CHECKING or _motorbridge_smart_servo_available:
    from motorbridge_smart_servo import FashionStarServo, ServoMonitor
else:
    FashionStarServo = None
    ServoMonitor = None

logger = logging.getLogger(__name__)

_SETTLE_SEC = 0.01


class RebotArm102Leader(Teleoperator):
    """Seeed Studio StarArm102 / reBot Arm 102 leader arm.

    The encoder-only 102LD keeps the motorbridge read path. The actuated 102HD uses
    the vendor SDK because its working sync-with-power command is not exposed by
    motorbridge-smart-servo.
    """

    config_class = RebotArm102LeaderTeleopConfig
    name = "rebot_102_leader"

    def __init__(self, config: RebotArm102LeaderTeleopConfig):
        super().__init__(config)
        self.config = config
        self._hd_controller: RebotArm102HDController | None = None
        if config.variant == "102LD":
            require_package("motorbridge-smart-servo", extra="rebot", import_name="motorbridge_smart_servo")
        self.bus: FashionStarServo | None = None
        self.motor_names = list(config.joint_ids.keys())
        self._last_raw_positions: dict[str, float] = {}
        self._last_action: dict[str, float] | None = None
        self._action_is_fresh = True

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.motor_names}

    @property
    def feedback_features(self) -> dict[str, type]:
        if self.config.variant != "102HD":
            return {}
        return {f"{motor}.pos": float for motor in self.motor_names}

    @property
    def is_connected(self) -> bool:
        if self.config.variant == "102HD":
            return self._hd_controller is not None and self._hd_controller.is_connected
        return self.bus is not None

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        logger.info(f"Connecting {self} on {self.config.port}...")
        if self.config.variant == "102HD":
            require_package("fashionstar-uart-sdk", extra="rebot", import_name="fashionstar_uart_sdk")
            from .hd_controller import RebotArm102HDController

            controller = RebotArm102HDController(self.config)
            try:
                controller.connect()
                self._hd_controller = controller
                if not self.is_calibrated and calibrate:
                    logger.info(
                        "No calibration file found for the 102HD leader or its joint set changed"
                    )
                    self.calibrate()
                self.configure()
            except Exception:
                controller.close()
                self._hd_controller = None
                raise
            logger.info(f"{self} connected in actuated 102HD mode (torque unloaded).")
            return

        bus = FashionStarServo(self.config.port, baudrate=self.config.baudrate)
        try:
            for motor_name, motor_id in self.config.joint_ids.items():
                if not bus.ping(motor_id):
                    raise RuntimeError(f"Servo not found for {motor_name} (id={motor_id}).")
                self._last_raw_positions[motor_name] = 0.0
            self.bus = bus

            if not self.is_calibrated and calibrate:
                logger.info(
                    "Mismatch between calibration values in the motor and the calibration file or no calibration file found"
                )
                self.calibrate()

            self.configure()
        except Exception:
            bus.close()
            self.bus = None
            raise

        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return bool(self.calibration) and set(self.calibration) == set(self.motor_names)

    def calibrate(self) -> None:
        if self.calibration:
            user_input = input(
                f"Press ENTER to use provided calibration file associated with the id {self.id}, "
                "or type 'c' and press ENTER to run calibration: "
            )
            if user_input.strip().lower() != "c":
                logger.info(f"Using calibration file associated with the id {self.id}")
                return

        logger.info(f"\nRunning calibration of {self}")
        input(
            "\nCalibration: set zero position.\n"
            "Manually move the reBot Arm 102 to its zero pose and close the gripper.\n"
            "Press ENTER when ready..."
        )

        if self.config.variant == "102HD":
            if self._hd_controller is None:
                raise RuntimeError("102HD leader is not connected")
            self._hd_controller.set_origin_points()
            self.calibration = {
                motor_name: MotorCalibration(
                    id=motor_id,
                    drive_mode=0,
                    homing_offset=0,
                    range_min=int(self.config.joint_ranges[motor_name][0]),
                    range_max=int(self.config.joint_ranges[motor_name][1]),
                )
                for motor_name, motor_id in self.config.joint_ids.items()
            }
            self._save_calibration()
            logger.info(f"Calibration saved to {self.calibration_fpath}")
            return

        self.calibration = {}
        for motor_name, motor_id in self.config.joint_ids.items():
            self.bus.unlock(motor_id)
            time.sleep(_SETTLE_SEC)
            self.bus.set_origin_point(motor_id)
            range_min, range_max = self.config.joint_ranges[motor_name]
            self.calibration[motor_name] = MotorCalibration(
                id=motor_id,
                drive_mode=0,
                homing_offset=0,
                range_min=int(range_min),
                range_max=int(range_max),
            )

        self._save_calibration()
        logger.info(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        if self.config.variant == "102HD":
            if self._hd_controller is None:
                raise RuntimeError("102HD leader is not connected")
            self._hd_controller.configure()
            return
        for motor_id in self.config.joint_ids.values():
            self.bus.unlock(motor_id)
            time.sleep(_SETTLE_SEC)
        # Reset the multi-turn counter of each servo individually.
        for motor_id in self.config.joint_ids.values():
            self.bus.reset_multi_turn(motor_id)

    def _read_raw_positions(self) -> dict[str, float]:
        result: dict[int, ServoMonitor | None] = self.bus.sync_monitor(list(self.config.joint_ids.values()))
        id_to_name = {v: k for k, v in self.config.joint_ids.items()}
        raw_positions: dict[str, float] = {}
        for motor_id, monitor in result.items():
            motor_name = id_to_name[motor_id]
            if monitor is None:
                raise RuntimeError(f"Servo {motor_name} (id={motor_id}) has never responded.")
            raw_positions[motor_name] = monitor.angle_deg
        return raw_positions

    @staticmethod
    def _round_to_valid_range(value: float, min_value: float, max_value: float) -> tuple[float, int]:
        """Unwrap a multi-turn angle into the ±180° window centred on (min+max)/2.

        The servo may report an angle that has accumulated extra full rotations
        (value = true_angle + N*360). Subtract the nearest whole number of turns
        to bring it back into [center-180, center+180]. Returns the unwrapped
        angle and the number of turns removed.
        """
        center = (min_value + max_value) / 2.0
        turns = round((value - center) / 360.0)
        return value - turns * 360.0, abs(turns)

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        start = time.perf_counter()
        if self.config.variant == "102HD":
            positions = self._hd_controller.read_positions()
            self._action_is_fresh = self._hd_controller.last_read_fresh
            action_dict = {f"{name}.pos": value for name, value in positions.items()}
            self._last_action = dict(action_dict)
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read action: {dt_ms:.1f}ms")
            return action_dict

        try:
            raw_positions = self._read_raw_positions()
            self._last_raw_positions = raw_positions
        except Exception as e:
            logger.error(f"Failed to read raw positions: {e}")
            logger.warning("[EMERGENCY STOP] Hold the follower arm and cut off the main power to the arms.")
            logger.warning(
                "[EMERGENCY STOP] Break the teleoperation session and check the leader USB connection or power."
            )
            raw_positions = self._last_raw_positions

        action_dict: dict[str, float] = {}
        for motor_name in self.motor_names:
            range_min, range_max = self.config.joint_ranges[motor_name]
            direction = self.config.joint_directions[motor_name]
            unwrapped = unwrap_raw(raw_positions[motor_name], [range_min, range_max], direction)
            k = round(abs(raw_positions[motor_name] - unwrapped) / 360.0)
            position = raw_to_position(raw_positions[motor_name], [range_min, range_max], direction)
            if k > 0:
                logger.debug(
                    f"Servo {motor_name} (id={self.config.joint_ids[motor_name]}) wrapped {k} * 360°. "
                    f"Unwrapped pos: {unwrapped:.1f}° (raw: {raw_positions[motor_name]:.1f}°)"
                )
            action_dict[f"{motor_name}.pos"] = max(float(range_min), min(float(range_max), position))

        self._last_action = dict(action_dict)
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read action: {dt_ms:.1f}ms")
        return action_dict

    @property
    def last_action(self) -> dict[str, float] | None:
        """Most recent joint positions read by get_action without querying UART again."""
        return dict(self._last_action) if self._last_action is not None else None

    @property
    def action_is_fresh(self) -> bool:
        """Whether the last get_action call obtained a complete new monitor sample."""
        return self._action_is_fresh

    @property
    def is_intervening(self) -> bool:
        """Side-effect-free check of live 102HD human intervention state (does not consume one-shot events)."""
        return bool(self._hd_controller is not None and self._hd_controller.is_intervening)

    def send_feedback(self, feedback: dict[str, float]) -> None:
        if self.config.variant != "102HD":
            raise NotImplementedError("Feedback is only supported by the reBot Arm 102HD leader.")
        if self._hd_controller is None or not self._hd_controller.is_connected:
            raise RuntimeError("102HD leader is not connected")
        self._hd_controller.send_positions(feedback)

    def enable_torque(self) -> None:
        if self.config.variant != "102HD":
            raise NotImplementedError("Torque control is only supported by the reBot Arm 102HD leader.")
        if self._hd_controller is None:
            raise RuntimeError("102HD leader is not connected")
        self._hd_controller.enable_torque()

    def disable_torque(self) -> None:
        if self.config.variant != "102HD":
            raise NotImplementedError("Torque control is only supported by the reBot Arm 102HD leader.")
        if self._hd_controller is not None:
            self._hd_controller.disable_torque()

    def apply_haptics(
        self,
        damping_mw: dict[str, int] | None = None,
        spring_targets: dict[str, tuple[float, int]] | None = None,
    ) -> None:
        if self.config.variant != "102HD":
            raise NotImplementedError("Contact haptics are only supported by the reBot Arm 102HD leader.")
        if self._hd_controller is None or not self._hd_controller.is_connected:
            raise RuntimeError("102HD leader is not connected")
        self._hd_controller.apply_haptics(damping_mw=damping_mw, spring_targets=spring_targets)

    def clear_haptics(self) -> None:
        if self.config.variant != "102HD":
            return
        if self._hd_controller is not None and self._hd_controller.is_connected:
            self._hd_controller.clear_haptics()

    def start_trace(self, path) -> None:
        if self.config.variant != "102HD":
            raise NotImplementedError("Tracing is only supported by the reBot Arm 102HD leader.")
        if self._hd_controller is None:
            raise RuntimeError("102HD leader is not connected")
        self._hd_controller.start_trace(path)

    def get_teleop_events(self) -> dict[TeleopEvents, bool]:
        if self.config.variant == "102HD":
            if self._hd_controller is None:
                raise RuntimeError("102HD leader is not connected")
            return self._hd_controller.get_teleop_events()
        return {
            TeleopEvents.IS_INTERVENTION: False,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.START_EPISODE: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }

    @check_if_not_connected
    def disconnect(self) -> None:
        if self.config.variant == "102HD":
            self._hd_controller.close()
            self._hd_controller = None
            logger.info(f"{self} disconnected and unloaded.")
            return
        self.bus.close()
        self.bus = None
        logger.info(f"{self} disconnected.")
