"""ROS 2 node: publish the follower arm's joints on /joint_states. Read only: no enable, no mode change, no write.

    source /opt/ros/jazzy/setup.bash
    uv run python lerobot/adhocs/ros2_bridge/joint_states.py --port=/dev/ttyACM0

The motors are only asked for their feedback frame, so the arm stays as it is: limp if it was limp
(move it by hand and watch the numbers), holding if another run left the torque on.
"""

import argparse

import rclpy
from motorbridge import Controller
from rclpy.node import Node
from sensor_msgs.msg import JointState

from lerobot.robots.rebot_b601_follower.config_rebot_b601_follower import RebotB601FollowerConfig
from lerobot.robots.rebot_b601_follower.rebot_b601_follower import MOTOR_MODELS

# Names of the vendored URDF (robots/rebot_b601_follower/urdf/README.md: identity mapping, no sign
# flips), so robot_state_publisher can use the topic as it is. The gripper has no URDF joint.
JOINT_NAMES = {
    "shoulder_pan": "joint1",
    "shoulder_lift": "joint2",
    "elbow_flex": "joint3",
    "wrist_flex": "joint4",
    "wrist_yaw": "joint5",
    "wrist_roll": "joint6",
    "gripper": "gripper",
}


class JointStateBridge(Node):
    def __init__(self, port: str, hz: float):
        super().__init__("rebot_joint_states")
        can_ids = RebotB601FollowerConfig(port=port).motor_can_ids
        self.bus = Controller.from_dm_serial(serial_port=port)
        self.motors = {
            name: self.bus.add_damiao_motor(send_id, recv_id, MOTOR_MODELS[name])
            for name, (send_id, recv_id) in can_ids.items()
        }
        # A publisher is this node's end of a topic: (message type, topic name, queue depth).
        self.publisher = self.create_publisher(JointState, "joint_states", 10)
        # ROS calls self.tick every 1 / hz seconds while rclpy.spin() runs.
        self.create_timer(1.0 / hz, self.tick)

    def tick(self):
        for motor in self.motors.values():
            motor.request_feedback()
        self.bus.poll_feedback_once()
        states = [motor.get_state() for motor in self.motors.values()]
        if any(state is None for state in states):
            self.get_logger().warn("no feedback from a motor yet (arm powered?)", throttle_duration_sec=2.0)
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [JOINT_NAMES[name] for name in self.motors]
        msg.position = [state.pos for state in states]  # rad, the ROS convention
        msg.velocity = [state.vel for state in states]  # rad / s
        msg.effort = [state.torq for state in states]  # N * m
        self.publisher.publish(msg)


parser = argparse.ArgumentParser()
parser.add_argument("--port", default="/dev/ttyACM0")
parser.add_argument("--hz", type=float, default=30.0)
args = parser.parse_args()

rclpy.init()
node = JointStateBridge(args.port, args.hz)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
for motor in node.motors.values():
    motor.close()
node.bus.close()
