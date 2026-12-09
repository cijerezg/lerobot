"""Launch file: the wrist D405 through the stock RealSense driver, attached to the arm's tip.

    source /opt/ros/jazzy/setup.bash
    ros2 launch lerobot/adhocs/ros2_bridge/camera.launch.py

Needs `ros-jazzy-realsense2-camera`. The driver publishes the colour image, the depth image and a
coloured point cloud under /wrist, and its own frames (wrist_link, wrist_depth_optical_frame, ...).
The static transform below hangs wrist_link on end_link, so RViz can draw the cloud where the camera
really is. The pose is the calibrated one of adhocs/agent_policy/calib_real.json.
"""

import json
from pathlib import Path

import numpy as np
from launch import LaunchDescription
from launch_ros.actions import Node
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
SERIAL = "427622270837"
# The calibration gives the camera's optical frame (z forward, x right, y down) in end_link. The driver's
# root frame wrist_link is the same point with ROS body axes (x forward, y left, z up).
LINK_TO_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def generate_launch_description():
    end_to_optical = np.array(json.loads((HERE.parent / "agent_policy/calib_real.json").read_text())["end_to_wrist"])
    x, y, z = end_to_optical[:3, 3]
    qx, qy, qz, qw = Rotation.from_matrix(end_to_optical[:3, :3] @ LINK_TO_OPTICAL.T).as_quat()
    return LaunchDescription(
        [
            Node(
                package="realsense2_camera",
                executable="realsense2_camera_node",
                namespace="",
                name="wrist",
                parameters=[
                    {
                        "camera_name": "wrist",
                        "serial_no": f"_{SERIAL}",  # the underscore keeps ROS from reading it as a number
                        "depth_module.depth_profile": "640x480x30",
                        "depth_module.color_profile": "640x480x30",
                        "pointcloud.enable": True,
                    }
                ],
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                arguments=[
                    "--x", str(x), "--y", str(y), "--z", str(z),
                    "--qx", str(qx), "--qy", str(qy), "--qz", str(qz), "--qw", str(qw),
                    "--frame-id", "end_link", "--child-frame-id", "wrist_link",
                ],
            ),
        ]
    )
