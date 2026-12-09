# ros2_bridge (2026-12-07)

Question: what does the follower look like from ROS 2 (Jazzy, `/opt/ros/jazzy`)?

## Files

- `joint_states.py`: a ROS 2 node that publishes the seven motors' position (rad), velocity (rad / s) and
  torque (N * m) on `/joint_states` as `sensor_msgs/JointState`. Read only: no enable, no mode change, no
  write. Joint names are the vendored URDF's (`joint1` .. `joint6`) plus `gripper`.

- `view.launch.py`: starts `robot_state_publisher` (URDF + `/joint_states` -> link poses on `/tf`) and RViz
  with `view.rviz`. Links are drawn as their convex hulls (`urdf/link_hulls.npz`), written as STL files
  under `/tmp/rebot_hull_meshes`; the URDF's own meshes are not in the repo. The gripper has no URDF joint
  and is not drawn moving.

- `camera.launch.py`: the wrist D405 through the stock driver (`ros-jazzy-realsense2-camera`): colour image
  `/wrist/color/image_raw`, depth `/wrist/depth/image_rect_raw`, coloured cloud `/wrist/depth/color/points`.
  A static transform hangs the driver's `wrist_link` on `end_link` with the calibrated pose of
  `adhocs/agent_policy/calib_real.json`. `view.rviz` shows the image and the cloud.

## Run

    source /opt/ros/jazzy/setup.bash
    uv run python lerobot/adhocs/ros2_bridge/joint_states.py --port=/dev/ttyACM0

In a second terminal (after the same `source` line):

    ros2 topic list
    ros2 topic echo /joint_states
    ros2 topic hz /joint_states

The 3D view, in a third terminal with `joint_states.py` running:

    source /opt/ros/jazzy/setup.bash
    ros2 launch lerobot/adhocs/ros2_bridge/view.launch.py

The wrist camera, in its own terminal (nothing else may hold the camera):

    source /opt/ros/jazzy/setup.bash
    ros2 launch lerobot/adhocs/ros2_bridge/camera.launch.py

The follower must be powered and nothing else may hold the port (no recording or inference running).

## Found

2026-12-07: the node publishes the seven joints with the torque off (motor status 0). `/joint_states` runs at 30.0 Hz.
The launch file loads the URDF and hulls without errors; `tf2_echo base_link end_link` gives the tip at
(0.260, -0.003, 0.188) m in the park pose. The RViz picture was not looked at by me; the user saw the model follow the arm.
Camera (driver 4.59.1): image 30.0 Hz, cloud 23 Hz, in `wrist_depth_optical_frame`; RViz subscribes to
both. Whether the cloud lands on the real objects was not checked.
