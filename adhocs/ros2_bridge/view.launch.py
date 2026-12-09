"""Launch file: robot_state_publisher + RViz for the follower. Needs joint_states.py running.

    source /opt/ros/jazzy/setup.bash
    ros2 launch lerobot/adhocs/ros2_bridge/view.launch.py

robot_state_publisher reads the URDF, listens to /joint_states and publishes where every link is
(the /tf topic). RViz draws the URDF's shapes at those places.

The vendored URDF names mesh files that are not in the repo, so each link is drawn as its convex
hull (urdf/link_hulls.npz), written here as STL files under /tmp/rebot_hull_meshes.
"""

import struct
from pathlib import Path

import numpy as np
from launch import LaunchDescription
from launch_ros.actions import Node

HERE = Path(__file__).parent
URDF_DIR = HERE.parents[1] / "src/lerobot/robots/rebot_b601_follower/urdf"
MESH_DIR = Path("/tmp/rebot_hull_meshes")


def write_stl(path, vertices, faces):
    triangles = vertices[faces]  # (F, 3, 3)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    # A hull is convex: a normal that points at the centre belongs to a triangle listed backwards.
    inward = np.einsum("fk,fk->f", normals, triangles[:, 0] - vertices.mean(axis=0)) < 0
    triangles[inward] = triangles[inward][:, ::-1]
    normals[inward] *= -1
    with open(path, "wb") as file:
        file.write(b"\0" * 80 + struct.pack("<I", len(triangles)))
        for normal, triangle in zip(normals, triangles):
            file.write(struct.pack("<12fH", *normal, *triangle.ravel(), 0))


def generate_launch_description():
    MESH_DIR.mkdir(exist_ok=True)
    urdf = (URDF_DIR / "reBot-DevArm_fixend.urdf").read_text()
    with np.load(URDF_DIR / "link_hulls.npz") as hulls:
        for link in sorted({key.split(".")[0] for key in hulls.files}):
            write_stl(MESH_DIR / f"{link}.stl", hulls[f"{link}.v"], hulls[f"{link}.f"])
            urdf = urdf.replace(f"meshes/{link}.STL", f"file://{MESH_DIR}/{link}.stl")
    return LaunchDescription(
        [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": urdf}],
            ),
            Node(package="rviz2", executable="rviz2", arguments=["-d", str(HERE / "view.rviz")]),
        ]
    )
