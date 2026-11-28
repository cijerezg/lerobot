#!/usr/bin/env python
"""Wrist camera pose on the hand from hand-held views of fixed table features (no board).

Each view is a `frames` capture of a read-only session; each feature is a small thing on the table that does not
move between views, given as an approximate pixel per view. The pixel is refined to the centroid of the colour
blob around it, deprojected with the wrist depth, and the camera pose in end_link plus the feature positions are
solved so that every view puts every feature at the same base-frame point. The table seen in each view's depth
(largest plane) also has to come out horizontal and at one height, which pins the camera's tilt much better than
the features do.

    uv run python lerobot/adhocs/agent_policy/calib_wrist.py <session> <views.json>

views.json: {"die": {"kind": "white", "px": {"6": [327, 216], ...}}, "red": {"kind": "red", ...}, "dot": {"kind": "dark", ...}}
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from lerobot.model.kinematics import RobotKinematics

sys.path.insert(0, str(Path(__file__).parent))
from server import ARM_DOF, END_TO_TOOL, END_TO_WRIST, URDF_NOMESH  # noqa: E402

WINDOW = 14  # half size of the search window around the given pixel
# The end of the closed fingertips in the wrist camera frame: apex of the gripper in the image at pixel (343, 417),
# and the table's depth there (0.088 m) while the fingertips rested on it (real_readonly_01, capture 4).
TIP_IN_CAMERA = np.array([(343 - 313.71) / 393.89 * 0.088, (417 - 242.82) / 393.35 * 0.088, 0.088])
TIP_IN_END = (END_TO_TOOL @ [0, 0, 0.012, 1])[:3]


def blob(image: np.ndarray, u: int, v: int, kind: str) -> tuple[float, float, np.ndarray]:
    """Centroid of the largest blob of that colour in the window, and its mask in image coordinates."""
    v0, u0 = max(0, v - WINDOW), max(0, u - WINDOW)
    patch = image[v0 : v + WINDOW, u0 : u + WINDOW].astype(int)
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    mask = {"white": (b > 110) & (g > 120), "red": (r > 150) & (g < 110) & (b < 110), "dark": r + g + b < 150}[kind]
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    full = np.zeros(image.shape[:2], bool)
    full[v0 : v + WINDOW, u0 : u + WINDOW] = labels == best
    return centroids[best][0] + u0, centroids[best][1] + v0, full


def table_plane(depth: np.ndarray, k_inv: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Largest plane of a depth image in the camera frame: unit normal toward the camera and the camera's distance to it."""
    v, u = np.mgrid[0 : depth.shape[0] : 6, 0 : depth.shape[1] : 6]
    z = depth[v, u]
    ok = (z > 0.05) & (z < 0.5)
    points = (k_inv @ np.stack([u[ok], v[ok], np.ones(ok.sum())])).T * z[ok][:, None]
    best = None
    for _ in range(300):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        inliers = np.abs((points - a) @ normal) < 0.002
        if best is None or inliers.sum() > best.sum():
            best = inliers
    centre = points[best].mean(0)
    normal = np.linalg.svd(points[best] - centre)[2][2]
    normal *= -np.sign(normal @ centre)
    return normal, float(-normal @ centre)


def main() -> None:
    session, features = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    kin = RobotKinematics(URDF_NOMESH, "end_link", [f"joint{i}" for i in range(1, ARM_DOF + 1)])
    zero = np.array([0, -3.43, 0, 0, 0, 0])
    rows = []  # (feature index, view, end pose, point in the camera frame)
    planes = []  # (view, end pose, table normal in the camera frame, camera distance to the table)
    rng = np.random.default_rng(0)
    for path in sorted((session / "frames").glob("*_calib.json")):
        calib = json.loads(path.read_text())
        normal, distance = table_plane(np.load(str(path).replace("_calib.json", "_wrist_depth.npy")), np.linalg.inv(np.array(calib["wrist"]["intrinsics"])), rng)
        if 0.1 < distance:  # closer views are mostly gripper and shadow
            planes.append((path.name[:4], np.array(calib["_meta"]["joints_deg"]) + zero, normal, distance))
    for k, (name, feature) in enumerate(features.items()):
        for view, (u, v) in feature["px"].items():
            stem = session / "frames" / f"{int(view):04d}"
            calib = json.loads(Path(f"{stem}_calib.json").read_text())
            image = cv2.cvtColor(cv2.imread(f"{stem}_wrist.png"), cv2.COLOR_BGR2RGB)
            depth = np.load(f"{stem}_wrist_depth.npy")
            cu, cv_, mask = blob(image, u, v, feature["kind"])
            z = np.median(depth[mask & (depth > 0)])
            ray = np.linalg.inv(np.array(calib["wrist"]["intrinsics"])) @ [cu, cv_, 1.0]
            rows.append((k, view, np.array(calib["_meta"]["joints_deg"]) + zero, ray * z))
            print(f"{name:5s} view {view:>2s}: given ({u}, {v}) -> blob ({cu:.1f}, {cv_:.1f}), {mask.sum()} px, depth {z:.3f} m")

    fit_joints = "--joints" in sys.argv  # also fit zero corrections of shoulder_lift, elbow_flex, wrist_flex, wrist_yaw
    extra = np.zeros(ARM_DOF)

    def fk(joints: np.ndarray) -> np.ndarray:
        return kin.forward_kinematics(joints + extra)

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        extra[1:5] = x[7:11] if fit_joints else 0
        cam = np.eye(4)
        cam[:3, :3] = Rotation.from_rotvec(x[3:6]).as_matrix()
        cam[:3, 3] = x[:3]
        return cam, x[11:].reshape(-1, 3)

    def table(cam: np.ndarray) -> np.ndarray:
        """Per view: the table normal in the base frame (x, y, z) and the table height under the camera."""
        out = []
        for _, joints, normal, distance in planes:
            pose = fk(joints) @ cam
            out.append(np.r_[pose[:3, :3] @ normal, pose[2, 3] - distance * (pose[:3, :3] @ normal)[2]])
        return np.array(out)

    def residual(x: np.ndarray) -> np.ndarray:
        cam, points = unpack(x)
        seen = table(cam)
        # 0.2 m lever on the normal: 1 mm of residual is the height error a tilt makes 20 cm from the camera
        prior = 0.001 * x[7:11] / 3  # 3 deg of correction costs as much as 1 mm
        return np.concatenate([*((fk(joints) @ cam @ np.r_[p, 1])[:3] - points[k] for k, _, joints, p in rows), 0.2 * seen[:, 0], 0.2 * seen[:, 1], seen[:, 3] - x[6], prior, 3 * ((np.linalg.inv(cam) @ np.r_[TIP_IN_END, 1])[:3] - TIP_IN_CAMERA)])

    def spread(cam: np.ndarray) -> None:
        for k, name in enumerate(features):
            pts = np.array([(fk(joints) @ cam @ np.r_[p, 1])[:3] for kk, _, joints, p in rows if kk == k])
            print(f"  {name:5s} mean {pts.mean(0).round(4).tolist()}  distance from the mean per view (mm) {(np.linalg.norm(pts - pts.mean(0), axis=1) * 1e3).round(1).tolist()}")

    def spread_table(cam: np.ndarray) -> None:
        seen = table(cam)
        tilt = np.degrees(np.arccos(np.clip(seen[:, 2], -1, 1)))
        print(f"  table per view ({' '.join(v for v, *_ in planes)}): tilt (deg) {tilt.round(1).tolist()}  height (mm) {(seen[:, 3] * 1e3).round(1).tolist()}")

    print("stored pose (MJCF):")
    spread_table(END_TO_WRIST)
    spread(END_TO_WRIST)
    start = np.r_[END_TO_WRIST[:3, 3], Rotation.from_matrix(END_TO_WRIST[:3, :3]).as_rotvec()]
    first = [np.mean([(fk(joints) @ END_TO_WRIST @ np.r_[p, 1])[:3] for kk, _, joints, p in rows if kk == k], axis=0) for k in range(len(features))]
    fit = least_squares(residual, np.r_[start, -0.02, np.zeros(4), np.concatenate(first)], loss="soft_l1", f_scale=0.003)
    cam, _ = unpack(fit.x)
    print(f"fitted pose (table height {fit.x[6] * 1e3:.1f} mm, extra joint zero lift / elbow / wrist_flex / wrist_yaw {extra[1:5].round(2).tolist()} deg):")
    spread_table(cam)
    spread(cam)
    print(f"  fingertip in the camera frame: fitted {(np.linalg.inv(cam) @ np.r_[TIP_IN_END, 1])[:3].round(4).tolist()}, seen {TIP_IN_CAMERA.round(4).tolist()}")
    shift = np.linalg.inv(END_TO_WRIST) @ cam
    print(f"change: {np.round((cam[:3, 3] - END_TO_WRIST[:3, 3]) * 1e3, 1).tolist()} mm in end_link, {np.degrees(np.linalg.norm(Rotation.from_matrix(shift[:3, :3]).as_rotvec())):.1f} deg")
    print(json.dumps({"end_to_wrist": cam.round(6).tolist(), "extra_zero_deg": extra.round(3).tolist()}))


if __name__ == "__main__":
    main()
