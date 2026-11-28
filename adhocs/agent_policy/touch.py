"""Lowest point of the arm model (link hulls) and the fingertip for the joints of one capture: python touch.py <session> <capture>."""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
from lerobot.robots.rebot_b601_follower.kinematics import RebotKinematics
s, n = sys.argv[1], int(sys.argv[2])
m = json.load(open(f"{s}/frames/{n:04d}_calib.json"))["_meta"]
q = np.array(m["joints_deg"]) + [0, -3.43, 0, 0, 0, 0]
h, link = RebotKinematics().min_height(q[None])
r = m["ee_pose"]["rotation"]; R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix(); p = np.array(list(m["ee_pose"]["position"].values()))
print(f"joints {np.round(m['joints_deg'],1).tolist()}  grasp point {p.round(4).tolist()}  tool axis {R[:,2].round(3).tolist()}")
print(f"lowest hull point z {h[0]*1e3:.1f} mm ({link[0]}); grasp point + 12 mm along the tool axis: z {(p+0.012*R[:,2])[2]*1e3:.1f} mm")
