"""Table points of one wrist capture in the base frame: python table_plane.py <session> <capture> u0 v0 u1 v1 (pixel box on bare table)."""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
s, n = sys.argv[1], int(sys.argv[2]); u0, v0, u1, v1 = map(int, sys.argv[3:7])
c = json.load(open(f"{s}/frames/{n:04d}_calib.json"))["wrist"]; d = np.load(f"{s}/frames/{n:04d}_wrist_depth.npy")
q = c["pose"]["rotation"]; R = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix(); t = np.array(list(c["pose"]["position"].values()))
v, u = np.mgrid[v0:v1:4, u0:u1:4]; z = d[v, u]; ok = z > 0
P = t + (np.linalg.inv(np.array(c["intrinsics"])) @ np.stack([u[ok], v[ok], np.ones(ok.sum())])).T * z[ok][:, None] @ R.T
A = np.c_[P[:, :2], np.ones(len(P))]; coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
print(f"n {len(P)}  x {P[:,0].min():.3f}..{P[:,0].max():.3f}  y {P[:,1].min():.3f}..{P[:,1].max():.3f}")
print(f"z median {np.median(P[:,2])*1e3:.1f} mm, 5-95% {np.percentile(P[:,2],5)*1e3:.1f}..{np.percentile(P[:,2],95)*1e3:.1f}; plane tilt x {np.degrees(np.arctan(coef[0])):.2f} deg, y {np.degrees(np.arctan(coef[1])):.2f} deg, residual {np.std(P[:,2]-A@coef)*1e3:.1f} mm")
