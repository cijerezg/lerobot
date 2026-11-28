"""What the follower's arm motors report as torque, as a function the sim can compute: per joint

    torque = gain * gravity(q) + viscous * velocity + dry * sign(velocity) + inertia * acceleration + offset

fitted on real frames with the fingertips more than FREE_Z_M above the table (no contact). gravity(q) = the twin arm's own
gravity torque at the recorded joint angles (MuJoCo qfrc_bias at rest, joint zero correction of the sim robot applied).

    PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/arm_torque/fit_arm_torque.py <dataset root> [more roots]

Prints the coefficients per joint (N*m, rad, s) and how much of the real torque they explain; writes fit.json next to this file.
"""
import glob
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

from lerobot.robots.rebot_b601_sim.rebot_b601_sim import ARM_BODIES, GRIPPER_DEG_OPEN, GRIPPER_SLIDE_OPEN, SCENES_DIR

HERE = Path(__file__).resolve().parent
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
ZERO_DEG = np.array([0.0, -3.43, 0.0, 0.0, 0.0, 0.0])  # tasks.py _TUBE_ROBOT joint_zero_offset_deg
FREE_Z_M = 0.06
EVERY = 3
FPS = 30


def arm_model():
    spec = mujoco.MjSpec.from_file(str(SCENES_DIR / "die_cup_left_p1/scene.xml"))
    return spec.compile()


def gravity(model, state_deg):
    """Gravity torque on the six arm joints (N*m, the torque that holds the arm still) and fingertip height, per frame."""
    d = mujoco.MjData(model)
    q0 = int(model.jnt_qposadr[model.joint("joint1").id])
    dofs = [int(model.jnt_dofadr[model.joint(f"joint{i}").id]) for i in range(1, 7)]
    ge = model.body("gripper_end").id
    out, tip = np.zeros((len(state_deg), 6)), np.zeros(len(state_deg))
    for i, s in enumerate(state_deg):
        d.qpos[q0:q0 + 6] = np.deg2rad(s[:6] + ZERO_DEG)
        d.qpos[q0 + 6:q0 + 8] = np.clip(s[6] / GRIPPER_DEG_OPEN, 0, 1) * GRIPPER_SLIDE_OPEN
        d.qvel[:] = 0
        mujoco.mj_forward(model, d)
        out[i], tip[i] = d.qfrc_bias[dofs], d.xpos[ge][2]
    return out, tip


def main():
    model = arm_model()
    G, V, A, T, Z = [], [], [], [], []
    for root in sys.argv[1:]:
        for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True)):
            t = pq.read_table(f, columns=["observation.state", "observation.velocity", "observation.effort", "episode_index"]).to_pandas()
            for _, ep in t.groupby("episode_index"):
                state, vel, torque = (np.stack(ep[k].to_numpy()) for k in ("observation.state", "observation.velocity", "observation.effort"))
                acc = np.gradient(np.deg2rad(vel[:, :6]), 1.0 / FPS, axis=0)
                keep = slice(None, None, EVERY)
                g, z = gravity(model, state[keep])
                G.append(g); Z.append(z); V.append(np.deg2rad(vel[keep, :6])); A.append(acc[keep]); T.append(torque[keep, :6])
    G, V, A, T, Z = (np.concatenate(x) for x in (G, V, A, T, Z))
    free = Z > FREE_Z_M
    print(f"{len(Z)} frames, {free.sum()} free (gripper_end above {FREE_Z_M} m)")
    fit = {}
    print(f"{'joint':14s} {'gain':>6s} {'viscous':>8s} {'dry':>6s} {'inertia':>8s} {'offset':>7s} | {'real std':>8s} {'left std':>8s} {'gravity only':>12s} | real median, gravity median")
    for j, name in enumerate(JOINTS):
        X = np.stack([G[:, j], V[:, j], np.tanh(V[:, j] / 0.02), A[:, j], np.ones(len(Z))], 1)
        coef = np.linalg.lstsq(X[free], T[free, j], rcond=None)[0]
        left = T[free, j] - X[free] @ coef
        only = T[free, j] - G[free, j]
        fit[name] = dict(zip(("gain", "viscous", "dry", "inertia", "offset"), coef.round(4).tolist()), left_std=round(float(left.std()), 3))
        print(f"{name:14s} {coef[0]:6.2f} {coef[1]:8.2f} {coef[2]:6.2f} {coef[3]:8.3f} {coef[4]:7.2f} | {T[free, j].std():8.2f} {left.std():8.2f} {only.std():12.2f} | {np.median(T[free, j]):6.2f} {np.median(G[free, j]):6.2f}")
    (HERE / "fit.json").write_text(json.dumps(fit, indent=1) + "\n")


if __name__ == "__main__":
    main()
