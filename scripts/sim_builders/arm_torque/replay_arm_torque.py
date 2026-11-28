"""Replay the recorded commands of a real episode in the sim robot and compare the arm torques the sim reports with the recorded ones.

    PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/arm_torque/replay_arm_torque.py <dataset root> [episode=0] [frames=3000] [base_flex]

The sim robot is the small objects one (tasks.py: joint zero correction, 10 N finger cap) with the follower's slew ([50] * 6 + [180]
deg/s), on the die_cup_left_p1 desk. Prints per joint, for frames with the real fingertips free (above FREE_Z_M) and low (below
LOW_Z_M, where the fingers touch the table): median and spread of both torques and of their difference. Writes
renders/replay_ep<episode>.png (both torques over time).
"""
import glob
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_arm_torque as F  # noqa: E402

from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import RebotB601SimRobotConfig  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import RebotB601Sim  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import task_for  # noqa: E402

SCENE = "die_cup_left_p1"
LOW_Z_M = 0.03


def main():
    root, episode, frames = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    flex = dict(base_flex=float(sys.argv[4])) if len(sys.argv) > 4 else {}
    for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True)):
        t = pq.read_table(f).to_pandas()
        t = t[t["episode_index"] == episode]
        if len(t):
            break
    action, state, real = (np.stack(t[k].to_numpy())[:frames] for k in ("action", "observation.state", "observation.effort"))
    robot = RebotB601Sim(RebotB601SimRobotConfig(scene=SCENE, cameras={}, pos_vel_velocity=[50.0] * 6 + [180.0], **{**dict(task_for(SCENE).robot), **flex}))
    robot.connect()
    step = lambda a: robot.send_action({f"{m}.pos": float(v) for m, v in zip(robot.motor_names, a, strict=True)})
    for _ in range(150):  # from the park pose to the episode's first command
        step(action[0])
    sim, sim_state = np.zeros((len(action), 6)), np.zeros((len(action), 7))
    for i, a in enumerate(action):
        step(a)
        obs = robot.get_observation()
        sim[i] = [obs[f"{m}.torque"] for m in robot.motor_names[:6]]
        sim_state[i] = [obs[f"{m}.pos"] for m in robot.motor_names]
    robot.disconnect()
    _, z = F.gravity(F.arm_model(), state)
    print(f"episode {episode}, {len(action)} frames; joint error sim - real (deg), median abs per joint: {np.median(np.abs(sim_state - state), 0).round(2).tolist()}")
    for label, mask in (("free", z > F.FREE_Z_M), ("low", z < LOW_Z_M)):
        print(f"{label}: {mask.sum()} frames")
        print(f"  {'joint':14s} {'real median':>11s} {'sim median':>10s} {'real std':>8s} {'sim std':>8s} {'diff std':>8s} {'corr':>5s}")
        for j, name in enumerate(F.JOINTS):
            r, s = real[mask, j], sim[mask, j]
            print(f"  {name:14s} {np.median(r):11.2f} {np.median(s):10.2f} {r.std():8.2f} {s.std():8.2f} {(s - r).std():8.2f} {np.corrcoef(r, s)[0, 1]:5.2f}")
    fig, axes = plt.subplots(7, 1, figsize=(16, 16), sharex=True)
    x = np.arange(len(action)) / 30.0
    for j, name in enumerate(F.JOINTS):
        axes[j].plot(x, real[:, j], label="real", lw=0.8); axes[j].plot(x, sim[:, j], label="sim", lw=0.8); axes[j].set_ylabel(f"{name}\nN*m")
    axes[0].legend(loc="upper right")
    axes[6].plot(x, z * 100, color="k", lw=0.8); axes[6].axhline(LOW_Z_M * 100, color="gray", lw=0.5); axes[6].set_ylabel("gripper_end\nheight cm"); axes[6].set_xlabel("s")
    out = HERE / "renders"; out.mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(out / f"replay_ep{episode}{'_flex' + sys.argv[4] if flex else ''}.png", dpi=70)


if __name__ == "__main__":
    main()
