"""The reward terms of rewards.py for the real small objects roots, from the labels and the recorded torques (no object poses).

    PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/make_real_rewards.py [<dataset root> ...]

Without arguments: the three training roots of config_rl.yaml. Per root writes outputs/sim_rl/real_rewards/<root name>.parquet,
one row per frame in the columns of make_rl_dataset.py (reward.<term>, reward.contact_torque, reward.table_n, next.reward,
next.done, next.truncated) plus what the terms are made of (reward.placed, reward.dropped, reward.tip_z_m); summary.json
(counts, charged fractions, the terms per minute next to the sim round's rewards.json) and episode.png (the terms over one
episode). Only reads the roots. ``rewards.reward_columns(root)`` gives the buffer loader the columns with the weights rewards.py
has at that time (rl/tinyflux/transitions.py reads them for a root without reward columns).

    progress   PLACED on the last frame of a place: a move segment and the release / insert after it, with no drop, ejected
               or slip event inside, and not followed by a grasp of the same object that ends within REGRASP_M of where the
               release ended (the labels name the kind of object, not which one). Nothing else: no shaping.
    time       as in the sim, every frame.
    torque     the sim's formula on contact torque = recorded torque minus the free air fit of arm_torque/fit.json
               (gravity, friction, inertia).
    table      the sim's formula on table_n = the upward force at the fingertips that explains the contact torque of
               shoulder_lift / elbow_flex / wrist_flex (least squares, 0 when negative), counted where the fingertips are
               below TABLE_Z_M.
    drop       -DROP on the event frame of a drop, ejected or slip mistake (meta/mistakes.parquet, event = to_index - 1).
    done       last frame of an episode whose last segment is "return home"; any other episode is truncated there.
    released   reward.released = 1 on the last frame of a release / insert that does not count as a place (the critic's
               units end on reward.placed and reward.released, rl/tinyflux/transitions.py).
"""
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arm_torque"))
import fit_arm_torque as F  # noqa: E402

from lerobot.robots.rebot_b601_sim import rewards as RW  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import GRIPPER_DEG_OPEN, GRIPPER_SLIDE_OPEN  # noqa: E402
from lerobot.utils.constants import DONE, REWARD, TRUNCATED  # noqa: E402

OUT = RW.REAL_STORE
SIM = Path("outputs/sim_rl/round0/trajectories")
ROOTS = ("outputs/data/rebot_teleop_2026-11-25-cut-v2-annotated-v1", "outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v1-annotated-v1",
         "outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v2-annotated-v1")
FPS = RW.REAL_FPS
TABLE_Z_M = 0.01  # fingertip height (FK with the sim robot's joint zero correction) under which the real torques show the table
TABLE_JOINTS = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex
REGRASP_M = 0.04
DROP_TYPES = ("drop", "ejected", "slip")  # slip: in every note of the pass the object leaves the shut fingers and lands on the table
PLOT = (ROOTS[1], 3)  # root, episode of episode.png


def contact(model, fit, t):
    """Per frame: contact torque on the six arm joints (N*m), fingertip position (m), force of the table on the fingertips (N)."""
    state, vel, effort = (np.stack(t[k].to_numpy()) for k in ("observation.state", "observation.velocity", "observation.effort"))
    d = mujoco.MjData(model)
    approach, tip_len = RW.fingertip(model)
    q0 = int(model.jnt_qposadr[model.joint("joint1").id])
    dofs = [int(model.jnt_dofadr[model.joint(f"joint{i}").id]) for i in range(1, 7)]
    ge = model.body("gripper_end").id
    gravity, tip, lever, jac = np.zeros((len(t), 6)), np.zeros((len(t), 3)), np.zeros((len(t), 6)), np.zeros((3, model.nv))
    for i, s in enumerate(state):
        d.qpos[q0:q0 + 6] = np.deg2rad(s[:6] + F.ZERO_DEG)
        d.qpos[q0 + 6:q0 + 8] = np.clip(s[6] / GRIPPER_DEG_OPEN, 0, 1) * GRIPPER_SLIDE_OPEN
        mujoco.mj_forward(model, d)
        tip[i] = d.xpos[ge] + tip_len * (d.xmat[ge].reshape(3, 3) @ approach)
        mujoco.mj_jac(model, d, jac, None, tip[i], ge)
        gravity[i], lever[i] = d.qfrc_bias[dofs], jac[2, dofs]
    v = np.deg2rad(vel[:, :6])
    acc = np.concatenate([np.gradient(v[rows], 1.0 / FPS, axis=0) for rows in t.groupby("episode_index").indices.values()])
    gain, viscous, dry, inertia, offset = (np.array([fit[j][k] for j in F.JOINTS]) for k in ("gain", "viscous", "dry", "inertia", "offset"))
    torque = effort[:, :6] - (gain * gravity + viscous * v + dry * np.tanh(v / 0.02) + inertia * acc + offset)
    j = list(TABLE_JOINTS)
    force = -(lever[:, j] * torque[:, j]).sum(1) / (lever[:, j] ** 2).sum(1)  # the table carries the arm: torque = -lever * force
    return torque, tip, np.clip(force, 0.0, None) * (tip[:, 2] < TABLE_Z_M)


def labels(root, tip):
    """Per frame: places that count, releases that do not, drops, done, truncated; and the number of move segments."""
    n = len(tip)
    placed, released, dropped, done, truncated = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
    mistakes = pd.read_parquet(f"{root}/meta/mistakes.parquet")
    events = [to - 1 for to, kind in zip(mistakes.to_index, mistakes.mistake_type, strict=True) if any(k in kind for k in DROP_TYPES)]
    dropped[events] = 1
    moves = 0
    for segments in json.loads(Path(f"{root}/meta/subtask_windows.json").read_text())["episodes"].values():
        names = [s["subtask"] for s in segments]
        for i, name in enumerate(names):
            if not name.startswith("move "):
                continue
            moves += 1
            if i + 1 == len(names) or names[i + 1].split()[0] not in ("release", "insert"):
                continue
            item, end = re.split(" to | with | on ", name[5:])[0], segments[i + 1]["to_index"]
            grasp = next((s for s in segments[i + 2:] if s["subtask"].startswith("grasp ")), None)
            again = grasp is not None and grasp["subtask"] == f"grasp {item}" and np.linalg.norm(tip[grasp["to_index"] - 1] - tip[end - 1]) < REGRASP_M
            if not again and not any(segments[i]["from_index"] <= e < end for e in events):
                placed[end - 1] = 1
        for s in segments:
            if s["subtask"].split()[0] in ("release", "insert"):
                released[s["to_index"] - 1] = 1 - placed[s["to_index"] - 1]
        last = segments[-1]["to_index"] - 1
        done[last], truncated[last] = names[-1] == "return home", names[-1] != "return home"
    return placed, released, dropped, done, truncated, moves


def per_minute(term, frames):
    return {k: round(float(np.sum(v)) / frames * FPS * 60, 4) for k, v in term.items()}


def sim_summary():
    """The sim round's runs with the same numbers: torque and table from the logged raw quantities with the present weights."""
    rows = [row for f in sorted(SIM.glob("*/try_*/rewards.json")) for row in json.loads(f.read_text())]
    live = np.array([r["time"] < 0 for r in rows])  # the ticks before done
    term = RW.real_terms(np.zeros(len(rows)), np.zeros(len(rows)), np.array([r["contact_torque"] for r in rows]), np.array([r["table_n"] for r in rows]))
    term = {**{k: np.array([r[k] for r in rows]) for k in ("progress", "time", "drop")}, "torque": term["torque"] * live, "table": term["table"] * live}
    return dict(frames=len(rows), minutes=round(len(rows) / FPS / 60, 1), drops=int(round(-term["drop"].sum() / RW.DROP)), torque_frames=round(float((term["torque"] < 0).mean()), 4),
                table_frames=round(float((term["table"] < 0).mean()), 4), per_minute=per_minute({k: term[k] for k in RW.TERMS}, len(rows)))


def plot(t, term, tip_z):
    x = np.arange(len(t)) / FPS
    fig, axes = plt.subplots(7, 1, figsize=(16, 14), sharex=True)
    for ax, k in zip(axes, RW.TERMS, strict=False):
        ax.plot(x, term[k], color="0.2", lw=1)
        ax.set_ylabel(k)
    axes[5].plot(x, np.cumsum(sum(term.values())), color="0.2", lw=1)
    axes[5].set_ylabel("return so far")
    axes[6].plot(x, tip_z * 100, color="0.2", lw=1)
    axes[6].axhline(TABLE_Z_M * 100, color="0.6", lw=0.5)
    axes[6].set_ylabel("fingertip\nheight cm")
    axes[6].set_xlabel("s")
    for ax in axes:
        ax.grid(color="0.9", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(f"{Path(PLOT[0]).name}, episode {PLOT[1]}: reward terms per frame", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "episode.png", dpi=80)


def main():
    roots = sys.argv[1:] or ROOTS
    OUT.mkdir(parents=True, exist_ok=True)
    model, fit = F.arm_model(), json.loads((Path(F.HERE) / "fit.json").read_text())
    summary = dict(weights={k: getattr(RW, k) for k in ("PLACED", "TIME_PER_S", "TORQUE_PER_S", "TORQUE_CLIP", "TORQUE_THRESHOLD", "TABLE_PER_S", "TABLE_FORCE_N", "TABLE_CLIP", "DROP")},
                   table_z_m=TABLE_Z_M, regrasp_m=REGRASP_M, drop_types=DROP_TYPES, sim=sim_summary(), roots={})
    for root in roots:
        columns = ["index", "episode_index", "frame_index", "observation.state", "observation.velocity", "observation.effort"]
        t = pd.concat(pd.read_parquet(f, columns=columns) for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))).sort_values("index").reset_index(drop=True)
        torque, tip, table_n = contact(model, fit, t)
        placed, released, dropped, done, truncated, moves = labels(root, tip)
        term = RW.real_terms(placed, dropped, torque, table_n)
        store = t[["index", "episode_index", "frame_index"]].assign(
            **{f"reward.{k}": term[k].astype(np.float32) for k in RW.TERMS}, **{"reward.placed": placed.astype(np.int8), "reward.released": released.astype(np.int8), "reward.dropped": dropped.astype(np.int8),
            "reward.contact_torque": list(torque.astype(np.float32)), "reward.table_n": table_n.astype(np.float32), "reward.tip_z_m": tip[:, 2].astype(np.float32),
            REWARD: sum(term.values()).astype(np.float32), DONE: done, TRUNCATED: truncated})
        store.to_parquet(OUT / f"{Path(root).name}.parquet", index=False)
        free = tip[:, 2] > F.FREE_Z_M
        over = np.abs(torque) > RW.TORQUE_THRESHOLD
        summary["roots"][Path(root).name] = dict(
            frames=len(t), minutes=round(len(t) / FPS / 60, 1), episodes=int(t.episode_index.nunique()), done=int(done.sum()), truncated=int(truncated.sum()),
            moves=moves, placed=int(placed.sum()), released=int(released.sum()), drops=int(dropped.sum()), torque_frames=round(float((term["torque"] < 0).mean()), 4), table_frames=round(float((term["table"] < 0).mean()), 4),
            below_table_z=round(float((tip[:, 2] < TABLE_Z_M).mean()), 4), per_minute=per_minute(term, len(t)),
            free_air=dict(frames=round(float(free.mean()), 4), **{name: dict(zip(("p50", "p90", "p99", "p99.9"), np.percentile(np.abs(torque[free, j]), [50, 90, 99, 99.9]).round(2).tolist(), strict=True),
                                                                             threshold=RW.TORQUE_THRESHOLD[j], over=round(float(over[free, j].mean()), 4)) for j, name in enumerate(F.JOINTS)},
                          any_joint_over=round(float(over[free].any(1).mean()), 4)),
            over_all_frames={name: round(float(over[:, j].mean()), 4) for j, name in enumerate(F.JOINTS)})
        print(Path(root).name, json.dumps({k: v for k, v in summary["roots"][Path(root).name].items() if k != "free_air"}))
        if root == PLOT[0]:
            rows = (t.episode_index == PLOT[1]).to_numpy()
            plot(t[rows], {k: v[rows] for k, v in term.items()}, tip[rows, 2])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("sim", json.dumps(summary["sim"]))


if __name__ == "__main__":
    main()
