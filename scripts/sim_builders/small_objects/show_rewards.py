"""Scripted small objects runs, clean and with one thing going wrong, with the step reward (robots/rebot_b601_sim/rewards.py) burned in.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/show_rewards.py [case ...]

Per case (CASES; all without arguments) writes into renders/rewards/: <case>.mp4 (top | wrist, the five terms and the return so
far, what the terms read from the state, the three sums as curves; timeline: red = torque or table cost, yellow = drop,
green = an object placed), <case>.json (one row per control tick: terms + raw quantities). With every case run: summary.png
(the terms over time per case) and summary.json (the sums). The sim robot is the small objects one (base_flex of tasks.py).
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_small_layouts as B  # noqa: E402
import verify_small_objects as V  # noqa: E402

from lerobot.annotation.review import render_review_videos as R  # noqa: E402
from lerobot.robots.rebot_b601_sim import rewards as RW  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import task_for  # noqa: E402

OUT = HERE / "renders" / "rewards"
CASES = {  # name: (layout, what goes wrong, verify_small_objects.run knobs)
    "clean_die": ("die_cup_left_p1", "clean: die into the cup", {}),
    "clean_nut": ("nut_peg_left_p1", "clean: nut onto the pin", {}),
    "clean_three_plugs": ("plug_box_three_p1", "clean: three plugs into the box", {}),
    "missed_grasp": ("die_cup_right_p1", "the fingers close 12 mm beside the die", dict(grasp_miss_mm=12.0)),
    "let_go": ("screwdriver_case_across_p1", "the fingers open halfway along the carry", dict(let_go=True)),
    "pressed_into_table": ("plug_box_red_p1", "the grasp is commanded 10 mm too low", dict(grasp_z_mm=-10.0)),
    "beside_the_pin": ("nut_peg_left_p1", "the nut is lowered 3 mm beside the pin", dict(miss_mm=3.0)),
}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
WHITE, GREY, GREEN, RED, YELLOW, CYAN = (255, 255, 255), (170, 170, 170), (80, 230, 80), (255, 80, 80), (255, 220, 80), (80, 220, 255)  # RGB (the Writer takes RGB)
COLORS = dict(progress="tab:green", time="tab:gray", torque="tab:red", table="tab:orange", drop="tab:purple")


def rollout(name):
    layout, _, knobs = CASES[name]
    bodies = [b for b in B.LAYOUTS[layout] if b != "note"]
    made = {}

    def poll(m, d):
        made["reward"] = RW.StepReward(m, d)
        return made["reward"].step

    raw = OUT / f"_{name}_raw.mp4"
    V.run(V.V1.SCENES / layout, B.moves(bodies), poll=poll, video=raw, robot=dict(base_flex=dict(task_for(layout).robot)["base_flex"]), **knobs)
    return made["reward"].rows, raw


def worst_torque(row):
    """(how many thresholds the worst arm joint's contact torque is at, that joint)."""
    ratio = np.abs(row["contact_torque"]) / RW.TORQUE_THRESHOLD
    return float(ratio.max()), JOINTS[int(ratio.argmax())]


def curves(w, sums, i, h=130):
    """Return so far (white), progress (green) and the costs (red) over the run, cursor at tick i."""
    img = np.full((h, w, 3), 20, np.uint8)
    series = ((sums["reward"], WHITE), (sums["progress"], GREEN), (sums["cost"], RED))
    lo, hi = min(s.min() for s, _ in series), max(s.max() for s, _ in series)
    lo, hi = lo - 0.05 * (hi - lo) - 1e-6, hi + 0.05 * (hi - lo) + 1e-6
    y_of = lambda v: int((h - 1) * (1 - (v - lo) / (hi - lo)))  # noqa: E731
    n = len(sums["reward"])
    xs = np.arange(n) * (w - 1) / max(n - 1, 1)
    img[y_of(0.0), :] = (70, 70, 70)
    for s, color in series:
        cv2.polylines(img, [np.stack([xs, [y_of(v) for v in s]], 1).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    x = int(xs[i])
    img[:, max(x - 1, 0):x + 2] = (255, 255, 255)
    R.put(img, f"{hi:+.2f}   white = return so far, green = progress, red = costs", 14, GREY, 0.4)
    R.put(img, f"{lo:+.2f}", h - 5, GREY, 0.4)
    return img


def clip(name, rows, raw, title=None, out=None):
    title, out = title or f"{name}: {CASES[name][1]}", out or OUT / f"{name}.mp4"
    n = len(rows)
    sums = {k: np.cumsum([r[k] for r in rows]) for k in (*RW.TERMS, "reward")}
    sums["cost"] = sums["time"] + sums["torque"] + sums["table"] + sums["drop"]
    segs = []
    for i, r in enumerate(rows):
        color = (230, 200, 40) if r["drop"] else (220, 50, 50) if r["torque"] or r["table"] else (60, 200, 60) if r["progress"] > 0.5 * RW.PLACED else None
        if color is not None:
            segs.append((i / n, (i + 1) / n, color))
    R.MAX_LINES = 5
    writer = R.Writer(out, V.V1.FPS)
    for i, (r, frame) in enumerate(zip(rows, R.video_frames(raw), strict=True)):
        objects = r["objects"]
        placed = sum(o["placed"] for o in objects.values())
        obj, o = min(objects.items(), key=lambda kv: (kv[1]["placed"], kv[1]["d_tip_m"]))
        ratio, joint = worst_torque(r)
        last_s = sums["reward"][i] - (sums["reward"][i - 30] if i >= 30 else 0.0)
        cost_now = bool(r["torque"] or r["table"] or r["drop"])
        lines = [
            (title, CYAN),
            (f"t {r['t']:5.2f} s   return so far {sums['reward'][i]:+.3f}   last second {last_s:+.3f}" + ("   DONE" if r["done"] else ""), WHITE),
            ("   ".join(f"{k} {round(sums[k][i], 3) + 0.0:+.3f}" for k in RW.TERMS), RED if cost_now else GREEN),
            (f"{obj}: tip {o['d_tip_m'] * 100:.1f} cm   fingers {o['fingers']}   lift {o['lift_m'] * 100:+.1f} cm   to its place {o['d_goal_m'] * 100:.1f} cm   placed {placed} / {len(objects)}", YELLOW),
            (f"table {r['table_n']:.0f} N   contact torque {ratio:.1f} x threshold ({joint})   touching: {', '.join(r['arm_touch']) or '-'}", RED if cost_now else GREY),
        ]
        img = R.compose([frame[:, : frame.shape[1] // 2], frame[:, frame.shape[1] // 2 :]], lines, (segs, i / n))
        writer.write(np.concatenate([img, curves(img.shape[1], sums, i)], axis=0))
    writer.close()
    raw.unlink()


def summary(runs):
    fig, axes = plt.subplots(len(runs), 3, figsize=(18, 2.6 * len(runs)), squeeze=False)
    table = {}
    for (name, rows), ax in zip(runs.items(), axes, strict=True):
        t = np.array([r["t"] for r in rows])
        for k in RW.TERMS:
            ax[0].plot(t, np.cumsum([r[k] for r in rows]), color=COLORS[k], lw=1.2, label=k)
        ax[0].plot(t, np.cumsum([r["reward"] for r in rows]), color="k", lw=1.8, label="return")
        ax[0].set_ylabel(name, fontsize=9)
        ax[1].plot(t, [r["potential"] for r in rows], color="tab:green", lw=1.2)
        ax[2].plot(t, [r["table_n"] / RW.TABLE_FORCE_N for r in rows], color="tab:orange", lw=1.0, label=f"table force / {RW.TABLE_FORCE_N:.0f} N")
        ax[2].plot(t, [worst_torque(r)[0] for r in rows], color="tab:red", lw=1.0, label="contact torque / threshold (worst joint)")
        ax[2].axhline(1.0, color="gray", lw=0.5)
        done = next((r["t"] for r in rows if r["done"]), None)
        for a in ax:
            a.grid(alpha=0.3)
            if done is not None:
                a.axvline(done, color="k", lw=0.6, ls=":")
        table[name] = dict(layout=CASES[name][0], what=CASES[name][1], seconds=round(float(t[-1]), 2), done_s=None if done is None else round(done, 2), success=rows[-1]["success"],
                           **{k: round(sum(r[k] for r in rows), 3) for k in RW.TERMS}, ret=round(sum(r["reward"] for r in rows), 3),
                           max_table_n=round(max(r["table_n"] for r in rows), 1), max_torque_x_threshold=round(max(worst_torque(r)[0] for r in rows), 2))
    for a, title in zip(axes[0], ("sum of each term so far, and the return", "potential", "what the two contact costs read"), strict=True):
        a.set_title(title, fontsize=10)
    axes[0][0].legend(fontsize=7, ncol=3)
    axes[0][2].legend(fontsize=7)
    for a in axes[-1]:
        a.set_xlabel("s")
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=80)
    (OUT / "summary.json").write_text(json.dumps(table, indent=1))
    for name, row in table.items():
        print(name, row)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(CASES)
    runs = {}
    for name in names:
        rows, raw = rollout(name)
        (OUT / f"{name}.json").write_text(json.dumps(rows))
        clip(name, rows, raw)
        runs[name] = rows
    if names == list(CASES):
        summary(runs)


if __name__ == "__main__":
    main()
