"""Closed-loop sim eval: the policy runs in the MuJoCo scenes of the eval set (run_sim_eval.sh, one task per scene from
robots/rebot_b601_sim/tasks.py), and this summary turns one pass into a probe the viewers show.

    python lerobot/scripts/probes/sim_summary.py <...>/validation/step_XXXXXXXX/sim

Writes summary.json, summary.md, rl_card.png (when RL step rewards were recorded) and index.json next to the layout folders:
- Staged ladder metrics from ``subtask_events.json`` (``reward`` = cumulative stage value, ``reward_dense`` = stage + within-stage
  progress, ``success``, ``steps_done``), kept intact for backward compatibility across checkpoints.
- Full RL Reward Card from ``StepReward`` (``robots/rebot_b601_sim/rewards.py``): net ``ret = progress + time + torque + table + drop``,
  per-object normalized return, potential change ``progress`` ($\\Delta\\Phi$), ``peak_potential`` ($\\max_t \\Phi_t$), individual penalty
  terms (``time``, ``torque``, ``table``, ``drop``), and physical readouts (``min_d_tip_cm``, ``max_lift_cm``, ``max_table_n``,
  ``table_contact_s``, ``max_torque_x_threshold``, ``drops``, ``off_desk``), rolled up per layout, per tier, and across tiers.
- Per-episode camera and live-HUD videos from ``<layout>/videos/ep<N>_<view>.mp4`` (``reward`` = ``top | wrist`` with live RL terms,
  physical readouts, event timeline, and scrolling return/progress/cost curves; plus ``top``, ``wrist``, ``wrist_depth``).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lerobot.probes.manifest import Metric, Panel, write_index  # noqa: E402
from lerobot.rl.inference_video import write_reward_video  # noqa: E402
from lerobot.robots.rebot_b601_sim.rewards import summarize_rows  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import TASKS, TIERS, layout_name  # noqa: E402

RL_KEYS = (
    "ret",
    "return_per_obj",
    "progress",
    "progress_per_obj",
    "cost",
    "cost_per_s",
    "time",
    "torque",
    "table",
    "drop",
    "potential0",
    "end_potential",
    "peak_potential",
    "placed_fraction",
    "drops",
    "off_desk",
    "seconds",
    "min_d_tip_cm",
    "max_lift_cm",
    "min_d_goal_cm",
    "max_table_n",
    "table_contact_s",
    "max_torque_x_threshold",
)


def _mean_rl(dicts: list[dict]) -> dict | None:
    if not dicts:
        return None
    out = {}
    for k in RL_KEYS:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), 4)
    return out or None


def _plot_rl_card(out_path: Path, tiers_rl: dict[str, dict], per_layout: dict[str, dict]) -> bool:
    bases = [(name, v) for name, v in per_layout.items() if name == v["base"] and v.get("rl")]
    if not bases:
        return False
    bases.sort(key=lambda kv: (TIERS.index(kv[1]["tier"]) if kv[1]["tier"] in TIERS else 99, kv[0]))
    tier_names = [t for t in TIERS if t in tiers_rl]

    n_b = len(bases)
    fig_h = max(5.4, 0.30 * n_b + 1.8)
    fig, (ax_tier, ax_scene, ax_tip) = plt.subplots(
        1, 3, figsize=(16.0, fig_h), gridspec_kw={"width_ratios": [1.05, 1.55, 1.15]}
    )
    term_Palette = [
        ("time", "#7f8c8d", "time"),
        ("table", "#e67e22", "table force"),
        ("torque", "#e74c3c", "joint torque"),
        ("drop", "#9b59b6", "drop"),
    ]

    # Panel 1: Tier decomposition
    if tier_names:
        yt = np.arange(len(tier_names))
        prog = np.array([tiers_rl[t]["progress"] for t in tier_names])
        peak = np.array([tiers_rl[t]["peak_potential"] for t in tier_names])
        ret = np.array([tiers_rl[t]["ret"] for t in tier_names])
        ax_tier.barh(yt, prog, height=0.55, color="#2ecc71", alpha=0.88, label="progress (dPhi)")
        left_neg = np.zeros(len(tier_names))
        for key, col, lbl in term_Palette:
            vals = np.array([tiers_rl[t].get(key, 0.0) for t in tier_names])
            ax_tier.barh(yt, vals, left=left_neg, height=0.55, color=col, alpha=0.88, label=lbl)
            left_neg += vals
        ax_tier.scatter(ret, yt, color="#111111", zorder=5, s=36, label="net RL return")
        ax_tier.scatter(peak, yt, color="#00acc1", marker="D", zorder=5, s=28, label="peak potential")
        for idx, t in enumerate(tier_names):
            ax_tier.text(
                ret[idx],
                yt[idx] - 0.33,
                f"ret {ret[idx]:+.2f}",
                fontsize=8,
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax_tier.axvline(0.0, color="#444444", lw=0.9)
        ax_tier.set_yticks(yt)
        ax_tier.set_yticklabels(tier_names, fontsize=9)
        ax_tier.invert_yaxis()
        ax_tier.set_xlabel("Episode RL units")
        ax_tier.set_title("RL Return Breakdown by Tier", fontsize=10, fontweight="bold")
        ax_tier.grid(axis="x", alpha=0.25)
        ax_tier.legend(fontsize=7.5, loc="best")

    # Panel 2: Per-base-layout progress vs stacked costs + net return
    ys = np.arange(n_b)
    b_labels = [f"{name} ({v['tier']})" if v["tier"] not in name else name for name, v in bases]
    b_prog = np.array([v["rl"]["progress"] for _, v in bases])
    b_ret = np.array([v["rl"]["ret"] for _, v in bases])
    ax_scene.barh(ys, b_prog, height=0.66, color="#2ecc71", alpha=0.88)
    neg = np.zeros(n_b)
    for key, col, _ in term_Palette:
        vals = np.array([v["rl"].get(key, 0.0) for _, v in bases])
        ax_scene.barh(ys, vals, left=neg, height=0.66, color=col, alpha=0.88)
        neg += vals
    ax_scene.scatter(b_ret, ys, color="#111111", zorder=5, s=20)
    ax_scene.axvline(0.0, color="#444444", lw=0.9)
    ax_scene.set_yticks(ys)
    ax_scene.set_yticklabels(b_labels, fontsize=7.5)
    ax_scene.invert_yaxis()
    ax_scene.set_xlabel("progress (+) / stacked costs (-) / dot = net return")
    ax_scene.set_title("Per-Layout RL Decomposition", fontsize=10, fontweight="bold")
    ax_scene.grid(axis="x", alpha=0.25)

    # Panel 3: Closest fingertip distance (cm) & max lift (cm)
    b_tip = np.array([v["rl"]["min_d_tip_cm"] for _, v in bases])
    b_lift = np.array([v["rl"]["max_lift_cm"] for _, v in bases])
    colors_tip = ["#2ecc71" if d <= 2.0 else "#f39c12" if d <= 6.0 else "#5dade2" for d in b_tip]
    ax_tip.barh(ys, b_tip, height=0.62, color=colors_tip, alpha=0.85)
    ax_tip.axvline(5.0, color="#888888", lw=0.8, ls="--", label="5 cm near")
    for idx, (d_cm, lift_cm) in enumerate(zip(b_tip, b_lift, strict=True)):
        if lift_cm >= 0.5:
            ax_tip.text(d_cm + 0.4, ys[idx], f"lift {lift_cm:+.1f}cm", va="center", fontsize=7, color="#1b7943")
    ax_tip.set_yticks(ys)
    ax_tip.set_yticklabels([""] * n_b)
    ax_tip.invert_yaxis()
    ax_tip.set_xlabel("Min fingertip-to-object distance (cm, lower is closer)")
    ax_tip.set_title("Closest Reach & Peak Lift", fontsize=10, fontweight="bold")
    ax_tip.grid(axis="x", alpha=0.25)
    ax_tip.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


ap = argparse.ArgumentParser()
ap.add_argument("sim_dir", type=Path)
args = ap.parse_args()

layouts = sorted(p for p in args.sim_dir.iterdir() if p.is_dir() and layout_name(p.name) in TASKS)
rows, per_layout = [], {}
for layout in layouts:
    base = layout_name(layout.name)
    task = TASKS[base]
    events = layout / "subtask_events.json"
    if not events.exists():
        rows.append(
            dict(
                layout=layout.name,
                base=base,
                tier=task.tier,
                episode=None,
                success=None,
                reward=None,
                stage=None,
                steps_done=None,
                last_event=None,
                note="no subtask_events.json (run failed)",
            )
        )
        continue
    done = []
    for ep in json.loads(events.read_text()):
        ep_idx = ep["episode"]
        rl = ep.get("rl")
        rl_rows_path = layout / f"rl_rewards_ep{ep_idx}.json"
        rl_rows = None
        if rl_rows_path.is_file():
            try:
                rl_rows = json.loads(rl_rows_path.read_text())
                if rl is None:
                    rl = summarize_rows(rl_rows)
            except (OSError, ValueError):
                rl_rows = None
        if rl_rows:
            top_mp4 = layout / "videos" / f"ep{ep_idx}_top.mp4"
            wrist_mp4 = layout / "videos" / f"ep{ep_idx}_wrist.mp4"
            reward_mp4 = layout / "videos" / f"ep{ep_idx}_reward.mp4"
            if top_mp4.is_file() and wrist_mp4.is_file() and not reward_mp4.is_file():
                title = (
                    f"{layout.name} ep{ep_idx}: return {rl['ret']:+.3f} "
                    f"(prog {rl['progress']:+.3f}, cost {rl['cost']:+.3f})"
                    if rl
                    else f"{layout.name} ep{ep_idx}"
                )
                write_reward_video(rl_rows, top_mp4, wrist_mp4, reward_mp4, 30, title=title)
        furthest = max([e["cursor"] for e in ep["events"]], default=0)
        rows.append(
            dict(
                layout=layout.name,
                base=base,
                tier=task.tier,
                episode=ep_idx,
                success=ep["success"],
                reward=ep["reward"],
                stage=ep["stage"],
                steps_done=furthest,
                furthest_step=task.eval_subtasks[furthest - 1] if 0 < furthest <= len(task.eval_subtasks) else None,
                last_event=ep["events"][-1]["why"] if ep["events"] else None,
                t_end=ep["events"][-1]["t"] if ep["events"] else None,
                reward_dense=ep.get("reward_dense"),
                carried_time_s=ep.get("carried_time_s"),
                drop_distance_m=(ep.get("drop") or {}).get("distance_to_basket_m"),
                rl=rl,
            )
        )
        if "reward_dense" in ep:  # twin_tasks dense record, one json per episode next to subtask_events.json
            dense = {k: ep[k] for k in ep if k not in ("events",)}
            (layout / f"dense_ep{ep_idx}.json").write_text(json.dumps(dense, indent=1) + "\n")
        done.append(dict(ep, rl=rl))
    per_layout[layout.name] = dict(
        tier=task.tier,
        task=task.task,
        base=base,
        episodes=len(done),
        mean_reward=round(sum(ep["reward"] for ep in done) / len(done), 3) if done else None,
        success_rate=round(sum(ep["success"] for ep in done) / len(done), 3) if done else None,
    )
    if done and all("reward_dense" in ep for ep in done):
        per_layout[layout.name]["mean_reward_dense"] = round(sum(ep["reward_dense"] for ep in done) / len(done), 3)
    rl_eps = [ep["rl"] for ep in done if ep.get("rl")]
    if rl_eps:
        per_layout[layout.name]["rl"] = _mean_rl(rl_eps)

done = [r for r in rows if r["success"] is not None]
# placement variants roll up into their base layout: the base's row is the mean over every episode of its variants
for base in sorted({v["base"] for name, v in per_layout.items() if name != v["base"]}):
    names = [name for name, v in per_layout.items() if v["base"] == base]
    eps = [r for r in done if r["layout"] in names]
    per_layout[base] = dict(
        tier=TASKS[base].tier,
        task=TASKS[base].task,
        base=base,
        variants=names,
        episodes=len(eps),
        mean_reward=round(sum(r["reward"] for r in eps) / len(eps), 3) if eps else None,
        success_rate=round(sum(r["success"] for r in eps) / len(eps), 3) if eps else None,
    )
    if eps and all(r["reward_dense"] is not None for r in eps):
        per_layout[base]["mean_reward_dense"] = round(sum(r["reward_dense"] for r in eps) / len(eps), 3)
    rl_eps = [r["rl"] for r in eps if r.get("rl")]
    if rl_eps:
        per_layout[base]["rl"] = _mean_rl(rl_eps)

per_layout = dict(sorted(per_layout.items(), key=lambda kv: (kv[1]["base"], kv[0] != kv[1]["base"], kv[0])))
# tiers: easy / hard always reported; the twin / small tiers only when one of their layouts was run (old summaries unchanged)
tiers = [tier for tier in TIERS if tier in ("easy", "hard") or any(v["tier"] == tier for v in per_layout.values())]
tier_means = {
    tier: [v["mean_reward"] for name, v in per_layout.items() if name == v["base"] and v["tier"] == tier and v["mean_reward"] is not None]
    for tier in tiers
}
reward = {name: v["mean_reward"] for name, v in per_layout.items()}
reward.update({tier: round(sum(m) / len(m), 3) if m else None for tier, m in tier_means.items()})
tiers_present = [reward[tier] for tier in tiers if reward[tier] is not None]
reward["mean"] = round(sum(tiers_present) / len(tiers_present), 3) if tiers_present else None

reward_dense = {name: v["mean_reward_dense"] for name, v in per_layout.items() if "mean_reward_dense" in v}
dense_tiers = {
    tier: [v["mean_reward_dense"] for name, v in per_layout.items() if name == v["base"] and v["tier"] == tier and "mean_reward_dense" in v]
    for tier in tiers
}
reward_dense.update({tier: round(sum(m) / len(m), 3) for tier, m in dense_tiers.items() if m})

# RL card roll-ups: base layouts -> tiers -> overall mean of tiers
rl_layouts = {name: v["rl"] for name, v in per_layout.items() if v.get("rl")}
rl_tiers = {}
for tier in tiers:
    tier_rl_list = [v["rl"] for name, v in per_layout.items() if name == v["base"] and v["tier"] == tier and v.get("rl")]
    merged = _mean_rl(tier_rl_list)
    if merged:
        rl_tiers[tier] = merged
rl_mean = _mean_rl(list(rl_tiers.values()))
has_rl = rl_mean is not None

summary = dict(
    episodes=len(done),
    successes=sum(r["success"] for r in done),
    success_rate=round(sum(r["success"] for r in done) / len(done), 3) if done else None,
    reward=reward,
    layouts=per_layout,
    rows=rows,
)
if reward_dense:
    summary["reward_dense"] = reward_dense
if has_rl:
    summary["rl"] = dict(mean=rl_mean, tiers=rl_tiers, layouts=rl_layouts)
    _plot_rl_card(args.sim_dir / "rl_card.png", rl_tiers, per_layout)

(args.sim_dir / "summary.json").write_text(json.dumps(summary, indent=1))

twin_line = "".join(f" / {tier} {reward[tier]}" for tier in tiers if tier not in ("easy", "hard"))
rl_headline = (
    f" | RL return {rl_mean['ret']:+.3f} (progress {rl_mean['progress']:+.3f}, cost {rl_mean['cost']:+.3f}, min tip {rl_mean['min_d_tip_cm']:.1f} cm)"
    if has_rl
    else ""
)
lines = [
    f"# sim: reward easy {reward['easy']} / hard {reward['hard']}{twin_line} / mean {reward['mean']}; {summary['successes']}/{summary['episodes']} episodes succeeded{rl_headline}",
    "",
]
if has_rl:
    lines += [
        "## RL Reward Card (by tier)",
        "",
        "| tier | RL return | ret/obj | progress (dPhi) | peak pot | cost | time | torque | table | drop | min tip cm | max lift cm | table s | max N | max trq x | drops/ep | off desk |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tier_label, d in [*( (t, rl_tiers[t]) for t in tiers if t in rl_tiers ), ("mean", rl_mean)]:
        lines.append(
            f"| {tier_label} | {d['ret']:+.3f} | {d['return_per_obj']:+.3f} | {d['progress']:+.3f} | {d['peak_potential']:.3f} | "
            f"{d['cost']:+.3f} | {d['time']:+.3f} | {d['torque']:+.3f} | {d['table']:+.3f} | {d['drop']:+.3f} | "
            f"{d['min_d_tip_cm']:.1f} | {d['max_lift_cm']:+.1f} | {d['table_contact_s']:.1f} | {d['max_table_n']:.1f} | "
            f"{d['max_torque_x_threshold']:.2f} | {d['drops']:.2f} | {d['off_desk']:.2f} |"
        )
    lines.append("")

rl_layout_hdr = " RL ret | RL prog | RL cost | min tip cm |" if has_rl else ""
rl_layout_sep = "---|---|---|---|" if has_rl else ""
lines += [
    "| layout | tier | episodes | mean reward | success rate |" + (" mean dense |" if reward_dense else "") + rl_layout_hdr,
    "|---|---|---|---|---|" + ("---|" if reward_dense else "") + rl_layout_sep,
]
for name, v in per_layout.items():
    d = v.get("rl")
    rl_cols = (
        f" {d['ret']:+.3f} | {d['progress']:+.3f} | {d['cost']:+.3f} | {d['min_d_tip_cm']:.1f} |"
        if has_rl and d
        else (" None | None | None | None |" if has_rl else "")
    )
    lines.append(
        f"| {name} | {v['tier']} | {v['episodes']} | {v['mean_reward']} | {v['success_rate']} |"
        + (f" {v.get('mean_reward_dense')} |" if reward_dense else "")
        + rl_cols
    )

rl_ep_hdr = " RL ret | prog | peak pot | time | trq | tbl | drp | tip cm | tbl N |" if has_rl else ""
rl_ep_sep = "---|---|---|---|---|---|---|---|---|" if has_rl else ""
lines += [
    "",
    "| layout | episode | reward | stage | success | steps done | furthest step | last event |"
    + (" dense | carried s | drop m |" if reward_dense else "")
    + rl_ep_hdr,
    "|---|---|---|---|---|---|---|---|" + ("---|---|---|" if reward_dense else "") + rl_ep_sep,
]
for r in rows:
    d = r.get("rl")
    rl_ep_cols = (
        f" {d['ret']:+.3f} | {d['progress']:+.3f} | {d['peak_potential']:.3f} | {d['time']:+.3f} | "
        f"{d['torque']:+.3f} | {d['table']:+.3f} | {d['drop']:+.3f} | {d['min_d_tip_cm']:.1f} | {d['max_table_n']:.0f} |"
        if has_rl and d
        else (" None | None | None | None | None | None | None | None | None |" if has_rl else "")
    )
    lines.append(
        f"| {r['layout']} | {r['episode']} | {r['reward']} | {r['stage']} | {r['success']} | {r['steps_done']} | "
        f"{r.get('furthest_step')} | {r.get('note') or r['last_event']} |"
        + (f" {r.get('reward_dense')} | {r.get('carried_time_s')} | {r.get('drop_distance_m')} |" if reward_dense else "")
        + rl_ep_cols
    )
(args.sim_dir / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

panels = []
if has_rl and (args.sim_dir / "rl_card.png").is_file():
    panels.append(
        Panel(
            file="rl_card.png",
            caption="RL Reward Card: tier & scene breakdown (progress vs time/table/torque/drop costs, closest reach & lift)",
            how="Left: tier means (+progress in green, stacked negative costs to the left, black dot = net RL return, cyan diamond = peak potential). "
            "Middle: every base layout on the same scale. Right: closest fingertip-to-object distance (cm, lower is closer) and peak lift.",
            primary=True,
        )
    )
view_order = {"reward": 0, "top": 1, "wrist": 2, "wrist_depth": 3}
for layout in layouts:
    for video in sorted(
        layout.glob("videos/ep*_*.mp4"),
        key=lambda p: (
            int(re.match(r"ep(\d+)_", p.name)[1]),
            view_order.get(re.match(r"ep\d+_(.+)\.mp4", p.name)[1], 99),
            p.name,
        ),
    ):
        episode, view = re.match(r"ep(\d+)_(.+)\.mp4", video.name).groups()
        how = (
            "Top | wrist with live RL reward terms, fingertip distance / fingers / lift / goal distance, table force & joint contact torque, "
            "event timeline strip (green = placed, yellow = drop, red = contact cost), and scrolling return (white) / progress (green) / cost (red) curves."
            if view == "reward"
            else "The sim's rendered view at the env fps, one file per episode; depth is TURBO over the valid pixels' 2-98 percentile, invalid black."
        )
        has_reward_vid = (layout / "videos" / f"ep{episode}_reward.mp4").is_file()
        is_primary = episode == "0" and (view == "reward" if has_reward_vid else view == "top")
        panels.append(
            Panel(
                file=video.relative_to(args.sim_dir).as_posix(),
                caption=f"{layout.name} episode {episode}: {view}",
                how=how,
                primary=is_primary and len([p for p in panels if p.primary]) < 3,
            )
        )

metrics = []
if has_rl:
    metrics += [
        Metric(
            "rl.mean.ret",
            "RL return, mean of tiers",
            good="high",
            fmt=3,
            primary=True,
            trend=True,
            note="Episode sum of progress + time + torque + table + drop (StepReward, rewards.py), averaged over base layouts per tier then across tiers.",
        ),
        Metric(
            "rl.mean.progress",
            "RL progress (dPhi), mean of tiers",
            good="high",
            fmt=3,
            primary=True,
            trend=True,
            note="State-potential change Phi_end - Phi_0: fingertip reach + finger contact + lift + carry + placement. Isolates task progress from penalties.",
        ),
        Metric(
            "rl.mean.peak_potential",
            "RL peak potential, mean of tiers",
            good="high",
            fmt=3,
            primary=True,
            trend=True,
            note="Highest state potential max_t Phi_t reached during the episode (even if the arm later drifted back).",
        ),
        Metric(
            "rl.mean.cost",
            "RL total cost, mean of tiers",
            good="high",
            fmt=3,
            primary=True,
            trend=True,
            note="Sum of signed penalties (time + torque + table + drop <= 0); closer to 0 means gentler, faster, fewer drops.",
        ),
        Metric(
            "rl.mean.min_d_tip_cm",
            "Closest fingertip-to-object distance (cm)",
            good="low",
            fmt=1,
            primary=True,
            trend=True,
            note="Minimum distance (cm) from true fingertip mesh to nearest unplaced target object over the episode.",
        ),
    ]

metrics += [
    Metric("reward.mean", "Staged reward, mean of tiers", good="high", fmt=3, primary=True, trend=True),
    Metric("reward.easy", "Staged reward, easy tier", good="high", fmt=3, trend=False),
    Metric("reward.hard", "Staged reward, hard tier", good="high", fmt=3, trend=False),
    Metric("success_rate", "Success rate", good="high", fmt=3, primary=not has_rl, trend=True),
    Metric("successes", "Episodes succeeded", good="high", fmt=0),
    Metric("episodes", "Episodes run", fmt=0),
]

if has_rl:
    metrics += [
        Metric("rl.mean.return_per_obj", "RL return per object, mean of tiers", good="high", fmt=3),
        Metric("rl.mean.progress_per_obj", "RL progress per object, mean of tiers", good="high", fmt=3),
        Metric("rl.mean.cost_per_s", "RL cost per second, mean of tiers", good="high", fmt=3),
        Metric("rl.mean.time", "RL time term, mean of tiers", good="high", fmt=3, note="-0.02/s while objects remain unplaced."),
        Metric("rl.mean.torque", "RL joint contact-torque term, mean of tiers", good="high", fmt=3, note="-0.25/s above joint qfrc_constraint thresholds."),
        Metric("rl.mean.table", "RL table-force term, mean of tiers", good="high", fmt=3, note="-0.5/s per 20 N of arm/finger force on the desk."),
        Metric("rl.mean.drop", "RL drop term, mean of tiers", good="high", fmt=3, note="-0.5 each time a lifted object is dropped outside its place."),
        Metric("rl.mean.potential0", "RL start potential (Phi_0)", fmt=3),
        Metric("rl.mean.end_potential", "RL end potential (Phi_end)", good="high", fmt=3),
        Metric("rl.mean.placed_fraction", "Objects placed fraction", good="high", fmt=3),
        Metric("rl.mean.max_lift_cm", "Peak object lift (cm)", good="high", fmt=1),
        Metric("rl.mean.min_d_goal_cm", "Closest object-to-goal distance (cm)", good="low", fmt=1),
        Metric("rl.mean.table_contact_s", "Table contact duration (s, >1 N)", good="low", fmt=2),
        Metric("rl.mean.max_table_n", "Peak table force (N)", good="low", fmt=1),
        Metric("rl.mean.max_torque_x_threshold", "Peak contact torque (x threshold)", good="low", fmt=2),
        Metric("rl.mean.drops", "Drops per episode", good="low", fmt=2),
        Metric("rl.mean.off_desk", "Off-desk episode fraction", good="low", fmt=3),
        Metric("rl.mean.seconds", "Episode duration (s)", fmt=1),
    ]
    for tier in rl_tiers:
        metrics += [
            Metric(f"rl.tiers.{tier}.ret", f"RL return, {tier} tier", good="high", fmt=3, trend=True),
            Metric(f"rl.tiers.{tier}.return_per_obj", f"RL return/obj, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.progress", f"RL progress (dPhi), {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.peak_potential", f"RL peak potential, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.cost", f"RL cost, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.time", f"RL time term, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.torque", f"RL torque term, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.table", f"RL table term, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.drop", f"RL drop term, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.min_d_tip_cm", f"Min fingertip distance (cm), {tier} tier", good="low", fmt=1),
            Metric(f"rl.tiers.{tier}.max_lift_cm", f"Peak lift (cm), {tier} tier", good="high", fmt=1),
            Metric(f"rl.tiers.{tier}.max_table_n", f"Peak table force (N), {tier} tier", good="low", fmt=1),
        ]
    for name, v in per_layout.items():
        if name in rl_layouts:
            metrics += [
                Metric(f"rl.layouts.{name}.ret", f"RL return, {name} ({v['tier']})", good="high", fmt=3, note=v["task"]),
                Metric(f"rl.layouts.{name}.progress", f"RL progress, {name} ({v['tier']})", good="high", fmt=3),
                Metric(f"rl.layouts.{name}.cost", f"RL cost, {name} ({v['tier']})", good="high", fmt=3),
                Metric(f"rl.layouts.{name}.min_d_tip_cm", f"Min fingertip distance (cm), {name} ({v['tier']})", good="low", fmt=1),
            ]

metrics += [Metric(f"reward.{tier}", f"Staged reward, {tier} tier", good="high", fmt=3, trend=True) for tier in tiers if tier not in ("easy", "hard")]
metrics += [
    Metric(
        f"reward.{name}",
        f"Staged reward, {name} ({v['tier']})",
        good="high",
        fmt=3,
        note=f"{v['task']}; mean over the placement variants {', '.join(v['variants'])}" if "variants" in v else v["task"],
    )
    for name, v in per_layout.items()
]
metrics += [
    Metric(
        f"reward_dense.{key}",
        f"Dense staged reward, {key}",
        good="high",
        fmt=3,
        trend=key in tiers,
        note="stage value + within-stage progress, running max over the episode (twin_tasks.py)",
    )
    for key in reward_dense
]

extra = None
if has_rl:
    metric_groups = [
        {
            "title": "RL Reward Terms (mean of tiers)",
            "note": "reward = progress + time + torque + table + drop (signed; closer to 0 on costs is gentler/faster)",
            "keys": [
                "rl.mean.ret",
                "rl.mean.return_per_obj",
                "rl.mean.progress",
                "rl.mean.time",
                "rl.mean.torque",
                "rl.mean.table",
                "rl.mean.drop",
                "rl.mean.cost",
                "rl.mean.cost_per_s",
            ],
        },
        {
            "title": "Physical & Geometry Readouts (mean of tiers)",
            "note": "Unweighted state quantities behind the RL potential and contact penalties",
            "keys": [
                "rl.mean.potential0",
                "rl.mean.end_potential",
                "rl.mean.peak_potential",
                "rl.mean.min_d_tip_cm",
                "rl.mean.max_lift_cm",
                "rl.mean.min_d_goal_cm",
                "rl.mean.placed_fraction",
                "rl.mean.table_contact_s",
                "rl.mean.max_table_n",
                "rl.mean.max_torque_x_threshold",
                "rl.mean.drops",
                "rl.mean.off_desk",
            ],
        },
        *[
            {
                "title": f"Tier: {tier}",
                "keys": [
                    f"rl.tiers.{tier}.ret",
                    f"rl.tiers.{tier}.return_per_obj",
                    f"rl.tiers.{tier}.progress",
                    f"rl.tiers.{tier}.peak_potential",
                    f"rl.tiers.{tier}.cost",
                    f"rl.tiers.{tier}.time",
                    f"rl.tiers.{tier}.torque",
                    f"rl.tiers.{tier}.table",
                    f"rl.tiers.{tier}.drop",
                    f"rl.tiers.{tier}.min_d_tip_cm",
                    f"rl.tiers.{tier}.max_lift_cm",
                    f"rl.tiers.{tier}.max_table_n",
                ],
            }
            for tier in rl_tiers
        ],
    ]
    extra = {"viewer": {"metric_groups": metric_groups}}

write_index(
    str(args.sim_dir),
    sys.modules[__name__],
    title="Sim eval",
    group="Actions",
    claim="How far does the policy get on the sim tasks—and at what time, table, torque, and drop cost—when it closes the loop?",
    metrics=metrics,
    panels=panels,
    summary=summary,
    extra=extra,
)
