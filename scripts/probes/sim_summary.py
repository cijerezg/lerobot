"""Closed-loop sim eval: the policy runs in the MuJoCo scenes of the eval set (run_sim_eval.sh, one task per scene from
robots/rebot_b601_sim/tasks.py), and this summary turns one pass into a probe the viewers show.

    uv run python lerobot/scripts/probes/sim_summary.py [--rescore] <...>/validation/step_XXXXXXXX/sim

Writes summary.json, summary.md, rl_card.png (when RL step rewards were recorded) and index.json next to the layout folders:
- Staged ladder metrics from ``subtask_events.json`` (``reward`` = cumulative stage value, ``reward_dense`` = stage + within-stage
  progress, ``success``, ``steps_done``), kept intact for backward compatibility across checkpoints.
- Full RL Reward Card from ``StepReward`` (``robots/rebot_b601_sim/rewards.py``): dense per-step staged return
  ``ret = reach + contact + lift + move + place`` (with time, torque, table, and drop excluded), plus position & stage
  readouts (``min_d_tip_cm``, ``mean_d_tip_cm``, ``contact_s``, ``lifted_s``, ``max_lift_cm``), rolled up per layout, per tier,
  and across tiers.
- Pass ``--rescore`` to recompute ``rl_rewards_ep*.json``, ``subtask_events.json["rl"]``, and ``videos/ep*_reward.mp4`` in place
  from the saved per-tick raw geometry/contact logs without re-running MuJoCo.
"""
import argparse
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

from lerobot.probes.manifest import Metric, Panel, write_index  # noqa: E402
from lerobot.probes.sim_stats import _episode_stage_flags, pooled_mean_se, scene_sample_stats  # noqa: E402
from lerobot.rl.inference_video import write_reward_video  # noqa: E402
from lerobot.robots.rebot_b601_sim.rewards import rescore_rows, summarize_rows  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import TASKS, TIER_TIME_S, TIERS, layout_name  # noqa: E402

RL_KEYS = (
    "ret",
    "return_per_obj",
    "rate_per_s",
    "time",
    "reach",
    "bonus",
    "contact",
    "lift",
    "move",
    "place",
    "progress",
    "progress_per_obj",
    "cost",
    "cost_per_s",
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
    "mean_d_tip_cm",
    "end_d_tip_cm",
    "contact_s",
    "lifted_s",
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


def _sd_se_rl(dicts: list[dict]) -> tuple[dict | None, dict | None]:
    """Within-layout sample SD and SE across ``K >= 2`` episode RL dicts."""
    if len(dicts) < 2:
        return None, None
    sd_out, se_out = {}, {}
    for k in RL_KEYS:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        if len(vals) >= 2:
            s = float(np.std(vals, ddof=1))
            sd_out[k] = round(s, 4)
            se_out[k] = round(s / math.sqrt(len(vals)), 4)
    return (sd_out or None), (se_out or None)


def _pooled_se_rl(se_dicts: list[dict | None], n_total: int) -> dict | None:
    """Pooled standard error of the mean across ``n_total`` layouts or tiers."""
    valid = [d for d in se_dicts if d]
    if not valid or n_total <= 0:
        return None
    out = {}
    for k in RL_KEYS:
        se_val = pooled_mean_se([d.get(k) for d in valid], n_total)
        if se_val is not None:
            out[k] = se_val
    return out or None


_FAMILY_PREFIXES = (
    "screwdriver_case", "die_cup", "plug_box", "nut_peg", "tube_peg",
    "lego_hold_h", "lego_hold_v", "lego_hold_off", "lego_hold_rot", "lego_hold_top",
    "lego_2x6", "lego_2x4", "lego_2x2", "lego_special",
    "2x6", "2x4", "2x2", "special",
)


def _layout_display_meta(name: str, v: dict) -> tuple[int, str, str]:
    """Return ``(budget_s, family, display_label)`` for deterministic grouping within a tier."""
    tier = v["tier"]
    rl = v["rl"]
    task = TASKS.get(name)
    raw_budget = (task.time_s or TIER_TIME_S.get(tier)) if task else None
    if raw_budget is None or raw_budget <= 0:
        raw_budget = rl.get("seconds") or abs(rl.get("time", 0.0)) or 0.0
    budget_s = int(round(float(raw_budget)))

    clean = name
    if clean.startswith(f"{tier}_"):
        clean = clean[len(tier) + 1 :]
    for suf in ("_near", "_turned", "_half"):
        if tier.endswith(suf) and clean.endswith(suf):
            clean = clean[: -len(suf)]
            break

    for fam in _FAMILY_PREFIXES:
        if clean == fam:
            return budget_s, fam, fam
        if clean.startswith(f"{fam}_"):
            sub = clean[len(fam) + 1 :]
            return budget_s, fam, f"{fam} · {sub}"

    if tier == "choice" and "_ask_" in clean:
        pair, asked = clean.split("_ask_", 1)
        return budget_s, pair, f"{pair} · ask {asked}"

    prefix = clean.split("_", 1)[0]
    return budget_s, prefix, clean


def _style_card_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=8)
    ax.grid(axis=grid_axis, color="#e2e8f0", lw=0.7, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def _plot_rl_card(
    out_path: Path,
    tiers_rl: dict[str, dict],
    per_layout: dict[str, dict],
    rl_mean: dict | None = None,
    tiers_se: dict[str, dict] | None = None,
    rl_mean_se: dict | None = None,
) -> list[tuple[str, list[float]]]:
    """Draw the card; return ``(base layout, [x0, y0, x1, y1])`` per layout row, as image fractions from the top left."""
    bases = [(name, v) for name, v in per_layout.items() if name == v["base"] and v.get("rl")]
    if not bases:
        return []

    tier_order = [t for t in TIERS if any(v["tier"] == t for _, v in bases)]
    for _, v in bases:
        if v["tier"] not in tier_order:
            tier_order.append(v["tier"])
    if not tier_order:
        return []

    neg_palette = [
        ("reach", "#e67e22", "reach (-d)"),
    ]
    pos_palette = [
        ("contact", "#f59f00", "contact"),
        ("lift", "#2ecc71", "proper lift"),
        ("move", "#14b8a6", "move to goal"),
        ("place", "#15803d", "placed"),
    ]

    # Build grouped row geometry per tier: sort by (episode_budget_s, object_family, name)
    tier_blocks = []
    for tier in tier_order:
        raw_items = [(name, v, *_layout_display_meta(name, v)) for name, v in bases if v["tier"] == tier]
        # Only treat single-word fallback prefixes as shared families when >1 layout shares them in the same budget
        fam_counts: dict[tuple[int, str], int] = {}
        for _, _, b_s, fam, _ in raw_items:
            fam_counts[(b_s, fam)] = fam_counts.get((b_s, fam), 0) + 1
        items = [
            (
                name,
                v,
                b_s,
                fam if (fam in _FAMILY_PREFIXES or fam_counts[(b_s, fam)] > 1) else name,
                lbl,
            )
            for name, v, b_s, fam, lbl in raw_items
        ]
        items.sort(key=lambda it: (it[2], it[3], it[4], it[0]))

        ys: list[float] = []
        dividers: list[tuple[float, int]] = []
        fam_spans: list[tuple[float, float, int]] = []
        y = 0.0
        fam_idx = 0
        fam_start = 0.0
        for idx, (_, _, b_s, fam, _) in enumerate(items):
            if idx > 0:
                prev_b = items[idx - 1][2]
                prev_f = items[idx - 1][3]
                if b_s != prev_b:
                    fam_spans.append((fam_start, y, fam_idx))
                    fam_idx += 1
                    div_y = y + 0.85
                    y += 1.85
                    dividers.append((div_y, b_s))
                    fam_start = y
                elif fam != prev_f:
                    fam_spans.append((fam_start, y, fam_idx))
                    fam_idx += 1
                    y += 1.34
                    fam_start = y
                else:
                    y += 1.0
            ys.append(y)
        if items:
            fam_spans.append((fam_start, ys[-1], fam_idx))

        y_span = (ys[-1] if ys else 0.0) + 1.0
        tier_blocks.append(
            dict(
                tier=tier,
                items=items,
                ys=np.array(ys, dtype=float),
                dividers=dividers,
                fam_spans=fam_spans,
                y_span=y_span,
            )
        )

    n_tiers = len(tier_blocks)
    height_ratios = [max(2.6, blk["y_span"] + 1.0) for blk in tier_blocks]
    total_units = sum(height_ratios)
    fig_h = max(5.4, 0.30 * total_units + 2.05)
    fig = plt.figure(figsize=(18.2, fig_h), facecolor="#ffffff")
    gs = fig.add_gridspec(
        n_tiers,
        5,
        width_ratios=[0.96, 0.36, 1.88, 0.09, 1.18],
        height_ratios=height_ratios,
        wspace=0.0,
        hspace=0.28,
    )

    # Shared x-limits across the Left Tier Summary column so cross-tier bar lengths remain directly comparable
    tier_dicts = [tiers_rl[b["tier"]] for b in tier_blocks if b["tier"] in tiers_rl]
    has_multi_seed = any(len(v.get("rl_seeds") or []) >= 2 for _, v in bases)
    if tier_dicts:
        t_lows, t_highs = [0.0], [0.0]
        for b in tier_blocks:
            if b["tier"] not in tiers_rl:
                continue
            d = tiers_rl[b["tier"]]
            se_t = float(((tiers_se or {}).get(b["tier"]) or {}).get("ret") or 0.0)
            t_lows.extend([d.get("reach", 0.0), d["ret"] - se_t])
            t_highs.extend([sum(d.get(k, 0.0) for k, _, _ in pos_palette), d["ret"] + se_t])
        t_min_neg = min(t_lows)
        t_max_pos = max(t_highs)
        t_span = max(10.0, t_max_pos - t_min_neg)
        tier_xlim = (
            math.floor((t_min_neg - 0.12 * t_span) / 5.0) * 5.0,
            max(5.0, math.ceil((t_max_pos + 0.12 * t_span) / 5.0) * 5.0),
        )
    else:
        tier_xlim = (-50.0, 5.0)

    # Share Middle-column x-limits across tiers that have identical episode budgets (e.g. small_near & small_turned)
    budget_group_xlims: dict[tuple[int, ...], tuple[float, float]] = {}
    for blk in tier_blocks:
        items = blk["items"]
        b_key = tuple(sorted({it[2] for it in items}))
        b_ret = [float(it[1]["rl"]["ret"]) for it in items]
        b_seed_rets = [float(s["ret"]) for it in items for s in (it[1].get("rl_seeds") or [])]
        b_neg = [sum(float(it[1]["rl"].get(k, 0.0)) for k, _, _ in neg_palette) for it in items]
        b_pos = [sum(float(it[1]["rl"].get(k, 0.0)) for k, _, _ in pos_palette) for it in items]
        raw_left = min(*b_neg, *b_ret, *b_seed_rets, 0.0)
        raw_right = max(*b_pos, *b_ret, *b_seed_rets, 0.0)
        right_anchor = max(raw_right, 2.5)
        data_span = max(8.0, right_anchor - raw_left)
        left_pad_frac = 0.24 if has_multi_seed else 0.16
        xl = math.floor((raw_left - max(4.5 if has_multi_seed else 3.5, left_pad_frac * data_span)) / 5.0) * 5.0
        xr = max(8.0, math.ceil((right_anchor + max(2.2, 0.14 * data_span)) / 5.0) * 5.0)
        prev = budget_group_xlims.get(b_key)
        budget_group_xlims[b_key] = (min(prev[0], xl), max(prev[1], xr)) if prev else (xl, xr)

    row_axes = []
    for r_idx, blk in enumerate(tier_blocks):
        tier = blk["tier"]
        items = blk["items"]
        ys = blk["ys"]
        n_it = len(items)
        ax_tier = fig.add_subplot(gs[r_idx, 0])
        ax_scene = fig.add_subplot(gs[r_idx, 2])
        ax_tip = fig.add_subplot(gs[r_idx, 4])
        _style_card_axis(ax_tier)
        _style_card_axis(ax_scene)
        _style_card_axis(ax_tip)
        row_axes.append((ax_tier, ax_scene, ax_tip, blk))

        budgets = sorted({it[2] for it in items})
        budget_str = " / ".join(f"{b}s" for b in budgets if b > 0)
        sub_meta = f"{n_it} layout{'s' if n_it != 1 else ''}" + (f" · {budget_str} eps" if budget_str else "")

        # --- Column 0: Tier Summary Card ---
        ax_tier.set_facecolor("#f8fafc")
        for sp in ("top", "right", "left", "bottom"):
            ax_tier.spines[sp].set_visible(True)
            ax_tier.spines[sp].set_color("#dbe3ec")
        td = tiers_rl.get(tier) or _mean_rl([it[1]["rl"] for it in items]) or {}
        tse_d = (tiers_se or {}).get(tier) or {}
        t_ret = float(td.get("ret", 0.0))
        t_ret_se = tse_d.get("ret")
        t_rate = float(td.get("rate_per_s", 0.0))
        t_reach = float(td.get("reach", 0.0))
        t_bonus = float(td.get("bonus", sum(td.get(k, 0.0) for k, _, _ in pos_palette)))
        t_min_tip = float(td.get("min_d_tip_cm", 0.0))
        t_mean_tip = float(td.get("mean_d_tip_cm", t_min_tip))
        t_contact_s = float(td.get("contact_s", 0.0))
        t_lifted_s = float(td.get("lifted_s", 0.0))

        left_n = 0.0
        for key, col, _ in neg_palette:
            val = float(td.get(key, 0.0))
            ax_tier.barh([0.0], [val], left=[left_n], height=0.40, color=col, alpha=0.92, zorder=3)
            left_n += val
        left_p = 0.0
        for key, col, _ in pos_palette:
            val = float(td.get(key, 0.0))
            ax_tier.barh([0.0], [val], left=[left_p], height=0.40, color=col, alpha=0.95, zorder=3)
            left_p += val
        ax_tier.axvline(0.0, color="#334155", lw=1.0, zorder=4)
        if t_ret_se is not None and float(t_ret_se) > 0.0:
            ax_tier.errorbar(
                [t_ret],
                [0.0],
                xerr=[float(t_ret_se)],
                fmt="none",
                ecolor="#0f172a",
                elinewidth=1.4,
                capsize=3.2,
                capthick=1.2,
                zorder=5,
            )
        ax_tier.scatter(
            [t_ret],
            [0.0],
            s=52,
            facecolor="#0f172a",
            edgecolor="#ffffff",
            linewidth=1.3,
            zorder=6,
        )
        ax_tier.set_xlim(*tier_xlim)
        ax_tier.set_ylim(-1.18, 1.18)
        ax_tier.set_yticks([])

        # Clean, spine-safe typography inside axes coordinates
        ax_tier.text(
            0.04,
            0.91,
            f"{tier}",
            transform=ax_tier.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
        )
        ax_tier.text(
            0.96,
            0.90,
            sub_meta,
            transform=ax_tier.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            color="#64748b",
        )
        t_se_txt = f" ±{float(t_ret_se):.2f}" if t_ret_se is not None else ""
        ax_tier.text(
            0.04,
            0.72,
            f"ret {t_ret:+.2f}{t_se_txt}  ({t_rate:+.2f}/s)",
            transform=ax_tier.transAxes,
            ha="left",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            color="#1e293b",
        )
        ax_tier.text(
            0.04,
            0.22,
            f"reach {t_reach:+.2f} · bonus {t_bonus:+.2f}",
            transform=ax_tier.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color="#334155",
        )
        lift_meta = f" · lifted {t_lifted_s:.1f}s" if t_lifted_s > 0.0 else ""
        ax_tier.text(
            0.04,
            0.07,
            f"tip {t_min_tip:.1f} / {t_mean_tip:.1f} cm · contact {t_contact_s:.1f}s{lift_meta}",
            transform=ax_tier.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            color="#475569",
        )
        if r_idx == 0:
            ax_tier.set_title("Tier Summary (shared scale)", fontsize=10, fontweight="bold", color="#0f172a", pad=8)
        if r_idx == n_tiers - 1:
            ax_tier.set_xlabel("Episode RL units (shared across tiers)", fontsize=8.5, color="#334155")

        # Alternating subtle family bands across both Decomposition and Position panels so rows track visually
        for y0, y1, f_idx in blk["fam_spans"]:
            if f_idx % 2 == 1:
                ax_scene.axhspan(y0 - 0.44, y1 + 0.44, color="#f4f7fa", zorder=0)
                ax_tip.axhspan(y0 - 0.44, y1 + 0.44, color="#f4f7fa", zorder=0)

        # --- Column 1: Per-Layout RL Decomposition (grouped & zoomed to tier) ---
        b_labels = [it[4] for it in items]
        b_ret = np.array([float(it[1]["rl"]["ret"]) for it in items])
        neg = np.zeros(n_it)
        for key, col, _ in neg_palette:
            vals = np.array([float(it[1]["rl"].get(key, 0.0)) for it in items])
            ax_scene.barh(ys, vals, left=neg, height=0.64, color=col, alpha=0.90, zorder=2)
            neg += vals
        pos = np.zeros(n_it)
        for key, col, _ in pos_palette:
            vals = np.array([float(it[1]["rl"].get(key, 0.0)) for it in items])
            ax_scene.barh(ys, vals, left=pos, height=0.64, color=col, alpha=0.94, zorder=2)
            pos += vals

        ax_scene.axvline(0.0, color="#334155", lw=1.0, zorder=4)
        ax_scene.scatter(
            b_ret,
            ys,
            s=30,
            facecolor="#0f172a",
            edgecolor="#ffffff",
            linewidth=0.95,
            zorder=6,
        )

        x_left, x_right = budget_group_xlims[tuple(budgets)]
        ax_scene.set_xlim(x_left, x_right)
        txt_pad = 0.013 * (x_right - x_left)

        for idx in range(n_it):
            item_v = items[idx][1]
            ret_val = b_ret[idx]
            se_ret = (item_v.get("rl_se") or {}).get("ret")
            seeds = item_v.get("rl_seeds") or []
            neg_end = neg[idx]
            pos_end = pos[idx]
            seed_min = min((float(s["ret"]) for s in seeds), default=ret_val)
            seed_max = max((float(s["ret"]) for s in seeds), default=ret_val)
            if len(seeds) >= 2:
                y_off = np.linspace(-0.18, 0.18, len(seeds))
                ax_scene.scatter(
                    [float(s["ret"]) for s in seeds],
                    ys[idx] + y_off,
                    s=15,
                    facecolor="#ffffff",
                    edgecolor="#334155",
                    linewidth=0.85,
                    alpha=0.88,
                    zorder=5,
                )
            if se_ret is not None and float(se_ret) > 0.0:
                ax_scene.errorbar(
                    [ret_val],
                    [ys[idx]],
                    xerr=[float(se_ret)],
                    fmt="none",
                    ecolor="#0f172a",
                    elinewidth=1.25,
                    capsize=2.4,
                    capthick=1.0,
                    zorder=5.5,
                )
            left_tip = min(neg_end, ret_val - float(se_ret or 0.0), seed_min, 0.0)
            ret_lbl = f"{ret_val:+.2f} ±{float(se_ret):.2f}" if se_ret is not None else f"{ret_val:+.2f}"
            ax_scene.text(
                left_tip - txt_pad,
                ys[idx],
                ret_lbl,
                va="center",
                ha="right",
                fontsize=7.3 if se_ret is not None else 7.6,
                fontweight="bold",
                color="#0f172a",
                zorder=7,
            )
            if pos_end >= 0.02:
                right_tip = max(pos_end, seed_max, ret_val + float(se_ret or 0.0))
                ax_scene.text(
                    right_tip + txt_pad,
                    ys[idx],
                    f"+{pos_end:.2f}",
                    va="center",
                    ha="left",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#15803d",
                    zorder=7,
                )

        # If a tier contains multiple episode budgets (e.g. 25s vs 35s, or 15s vs 20s), mark the group boundary clearly
        if len(budgets) > 1 and items and items[0][2] > 0:
            ax_scene.text(
                x_right - txt_pad,
                ys[0] - 0.56,
                f"{items[0][2]}s eps",
                ha="right",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#64748b",
            )
        for div_y, next_b_s in blk["dividers"]:
            ax_scene.axhline(div_y, color="#cbd5e1", lw=0.85, ls="--", zorder=1)
            ax_tip.axhline(div_y, color="#cbd5e1", lw=0.85, ls="--", zorder=1)
            if next_b_s > 0:
                ax_scene.text(
                    x_right - txt_pad,
                    div_y + 0.08,
                    f"{next_b_s}s eps",
                    ha="right",
                    va="top",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#64748b",
                )

        base_pad = max(0.68, 1.30 - 0.30 * n_it)
        y_top_pad = -max(0.95, base_pad) if len(budgets) > 1 else -base_pad
        y_bot_pad = ys[-1] + base_pad
        ax_scene.set_ylim(y_bot_pad, y_top_pad)
        ax_scene.set_yticks(ys)
        ax_scene.set_yticklabels(b_labels, fontsize=8.0, color="#1e293b")
        if r_idx == 0:
            ax_scene.set_title(
                "Per-Layout RL Decomposition (grouped by eps & family, tier-scaled)",
                fontsize=10,
                fontweight="bold",
                color="#0f172a",
                pad=8,
            )
        if r_idx == n_tiers - 1:
            ax_scene.set_xlabel(
                "reach (-d)  |  stage bonuses (+)  |  ● + left label = net return",
                fontsize=8.5,
                color="#334155",
            )

        # --- Column 2: Position Tracking (Min & Mean Tip) & Proper Lift (tier-scaled) ---
        b_min_tip = np.array([float(it[1]["rl"]["min_d_tip_cm"]) for it in items])
        b_mean_tip = np.array([float(it[1]["rl"].get("mean_d_tip_cm", it[1]["rl"]["min_d_tip_cm"])) for it in items])
        b_lift = np.array([float(it[1]["rl"]["max_lift_cm"]) for it in items])
        b_lifted_s = np.array([float(it[1]["rl"].get("lifted_s", 0.0)) for it in items])
        colors_tip = ["#22c55e" if d <= 2.0 else "#f59e0b" if d <= 6.0 else "#3b82f6" for d in b_min_tip]

        ax_tip.barh(ys, b_mean_tip, height=0.62, color="#dce3ea", alpha=0.90, zorder=2)
        ax_tip.barh(ys, b_min_tip, height=0.38, color=colors_tip, alpha=0.95, zorder=3)
        ax_tip.axvline(5.0, color="#64748b", lw=0.9, ls="--", alpha=0.8, zorder=4)

        max_seed_tip = max(
            (float(s["min_d_tip_cm"]) for it in items for s in (it[1].get("rl_seeds") or [])),
            default=0.0,
        )
        max_bar_cm = float(max(np.max(b_mean_tip), np.max(b_min_tip), max_seed_tip, 5.5))
        row_needs = []
        for idx in range(n_it):
            seeds_i = items[idx][1].get("rl_seeds") or []
            s_max_tip = max((float(s["min_d_tip_cm"]) for s in seeds_i), default=0.0)
            bar_end = max(b_mean_tip[idx], b_min_tip[idx], s_max_tip)
            has_lift = b_lifted_s[idx] > 0.0 or b_lift[idx] >= 3.0 or (items[idx][1].get("lift_count") or 0) > 0
            row_needs.append(bar_end + (0.58 if has_lift else 0.25) * max_bar_cm)
        tip_xmax = max(10.0, math.ceil(max(row_needs) / 5.0) * 5.0)
        ax_tip.set_xlim(0.0, tip_xmax)
        tip_pad = 0.016 * tip_xmax

        for idx, (min_cm, mean_cm, lift_cm, l_s) in enumerate(zip(b_min_tip, b_mean_tip, b_lift, b_lifted_s, strict=True)):
            item_v = items[idx][1]
            seeds_i = item_v.get("rl_seeds") or []
            if len(seeds_i) >= 2:
                y_off = np.linspace(-0.14, 0.14, len(seeds_i))
                ax_tip.scatter(
                    [float(s["min_d_tip_cm"]) for s in seeds_i],
                    ys[idx] + y_off,
                    s=12,
                    facecolor="#ffffff",
                    edgecolor="#475569",
                    linewidth=0.75,
                    alpha=0.85,
                    zorder=4.5,
                )
            s_max_tip = max((float(s["min_d_tip_cm"]) for s in seeds_i), default=0.0)
            bar_end = max(mean_cm, min_cm, s_max_tip)
            lift_cnt = int(item_v.get("lift_count") or 0)
            n_ep = int(item_v.get("episodes") or 0)
            if l_s > 0.0 or lift_cm >= 3.0 or lift_cnt > 0:
                cnt_str = f"{lift_cnt}/{n_ep} " if n_ep >= 2 else ""
                ax_tip.text(
                    bar_end + tip_pad,
                    ys[idx],
                    f"{min_cm:.1f}/{mean_cm:.1f}  lift {cnt_str}{lift_cm:+.1f}cm ({l_s:.1f}s)",
                    va="center",
                    ha="left",
                    fontsize=7.2,
                    color="#15803d",
                    fontweight="bold",
                    zorder=5,
                )
            else:
                ax_tip.text(
                    bar_end + tip_pad,
                    ys[idx],
                    f"{min_cm:.1f} / {mean_cm:.1f}",
                    va="center",
                    ha="left",
                    fontsize=7.2,
                    color="#475569",
                    zorder=5,
                )

        ax_tip.set_ylim(y_bot_pad, y_top_pad)
        ax_tip.set_yticks(ys)
        ax_tip.set_yticklabels([""] * n_it)
        if r_idx == 0:
            ax_tip.set_title(
                "Position Tracking (Min / Mean Tip cm) & Lift",
                fontsize=10,
                fontweight="bold",
                color="#0f172a",
                pad=8,
            )
        if r_idx == n_tiers - 1:
            ax_tip.set_xlabel("Fingertip-to-object distance (cm, lower is closer)", fontsize=8.5, color="#334155")

    # Top headline + clean shared legend bar (never occluding data bars)
    mean_d = rl_mean or _mean_rl(tier_dicts)
    if mean_d:
        m_se = (rl_mean_se or {}).get("ret")
        m_se_txt = f" ± {float(m_se):.2f}" if m_se is not None else ""
        headline = (
            f"Sim RL Reward Card   —   Mean return {mean_d['ret']:+.2f}{m_se_txt} ({mean_d.get('rate_per_s', 0.0):+.2f}/s)   ·   "
            f"reach {mean_d.get('reach', 0.0):+.2f}   ·   "
            f"stage bonus {mean_d.get('bonus', 0.0):+.2f}   ·   "
            f"tip min {mean_d.get('min_d_tip_cm', 0.0):.1f} / mean {mean_d.get('mean_d_tip_cm', 0.0):.1f} cm"
        )
    else:
        headline = "Sim RL Reward Card"
    top_y = 1.0 - (0.24 / fig_h)
    legend_y = 1.0 - (0.60 / fig_h)
    grid_top = 1.0 - (1.36 / fig_h)
    bot_margin = max(0.04, 0.48 / fig_h)

    fig.text(0.5, top_y, headline, ha="center", va="top", fontsize=11.0, fontweight="bold", color="#0f172a")

    legend_handles = [
        *[mpatches.Patch(color=col, label=lbl) for _, col, lbl in neg_palette],
        *[mpatches.Patch(color=col, label=lbl) for _, col, lbl in pos_palette],
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0f172a", markeredgecolor="#ffffff", markersize=6.5, label="net RL return"),
        *(
            [Line2D([0], [0], marker="o", color="#0f172a", lw=1.1, markerfacecolor="#ffffff", markeredgecolor="#334155", markersize=4.8, label="seed returns + ±1 SE")]
            if has_multi_seed
            else []
        ),
        mpatches.Patch(color="#dce3ea", label="mean tip cm"),
        mpatches.Patch(color="#22c55e", label="min tip ≤2 cm"),
        mpatches.Patch(color="#f59e0b", label="min tip ≤6 cm"),
        mpatches.Patch(color="#3b82f6", label="min tip >6 cm"),
        Line2D([0], [0], color="#64748b", lw=1.0, ls="--", label="5 cm near"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=len(legend_handles),
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#e2e8f0",
        fontsize=7.5,
        handlelength=1.15,
        handletextpad=0.4,
        columnspacing=0.95,
    )
    fig.subplots_adjust(left=0.032, right=0.986, top=grid_top, bottom=bot_margin)
    # one clickable rectangle per layout row (label + decomposition + position columns), for the viewers
    row_rects = []
    to_fig = fig.transFigure.inverted()
    for ax_tier, ax_scene, ax_tip, blk in row_axes:
        x0 = ax_tier.get_position().x1 + 0.004
        x1 = ax_tip.get_position().x1
        for (name, *_), y in zip(blk["items"], blk["ys"], strict=True):
            top = to_fig.transform(ax_scene.transData.transform((0.0, y - 0.5)))[1]
            bottom = to_fig.transform(ax_scene.transData.transform((0.0, y + 0.5)))[1]
            row_rects.append((name, [round(float(v), 5) for v in (x0, 1.0 - top, x1, 1.0 - bottom)]))
    fig.savefig(out_path, dpi=135)
    plt.close(fig)
    return row_rects


ap = argparse.ArgumentParser()
ap.add_argument("--rescore", action="store_true", help="Recompute rl_rewards_ep*.json, subtask_events.json['rl'], and ep*_reward.mp4 in place.")
ap.add_argument("--video-jobs", type=int, default=4, help="Parallel threads when encoding ep*_reward.mp4 HUD videos.")
ap.add_argument("sim_dir", type=Path)
args = ap.parse_args()

layouts = sorted(p for p in args.sim_dir.iterdir() if p.is_dir() and layout_name(p.name) in TASKS)
rows, per_layout, video_jobs = [], {}, []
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
    ep_list = json.loads(events.read_text())
    events_modified = False
    for ep in ep_list:
        ep_idx = ep["episode"]
        rl = ep.get("rl")
        rl_rows_path = layout / f"rl_rewards_ep{ep_idx}.json"
        rl_rows = None
        if rl_rows_path.is_file():
            try:
                rl_rows = json.loads(rl_rows_path.read_text())
                needs_upgrade = bool(rl_rows) and (
                    "reach" not in rl_rows[0]
                    or "place" not in rl_rows[0]
                    or any(float(r.get("time", 0.0)) != 0.0 for r in rl_rows)
                )
                if args.rescore or needs_upgrade:
                    rl_rows = rescore_rows(rl_rows)
                    rl = summarize_rows(rl_rows)
                    if args.rescore:
                        rl_rows_path.write_text(json.dumps(rl_rows))
                        ep["rl"] = rl
                        events_modified = True
                elif rl is None or "reach" not in rl:
                    rl = summarize_rows(rl_rows)
            except (OSError, ValueError):
                rl_rows = None
        if rl_rows:
            top_mp4 = layout / "videos" / f"ep{ep_idx}_top.mp4"
            wrist_mp4 = layout / "videos" / f"ep{ep_idx}_wrist.mp4"
            reward_mp4 = layout / "videos" / f"ep{ep_idx}_reward.mp4"
            if top_mp4.is_file() and wrist_mp4.is_file() and (args.rescore or not reward_mp4.is_file()):
                title = (
                    f"{layout.name} ep{ep_idx}: return {rl['ret']:+.3f} "
                    f"(reach {rl['reach']:+.3f}, bonus {rl['bonus']:+.3f}, tip {rl['min_d_tip_cm']:.1f}cm)"
                    if rl
                    else f"{layout.name} ep{ep_idx}"
                )
                video_jobs.append((rl_rows, top_mp4, wrist_mp4, reward_mp4, 30, title))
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
    if events_modified:
        events.write_text(json.dumps(ep_list, indent=1) + "\n")
    rew_stats = scene_sample_stats([ep["reward"] for ep in done])
    stage_flags = [_episode_stage_flags(ep) for ep in done]
    per_layout[layout.name] = dict(
        tier=task.tier,
        task=task.task,
        base=base,
        episodes=len(done),
        mean_reward=round(sum(ep["reward"] for ep in done) / len(done), 3) if done else None,
        reward_sd=rew_stats["sd"],
        reward_se=rew_stats["se"],
        success_rate=round(sum(ep["success"] for ep in done) / len(done), 3) if done else None,
        contact_count=sum(1 for c, _, _ in stage_flags if c),
        lift_count=sum(1 for _, lf, _ in stage_flags if lf),
        place_count=sum(1 for _, _, pl in stage_flags if pl),
    )
    if done and all("reward_dense" in ep for ep in done):
        per_layout[layout.name]["mean_reward_dense"] = round(sum(ep["reward_dense"] for ep in done) / len(done), 3)
    rl_eps = [ep["rl"] for ep in done if ep.get("rl")]
    if rl_eps:
        per_layout[layout.name]["rl"] = _mean_rl(rl_eps)
        rl_sd_d, rl_se_d = _sd_se_rl(rl_eps)
        if rl_sd_d:
            per_layout[layout.name]["rl_sd"] = rl_sd_d
        if rl_se_d:
            per_layout[layout.name]["rl_se"] = rl_se_d
        per_layout[layout.name]["rl_seeds"] = [
            dict(ret=round(float(d["ret"]), 4), min_d_tip_cm=round(float(d["min_d_tip_cm"]), 2))
            for d in rl_eps
        ]

done = [r for r in rows if r["success"] is not None]
# placement variants roll up into their base layout: the base's row is the mean over every episode of its variants
for base in sorted({v["base"] for name, v in per_layout.items() if name != v["base"]}):
    names = [name for name, v in per_layout.items() if v["base"] == base]
    eps = [r for r in done if r["layout"] in names]
    rew_stats = scene_sample_stats([r["reward"] for r in eps])
    stage_flags = [_episode_stage_flags(r) for r in eps]
    per_layout[base] = dict(
        tier=TASKS[base].tier,
        task=TASKS[base].task,
        base=base,
        variants=names,
        episodes=len(eps),
        mean_reward=round(sum(r["reward"] for r in eps) / len(eps), 3) if eps else None,
        reward_sd=rew_stats["sd"],
        reward_se=rew_stats["se"],
        success_rate=round(sum(r["success"] for r in eps) / len(eps), 3) if eps else None,
        contact_count=sum(1 for c, _, _ in stage_flags if c),
        lift_count=sum(1 for _, lf, _ in stage_flags if lf),
        place_count=sum(1 for _, _, pl in stage_flags if pl),
    )
    if eps and all(r["reward_dense"] is not None for r in eps):
        per_layout[base]["mean_reward_dense"] = round(sum(r["reward_dense"] for r in eps) / len(eps), 3)
    rl_eps = [r["rl"] for r in eps if r.get("rl")]
    if rl_eps:
        per_layout[base]["rl"] = _mean_rl(rl_eps)
        rl_sd_d, rl_se_d = _sd_se_rl(rl_eps)
        if rl_sd_d:
            per_layout[base]["rl_sd"] = rl_sd_d
        if rl_se_d:
            per_layout[base]["rl_se"] = rl_se_d
        per_layout[base]["rl_seeds"] = [
            dict(ret=round(float(d["ret"]), 4), min_d_tip_cm=round(float(d["min_d_tip_cm"]), 2))
            for d in rl_eps
        ]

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
rl_layouts_sd = {name: v["rl_sd"] for name, v in per_layout.items() if v.get("rl_sd")}
rl_layouts_se = {name: v["rl_se"] for name, v in per_layout.items() if v.get("rl_se")}
rl_tiers, rl_tiers_se = {}, {}
for tier in tiers:
    base_vs = [v for name, v in per_layout.items() if name == v["base"] and v["tier"] == tier and v.get("rl")]
    merged = _mean_rl([v["rl"] for v in base_vs])
    if merged:
        rl_tiers[tier] = merged
        t_se = _pooled_se_rl([v.get("rl_se") for v in base_vs], len(base_vs))
        if t_se:
            rl_tiers_se[tier] = t_se
rl_mean = _mean_rl(list(rl_tiers.values()))
rl_mean_se = _pooled_se_rl([rl_tiers_se.get(t) for t in rl_tiers], len(rl_tiers)) if rl_tiers_se else None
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
    rl_payload = dict(mean=rl_mean, tiers=rl_tiers, layouts=rl_layouts)
    if rl_mean_se or rl_tiers_se or rl_layouts_se:
        rl_payload["se"] = dict(mean=rl_mean_se, tiers=rl_tiers_se, layouts=rl_layouts_se)
    if rl_layouts_sd:
        rl_payload["sd"] = dict(layouts=rl_layouts_sd)
    summary["rl"] = rl_payload
    card_rows = _plot_rl_card(
        args.sim_dir / "rl_card.png",
        rl_tiers,
        per_layout,
        rl_mean=rl_mean,
        tiers_se=rl_tiers_se,
        rl_mean_se=rl_mean_se,
    )

(args.sim_dir / "summary.json").write_text(json.dumps(summary, indent=1))

twin_line = "".join(f" / {tier} {reward[tier]}" for tier in tiers if tier not in ("easy", "hard"))
rl_se_str = f" ± {rl_mean_se['ret']:.3f}" if rl_mean_se and "ret" in rl_mean_se else ""
rl_headline = (
    f" | RL return {rl_mean['ret']:+.3f}{rl_se_str} ({rl_mean['rate_per_s']:+.3f}/s, reach {rl_mean['reach']:+.3f}, "
    f"bonus {rl_mean['bonus']:+.3f}, min tip {rl_mean['min_d_tip_cm']:.1f} cm, mean tip {rl_mean['mean_d_tip_cm']:.1f} cm)"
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
        "| tier | RL return | SE | rate/s | reach (-d) | bonus | contact | lift | move | place | min tip cm | mean tip cm | max lift cm | contact s | lifted s | drops/ep | off desk |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tier_label, d in [*((t, rl_tiers[t]) for t in tiers if t in rl_tiers), ("mean", rl_mean)]:
        se_d = (rl_mean_se if tier_label == "mean" else rl_tiers_se.get(tier_label)) or {}
        se_col = f"±{se_d['ret']:.3f}" if "ret" in se_d else "—"
        lines.append(
            f"| {tier_label} | {d['ret']:+.3f} | {se_col} | {d['rate_per_s']:+.3f} | {d['reach']:+.3f} | "
            f"{d['bonus']:+.3f} | {d['contact']:+.3f} | {d['lift']:+.3f} | {d['move']:+.3f} | {d['place']:+.3f} | "
            f"{d['min_d_tip_cm']:.1f} | {d['mean_d_tip_cm']:.1f} | {d['max_lift_cm']:+.1f} | "
            f"{d['contact_s']:.1f} | {d['lifted_s']:.1f} | {d['drops']:.2f} | {d['off_desk']:.2f} |"
        )
    lines.append("")

rl_layout_hdr = " RL ret | SE (SD) | lift | rate/s | reach (-d) | bonus | min tip cm | mean tip cm |" if has_rl else ""
rl_layout_sep = "---|---|---|---|---|---|---|---|" if has_rl else ""
lines += [
    "| layout | tier | episodes | mean reward | success rate |" + (" mean dense |" if reward_dense else "") + rl_layout_hdr,
    "|---|---|---|---|---|" + ("---|" if reward_dense else "") + rl_layout_sep,
]
for name, v in per_layout.items():
    d = v.get("rl")
    se_d = v.get("rl_se") or {}
    sd_d = v.get("rl_sd") or {}
    se_sd_col = f"±{se_d['ret']:.3f} ({sd_d['ret']:.2f})" if "ret" in se_d and "ret" in sd_d else "—"
    lift_col = f"{v.get('lift_count', 0)}/{v['episodes']}" if v.get("episodes") else "—"
    rl_cols = (
        f" {d['ret']:+.3f} | {se_sd_col} | {lift_col} | {d['rate_per_s']:+.3f} | {d['reach']:+.3f} | {d['bonus']:+.3f} | "
        f"{d['min_d_tip_cm']:.1f} | {d['mean_d_tip_cm']:.1f} |"
        if has_rl and d
        else (" None | None | None | None | None | None | None | None |" if has_rl else "")
    )
    lines.append(
        f"| {name} | {v['tier']} | {v['episodes']} | {v['mean_reward']} | {v['success_rate']} |"
        + (f" {v.get('mean_reward_dense')} |" if reward_dense else "")
        + rl_cols
    )

rl_ep_hdr = " RL ret | reach | contact | lift | move | place | min tip cm | mean tip cm |" if has_rl else ""
rl_ep_sep = "---|---|---|---|---|---|---|---|" if has_rl else ""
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
        f" {d['ret']:+.3f} | {d['reach']:+.3f} | {d['contact']:+.3f} | "
        f"{d['lift']:+.3f} | {d['move']:+.3f} | {d['place']:+.3f} | {d['min_d_tip_cm']:.1f} | {d['mean_d_tip_cm']:.1f} |"
        if has_rl and d
        else (" None | None | None | None | None | None | None | None |" if has_rl else "")
    )
    lines.append(
        f"| {r['layout']} | {r['episode']} | {r['reward']} | {r['stage']} | {r['success']} | {r['steps_done']} | "
        f"{r.get('furthest_step')} | {r.get('note') or r['last_event']} |"
        + (f" {r.get('reward_dense')} | {r.get('carried_time_s')} | {r.get('drop_distance_m')} |" if reward_dense else "")
        + rl_ep_cols
    )
(args.sim_dir / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

def _safe_write_reward_video(job: tuple) -> None:
    r_rows, t_mp4, w_mp4, rw_mp4, fps_v, ttl = job
    try:
        write_reward_video(r_rows, t_mp4, w_mp4, rw_mp4, fps_v, title=ttl)
    except Exception as exc:
        print(f"[sim_summary] skipped corrupt/incomplete video {rw_mp4}: {exc}", file=sys.stderr)


if video_jobs:
    if len(video_jobs) == 1 or args.video_jobs <= 1:
        for j in video_jobs:
            _safe_write_reward_video(j)
    else:
        with ThreadPoolExecutor(max_workers=args.video_jobs) as pool:
            list(pool.map(_safe_write_reward_video, video_jobs))

panels = []
if has_rl and (args.sim_dir / "rl_card.png").is_file():
    panels.append(
        Panel(
            file="rl_card.png",
            caption="RL Reward Card: tier & grouped scene breakdown (reach(-d) vs stage bonuses, inline returns, position tracking & lift)",
            how="Grouped one row-band per tier and within each tier by episode time budget & object family. "
            "Left: tier summary cards on a shared scale. Middle: per-layout decomposition on each tier's scale (time excluded), "
            "net return labels on the left, and stage bonus totals on the right. Right: tier-scaled min & mean fingertip-to-object distance (cm) and proper lift.",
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
            "Top | wrist with live staged RL reward terms (reach, contact, lift, move, place), fingertip distance / fingers / lift / goal distance, "
            "event timeline strip (cyan = near <=5cm, yellow = contact, green = proper lift, gold = placed), and scrolling return (white) / reach (cyan) / stage bonus (green) curves."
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
            note="Episode sum of reach + contact + lift + move + place (StepReward, rewards.py; time excluded), averaged over base layouts per tier then across tiers.",
        ),
        Metric(
            "rl.mean.bonus",
            "RL stage bonuses, mean of tiers",
            good="high",
            fmt=3,
            primary=True,
            trend=True,
            note="Episode sum of contact + lift + move + place (>= 0).",
        ),
        Metric(
            "rl.mean.reach",
            "RL reach (-d), mean of tiers",
            good="high",
            fmt=3,
            primary=True,
            trend=True,
            note="Episode sum of - (d_tip / 0.40 m) / s while approaching (<= 0; closer to 0 means closer to the object).",
        ),
        Metric(
            "rl.mean.peak_potential",
            "RL peak stage score, mean of tiers",
            good="high",
            fmt=3,
            primary=True,
            trend=True,
            note="Highest instantaneous stage score reached during the episode (0..0.10 reach, 0.25 contact, 0.60 proper lift, 1.00 at goal, 2.00 placed).",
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
        Metric("rl.mean.rate_per_s", "RL reward rate (/s), mean of tiers", good="high", fmt=3),
        Metric("rl.mean.contact", "RL contact bonus, mean of tiers", good="high", fmt=3, note="+0.15/s with both fingers touching."),
        Metric("rl.mean.lift", "RL proper-lift bonus, mean of tiers", good="high", fmt=3, note="+0.35/s when held by fingers and completely off the table."),
        Metric("rl.mean.move", "RL move-to-goal bonus, mean of tiers", good="high", fmt=3, note="+0.40/s * (1 - d_goal / d_goal0) while properly lifted."),
        Metric("rl.mean.place", "RL placement bonus, mean of tiers", good="high", fmt=3, note="+2.0 once settled inside target place."),
        Metric("rl.mean.progress", "RL reach + stage bonus, mean of tiers", good="high", fmt=3),
        Metric("rl.mean.progress_per_obj", "RL progress per object, mean of tiers", good="high", fmt=3),
        Metric("rl.mean.cost", "RL reach cost (-d), mean of tiers", good="high", fmt=3),
        Metric("rl.mean.cost_per_s", "RL reach rate (/s), mean of tiers", good="high", fmt=3),
        Metric("rl.mean.time", "RL time term (0, excluded), mean of tiers", fmt=3),
        Metric("rl.mean.mean_d_tip_cm", "Mean fingertip-to-object distance (cm)", good="low", fmt=1),
        Metric("rl.mean.end_d_tip_cm", "Final fingertip-to-object distance (cm)", good="low", fmt=1),
        Metric("rl.mean.contact_s", "Finger contact duration (s)", good="high", fmt=2),
        Metric("rl.mean.lifted_s", "Proper off-table lift duration (s)", good="high", fmt=2),
        Metric("rl.mean.potential0", "RL start stage score", fmt=3),
        Metric("rl.mean.end_potential", "RL end stage score", good="high", fmt=3),
        Metric("rl.mean.placed_fraction", "Objects placed fraction", good="high", fmt=3),
        Metric("rl.mean.max_lift_cm", "Peak object lift (cm)", good="high", fmt=1),
        Metric("rl.mean.min_d_goal_cm", "Closest object-to-goal distance (cm)", good="low", fmt=1),
        Metric("rl.mean.table_contact_s", "Table contact duration (s, >1 N, unpenalized)", fmt=2),
        Metric("rl.mean.max_table_n", "Peak table force (N, unpenalized)", fmt=1),
        Metric("rl.mean.max_torque_x_threshold", "Peak contact torque (x threshold, unpenalized)", fmt=2),
        Metric("rl.mean.drops", "Drops per episode (unpenalized)", good="low", fmt=2),
        Metric("rl.mean.off_desk", "Off-desk episode fraction", good="low", fmt=3),
        Metric("rl.mean.seconds", "Episode duration (s)", fmt=1),
    ]
    if rl_mean_se and "ret" in rl_mean_se:
        metrics.append(
            Metric(
                "rl.se.mean.ret",
                "RL return SE (within-scene seed noise)",
                good="low",
                fmt=3,
                note="Pooled standard error of rl.mean.ret from within-scene rollout variance across K seeds.",
            )
        )
    for tier in rl_tiers:
        metrics += [
            Metric(f"rl.tiers.{tier}.ret", f"RL return, {tier} tier", good="high", fmt=3, trend=True),
            *(
                [Metric(f"rl.se.tiers.{tier}.ret", f"RL return SE, {tier} tier", good="low", fmt=3)]
                if tier in rl_tiers_se and "ret" in rl_tiers_se[tier]
                else []
            ),
            Metric(f"rl.tiers.{tier}.rate_per_s", f"RL rate (/s), {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.time", f"RL time term (0, excluded), {tier} tier", fmt=3),
            Metric(f"rl.tiers.{tier}.reach", f"RL reach (-d), {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.bonus", f"RL stage bonus, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.contact", f"RL contact bonus, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.lift", f"RL lift bonus, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.move", f"RL move bonus, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.place", f"RL place bonus, {tier} tier", good="high", fmt=3),
            Metric(f"rl.tiers.{tier}.min_d_tip_cm", f"Min fingertip distance (cm), {tier} tier", good="low", fmt=1),
            Metric(f"rl.tiers.{tier}.mean_d_tip_cm", f"Mean fingertip distance (cm), {tier} tier", good="low", fmt=1),
            Metric(f"rl.tiers.{tier}.max_lift_cm", f"Peak lift (cm), {tier} tier", good="high", fmt=1),
            Metric(f"rl.tiers.{tier}.lifted_s", f"Proper lift duration (s), {tier} tier", good="high", fmt=2),
        ]
    for name, v in per_layout.items():
        if name in rl_layouts:
            metrics += [
                Metric(f"rl.layouts.{name}.ret", f"RL return, {name} ({v['tier']})", good="high", fmt=3, note=v["task"]),
                *(
                    [
                        Metric(f"rl.se.layouts.{name}.ret", f"RL return SE, {name} ({v['tier']})", good="low", fmt=3),
                        Metric(f"rl.sd.layouts.{name}.ret", f"RL return SD, {name} ({v['tier']})", good="low", fmt=3),
                    ]
                    if name in rl_layouts_se and "ret" in rl_layouts_se[name]
                    else []
                ),
                Metric(f"rl.layouts.{name}.reach", f"RL reach (-d), {name} ({v['tier']})", good="high", fmt=3),
                Metric(f"rl.layouts.{name}.bonus", f"RL stage bonus, {name} ({v['tier']})", good="high", fmt=3),
                Metric(f"rl.layouts.{name}.min_d_tip_cm", f"Min fingertip distance (cm), {name} ({v['tier']})", good="low", fmt=1),
                Metric(f"rl.layouts.{name}.mean_d_tip_cm", f"Mean fingertip distance (cm), {name} ({v['tier']})", good="low", fmt=1),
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
            "note": "reward = reach (-d/0.40/s) + contact (+0.15/s) + lift (+0.35/s) + move (+0.40/s) + place (+2.0); time, torque, table, and drop excluded",
            "keys": [
                "rl.mean.ret",
                *(["rl.se.mean.ret"] if rl_mean_se and "ret" in rl_mean_se else []),
                "rl.mean.rate_per_s",
                "rl.mean.reach",
                "rl.mean.bonus",
                "rl.mean.contact",
                "rl.mean.lift",
                "rl.mean.move",
                "rl.mean.place",
            ],
        },
        {
            "title": "Physical & Geometry Readouts (mean of tiers)",
            "note": "Position tracking (min/mean/end fingertip distance), stage durations, and unpenalized contact diagnostics",
            "keys": [
                "rl.mean.min_d_tip_cm",
                "rl.mean.mean_d_tip_cm",
                "rl.mean.end_d_tip_cm",
                "rl.mean.contact_s",
                "rl.mean.lifted_s",
                "rl.mean.max_lift_cm",
                "rl.mean.min_d_goal_cm",
                "rl.mean.placed_fraction",
                "rl.mean.peak_potential",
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
                    *([f"rl.se.tiers.{tier}.ret"] if tier in rl_tiers_se and "ret" in rl_tiers_se[tier] else []),
                    f"rl.tiers.{tier}.rate_per_s",
                    f"rl.tiers.{tier}.reach",
                    f"rl.tiers.{tier}.bonus",
                    f"rl.tiers.{tier}.contact",
                    f"rl.tiers.{tier}.lift",
                    f"rl.tiers.{tier}.move",
                    f"rl.tiers.{tier}.place",
                    f"rl.tiers.{tier}.min_d_tip_cm",
                    f"rl.tiers.{tier}.mean_d_tip_cm",
                    f"rl.tiers.{tier}.max_lift_cm",
                    f"rl.tiers.{tier}.lifted_s",
                ],
            }
            for tier in rl_tiers
        ],
    ]
    # clicking a layout row of the card opens that layout's first recorded episode (reward video when there is one)
    hotspots = []
    for name, rect in card_rows:
        dirs = sorted((p for p in layouts if layout_name(p.name) == name), key=lambda p: (p.name != name, p.name))
        videos = [
            v
            for d in dirs
            for view in ("reward", "top")
            for v in sorted(d.glob(f"videos/ep*_{view}.mp4"), key=lambda v: int(re.match(r"ep(\d+)_", v.name)[1]))
        ]
        if videos:
            hotspots.append(dict(rect=rect, label=name, file=videos[0].relative_to(args.sim_dir).as_posix()))
    extra = {"viewer": {"metric_groups": metric_groups, "hotspots": {"rl_card.png": hotspots}}}

write_index(
    str(args.sim_dir),
    sys.modules[__name__],
    title="Sim eval",
    group="Actions",
    claim="How closely does the policy track object positions (-d) and advance through contact, proper off-table lift, carry, and placement?",
    metrics=metrics,
    panels=panels,
    summary=summary,
    extra=extra,
)
