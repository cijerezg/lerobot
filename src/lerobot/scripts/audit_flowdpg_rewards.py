#!/usr/bin/env python
"""Phase 1A CPU audit: verify chained Lego episodes, negative stage-graded vs uniform rewards,
Bellman time-consistency, and held-out mistake / quality_high return separation.

Runs purely on CPU (0 bytes GPU memory).

Usage:
    uv run python -m lerobot.scripts.audit_flowdpg_rewards \
        --config config_rl.yaml \
        --out outputs/analysis/flowdpg_step1_audit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lerobot.rl.flowdpg.episodes import RootTransitions, compute_root_transitions

STAGE_NAMES = {
    0: "approach/repos",
    1: "grasp",
    2: "move/adj(hold)",
    3: "release",
    4: "adj(rel)/push",
}


def _collect_roots_from_yaml(config_path: Path) -> tuple[list[tuple[str, Path]], Path | None, float, float]:
    raw = yaml.safe_load(config_path.read_text())
    src_list = raw["dataset"]["sources"] if "dataset" in raw and "sources" in raw["dataset"] else raw["sources"]
    sources = [(str(s["name"]), Path(s["root"])) for s in src_list]
    val_path = Path(raw["val_dataset_path"]) if raw.get("val_dataset_path") else None
    v_fail = float(raw.get("v_fail", -1.00))
    v_wrong = float(raw.get("v_wrong", -0.65))
    return sources, val_path, v_fail, v_wrong


def _summarize_transitions(transitions_list: list[tuple[str, RootTransitions]]) -> dict:
    all_g = []
    clean_g, mistake_g, wrong_sub_g = [], [], []
    high_q_g, std_q_g = [], []
    stage_g: dict[int, list[float]] = {k: [] for k in STAGE_NAMES}
    ep_counts = {
        "clean_success": 0,
        "recovery_success": 0,
        "wrong_subtask_failure": 0,
        "give_up_failure": 0,
        "truncated": 0,
    }
    bellman_max_err = 0.0
    total_valid = 0
    total_terminal = 0
    total_frames = 0

    per_root = {}
    for name, tr in transitions_list:
        total_frames += tr.num_frames
        valid = tr.valid_anchor
        total_valid += int(valid.sum())
        total_terminal += int((valid & tr.is_terminal).sum())

        # Bellman consistency check on all valid non-truncated anchors:
        # G_t == R_t + bootstrap_t * G_{next_t} + terminal_value_t
        fin = valid & np.isfinite(tr.return_to_go)
        if fin.any():
            g_cur = tr.return_to_go[fin]
            next_g = np.where(tr.bootstrap[fin] > 0.0, tr.return_to_go[tr.next_index[fin]], 0.0)
            bellman_rhs = tr.chunk_return[fin] + tr.bootstrap[fin] * next_g + tr.terminal_value[fin]
            err = float(np.max(np.abs(g_cur - bellman_rhs)))
            bellman_max_err = max(bellman_max_err, err)

            all_g.append(g_cur)
            m_mask = tr.annot_mistake[fin]
            if (~m_mask).any():
                clean_g.append(g_cur[~m_mask])
            if m_mask.any():
                mistake_g.append(g_cur[m_mask])

            # Held-out quality check on clean frames (excluding approach which isn't graded for high quality)
            graded = (~m_mask) & (tr.stage_code[fin] >= 1)
            q_mask = tr.annot_quality_high[fin]
            if (graded & q_mask).any():
                high_q_g.append(g_cur[graded & q_mask])
            if (graded & (~q_mask)).any():
                std_q_g.append(g_cur[graded & (~q_mask)])

            for sc in STAGE_NAMES:
                sc_mask = tr.stage_code[fin] == sc
                if sc_mask.any():
                    stage_g[sc].append(g_cur[sc_mask])

        root_cats = {
            "clean_success": 0,
            "recovery_success": 0,
            "wrong_subtask_failure": 0,
            "give_up_failure": 0,
            "truncated": 0,
        }
        wrong_ep_ids = {ep.chained_index for ep in tr.episodes if ep.wrong_subtask}
        if fin.any() and wrong_ep_ids:
            w_mask = np.isin(tr.episode_id[fin], list(wrong_ep_ids))
            if w_mask.any():
                wrong_sub_g.append(tr.return_to_go[fin][w_mask])
        for ep in tr.episodes:
            ep_counts[ep.category] += 1
            root_cats[ep.category] += 1

        per_root[name] = {
            "frames": tr.num_frames,
            "valid_anchors": int(valid.sum()),
            "terminal_anchors": int((valid & tr.is_terminal).sum()),
            "episodes": len(tr.episodes),
            "categories": root_cats,
        }

    g_cat = np.concatenate(all_g) if all_g else np.zeros(0, dtype=np.float32)
    clean_arr = np.concatenate(clean_g) if clean_g else np.zeros(0, dtype=np.float32)
    mistake_arr = np.concatenate(mistake_g) if mistake_g else np.zeros(0, dtype=np.float32)
    wrong_sub_arr = np.concatenate(wrong_sub_g) if wrong_sub_g else np.zeros(0, dtype=np.float32)
    high_arr = np.concatenate(high_q_g) if high_q_g else np.zeros(0, dtype=np.float32)
    std_arr = np.concatenate(std_q_g) if std_q_g else np.zeros(0, dtype=np.float32)

    def _safe_mean(arr: np.ndarray) -> float | None:
        return float(arr.mean()) if arr.size > 0 else None

    def _safe_diff(a: np.ndarray, b: np.ndarray) -> float | None:
        return float(a.mean() - b.mean()) if (a.size > 0 and b.size > 0) else None

    return {
        "total_frames": total_frames,
        "total_valid_anchors": total_valid,
        "total_terminal_anchors": total_terminal,
        "episode_categories": ep_counts,
        "bellman_consistency_max_abs_err": bellman_max_err,
        "return_to_go": {
            "min": float(g_cat.min()),
            "p01": float(np.quantile(g_cat, 0.01)),
            "p10": float(np.quantile(g_cat, 0.10)),
            "p50": float(np.quantile(g_cat, 0.50)),
            "p90": float(np.quantile(g_cat, 0.90)),
            "p99": float(np.quantile(g_cat, 0.99)),
            "max": float(g_cat.max()),
            "below_minus_1": float((g_cat < -1.0 - 1e-6).mean()),
            "above_zero": float((g_cat > 1e-6).mean()),
        },
        "held_out_separations": {
            "clean_mean_G": _safe_mean(clean_arr),
            "mistake_mean_G": _safe_mean(mistake_arr),
            "wrong_subtask_mean_G": _safe_mean(wrong_sub_arr),
            "clean_minus_mistake_G": _safe_diff(clean_arr, mistake_arr),
            "clean_minus_wrong_subtask_G": _safe_diff(clean_arr, wrong_sub_arr),
            "quality_high_mean_G": _safe_mean(high_arr),
            "quality_std_mean_G": _safe_mean(std_arr),
            "quality_high_minus_std_G": _safe_diff(high_arr, std_arr),
        },
        "mean_G_by_stage": {
            STAGE_NAMES[sc]: float(np.concatenate(stage_g[sc]).mean()) if stage_g[sc] else float("nan")
            for sc in STAGE_NAMES
        },
        "per_root": per_root,
    }


def _plot_audit_figures(
    staged_list: list[tuple[str, RootTransitions]],
    uniform_list: list[tuple[str, RootTransitions]],
    staged_summary: dict,
    uniform_summary: dict,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage staircase & distribution comparison (stage_graded vs uniform).
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    stages = list(STAGE_NAMES.values())
    x = np.arange(len(stages))
    y_st = [staged_summary["mean_G_by_stage"][s] for s in stages]
    y_un = [uniform_summary["mean_G_by_stage"][s] for s in stages]
    axes[0].plot(x, y_st, "o-", lw=2.2, color="#d95f02", label="Stage-graded [-1.00 .. -0.40]/s")
    axes[0].plot(x, y_un, "s--", lw=2.0, color="#1b9e77", label="Uniform [-1.00]/s")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, rotation=20, ha="right")
    axes[0].set_ylabel("Empirical Return-to-Go $G_t$")
    axes[0].set_ylim(-1.05, 0.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Mean Empirical Return-to-Go Across Stages")
    axes[0].legend()

    g_all = np.concatenate(
        [tr.return_to_go[tr.valid_anchor & np.isfinite(tr.return_to_go)] for _, tr in staged_list]
    )
    m_all = np.concatenate(
        [tr.annot_mistake[tr.valid_anchor & np.isfinite(tr.return_to_go)] for _, tr in staged_list]
    )
    bins = np.linspace(-1.05, 0.05, 56)
    axes[1].hist(g_all[~m_all], bins=bins, density=True, alpha=0.65, color="#2b8cbe", label="Clean frames (held-out)")
    axes[1].hist(g_all[m_all], bins=bins, density=True, alpha=0.65, color="#e34a33", label="Mistake frames (held-out)")
    axes[1].axvline(-1.0, color="black", ls=":", lw=1.2, label="$V_{fail} = -1.00$")
    axes[1].axvline(0.0, color="green", ls=":", lw=1.2, label="$V_{success} = 0.00$")
    axes[1].set_xlabel("Return-to-Go $G_t$ (Stage-Graded)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Held-Out Clean vs. Mistake Return Distribution")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "stage_staircase_and_hist.png", dpi=160)
    plt.close(fig)

    # 2. Representative episode timelines: 1 clean one-shot, 1 multi-try recovery, 1 give-up failure.
    tr0 = staged_list[0][1]
    tr0_u = uniform_list[0][1]
    picks = {}
    for cat in ("clean_success", "recovery_success", "give_up_failure"):
        for ep in tr0.episodes:
            if ep.category == cat and 350 <= ep.num_frames <= 1800:
                picks[cat] = ep
                break

    fig, axes = plt.subplots(len(picks), 1, figsize=(12.5, 3.3 * len(picks)), sharex=False)
    if len(picks) == 1:
        axes = [axes]
    for ax, (cat, ep) in zip(axes, picks.items(), strict=True):
        lo, hi = ep.from_index, ep.to_index
        t_sec = np.arange(hi - lo) / tr0.fps
        ax.plot(t_sec, tr0.return_to_go[lo:hi], lw=2.2, color="#d95f02", label="$G_t$ (stage-graded)")
        ax.plot(t_sec, tr0_u.return_to_go[lo:hi], lw=1.6, ls="--", color="#1b9e77", label="$G_t$ (uniform -1/s)")
        ax.plot(t_sec, tr0.burn_rate[lo:hi], lw=1.2, alpha=0.55, color="#7570b3", label="burn rate (/s)")

        # Shade held-out mistake windows to verify natural rollback drop!
        m_ep = tr0.annot_mistake[lo:hi]
        if m_ep.any():
            ax.fill_between(
                t_sec,
                -1.08,
                0.05,
                where=m_ep,
                color="#e34a33",
                alpha=0.18,
                label="held-out mistake span",
            )
        ax.axhline(0.0, color="green", ls=":", lw=1.0)
        ax.axhline(-1.0, color="black", ls=":", lw=1.0)
        ax.set_ylim(-1.08, 0.06)
        ax.set_ylabel("Value / Rate")
        ax.set_xlabel("Seconds inside chained episode")
        ax.set_title(
            f"{cat}: rec_ep={ep.recording_episode_index} frames=[{lo}:{hi}) "
            f"piece={ep.piece!r} target={ep.target_coords!r} attempts={ep.num_attempts}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "example_episode_timelines.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1A CPU audit of chained Lego episodes & negative rewards.")
    ap.add_argument("--config", type=Path, default=Path("config_rl.yaml"))
    ap.add_argument("--chunk-size", type=int, default=60)
    ap.add_argument("--discount-per-sec", type=float, default=0.96)
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis/flowdpg_step1_audit"))
    args = ap.parse_args()

    sources, val_path, v_fail, v_wrong = _collect_roots_from_yaml(args.config)
    staged_train = [
        (
            name,
            compute_root_transitions(
                root,
                chunk_size=args.chunk_size,
                discount_per_sec=args.discount_per_sec,
                v_fail=v_fail,
                v_wrong=v_wrong,
                reward_mode="stage_graded",
            ),
        )
        for name, root in sources
    ]
    uniform_train = [
        (
            name,
            compute_root_transitions(
                root,
                chunk_size=args.chunk_size,
                discount_per_sec=args.discount_per_sec,
                v_fail=v_fail,
                v_wrong=v_wrong,
                reward_mode="uniform",
            ),
        )
        for name, root in sources
    ]

    staged_summary = _summarize_transitions(staged_train)
    uniform_summary = _summarize_transitions(uniform_train)

    val_summary = None
    if val_path is not None and val_path.exists():
        val_tr = compute_root_transitions(
            val_path,
            chunk_size=args.chunk_size,
            discount_per_sec=args.discount_per_sec,
            v_fail=v_fail,
            v_wrong=v_wrong,
            reward_mode="stage_graded",
        )
        val_summary = _summarize_transitions([("val", val_tr)])

    report = {
        "chunk_size": args.chunk_size,
        "discount_per_sec": args.discount_per_sec,
        "stage_graded_train": staged_summary,
        "uniform_train": uniform_summary,
        "val_stage_graded": val_summary,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit_summary.json").write_text(json.dumps(report, indent=2))
    _plot_audit_figures(staged_train, uniform_train, staged_summary, uniform_summary, args.out)

    print(f"[Phase 1A Audit] Saved summary + figures to {args.out}")
    print(f"  Train episodes: {staged_summary['episode_categories']}")
    if val_summary:
        print(f"  Val episodes:   {val_summary['episode_categories']}")
    print(f"  Bellman consistency max |G_t - (R_t + b_t G_{{t+H}} + term_t)|: {staged_summary['bellman_consistency_max_abs_err']:.2e}")
    rtg = staged_summary["return_to_go"]
    print(
        f"  Stage-graded G_t: min={rtg['min']:.4f} p01={rtg['p01']:.4f} p50={rtg['p50']:.4f} "
        f"p99={rtg['p99']:.4f} max={rtg['max']:.4f} (outside [-1,0]: {rtg['below_minus_1'] + rtg['above_zero']:.6f})"
    )
    sep_s = staged_summary["held_out_separations"]
    sep_u = uniform_summary["held_out_separations"]
    print(
        f"  Held-out separations (Stage-graded): Clean-Mistake = +{sep_s['clean_minus_mistake_G']:.4f} "
        f"({sep_s['clean_mean_G']:.3f} vs {sep_s['mistake_mean_G']:.3f}), "
        f"HighQ-StdQ = +{sep_s['quality_high_minus_std_G']:.4f} ({sep_s['quality_high_mean_G']:.3f} vs {sep_s['quality_std_mean_G']:.3f})"
    )
    print(
        f"  Held-out separations (Uniform -1/s): Clean-Mistake = +{sep_u['clean_minus_mistake_G']:.4f}, "
        f"HighQ-StdQ = +{sep_u['quality_high_minus_std_G']:.4f}"
    )
    print("  Stage staircase (Stage-graded):", {k: round(v, 4) for k, v in staged_summary["mean_G_by_stage"].items()})


if __name__ == "__main__":
    main()
