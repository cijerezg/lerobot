"""N-way distribution, stage-funnel, and slice comparison across 2+ sim eval checkpoints.

Reads each checkpoint's saved ``sim/summary.json`` without re-running MuJoCo and compares all checkpoints
side-by-side without collapsing to a single number:
- Stage funnel: commit (min_d_tip <= 5 cm) -> contact -> lift -> move (move_rew > 0.1) -> place, plus drop|lift.
- Distribution shape: mean ± pooled SE AND median [p25, p75] for return and min_d_tip_cm (exposes bimodality).
- Slice decompositions: overall, per-tier, per-object-family, per-start-pose, and per-scene.
- Pairwise head-to-head statistical tests (via ``sim_stats.compare_sim_summaries`` + Fisher exact on lift/place).

Usage:
    uv run python -m lerobot.scripts.compare_sim_multi \\
        ckpt_a ckpt_b ckpt_c [--labels A,B,C] [--md report.md] [--json report.json]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.probes.sim_stats import (
    _episode_stage_flags,
    compare_binary_counts,
    compare_sim_summaries,
    pooled_mean_se,
    scene_sample_stats,
)
from lerobot.scripts.compare_sim_stats import _fmt_p, _sig_stars, resolve_sim_summary

_FAMILIES = ("die_cup", "plug_box", "screwdriver_case", "nut_peg", "tube_peg")
_START_POSES = ("neutral_center", "neutral_left", "neutral_right", "near", "turned", "half")


def _scene_family(base: str) -> str:
    for fam in _FAMILIES:
        if base == fam or base.startswith(f"{fam}_"):
            return fam
    return base.split("_", 1)[0]


def _scene_start_pose(base: str) -> str:
    for pose in _START_POSES:
        if base.endswith(f"_{pose}"):
            return pose
    return "park"


def _row_metrics(row: dict) -> dict[str, Any]:
    rl = row.get("rl") or {}
    contacted, lifted, placed = _episode_stage_flags(row)
    min_tip = rl.get("min_d_tip_cm")
    committed = (float(min_tip) <= 5.0) if min_tip is not None else contacted
    moved = float(rl.get("move", 0.0) or 0.0) > 0.1
    dropped = float(rl.get("drops", 0.0) or 0.0) > 0.0
    ret = rl.get("ret")
    return {
        "committed": committed,
        "contacted": contacted,
        "lifted": lifted,
        "moved": moved,
        "placed": placed,
        "dropped": dropped,
        "ret": float(ret) if ret is not None else None,
        "min_tip": float(min_tip) if min_tip is not None else None,
    }


def _summarize_slice(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    ms = [_row_metrics(r) for r in rows]
    n_cmt = sum(m["committed"] for m in ms)
    n_cnt = sum(m["contacted"] for m in ms)
    n_lft = sum(m["lifted"] for m in ms)
    n_mov = sum(m["moved"] for m in ms)
    n_plc = sum(m["placed"] for m in ms)
    n_drp_given_lft = sum(1 for m in ms if m["lifted"] and m["dropped"])

    rets = [m["ret"] for m in ms if m["ret"] is not None]
    tips = [m["min_tip"] for m in ms if m["min_tip"] is not None]

    # Pooled within-scene SE across scenes in this slice
    by_scene: dict[str, list[float]] = defaultdict(list)
    for r, m in zip(rows, ms, strict=True):
        if m["ret"] is not None:
            by_scene[r.get("base") or r["layout"]].append(m["ret"])
    scene_means = [float(np.mean(vs)) for vs in by_scene.values() if vs]
    scene_ses = [scene_sample_stats(vs)["se"] for vs in by_scene.values() if len(vs) >= 2]
    ret_mean = float(np.mean(scene_means)) if scene_means else None
    ret_se = pooled_mean_se(scene_ses, len(scene_means)) if scene_ses else None

    def _quantiles(vals: list[float]) -> tuple[float | None, float | None, float | None]:
        if not vals:
            return None, None, None
        arr = np.asarray(vals, dtype=np.float64)
        p25, p50, p75 = np.quantile(arr, [0.25, 0.50, 0.75])
        return round(float(p25), 2), round(float(p50), 2), round(float(p75), 2)

    ret_p25, ret_p50, ret_p75 = _quantiles(rets)
    tip_p25, tip_p50, tip_p75 = _quantiles(tips)

    return {
        "n": n,
        "n_scenes": len(by_scene),
        "commit": n_cmt,
        "contact": n_cnt,
        "lift": n_lft,
        "move": n_mov,
        "place": n_plc,
        "drop_given_lift": n_drp_given_lft,
        "commit_rate": round(n_cmt / n, 4),
        "contact_rate": round(n_cnt / n, 4),
        "lift_rate": round(n_lft / n, 4),
        "move_rate": round(n_mov / n, 4),
        "place_rate": round(n_plc / n, 4),
        "drop_given_lift_rate": round(n_drp_given_lft / n_lft, 4) if n_lft > 0 else None,
        "ret_mean": round(ret_mean, 3) if ret_mean is not None else None,
        "ret_se": round(ret_se, 3) if ret_se is not None else None,
        "ret_p25": ret_p25,
        "ret_p50": ret_p50,
        "ret_p75": ret_p75,
        "tip_p25": tip_p25,
        "tip_p50": tip_p50,
        "tip_p75": tip_p75,
    }


def _pct(k: int, n: int) -> str:
    return f"{100.0 * k / n:.0f}% ({k}/{n})" if n > 0 else "—"


def _fmt_ret(s: dict[str, Any]) -> str:
    if s.get("ret_mean") is None:
        return "—"
    se = f" ±{s['ret_se']:.2f}" if s.get("ret_se") is not None else ""
    return f"{s['ret_mean']:+.2f}{se}"


def _fmt_iqr(p50: float | None, p25: float | None, p75: float | None, *, signed: bool = True) -> str:
    if p50 is None:
        return "—"
    fmt = "+.1f" if signed else ".1f"
    return f"{p50:{fmt}} [{p25:{fmt}}, {p75:{fmt}}]"


def build_multi_report(summaries: list[dict], labels: list[str]) -> dict[str, Any]:
    valid_rows = [
        [r for r in s.get("rows", []) if r.get("success") is not None]
        for s in summaries
    ]
    scene_sets = [{r.get("base") or r["layout"] for r in rs} for rs in valid_rows]
    shared_scenes = sorted(set.intersection(*scene_sets)) if scene_sets else []
    shared_set = set(shared_scenes)
    filtered = [[r for r in rs if (r.get("base") or r["layout"]) in shared_set] for rs in valid_rows]

    def _slice_table(key_fn) -> dict[str, dict[str, Any]]:
        keys = sorted({key_fn(r) for rs in filtered for r in rs})
        out = {}
        for k in keys:
            out[k] = {
                lbl: _summarize_slice([r for r in rs if key_fn(r) == k])
                for lbl, rs in zip(labels, filtered, strict=True)
            }
        return out

    overall = {lbl: _summarize_slice(rs) for lbl, rs in zip(labels, filtered, strict=True)}
    by_tier = _slice_table(lambda r: r.get("tier") or "")
    by_family = _slice_table(lambda r: _scene_family(r.get("base") or r["layout"]))
    by_start = _slice_table(lambda r: _scene_start_pose(r.get("base") or r["layout"]))
    by_scene = _slice_table(lambda r: r.get("base") or r["layout"])

    pairwise = []
    for i, j in combinations(range(len(labels)), 2):
        cmp = compare_sim_summaries(summaries[i], summaries[j], metric="ret")
        ov_i, ov_j = overall[labels[i]], overall[labels[j]]
        lift_f = compare_binary_counts(ov_i["lift"], ov_i["n"], ov_j["lift"], ov_j["n"])
        place_f = compare_binary_counts(ov_i["place"], ov_i["n"], ov_j["place"], ov_j["n"])
        pairwise.append({
            "a": labels[i],
            "b": labels[j],
            "overall": cmp["overall"],
            "lift_fisher": lift_f,
            "place_fisher": place_f,
        })

    return {
        "labels": labels,
        "shared_scenes": shared_scenes,
        "overall": overall,
        "by_tier": by_tier,
        "by_family": by_family,
        "by_start": by_start,
        "by_scene": by_scene,
        "pairwise": pairwise,
    }


def format_multi_markdown(report: dict[str, Any]) -> str:
    labels: list[str] = report["labels"]
    n_shared = len(report["shared_scenes"])
    lines = [
        f"# Multi-Checkpoint Sim Eval Comparison ({len(labels)} checkpoints, {n_shared} shared scenes)",
        "",
    ]
    if n_shared == 0:
        lines.append("No shared scenes found across the provided summaries.")
        return "\n".join(lines)

    def _emit_slice_section(title: str, data: dict[str, dict[str, Any]]) -> None:
        lines.extend([
            f"## {title}",
            "",
            "| Slice | Checkpoint | Commit (≤5cm) | Contact | Lift | Move | Place | Drop\\|Lift | Return (mean ± SE) | Return med [IQR] | Tip cm med [IQR] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for slice_name, per_ckpt in data.items():
            for idx, lbl in enumerate(labels):
                s = per_ckpt[lbl]
                if s.get("n", 0) == 0:
                    continue
                sl = f"`{slice_name}`" if idx == 0 else ""
                drp = _pct(s["drop_given_lift"], s["lift"]) if s["lift"] > 0 else "—"
                lines.append(
                    f"| {sl} | `{lbl}` | {_pct(s['commit'], s['n'])} | {_pct(s['contact'], s['n'])} | "
                    f"{_pct(s['lift'], s['n'])} | {_pct(s['move'], s['n'])} | {_pct(s['place'], s['n'])} | "
                    f"{drp} | {_fmt_ret(s)} | {_fmt_iqr(s['ret_p50'], s['ret_p25'], s['ret_p75'], signed=True)} | "
                    f"{_fmt_iqr(s['tip_p50'], s['tip_p25'], s['tip_p75'], signed=False)} |"
                )
        lines.append("")

    _emit_slice_section("Overall Funnel & Distribution", {"overall": report["overall"]})
    _emit_slice_section("By Object Family", report["by_family"])
    _emit_slice_section("By Start Pose", report["by_start"])
    if len(report["by_tier"]) > 1:
        _emit_slice_section("By Tier", report["by_tier"])

    lines.extend([
        "## Pairwise Head-to-Head Significance (Overall)",
        "",
        "| Comparison (B vs A) | Δ ret | z_seed (p) | paired t (p) | sign-flip p | Scene W/T/L | Lift A→B (Fisher p) | Place A→B (Fisher p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pw in report["pairwise"]:
        ov = pw["overall"]
        lf, pl = pw["lift_fisher"], pw["place_fisher"]
        z_str = f"{ov['z_seed']:+.2f} ({_fmt_p(ov['p_seed'])}{_sig_stars(ov['p_seed'])})" if ov.get("z_seed") is not None else "—"
        t_str = f"{ov['t_paired']:+.2f} ({_fmt_p(ov['p_paired'])}{_sig_stars(ov['p_paired'])})" if ov.get("t_paired") is not None else "—"
        sf_str = f"{_fmt_p(ov.get('p_signflip'))}{_sig_stars(ov.get('p_signflip'))}"
        wtl = f"{ov['scene_wins']}/{ov['scene_ties']}/{ov['scene_losses']}"
        lf_str = f"{lf['k_a']}/{lf['n_a']}→{lf['k_b']}/{lf['n_b']} ({_fmt_p(lf['p_fisher'])}{_sig_stars(lf['p_fisher'])})"
        pl_str = f"{pl['k_a']}/{pl['n_a']}→{pl['k_b']}/{pl['n_b']} ({_fmt_p(pl['p_fisher'])}{_sig_stars(pl['p_fisher'])})"
        lines.append(
            f"| `{pw['b']}` vs `{pw['a']}` | {ov['delta']:+.3f} | {z_str} | {t_str} | {sf_str} | {wtl} | {lf_str} | {pl_str} |"
        )
    lines.append("")

    _emit_slice_section("Per-Scene Breakdown", report["by_scene"])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="N-way distribution, funnel, and slice comparison across sim eval checkpoints.")
    ap.add_argument("targets", nargs="+", help="2+ checkpoints, validation/step_* dirs, sim/ dirs, or summary.json paths.")
    ap.add_argument("--labels", default=None, help="Optional comma-separated display labels matching targets.")
    ap.add_argument("--md", type=Path, default=None, help="Optional path to write Markdown report.")
    ap.add_argument("--json", type=Path, default=None, help="Optional path to write JSON report.")
    args = ap.parse_args()
    if len(args.targets) < 2:
        ap.error("Provide at least 2 targets to compare.")

    resolved = [resolve_sim_summary(t) for t in args.targets]
    paths = [p for p, _ in resolved]
    if args.labels:
        labels = [s.strip() for s in args.labels.split(",")]
        if len(labels) != len(paths):
            ap.error(f"--labels count ({len(labels)}) must match targets count ({len(paths)}).")
    else:
        labels = [lbl for _, lbl in resolved]

    summaries = [json.loads(p.read_text()) for p in paths]
    report = build_multi_report(summaries, labels)
    md = format_multi_markdown(report)
    print(md)
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md + "\n")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
