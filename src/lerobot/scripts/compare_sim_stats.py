"""Post-hoc scene-by-scene statistical comparison between two sim eval checkpoints or runs.

Reads each checkpoint's saved ``sim/summary.json`` without re-running MuJoCo and reports:
- Per-scene sample means, SDs, SEs, Welch's two-sample t-test (p_welch), empirical-Bayes moderated
  Welch t-test (p_mod, shrinking noisy small-K variance toward the tier median), exact two-sample
  permutation p-value (p_perm), pairwise seed wins/losses, Fisher exact p-value on proper-lift /
  placement hit counts, and Benjamini-Hochberg FDR q-values across scenes.
- Per-tier and overall roll-ups with both fixed-suite seed z-tests and paired across-scene t / sign-flip tests.

Usage:
    uv run python -m lerobot.scripts.compare_sim_stats \\
        outputs/runs/<run_a>/validation/step_00000400 \\
        outputs/runs/<run_b>/validation/step_00000800 [--metric ret] [--sort p_perm] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from lerobot.probes.sim_stats import compare_sim_summaries


def resolve_sim_summary(target: str | Path) -> tuple[Path, str]:
    """Resolve a checkpoint dir, validation/step_* dir, sim dir, or summary.json to ``(summary_path, label)``."""
    p = Path(target).expanduser().resolve()
    if p.is_file() and p.name == "summary.json":
        summary_path = p
    elif (p / "summary.json").is_file():
        summary_path = p / "summary.json"
    elif (p / "sim" / "summary.json").is_file():
        summary_path = p / "sim" / "summary.json"
    elif p.name == "pretrained_model" and p.parent.parent.name == "checkpoints":
        step = int(p.parent.name)
        run_root = p.parent.parent.parent
        summary_path = run_root / "validation" / f"step_{step:08d}" / "sim" / "summary.json"
    elif p.parent.name == "checkpoints" and p.name.isdigit():
        step = int(p.name)
        run_root = p.parent.parent
        summary_path = run_root / "validation" / f"step_{step:08d}" / "sim" / "summary.json"
    elif (p / "validation").is_dir():
        steps = sorted((p / "validation").glob("step_*/sim/summary.json"))
        if not steps:
            raise FileNotFoundError(f"No step_*/sim/summary.json found under {p / 'validation'}")
        summary_path = steps[-1]
    else:
        raise FileNotFoundError(f"Could not locate sim/summary.json from: {target}")

    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing sim summary file: {summary_path}")

    # Build a concise human label: <run>@<step> when inside <run>/validation/step_XXXXXXXX/sim/summary.json
    step_dir = summary_path.parent.parent
    m = re.fullmatch(r"step_0*(\d+)", step_dir.name)
    if m and step_dir.parent.name == "validation":
        step_num = m.group(1) or "0"
        label = f"{step_dir.parent.parent.name}@{step_num}"
    else:
        label = summary_path.parent.name
    return summary_path, label


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.0001:
        return "<1e-4"
    return f"{p:.4f}"


def _sig_stars(p: float | None) -> str:
    if p is None:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def format_comparison_markdown(
    report: dict,
    *,
    label_a: str = "A",
    label_b: str = "B",
    sort_by: str = "tier",
) -> str:
    """Format ``compare_sim_summaries`` output as a clean Markdown report."""
    metric = report["metric"]
    ov = report["overall"]
    lines = [
        f"# Sim Statistical Comparison (`{metric}`): `{label_b}` vs `{label_a}` (baseline)",
        "",
    ]
    if not ov.get("n_scenes"):
        lines.append("No shared scenes with valid episodes between the two summaries.")
        return "\n".join(lines)

    lines += [
        "## Suite & Tier Roll-ups",
        "",
        f"| Scope | Scenes | {label_a} (±seed SE) | {label_b} (±seed SE) | Δ ({label_b}−{label_a}) | z_seed (p_seed) | paired t (p_paired) | sign-flip p | W/T/L scenes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scopes = [*((t, d) for t, d in report["tiers"].items()), ("**overall**", ov)]
    for scope_lbl, d in scopes:
        if not d.get("n_scenes"):
            continue
        se_a = f" ±{d['se_a']:.3f}" if d.get("se_a") is not None else ""
        se_b = f" ±{d['se_b']:.3f}" if d.get("se_b") is not None else ""
        z_str = (
            f"{d['z_seed']:+.2f} ({_fmt_p(d['p_seed'])}{_sig_stars(d['p_seed'])})"
            if d.get("z_seed") is not None
            else "—"
        )
        t_str = (
            f"{d['t_paired']:+.2f} ({_fmt_p(d['p_paired'])}{_sig_stars(d['p_paired'])})"
            if d.get("t_paired") is not None
            else "—"
        )
        sf_str = f"{_fmt_p(d.get('p_signflip'))}{_sig_stars(d.get('p_signflip'))}"
        wtl = f"{d['scene_wins']}/{d['scene_ties']}/{d['scene_losses']}"
        lines.append(
            f"| {scope_lbl} | {d['n_scenes']} | {d['mean_a']:+.3f}{se_a} | {d['mean_b']:+.3f}{se_b} | "
            f"{d['delta']:+.3f} | {z_str} | {t_str} | {sf_str} | {wtl} |"
        )

    scenes = list(report["scenes"])
    if sort_by == "p_perm":
        scenes.sort(key=lambda s: (s["p_perm"] if s["p_perm"] is not None else 2.0, -abs(s["delta"] or 0.0)))
    elif sort_by == "p_mod":
        scenes.sort(key=lambda s: (s["p_mod"] if s["p_mod"] is not None else 2.0, -abs(s["delta"] or 0.0)))
    elif sort_by == "delta":
        scenes.sort(key=lambda s: -(s["delta"] if s["delta"] is not None else -1e9))

    lines += [
        "",
        "## Scene-by-Scene Hypothesis Tests",
        "",
        f"| Scene | Tier | {label_a} (n, ±SE) | {label_b} (n, ±SE) | Δ ± SE_Δ | Welch t (p) | Mod t (p) | Perm p (q_FDR) | Seed W-L | Lift {label_a}→{label_b} (Fisher p) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scenes:
        a, b = s["a"], s["b"]
        se_a = f" ±{a['se']:.2f}" if a["se"] is not None else ""
        se_b = f" ±{b['se']:.2f}" if b["se"] is not None else ""
        d_str = f"{s['delta']:+.3f}" if s["delta"] is not None else "—"
        if s["se_delta"] is not None:
            d_str += f" ±{s['se_delta']:.2f}"
        w_str = (
            f"{s['t_welch']:+.2f} ({_fmt_p(s['p_welch'])}{_sig_stars(s['p_welch'])})"
            if s["t_welch"] is not None
            else "—"
        )
        m_str = (
            f"{s['t_mod']:+.2f} ({_fmt_p(s['p_mod'])}{_sig_stars(s['p_mod'])})"
            if s["t_mod"] is not None
            else "—"
        )
        q_str = f" (q={s['q_perm']:.3f})" if s.get("q_perm") is not None else ""
        perm_str = f"{_fmt_p(s['p_perm'])}{_sig_stars(s['p_perm'])}{q_str}"
        wl_str = f"{s['wins']}-{s['losses']}" + (f" ({s['ties']}t)" if s["ties"] else "") if s["wins"] is not None else "—"
        lf = s["lift"]
        lf_p = f" ({_fmt_p(lf['p_fisher'])}{_sig_stars(lf['p_fisher'])})" if lf["k_a"] != lf["k_b"] else ""
        lf_str = f"{lf['k_a']}/{lf['n_a']}→{lf['k_b']}/{lf['n_b']}{lf_p}"
        lines.append(
            f"| `{s['scene']}` | {s['tier']} | {a['mean']:+.2f} ({a['n']}{se_a}) | {b['mean']:+.2f} ({b['n']}{se_b}) | "
            f"{d_str} | {w_str} | {m_str} | {perm_str} | {wl_str} | {lf_str} |"
        )
    if report["only_a"] or report["only_b"]:
        lines.append("")
        if report["only_a"]:
            lines.append(f"- Scenes only in `{label_a}` ({len(report['only_a'])}): {', '.join(report['only_a'])}")
        if report["only_b"]:
            lines.append(f"- Scenes only in `{label_b}` ({len(report['only_b'])}): {', '.join(report['only_b'])}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-hoc scene-by-scene statistical comparison of two sim eval runs/checkpoints.")
    ap.add_argument("baseline", help="Baseline checkpoint, validation/step_*, sim/, or summary.json (A).")
    ap.add_argument("candidate", help="Candidate checkpoint, validation/step_*, sim/, or summary.json (B).")
    ap.add_argument("--label-a", default=None, help="Display label for baseline A.")
    ap.add_argument("--label-b", default=None, help="Display label for candidate B.")
    ap.add_argument(
        "--metric",
        default="ret",
        help="Episode metric to test (default: ret; e.g. bonus, reach, min_d_tip_cm, reward, reward_dense).",
    )
    ap.add_argument(
        "--prior-df",
        type=float,
        default=1.0,
        help="Empirical-Bayes pseudo-df shrinking within-scene variance toward tier median for Mod t (0 disables).",
    )
    ap.add_argument(
        "--sort",
        choices=("tier", "p_perm", "p_mod", "delta"),
        default="tier",
        help="Row sort order for the scene table.",
    )
    ap.add_argument("--json", type=Path, default=None, help="Optional path to write full JSON report.")
    ap.add_argument("--md", type=Path, default=None, help="Optional path to write Markdown report.")
    args = ap.parse_args()

    path_a, auto_a = resolve_sim_summary(args.baseline)
    path_b, auto_b = resolve_sim_summary(args.candidate)
    label_a = args.label_a or auto_a
    label_b = args.label_b or auto_b

    sum_a = json.loads(path_a.read_text())
    sum_b = json.loads(path_b.read_text())
    report = compare_sim_summaries(sum_a, sum_b, metric=args.metric, prior_df=args.prior_df)
    report["label_a"] = label_a
    report["label_b"] = label_b
    report["path_a"] = str(path_a)
    report["path_b"] = str(path_b)

    md = format_comparison_markdown(report, label_a=label_a, label_b=label_b, sort_by=args.sort)
    print(md)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md + "\n")


if __name__ == "__main__":
    main()
