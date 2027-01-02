"""Deterministic autonomous-policy jump & joint-oscillation candidate scanner for ReBot rollouts.

Scans autonomous policy stretches (``is_intervention == False``) across all 6 arm joints for:
  1. Back-and-forth joint-space reversals (peak-to-valley swings >= ``swing_thr_deg`` within 1.5 s
     with high wasted travel = total_travel - net_displacement, catching wrist_roll / shoulder_pan
     RTC chunking sawtooth oscillations that barely move the 3D fingertip centroid).
  2. Abrupt single-tick / replan command steps (``|d_action| >= step_thr_deg`` or 2nd-difference
     jerk ``|dd_action| >= jerk_thr_deg`` during autonomous policy execution).

Writes ``jump_candidates.json`` and zoomed ``q`` (solid) vs ``action`` (dashed) diagnostic plots
``jumps/jump_<ID>_<start>-<end>.png`` for the multimodal LLM annotator to review alongside video frames
and decide which spans to place in ``labels.json["cuts"]``.

CLI usage:
    uv run python -m lerobot.annotation.rebot.jump_scan <raw_root> [--episode 0] [--out <dir>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARM_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
)
PHASE_ALIGN = 3


def reversal_turn_frames(series: np.ndarray, swing_thr_deg: float = 2.0) -> tuple[list[int], float]:
    """Return local indices of peak/valley turning points with swing >= ``swing_thr_deg``, plus wasted travel."""
    if len(series) < 5:
        return [], 0.0
    sm = np.convolve(series, [0.25, 0.5, 0.25], mode="same")
    sm[0], sm[-1] = series[0], series[-1]
    turns: list[int] = []
    direction = 0
    ext_idx = 0
    ext_val = float(sm[0])
    for idx in range(1, len(sm)):
        v = float(sm[idx])
        if direction == 0:
            if abs(v - ext_val) >= swing_thr_deg:
                direction = 1 if v > ext_val else -1
                ext_val, ext_idx = v, idx
        elif (v - ext_val) * direction > 0:
            ext_val, ext_idx = v, idx
        elif (ext_val - v) * direction >= swing_thr_deg:
            turns.append(ext_idx)
            direction = -direction
            ext_val, ext_idx = v, idx
    total_trav = float(np.sum(np.abs(np.diff(sm))))
    net_disp = float(abs(sm[-1] - sm[0]))
    return turns, max(0.0, total_trav - net_disp)


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if len(mask) == 0:
        return []
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2], strict=True)]


def _render_jump_candidate_plot(
    cand: dict[str, Any],
    q_arm: np.ndarray,
    act_arm: np.ndarray,
    is_human: np.ndarray,
    fps: float,
    out_png: Path,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n = len(q_arm)
    a, b = int(cand["start"]), int(cand["end"])
    pad = int(round(1.5 * fps))
    lo = max(0, a - pad)
    hi = min(n, b + pad)
    t = np.arange(lo, hi) / max(1.0, fps)

    ranked_joints = list(cand["joints"])
    if len(ranked_joints) < 3:
        for jn in ARM_JOINT_NAMES:
            if jn not in ranked_joints:
                ranked_joints.append(jn)
            if len(ranked_joints) >= 3:
                break
    show_joints = ranked_joints[:4]

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.2), dpi=110, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    palette = ["#c0392b", "#8e44ad", "#2980b9", "#16a085"]

    ax0 = axes[0]
    ax0.axvspan(a / fps, (b - 1) / fps, color="#e74c3c", alpha=0.16, label=f"candidate cut [{a}, {b})")
    for h0, h1 in _contiguous_runs(is_human[lo:hi]):
        ax0.axvspan((lo + h0) / fps, (lo + h1 - 1) / fps, color="#2ecc71", alpha=0.15)
    for col, jn in zip(palette, show_joints):
        j_idx = ARM_JOINT_NAMES.index(jn)
        ref = float(q_arm[a, j_idx])
        ax0.plot(t, q_arm[lo:hi, j_idx] - ref, color=col, lw=1.7, label=f"{jn} q")
        ax0.plot(t, act_arm[lo:hi, j_idx] - ref, color=col, lw=1.2, ls="--", alpha=0.85, label=f"{jn} act")
    ax0.axvline(a / fps, color="#c0392b", lw=1.3)
    ax0.axvline(b / fps, color="#c0392b", lw=1.3)
    ax0.set_ylabel("Δ deg from q[start]", fontsize=9)
    ax0.set_title(
        f"{cand['id']} frames [{a}, {b}) ({a / fps:.2f}..{b / fps:.2f}s, {cand['duration_s']:.1f}s) — "
        f"joints: {', '.join(cand['joints'])}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax0.legend(loc="best", ncol=2, fontsize=7.5)
    ax0.grid(alpha=0.3)

    ax1 = axes[1]
    dact = np.vstack([np.zeros((1, 6)), np.abs(np.diff(act_arm, axis=0))])
    ax1.axvspan(a / fps, (b - 1) / fps, color="#e74c3c", alpha=0.16)
    ax1.plot(t, dact[lo:hi].max(axis=1), color="#c0392b", lw=1.4, label="max arm |d_action| (deg/tick)")
    ax1.plot(t, np.abs(act_arm[lo:hi] - q_arm[lo:hi]).max(axis=1), color="#2980b9", lw=1.2, label="max arm |act - q| lag (deg)")
    ax1.axvline(a / fps, color="#c0392b", lw=1.3)
    ax1.axvline(b / fps, color="#c0392b", lw=1.3)
    ax1.set_xlabel("Time (s)  [red = candidate jump/oscillation cut; green = human intervention]", fontsize=8.5)
    ax1.set_ylabel("Step / Lag (°)", fontsize=8.5)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.5)
    ax1.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def scan_episode_policy_jumps(
    raw_root: str | Path,
    episode_index: int,
    *,
    max_frames: int | None = None,
    out_dir: Path | None = None,
    swing_thr_deg: float = 2.0,
    max_turn_gap_frames: int = 45,
    step_thr_deg: float = 2.2,
    jerk_thr_deg: float = 0.85,
) -> list[dict[str, Any]]:
    """Detect autonomous policy oscillation / jump spans in ``episode_index`` and optionally write plots + JSON."""
    raw_root_p = Path(raw_root)
    info = json.loads((raw_root_p / "meta" / "info.json").read_text())
    fps = float(info.get("fps", 30.0))

    data_files = sorted((raw_root_p / "data").rglob("*.parquet"))
    df = pd.concat(
        [pd.read_parquet(p, columns=["episode_index", "frame_index", "observation.state", "action"]) for p in data_files],
        ignore_index=True,
    )
    ep_df = df[df["episode_index"] == int(episode_index)].sort_values("frame_index").reset_index(drop=True)
    if max_frames is not None:
        ep_df = ep_df.iloc[: int(max_frames)].reset_index(drop=True)
    n = len(ep_df)
    if n < 18:
        if out_dir is not None:
            (Path(out_dir) / "jump_candidates.json").write_text(json.dumps({"candidates": []}, indent=2))
        return []

    q_arm = np.stack(ep_df["observation.state"].to_numpy())[:, :6].astype(np.float64)
    act_arm = np.stack(ep_df["action"].to_numpy())[:, :6].astype(np.float64)

    ol_path = raw_root_p / "meta" / "online_labels.parquet"
    is_human = np.zeros(n, dtype=bool)
    if ol_path.is_file():
        ol = pd.read_parquet(ol_path)
        ol_ep = ol[ol["episode_index"] == int(episode_index)].sort_values("frame_index")
        f_idx = ol_ep["frame_index"].to_numpy(dtype=np.int64)
        valid = (f_idx >= 0) & (f_idx < n)
        if "is_intervention" in ol_ep.columns:
            is_human[f_idx[valid]] = ol_ep["is_intervention"].to_numpy(dtype=bool)[valid]

    flagged = np.zeros(n, dtype=bool)
    dact = np.abs(np.diff(act_arm, axis=0))
    ddact = np.abs(np.diff(act_arm, n=2, axis=0))

    for r0, r1 in _contiguous_runs(~is_human):
        if r1 - r0 < 15:
            continue
        # 1) Joint-space back-and-forth turning-point clusters
        for j in range(6):
            turns_a, _ = reversal_turn_frames(act_arm[r0:r1, j], swing_thr_deg=swing_thr_deg)
            turns_q, _ = reversal_turn_frames(q_arm[r0:r1, j], swing_thr_deg=max(1.6, swing_thr_deg - 0.2))
            for turns in (turns_a, turns_q):
                for k in range(len(turns) - 1):
                    if turns[k + 1] - turns[k] <= max_turn_gap_frames:
                        lo = max(r0, r0 + turns[k] - 8)
                        hi = min(r1, r0 + turns[k + 1] + 8)
                        _, waste = reversal_turn_frames(act_arm[lo:hi, j], swing_thr_deg=max(1.5, swing_thr_deg - 0.2))
                        if waste >= 3.5 or (k + 2 < len(turns) and turns[k + 2] - turns[k] <= int(1.6 * max_turn_gap_frames)):
                            flagged[lo:hi] = True

        # 2) Abrupt single-tick / replan command spikes inside autonomous policy execution
        if r1 - r0 >= 6:
            step_spikes = np.flatnonzero(dact[r0 : r1 - 1].max(axis=1) >= step_thr_deg)
            for sp in step_spikes:
                f_sp = r0 + int(sp) + 1
                flagged[max(r0, f_sp - 6) : min(r1, f_sp + 9)] = True
        if r1 - r0 >= 8:
            jerk_spikes = np.flatnonzero(ddact[r0 : r1 - 2].max(axis=1) >= jerk_thr_deg)
            for jk in jerk_spikes:
                f_jk = r0 + int(jk) + 1
                # Require non-trivial step alongside jerk so tiny 1-tick noise isn't flagged
                if float(dact[min(len(dact) - 1, f_jk)].max()) >= 0.9:
                    flagged[max(r0, f_jk - 6) : min(r1, f_jk + 9)] = True

    raw_spans = _contiguous_runs(flagged)
    merged: list[tuple[int, int]] = []
    for a, b in raw_spans:
        if merged and a - merged[-1][1] <= 15:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    n_aligned_max = (n // PHASE_ALIGN) * PHASE_ALIGN
    candidates: list[dict[str, Any]] = []
    for idx, (a, b) in enumerate(merged, start=1):
        a3 = (a // PHASE_ALIGN) * PHASE_ALIGN
        b3 = min(n_aligned_max, ((b + PHASE_ALIGN - 1) // PHASE_ALIGN) * PHASE_ALIGN)
        if b3 - a3 < 12:
            continue
        revs_by_j: dict[str, int] = {}
        waste_by_j: dict[str, float] = {}
        for j, jn in enumerate(ARM_JOINT_NAMES):
            ta, wa = reversal_turn_frames(act_arm[a3:b3, j], swing_thr_deg=swing_thr_deg)
            tq, wq = reversal_turn_frames(q_arm[a3:b3, j], swing_thr_deg=max(1.6, swing_thr_deg - 0.2))
            t_max = max(len(ta), len(tq))
            w_max = round(max(wa, wq), 2)
            if t_max >= 2 or w_max >= 4.5:
                revs_by_j[jn] = int(t_max)
                waste_by_j[jn] = w_max

        max_step = float(dact[a3 : max(a3 + 1, b3 - 1)].max()) if b3 > a3 + 1 else 0.0
        max_jerk = float(ddact[a3 : max(a3 + 1, min(len(ddact), b3 - 2))].max()) if b3 > a3 + 2 else 0.0
        if not revs_by_j and max_step < step_thr_deg and max_jerk < jerk_thr_deg:
            continue

        top_joints = sorted(
            revs_by_j.keys() or [ARM_JOINT_NAMES[int(np.argmax(dact[a3 : max(a3 + 1, b3 - 1)].max(axis=0)))]],
            key=lambda k: (revs_by_j.get(k, 0), waste_by_j.get(k, 0.0)),
            reverse=True,
        )
        cid = f"J{len(candidates) + 1}"
        rel_png = f"jumps/jump_{cid}_{a3:05d}-{b3:05d}.png"
        cand = {
            "id": cid,
            "start": int(a3),
            "end": int(b3),
            "time_s": [round(a3 / fps, 2), round(b3 / fps, 2)],
            "duration_s": round((b3 - a3) / fps, 2),
            "joints": top_joints,
            "reversals_2deg": revs_by_j,
            "wasted_travel_deg": waste_by_j,
            "max_step_deg_per_tick": round(max_step, 2),
            "max_jerk_deg_per_tick2": round(max_jerk, 2),
            "plot": rel_png,
        }
        if out_dir is not None:
            _render_jump_candidate_plot(cand, q_arm, act_arm, is_human, fps, Path(out_dir) / rel_png)
        candidates.append(cand)

    if out_dir is not None:
        doc = {
            "episode": int(episode_index),
            "fps": fps,
            "rule": (
                f"Autonomous policy frames (is_intervention=False) with >=2 turning points of >={swing_thr_deg} deg "
                f"swing within {max_turn_gap_frames / fps:.2f}s (and wasted joint travel >=3.5 deg), or single-tick "
                f"action step >={step_thr_deg} deg / jerk >={jerk_thr_deg} deg/tick^2. Phase-aligned to 3 frames."
            ),
            "instructions_for_llm": (
                "Inspect each candidate's zoomed q-vs-action plot (`jumps/jump_*.png`) alongside the video sheets. "
                "If the autonomous policy is oscillating, twitching, sawtoothing across RTC chunks, or making jerky "
                "non-productive jumps, add `{\"start\": <int>, \"end\": <int>, \"reason\": \"...\"}` to top-level "
                "`\"cuts\"` in `labels.json` (adjusting `start`/`end` in multiples of 3 frames if needed) so those "
                "frames are cut out and NEVER reinforced during training. Only omit a candidate from `\"cuts\"` if "
                "visual frames show clean, purposeful physical task motion (e.g. intentional vertical push-in taps)."
            ),
            "candidates": candidates,
        }
        (Path(out_dir) / "jump_candidates.json").write_text(json.dumps(doc, indent=2))

    return candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_root")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else None
    cands = scan_episode_policy_jumps(args.raw_root, args.episode, out_dir=out_dir)
    print(f"Found {len(cands)} policy jump/oscillation candidate(s) in episode {args.episode}:")
    for c in cands:
        print(
            f"  {c['id']}: frames [{c['start']}, {c['end']}) ({c['time_s'][0]:.2f}..{c['time_s'][1]:.2f}s) "
            f"joints={c['joints']} revs={c['reversals_2deg']} waste={c['wasted_travel_deg']}"
        )


if __name__ == "__main__":
    main()
