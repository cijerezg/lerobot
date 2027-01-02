# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multimodal LLM (``agy`` CLI) round annotation + interactive operator review gate for ``online_rounds``.

Workflow per round:
  1. ``prepare_llm_work_dir`` builds ``<round_dir>/llm_pass/windows.json``, runs ``window_prepare``
     (contact sheets, full-res grasp/release/push event frames, gripper/FK signal plots), and exports
     ``operator_hints.json`` + ``human_intervention_mask.npy`` from ``meta/online_labels.parquet``.
  2. ``run_agy_on_window`` invokes ``agy --model "Gemini Neon (Medium)" --dangerously-skip-permissions``
     following ``WINDOW_BRIEF.md`` + ``annotation_rubric.md`` (2026-12-30) and the online dual-source
     quality rule (human takeover trajectories default to ``high`` unless a genuine human mistake occurs;
     autonomous policy trajectories are graded strictly from visual frames + ``tip_motion``), enforcing
     ``validate_window_labels`` with automatic error-feedback retries.
  3. ``assemble_and_build_llm_round`` runs ``window_assemble`` against the ``lego6`` speed-tercile
     reference ``table.json``, protects clean post-rescue human takeover frames from pre-takeover policy
     mistake downgrades, optionally renders ``videos/<win>.mp4``, and builds ``<round_dir>/annotated_dataset``
     (supporting phase-aligned frame cutouts that split kept stretches into separate episodes).
  4. ``interactive_llm_review_gate`` prints ``review.md`` to the terminal and waits for ``Enter`` (or lets
     the operator cut bad frame spans ``c a-b``, ask Neon Medium to revise ``a <note>``, reload manual
     edits ``r``, or skip the round ``s``) before training starts.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lerobot.annotation.paths import WORKSPACE
from lerobot.annotation.rebot.build_root import build as build_annotated_rebot_root
from lerobot.annotation.rebot.jump_scan import scan_episode_policy_jumps
from lerobot.annotation.rebot.validate_window_labels import validate_window
from lerobot.rl.online_annotation import RoundAnnotationResult, _runs_from_bool
from lerobot.rl.online_recorder import LABELS_FILE

logger = logging.getLogger(__name__)

SEG_QUAL_INT = {"high": 5, "neutral": 3, "bad": 1}
HORIZON_FRAMES = 30  # 1.0 s look-ahead at 30 Hz
PHASE_ALIGN = 3


def _python_env() -> dict[str, str]:
    env = dict(os.environ)
    src_dir = str((WORKSPACE / "lerobot" / "src").resolve())
    py_entries = [src_dir, *[p for p in sys.path if p]]
    if existing := env.get("PYTHONPATH"):
        py_entries.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(py_entries))
    env["WINDOW_RENDER_WORKERS"] = "1"
    return env


def _run_python_module(module: str, args: list[str]) -> None:
    subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=str(WORKSPACE),
        env=_python_env(),
        check=True,
    )


def _extract_operator_hints(
    labels_df: pd.DataFrame | None,
    ep_idx: int,
    n_aligned: int,
    fps: float,
    fallback_subtask: str,
) -> tuple[dict[str, Any], np.ndarray]:
    """Summarize live console keys & 102HD leader takeovers for episode ``ep_idx`` without treating keys as ground truth."""
    if labels_df is None or labels_df.empty:
        ep_l = pd.DataFrame()
    else:
        ep_l = labels_df[labels_df["episode_index"] == ep_idx].sort_values("frame_index")

    is_int = np.zeros(n_aligned, dtype=bool)
    subtasks = [fallback_subtask] * n_aligned
    ep_succeeded = True
    ep_truncated = False

    if not ep_l.empty:
        if "truncated" in ep_l.columns:
            ep_truncated = bool(ep_l["truncated"].iloc[-1])
        if "episode_success" in ep_l.columns:
            ep_succeeded = bool(ep_l["episode_success"].iloc[-1]) and not ep_truncated
        else:
            ep_succeeded = not ep_truncated

        f_idx = ep_l["frame_index"].to_numpy(dtype=np.int64)
        valid = (f_idx >= 0) & (f_idx < n_aligned)
        f_valid = f_idx[valid]
        if "is_intervention" in ep_l.columns:
            is_int[f_valid] = ep_l["is_intervention"].to_numpy(dtype=bool)[valid]
        if "subtask" in ep_l.columns:
            raw_subs = ep_l["subtask"].astype(str).tolist()
            for pos, fi in enumerate(f_idx):
                if 0 <= fi < n_aligned and raw_subs[pos].strip():
                    subtasks[int(fi)] = raw_subs[pos].strip()

    console_runs: list[dict[str, Any]] = []
    for i, txt in enumerate(subtasks):
        if not console_runs or console_runs[-1]["console_subtask"] != txt:
            console_runs.append({"start": i, "end": i + 1, "console_subtask": txt})
        else:
            console_runs[-1]["end"] = i + 1

    human_spans = [
        {"start": int(s), "end": int(e), "duration_s": round((e - s) / max(1.0, fps), 2)}
        for s, e in _runs_from_bool(is_int)
    ]
    policy_spans = [
        {"start": int(s), "end": int(e), "duration_s": round((e - s) / max(1.0, fps), 2)}
        for s, e in _runs_from_bool(~is_int)
    ]

    hints = {
        "episode": int(ep_idx),
        "frames": int(n_aligned),
        "fps": float(fps),
        "episode_ended_with_success_key": bool(ep_succeeded),
        "episode_truncated": bool(ep_truncated),
        "human_intervention_fraction": round(float(is_int.mean()), 4) if n_aligned > 0 else 0.0,
        "human_intervention_spans": human_spans,
        "autonomous_policy_spans": policy_spans,
        "console_subtask_hints_UNTRUSTED": console_runs,
        "instructions": (
            "console_subtask_hints_UNTRUSTED are rough live operator button presses ('n'/'b'/'r') during rollout: "
            "they are frequently pressed late, off by a step, or missing unplanned recovery actions (adjust, push off, "
            "retry pick, reposition). Always determine actual subtask text, marker colors (from wrist view!), stud "
            "coordinates, and exact boundaries from visual frames + gripper/FK signals. "
            "human_intervention_spans mark frames where the human drove via the 102HD leader arm (default quality='high' "
            "unless visual inspection shows a serious human mistake); autonomous_policy_spans mark frames where the policy "
            "drove autonomously (watch closely and grade quality/mistakes strictly on what the policy actually did, "
            "including any pre-takeover drift/fumble that forced human rescue)."
        ),
    }
    return hints, is_int


def prepare_llm_work_dir(
    raw_root: Path,
    work_dir: Path,
    *,
    cfg,
    excluded_episodes: set[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Create ``<work_dir>/windows.json``, run ``window_prepare``, and write per-window ``operator_hints.json``."""
    raw_root = Path(raw_root).resolve()
    work_dir = Path(work_dir).resolve()
    excluded = set(excluded_episodes or set())

    info_path = raw_root / "meta" / "info.json"
    if not info_path.is_file():
        return {}
    info = json.loads(info_path.read_text())
    fps = float(info.get("fps", 30.0))

    ep_files = sorted((raw_root / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        return {}
    ep_df = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True).sort_values("episode_index")

    labels_path = raw_root / LABELS_FILE
    labels_df = pd.read_parquet(labels_path) if labels_path.is_file() else None
    eval_subs = list(getattr(cfg.policy, "eval_subtasks", None) or [])
    fallback_subtask = str(eval_subs[0]) if eval_subs else "return home"

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    windows: dict[str, dict[str, Any]] = {}
    hints_by_win: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    for row in ep_df.itertuples():
        ep_i = int(row.episode_index)
        if ep_i in excluded:
            continue
        n_raw = int(row.length)
        n_aligned = (n_raw // PHASE_ALIGN) * PHASE_ALIGN
        if n_aligned < PHASE_ALIGN:
            continue
        win_name = f"ep{ep_i:02d}"
        windows[win_name] = {
            "root": str(raw_root),
            "episode": ep_i,
            "start": 0,
            "end": int(n_aligned),
        }
        hints_by_win[win_name] = _extract_operator_hints(labels_df, ep_i, n_aligned, fps, fallback_subtask)

    if not windows:
        return {}

    (work_dir / "windows.json").write_text(json.dumps(windows, indent=2))
    _run_python_module("lerobot.annotation.rebot.window_prepare", [str(work_dir)])

    for win_name, (hints, is_int) in hints_by_win.items():
        w_dir = work_dir / win_name
        w_dir.mkdir(parents=True, exist_ok=True)
        (w_dir / "operator_hints.json").write_text(json.dumps(hints, indent=2))
        np.save(w_dir / "human_intervention_mask.npy", is_int)
        w_meta = windows[win_name]
        cands = scan_episode_policy_jumps(
            raw_root,
            int(w_meta["episode"]),
            max_frames=int(w_meta["end"]),
            out_dir=w_dir,
        )
        if cands:
            logger.info(
                "[ONLINE_LLM_ANNOT] jump_scan flagged %d policy jump/oscillation candidate(s) in %s: %s",
                len(cands),
                win_name,
                [(c["id"], c["start"], c["end"], c["joints"]) for c in cands],
            )

    return windows


def _build_agy_window_prompt(
    win_dir: Path,
    win_meta: dict[str, Any],
    *,
    validation_errors: list[str] | None = None,
    operator_feedback: str | None = None,
) -> str:
    win_name = win_dir.name
    raw_root = win_meta["root"]
    ep_idx = int(win_meta["episode"])
    start_f, end_f = int(win_meta["start"]), int(win_meta["end"])

    retry_block = ""
    if validation_errors:
        joined = "\n".join(f"  - {e}" for e in validation_errors)
        retry_block = (
            f"\n\nIMPORTANT — YOUR PREVIOUS `{win_dir}/labels.json` FAILED VALIDATION:\n"
            f"{joined}\n"
            f"Fix `{win_dir}/labels.json` and re-run `validate_window_labels` until it prints `OK {win_name}`.\n"
        )

    feedback_block = ""
    if operator_feedback:
        feedback_block = (
            f"\n\nOPERATOR REVISION REQUEST ON `{win_dir}/labels.json`:\n"
            f"  {operator_feedback}\n"
            f"Inspect the relevant frames/sheets, update `{win_dir}/labels.json` accordingly, and re-run "
            f"`validate_window_labels` until it prints `OK {win_name}`.\n"
        )

    return (
        f"Annotate online rollout window `{win_name}` at `{win_dir}` (`root={raw_root}`, `episode={ep_idx}`, "
        f"frames `[{start_f}, {end_f})`, 30 fps) under the 2026-12-30 ReBot Lego rubric.\n\n"
        f"Mandatory steps:\n"
        f"1. Read `lerobot/src/lerobot/annotation/rebot/WINDOW_BRIEF.md` and "
        f"`lerobot/src/lerobot/annotation/rubrics/annotation_rubric.md`.\n"
        f"2. Read `{win_dir}/window.json`, `{win_dir}/operator_hints.json`, `{win_dir}/jump_candidates.json`, "
        f"all `{win_dir}/jumps/jump_*.png` (if any), all `{win_dir}/signals_*.png`, all `{win_dir}/sheet_*.jpg`, "
        f"and all `{win_dir}/events/event_*.jpg`.\n"
        f"3. Render dense `--step 3` sheets whenever needed around grasps, releases, adjustments, pushes, and "
        f"policy->human takeover transitions to verify true `wrist` marker color (`orange` vs `yellow`, `white` vs `brown` "
        f"— remember `top` is rotated 180 deg relative to `wrist`!), brick orientation, stud offset, and seating:\n"
        f"   `PYTHONPATH=lerobot/src ./.venv/bin/python -m lerobot.annotation.rebot.sheets {raw_root} {win_dir}/fine {ep_idx} --start <f0> --end <f1> --step 3 --tag fine`\n"
        f"4. Verify actual subtasks visually (`console_subtask_hints_UNTRUSTED` in `operator_hints.json` are rough "
        f"live operator keypresses and may be late, wrong, or missing extra steps like `adjust`, `push off`, retry `pick`, "
        f"or `reposition`). Split any failed `pick` at the jaw-reopen frame before the next retry `pick`.\n"
        f"5. Apply the ONLINE HUMAN-vs-POLICY QUALITY & MISTAKE RULE strictly:\n"
        f"   - **Human trajectories (`human_intervention_spans` in `operator_hints.json`):** Label `quality: \"high\"` "
        f"by default UNLESS visual inspection of the frames shows a genuine mistake made by the human (`failed_close`, "
        f"`ejected`, `slip`, `drop`, `knock`, upside-down grasp, or crooked/unseated release). Do NOT downgrade clean "
        f"human leader takeovers to `\"neutral\"` over careful alignment pauses (`pause_s >= 1.0 s`).\n"
        f"   - **Autonomous policy trajectories (`autonomous_policy_spans` in `operator_hints.json`):** Watch the frames "
        f"and run `tip_motion` (`PYTHONPATH=lerobot/src ./.venv/bin/python -m lerobot.annotation.rebot.tip_motion {raw_root} {ep_idx} --segments {win_dir}/segments.json`) "
        f"to see what the policy actually did: `\"high\"` if decisive/centered/cleanly seated; `\"neutral\"` if hesitant "
        f"(`pause_s >= 1.0 s`) or re-aiming without failing; `\"bad\"` + an explicit `mistakes` entry (`failed_close`, "
        f"`ejected`, `slip`, `drop`, `knock`, `other`) if it missed a grasp, fumbled, released crooked, twisted a brick, "
        f"or drifted off-target/stalled so badly that the human had to grab the leader arm to rescue it (mark the "
        f"pre-takeover policy failure span `[drift_start, takeover_frame]` in `mistakes`).\n"
        f"6. CUT OUT POLICY JUMPING / OSCILLATION BEHAVIORS (`\"cuts\"` in `labels.json`):\n"
        f"   - Review every candidate in `{win_dir}/jump_candidates.json` and its zoomed `q`-vs-`action` plot "
        f"`{win_dir}/jumps/jump_*.png` alongside the video frames (plus any other jerky autonomous policy stretch).\n"
        f"   - Whenever the autonomous policy exhibits back-and-forth joint oscillation, sawtooth chunking jitter "
        f"(e.g. `wrist_roll` / `shoulder_pan` bouncing back and forth), or abrupt non-productive jumps, add "
        f"`{{\"start\": <int>, \"end\": <int>, \"reason\": \"...\"}}` to a top-level `\"cuts\"` list in `{win_dir}/labels.json` "
        f"(merge overlapping cuts; `segments` must still tile `[{start_f}, {end_f})` continuously — the assembler "
        f"removes `\"cuts\"` automatically so those behaviors are NEVER reinforced in training). Only omit a candidate "
        f"from `\"cuts\"` if the video clearly shows purposeful physical task motion (e.g. intentional vertical `push in` taps).\n"
        f"7. Write ONLY `{win_dir}/labels.json` (plus any scratch `{win_dir}/segments.json` or `{win_dir}/fine/` sheets) "
        f"and run:\n"
        f"   `PYTHONPATH=lerobot/src ./.venv/bin/python -m lerobot.annotation.rebot.validate_window_labels {win_dir}`\n"
        f"   until it exits 0 printing `OK {win_name}`."
        f"{retry_block}{feedback_block}\n"
        f"Reply concisely with the segment table, any mistakes, and which jump candidates were cut vs kept."
    )


def run_agy_on_window(
    win_dir: Path,
    win_meta: dict[str, Any],
    *,
    cfg,
    operator_feedback: str | None = None,
) -> None:
    """Invoke ``agy`` CLI (`Gemini Neon (Medium)`) to produce and validate ``<win_dir>/labels.json``."""
    rounds_cfg = cfg.online_rounds
    cli_bin = str(getattr(rounds_cfg, "llm_cli_bin", "/home/user/.local/bin/agy"))
    model = str(getattr(rounds_cfg, "llm_model", "Gemini Neon (Medium)"))
    max_retries = max(0, int(getattr(rounds_cfg, "llm_max_retries", 2)))
    timeout_s = float(getattr(rounds_cfg, "llm_timeout_s", 600.0))

    val_errors: list[str] | None = None
    for attempt in range(max_retries + 1):
        prompt = _build_agy_window_prompt(
            win_dir,
            win_meta,
            validation_errors=val_errors,
            operator_feedback=operator_feedback if attempt == 0 else None,
        )
        cmd = [
            cli_bin,
            "--model",
            model,
            "--dangerously-skip-permissions",
            f"--print={prompt}",
        ]
        logger.info(
            "[ONLINE_LLM_ANNOT] Running %s (%s) on %s (attempt %d/%d)...",
            Path(cli_bin).name,
            model,
            win_dir.name,
            attempt + 1,
            max_retries + 1,
        )
        proc = subprocess.run(
            cmd,
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        log_out = (win_dir / f"agy_attempt_{attempt + 1}.log")
        log_out.write_text(
            f"returncode: {proc.returncode}\n\n--- STDOUT ---\n{proc.stdout}\n\n--- STDERR ---\n{proc.stderr}\n"
        )
        if proc.stdout.strip():
            logger.info("[ONLINE_LLM_ANNOT] %s summary:\n%s", win_dir.name, proc.stdout.strip())
        if proc.returncode != 0:
            logger.warning(
                "[ONLINE_LLM_ANNOT] agy exited with code %d on %s (see %s).",
                proc.returncode,
                win_dir.name,
                log_out,
            )

        val_errors = validate_window(win_dir, lego=True, legacy_coords=False)
        if not val_errors:
            logger.info("[ONLINE_LLM_ANNOT] Validated OK: %s/labels.json", win_dir)
            return
        logger.warning(
            "[ONLINE_LLM_ANNOT] Validation errors on %s (attempt %d/%d): %s",
            win_dir.name,
            attempt + 1,
            max_retries + 1,
            val_errors,
        )

    raise RuntimeError(
        f"LLM annotation for {win_dir} failed validation after {max_retries + 1} attempt(s): {val_errors}"
    )


def _apply_online_human_rescue_quality_refinement(work_dir: Path) -> None:
    """Protect clean post-rescue human takeover frames from being blanketed 'bad' by pre-takeover policy mistakes.

    In ``window_assemble.py``, if a single segment (e.g. ``place``) has an early autonomous policy mistake
    ``[580, 660]`` followed by a clean 30-second human takeover ``[660, 1725)`` that succeeds, the whole segment's
    ``table.quality`` is forced to ``"bad"``. Here we restore ``quality = "high"`` (and ``high = True``) ONLY on
    human-driven frames ``f`` that have no active/upcoming mistake in ``[f, f + 30]`` and belong to a segment whose
    LLM ``agent_quality`` was ``"high"`` (or whose unit succeeded and all mistakes in that segment ended before ``f``).
    """
    table_path = work_dir / "table.json"
    frames_path = work_dir / "frames.csv"
    if not (table_path.is_file() and frames_path.is_file()):
        return

    table = pd.DataFrame(json.loads(table_path.read_text()))
    frames = pd.read_csv(frames_path, keep_default_na=False)
    if table.empty or frames.empty or "quality" not in frames.columns:
        return

    changed = 0
    for win_name, win_segs in table.groupby("window"):
        mask_path = work_dir / str(win_name) / "human_intervention_mask.npy"
        if not mask_path.is_file():
            continue
        is_human = np.load(mask_path)
        labels_doc = json.loads((work_dir / str(win_name) / "labels.json").read_text())
        win_mistakes = labels_doc.get("mistakes", [])

        win_mask = frames["window"] == win_name
        win_frames = frames.loc[win_mask].sort_values("frame")
        f_arr = win_frames["frame"].to_numpy(dtype=np.int64)
        q_arr = win_frames["quality"].astype(str).to_numpy().copy()
        m_arr = win_frames["mistake"].astype(str).to_numpy()

        for seg in win_segs.itertuples():
            s0, s1 = int(seg.start), int(seg.end)
            agent_q = str(getattr(seg, "agent_quality", seg.quality))
            in_failed_sub = bool(getattr(seg, "in_failed_sub", False))
            if agent_q != "high" and in_failed_sub:
                continue
            # Mistakes overlapping this segment:
            seg_ms = [m for m in win_mistakes if int(m["start"]) < s1 and int(m["event_frame"]) >= s0]
            if not seg_ms and str(seg.quality) == "high":
                continue

            in_seg = (f_arr >= s0) & (f_arr < s1)
            for pos in np.flatnonzero(in_seg):
                f_val = int(f_arr[pos])
                if f_val < 0 or f_val >= len(is_human) or not bool(is_human[f_val]):
                    continue
                if m_arr[pos] != "":
                    continue
                # Ensure no mistake occurs at or after f_val within this segment:
                later_mistake = any(int(m["event_frame"]) >= f_val for m in seg_ms)
                if later_mistake:
                    continue
                if agent_q == "high" or (not in_failed_sub and seg_ms):
                    if q_arr[pos] != "high":
                        q_arr[pos] = "high"
                        changed += 1

        frames.loc[win_frames.index, "quality"] = q_arr
        frames.loc[win_frames.index, "high"] = q_arr == "high"

    if changed > 0:
        frames.to_csv(frames_path, index=False)
        logger.info(
            "[ONLINE_LLM_ANNOT] Restored 'high' quality on %d clean post-rescue human intervention frame(s).",
            changed,
        )


def _kept_stretches_from_cuts(total_frames: int, cuts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Split ``[0, total_frames)`` around ``cuts`` into 3-frame-aligned stretches ``[a, b)``."""
    keep_mask = np.ones(total_frames, dtype=bool)
    for c0, c1 in cuts:
        lo = max(0, min(total_frames, int(c0)))
        hi = max(lo, min(total_frames, int(c1)))
        keep_mask[lo:hi] = False

    stretches: list[tuple[int, int]] = []
    for s0, s1 in _runs_from_bool(keep_mask):
        a = ((int(s0) + PHASE_ALIGN - 1) // PHASE_ALIGN) * PHASE_ALIGN
        b = a + ((int(s1) - a) // PHASE_ALIGN) * PHASE_ALIGN
        if b - a >= PHASE_ALIGN:
            stretches.append((a, b))
    return stretches


def parse_cut_spans_spec(spec: str, default_win: str, win_lengths: dict[str, int]) -> dict[str, list[tuple[int, int]]]:
    """Parse ``'820-975, 1600-'`` or ``'ep00:100-250, ep01:0-90'`` into ``{win: [(a, b), ...]}``."""
    out: dict[str, list[tuple[int, int]]] = {}
    for raw_tok in spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if ":" in tok:
            win_part, span_part = tok.split(":", 1)
            win = win_part.strip()
        else:
            win, span_part = default_win, tok
        if win not in win_lengths:
            raise ValueError(f"Unknown window {win!r}; available: {sorted(win_lengths)}")
        n_max = win_lengths[win]
        m = re.match(r"^(\d*)\s*-\s*(\d*)$", span_part.strip())
        if not m:
            raise ValueError(f"Invalid frame span {tok!r}; expected 'start-end' (e.g. '300-450' or '1500-')")
        a = int(m.group(1)) if m.group(1) else 0
        b = int(m.group(2)) if m.group(2) else n_max
        if not (0 <= a < b <= n_max):
            raise ValueError(f"Span {a}-{b} out of range [0, {n_max}] for {win}")
        out.setdefault(win, []).append((a, b))
    return out


def _collect_effective_cuts(
    work_dir: Path,
    windows: dict[str, dict[str, Any]],
    manual_cuts: dict[str, list[tuple[int, int]]] | None,
    *,
    include_llm_cuts: bool = True,
) -> dict[str, list[tuple[int, int]]]:
    """Combine LLM-approved ``labels.json['cuts']`` with any interactive operator ``c <a-b>`` cutouts."""
    out: dict[str, list[tuple[int, int]]] = {}
    if include_llm_cuts:
        for win_name in sorted(windows.keys()):
            l_path = work_dir / win_name / "labels.json"
            if not l_path.is_file():
                continue
            doc = json.loads(l_path.read_text())
            for c in doc.get("cuts", []) or []:
                if isinstance(c, dict) and isinstance(c.get("start"), int) and isinstance(c.get("end"), int):
                    if c["start"] < c["end"]:
                        out.setdefault(win_name, []).append((int(c["start"]), int(c["end"])))
    if manual_cuts:
        for win_name, spans in manual_cuts.items():
            out.setdefault(win_name, []).extend(spans)
    return out


def assemble_and_build_llm_round(
    raw_root: Path,
    work_dir: Path,
    annotated_root: Path,
    *,
    cfg,
    cuts_by_window: dict[str, list[tuple[int, int]]] | None = None,
    include_llm_cuts: bool = True,
) -> RoundAnnotationResult:
    """Run ``window_assemble`` (+ optional ``window_render``) and build ``annotated_root``."""
    rounds_cfg = cfg.online_rounds
    ref_table_cfg = getattr(rounds_cfg, "llm_speed_reference_table", None)
    assemble_args = [str(work_dir)]
    if ref_table_cfg:
        ref_path = Path(ref_table_cfg)
        if not ref_path.is_absolute():
            ref_path = WORKSPACE / ref_path
        if ref_path.is_file():
            assemble_args.append(str(ref_path))

    _run_python_module("lerobot.annotation.rebot.window_assemble", assemble_args)
    _apply_online_human_rescue_quality_refinement(work_dir)

    if bool(getattr(rounds_cfg, "llm_render_review_video", True)):
        try:
            _run_python_module("lerobot.annotation.rebot.window_render", [str(work_dir)])
        except Exception as exc:
            logger.warning("[ONLINE_LLM_ANNOT] Could not render review mp4 for %s: %s", work_dir, exc)

    windows = json.loads((work_dir / "windows.json").read_text())
    table = pd.DataFrame(json.loads((work_dir / "table.json").read_text()))
    frames = pd.read_csv(work_dir / "frames.csv", keep_default_na=False)
    sub_episodes_all = (
        json.loads((work_dir / "sub_episodes.json").read_text())
        if (work_dir / "sub_episodes.json").is_file()
        else []
    )

    ep_files = sorted((Path(raw_root) / "meta" / "episodes").rglob("*.parquet"))
    raw_ep_df = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True).set_index("episode_index")
    num_episodes_raw = int(len(raw_ep_df))
    num_frames_raw = int(raw_ep_df["length"].sum()) if not raw_ep_df.empty else 0
    fallback_task = str(getattr(cfg.policy, "task", None) or "build on the green board")

    build_rows: list[dict[str, Any]] = []
    seg_qualities: list[int] = []
    per_ep_speed_rows: list[dict[str, Any]] = []
    per_ep_qual_runs: list[dict[str, Any]] = []
    per_ep_high_runs: list[dict[str, Any]] = []
    per_ep_motion_runs: list[dict[str, Any]] = []
    per_ep_sub_rows: list[dict[str, Any]] = []
    per_ep_mistake_flags: list[np.ndarray] = []
    total_int_frames = 0
    subtasks_seen: set[str] = set()

    has_motion = {"fb", "lr", "ud", "motion"} <= set(frames.columns)
    cuts_map = _collect_effective_cuts(work_dir, windows, cuts_by_window, include_llm_cuts=include_llm_cuts)
    new_ep_idx = 0

    for win_name in sorted(windows.keys()):
        w_meta = windows[win_name]
        src_ep = int(w_meta["episode"])
        w_end = int(w_meta["end"])
        stretches = _kept_stretches_from_cuts(w_end, cuts_map.get(win_name, []))
        if not stretches:
            continue

        w_table = table[table["window"] == win_name].sort_values("start")
        w_frames = frames[frames["window"] == win_name].sort_values("frame").set_index("frame")
        w_subs = [u for u in sub_episodes_all if u.get("window") == win_name]

        mask_path = work_dir / win_name / "human_intervention_mask.npy"
        is_human_full = np.load(mask_path) if mask_path.is_file() else np.zeros(w_end, dtype=bool)

        ep_tasks = raw_ep_df.loc[src_ep, "tasks"] if src_ep in raw_ep_df.index and "tasks" in raw_ep_df.columns else None
        task_str = (
            str(ep_tasks[0])
            if isinstance(ep_tasks, (list, tuple, np.ndarray)) and len(ep_tasks) > 0
            else fallback_task
        )

        for st_idx, (a, b) in enumerate(stretches):
            n_len = b - a
            total_int_frames += int(is_human_full[a:b].sum())
            segments_local: list[dict[str, Any]] = []
            for s in w_table.itertuples():
                ov0 = max(a, int(s.start))
                ov1 = min(b, int(s.end))
                if ov1 <= ov0:
                    continue
                sub_txt = str(s.subtask)
                subtasks_seen.add(sub_txt)
                segments_local.append(
                    {
                        "from_index": ov0 - a,
                        "to_index": ov1 - a,
                        "subtask": sub_txt,
                        "what_happens": str(getattr(s, "evidence", "online_llm")),
                    }
                )
                seg_qualities.append(SEG_QUAL_INT.get(str(s.quality), 3))
                lvl = str(s.level) if str(s.level) in ("low", "neutral", "fast") else "neutral"
                per_ep_speed_rows.append(
                    {
                        "episode_index": new_ep_idx,
                        "from_index": ov0 - a,
                        "to_index": ov1 - a,
                        "level": lvl,
                    }
                )

            f_slice = w_frames.loc[a : b - 1].reset_index()
            f_slice["local_frame"] = np.arange(n_len, dtype=np.int64)

            if has_motion:
                mkey = f_slice["fb"].astype(str) + "_" + f_slice["lr"].astype(str) + "_" + f_slice["ud"].astype(str)
                mrun = (mkey != mkey.shift()).cumsum()
                for _, g in f_slice.groupby(mrun):
                    per_ep_motion_runs.append(
                        {
                            "episode_index": new_ep_idx,
                            "from_index": int(g.local_frame.iloc[0]),
                            "to_index": int(g.local_frame.iloc[-1]) + 1,
                            "fb": int(g.fb.iloc[0]),
                            "lr": int(g.lr.iloc[0]),
                            "ud": int(g.ud.iloc[0]),
                            "motion": str(g.motion.iloc[0]),
                        }
                    )

            m_series = f_slice["mistake"].astype(str)
            m_flags = (m_series != "").to_numpy(dtype=bool)
            per_ep_mistake_flags.append(m_flags)
            mrun_err = (m_series != m_series.shift()).cumsum()
            # Note: build_root expects source-coordinate [from_index, to_index) on mistakes!
            mistakes_src = [
                {
                    "from_index": int(a + g.local_frame.iloc[0]),
                    "to_index": int(a + g.local_frame.iloc[-1]) + 1,
                    "type": str(g.mistake.iloc[0]).split(",")[0].strip(),
                    "what_happens": "",
                }
                for _, g in f_slice.groupby(mrun_err)
                if str(g.mistake.iloc[0]) != ""
            ]

            q_series = f_slice["quality"].astype(str)
            qrun = (q_series != q_series.shift()).cumsum()
            for _, g in f_slice.groupby(qrun):
                qlvl = str(g.quality.iloc[0])
                lf0, lf1 = int(g.local_frame.iloc[0]), int(g.local_frame.iloc[-1]) + 1
                per_ep_qual_runs.append(
                    {
                        "episode_index": new_ep_idx,
                        "from_index": lf0,
                        "to_index": lf1,
                        "level": qlvl,
                    }
                )
                if qlvl in ("high", "bad"):
                    per_ep_high_runs.append(
                        {
                            "episode_index": new_ep_idx,
                            "from_index": lf0,
                            "to_index": lf1,
                            "high": bool(qlvl == "high"),
                        }
                    )
                else:
                    per_ep_high_runs.append(
                        {
                            "episode_index": new_ep_idx,
                            "from_index": lf0,
                            "to_index": lf1,
                            "high": False,
                        }
                    )

            unit_i = 0
            for u in w_subs:
                u0 = max(a, int(u["start"]))
                u1 = min(b, int(u["end"]))
                if u1 <= u0:
                    continue
                per_ep_sub_rows.append(
                    {
                        "episode_index": new_ep_idx,
                        "unit_index": unit_i,
                        "from_index": u0 - a,
                        "to_index": u1 - a,
                        "piece": str(u.get("piece", "")),
                        "target_coords": str(u.get("target_coords", "")),
                        "outcome": str(u.get("outcome", "success")),
                        "placed": bool(u.get("placed", u.get("outcome") == "success")),
                        "had_mistake": bool(u.get("had_mistake", False)),
                        "mistake_types": str(u.get("mistake_types", "")),
                        "note": str(u.get("note", "")),
                    }
                )
                unit_i += 1

            # Note: build_root expects source-coordinate [from_index, to_index) on segments as well!
            segments_src = [
                {
                    **seg_l,
                    "from_index": int(a + seg_l["from_index"]),
                    "to_index": int(a + seg_l["to_index"]),
                }
                for seg_l in segments_local
            ]
            build_rows.append(
                {
                    "source": str(raw_root),
                    "episode": src_ep,
                    "key": f"{Path(raw_root).parent.name}_{win_name}_p{st_idx:02d}",
                    "frames": int(raw_ep_df.loc[src_ep, "length"]),
                    "keep": [int(a), int(b)],
                    "cuts": [],
                    "task": task_str,
                    "segments": segments_src,
                    "mistakes": mistakes_src,
                    "provenance": {
                        "kind": "online_round_llm",
                        "window": win_name,
                        "labels": str(work_dir / win_name / "labels.json"),
                    },
                }
            )
            new_ep_idx += 1

    if not build_rows:
        if annotated_root.exists():
            shutil.rmtree(annotated_root)
        return RoundAnnotationResult(
            raw_root=Path(raw_root),
            annotated_root=None,
            sample_mask=np.zeros(0, dtype=bool),
            num_episodes_raw=num_episodes_raw,
            num_episodes_kept=0,
            num_frames_raw=num_frames_raw,
            num_frames_kept=0,
            num_intervention_frames=0,
            num_mistake_frames=0,
            num_high_quality_frames=0,
            num_mask_eligible_frames=0,
            subtasks_seen=[],
        )

    if annotated_root.exists():
        shutil.rmtree(annotated_root)
    build_annotated_rebot_root(build_rows, annotated_root, split="train", annotator=f"{work_dir}/table.json")

    meta_dir = annotated_root / "meta"
    em_path = meta_dir / "episode_metadata.parquet"
    em_df = pd.read_parquet(em_path)
    em_df["quality"] = np.asarray(seg_qualities, dtype=np.int64)
    em_df.to_parquet(em_path, index=False)

    new_eps = pd.read_parquet(meta_dir / "episodes" / "chunk-000" / "file-000.parquet").set_index("episode_index")
    ep_offsets = {int(ep_i): int(new_eps.loc[ep_i, "dataset_from_index"]) for ep_i in new_eps.index}

    def _shift_and_write(rows_list: list[dict[str, Any]], filename: str, schema_types: dict[str, str]) -> pd.DataFrame:
        cols = list(schema_types.keys())
        if rows_list:
            df_out = pd.DataFrame(rows_list)
            off = df_out["episode_index"].map(ep_offsets)
            df_out["from_index"] = df_out["from_index"] + off
            df_out["to_index"] = df_out["to_index"] + off
            df_out = df_out[cols].astype(schema_types)
        else:
            df_out = pd.DataFrame(columns=cols).astype(schema_types)
        df_out.to_parquet(meta_dir / filename, index=False)
        return df_out

    _shift_and_write(
        per_ep_motion_runs,
        "motion_level.parquet",
        {
            "episode_index": "int64",
            "from_index": "int64",
            "to_index": "int64",
            "fb": "int64",
            "lr": "int64",
            "ud": "int64",
            "motion": "string",
        },
    )
    _shift_and_write(
        per_ep_speed_rows,
        "speed_level.parquet",
        {
            "episode_index": "int64",
            "from_index": "int64",
            "to_index": "int64",
            "level": "string",
        },
    )
    high_df = _shift_and_write(
        per_ep_high_runs,
        "quality_high.parquet",
        {
            "episode_index": "int64",
            "from_index": "int64",
            "to_index": "int64",
            "high": "bool",
        },
    )
    _shift_and_write(
        per_ep_qual_runs,
        "quality_level.parquet",
        {
            "episode_index": "int64",
            "from_index": "int64",
            "to_index": "int64",
            "level": "string",
        },
    )
    _shift_and_write(
        per_ep_sub_rows,
        "sub_episodes.parquet",
        {
            "episode_index": "int64",
            "unit_index": "int64",
            "from_index": "int64",
            "to_index": "int64",
            "piece": "string",
            "target_coords": "string",
            "outcome": "string",
            "placed": "bool",
            "had_mistake": "bool",
            "mistake_types": "string",
            "note": "string",
        },
    )

    all_mistake_flags = np.concatenate(per_ep_mistake_flags, axis=0)
    n_kept = int(len(all_mistake_flags))
    if rounds_cfg.sample_filter == "all":
        sample_mask = np.ones(n_kept, dtype=bool)
    else:
        sample_mask = ~all_mistake_flags

    n_high = int(
        sum(int(r.to_index) - int(r.from_index) for r in high_df.itertuples() if bool(r.high))
    )
    review_md_path = work_dir / "review.md"
    result = RoundAnnotationResult(
        raw_root=Path(raw_root),
        annotated_root=annotated_root,
        sample_mask=sample_mask,
        num_episodes_raw=num_episodes_raw,
        num_episodes_kept=len(build_rows),
        num_frames_raw=num_frames_raw,
        num_frames_kept=n_kept,
        num_intervention_frames=total_int_frames,
        num_mistake_frames=int(all_mistake_flags.sum()),
        num_high_quality_frames=n_high,
        num_mask_eligible_frames=int(sample_mask.sum()),
        subtasks_seen=sorted(subtasks_seen),
        warnings=[],
        review_sheet_path=review_md_path if review_md_path.is_file() else None,
    )
    (Path(raw_root).parent / "annotation_summary.json").write_text(json.dumps(result.to_dict(), indent=2))
    return result


def _print_llm_review_banner(
    work_dir: Path,
    result: RoundAnnotationResult,
    cuts_by_window: dict[str, list[tuple[int, int]]],
) -> None:
    review_md = (work_dir / "review.md").read_text() if (work_dir / "review.md").is_file() else "(no review.md)"
    mistakes_list = (
        json.loads((work_dir / "mistakes.json").read_text()) if (work_dir / "mistakes.json").is_file() else []
    )
    videos = sorted((work_dir / "videos").glob("*.mp4")) if (work_dir / "videos").is_dir() else []
    label_files = sorted(work_dir.glob("*/labels.json"))

    print("\n" + "=" * 78)
    print(f"  LLM ANNOTATION REVIEW — {work_dir.parent.name}")
    print("=" * 78)
    print(review_md.strip())
    if mistakes_list:
        print("\nMistakes flagged:")
        for m in mistakes_list:
            print(f"  - [{m['window']} {m['start']}..{m['event_frame']}] {m['type']}: {m.get('note', '')}")
    for jc_path in sorted(work_dir.glob("*/jump_candidates.json")):
        jc_doc = json.loads(jc_path.read_text())
        cands = jc_doc.get("candidates", [])
        if cands:
            print(f"\nDeterministic jump_scan candidates ({jc_path.parent.name}):")
            for c in cands:
                print(
                    f"  - {c['id']} [{c['start']}..{c['end']}) ({c['duration_s']}s) "
                    f"joints={c['joints']} revs={c['reversals_2deg']} waste={c['wasted_travel_deg']}"
                )
    for lf in label_files:
        ldoc = json.loads(lf.read_text())
        if ldoc.get("cuts"):
            print(f"\nLLM-approved cutouts in {lf.parent.name}/labels.json (removed from training):")
            for c in ldoc["cuts"]:
                print(f"  - [{c['start']}..{c['end']}): {c.get('reason', '')}")
    if cuts_by_window:
        print(f"\nExtra manual frame cutouts: {cuts_by_window}")
    print(
        f"\nFrames kept: {result.num_frames_kept} ({result.num_episodes_kept} ep) | "
        f"high={result.num_high_quality_frames} | mistake={result.num_mistake_frames} | "
        f"human_teleop={result.num_intervention_frames} | training_sampled={result.num_mask_eligible_frames}"
    )
    for lf in label_files:
        print(f"  labels.json : {lf}")
    for vf in videos:
        print(f"  review clip : {vf}")
    print("-" * 78)
    print("  [Enter]         Accept & start training burst")
    print("  c <a-b[,c-d]>   Cut out bad frame span(s) (e.g. 'c 820-975' or 'c 1500-') & rebuild")
    print("  a <feedback>    Ask Gemini Neon (Medium) to revise labels.json & re-show review")
    print("  r               Re-validate & rebuild after manually editing labels.json")
    print("  s               Skip / discard this round from the training buffer")
    print("=" * 78)


def annotate_online_round_with_llm(
    raw_root: str | Path,
    *,
    round_dir: Path,
    annotated_root: Path,
    cfg,
    excluded_episodes: set[int] | None = None,
    shutdown_event=None,
) -> RoundAnnotationResult:
    """Full ``agy`` LLM annotation + ``review.md`` terminal confirmation gate for one online round."""
    raw_root_p = Path(raw_root).resolve()
    work_dir = (Path(round_dir) / "llm_pass").resolve()
    windows = prepare_llm_work_dir(raw_root_p, work_dir, cfg=cfg, excluded_episodes=excluded_episodes)
    if not windows:
        return RoundAnnotationResult(
            raw_root=raw_root_p,
            annotated_root=None,
            sample_mask=np.zeros(0, dtype=bool),
            num_episodes_raw=0,
            num_episodes_kept=0,
            num_frames_raw=0,
            num_frames_kept=0,
            num_intervention_frames=0,
            num_mistake_frames=0,
            num_high_quality_frames=0,
            num_mask_eligible_frames=0,
            subtasks_seen=[],
        )

    for win_name, win_meta in sorted(windows.items()):
        if shutdown_event is not None and shutdown_event.is_set():
            break
        run_agy_on_window(work_dir / win_name, win_meta, cfg=cfg)

    cuts_by_window: dict[str, list[tuple[int, int]]] = {}
    include_llm_cuts = True
    result = assemble_and_build_llm_round(
        raw_root_p,
        work_dir,
        Path(annotated_root).resolve(),
        cfg=cfg,
        cuts_by_window=cuts_by_window,
        include_llm_cuts=include_llm_cuts,
    )

    if not bool(getattr(cfg.online_rounds, "llm_pause_for_review", True)):
        return result

    ready_file = Path(round_dir) / "READY"
    if ready_file.exists():
        ready_file.unlink()

    win_lengths = {w_name: int(meta["end"]) for w_name, meta in windows.items()}
    default_win = sorted(windows.keys())[0]

    if sys.stdin is None or not sys.stdin.isatty():
        import time

        logger.info(
            "[ONLINE_LLM_ANNOT] Non-interactive stdin; review %s and touch %s to start training.",
            work_dir / "review.md",
            ready_file,
        )
        while not ready_file.exists():
            if shutdown_event is not None and shutdown_event.is_set():
                return result
            time.sleep(0.5)
        return assemble_and_build_llm_round(
            raw_root_p,
            work_dir,
            Path(annotated_root).resolve(),
            cfg=cfg,
            cuts_by_window=cuts_by_window,
        )

    while True:
        if shutdown_event is not None and shutdown_event.is_set():
            return result
        _print_llm_review_banner(work_dir, result, cuts_by_window)
        try:
            raw_choice = input("Choice [Enter = accept]: ").strip()
        except (EOFError, KeyboardInterrupt):
            return result

        if raw_choice == "":
            return result

        low = raw_choice.lower()
        if low in {"s", "skip", "discard"}:
            logger.info("[ONLINE_LLM_ANNOT] Operator skipped round %s at review prompt.", Path(round_dir).name)
            if Path(annotated_root).exists():
                shutil.rmtree(annotated_root)
            return RoundAnnotationResult(
                raw_root=raw_root_p,
                annotated_root=None,
                sample_mask=np.zeros(0, dtype=bool),
                num_episodes_raw=result.num_episodes_raw,
                num_episodes_kept=0,
                num_frames_raw=result.num_frames_raw,
                num_frames_kept=0,
                num_intervention_frames=0,
                num_mistake_frames=0,
                num_high_quality_frames=0,
                num_mask_eligible_frames=0,
                subtasks_seen=[],
            )

        if low == "r":
            bad = False
            for win_name in sorted(windows.keys()):
                errs = validate_window(work_dir / win_name, lego=True, legacy_coords=False)
                if errs:
                    print(f"[VALIDATION FAILED] {win_name}:\n  " + "\n  ".join(errs))
                    bad = True
            if not bad:
                result = assemble_and_build_llm_round(
                    raw_root_p,
                    work_dir,
                    Path(annotated_root).resolve(),
                    cfg=cfg,
                    cuts_by_window=cuts_by_window,
                )
            continue

        if low.startswith("c ") or low == "c reset":
            spec = raw_choice[2:].strip()
            if spec.lower() == "reset":
                cuts_by_window = {}
                include_llm_cuts = False
            else:
                try:
                    parsed = parse_cut_spans_spec(spec, default_win, win_lengths)
                    for w_k, spans in parsed.items():
                        cuts_by_window.setdefault(w_k, []).extend(spans)
                except ValueError as exc:
                    print(f"[CUT ERROR] {exc} (use 'c reset' to clear all LLM + manual cuts)")
                    continue
            result = assemble_and_build_llm_round(
                raw_root_p,
                work_dir,
                Path(annotated_root).resolve(),
                cfg=cfg,
                cuts_by_window=cuts_by_window,
                include_llm_cuts=include_llm_cuts,
            )
            continue

        if low.startswith("a ") and len(raw_choice) > 2:
            feedback = raw_choice[2:].strip()
            try:
                for win_name, win_meta in sorted(windows.items()):
                    run_agy_on_window(work_dir / win_name, win_meta, cfg=cfg, operator_feedback=feedback)
                result = assemble_and_build_llm_round(
                    raw_root_p,
                    work_dir,
                    Path(annotated_root).resolve(),
                    cfg=cfg,
                    cuts_by_window=cuts_by_window,
                )
            except Exception as exc:
                print(f"[LLM REVISION ERROR] {exc}")
            continue

        print("Unrecognized command. Press Enter to accept, 'c <start-end>', 'a <feedback>', 'r', or 's'.")
