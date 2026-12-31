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
"""Convert an ``OnlineEpisodeRecorder`` raw rollout root into a standard ReBot annotated root.

Produces the exact ``meta/`` tables consumed by ``ReplayBuffer``, ``materialize_dataset_labels``,
``Flux3Trainer.prepare_buffer``, and ``lerobot.annotation.rebot.merge_roots``:
  - ``meta/subtasks.parquet``, ``meta/tasks.parquet``, ``meta/subtask_windows.json``
  - ``meta/episode_metadata.parquet``
  - ``meta/mistakes.parquet``
  - ``meta/motion_level.parquet`` (deterministic 3D FK look-ahead via ``motion_labels.py``)
  - ``meta/speed_level.parquet`` (deterministic fingertip FK speed vs. reference class terciles)
  - ``meta/quality_high.parquet`` (intervention + clean-success grading with 1 s look-ahead)
  - ``meta/sub_episodes.parquet``

Videos and depth PNGs are hardlinked via ``lerobot.annotation.rebot.build_root.build`` with 3-frame
phase alignment so zero duplicate video encoding or disk bloat occurs, and every round's output can be
merged directly into ``dataset.sources`` for subsequent offline runs.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from lerobot.annotation.corrections.arm import Arm
from lerobot.annotation.rebot.build_root import build as build_annotated_rebot_root
from lerobot.annotation.rebot.motion_labels import compute_motion_labels, motion_phrase

logger = logging.getLogger(__name__)

LOOKAHEAD_HORIZON_S = 1.0  # Rubric sections 4 & 5: mistake and quality_high look 1 s ahead


@dataclasses.dataclass
class RoundAnnotationResult:
    """Annotated round root on disk plus per-frame anchor sampling mask and summary telemetry."""

    raw_root: Path
    annotated_root: Path | None
    sample_mask: np.ndarray  # bool[total_kept_frames]
    num_episodes_raw: int
    num_episodes_kept: int
    num_frames_raw: int
    num_frames_kept: int
    num_intervention_frames: int
    num_mistake_frames: int
    num_high_quality_frames: int
    num_mask_eligible_frames: int
    subtasks_seen: list[str]
    warnings: list[str] = dataclasses.field(default_factory=list)
    review_sheet_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_root": str(self.raw_root),
            "annotated_root": str(self.annotated_root) if self.annotated_root is not None else None,
            "num_episodes_raw": self.num_episodes_raw,
            "num_episodes_kept": self.num_episodes_kept,
            "num_frames_raw": self.num_frames_raw,
            "num_frames_kept": self.num_frames_kept,
            "num_intervention_frames": self.num_intervention_frames,
            "intervention_rate": round(
                self.num_intervention_frames / max(1, self.num_frames_kept), 4
            ),
            "num_mistake_frames": self.num_mistake_frames,
            "num_high_quality_frames": self.num_high_quality_frames,
            "num_mask_eligible_frames": self.num_mask_eligible_frames,
            "subtasks_seen": self.subtasks_seen,
            "warnings": list(self.warnings),
            "review_sheet": str(self.review_sheet_path) if self.review_sheet_path is not None else None,
        }


def _verb_class(subtask: str) -> str:
    text = subtask.strip().lower()
    if text.startswith("push in"):
        return "push in"
    if text.startswith("push ") and "off the" in text:
        return "push off"
    if text.startswith("return"):
        return "return home"
    return text.split()[0] if text else "place"


def _fingertip_positions_cm(arm: Arm, joints_deg: np.ndarray) -> np.ndarray:
    """Compute [N, 3] fingertip trajectory in cm in the robot base frame."""
    if len(joints_deg) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    q = np.asarray(joints_deg, dtype=np.float64)
    if q.shape[1] < 7:
        padded = np.zeros((len(q), 7), dtype=np.float64)
        padded[:, : q.shape[1]] = q
        q = padded
    return np.array([arm.gripper.fk(row[:7])[0] for row in q], dtype=np.float64) * 100.0


def _fingertip_speed_cm_s(pts_cm: np.ndarray, fps: float) -> np.ndarray:
    if len(pts_cm) <= 1:
        return np.zeros(len(pts_cm), dtype=np.float64)
    step_cm = np.linalg.norm(np.diff(pts_cm, axis=0), axis=1) * float(fps)
    return np.r_[step_cm, step_cm[-1]]


def reference_speed_cutpoints(
    roots: list[str | Path],
    *,
    min_segments_per_class: int = 30,
) -> dict[str, tuple[float, float]]:
    """Compute frozen [q33, q67] fingertip speed cutpoints (cm/s) per verb class from existing roots."""
    arm = Arm()
    by_class: dict[str, list[float]] = {}
    for raw_root in roots:
        if not raw_root:
            continue
        root = Path(raw_root)
        em_path = root / "meta" / "episode_metadata.parquet"
        info_path = root / "meta" / "info.json"
        if not (em_path.is_file() and info_path.is_file()):
            continue
        try:
            fps = float(json.loads(info_path.read_text()).get("fps", 30))
            em = pd.read_parquet(em_path)
            data_files = sorted((root / "data").rglob("*.parquet"))
            if not data_files or em.empty:
                continue
            df = pd.concat(
                [pd.read_parquet(p, columns=["index", "observation.state"]) for p in data_files],
                ignore_index=True,
            ).sort_values("index")
            q_all = np.stack(df["observation.state"].to_numpy())
        except Exception as exc:
            logger.warning("[ONLINE_ANNOT] Skipping speed reference root %s: %s", root, exc)
            continue

        for seg in em.itertuples():
            f0, f1 = int(seg.from_index), int(seg.to_index)
            if f1 - f0 < 2 or f0 < 0 or f1 > len(q_all):
                continue
            pts = _fingertip_positions_cm(arm, q_all[f0:f1])
            spd = float(_fingertip_speed_cm_s(pts, fps).mean())
            cls = _verb_class(str(seg.subtask))
            by_class.setdefault(cls, []).append(spd)

    cuts: dict[str, tuple[float, float]] = {}
    for cls, vals in by_class.items():
        if len(vals) >= min_segments_per_class:
            q33, q67 = np.quantile(np.asarray(vals, dtype=np.float64), [1.0 / 3.0, 2.0 / 3.0])
            cuts[cls] = (float(q33), float(q67))
    if cuts:
        logger.info(
            "[ONLINE_ANNOT] Loaded speed terciles (cm/s) for %d verb classes: %s",
            len(cuts),
            {k: (round(v[0], 2), round(v[1], 2)) for k, v in sorted(cuts.items())},
        )
    return cuts


def _trim_idle_bounds(
    q: np.ndarray,
    act: np.ndarray,
    tip_speed: np.ndarray,
    is_intervention: np.ndarray,
    *,
    fps: float,
    speed_thr_cm_s: float,
    pad_s: float,
    phase_align: int,
) -> tuple[int, int]:
    """Return [a, b) with a % phase_align == 0 and (b - a) % phase_align == 0."""
    n = len(q)
    if n < phase_align:
        return 0, 0
    arm_cols = min(6, q.shape[1], act.shape[1])
    cmd_lag = np.linalg.norm(act[:, :arm_cols] - q[:, :arm_cols], axis=1)
    smooth_spd = uniform_filter1d(tip_speed, size=min(9, n))
    active = (smooth_spd >= speed_thr_cm_s) | (cmd_lag >= 1.5) | is_intervention
    if not active.any():
        a = 0
        b = (n // phase_align) * phase_align
        return a, b
    pad = max(0, round(pad_s * fps))
    first = max(0, int(np.flatnonzero(active)[0]) - pad)
    last = min(n, int(np.flatnonzero(active)[-1]) + 1 + pad)
    a = (first // phase_align) * phase_align
    b = min(n, last)
    b = a + ((b - a) // phase_align) * phase_align
    if b <= a:
        a = 0
        b = (n // phase_align) * phase_align
    return int(a), int(b)


def _compute_hold_trace(q: np.ndarray, effort: np.ndarray | None) -> np.ndarray:
    """Boolean per-frame gripper hold trace using window_prepare.py torque hysteresis."""
    n = len(q)
    hold = np.zeros(n, dtype=bool)
    if n == 0 or q.shape[1] < 7 or effort is None or effort.shape[1] < 7:
        return hold
    tq = uniform_filter1d(effort[:, 6].astype(np.float64), size=min(5, n))
    on = False
    for i, val in enumerate(tq):
        open_grip = q[i, 6] < -10.0
        thr_on = 0.20 if open_grip else 0.40
        thr_off = 0.10 if open_grip else 0.15
        on = bool(val > (thr_off if on else thr_on))
        hold[i] = on
    return hold


def _detect_gripper_events(
    q: np.ndarray,
    act: np.ndarray,
    effort: np.ndarray | None,
    pts_cm: np.ndarray | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Detect hold_settled onsets, open_onset frames, and closed-jaw low push_onset frames."""
    n = len(q)
    if n == 0 or q.shape[1] < 7 or act.shape[1] < 7:
        return [], [], []
    hold = _compute_hold_trace(q, effort)
    hold_onsets = [int(i) for i in range(n) if hold[i] and (i == 0 or not hold[i - 1])]
    open_onsets: list[int] = []
    grip_cmd = act[:, 6].astype(np.float64)
    if n >= 4:
        d_cmd = np.diff(grip_cmd, prepend=grip_cmd[0])
        for i in range(1, n):
            if d_cmd[i] < -1.5 and grip_cmd[i - 1] > -40.0 and grip_cmd[min(n - 1, i + 3)] < grip_cmd[i - 1] - 4.0:
                if not open_onsets or i - open_onsets[-1] >= 12:
                    open_onsets.append(i)
    push_onsets: list[int] = []
    if pts_cm is not None and len(pts_cm) == n:
        push_mask = (q[:, 6] > -8.0) & (pts_cm[:, 2] < 9.0)
        for s0, s1 in _runs_from_bool(push_mask):
            if s1 - s0 >= 8:
                push_onsets.append(int(s0))
    return hold_onsets, open_onsets, push_onsets


def _build_episode_segments(
    subtasks_slice: list[str],
    q_slice: np.ndarray,
    act_slice: np.ndarray,
    effort_slice: np.ndarray | None,
    *,
    pts_slice: np.ndarray | None = None,
    offset_a: int,
    snap_boundaries: bool,
    snap_max_frames: int,
) -> list[dict[str, Any]]:
    """Compress per-frame subtask strings into contiguous segments [from_index, to_index) in source frame coords."""
    runs: list[list[Any]] = []
    for i, text in enumerate(subtasks_slice):
        if not runs or runs[-1][2] != text:
            runs.append([i, i + 1, text])
        else:
            runs[-1][1] = i + 1

    if snap_boundaries and len(runs) > 1:
        hold_onsets, open_onsets, push_onsets = _detect_gripper_events(q_slice, act_slice, effort_slice, pts_slice)
        for idx in range(len(runs) - 1):
            prev_start, boundary, prev_txt = runs[idx]
            _, next_end, next_txt = runs[idx + 1]
            prev_cls, next_cls = _verb_class(prev_txt), _verb_class(next_txt)
            candidates: list[int] = []
            if prev_cls in {"pick", "grasp", "approach"} and next_cls in {"move", "place"}:
                candidates = hold_onsets
            elif prev_cls in {"move", "adjust"} and next_cls == "release":
                candidates = open_onsets
            elif next_cls == "push in":
                candidates = push_onsets
            elif prev_cls in {"release", "place"} and next_cls in {"pick", "grasp", "approach"} and open_onsets:
                # Rubric section 2: place/release ends ~0.8-1 s (24-30 frames) after open_onset when fingers clear.
                candidates = [min(len(subtasks_slice) - 3, o + 24) for o in open_onsets]
            if not candidates:
                continue
            nearest = min(candidates, key=lambda c: abs(c - boundary))
            if abs(nearest - boundary) <= snap_max_frames and (prev_start + 3) <= nearest <= (next_end - 3):
                runs[idx][1] = nearest
                runs[idx + 1][0] = nearest

    return [
        {
            "from_index": int(offset_a + start),
            "to_index": int(offset_a + end),
            "subtask": str(text),
            "what_happens": "online_round",
        }
        for start, end, text in runs
        if end > start
    ]


def _physical_double_check_episode(
    segments: list[dict[str, Any]],
    q_s: np.ndarray,
    act_s: np.ndarray,
    eff_s: np.ndarray | None,
    *,
    offset_a: int,
    ep_idx: int,
) -> tuple[list[tuple[int, int, str]], np.ndarray, list[str]]:
    """Cross-check console subtask segments against actual physical gripper signals (rubric section 4).

    Returns:
      - physical_mistakes: list of (local_start, local_end, mistake_type) motions
      - untrusted_mask: bool[n_kept] frames whose console label contradicts physical state (masked from sampling)
      - warnings: human-readable discrepancy notes for review.md
    """
    n = len(q_s)
    untrusted = np.zeros(n, dtype=bool)
    if n == 0 or q_s.shape[1] < 7 or act_s.shape[1] < 7 or eff_s is None or eff_s.shape[1] < 7:
        return [], untrusted, []

    hold = _compute_hold_trace(q_s, eff_s)
    phys_mistakes: list[tuple[int, int, str]] = []
    warnings: list[str] = []

    for seg_i, seg in enumerate(segments):
        s0 = int(seg["from_index"] - offset_a)
        s1 = int(seg["to_index"] - offset_a)
        if s1 <= s0:
            continue
        cls = _verb_class(seg["subtask"])
        seg_hold = hold[s0:s1]
        seg_q_grip = q_s[s0:s1, 6]
        seg_cmd_grip = act_s[s0:s1, 6]

        if cls in {"move", "place"}:
            # Reality check 1: 'place/move <piece>' requires an object actually gripped (either torque hold or closed pinch > -14 deg).
            pinched_or_held = seg_hold | (seg_q_grip > -14.0)
            held_frac = float(pinched_or_held.mean())
            if held_frac < 0.15 and (s1 - s0) >= 12:
                untrusted[s0:s1] = True
                warnings.append(
                    f"ep{ep_idx} seg{seg_i} [{s0}:{s1}] {seg['subtask']!r}: gripper open/empty "
                    f"({100.0 * held_frac:.0f}% held, min jaw={seg_q_grip.min():.1f} deg) -> excluded from positive anchors"
                )
            else:
                # Reality check 2: mid-carry slip — hold torque was active for >= 6 frames, then collapsed while
                # gripper stayed commanded closed (> -10 deg) well before the end of 'move'.
                hold_runs = [(r0, r1) for r0, r1 in _runs_from_bool(seg_hold) if (r1 - r0) >= 6]
                for _, r_end in hold_runs:
                    abs_drop = s0 + r_end
                    if abs_drop < s1 - 9 and act_s[min(n - 1, abs_drop + 3), 6] > -10.0 and not hold[min(n - 1, abs_drop + 6)]:
                        m0 = max(s0, abs_drop - 15)
                        phys_mistakes.append((m0, abs_drop + 1, "slip"))
                        warnings.append(
                            f"ep{ep_idx} seg{seg_i} frame {abs_drop}: physical 'slip' detected (hold torque lost while jaws commanded shut)"
                        )

        elif cls in {"pick", "grasp"}:
            # Reality check 3: failed_close inside pick — gripper commanded shut (> -8 deg) for >= 6 frames,
            # then reopened (< -20 deg) inside the same pick segment without holding.
            shut_cmd = seg_cmd_grip > -8.0
            for c0, c1 in _runs_from_bool(shut_cmd):
                if (c1 - c0) >= 6 and c1 < (s1 - s0) - 4:
                    after_q = seg_q_grip[c1 : min(s1 - s0, c1 + 15)]
                    if len(after_q) > 0 and float(after_q.min()) < -20.0 and not bool(seg_hold[c1 : min(s1 - s0, c1 + 15)].any()):
                        phys_mistakes.append((s0 + c0, s0 + c1, "failed_close"))
                        warnings.append(
                            f"ep{ep_idx} seg{seg_i} [{s0 + c0}:{s0 + c1}]: physical 'failed_close' detected (jaws closed & reopened empty)"
                        )

    return phys_mistakes, untrusted, warnings


def _render_round_review_artifacts(
    annotated_root: Path,
    round_dir: Path,
    *,
    warnings: list[str],
    sample_mask: np.ndarray,
) -> Path | None:
    """Write <round_dir>/review/review.md + segments_sheet.jpg (start/mid/end top|wrist strip per segment)."""
    import av
    from PIL import Image, ImageDraw

    review_dir = round_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    meta = annotated_root / "meta"
    info = json.loads((meta / "info.json").read_text())
    em_df = pd.read_parquet(meta / "episode_metadata.parquet")
    eps_df = pd.read_parquet(meta / "episodes" / "chunk-000" / "file-000.parquet").set_index("episode_index")
    mk_df = pd.read_parquet(meta / "mistakes.parquet")
    spd_df = pd.read_parquet(meta / "speed_level.parquet")
    ol_path = meta / "online_labels.parquet"
    ol_df = pd.read_parquet(ol_path) if ol_path.is_file() else None
    data_df = pd.concat([pd.read_parquet(p) for p in sorted((annotated_root / "data").rglob("*.parquet"))], ignore_index=True).sort_values("index")
    q_all = np.stack(data_df["observation.state"].to_numpy())
    eff_all = np.stack(data_df["observation.effort"].to_numpy()) if "observation.effort" in data_df.columns else None

    vkeys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    top_key = next((k for k in vkeys if "top" in k or "external" in k), vkeys[0] if vkeys else None)
    wrist_key = next((k for k in vkeys if "wrist" in k), vkeys[-1] if vkeys else None)

    md_lines = [
        f"# Round Review — `{round_dir.name}`",
        "",
        f"- **Annotated root:** `{annotated_root}`",
        f"- **Episodes:** {len(eps_df)} | **Total frames:** {len(data_df)} | **Sampleable frames:** {int(sample_mask.sum())}",
        "",
    ]
    if warnings:
        md_lines.extend(["## Physical Double-Check Warnings", ""])
        for w in warnings:
            md_lines.append(f"- ⚠️ {w}")
        md_lines.append("")

    md_lines.extend(
        [
            "## Segments (snapped to physical gripper events)",
            "",
            "| ep | global frames | dur (s) | subtask | speed | teleop % | quality | eligible % |",
            "|---:|:---|---:|:---|:---|---:|:---|---:|",
        ]
    )

    fps = float(info.get("fps", 30))
    rows_imgs: list[Image.Image] = []
    thumb_w, thumb_h = 220, 165

    def _decode_ep_frames(vkey: str | None, ep_row, local_frames: list[int]) -> dict[int, np.ndarray]:
        if vkey is None:
            return {}
        prefix = f"videos/{vkey}"
        c_idx, f_idx = int(ep_row[f"{prefix}/chunk_index"]), int(ep_row[f"{prefix}/file_index"])
        t0 = float(ep_row[f"{prefix}/from_timestamp"])
        vpath = annotated_root / prefix / f"chunk-{c_idx:03d}" / f"file-{f_idx:03d}.mp4"
        if not vpath.is_file() or not local_frames:
            return {}
        wanted = set(local_frames)
        max_f = max(wanted)
        out_f: dict[int, np.ndarray] = {}
        try:
            with av.open(str(vpath)) as container:
                stream = container.streams.video[0]
                if t0 > 0.5:
                    container.seek(int(max(0.0, t0 - 0.5) / stream.time_base), stream=stream)
                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    idx_local = round((float(frame.pts * stream.time_base) - t0) * fps)
                    if idx_local in wanted and idx_local not in out_f:
                        out_f[idx_local] = frame.to_ndarray(format="rgb24")
                    if idx_local >= max_f and len(out_f) == len(wanted):
                        break
        except Exception as exc:
            logger.debug("[ONLINE_ANNOT] Review frame decode skipped on %s: %s", vpath, exc)
        return out_f

    for ep_idx, ep_segs in em_df.groupby("episode_index"):
        ep_row = eps_df.loc[ep_idx]
        ep_off = int(ep_row["dataset_from_index"])
        wanted_locals: set[int] = set()
        seg_picks: list[tuple[Any, list[int]]] = []
        for seg in ep_segs.itertuples():
            f0, f1 = int(seg.from_index), int(seg.to_index)
            l0, l1 = f0 - ep_off, max(f0 - ep_off, f1 - 1 - ep_off)
            lmid = (l0 + l1) // 2
            picks = [l0, lmid, l1]
            wanted_locals.update(picks)
            seg_picks.append((seg, picks))

        top_frames = _decode_ep_frames(top_key, ep_row, sorted(wanted_locals))
        wrist_frames = _decode_ep_frames(wrist_key, ep_row, sorted(wanted_locals))

        for seg, picks in seg_picks:
            f0, f1 = int(seg.from_index), int(seg.to_index)
            dur_s = (f1 - f0) / max(1.0, fps)
            spd_match = spd_df[(spd_df["episode_index"] == ep_idx) & (spd_df["from_index"] == f0)]
            spd_lbl = str(spd_match["level"].iloc[0]) if len(spd_match) else "-"
            int_pct = (
                100.0 * float(ol_df.iloc[f0:f1]["is_intervention"].mean())
                if (ol_df is not None and f1 <= len(ol_df))
                else 0.0
            )
            has_mk = bool(((mk_df["episode_index"] == ep_idx) & (mk_df["from_index"] < f1) & (mk_df["to_index"] > f0)).any())
            qual_lbl = "MISTAKE" if has_mk else ("high" if int(seg.quality) == 5 else "std")
            elig_pct = 100.0 * float(sample_mask[f0:f1].mean()) if f1 <= len(sample_mask) else 0.0
            md_lines.append(
                f"| {ep_idx} | `{f0}..{f1}` | {dur_s:.1f} | {seg.subtask} | {spd_lbl} | "
                f"{int_pct:.0f}% | {qual_lbl} | {elig_pct:.0f}% |"
            )

            # Build 1 horizontal row strip: header bar + 3 columns (START, MID, END), each showing (top | wrist).
            row_w = 3 * (2 * thumb_w + 8) + 16
            row_h = thumb_h + 36
            strip = Image.new("RGB", (row_w, row_h), (24, 26, 30))
            draw = ImageDraw.Draw(strip)
            badge_color = (220, 70, 70) if (has_mk or elig_pct < 10.0) else ((80, 200, 120) if int_pct > 0 else (110, 170, 240))
            header = (
                f"ep{ep_idx} [{f0}:{f1}] ({dur_s:.1f}s) | {seg.subtask} | "
                f"teleop={int_pct:.0f}% | {qual_lbl} | train_mask={elig_pct:.0f}%"
            )
            draw.rectangle([0, 0, row_w, 26], fill=(38, 42, 48))
            draw.rectangle([0, 0, 8, 26], fill=badge_color)
            draw.text((14, 6), header[:135], fill=(240, 242, 245))

            for col_i, (tag, l_idx) in enumerate(zip(("START", "MID", "END"), picks, strict=True)):
                g_idx = min(len(q_all) - 1, ep_off + l_idx)
                x0 = 8 + col_i * (2 * thumb_w + 8)
                for cam_j, (cname, fmap) in enumerate((("top", top_frames), ("wrist", wrist_frames))):
                    arr = fmap.get(l_idx)
                    tile = (
                        Image.fromarray(arr).resize((thumb_w, thumb_h))
                        if arr is not None
                        else Image.new("RGB", (thumb_w, thumb_h), (50, 50, 55))
                    )
                    strip.paste(tile, (x0 + cam_j * thumb_w, 30))
                grip_deg = float(q_all[g_idx, 6]) if q_all.shape[1] >= 7 else 0.0
                grip_tq = float(eff_all[g_idx, 6]) if (eff_all is not None and eff_all.shape[1] >= 7) else 0.0
                draw.text(
                    (x0 + 4, 32),
                    f"{tag} f={g_idx} grip={grip_deg:.0f}d tq={grip_tq:.2f}",
                    fill=(255, 235, 120),
                )
            rows_imgs.append(strip)

    (review_dir / "review.md").write_text("\n".join(md_lines) + "\n")
    sheet_path: Path | None = None
    if rows_imgs:
        total_h = sum(im.height for im in rows_imgs)
        max_w = max(im.width for im in rows_imgs)
        canvas = Image.new("RGB", (max_w, total_h), (18, 20, 24))
        y = 0
        for im in rows_imgs:
            canvas.paste(im, (0, y))
            y += im.height
        sheet_path = review_dir / "segments_sheet.jpg"
        canvas.save(sheet_path, quality=88)
    return sheet_path


def _runs_from_bool(mask: np.ndarray) -> list[tuple[int, int]]:
    if len(mask) == 0 or not mask.any():
        return []
    padded = np.r_[False, mask.astype(bool), False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2], strict=True) if e > s]


def annotate_online_round(
    raw_root: str | Path,
    annotated_root: str | Path,
    *,
    cfg,
    reference_speed_cuts: dict[str, tuple[float, float]] | None = None,
    excluded_episodes: set[int] | None = None,
    phase_align: int = 3,
) -> RoundAnnotationResult:
    """Build ``annotated_root`` + anchor ``sample_mask`` from a finalized ``OnlineEpisodeRecorder`` root."""
    raw_root = Path(raw_root).resolve()
    annotated_root = Path(annotated_root).resolve()
    excluded = set(excluded_episodes or ())
    rounds_cfg = cfg.online_rounds
    policy_cfg = cfg.policy

    info_path = raw_root / "meta" / "info.json"
    if not info_path.is_file():
        return RoundAnnotationResult(
            raw_root=raw_root,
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

    info = json.loads(info_path.read_text())
    fps = float(info.get("fps", getattr(cfg.env, "fps", 30)))
    horizon_frames = max(1, round(LOOKAHEAD_HORIZON_S * fps))
    mistake_lead_frames = max(1, round(float(rounds_cfg.mistake_lead_s) * fps))
    post_int_frames = max(0, round(float(rounds_cfg.post_intervention_s) * fps))
    snap_max_frames = max(1, round(float(rounds_cfg.snap_max_s) * fps))
    chunk_size = int(getattr(policy_cfg, "chunk_size", getattr(policy_cfg, "n_action_steps", 60)))
    image_stride = int(getattr(policy_cfg, "image_stride", 1))
    align = max(phase_align, image_stride)
    if align % 3 != 0 and phase_align == 3:
        align = int(np.lcm(align, 3))
    min_ep_frames = max(align, chunk_size + align)

    data_files = sorted((raw_root / "data").rglob("*.parquet"))
    if not data_files:
        return RoundAnnotationResult(
            raw_root=raw_root,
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

    raw_df = pd.concat([pd.read_parquet(p) for p in data_files], ignore_index=True).sort_values(
        ["episode_index", "frame_index"]
    )
    ep_meta = pd.concat(
        [pd.read_parquet(p) for p in sorted((raw_root / "meta" / "episodes").rglob("*.parquet"))],
        ignore_index=True,
    ).set_index("episode_index")
    ol_path = raw_root / "meta" / "online_labels.parquet"
    ol_df = pd.read_parquet(ol_path) if ol_path.is_file() else None

    eval_subtasks = list(getattr(policy_cfg, "eval_subtasks", None) or [])
    fallback_subtask = eval_subtasks[0] if eval_subtasks else str(getattr(policy_cfg, "task", "complete the task"))
    fallback_task = str(getattr(policy_cfg, "task", "build on the green board"))
    default_speed = str(getattr(policy_cfg, "eval_speed", "neutral"))
    if default_speed == "slow":
        default_speed = "low"
    elif default_speed == "normal":
        default_speed = "neutral"
    if default_speed not in {"low", "neutral", "fast"}:
        default_speed = "neutral"

    arm = Arm()
    speed_cuts = reference_speed_cuts or {}

    build_rows: list[dict[str, Any]] = []
    seg_qualities: list[int] = []
    per_ep_motion_runs: list[dict[str, Any]] = []
    per_ep_speed_rows: list[dict[str, Any]] = []
    per_ep_high_runs: list[dict[str, Any]] = []
    per_ep_qual_runs: list[dict[str, Any]] = []
    per_ep_sub_rows: list[dict[str, Any]] = []
    per_ep_sample_masks: list[np.ndarray] = []

    raw_episodes = sorted(int(e) for e in raw_df["episode_index"].unique())
    num_frames_raw = int(len(raw_df))
    total_int_frames = 0
    total_mistake_frames = 0
    total_high_frames = 0
    subtasks_seen_set: set[str] = set()
    all_warnings: list[str] = []

    for sep in raw_episodes:
        if sep in excluded:
            logger.info("[ONLINE_ANNOT] Skipping operator-discarded episode %d.", sep)
            continue
        ep_df = raw_df[raw_df["episode_index"] == sep].sort_values("frame_index").reset_index(drop=True)
        n_raw = len(ep_df)
        if n_raw < min_ep_frames:
            logger.info(
                "[ONLINE_ANNOT] Skipping short episode %d (%d frames < min %d).", sep, n_raw, min_ep_frames
            )
            continue

        q = np.stack(ep_df["observation.state"].to_numpy()).astype(np.float64)
        act = np.stack(ep_df["action"].to_numpy()).astype(np.float64)
        effort = (
            np.stack(ep_df["observation.effort"].to_numpy()).astype(np.float64)
            if "observation.effort" in ep_df.columns
            else None
        )

        if ol_df is not None:
            ol_ep = ol_df[ol_df["episode_index"] == sep].sort_values("frame_index")
        else:
            ol_ep = pd.DataFrame()

        if len(ol_ep) == n_raw:
            is_int_full = ol_ep["is_intervention"].to_numpy(dtype=bool)
            sub_col = "subtask" if "subtask" in ol_ep.columns else "recorded_subtask"
            raw_subs = [str(s).strip() if pd.notna(s) and str(s).strip() else fallback_subtask for s in ol_ep[sub_col]]
            truncated = bool(ol_ep["truncated"].any()) if "truncated" in ol_ep.columns else False
            if "episode_success" in ol_ep.columns:
                ep_succeeded = bool(ol_ep["episode_success"].iloc[-1]) and not truncated
            else:
                ep_succeeded = not truncated
        else:
            is_int_full = np.zeros(n_raw, dtype=bool)
            raw_subs = [fallback_subtask] * n_raw
            ep_succeeded = True

        if not ep_succeeded:
            if rounds_cfg.terminated_episode_policy == "skip":
                logger.info("[ONLINE_ANNOT] Skipping terminated episode %d (policy='skip').", sep)
                continue
            if rounds_cfg.terminated_episode_policy == "interventions_only" and not is_int_full.any():
                logger.info(
                    "[ONLINE_ANNOT] Skipping terminated episode %d with 0 human intervention frames.", sep
                )
                continue

        pts_full = _fingertip_positions_cm(arm, q)
        spd_full = _fingertip_speed_cm_s(pts_full, fps)

        if rounds_cfg.trim_idle_ends:
            a, b = _trim_idle_bounds(
                q,
                act,
                spd_full,
                is_int_full,
                fps=fps,
                speed_thr_cm_s=float(rounds_cfg.idle_speed_cm_s),
                pad_s=float(rounds_cfg.idle_pad_s),
                phase_align=align,
            )
        else:
            a = 0
            b = (n_raw // align) * align

        n_kept = b - a
        if n_kept < min_ep_frames:
            logger.info(
                "[ONLINE_ANNOT] Skipping episode %d after idle trim (%d frames < min %d).",
                sep,
                n_kept,
                min_ep_frames,
            )
            continue

        new_ep_idx = len(build_rows)
        q_s = q[a:b]
        act_s = act[a:b]
        eff_s = effort[a:b] if effort is not None else None
        pts_s = pts_full[a:b]
        spd_s = spd_full[a:b]
        is_int_s = is_int_full[a:b]
        subs_s = raw_subs[a:b]
        total_int_frames += int(is_int_s.sum())

        segments = _build_episode_segments(
            subs_s,
            q_s,
            act_s,
            eff_s,
            pts_slice=pts_s,
            offset_a=a,
            snap_boundaries=bool(rounds_cfg.snap_gripper_boundaries),
            snap_max_frames=snap_max_frames,
        )
        for seg in segments:
            subtasks_seen_set.add(seg["subtask"])

        # Physical double-check ("the source of truth is what actually happens").
        if bool(getattr(rounds_cfg, "physical_double_check", True)):
            phys_mistakes, untrusted_mask, ep_warnings = _physical_double_check_episode(
                segments,
                q_s,
                act_s,
                eff_s,
                offset_a=a,
                ep_idx=new_ep_idx,
            )
            for w in ep_warnings:
                logger.warning("[ONLINE_ANNOT] %s", w)
            all_warnings.extend(ep_warnings)
        else:
            phys_mistakes, untrusted_mask = [], np.zeros(n_kept, dtype=bool)

        # Autonomous drift immediately preceding a human takeover (False -> True inside the kept window)
        # plus physical failed_close / mid-carry slip events detected from gripper state & torque.
        mistake_motion = np.zeros(n_kept, dtype=bool)
        mistake_label = np.zeros(n_kept, dtype=bool)
        mistake_type_by_frame: dict[int, str] = {}
        for i in range(1, n_kept):
            if is_int_s[i] and not is_int_s[i - 1]:
                m_start = max(0, i - mistake_lead_frames)
                mistake_motion[m_start:i] = True
                l_start = max(0, m_start - horizon_frames)
                mistake_label[l_start:i] = True
                for f_i in range(l_start, i):
                    mistake_type_by_frame[f_i] = "intervention_takeover"
        for pm0, pm1, pm_type in phys_mistakes:
            pm0_c, pm1_c = max(0, pm0), min(n_kept, pm1)
            if pm1_c > pm0_c:
                mistake_motion[pm0_c:pm1_c] = True
                l_start = max(0, pm0_c - horizon_frames)
                mistake_label[l_start:pm1_c] = True
                for f_i in range(l_start, pm1_c):
                    mistake_type_by_frame.setdefault(f_i, pm_type)
        total_mistake_frames += int(mistake_label.sum())

        mistakes_src = [
            {
                "from_index": int(a + s0),
                "to_index": int(a + s1),
                "type": mistake_type_by_frame.get(s0, "intervention_takeover"),
                "what_happens": "online physical/intervention mistake check",
            }
            for s0, s1 in _runs_from_bool(mistake_label)
        ]

        # Base frame quality before 1 s look-ahead:
        # - Succeeded episode (key 1): human interventions + clean non-mistake autonomous stretches are high.
        # - Terminated episode (key 0): only human intervention frames (unless terminated_episode_policy == 'all').
        if ep_succeeded or rounds_cfg.terminated_episode_policy == "all":
            base_high = (~mistake_motion) & (~untrusted_mask)
        else:
            base_high = is_int_s & (~mistake_motion) & (~untrusted_mask)

        high_frame = np.zeros(n_kept, dtype=bool)
        for f in range(n_kept):
            end_f = min(n_kept, f + horizon_frames + 1)
            high_frame[f] = bool(base_high[f:end_f].all()) and not bool(mistake_label[f])
        total_high_frames += int(high_frame.sum())

        for seg in segments:
            s_loc0 = seg["from_index"] - a
            s_loc1 = seg["to_index"] - a
            seg_has_mistake = bool(mistake_label[s_loc0:s_loc1].any())
            seg_is_high = bool(base_high[s_loc0:s_loc1].all()) and not seg_has_mistake
            seg_qualities.append(5 if seg_is_high else -1)

            seg_v = spd_s[s_loc0:s_loc1]
            mov_v = seg_v[seg_v >= 0.5]
            seg_mean_spd = float(mov_v.mean()) if len(mov_v) else float(seg_v.mean())
            cls = _verb_class(seg["subtask"])
            if cls in speed_cuts:
                lvl = ("low", "neutral", "fast")[int(np.searchsorted(speed_cuts[cls], seg_mean_spd))]
            else:
                lvl = default_speed
            per_ep_speed_rows.append(
                {
                    "episode_index": new_ep_idx,
                    "from_index": int(s_loc0),
                    "to_index": int(s_loc1),
                    "level": lvl,
                }
            )

        for h0, h1 in _runs_from_bool(high_frame):
            per_ep_high_runs.append(
                {"episode_index": new_ep_idx, "from_index": int(h0), "to_index": int(h1), "high": True}
            )
        if n_kept > 0:
            q_frame_arr = [
                "bad" if bool(mistake_label[i]) else ("high" if bool(high_frame[i]) else "neutral")
                for i in range(n_kept)
            ]
            q_start = 0
            for i in range(1, n_kept + 1):
                if i == n_kept or q_frame_arr[i] != q_frame_arr[q_start]:
                    per_ep_qual_runs.append(
                        {
                            "episode_index": new_ep_idx,
                            "from_index": int(q_start),
                            "to_index": int(i),
                            "level": q_frame_arr[q_start],
                        }
                    )
                    q_start = i

        # Deterministic 3D FK motion labels (rubric section 3.1).
        signs = compute_motion_labels(pts_s)[3]
        if len(signs) > 0:
            run_start = 0
            for i in range(1, n_kept + 1):
                if i == n_kept or not np.array_equal(signs[i], signs[run_start]):
                    fb_v, lr_v, ud_v = (int(signs[run_start, 0]), int(signs[run_start, 1]), int(signs[run_start, 2]))
                    per_ep_motion_runs.append(
                        {
                            "episode_index": new_ep_idx,
                            "from_index": int(run_start),
                            "to_index": int(i),
                            "fb": fb_v,
                            "lr": lr_v,
                            "ud": ud_v,
                            "motion": motion_phrase((fb_v, lr_v, ud_v)),
                        }
                    )
                    run_start = i

        per_ep_sub_rows.append(
            {
                "episode_index": new_ep_idx,
                "unit_index": 0,
                "from_index": 0,
                "to_index": int(n_kept),
                "piece": "",
                "target_coords": "",
                "outcome": "success" if ep_succeeded else "mistake",
                "placed": bool(ep_succeeded),
                "had_mistake": bool(mistake_label.any()) or not ep_succeeded,
                "mistake_types": "intervention_takeover" if mistake_label.any() else "",
                "note": "online_round",
            }
        )

        # Per-frame anchor sampling eligibility mask for the live online ReplayBuffer.
        int_dilated = is_int_s.copy()
        if post_int_frames > 0 and is_int_s.any():
            for _, i_end in _runs_from_bool(is_int_s):
                tail_end = min(n_kept, i_end + post_int_frames)
                for f_tail in range(i_end, tail_end):
                    if mistake_label[f_tail]:
                        break
                    int_dilated[f_tail] = True

        if rounds_cfg.sample_filter == "all":
            ep_mask = np.ones(n_kept, dtype=bool)
        elif rounds_cfg.sample_filter == "interventions_only":
            ep_mask = int_dilated & (~mistake_label) & (~untrusted_mask)
        else:  # "clean_and_interventions"
            if ep_succeeded:
                ep_mask = (~mistake_label) & (~untrusted_mask)
            else:
                ep_mask = int_dilated & (~mistake_label) & (~untrusted_mask)
        per_ep_sample_masks.append(ep_mask)

        ep_tasks = ep_meta.loc[sep, "tasks"] if sep in ep_meta.index and "tasks" in ep_meta.columns else None
        if isinstance(ep_tasks, (list, tuple, np.ndarray)) and len(ep_tasks) > 0:
            task_str = str(ep_tasks[0])
        else:
            task_str = fallback_task

        build_rows.append(
            {
                "source": str(raw_root),
                "episode": int(sep),
                "key": f"{raw_root.parent.name}_ep{sep:02d}",
                "frames": int(n_raw),
                "keep": [int(a), int(b)],
                "cuts": [],
                "task": task_str,
                "segments": segments,
                "mistakes": mistakes_src,
                "provenance": {
                    "kind": "online_round",
                    "episode_succeeded": bool(ep_succeeded),
                    "intervention_frames": int(is_int_s.sum()),
                },
            }
        )

    if not build_rows:
        return RoundAnnotationResult(
            raw_root=raw_root,
            annotated_root=None,
            sample_mask=np.zeros(0, dtype=bool),
            num_episodes_raw=len(raw_episodes),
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
    build_annotated_rebot_root(build_rows, annotated_root, split="train", annotator="online_rounds_auto")

    meta_dir = annotated_root / "meta"
    em_path = meta_dir / "episode_metadata.parquet"
    em_df = pd.read_parquet(em_path)
    em_df["quality"] = np.asarray(seg_qualities, dtype=np.int64)
    em_df.to_parquet(em_path, index=False)

    new_eps = pd.read_parquet(meta_dir / "episodes" / "chunk-000" / "file-000.parquet").set_index("episode_index")
    ep_offsets = {int(ep_i): int(new_eps.loc[ep_i, "dataset_from_index"]) for ep_i in new_eps.index}

    def _shift_and_write(rows_list: list[dict[str, Any]], filename: str, schema_types: dict[str, str]) -> None:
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
    _shift_and_write(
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

    sample_mask = np.concatenate(per_ep_sample_masks, axis=0)
    review_sheet_path = None
    if bool(getattr(rounds_cfg, "write_review_sheet", True)):
        try:
            review_sheet_path = _render_round_review_artifacts(
                annotated_root,
                raw_root.parent,
                warnings=all_warnings,
                sample_mask=sample_mask,
            )
        except Exception as exc:
            logger.warning("[ONLINE_ANNOT] Could not render review sheet for %s: %s", annotated_root, exc)

    result = RoundAnnotationResult(
        raw_root=raw_root,
        annotated_root=annotated_root,
        sample_mask=sample_mask,
        num_episodes_raw=len(raw_episodes),
        num_episodes_kept=len(build_rows),
        num_frames_raw=num_frames_raw,
        num_frames_kept=int(len(sample_mask)),
        num_intervention_frames=total_int_frames,
        num_mistake_frames=total_mistake_frames,
        num_high_quality_frames=total_high_frames,
        num_mask_eligible_frames=int(sample_mask.sum()),
        subtasks_seen=sorted(subtasks_seen_set),
        warnings=all_warnings,
        review_sheet_path=review_sheet_path,
    )
    (raw_root.parent / "annotation_summary.json").write_text(json.dumps(result.to_dict(), indent=2))
    return result


def maybe_run_annotation_gate(
    result: RoundAnnotationResult,
    *,
    round_dir: Path,
    cfg,
    shutdown_event=None,
) -> RoundAnnotationResult:
    """Support ``annotation_mode`` in {'auto', 'pause', 'command'} before buffer ingestion."""
    mode = cfg.online_rounds.annotation_mode
    if mode == "auto" or result.annotated_root is None:
        return result

    if mode == "command":
        cmd = str(cfg.online_rounds.annotation_command).format(
            raw_root=str(result.raw_root),
            annotated_root=str(result.annotated_root),
            round_dir=str(round_dir),
        )
        logger.info("[ONLINE_ANNOT] Running external annotation command: %s", cmd)
        subprocess.run(cmd, shell=True, check=True)
    elif mode == "pause":
        ready_file = round_dir / "READY"
        if ready_file.exists():
            ready_file.unlink()
        logger.info(
            "[ONLINE_ANNOT] Paused for annotation review at %s (annotated root: %s). "
            "Edit/replace annotated_dataset if needed, then touch %s (or press Enter if interactive) to start training.",
            round_dir,
            result.annotated_root,
            ready_file,
        )
        if sys.stdin is not None and sys.stdin.isatty():
            import select
            import time

            while not ready_file.exists():
                if shutdown_event is not None and shutdown_event.is_set():
                    return result
                readable, _, _ = select.select([sys.stdin], [], [], 0.25)
                if readable:
                    _ = sys.stdin.readline()
                    break
                time.sleep(0.1)
        else:
            import time

            while not ready_file.exists():
                if shutdown_event is not None and shutdown_event.is_set():
                    return result
                time.sleep(0.5)

    # Re-read frame count and mistake mask in case external review edited annotated_root.
    info = json.loads((result.annotated_root / "meta" / "info.json").read_text())
    n_total = int(info["total_frames"])
    mistakes_df = pd.read_parquet(result.annotated_root / "meta" / "mistakes.parquet")
    mistake_flags = np.zeros(n_total, dtype=bool)
    for row in mistakes_df.itertuples():
        mistake_flags[int(row.from_index) : int(row.to_index)] = True
    if len(result.sample_mask) == n_total and mode != "command":
        new_mask = result.sample_mask & (~mistake_flags) if cfg.online_rounds.sample_filter != "all" else np.ones(n_total, dtype=bool)
    else:
        new_mask = np.ones(n_total, dtype=bool) if cfg.online_rounds.sample_filter == "all" else (~mistake_flags)
    return dataclasses.replace(
        result,
        num_frames_kept=n_total,
        num_mistake_frames=int(mistake_flags.sum()),
        num_mask_eligible_frames=int(new_mask.sum()),
        sample_mask=new_mask,
    )


def export_session_dataset_and_snippet(
    annotated_roots: list[Path],
    *,
    output_dir: Path,
    job_name: str,
    merge_dataset: bool = True,
) -> Path | None:
    """Write ``sources_snippet.yaml`` and optionally merge all round roots into ``online_dataset_annotated``."""
    valid_roots = [Path(r).resolve() for r in annotated_roots if Path(r).is_dir()]
    if not valid_roots:
        return None

    rounds_dir = output_dir / "online_rounds"
    rounds_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = (output_dir / "online_dataset_annotated").resolve()

    if merge_dataset:
        if merged_dir.exists() or merged_dir.is_symlink():
            if merged_dir.is_symlink() or merged_dir.is_file():
                merged_dir.unlink()
            else:
                shutil.rmtree(merged_dir)
        if len(valid_roots) == 1:
            def _link_or_copy(src: str, dst: str) -> None:
                if src.endswith((".mp4", ".png")):
                    try:
                        os.link(src, dst)
                        return
                    except OSError:
                        pass
                shutil.copy2(src, dst)

            shutil.copytree(valid_roots[0], merged_dir, copy_function=_link_or_copy)
        else:
            env = dict(os.environ)
            existing_pp = env.get("PYTHONPATH", "")
            py_entries = [p for p in sys.path if p]
            if existing_pp:
                py_entries.append(existing_pp)
            env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(py_entries))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "lerobot.annotation.rebot.merge_roots",
                    *[str(r) for r in valid_roots],
                    "--out",
                    str(merged_dir),
                ],
                check=True,
                env=env,
            )

    lines = [
        f"# Online rounds recorded by {job_name} — paste under dataset.sources in config_rl.yaml for your next run:",
    ]
    if merge_dataset and merged_dir.is_dir():
        total_frames = int(json.loads((merged_dir / "meta" / "info.json").read_text())["total_frames"])
        lines.extend(
            [
                f"  - name: {job_name}_online",
                f"    root: {merged_dir}",
                f"    weight: {total_frames}",
                "    sampling_group: internal",
                "",
                "# (Per-round breakdown if you prefer individual round roots):",
            ]
        )
    for idx, r in enumerate(valid_roots, start=1):
        frames_i = int(json.loads((r / "meta" / "info.json").read_text())["total_frames"])
        lines.extend(
            [
                f"# - name: {job_name}_r{idx:02d}",
                f"#   root: {r}",
                f"#   weight: {frames_i}",
                "#   sampling_group: internal",
            ]
        )
    snippet_path = rounds_dir / "sources_snippet.yaml"
    snippet_path.write_text("\n".join(lines) + "\n")
    logger.info("[ONLINE_ANNOT] Updated next-run dataset snippet -> %s", snippet_path)
    return merged_dir if (merge_dataset and merged_dir.is_dir()) else None
