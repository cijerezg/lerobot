"""Structural and Lego-coordinate validator for a single window's labels.json (annotation_rubric.md section 2.1).

    uv run python -m lerobot.annotation.rebot.validate_window_labels <work>/<window> [--lego]

Exits 0 with "OK <window>" if valid, or exits 1 printing every violation so an annotating agent can fix labels.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

VALID_CLASSES = {"approach", "grasp", "move", "release", "adjust", "push in", "reposition", "return home"}
VALID_MISTAKES = {"failed_close", "ejected", "slip", "drop", "knock", "other"}
MOVE_RE = re.compile(
    r"^move (?P<piece>.+?) to \((?P<x1>-?\d+),\s*(?P<y1>-?\d+)\)-\((?P<x2>-?\d+),\s*(?P<y2>-?\d+)\)"
    r"(?: open \((?P<xo>-?\d+),\s*(?P<yo>-?\d+)\))?"
    r"(?: (?P<layer>on top of [a-z0-9 x-]+|(?:second|third|fourth|fifth|sixth) layer))?$"
)
DIM_RE = re.compile(r"\b(\d+)x(\d+)\b")
HYPHEN_COMPASS_RE = re.compile(r"\b(?:north|south)-(?:east|west)\b")


def validate_window(win_dir: Path, lego: bool = True) -> list[str]:
    errors: list[str] = []
    w_path = win_dir / "window.json"
    l_path = win_dir / "labels.json"
    if not w_path.exists():
        return [f"Missing {w_path}"]
    if not l_path.exists():
        return [f"Missing {l_path}"]
    win = json.loads(w_path.read_text())
    try:
        doc = json.loads(l_path.read_text())
    except Exception as exc:
        return [f"Invalid JSON in {l_path}: {exc}"]

    w_start, w_end = int(win["start"]), int(win["end"])
    segs = doc.get("segments")
    if not isinstance(segs, list) or not segs:
        return ["'segments' must be a non-empty list"]

    segs = sorted(segs, key=lambda s: s.get("start", -1))
    if segs[0].get("start") != w_start:
        errors.append(f"First segment start {segs[0].get('start')} != window start {w_start}")
    if segs[-1].get("end") != w_end:
        errors.append(f"Last segment end {segs[-1].get('end')} != window end {w_end}")

    for i, s in enumerate(segs):
        a, b = s.get("start"), s.get("end")
        cls = s.get("class")
        sub = str(s.get("subtask", "")).strip()
        qual = s.get("quality")
        checks = s.get("checks")
        if not isinstance(a, int) or not isinstance(b, int) or a >= b:
            errors.append(f"Segment {i} invalid range [{a}, {b})")
        if i > 0 and a != segs[i - 1].get("end"):
            errors.append(f"Gap/overlap between segment {i-1} end {segs[i-1].get('end')} and segment {i} start {a}")
        if cls not in VALID_CLASSES:
            errors.append(f"Segment {i} invalid class {cls!r}; allowed: {sorted(VALID_CLASSES)}")
        if qual not in ("high", None):
            errors.append(f"Segment {i} quality must be 'high' or null, got {qual!r}")
        if not isinstance(checks, dict) or not {"centred_in_wrist_view", "decisive", "first_close_held"} <= set(checks):
            errors.append(f"Segment {i} missing required 'checks' keys (centred_in_wrist_view, decisive, first_close_held)")
        if not str(s.get("evidence", "")).strip():
            errors.append(f"Segment {i} ({sub!r}) must have non-empty 'evidence'")

        if lego:
            if cls in ("approach", "grasp"):
                if not sub.startswith(f"{cls} "):
                    errors.append(f"Segment {i} subtask {sub!r} must start with '{cls} '")
                if HYPHEN_COMPASS_RE.search(sub):
                    errors.append(
                        f"Segment {i} ({sub!r}): use single-word compass directions (northwest, northeast, southwest, southeast)"
                    )
                dm = DIM_RE.search(sub)
                if dm:
                    w_dim, l_dim = int(dm.group(1)), int(dm.group(2))
                    is_corner = "corner" in sub
                    has_side = sub.endswith(" along long side") or sub.endswith(" along short side")
                    if w_dim != l_dim and not is_corner and not has_side:
                        errors.append(
                            f"Segment {i} ({sub!r}): rectangular {w_dim}x{l_dim} piece must end with 'along long side' or 'along short side'"
                        )
                    if (w_dim == l_dim or is_corner) and has_side:
                        errors.append(
                            f"Segment {i} ({sub!r}): square/corner {w_dim}x{l_dim} piece should NOT have 'along long/short side'"
                        )
            elif cls == "move":
                m = MOVE_RE.match(sub)
                if not m:
                    errors.append(
                        f"Segment {i} move subtask {sub!r} must match 'move <piece> to (x1, y1)-(x2, y2)[ open (xo, yo)][ on top of <piece> | second..sixth layer]'"
                    )
                else:
                    x1, y1, x2, y2 = (int(m.group(k)) for k in ("x1", "y1", "x2", "y2"))
                    overlaps_board = x1 <= x2 and y1 <= y2 and x2 >= 0 and x1 <= 15 and y2 >= 0 and y1 <= 7
                    within_overhang = -2 <= x1 <= x2 <= 17 and -2 <= y1 <= y2 <= 9
                    if not (overlaps_board and within_overhang):
                        errors.append(
                            f"Segment {i} ({sub!r}): coordinates ({x1}, {y1})-({x2}, {y2}) out of bounds (must overlap 0..15 x 0..7 with at most 2-stud overhang)"
                        )
                    piece = m.group("piece")
                    dm = DIM_RE.search(piece)
                    if dm:
                        pw, pl = sorted((int(dm.group(1)), int(dm.group(2))))
                        sw, sl = sorted((x2 - x1 + 1, y2 - y1 + 1))
                        if (pw, pl) != (sw, sl):
                            errors.append(
                                f"Segment {i} ({sub!r}): piece {piece!r} is {pw}x{pl}, but ({x1}, {y1})-({x2}, {y2}) spans {x2-x1+1}x{y2-y1+1} studs!"
                            )
                    if "corner" in piece:
                        if m.group("xo") is None:
                            errors.append(f"Segment {i} ({sub!r}): corner piece move must include 'open (xo, yo)'")
                        else:
                            xo, yo = int(m.group("xo")), int(m.group("yo"))
                            if (xo, yo) not in {(x1, y1), (x1, y2), (x2, y1), (x2, y2)}:
                                errors.append(f"Segment {i} ({sub!r}): open ({xo}, {yo}) must be one of the 4 corners of ({x1}, {y1})-({x2}, {y2})")
            elif cls in ("release", "adjust", "push in", "reposition"):
                if not sub.startswith(f"{cls} "):
                    errors.append(f"Segment {i} subtask {sub!r} must start with '{cls} '")
            elif cls == "return home":
                if sub != "return home":
                    errors.append(f"Segment {i} return home subtask must be exact 'return home', got {sub!r}")

    mistakes = doc.get("mistakes", [])
    if not isinstance(mistakes, list):
        errors.append("'mistakes' must be a list")
    else:
        for j, m in enumerate(mistakes):
            ms, me, mt = m.get("start"), m.get("event_frame"), m.get("type")
            if not isinstance(ms, int) or not isinstance(me, int) or not (w_start <= ms <= me < w_end):
                errors.append(f"Mistake {j} invalid [start={ms}, event_frame={me}] for window [{w_start}, {w_end})")
            if mt not in VALID_MISTAKES:
                errors.append(f"Mistake {j} invalid type {mt!r}; allowed: {sorted(VALID_MISTAKES)}")

    if lego:
        subs = doc.get("sub_episodes")
        if not isinstance(subs, list):
            errors.append("'sub_episodes' list is required for Lego windows")
        else:
            non_home = [s for s in segs if s.get("class") != "return home"]
            if non_home:
                nh_start, nh_end = non_home[0]["start"], non_home[-1]["end"]
                # Verify return home is only at the very end if present
                home_segs = [s for s in segs if s.get("class") == "return home"]
                if home_segs and (len(home_segs) > 1 or segs[-1].get("class") != "return home"):
                    errors.append("'return home' may only appear as the final segment of an episode")
                subs_sorted = sorted(subs, key=lambda u: u.get("start", -1))
                if not subs_sorted:
                    errors.append("'sub_episodes' cannot be empty when non-home segments exist")
                else:
                    if subs_sorted[0].get("start") != nh_start:
                        errors.append(f"First sub_episode start {subs_sorted[0].get('start')} != {nh_start}")
                    if subs_sorted[-1].get("end") != nh_end:
                        errors.append(f"Last sub_episode end {subs_sorted[-1].get('end')} != {nh_end}")
                    for k, u in enumerate(subs_sorted):
                        ua, ub = u.get("start"), u.get("end")
                        if not isinstance(ua, int) or not isinstance(ub, int) or ua >= ub:
                            errors.append(f"Sub-episode {k} invalid range [{ua}, {ub})")
                        if k > 0 and ua != subs_sorted[k - 1].get("end"):
                            errors.append(f"Sub-episode gap/overlap between {k-1} end {subs_sorted[k-1].get('end')} and {k} start {ua}")
                        if u.get("outcome") not in ("success", "mistake"):
                            errors.append(f"Sub-episode {k} outcome must be 'success' or 'mistake', got {u.get('outcome')!r}")
                        if not str(u.get("piece", "")).strip():
                            errors.append(f"Sub-episode {k} missing 'piece'")
                        if u.get("outcome") == "success" and not u.get("continues_prev") and not str(u.get("target_coords", "")).strip():
                            errors.append(f"Sub-episode {k} has outcome='success' but empty 'target_coords'")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("window_dir")
    parser.add_argument("--no-lego", action="store_true")
    args = parser.parse_args()
    win_dir = Path(args.window_dir)
    errs = validate_window(win_dir, lego=not args.no_lego)
    if errs:
        print(f"FAIL {win_dir.name} ({len(errs)} issues):")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print(f"OK {win_dir.name}")


if __name__ == "__main__":
    main()
