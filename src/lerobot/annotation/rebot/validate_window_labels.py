"""Structural and Lego subtask validator for a single window's labels.json (annotation_rubric.md, revised 2026-12-30).

    uv run python -m lerobot.annotation.rebot.validate_window_labels <work>/<window> [--no-lego] [--legacy-coords]

Exits 0 with "OK <window>" if valid, or exits 1 printing every violation so an annotating agent can fix labels.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

VALID_CLASSES = {
    "pick",
    "place",
    "push off",
    "approach",
    "grasp",
    "move",
    "release",
    "adjust",
    "push in",
    "reposition",
    "return home",
}
LEGO_CLASSES = {"pick", "place", "adjust", "push in", "push off", "reposition", "return home"}
VALID_QUALITIES = {"high", "neutral", "bad"}
VALID_MISTAKES = {"failed_close", "ejected", "slip", "drop", "knock", "other"}
MARKER_COLORS = {"orange", "black", "white", "yellow", "tan", "brown"}

# Kept exported for build_counterfactual_roots.py and --legacy-coords passes.
MOVE_RE = re.compile(
    r"^move (?P<piece>.+?) to \((?P<x1>-?\d+),\s*(?P<y1>-?\d+)\)-\((?P<x2>-?\d+),\s*(?P<y2>-?\d+)\)"
    r"(?: open \((?P<xo>-?\d+),\s*(?P<yo>-?\d+)\))?"
    r"(?: (?P<layer>on top of [a-z0-9 x-]+|(?:second|third|fourth|fifth|sixth) layer))?$"
)
DIM_RE = re.compile(r"\b(\d+)x(\d+)\b")
FORBIDDEN_COMPASS_RE = re.compile(
    r"\b(?:northwest|northeast|southwest|southeast|north-south|east-west|north|south|east|west)\b",
    re.IGNORECASE,
)
FORBIDDEN_BOILERPLATE_RE = re.compile(
    r"\b(?:oriented|narrow grip|wide grip|along long side|along short side|flush|stacked)\b",
    re.IGNORECASE,
)

POS_MOD_PAT = r"(?:(?:left|right|upper|lower|top|bottom|middle|center|closer|farther) )?"
PIECE_PAT = r"(?:light blue|light brown|dark green|[a-z]+) \d+x\d+(?: corner)?"
MARKER_PAT = r"(?:the )?(?P<mcol>orange|black|white|yellow|tan|brown)(?: marker)?"
MARKER_ANON_PAT = r"(?:the )?(?:orange|black|white|yellow|tan|brown)(?: marker)?"

# Marker-relative target body (e.g. "1 down and 1 right from the orange marker", "1 down from the black marker"):
MARKER_TARGET_RE = re.compile(
    r"^(?:"
    r"(?P<dy>\d+) (?P<vdir>down|up)(?: and (?P<dx>\d+) (?P<hdir>left|right))?"
    r"|"
    r"(?P<dx_only>\d+) (?P<hdir_only>left|right)"
    r") (?:from|of) "
    + MARKER_PAT
    + r"$"
)

# Stacking target body:
# - Exact 1-to-1 stack (ONLY allowed when L_piece == L_support!): "on [left|right ]<support_piece>"
# - Unambiguous partial stack (REQUIRED when L_piece < L_support!):
#   "on the top of [left|right ]<support_piece>"
#   "in the middle of [left|right ]<support_piece>"
#   "on the bottom of [left|right ]<support_piece>"
#   "at <k> down on [left|right ]<support_piece>"
STACK_TARGET_RE = re.compile(
    r"^(?:"
    rf"(?P<part_word>on (?:the )?(?:top|bottom)(?: end)? of|in (?:the )?middle of) {POS_MOD_PAT}(?P<part_piece>{PIECE_PAT})"
    r"|"
    rf"at (?P<s_off>\d+) (?P<s_dir>down|up) on {POS_MOD_PAT}(?P<off_piece>{PIECE_PAT})"
    r"|"
    rf"on {POS_MOD_PAT}(?P<exact_piece>{PIECE_PAT})"
    r")$"
)

# Piece-neighbor or board-side visibility fallback target body:
FALLBACK_TARGET_RE = re.compile(
    r"^(?:"
    rf"(?:(?P<n_off>\d+) )?(?:directly )?(?:left|right) of {POS_MOD_PAT}(?P<nbr_piece>{PIECE_PAT})"
    r"|"
    rf"(?:(?P<v_off>\d+) )?(?:directly )?(?:above|below) {POS_MOD_PAT}(?P<vnbr_piece>{PIECE_PAT})"
    r"|"
    r"(?:on|at|in|near|by) (?:the )?(?:left|right|top|bottom|middle|center|upper|lower)(?: (?:side|half|part|end))?(?: of the (?:green )?board)?"
    r"|"
    r"off the (?:green )?board"
    r")$"
)

PLACE_VERB_RE = re.compile(rf"^(?P<verb>place|adjust) (?P<piece>{PIECE_PAT}) (?P<target>.+)$")
PICK_VERB_RE = re.compile(rf"^(?P<verb>pick|reposition) {POS_MOD_PAT}(?P<piece>{PIECE_PAT}) (?P<where>.+)$")
PUSH_IN_RE = re.compile(rf"^push in (?P<piece>{PIECE_PAT})$")
PUSH_OFF_RE = re.compile(rf"^push {POS_MOD_PAT}(?P<piece>{PIECE_PAT}) off the (?:green )?board$")

PICK_WHERE_RE = re.compile(
    r"^(?:"
    r"(?:by|near) " + MARKER_ANON_PAT
    + r"|"
    + rf"(?:on (?:(?:the )?(?:top|bottom)(?: end)? of |in (?:the )?middle of )?|in (?:the )?middle of ){POS_MOD_PAT}{PIECE_PAT}"
    + r"|"
    + rf"on the (?:green )?board(?: (?:by|near) {MARKER_ANON_PAT})?"
    + r"|"
    + rf"(?:left|right|above|below) of {POS_MOD_PAT}{PIECE_PAT}"
    + r"|"
    + r"(?:on the (?:left|right)|(?:above|below|in front of|left of|right of) the (?:green )?board)"
    + r")$"
)


def _parse_dims(piece_str: str) -> tuple[int, int] | None:
    dm = DIM_RE.search(piece_str)
    if not dm:
        return None
    return int(dm.group(1)), int(dm.group(2))


def _check_piece_dims(piece_str: str, prefix: str) -> list[str]:
    errs: list[str] = []
    dims = _parse_dims(piece_str)
    if dims is None:
        errs.append(f"{prefix}: missing piece dimensions <WxL> in {piece_str!r}")
        return errs
    w, l = dims
    if w > l:
        errs.append(f"{prefix}: piece dimensions must have W <= L (e.g. 2x4, not 4x2), got {piece_str!r}")
    return errs


def _validate_target_body(target: str, piece_str: str | None, prefix: str) -> list[str]:
    errs: list[str] = []
    if FORBIDDEN_COMPASS_RE.search(target):
        errs.append(
            f"{prefix} ({target!r}): use robot/wrist perspective (left/right, up/down, above/below), never compass words (north/south/east/west)"
        )
    if FORBIDDEN_BOILERPLATE_RE.search(target):
        errs.append(f"{prefix} ({target!r}): omit 'oriented ...', 'narrow/wide grip', and 'flush'/'stacked'")

    # Catch bare "<k> down on <piece>" without "at" (which visually collides as "2x2 2 down")
    if re.match(rf"^\d+ (?:down|up) on {POS_MOD_PAT}{PIECE_PAT}$", target):
        errs.append(
            f"{prefix} ({target!r}): write 'on the top of / in the middle of / on the bottom of <support>' (or 'at <k> down on <support>' with 'at'), never bare '<k> down on ...'"
        )
        return errs

    mm = MARKER_TARGET_RE.match(target)
    if mm:
        mcol = mm.group("mcol")
        vdir = mm.group("vdir")
        dy = int(mm.group("dy")) if mm.group("dy") is not None else 0
        dx_str = mm.group("dx") or mm.group("dx_only")
        dx = int(dx_str) if dx_str is not None else 0
        hdir = mm.group("hdir") or mm.group("hdir_only")

        if not (0 <= dy <= 7):
            errs.append(f"{prefix} ({target!r}): vertical stud offset {dy} out of 8-row board range [0, 7]")
        if dx_str is not None and dx == 0:
            errs.append(
                f"{prefix} ({target!r}): omit '0 {hdir}' when aligned with the {mcol} marker (write e.g. '{dy} {vdir or 'down'} from the {mcol} marker')"
            )
        if dx > 4:
            errs.append(
                f"{prefix} ({target!r}): horizontal offset {dx} {hdir} from {mcol} exceeds closest-marker territory (max 3; switch to the neighboring marker)"
            )
        if mcol in ("orange", "yellow") and hdir == "left":
            errs.append(f"{prefix} ({target!r}): cannot place '{dx} left' of left-edge {mcol} marker (off board)")
        if mcol in ("white", "brown") and hdir == "right":
            errs.append(f"{prefix} ({target!r}): cannot place '{dx} right' of right-edge {mcol} marker (off board)")
        if vdir == "up" and mcol in ("orange", "black", "white") and dy > 0:
            errs.append(f"{prefix} ({target!r}): top-edge marker '{mcol}' must count 'down', not 'up'")
        if vdir == "down" and mcol in ("yellow", "tan", "brown") and dy > 0:
            errs.append(f"{prefix} ({target!r}): bottom-edge marker '{mcol}' must count 'up', not 'down'")
        return errs

    sm = STACK_TARGET_RE.match(target)
    if sm:
        sup = sm.group("part_piece") or sm.group("off_piece") or sm.group("exact_piece")
        assert sup is not None
        errs.extend(_check_piece_dims(sup, prefix))
        p_dims = _parse_dims(piece_str) if piece_str else None
        s_dims = _parse_dims(sup)
        if sm.group("exact_piece") and p_dims and s_dims:
            if p_dims[1] < s_dims[1]:
                errs.append(
                    f"{prefix} ({target!r}): ambiguous partial stack! Placing a {p_dims[0]}x{p_dims[1]} on a {s_dims[0]}x{s_dims[1]} has {s_dims[1] - p_dims[1] + 1} positions — "
                    f"specify 'on the top of {sup}', 'in the middle of {sup}', 'on the bottom of {sup}', or 'at <k> down on {sup}'"
                )
        if sm.group("part_piece") and p_dims and s_dims and p_dims == s_dims:
            errs.append(
                f"{prefix} ({target!r}): 1-to-1 stack of {p_dims[0]}x{p_dims[1]} on {s_dims[0]}x{s_dims[1]} should simply say 'on [left|right ]{sup}'"
            )
        if sm.group("s_off") is not None and s_dims:
            s_off = int(sm.group("s_off"))
            max_off = max(0, s_dims[1] - (p_dims[1] if p_dims else 2))
            if s_off > max_off:
                errs.append(
                    f"{prefix} ({target!r}): stack offset 'at {s_off} down' exceeds valid range [0, {max_off}] for {piece_str or 'piece'} on {sup}"
                )
        return errs

    fm = FALLBACK_TARGET_RE.match(target)
    if fm:
        for grp in ("nbr_piece", "vnbr_piece"):
            p = fm.group(grp)
            if p:
                errs.extend(_check_piece_dims(p, prefix))
        return errs

    errs.append(
        f"{prefix} ({target!r}): target must use visible marker offset ('<Y> down[ and <X> left|right] from the <color> marker'), "
        f"unambiguous stacking ('on [left|right ]<same_size_piece>' or 'on the top of / in the middle of / on the bottom of [left|right ]<longer_piece>' / 'at <k> down on <longer_piece>'), "
        f"visible neighbor piece ('[k ]left|right|above|below of <piece>'), or board side ('on the left|right of the board')"
    )
    return errs


def validate_window(win_dir: Path, lego: bool = True, legacy_coords: bool = False) -> list[str]:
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

    allowed_qualities = ("high", "neutral", "bad", None) if legacy_coords else tuple(VALID_QUALITIES)

    for i, s in enumerate(segs):
        a, b = s.get("start"), s.get("end")
        cls = s.get("class")
        sub = str(s.get("subtask", "")).strip()
        qual = s.get("quality")
        checks = s.get("checks")
        if not isinstance(a, int) or not isinstance(b, int) or a >= b:
            errors.append(f"Segment {i} invalid range [{a}, {b})")
        if i > 0 and a != segs[i - 1].get("end"):
            errors.append(f"Gap/overlap between segment {i - 1} end {segs[i - 1].get('end')} and segment {i} start {a}")
        if cls not in VALID_CLASSES:
            errors.append(f"Segment {i} invalid class {cls!r}; allowed: {sorted(VALID_CLASSES)}")
        if qual not in allowed_qualities:
            errors.append(f"Segment {i} quality must be one of {sorted(VALID_QUALITIES)}, got {qual!r}")
        if not isinstance(checks, dict) or not {"centred_in_wrist_view", "decisive", "first_close_held"} <= set(checks):
            errors.append(f"Segment {i} missing required 'checks' keys (centred_in_wrist_view, decisive, first_close_held)")
        if not str(s.get("evidence", "")).strip():
            errors.append(f"Segment {i} ({sub!r}) must have non-empty 'evidence'")

        if lego and legacy_coords:
            if cls != "return home" and not sub.startswith(f"{cls} "):
                errors.append(f"Segment {i} subtask {sub!r} must start with '{cls} '")
            elif cls == "return home" and sub != "return home":
                errors.append(f"Segment {i} return home subtask must be exact 'return home'")

        elif lego:
            if cls not in LEGO_CLASSES:
                errors.append(
                    f"Segment {i} ({sub!r}): class {cls!r} is retired on 2026-12-30 Lego passes; "
                    f"use {sorted(LEGO_CLASSES)} ('place' merges move + release; 'push off' sweeps a piece off the green board)"
                )
            if FORBIDDEN_COMPASS_RE.search(sub):
                errors.append(
                    f"Segment {i} ({sub!r}): use robot/wrist perspective (left/right, up/down, above/below), never compass words"
                )
            if FORBIDDEN_BOILERPLATE_RE.search(sub):
                errors.append(
                    f"Segment {i} ({sub!r}): omit 'oriented ...', 'with narrow/wide grip', and 'flush'/'stacked'"
                )

            if cls in ("pick", "reposition"):
                pm = PICK_VERB_RE.match(sub)
                if not pm or pm.group("verb") != cls:
                    errors.append(
                        f"Segment {i} {cls} subtask {sub!r} must match "
                        f"'{cls} [left|right|upper|lower ]<color WxL> (by the <color> marker | on <piece> | on the left|right | above|below the board)'"
                    )
                else:
                    errors.extend(_check_piece_dims(pm.group("piece"), f"Segment {i}"))
                    where = pm.group("where")
                    if not PICK_WHERE_RE.match(where):
                        errors.append(
                            f"Segment {i} ({sub!r}): location {where!r} should use 'by the <color> marker', 'on [the top/bottom of ]<piece>', "
                            f"'left|right|above|below of <piece>', or 'on the left|right' / 'above|below the board'"
                        )
            elif cls in ("place", "adjust"):
                pm = PLACE_VERB_RE.match(sub)
                if not pm or pm.group("verb") != cls:
                    errors.append(f"Segment {i} {cls} subtask {sub!r} must match '{cls} <color WxL> <target>'")
                else:
                    errors.extend(_check_piece_dims(pm.group("piece"), f"Segment {i}"))
                    errors.extend(_validate_target_body(pm.group("target"), pm.group("piece"), f"Segment {i}"))
                if cls == "adjust" and i > 0 and segs[i - 1].get("class") == "pick":
                    errors.append(
                        f"Segment {i} ({sub!r}): 'adjust' right after 'pick' is held alignment — merge into 'place' (keep 'adjust' for post-release nudges only)"
                    )
            elif cls == "push in":
                pm = PUSH_IN_RE.match(sub)
                if not pm:
                    errors.append(f"Segment {i} push in subtask {sub!r} must match 'push in <color WxL>'")
                else:
                    errors.extend(_check_piece_dims(pm.group("piece"), f"Segment {i}"))
            elif cls == "push off":
                pm = PUSH_OFF_RE.match(sub)
                if not pm:
                    errors.append(
                        f"Segment {i} push off subtask {sub!r} must match 'push [left|right ]<color WxL> off the green board'"
                    )
                else:
                    errors.extend(_check_piece_dims(pm.group("piece"), f"Segment {i}"))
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
                            errors.append(
                                f"Sub-episode gap/overlap between {k - 1} end {subs_sorted[k - 1].get('end')} and {k} start {ua}"
                            )
                        if u.get("outcome") not in ("success", "mistake"):
                            errors.append(f"Sub-episode {k} outcome must be 'success' or 'mistake', got {u.get('outcome')!r}")
                        piece_u = str(u.get("piece", "")).strip()
                        if not piece_u:
                            errors.append(f"Sub-episode {k} missing 'piece'")
                        else:
                            errors.extend(_check_piece_dims(piece_u, f"Sub-episode {k}"))
                        tc = str(u.get("target_coords", "")).strip()
                        if u.get("outcome") == "success" and not u.get("continues_prev") and not tc:
                            errors.append(f"Sub-episode {k} has outcome='success' but empty 'target_coords'")
                        if not legacy_coords and tc:
                            errors.extend(_validate_target_body(tc, piece_u or None, f"Sub-episode {k} target_coords"))

    cuts = doc.get("cuts", [])
    if not isinstance(cuts, list):
        errors.append("'cuts' must be a list of {'start': int, 'end': int, 'reason': str} objects when present")
    else:
        cuts_sorted = sorted(cuts, key=lambda c: c.get("start", -1) if isinstance(c, dict) else -1)
        for ci, c in enumerate(cuts_sorted):
            if not isinstance(c, dict):
                errors.append(f"Cut {ci} must be a dict with 'start', 'end', and 'reason'")
                continue
            ca, cb = c.get("start"), c.get("end")
            if not isinstance(ca, int) or not isinstance(cb, int) or not (w_start <= ca < cb <= w_end):
                errors.append(f"Cut {ci} invalid range [{ca}, {cb}) within window [{w_start}, {w_end})")
            if ci > 0 and isinstance(cuts_sorted[ci - 1], dict):
                prev_end = cuts_sorted[ci - 1].get("end")
                if isinstance(ca, int) and isinstance(prev_end, int) and ca < prev_end:
                    errors.append(f"Cut {ci} [{ca}, {cb}) overlaps previous cut ending at {prev_end} (merge overlapping cuts)")
            if not str(c.get("reason", "")).strip():
                errors.append(f"Cut {ci} [{ca}, {cb}) must include a non-empty 'reason'")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("window_dir")
    parser.add_argument("--no-lego", action="store_true")
    parser.add_argument("--legacy-coords", action="store_true")
    args = parser.parse_args()
    win_dir = Path(args.window_dir)
    errs = validate_window(win_dir, lego=not args.no_lego, legacy_coords=args.legacy_coords)
    if errs:
        print(f"FAIL {win_dir.name} ({len(errs)} issues):")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print(f"OK {win_dir.name}")


if __name__ == "__main__":
    main()
