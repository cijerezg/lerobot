"""Structural and Lego-coordinate validator for a single window's labels.json (annotation_rubric.md section 2.1).

    uv run python -m lerobot.annotation.rebot.validate_window_labels <work>/<window> [--no-lego] [--legacy-coords]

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

# Kept exported for build_counterfactual_roots.py and --legacy-coords passes (2026-12-19 rubric).
MOVE_RE = re.compile(
    r"^move (?P<piece>.+?) to \((?P<x1>-?\d+),\s*(?P<y1>-?\d+)\)-\((?P<x2>-?\d+),\s*(?P<y2>-?\d+)\)"
    r"(?: open \((?P<xo>-?\d+),\s*(?P<yo>-?\d+)\))?"
    r"(?: (?P<layer>on top of [a-z0-9 x-]+|(?:second|third|fourth|fifth|sixth) layer))?$"
)
DIM_RE = re.compile(r"\b(\d+)x(\d+)\b")
HYPHEN_COMPASS_RE = re.compile(r"\b(?:north|south)-(?:east|west)\b")
COMPASS_WORD_RE = re.compile(r"\b(?:northwest|northeast|southwest|southeast|north|south|east|west)\b")
FORBIDDEN_DIR_RE = re.compile(r"\b(?:top-left|top-right|bottom-left|bottom-right|left|right|up|down)\b")
LAYER_ORDINAL_RE = re.compile(r"\b(?:first|second|third|fourth|fifth|sixth|\d+(?:st|nd|rd|th))\s+(?:layer|level)\b")

# 2026-12-25 Option 1 visibility-first explicit-reference coordinate grammar for move / adjust / release:
# - Layer 1: <verb> <piece>[ <orient>] <to|at> <d_ns> <south|north>, <d_ew> <west|east> from <corner> corner of the green board
# - Stacked: <verb> <piece>[ <orient>] stacked <to|at> <d_ns> <south|north>, <d_ew> <west|east> from <corner> corner of [<pos> ]<support_piece>
POS_MOD_PAT = r"(?:(?:west|east|north|south|middle|center|northwest|northeast|southwest|southeast|top) )?"
PIECE_PAT = r"(?:light blue|[a-z]+) \d+x\d+(?: corner)?"

REL_PLACE_RE = re.compile(
    r"^(?P<verb>move|adjust|release) "
    rf"(?P<piece>{PIECE_PAT})"
    r"(?: (?P<orient>oriented (?:east-west|north-south)|open (?:northwest|northeast|southwest|southeast)))?"
    r"(?: (?P<stacked>stacked))? "
    r"(?P<prep>to|at) "
    r"(?P<d_ns>\d+) (?P<dir_ns>south|north), (?P<d_ew>\d+) (?P<dir_ew>west|east) "
    r"from (?P<corner>northwest|northeast|southwest|southeast) corner of "
    rf"(?P<ref>the green board|{POS_MOD_PAT}(?P<ref_piece>{PIECE_PAT}))$"
)

SUB_EP_TARGET_RE = re.compile(
    r"^(?:(?P<orient>oriented (?:east-west|north-south)|open (?:northwest|northeast|southwest|southeast)) )?"
    r"(?:(?P<stacked>stacked) )?"
    r"at (?P<d_ns>\d+) (?P<dir_ns>south|north), (?P<d_ew>\d+) (?P<dir_ew>west|east) "
    r"from (?P<corner>northwest|northeast|southwest|southeast) corner of "
    rf"(?P<ref>the green board|{POS_MOD_PAT}(?P<ref_piece>{PIECE_PAT}))$"
)

CORNER_DIRS = {
    "northeast": ("south", "west"),
    "northwest": ("south", "east"),
    "southeast": ("north", "west"),
    "southwest": ("north", "east"),
}


def _check_ref_and_offsets(
    label: str,
    prefix: str,
    span_ns: int,
    span_ew: int,
    is_stacked: bool,
    corner: str,
    d_ns: int,
    dir_ns: str,
    d_ew: int,
    dir_ew: str,
    ref: str,
    ref_piece: str | None,
) -> list[str]:
    errs: list[str] = []
    exp_ns, exp_ew = CORNER_DIRS[corner]

    if d_ns == 0 and dir_ns != exp_ns:
        errs.append(f"{prefix} ({label!r}): 0 offset from '{corner} corner' must use inward direction '{exp_ns}', got '0 {dir_ns}'")
    if d_ew == 0 and dir_ew != exp_ew:
        errs.append(f"{prefix} ({label!r}): 0 offset from '{corner} corner' must use inward direction '{exp_ew}', got '0 {dir_ew}'")

    # Signed inward offset (+ moves inward into <ref>, - overhangs outward past <corner> of <ref>)
    inward_ns = d_ns if dir_ns == exp_ns else -d_ns
    inward_ew = d_ew if dir_ew == exp_ew else -d_ew

    if ref == "the green board":
        if is_stacked:
            errs.append(
                f"{prefix} ({label!r}): stacked placements must reference the support brick ('stacked ... from <corner> corner of [<pos> ]<support_piece>'), not 'of the green board'"
            )
        fits_landscape = (
            (-2 <= inward_ns <= 8 - span_ns + 2)
            and (-2 <= inward_ew <= 16 - span_ew + 2)
            and (inward_ns + span_ns >= 1)
            and (inward_ew + span_ew >= 1)
            and (inward_ns <= 7)
            and (inward_ew <= 15)
        )
        fits_portrait = (
            (-2 <= inward_ns <= 16 - span_ns + 2)
            and (-2 <= inward_ew <= 8 - span_ew + 2)
            and (inward_ns + span_ns >= 1)
            and (inward_ew + span_ew >= 1)
            and (inward_ns <= 15)
            and (inward_ew <= 7)
        )
        if not (fits_landscape or fits_portrait):
            errs.append(
                f"{prefix} ({label!r}): stud offsets ({inward_ns}, {inward_ew}) with footprint ({span_ns}x{span_ew}) exceed 8x16 green board bounds!"
            )
    else:
        if not is_stacked:
            errs.append(
                f"{prefix} ({label!r}): placement referencing support brick {ref!r} must include 'stacked' before 'to'/'at'"
            )
        assert ref_piece is not None
        rdm = DIM_RE.search(ref_piece)
        assert rdm is not None
        rw, rl = int(rdm.group(1)), int(rdm.group(2))
        if rw > rl:
            errs.append(f"{prefix} ({label!r}): reference piece {ref_piece!r} must have W <= L")
        max_ref_span = max(rw, rl)
        # Local offset on a support brick must overlap at least 1 stud of the support brick (never global board coordinates!)
        if not (-(span_ns - 1) <= inward_ns <= max_ref_span - 1 and -(span_ew - 1) <= inward_ew <= max_ref_span - 1):
            errs.append(
                f"{prefix} ({label!r}): local offsets ({d_ns} {dir_ns}, {d_ew} {dir_ew}) do not overlap support brick {ref_piece!r} (max span {max_ref_span}); count local studs on {ref_piece!r}, not from the green board!"
            )
    return errs


def _validate_rel_placement(sub: str, cls: str, seg_idx: int) -> list[str]:
    errs: list[str] = []
    if LAYER_ORDINAL_RE.search(sub):
        errs.append(f"Segment {seg_idx} ({sub!r}): do not use ordinal layer/level numbers; use 'stacked to/at ... of [<pos> ]<support_piece>'")
    if FORBIDDEN_DIR_RE.search(sub):
        errs.append(
            f"Segment {seg_idx} ({sub!r}): use fixed top-view compass words (north/south/east/west, northeast/northwest/southeast/southwest), never up/down/left/right"
        )
    m = REL_PLACE_RE.match(sub)
    if not m:
        expected_prep = "to" if cls == "move" else "at"
        errs.append(
            f"Segment {seg_idx} {cls} subtask {sub!r} must match "
            f"'{cls} <color WxL>[ oriented east-west | oriented north-south | open <corner>][ stacked] {expected_prep} <d_ns> <south|north>, <d_ew> <west|east> from <nw|ne|sw|se> corner of <the green board | [pos ]color WxL>'"
        )
        return errs

    expected_prep = "to" if cls == "move" else "at"
    if m.group("prep") != expected_prep:
        errs.append(f"Segment {seg_idx} ({sub!r}): '{cls}' must use preposition '{expected_prep}', got {m.group('prep')!r}")

    piece = m.group("piece")
    orient = m.group("orient")
    is_corner = piece.endswith(" corner")
    dm = DIM_RE.search(piece)
    assert dm is not None
    w_dim, l_dim = int(dm.group(1)), int(dm.group(2))
    if w_dim > l_dim:
        errs.append(f"Segment {seg_idx} ({sub!r}): piece dimensions must have W <= L, got {w_dim}x{l_dim}")

    if is_corner:
        if not (orient and orient.startswith("open ")):
            errs.append(f"Segment {seg_idx} ({sub!r}): corner piece must specify 'open <northwest|northeast|southwest|southeast>'")
        span_ns, span_ew = w_dim, l_dim
    elif w_dim != l_dim:
        if orient not in ("oriented east-west", "oriented north-south"):
            errs.append(f"Segment {seg_idx} ({sub!r}): rectangular {w_dim}x{l_dim} piece must specify 'oriented east-west' or 'oriented north-south'")
            span_ns, span_ew = w_dim, l_dim
        elif orient == "oriented east-west":
            span_ns, span_ew = w_dim, l_dim
        else:
            span_ns, span_ew = l_dim, w_dim
    else:
        if orient is not None:
            errs.append(f"Segment {seg_idx} ({sub!r}): symmetric {w_dim}x{l_dim} square must omit 'oriented ...', got {orient!r}")
        span_ns, span_ew = w_dim, l_dim

    errs.extend(
        _check_ref_and_offsets(
            label=sub,
            prefix=f"Segment {seg_idx}",
            span_ns=span_ns,
            span_ew=span_ew,
            is_stacked=bool(m.group("stacked")),
            corner=m.group("corner"),
            d_ns=int(m.group("d_ns")),
            dir_ns=m.group("dir_ns"),
            d_ew=int(m.group("d_ew")),
            dir_ew=m.group("dir_ew"),
            ref=m.group("ref"),
            ref_piece=m.group("ref_piece"),
        )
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

        if lego and legacy_coords:
            if cls in ("approach", "grasp"):
                if not sub.startswith(f"{cls} "):
                    errors.append(f"Segment {i} subtask {sub!r} must start with '{cls} '")
                if HYPHEN_COMPASS_RE.search(sub):
                    errors.append(f"Segment {i} ({sub!r}): use single-word compass directions")
            elif cls == "move":
                if not MOVE_RE.match(sub):
                    errors.append(f"Segment {i} legacy move {sub!r} invalid")
            elif cls in ("release", "adjust", "push in", "reposition"):
                if not sub.startswith(f"{cls} "):
                    errors.append(f"Segment {i} subtask {sub!r} must start with '{cls} '")
            elif cls == "return home" and sub != "return home":
                errors.append(f"Segment {i} return home subtask must be exact 'return home'")

        elif lego:
            if cls in ("approach", "grasp"):
                if not sub.startswith(f"{cls} "):
                    errors.append(f"Segment {i} subtask {sub!r} must start with '{cls} '")
                if HYPHEN_COMPASS_RE.search(sub):
                    errors.append(
                        f"Segment {i} ({sub!r}): use single-word compass directions (northwest, northeast, southwest, southeast)"
                    )
                if "along long side" in sub or "along short side" in sub:
                    errors.append(
                        f"Segment {i} ({sub!r}): replace 'along long/short side' with 'with narrow grip' or 'with wide grip'"
                    )
                if FORBIDDEN_DIR_RE.search(sub):
                    errors.append(
                        f"Segment {i} ({sub!r}): use compass directions (north/south/east/west), not left/right/up/down"
                    )
                if "green board" not in sub or not COMPASS_WORD_RE.search(sub):
                    errors.append(
                        f"Segment {i} ({sub!r}): approach/grasp must always include compass location relative to 'the green board' (e.g. 'north of the green board' or 'on northeast of the green board')"
                    )
                dm = DIM_RE.search(sub)
                if not dm:
                    errors.append(f"Segment {i} ({sub!r}): missing piece dimensions <WxL>")
                else:
                    w_dim, l_dim = int(dm.group(1)), int(dm.group(2))
                    if w_dim > l_dim:
                        errors.append(f"Segment {i} ({sub!r}): piece dimensions must use W <= L, got {w_dim}x{l_dim}")
                    target_is_corner = bool(re.match(rf"^{cls} (?:light blue|[a-z]+) \d+x\d+ corner\b", sub))
                    has_grip = sub.endswith(" with narrow grip") or sub.endswith(" with wide grip")
                    if w_dim != l_dim and not target_is_corner and not has_grip:
                        errors.append(
                            f"Segment {i} ({sub!r}): rectangular {w_dim}x{l_dim} piece must end with 'with narrow grip' or 'with wide grip'"
                        )
                    if (w_dim == l_dim or target_is_corner) and has_grip:
                        errors.append(
                            f"Segment {i} ({sub!r}): square/corner {w_dim}x{l_dim} piece must NOT have 'with narrow/wide grip'"
                        )
            elif cls in ("move", "adjust", "release"):
                errors.extend(_validate_rel_placement(sub, cls, i))
            elif cls == "push in":
                if not re.match(r"^push in (?:light blue|[a-z]+) \d+x\d+(?: corner)?$", sub):
                    errors.append(f"Segment {i} push in subtask {sub!r} must match 'push in <color WxL>'")
            elif cls == "reposition":
                if not sub.startswith("reposition ") or "green board" not in sub or not COMPASS_WORD_RE.search(sub):
                    errors.append(
                        f"Segment {i} reposition subtask {sub!r} must match 'reposition <piece> ... <compass> of the green board'"
                    )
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
                            errors.append(f"Sub-episode gap/overlap between {k-1} end {subs_sorted[k-1].get('end')} and {k} start {ua}")
                        if u.get("outcome") not in ("success", "mistake"):
                            errors.append(f"Sub-episode {k} outcome must be 'success' or 'mistake', got {u.get('outcome')!r}")
                        if not str(u.get("piece", "")).strip():
                            errors.append(f"Sub-episode {k} missing 'piece'")
                        tc = str(u.get("target_coords", "")).strip()
                        if u.get("outcome") == "success" and not u.get("continues_prev") and not tc:
                            errors.append(f"Sub-episode {k} has outcome='success' but empty 'target_coords'")
                        if not legacy_coords and tc:
                            tm = SUB_EP_TARGET_RE.match(tc)
                            if not tm:
                                errors.append(
                                    f"Sub-episode {k} target_coords {tc!r} must match '[oriented east-west|north-south | open <corner> ][stacked ]at <d_ns> <south|north>, <d_ew> <west|east> from <corner> corner of <the green board | [pos ]color WxL>'"
                                )
                            else:
                                pdm = DIM_RE.search(str(u.get("piece", "")))
                                p_w, p_l = (int(pdm.group(1)), int(pdm.group(2))) if pdm else (2, 2)
                                t_orient = tm.group("orient")
                                if t_orient == "oriented north-south":
                                    s_ns, s_ew = p_l, p_w
                                else:
                                    s_ns, s_ew = p_w, p_l
                                errors.extend(
                                    _check_ref_and_offsets(
                                        label=tc,
                                        prefix=f"Sub-episode {k} target_coords",
                                        span_ns=s_ns,
                                        span_ew=s_ew,
                                        is_stacked=bool(tm.group("stacked")),
                                        corner=tm.group("corner"),
                                        d_ns=int(tm.group("d_ns")),
                                        dir_ns=tm.group("dir_ns"),
                                        d_ew=int(tm.group("d_ew")),
                                        dir_ew=tm.group("dir_ew"),
                                        ref=tm.group("ref"),
                                        ref_piece=tm.group("ref_piece"),
                                    )
                                )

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
