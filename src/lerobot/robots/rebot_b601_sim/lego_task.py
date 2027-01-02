"""Dense staged scorer for ``build on the green board`` (2026-12-13; ``annotation_rubric.md`` section 2.1).

Board coordinate system (8x16 green baseplate ``lego_board``):
- ``(0, 0)`` is the outermost corner stud under the glued yellow ``2x2`` L-corner at ``(+X_local, +Y_local)``
  (covering ``(0, 0)``, ``(1, 0)``, ``(0, 1)``).
- ``x in 0..15`` runs along the long 16-stud edge away from ``(0, 0)`` (``local_x = (7.5 - x) * 8 mm``).
- ``y in 0..7`` runs along the short 8-stud edge away from ``(0, 0)`` (``local_y = (3.5 - y) * 8 mm``).

Per-piece 4-step simple-English causal rubric script (+ final ``return home`` at cursor ``4 * n``; revised 2026-12-27):
  0: ``pick <piece> <location>[ with narrow grip | with wide grip]``
  1: ``move <piece>[ oriented east-west | oriented north-south | open <corner>] (to <d_ns> <north|south>, <d_ew> <east|west> from <corner> corner of the green board | directly <dir> of [<pos> ]<neighbor_piece>[ aligned <dir>] | on top of [<pos> ]<support_piece>[ at <d_ns> ..., <d_ew> ... from <corner> corner] | on <dir> end|corner of [<pos> ]<support_piece> | centered on [<pos> ]<support_piece>)``
  2: ``release <piece>[ oriented east-west | oriented north-south | open <corner>] (at <d_ns> ... | directly <dir> of ... | on top of ... | on <dir> end|corner of ... | centered on ...)``
  3: ``push in <piece>``

6-stage physical ladder per piece ``i`` (stage value within piece, subtask cursor ``4 * i + c`` it justifies):
  approach   0.10 (cursor +0 -> pick)     finger midpoint within APPROACH_M of the brick (or touching it)
  contact    0.20 (cursor +0 -> pick)     a finger tip touches the brick
  lifted     0.35 (cursor +1 -> move)     touched and brick lifted LIFT_M above its initial rest height
  at_target  0.60 (cursor +2 -> release)  brick over target (x1, y1)-(x2, y2) within AT_TARGET_XY_M & oriented
  on_studs   0.80 (cursor +3 -> push in)  released onto target studs within ON_STUDS_XY_M (perched or seated)
  seated     1.00 (cursor +4 -> next/home) flush past stud domes (|dz| <= SEAT_TOL_Z_M, xy <= SEAT_TOL_XY_M),
                                           properly oriented, gripper clear for HOLD_S (and lower layers seated)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from lerobot.annotation.rebot.motion_labels import motion_phrase

from .easy_tasks import body_surface_distance
from .scorer import TaskScorer
from .twin_tasks import APPROACH_M, CONTACT_WINDOW, DESK_X, DESK_Y, DROP_LIFT_M, REST_S, REST_SPEED, DenseScorer


def _oracle_motion_from_delta(delta_xyz: np.ndarray, min_axis_m: float = 0.018, min_share: float = 0.30) -> str:
    """Convert a 3D world-frame displacement (m, +X=FB, +Y=LR, +Z=UD) into a rubric section 3.1 motion phrase."""
    norm = float(np.linalg.norm(delta_xyz))
    if norm < 1e-6:
        return "neutral"
    signs = [
        (1 if float(d) > 0 else -1) if (abs(float(d)) >= min_axis_m and abs(float(d)) / norm >= min_share) else 0
        for d in delta_xyz[:3]
    ]
    return motion_phrase(signs)

PITCH = 0.008
BOARD_NX = 16
BOARD_NY = 8
PLATE_H = 0.0032
BOARD_H = PLATE_H
BRICK_H = 3 * PLATE_H  # 0.0096 m

NAMES = ("approach", "contact", "lifted", "at_target", "on_studs", "seated")
VALUES = (0.10, 0.20, 0.35, 0.60, 0.80, 1.00)
CURSORS = (0, 0, 1, 2, 3, 4)
# 2026-12-30 3-step marker rubric (pick -> place -> push in -> next/return home):
# 'contact' (grasped / hold_settled on table or lifted) transitions pick (+0) -> place (+1);
# 'on_studs' (released onto target studs) transitions place (+1) -> push in (+2);
# 'seated' (flush past stud domes & held clear) transitions push in (+2) -> next pick / return home (+3).
MARKER_CURSORS = (0, 1, 1, 1, 2, 3)
GRASP_SETTLE_S = 0.18

MARKER_BOARD_CELLS_RC: frozenset[tuple[int, int]] = frozenset({
    (0, 0), (0, 1), (1, 0),        # orange corner (top-left in wrist)
    (0, 7), (0, 8),                # black 1x2 (top-middle in wrist)
    (0, 14), (0, 15), (1, 15),     # white corner (top-right in wrist)
    (7, 0), (7, 1), (6, 0),        # yellow corner (bottom-left in wrist)
    (7, 7), (7, 8),                # tan 1x2 (bottom-middle in wrist)
    (7, 14), (7, 15), (6, 15),     # brown corner (bottom-right in wrist)
})

LIFT_M = 0.015
AT_TARGET_XY_M = 0.014
ON_STUDS_XY_M = 0.0045
SEAT_TOL_XY_M = 0.0032
SEAT_TOL_Z_M = 0.0009      # stud dome peak is +1.90 mm above slab/roof; <= 0.9 mm proves physical stud clutch
ON_STUDS_Z_LO_M = -0.0012
ON_STUDS_Z_HI_M = 0.0032
AT_TARGET_YAW_DEG = 28.0
ON_STUDS_YAW_DEG = 22.0
SEAT_YAW_DEG = 15.0
UPRIGHT_AT_TARGET = 0.85
UPRIGHT_ON_STUDS = 0.90
UPRIGHT_SEATED = 0.94
HOLD_S = 0.40


def board_stud_xy(ix: int, iy: int) -> tuple[float, float]:
    """Board-local (x, y) in metres of stud (ix, iy) from the glued yellow (0, 0) corner."""
    return (((BOARD_NX - 1) / 2.0 - ix) * PITCH, ((BOARD_NY - 1) / 2.0 - iy) * PITCH)


def _periodic_angle_err_deg(delta_rad: float, period_rad: float) -> float:
    """Smallest absolute angular error in degrees modulo ``period_rad`` (pi/2, pi, or 2*pi)."""
    wrapped = (delta_rad + 0.5 * period_rad) % period_rad - 0.5 * period_rad
    return float(np.degrees(abs(wrapped)))


_CORNER_INWARD = {
    "northeast": ("south", "west"),
    "northwest": ("south", "east"),
    "southeast": ("north", "west"),
    "southwest": ("north", "east"),
}
_OPPOSITE_DIR = {"north": "south", "south": "north", "east": "west", "west": "east"}


def _stud_compass_bounds(
    span: tuple[int, int, int, int],
    board_yaw_deg: float,
) -> tuple[int, int, int, int, int, int]:
    """Map board-local stud span ``(x1, y1, x2, y2)`` to top-camera ``(n1, s2, e1, w2, board_ns, board_ew)``.

    In ``top`` camera coordinates:
    - ``n_idx`` runs ``0..board_ns-1`` from ``north`` (upper edge in ``top``) to ``south`` (lower edge).
    - ``e_idx`` runs ``0..board_ew-1`` from ``east`` (right edge in ``top``) to ``west`` (left edge).
    """
    x1, y1, x2, y2 = span
    yaw_mod = int(round(board_yaw_deg)) % 360
    if yaw_mod == 90:
        # Horizontal board matching lego2..lego5: yellow (0, 0) at northeast; x: east->west, y: north->south
        return (y1, y2, x1, x2, BOARD_NY, BOARD_NX)
    if yaw_mod == 270:
        # Legacy -90 deg horizontal board: yellow (0, 0) at southwest; x: west->east, y: south->north
        return (BOARD_NY - 1 - y2, BOARD_NY - 1 - y1, BOARD_NX - 1 - x2, BOARD_NX - 1 - x1, BOARD_NY, BOARD_NX)
    if yaw_mod == 0:
        # Legacy 0 deg vertical board: yellow (0, 0) at southeast; x: south->north, y: east->west
        return (BOARD_NX - 1 - x2, BOARD_NX - 1 - x1, y1, y2, BOARD_NX, BOARD_NY)
    if yaw_mod == 180:
        return (x1, x2, BOARD_NY - 1 - y2, BOARD_NY - 1 - y1, BOARD_NX, BOARD_NY)
    raise ValueError(f"Unsupported board_yaw_deg={board_yaw_deg}; expected multiple of 90 deg")


def _format_signed_offset(val: int, inward_dir: str) -> str:
    if val >= 0:
        return f"{val} {inward_dir}"
    return f"{-val} {_OPPOSITE_DIR[inward_dir]}"


@dataclass(frozen=True)
class LegoPlacement:
    """Specification of one target LEGO piece placement in ``annotation_rubric.md`` section 2.1 coordinates."""

    body: str
    piece: str
    span: tuple[int, int, int, int]
    open_xy: tuple[int, int] | None = None
    layer: int = 1
    on_top_of: str | None = None
    location: str | None = None
    grasp_side: str | None = "narrow"  # "narrow" ("long") | "wide" ("short") | None (None for 2x2 and 2x2 corner)
    board_yaw_deg: float = 90.0
    support_span: tuple[int, int, int, int] | None = None
    ref_corner: str | None = None

    @property
    def is_corner(self) -> bool:
        return "corner" in self.piece

    @property
    def is_square(self) -> bool:
        x1, y1, x2, y2 = self.span
        return not self.is_corner and (x2 - x1) == (y2 - y1)

    @property
    def grip_mode(self) -> str | None:
        if self.grasp_side is None:
            return None
        if self.grasp_side in ("narrow", "long"):
            return "narrow"
        if self.grasp_side in ("wide", "short"):
            return "wide"
        raise ValueError(f"Unknown grasp_side={self.grasp_side!r}; expected 'narrow'/'long', 'wide'/'short', or None")

    def slot_geometry(self) -> tuple[float, float, float, float, float]:
        """Return ``(slot_x, slot_y, expected_z, slot_yaw_rad, yaw_period_rad)`` in ``lego_board`` local frame."""
        x1, y1, x2, y2 = self.span
        if not (0 <= x1 <= x2 < BOARD_NX and 0 <= y1 <= y2 < BOARD_NY):
            raise ValueError(f"Out-of-bounds LEGO stud span {self.span} for {self.body}")
        sx0, sy0 = board_stud_xy(x1, y1)
        sx1, sy1 = board_stud_xy(x2, y2)
        slot_x = 0.5 * (sx0 + sx1)
        slot_y = 0.5 * (sy0 + sy1)
        expected_z = BOARD_H + (self.layer - 1) * BRICK_H + BRICK_H / 2.0

        if self.is_corner:
            if self.open_xy is None:
                raise ValueError(f"Corner piece {self.body} requires open_xy")
            yaw_deg = {
                (x1, y1): 0.0,
                (x2, y1): 90.0,
                (x2, y2): 180.0,
                (x1, y2): -90.0,
            }[self.open_xy]
            period = 2.0 * np.pi
        elif self.is_square:
            yaw_deg = 0.0
            period = 0.5 * np.pi
        else:
            dx = x2 - x1 + 1
            dy = y2 - y1 + 1
            yaw_deg = 0.0 if dx > dy else 90.0
            period = np.pi
        return (slot_x, slot_y, expected_z, float(np.radians(yaw_deg)), float(period))

    def _target_pose_clause(self) -> str:
        n1, s2, e1, w2, _, _ = _stud_compass_bounds(self.span, self.board_yaw_deg)
        if self.is_corner:
            if self.open_xy is None:
                raise ValueError(f"Corner piece {self.body} requires open_xy")
            xo, yo = self.open_xy
            on1, _, oe1, _, _, _ = _stud_compass_bounds((xo, yo, xo, yo), self.board_yaw_deg)
            ns_word = "north" if on1 == n1 else "south"
            ew_word = "east" if oe1 == e1 else "west"
            return f" open {ns_word}{ew_word}"
        if self.is_square:
            return ""
        span_ns = s2 - n1 + 1
        span_ew = w2 - e1 + 1
        return " oriented east-west" if span_ew > span_ns else " oriented north-south"

    def _placement_target_clauses(self) -> tuple[str, str]:
        """Return ``(move_target_clause, release_target_clause)`` in 2026-12-27 simple-English causal grammar."""
        n1, s2, e1, w2, board_ns, board_ew = _stud_compass_bounds(self.span, self.board_yaw_deg)
        is_stacked = self.layer >= 2 or self.on_top_of is not None
        if is_stacked:
            ref_name = self.on_top_of or "white 2x2"
            sup = self.support_span if self.support_span is not None else self.span
            ref_n1, ref_s2, ref_e1, ref_w2, _, _ = _stud_compass_bounds(sup, self.board_yaw_deg)
            if (n1, s2, e1, w2) == (ref_n1, ref_s2, ref_e1, ref_w2):
                c = f"on top of {ref_name}"
                return c, c
            if (n1, s2) == (ref_n1, ref_s2) and (e1 - ref_e1) == (ref_w2 - w2) and (e1 > ref_e1):
                c = f"centered on {ref_name}"
                return c, c
            if (e1, w2) == (ref_e1, ref_w2) and (n1 - ref_n1) == (ref_s2 - s2) and (n1 > ref_n1):
                c = f"centered on {ref_name}"
                return c, c
            if (n1, s2) == (ref_n1, ref_s2) and e1 == ref_e1 and w2 < ref_w2:
                c = f"on east end of {ref_name}"
                return c, c
            if (n1, s2) == (ref_n1, ref_s2) and w2 == ref_w2 and e1 > ref_e1:
                c = f"on west end of {ref_name}"
                return c, c
            if (e1, w2) == (ref_e1, ref_w2) and n1 == ref_n1 and s2 < ref_s2:
                c = f"on north end of {ref_name}"
                return c, c
            if (e1, w2) == (ref_e1, ref_w2) and s2 == ref_s2 and n1 > ref_n1:
                c = f"on south end of {ref_name}"
                return c, c

            corner = self.ref_corner or ("southwest" if 0.5 * (e1 + w2) >= 0.5 * (board_ew - 1) else "southeast")
            inward_ns, inward_ew = _CORNER_INWARD[corner]
            d_ns = (n1 - ref_n1) if inward_ns == "south" else (ref_s2 - s2)
            d_ew = (e1 - ref_e1) if inward_ew == "west" else (ref_w2 - w2)
            c = f"on top of {ref_name} at {_format_signed_offset(d_ns, inward_ns)}, {_format_signed_offset(d_ew, inward_ew)} from {corner} corner"
            return c, c

        ref_n1, ref_s2, ref_e1, ref_w2 = 0, board_ns - 1, 0, board_ew - 1
        if self.ref_corner is not None:
            corner = self.ref_corner
        else:
            center_e = 0.5 * (e1 + w2)
            corner = "southwest" if center_e >= 0.5 * (board_ew - 1) else "southeast"

        inward_ns, inward_ew = _CORNER_INWARD[corner]
        d_ns = (n1 - ref_n1) if inward_ns == "south" else (ref_s2 - s2)
        d_ew = (e1 - ref_e1) if inward_ew == "west" else (ref_w2 - w2)
        coords = f"{_format_signed_offset(d_ns, inward_ns)}, {_format_signed_offset(d_ew, inward_ew)} from {corner} corner of the green board"
        return f"to {coords}", f"at {coords}"

    @property
    def steps_per_piece(self) -> int:
        return 4

    @property
    def support_check(self) -> tuple[str, tuple[int, int, int, int], int] | None:
        return None

    def subtasks(self) -> tuple[str, str, str, str]:
        """Exact 4-step rubric section 2.1 (2026-12-27) simple-English subtask strings for this piece."""
        loc = f" {self.location}" if self.location else " north of the green board"
        if self.is_corner or self.is_square:
            if self.grasp_side is not None:
                raise ValueError(f"Symmetric/corner piece {self.piece!r} must have grasp_side=None")
            grip_clause = ""
        else:
            mode = self.grip_mode
            if mode not in ("narrow", "wide"):
                raise ValueError(f"Rectangular piece {self.piece!r} requires grasp_side in ('narrow'/'long', 'wide'/'short')")
            grip_clause = f" with {mode} grip"

        pose_clause = self._target_pose_clause()
        move_target, rel_target = self._placement_target_clauses()
        return (
            f"pick {self.piece}{loc}{grip_clause}",
            f"move {self.piece}{pose_clause} {move_target}",
            f"release {self.piece}{pose_clause} {rel_target}",
            f"push in {self.piece}",
        )


@dataclass(frozen=True)
class LegoMarkerPlacement:
    """2026-12-30 Robot-Perspective Marker Rubric placement specification (3 subtasks/piece: pick, place, push in).

    ``rows = (r1, r2)`` in ``0..7`` (``r=0`` top edge in ``wrist`` / far ``+X``, ``r=7`` bottom edge in ``wrist`` / near ``-X``)
    and ``cols = (c1, c2)`` in ``0..15`` (``c=0`` robot left ``+Y``, ``c=15`` robot right ``-Y``), mapped onto ``lego_board``
    (placed at ``yaw ~ +93 deg``) via ``(ix, iy) = (c, 7 - r)``.
    """

    body: str
    piece: str
    rows: tuple[int, int]
    cols: tuple[int, int]
    pick_where: str
    place_target: str
    layer: int = 1
    on_top_of: str | None = None
    support_body: str | None = None
    support_rows: tuple[int, int] | None = None
    support_cols: tuple[int, int] | None = None
    extra_supports: tuple[tuple[str, tuple[int, int], tuple[int, int], int], ...] = ()
    pick_modifier: str | None = None

    @property
    def span(self) -> tuple[int, int, int, int]:
        r1, r2 = self.rows
        c1, c2 = self.cols
        if not (0 <= r1 <= r2 < BOARD_NY and 0 <= c1 <= c2 < BOARD_NX):
            raise ValueError(f"Out-of-bounds marker board rows={self.rows}, cols={self.cols} for {self.body}")
        return (c1, BOARD_NY - 1 - r2, c2, BOARD_NY - 1 - r1)

    @property
    def open_xy(self) -> None:
        return None

    @property
    def location(self) -> str:
        return self.pick_where

    @property
    def grasp_side(self) -> str | None:
        return None if self.is_square else "narrow"

    @property
    def is_corner(self) -> bool:
        return "corner" in self.piece

    @property
    def is_square(self) -> bool:
        r1, r2 = self.rows
        c1, c2 = self.cols
        return not self.is_corner and (r2 - r1) == (c2 - c1)

    @property
    def grip_mode(self) -> str:
        return "narrow"

    @property
    def steps_per_piece(self) -> int:
        return 3

    @property
    def support_checks(self) -> tuple[tuple[str, tuple[int, int, int, int], int], ...]:
        out: list[tuple[str, tuple[int, int, int, int], int]] = []
        if self.support_body is not None and self.support_rows is not None and self.support_cols is not None:
            sr1, sr2 = self.support_rows
            sc1, sc2 = self.support_cols
            out.append((self.support_body, (sc1, BOARD_NY - 1 - sr2, sc2, BOARD_NY - 1 - sr1), max(1, self.layer - 1)))
        for sb, (er1, er2), (ec1, ec2), elayer in self.extra_supports:
            out.append((sb, (ec1, BOARD_NY - 1 - er2, ec2, BOARD_NY - 1 - er1), elayer))
        return tuple(out)

    def slot_geometry(self) -> tuple[float, float, float, float, float]:
        """Return ``(slot_x, slot_y, expected_z, slot_yaw_rad, yaw_period_rad)`` in ``lego_board`` local frame."""
        r1, r2 = self.rows
        c1, c2 = self.cols
        if self.layer == 1:
            occ_rc = {(r, c) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
            overlap = occ_rc & MARKER_BOARD_CELLS_RC
            if overlap:
                raise ValueError(f"Layer-1 placement {self.body} at rows={self.rows}, cols={self.cols} overlaps permanent marker {sorted(overlap)}")
        x1, y1, x2, y2 = self.span
        sx0, sy0 = board_stud_xy(x1, y1)
        sx1, sy1 = board_stud_xy(x2, y2)
        slot_x = 0.5 * (sx0 + sx1)
        slot_y = 0.5 * (sy0 + sy1)
        expected_z = BOARD_H + (self.layer - 1) * BRICK_H + BRICK_H / 2.0
        if self.is_square:
            yaw_deg = 0.0
            period = 0.5 * np.pi
        else:
            dx = x2 - x1 + 1
            dy = y2 - y1 + 1
            yaw_deg = 0.0 if dx > dy else 90.0
            period = np.pi
        return (slot_x, slot_y, expected_z, float(np.radians(yaw_deg)), float(period))

    def subtasks(self) -> tuple[str, str, str]:
        """Exact 3-step 2026-12-30 marker rubric subtask strings (pick, place, push in)."""
        mod = f"{self.pick_modifier} " if self.pick_modifier else ""
        return (
            f"pick {mod}{self.piece} {self.pick_where}",
            f"place {self.piece} {self.place_target}",
            f"push in {self.piece}",
        )


class LegoLadder:
    """One LEGO piece's 6-stage placement & stud-seating tracker."""

    def __init__(self, scorer: TaskScorer, spec: LegoPlacement | LegoMarkerPlacement, board_name: str = "lego_board") -> None:
        self.s = scorer
        self.spec = spec
        m = scorer.model
        self.body = m.body(spec.body).id
        self.board = m.body(board_name).id
        self.slot_x, self.slot_y, self.expected_z, self.slot_yaw_rad, self.yaw_period_rad = spec.slot_geometry()
        self.is_marker_rubric = getattr(spec, "steps_per_piece", 4) == 3
        sup_list = getattr(spec, "support_checks", ())
        self._support_infos: list[tuple[int, float, float, float]] = []
        for sup_name, (sx1, sy1, sx2, sy2), sup_layer in sup_list:
            sup_id = m.body(sup_name).id
            p0, p1 = board_stud_xy(sx1, sy1), board_stud_xy(sx2, sy2)
            self._support_infos.append((
                sup_id,
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                BOARD_H + (sup_layer - 1) * BRICK_H + BRICK_H / 2.0,
            ))
        self.reset()

    def reset(self) -> None:
        d = self.s.data
        self.z0 = float(d.xpos[self.body][2])
        self.xy0 = d.xpos[self.body][:2].copy()
        self.board_xy0 = d.xpos[self.board][:2].copy()
        self.d0: float | None = None
        self.d_slot_at_lift: float | None = None
        self.contacts: deque[bool] = deque(maxlen=CONTACT_WINDOW)
        self.pinched_since: float | None = None
        self.lifted_ever = False
        self.carried_s = 0.0
        self.last_t: float | None = None
        self.last_p: np.ndarray | None = None
        self.rest_since: float | None = None
        self.drop: dict | None = None
        self.drops = 0
        self.frozen = False
        self.seated_since: float | None = None
        self.geom_seated = False
        self.currently_seated = False
        self.placed = False
        self.level = 0
        self.raw: dict = {}

    def _support_still_seated(self) -> bool:
        if not self._support_infos:
            return True
        d = self.s.data
        Rb = d.xmat[self.board].reshape(3, 3)
        for sup_id, sup_x, sup_y, sup_z in self._support_infos:
            Rsup = d.xmat[sup_id].reshape(3, 3)
            rel = Rb.T @ (d.xpos[sup_id] - d.xpos[self.board])
            xy_err = float(np.hypot(rel[0] - sup_x, rel[1] - sup_y))
            dz = abs(float(rel[2] - sup_z))
            upright = float(Rsup[:, 2] @ Rb[:, 2])
            if not (xy_err <= ON_STUDS_XY_M and dz <= SEAT_TOL_Z_M + 0.0005 and upright > UPRIGHT_SEATED):
                return False
        return True

    def update(self, *, support_ok: bool = True) -> tuple[dict[str, bool], dict[str, float]]:
        s, d = self.s, self.s.data
        p = d.xpos[self.body]
        mid = s.midpoint()
        dist = body_surface_distance(s.model, d, self.body, mid)
        if self.d0 is None:
            self.d0 = max(dist, 1e-3)

        touching = s.touching(self.body)
        tip_set = set(s.tips)
        contact = bool(touching & tip_set)
        pinched = tip_set <= touching
        gripper_touch = bool(touching & s.gripper)
        self.contacts.append(contact)

        lift = float(p[2] - self.z0)
        lifted = contact and lift > LIFT_M

        Rb = d.xmat[self.board].reshape(3, 3)
        Rp = d.xmat[self.body].reshape(3, 3)
        rel = Rb.T @ (p - d.xpos[self.board])
        xy_err = float(np.hypot(rel[0] - self.slot_x, rel[1] - self.slot_y))
        seat_dz = float(rel[2] - self.expected_z)

        # Brick +Z alignment with board +Z (must be stud-side up, not inverted)
        upright = float(Rp[:, 2] @ Rb[:, 2])
        rel_R = Rb.T @ Rp
        brick_yaw = float(np.arctan2(rel_R[1, 0], rel_R[0, 0]))
        yaw_err_deg = _periodic_angle_err_deg(brick_yaw - self.slot_yaw_rad, self.yaw_period_rad)

        t = s.t
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        self.pinched_since = None if not pinched else (t if self.pinched_since is None else self.pinched_since)
        pinch_hold = 0.0 if self.pinched_since is None else (t - self.pinched_since)
        grasped_or_contact = ((pinched and pinch_hold >= GRASP_SETTLE_S) or lifted) if self.is_marker_rubric else contact
        support_ok = support_ok and self._support_still_seated()
        if lifted:
            if not self.lifted_ever or self.d_slot_at_lift is None:
                self.d_slot_at_lift = max(xy_err, 1e-2)
            self.lifted_ever = True
            self.carried_s += dt
            self.frozen = False

        off_desk = not (DESK_X[0] < p[0] < DESK_X[1] and DESK_Y[0] < p[1] < DESK_Y[1])
        speed = 0.0 if self.last_p is None or dt <= 0 else float(np.linalg.norm(p - self.last_p) / dt)
        self.last_p = p.copy()
        self.rest_since = None if (contact or speed > REST_SPEED) else (t if self.rest_since is None else self.rest_since)
        at_rest = self.rest_since is not None and (t - self.rest_since) >= REST_S

        layer_floor_z = BOARD_H + (self.spec.layer - 1) * BRICK_H
        at_target = (
            support_ok
            and xy_err < AT_TARGET_XY_M
            and float(rel[2]) > layer_floor_z - 0.002
            and upright > UPRIGHT_AT_TARGET
            and yaw_err_deg < AT_TARGET_YAW_DEG
        )
        on_studs = (
            support_ok
            and not pinched
            and xy_err < ON_STUDS_XY_M
            and ON_STUDS_Z_LO_M <= seat_dz <= ON_STUDS_Z_HI_M
            and upright > UPRIGHT_ON_STUDS
            and yaw_err_deg < ON_STUDS_YAW_DEG
        )
        geom_seated = (
            support_ok
            and xy_err <= SEAT_TOL_XY_M
            and abs(seat_dz) <= SEAT_TOL_Z_M
            and upright > UPRIGHT_SEATED
            and yaw_err_deg <= SEAT_YAW_DEG
        )
        seated_now = geom_seated and not gripper_touch and speed < REST_SPEED
        self.geom_seated = geom_seated
        self.seated_since = None if not seated_now else (t if self.seated_since is None else self.seated_since)
        hold = 0.0 if self.seated_since is None else (t - self.seated_since)
        seated = seated_now and hold >= HOLD_S
        self.currently_seated = seated_now
        if seated:
            self.placed = True

        if (
            self.lifted_ever
            and not self.placed
            and not contact
            and not on_studs
            and (lift < DROP_LIFT_M or off_desk or at_rest)
            and xy_err > AT_TARGET_XY_M
            and not self.frozen
        ):
            self.frozen = True
            self.drops += 1
            if self.drop is None:
                self.drop = dict(
                    t=round(t, 2),
                    xy=[round(float(p[0]), 4), round(float(p[1]), 4)],
                    distance_to_slot_m=round(xy_err, 4),
                    off_desk=off_desk,
                )

        checks = (
            dist < APPROACH_M or contact,
            grasped_or_contact,
            lifted,
            at_target,
            on_studs,
            seated,
        )
        while self.level < len(NAMES) and checks[self.level]:
            self.level += 1
        if seated:
            self.level = len(NAMES)

        board_moved = float(np.linalg.norm(d.xpos[self.board][:2] - self.board_xy0))
        displaced = float(np.linalg.norm(p[:2] - self.xy0))
        d_ref = self.d_slot_at_lift or max(xy_err, 0.12)
        seat_press_prog = float(np.clip(1.0 - max(0.0, abs(seat_dz) - SEAT_TOL_Z_M) / 0.0020, 0.0, 1.0)) if xy_err < ON_STUDS_XY_M else 0.0

        pred = {name: (self.level > k) for k, name in enumerate(NAMES)}
        prog = dict(
            approach=1.0 - min(dist / self.d0, 1.0),
            contact=sum(self.contacts) / CONTACT_WINDOW,
            lifted=min(max(lift, 0.0) / LIFT_M, 1.0) if contact else 0.0,
            at_target=(1.0 - min(xy_err / d_ref, 1.0)) if (contact or on_studs) else 0.0,
            on_studs=0.5 * (1.0 - min(xy_err / AT_TARGET_XY_M, 1.0)) + 0.5 * float(not pinched and xy_err < ON_STUDS_XY_M),
            seated=0.5 * seat_press_prog + 0.5 * min(hold / HOLD_S, 1.0),
        )
        self.raw = dict(
            level=self.level,
            d_finger_surface_m=round(dist, 4),
            contact=contact,
            pinched=pinched,
            lift_m=round(lift, 4),
            xy_err_mm=round(xy_err * 1e3, 2),
            seat_dz_mm=round(seat_dz * 1e3, 2),
            yaw_err_deg=round(yaw_err_deg, 1),
            upright=round(upright, 3),
            on_studs=on_studs,
            currently_seated=seated_now,
            carried_time_s=round(self.carried_s, 2),
            drops=self.drops,
            drop=self.drop,
            off_desk=off_desk,
            board_moved_m=round(board_moved, 4),
            displaced_m=round(displaced, 4),
        )
        return pred, prog


def lego_board_scorer(placements: tuple[LegoPlacement | LegoMarkerPlacement, ...]) -> type[DenseScorer]:
    """Build a ``DenseScorer`` class grading exact stud-grid placement, ``push in`` seating, and multi-layer stacking."""
    n = len(placements)
    assert n >= 1
    steps_per = getattr(placements[0], "steps_per_piece", 4)
    cursors_table = MARKER_CURSORS if steps_per == 3 else CURSORS

    class LegoBoardScorer(DenseScorer):
        STAGES = [
            (name if n == 1 else f"{p.body}_{name}", round((i + value) / n, 4), steps_per * i + cursor)
            for i, p in enumerate(placements)
            for name, value, cursor in zip(NAMES, VALUES, cursors_table, strict=True)
        ]
        PLACEMENTS = placements

        def _setup(self) -> None:
            self.ladders = [LegoLadder(self, p) for p in placements]

        def _reset(self) -> None:
            super()._reset()
            for ladder in self.ladders:
                ladder.reset()

        def _predicates(self) -> dict[str, bool]:
            pred: dict[str, bool] = {}
            prog: dict[str, float] = {}
            self.frozen = False
            for i, (p, ladder) in enumerate(zip(placements, self.ladders, strict=True)):
                prev_done = True if i == 0 else self.ladders[i - 1].placed
                lower_ok = all(
                    self.ladders[j].geom_seated
                    for j in range(i)
                    if placements[j].layer < p.layer
                )
                if prev_done or self.stage >= i * len(NAMES) - 1:
                    p_i, g_i = ladder.update(support_ok=lower_ok)
                    if not ladder.placed:
                        self.frozen = self.frozen or ladder.frozen
                else:
                    ladder.last_t = self.t
                    p_i = dict.fromkeys(NAMES, False)
                    g_i = dict.fromkeys(NAMES, 0.0)
                for name in NAMES:
                    key = name if n == 1 else f"{p.body}_{name}"
                    pred[key] = p_i[name]
                    prog[key] = g_i[name]
            # Final completion requires every target piece simultaneously seated on its target studs
            last_key = self.STAGES[-1][0]
            pred[last_key] = pred[last_key] and all(l.currently_seated and l.placed for l in self.ladders)
            self.progress = prog
            return pred

        def extra(self) -> dict:
            if n == 1:
                l0 = self.ladders[0]
                return dict(carried_time_s=round(l0.carried_s, 2), drop=l0.drop, drops=l0.drops, raw=l0.raw)
            objects = {
                p.body: dict(
                    span=list(p.span),
                    layer=p.layer,
                    carried_time_s=round(l.carried_s, 2),
                    drop=l.drop,
                    drops=l.drops,
                    placed=l.placed,
                    currently_seated=l.currently_seated,
                    raw=l.raw,
                )
                for p, l in zip(placements, self.ladders, strict=True)
            }
            return dict(
                carried_time_s=round(sum(l.carried_s for l in self.ladders), 2),
                objects=objects,
                drop=next((l.drop for l in self.ladders if l.drop), None),
                drops=sum(l.drops for l in self.ladders),
            )

        def motion_oracle(self) -> str:
            """Sim motion oracle matching annotation_rubric.md section 3.1 for the active subtask."""
            if self.cursor >= steps_per * n:
                return "up"
            piece_idx = min(max(self.cursor // steps_per, 0), n - 1)
            phase = self.cursor % steps_per
            lad = self.ladders[piece_idx]
            d = self.data
            mid = self.midpoint()
            brick_p = d.xpos[lad.body]
            Rb = d.xmat[lad.board].reshape(3, 3)
            slot_world = d.xpos[lad.board] + Rb @ np.array([lad.slot_x, lad.slot_y, lad.expected_z])
            if phase == 0:  # pick (merged approach + grasp)
                target = brick_p.copy()
                if np.hypot(target[0] - mid[0], target[1] - mid[1]) > 0.03:
                    target[2] = max(target[2] + 0.025, mid[2])
                return _oracle_motion_from_delta(target - mid)
            if steps_per == 3:
                if phase == 1:  # place (merged move + stud alignment + release)
                    target = slot_world.copy()
                    xy_d = float(np.hypot(target[0] - brick_p[0], target[1] - brick_p[1]))
                    if xy_d > 0.025:
                        target[2] += 0.015
                        return _oracle_motion_from_delta(target - brick_p)
                    if brick_p[2] > slot_world[2] + 0.006:
                        return "down"
                    return "neutral"
                # phase == 2: push in
                above_top = slot_world + np.array([0.0, 0.0, BRICK_H * 0.5])
                if np.hypot(above_top[0] - mid[0], above_top[1] - mid[1]) > 0.018:
                    return _oracle_motion_from_delta(above_top - mid)
                return "down" if not lad.geom_seated else "neutral"
            if phase == 1:  # legacy move to target studs
                target = slot_world.copy()
                if np.hypot(target[0] - brick_p[0], target[1] - brick_p[1]) > 0.025:
                    target[2] += 0.015
                return _oracle_motion_from_delta(target - brick_p)
            if phase == 2:  # legacy release
                return "neutral"
            # phase == 3: legacy push in
            above_top = slot_world + np.array([0.0, 0.0, BRICK_H * 0.5])
            if np.hypot(above_top[0] - mid[0], above_top[1] - mid[1]) > 0.018:
                return _oracle_motion_from_delta(above_top - mid)
            return "down" if not lad.geom_seated else "neutral"

    LegoBoardScorer.__name__ = "Lego_" + "_".join(p.body for p in placements)
    return LegoBoardScorer


HOLD_TARGET_TOL_M = 0.010   # <= 10 mm (~1.25 studs) XY error counts as reaching the target spot (reward = 1.0)
HOLD_DWELL_S = 0.25         # dwell within HOLD_TARGET_TOL_M before triggering early SUCCESS termination


def lego_hold_scorer(placement: LegoPlacement) -> type[DenseScorer]:
    """Distance-only scorer for held-brick coordinate-following evals (``lego_hold`` tier).

    The arm starts already holding ``placement.body`` and runs the single ``move <piece> to ...`` subtask.
    Both ``reward`` and ``dense`` equal the best normalized XY closeness to the target stud slot in ``[0, 1]``
    (``0.0`` = no closer than the start pose, ``1.0`` = reached within ``HOLD_TARGET_TOL_M`` = 10 mm).
    """

    class LegoHoldScorer(DenseScorer):
        STAGES = [("at_target", 1.0, 0)]
        PLACEMENTS = (placement,)

        def _setup(self) -> None:
            m = self.model
            self.body = m.body(placement.body).id
            self.board = m.body("lego_board").id
            self.slot_x, self.slot_y, self.expected_z, self.slot_yaw_rad, self.yaw_period_rad = placement.slot_geometry()

        def _reset(self) -> None:
            super()._reset()
            self.d0: float | None = None
            self.min_xy_err = float("inf")
            self.min_3d_err = float("inf")
            self.end_xy_err = float("inf")
            self.yaw_err_at_min_deg = 0.0
            self.brick_xy_at_min: list[float] = [0.0, 0.0]
            self.brick_xy_end: list[float] = [0.0, 0.0]
            self.dwell_since: float | None = None
            self.dropped = False
            self.carried_s = 0.0
            self.last_t: float | None = None

        def _predicates(self) -> dict[str, bool]:
            d = self.data
            p = d.xpos[self.body]
            Rb = d.xmat[self.board].reshape(3, 3)
            Rp = d.xmat[self.body].reshape(3, 3)
            rel = Rb.T @ (p - d.xpos[self.board])
            xy_err = float(np.hypot(rel[0] - self.slot_x, rel[1] - self.slot_y))
            d3_err = float(np.linalg.norm([rel[0] - self.slot_x, rel[1] - self.slot_y, rel[2] - self.expected_z]))
            if self.d0 is None:
                self.d0 = max(xy_err, HOLD_TARGET_TOL_M + 0.01)

            rel_R = Rb.T @ Rp
            brick_yaw = float(np.arctan2(rel_R[1, 0], rel_R[0, 0]))
            yaw_err_deg = _periodic_angle_err_deg(brick_yaw - self.slot_yaw_rad, self.yaw_period_rad)

            touching = self.touching(self.body)
            contact = bool(touching & set(self.tips))
            t = self.t
            dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
            self.last_t = t
            if contact:
                self.carried_s += dt
            elif xy_err > AT_TARGET_XY_M:
                self.dropped = True

            self.end_xy_err = xy_err
            self.brick_xy_end = [round(float(rel[0]) * 1e3, 1), round(float(rel[1]) * 1e3, 1)]
            if xy_err < self.min_xy_err:
                self.min_xy_err = xy_err
                self.min_3d_err = d3_err
                self.yaw_err_at_min_deg = yaw_err_deg
                self.brick_xy_at_min = list(self.brick_xy_end)

            closeness = (
                float(np.clip(1.0 - max(0.0, xy_err - HOLD_TARGET_TOL_M) / max(self.d0 - HOLD_TARGET_TOL_M, 0.01), 0.0, 1.0))
                if (contact or xy_err <= AT_TARGET_XY_M)
                else 0.0
            )
            self.progress = {"at_target": closeness}
            self.frozen = False

            if contact and xy_err <= HOLD_TARGET_TOL_M:
                if self.dwell_since is None:
                    self.dwell_since = t
            else:
                self.dwell_since = None
            reached = self.dwell_since is not None and (t - self.dwell_since) >= HOLD_DWELL_S
            return {"at_target": reached}

        def poll(self) -> int:
            cursor = super().poll()
            # Reward is purely how close the brick got to the target spot (in [0, 1], 1.0 at <= HOLD_TARGET_TOL_M).
            self.reward = round(float(self.dense), 4)
            return cursor

        def motion_oracle(self) -> str:
            d = self.data
            brick_p = d.xpos[self.body]
            Rb = d.xmat[self.board].reshape(3, 3)
            slot_world = d.xpos[self.board] + Rb @ np.array([self.slot_x, self.slot_y, self.expected_z + 0.010])
            return _oracle_motion_from_delta(slot_world - brick_p)

        def extra(self) -> dict:
            return dict(
                start_xy_err_mm=round(float(self.d0 or 0.0) * 1e3, 1),
                min_xy_err_mm=round(float(self.min_xy_err) * 1e3, 1) if np.isfinite(self.min_xy_err) else None,
                end_xy_err_mm=round(float(self.end_xy_err) * 1e3, 1) if np.isfinite(self.end_xy_err) else None,
                min_3d_err_mm=round(float(self.min_3d_err) * 1e3, 1) if np.isfinite(self.min_3d_err) else None,
                yaw_err_at_min_deg=round(float(self.yaw_err_at_min_deg), 1),
                target_board_xy_mm=[round(self.slot_x * 1e3, 1), round(self.slot_y * 1e3, 1)],
                brick_xy_at_min_board_mm=self.brick_xy_at_min,
                brick_xy_end_board_mm=self.brick_xy_end,
                dropped=self.dropped,
                carried_time_s=round(self.carried_s, 2),
            )

    LegoHoldScorer.__name__ = f"LegoHold_{placement.body}"
    return LegoHoldScorer


@dataclass(frozen=True)
class LegoPushOffSpec:
    """2026-12-30 ``push <piece> off the green board`` specification (annotation_rubric.md section 2)."""

    body: str
    piece: str
    half_extents_xy: tuple[float, float] = (0.0159, 0.0079)
    supports: tuple[tuple[str, tuple[int, int], tuple[int, int], int], ...] = ()
    modifier: str | None = None

    def subtasks(self) -> tuple[str, str]:
        mod = f"{self.modifier} " if self.modifier else ""
        return (
            f"push {mod}{self.piece} off the green board",
            "return home",
        )


PUSH_OFF_NAMES = ("approach", "contact", "pushed", "cleared")
PUSH_OFF_VALUES = (0.15, 0.35, 0.65, 1.00)
PUSH_OFF_CURSORS = (0, 0, 0, 1)
PUSH_OFF_MOVE_M = 0.012
BOARD_HALF_X_M = 0.5 * (BOARD_NX * PITCH)  # 0.064 m
BOARD_HALF_Y_M = 0.5 * (BOARD_NY * PITCH)  # 0.032 m


def lego_push_off_scorer(spec: LegoPushOffSpec) -> type[DenseScorer]:
    """Dense staged scorer for ``push <piece> off the green board`` -> ``return home``."""

    class LegoPushOffScorer(DenseScorer):
        STAGES = list(zip(PUSH_OFF_NAMES, PUSH_OFF_VALUES, PUSH_OFF_CURSORS, strict=True))
        PUSH_OFF_SPEC = spec
        PLACEMENTS = ()

        def _setup(self) -> None:
            m = self.model
            self.body = m.body(spec.body).id
            self.board = m.body("lego_board").id
            self._support_infos: list[tuple[int, float, float, float]] = []
            for sup_name, (sr1, sr2), (sc1, sc2), sup_layer in spec.supports:
                sup_id = m.body(sup_name).id
                p0 = board_stud_xy(sc1, BOARD_NY - 1 - sr2)
                p1 = board_stud_xy(sc2, BOARD_NY - 1 - sr1)
                self._support_infos.append((
                    sup_id,
                    0.5 * (p0[0] + p1[0]),
                    0.5 * (p0[1] + p1[1]),
                    BOARD_H + (sup_layer - 1) * BRICK_H + BRICK_H / 2.0,
                ))

        def _reset(self) -> None:
            super()._reset()
            d = self.data
            Rb = d.xmat[self.board].reshape(3, 3)
            self.rel0 = (Rb.T @ (d.xpos[self.body] - d.xpos[self.board]))[:2].copy()
            self.board_xy0 = d.xpos[self.board][:2].copy()
            self.d0: float | None = None
            self.contacts: deque[bool] = deque(maxlen=CONTACT_WINDOW)
            self.level = 0
            self.last_t: float | None = None
            self.last_p: np.ndarray | None = None
            self.clear_since: float | None = None
            self.raw: dict = {}

        def _supports_ok(self) -> bool:
            d = self.data
            Rb = d.xmat[self.board].reshape(3, 3)
            for sup_id, sup_x, sup_y, sup_z in self._support_infos:
                Rsup = d.xmat[sup_id].reshape(3, 3)
                rel = Rb.T @ (d.xpos[sup_id] - d.xpos[self.board])
                xy_err = float(np.hypot(rel[0] - sup_x, rel[1] - sup_y))
                dz = abs(float(rel[2] - sup_z))
                upright = float(Rsup[:, 2] @ Rb[:, 2])
                if not (xy_err <= ON_STUDS_XY_M and dz <= SEAT_TOL_Z_M + 0.0005 and upright > UPRIGHT_SEATED):
                    return False
            return True

        def _brick_board_clearance_m(self) -> float:
            """Signed clearance outside ``lego_board`` footprint (> 0 means brick's oriented footprint is completely off the board)."""
            d = self.data
            Rb = d.xmat[self.board].reshape(3, 3)
            Rp = d.xmat[self.body].reshape(3, 3)
            rel = Rb.T @ (d.xpos[self.body] - d.xpos[self.board])
            rel_R = Rb.T @ Rp
            hx_b, hy_b = spec.half_extents_xy
            ext_x = abs(float(rel_R[0, 0])) * hx_b + abs(float(rel_R[0, 1])) * hy_b
            ext_y = abs(float(rel_R[1, 0])) * hx_b + abs(float(rel_R[1, 1])) * hy_b
            clear_x = abs(float(rel[0])) - (BOARD_HALF_X_M + ext_x)
            clear_y = abs(float(rel[1])) - (BOARD_HALF_Y_M + ext_y)
            return float(max(clear_x, clear_y))

        def _predicates(self) -> dict[str, bool]:
            d = self.data
            p = d.xpos[self.body]
            mid = self.midpoint()
            dist = body_surface_distance(self.model, d, self.body, mid)
            if self.d0 is None:
                self.d0 = max(dist, 1e-3)

            touching = self.touching(self.body)
            gripper_touch = bool(touching & self.gripper)
            self.contacts.append(gripper_touch)

            Rb = d.xmat[self.board].reshape(3, 3)
            rel = Rb.T @ (p - d.xpos[self.board])
            moved_m = float(np.hypot(rel[0] - self.rel0[0], rel[1] - self.rel0[1]))
            clearance_m = self._brick_board_clearance_m()

            t = self.t
            dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
            self.last_t = t
            speed = 0.0 if self.last_p is None or dt <= 0 else float(np.linalg.norm(p - self.last_p) / dt)
            self.last_p = p.copy()

            on_desk = DESK_X[0] < p[0] < DESK_X[1] and DESK_Y[0] < p[1] < DESK_Y[1]
            on_table_z = float(p[2]) < 0.018
            sup_ok = self._supports_ok()

            clear_now = sup_ok and on_desk and on_table_z and clearance_m >= 0.001 and not gripper_touch and speed < REST_SPEED
            self.clear_since = None if not clear_now else (t if self.clear_since is None else self.clear_since)
            hold = 0.0 if self.clear_since is None else (t - self.clear_since)
            cleared = clear_now and hold >= HOLD_S

            checks = (
                dist < APPROACH_M or gripper_touch,
                gripper_touch,
                sup_ok and moved_m >= PUSH_OFF_MOVE_M,
                cleared,
            )
            while self.level < len(PUSH_OFF_NAMES) and checks[self.level]:
                self.level += 1
            if cleared:
                self.level = len(PUSH_OFF_NAMES)

            self.frozen = not on_desk or not sup_ok
            self.progress = dict(
                approach=1.0 - min(dist / self.d0, 1.0),
                contact=sum(self.contacts) / CONTACT_WINDOW,
                pushed=float(np.clip(moved_m / 0.035, 0.0, 1.0)) if sup_ok else 0.0,
                cleared=0.5 * float(np.clip((clearance_m + 0.025) / 0.026, 0.0, 1.0)) + 0.5 * min(hold / HOLD_S, 1.0),
            )
            self.raw = dict(
                level=self.level,
                d_finger_surface_m=round(dist, 4),
                gripper_touch=gripper_touch,
                moved_mm=round(moved_m * 1e3, 2),
                board_clearance_mm=round(clearance_m * 1e3, 2),
                supports_ok=sup_ok,
                on_desk=on_desk,
                cleared=cleared,
            )
            return {name: (self.level > k) for k, name in enumerate(PUSH_OFF_NAMES)}

        def motion_oracle(self) -> str:
            if self.cursor >= 1:
                return "up"
            if self._brick_board_clearance_m() >= 0.001:
                return "up"
            d = self.data
            mid = self.midpoint()
            brick_p = d.xpos[self.body]
            behind = brick_p + np.array([0.020, 0.0, 0.004])
            if np.hypot(behind[0] - mid[0], behind[1] - mid[1]) > 0.028 and mid[0] < brick_p[0] + 0.005:
                target = behind.copy()
                target[2] = max(target[2] + 0.025, mid[2])
                return _oracle_motion_from_delta(target - mid)
            return "backward"

        def extra(self) -> dict:
            return dict(raw=self.raw)

    LegoPushOffScorer.__name__ = f"LegoPushOff_{spec.body}"
    return LegoPushOffScorer
