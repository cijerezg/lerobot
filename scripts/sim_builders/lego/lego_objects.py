"""Procedural LEGO System pieces and 8x16 green baseplate for the reBot twin desk,
with hollow-underside brick geometry and colliding top/board studs for physical stud
insertion and multi-layer brick-on-brick stacking.

Follows ``annotation_rubric.md`` section 2.1 (``build on the green board``, 2026-12-13):
- 8x16 green baseplate (63.8 x 127.8 x 3.2 mm slab + 1.7 mm studs) with the glued yellow
  2x2 L-corner marker covering ``(0, 0)``, ``(1, 0)``, and ``(0, 1)``.
  In board-local coordinates (aligned with world frame at ``yaw = 0 deg``, where ``+x`` goes
  away from the robot / down in the top view and ``+y`` goes to the robot's left / right in
  the top view):
  - ``(0, 0)`` is the ``(+x, +y)`` corner (bottom-right in top view at ``yaw = 0 deg``;
    bottom-left in top view when rotated to ``yaw = -90 deg``).
  - ``ix in 0..15`` runs along the long 16-stud edge away from ``(0, 0)`` (``-x_local``).
  - ``iy in 0..7`` runs along the short 8-stud edge away from ``(0, 0)`` (``-y_local``).
- Standard hollow LEGO bricks (9.6 mm tall + 1.7 mm studs): ``2x6``, ``2x4``, ``2x3``,
  ``2x2``, ``1x6``, ``1x4``, and ``2x2 corner``, with 4 (or 6) outer walls, top roof,
  underside centre clutch tubes (or ``1xN`` cross-pins), and spherical top stud-dome
  colliders so bricks physically clutch both onto the board and onto lower bricks.
- Flat plates/tiles (3.2 mm tall) for table distractors.

Physical stud insertion & stacking (contact bitmask separation):
- Bit 1 (contype/conaffinity 1): table, robot fingers, board slab, brick roofs.
- Bit 2 (contype/conaffinity 2): board and brick top stud domes (r = 1.85 mm spheres).
- Bits 1|2 = 3 (contype/conaffinity 3): brick underside perimeter walls, clutch tubes, and pins.
  Robot fingers (bit 1) never snag on top stud domes (bit 2), while upper bricks' hollow
  undersides (bit 3) self-centre onto stud domes (bit 2) and seat flush onto the board slab
  or lower brick roof (bit 1), locking laterally by ~0.6 mm clearance.
"""

from __future__ import annotations

import re

CONTACT = 'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001 0.5 2"'
STUD_CONTACT = 'condim="3" solref="0.006 1" solimp="0.90 0.98 0.001 0.5 2"'
COL_ROOF = f'group="3" contype="1" conaffinity="1" friction="0.85 0.005 0.0001" {CONTACT}'
COL_HOLLOW = f'group="3" contype="3" conaffinity="3" friction="0.85 0.005 0.0001" {CONTACT}'
COL_STUD = f'group="3" contype="2" conaffinity="2" friction="0.35 0.002 0.0001" {STUD_CONTACT}'
BOARD_SOLID = f'group="2" contype="1" conaffinity="1" friction="1.25 0.010 0.0003" {CONTACT}'
VIS = 'mass="0" group="2" contype="0" conaffinity="0"'
REGION = 'mass="0" group="5" contype="0" conaffinity="0" rgba="0 1 0 0.2"'

# Standard LEGO System dimensions (metres)
PITCH = 0.008
CLEARANCE = 0.0002
STUD_R = 0.0024
STUD_H = 0.0017
STUD_COL_R = 0.00185   # spherical stud dome collider: smooth self-centering chamfer + ~0.6 mm seated clearance
PLATE_H = 0.0032
BRICK_H = 3 * PLATE_H  # 0.0096 m
WALL_T = 0.00145       # outer wall thickness (real LEGO = 1.5 mm)
ROOF_H = 0.0020        # top roof thickness (leaves 7.6 mm hollow underside cavity)
TUBE_R = 0.00305       # underside 2x2 centre tube collider radius (real = 3.255 mm; 0.75 mm clearance to stud dome)
TUBE_VIS_R = 0.0032    # visual underside tube radius
PIN_R = 0.00145        # underside 1xN centre pin collider radius (0.70 mm clearance to stud dome)
PIN_VIS_R = 0.00155

# 8x16 green baseplate: long axis (16 studs) along board x, short axis (8 studs) along board y
BOARD_NX = 16
BOARD_NY = 8
BOARD_X = BOARD_NX * PITCH - CLEARANCE  # 0.1278 m
BOARD_Y = BOARD_NY * PITCH - CLEARANCE  # 0.0638 m
BOARD_H = PLATE_H                       # 0.0032 m (slab height)
BOARD_MASS = 0.140                      # stays planted during stud insertion and multi-layer press
BOARD_REGION_INSET = 0.004
BOARD_REGION_H = 0.035                  # covers up to 3 stacked brick layers
CORNER_CELLS: frozenset[tuple[int, int]] = frozenset({(0, 0), (1, 0), (0, 1)})

# 2026-12-30 6-marker 8x16 green board (annotation_rubric.md section 2.1):
# In wrist/robot perspective (r in 0..7 from far +X to near -X; c in 0..15 from robot left +Y to right -Y),
# mapped onto lego_board at yaw ~ +93 deg via (ix, iy) = (c, 7 - r):
MARKER_SPECS_RC: tuple[tuple[str, str, tuple[tuple[int, int], ...]], ...] = (
    ("orange", "marker_orange", ((0, 0), (0, 1), (1, 0))),
    ("black",  "marker_black",  ((0, 7), (0, 8))),
    ("white",  "marker_white",  ((0, 14), (0, 15), (1, 15))),
    ("yellow", "marker_yellow", ((7, 0), (7, 1), (6, 0))),
    ("tan",    "marker_tan",    ((7, 7), (7, 8))),
    ("brown",  "marker_brown",  ((7, 14), (7, 15), (6, 15))),
)


def rc_to_stud(r: int, c: int) -> tuple[int, int]:
    """Convert 2026-12-30 wrist-perspective (row r in 0..7, col c in 0..15) to lego_board (ix, iy)."""
    if not (0 <= r < BOARD_NY and 0 <= c < BOARD_NX):
        raise ValueError(f"(r={r}, c={c}) out of bounds for 8x16 green board")
    return (c, BOARD_NY - 1 - r)


def rc_span_to_board_span(r1: int, r2: int, c1: int, c2: int) -> tuple[int, int, int, int]:
    """Convert wrist-perspective inclusive span (r1..r2, c1..c2) to lego_board (x1, y1, x2, y2)."""
    if not (0 <= r1 <= r2 < BOARD_NY and 0 <= c1 <= c2 < BOARD_NX):
        raise ValueError(f"Invalid (r1..r2, c1..c2) = ({r1}..{r2}, {c1}..{c2}) on 8x16 board")
    return (c1, BOARD_NY - 1 - r2, c2, BOARD_NY - 1 - r1)


MARKER_CELLS: frozenset[tuple[int, int]] = frozenset(
    rc_to_stud(r, c) for _, _, cells in MARKER_SPECS_RC for r, c in cells
)

# Target slot box half-extents for StepReward (brick centre must be within +-3.2 mm xy and +-0.9 mm z of seated pose)
TARGET_SLOT_XY_TOL = 0.0032
TARGET_SLOT_Z_TOL = 0.0009

# Calibrated LEGO colours sampled from 2026-12-13..2026-12-31 top & wrist frames
COLORS: dict[str, str] = {
    "white":         "0.94 0.95 0.95 1",
    "board_green":   "0.01 0.41 0.21 1",
    "yellow_corner": "0.92 0.80 0.28 1",
    "marker_orange": "0.94 0.44 0.14 1",
    "marker_black":  "0.06 0.07 0.07 1",
    "marker_white":  "0.93 0.94 0.94 1",
    "marker_yellow": "0.93 0.84 0.36 1",
    "marker_tan":    "0.73 0.73 0.60 1",
    "marker_brown":  "0.58 0.35 0.21 1",
    "black":         "0.06 0.07 0.07 1",
    "light_blue":    "0.46 0.74 0.90 1",
    "green":         "0.02 0.61 0.30 1",
    "dark_brown":    "0.22 0.12 0.06 1",
    "brown":         "0.58 0.35 0.21 1",
    "grey":          "0.48 0.56 0.61 1",
    "tan":           "0.73 0.73 0.59 1",
    "orange":        "0.94 0.46 0.14 1",
    "yellow":        "0.93 0.83 0.32 1",
    "red":           "0.82 0.12 0.10 1",
}

PIECE_COLORS: tuple[str, ...] = (
    "light_blue",
    "dark_brown",
    "yellow",
    "orange",
    "white",
    "green",
    "brown",
    "black",
    "grey",
    "tan",
    "red",
)

COLOR_LABELS: dict[str, str] = {c: c.replace("_", " ") for c in PIECE_COLORS}

# Shape catalogue: (nx >= ny, ny, plates, is_corner, is_tile)
SHAPES: dict[str, tuple[int, int, int, bool, bool]] = {
    "2x6":       (6, 2, 3, False, False),
    "2x4":       (4, 2, 3, False, False),
    "2x3":       (3, 2, 3, False, False),
    "2x2":       (2, 2, 3, False, False),
    "1x6":       (6, 1, 3, False, False),
    "1x4":       (4, 1, 3, False, False),
    "corner":    (2, 2, 3, True,  False),
    "plate_2x4": (4, 2, 1, False, False),
    "plate_1x6": (6, 1, 1, False, False),
    "tile_2x6":  (6, 2, 1, False, True),
    "tile_2x4":  (4, 2, 1, False, True),
}

SHAPE_LABELS: dict[str, str] = {
    "2x6":    "2x6",
    "2x4":    "2x4",
    "2x3":    "2x3",
    "2x2":    "2x2",
    "1x6":    "1x6",
    "1x4":    "1x4",
    "corner": "2x2 corner",
}


def _v(*xs: float) -> str:
    return " ".join(f"{x:.5f}" for x in xs)


def _body(name: str, geoms: list[str]) -> str:
    lines = [f'    <body name="{name}" pos="0 0 0" quat="1 0 0 0">', "      <freejoint />"]
    lines += [f"      <geom {g} />" for g in geoms]
    lines.append("    </body>\n")
    return "\n".join(lines)


def _stud_centers(nx: int, ny: int) -> list[tuple[float, float]]:
    """Local (x, y) stud centres for an nx x ny grid centred at (0, 0)."""
    x0 = -(nx - 1) * PITCH / 2.0
    y0 = -(ny - 1) * PITCH / 2.0
    return [(x0 + ix * PITCH, y0 + iy * PITCH) for ix in range(nx) for iy in range(ny)]


def _brick_mass(n_studs: int, plates: int) -> float:
    """Stabilized ABS mass (3-10 g for standard bricks) for crisp MuJoCo contacts."""
    return max(0.0028, 0.00028 * n_studs * plates)


def parse_piece_name(name: str) -> tuple[str, str, str] | None:
    """Parse ``lego_<color>_<shape>[_<k>]`` (target), ``lego_base_<color>_<shape>[_<k>]`` (pre-seated support),
    or ``lego_dist_<color>_<shape>[_<k>]`` (distractor)."""
    if name == "lego_board":
        return None
    base = re.sub(r"_\d+$", "", name)
    if base.startswith("lego_dist_"):
        kind, rest = "dist", base[len("lego_dist_"):]
    elif base.startswith("lego_base_"):
        kind, rest = "base", base[len("lego_base_"):]
    elif base.startswith("lego_"):
        kind, rest = "target", base[len("lego_"):]
    else:
        raise ValueError(f"Unrecognized LEGO body name: {name!r}")
    for color in sorted(PIECE_COLORS, key=len, reverse=True):
        prefix = f"{color}_"
        if rest.startswith(prefix):
            shape = rest[len(prefix):]
            if shape in SHAPES:
                return (kind, color, shape)
    raise ValueError(f"Unrecognized LEGO body name: {name!r}")


def piece_label(name: str) -> str:
    """Rubric section 2.1 piece noun ``<color> <WxL>`` (e.g. ``'white 2x6'``, ``'light blue 2x4'``, ``'white 2x2 corner'``)."""
    parsed = parse_piece_name(name)
    if parsed is None:
        raise ValueError("lego_board is not a movable piece")
    _, color, shape = parsed
    if shape not in SHAPE_LABELS:
        raise ValueError(f"Shape {shape!r} has no rubric piece label")
    return f"{COLOR_LABELS[color]} {SHAPE_LABELS[shape]}"


def is_symmetric_piece(name: str) -> bool:
    """True for 2x2 squares and 2x2 corner pieces (rubric section 2.1: omit 'along long/short side')."""
    parsed = parse_piece_name(name)
    if parsed is None:
        return True
    _, _, shape = parsed
    nx, ny, _, is_corner, _ = SHAPES[shape]
    return nx == ny or is_corner


def rest_z(name: str) -> float:
    """Body origin height above the resting surface (0 for lego_board, h/2 for bricks/plates)."""
    parsed = parse_piece_name(name)
    if parsed is None:
        return 0.0
    _, _, shape = parsed
    _, _, plates, _, _ = SHAPES[shape]
    return plates * PLATE_H / 2.0


def is_target(name: str) -> bool:
    parsed = parse_piece_name(name)
    return parsed is not None and parsed[0] == "target"


def board_stud_xy(ix: int, iy: int) -> tuple[float, float]:
    """Board-local (x, y) of rubric stud (ix, iy) on the 8x16 green board (ix in 0..15, iy in 0..7).

    ``(0, 0)`` is the outermost corner stud under the glued yellow 2x2 L-corner at ``(+X_local, +Y_local)``;
    ``ix`` increases along ``-X_local`` (16-stud long edge) and ``iy`` increases along ``-Y_local`` (8-stud short edge).
    """
    if not (0 <= ix < BOARD_NX and 0 <= iy < BOARD_NY):
        raise ValueError(f"Stud ({ix}, {iy}) out of bounds for {BOARD_NX}x{BOARD_NY} board")
    lx = ((BOARD_NX - 1) / 2.0 - ix) * PITCH
    ly = ((BOARD_NY - 1) / 2.0 - iy) * PITCH
    return (lx, ly)


def span_slot(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    shape: str,
    *,
    open_xy: tuple[int, int] | None = None,
    layer: int = 1,
    marker_board: bool = False,
) -> tuple[float, float, float, float]:
    """Convert rubric target coordinates ``(x1, y1)-(x2, y2)`` (+ optional ``open (xo, yo)`` and ``layer >= 1``)
    into board-local ``(slot_x, slot_y, expected_z, slot_yaw_deg)``.
    """
    if not (0 <= x1 <= x2 < BOARD_NX and 0 <= y1 <= y2 < BOARD_NY):
        raise ValueError(f"Invalid stud span ({x1}, {y1})-({x2}, {y2})")
    if layer < 1:
        raise ValueError(f"layer must be >= 1, got {layer}")
    nx, ny, plates, is_corner, _ = SHAPES[shape]
    dx = x2 - x1 + 1
    dy = y2 - y1 + 1
    if sorted((dx, dy)) != sorted((nx, ny)):
        raise ValueError(f"Shape {shape!r} ({nx}x{ny}) does not match stud span ({x1}, {y1})-({x2}, {y2}) ({dx}x{dy})")

    occupied = {(ix, iy) for ix in range(x1, x2 + 1) for iy in range(y1, y2 + 1)}
    if is_corner:
        if open_xy is None:
            raise ValueError("2x2 corner placement requires open_xy=(xo, yo)")
        corners = {(x1, y1), (x2, y1), (x2, y2), (x1, y2)}
        if open_xy not in corners:
            raise ValueError(f"open_xy={open_xy} must be one of the 4 corners {sorted(corners)}")
        occupied.remove(open_xy)
        # In corner_brick_body, the missing notch is at (+P/2, +P/2) in brick-local coordinates.
        # Since board lx decreases with ix and ly decreases with iy:
        yaw_map = {
            (x1, y1): 0.0,
            (x2, y1): 90.0,
            (x2, y2): 180.0,
            (x1, y2): -90.0,
        }
        slot_yaw_deg = yaw_map[open_xy]
    else:
        if open_xy is not None:
            raise ValueError(f"Non-corner shape {shape!r} must not specify open_xy")
        slot_yaw_deg = 0.0 if (nx == ny or dx == nx) else 90.0

    blocked = MARKER_CELLS if marker_board else CORNER_CELLS
    if layer == 1 and (occupied & blocked):
        raise ValueError(f"Layer-1 span ({x1}, {y1})-({x2}, {y2}) overlaps permanent board marker {sorted(occupied & blocked)}")

    sx0, sy0 = board_stud_xy(x1, y1)
    sx1, sy1 = board_stud_xy(x2, y2)
    slot_x = 0.5 * (sx0 + sx1)
    slot_y = 0.5 * (sy0 + sy1)
    expected_z = BOARD_H + (layer - 1) * BRICK_H + (plates * PLATE_H) / 2.0
    return (slot_x, slot_y, expected_z, slot_yaw_deg)


def lego_board_body(
    name: str = "lego_board",
    target_markers: list[tuple[str, float, float, float]] | tuple[tuple[str, float, float, float], ...] = (),
    *,
    marker_board: bool = False,
) -> str:
    """8x16 green LEGO baseplate with colliding stud domes, permanent corner/edge markers, and target slot boxes."""
    hx, hy, hz = BOARD_X / 2.0, BOARD_Y / 2.0, BOARD_H / 2.0
    rgba = COLORS["board_green"]
    geoms = [
        f'name="{name}_slab" type="box" size="{_v(hx, hy, hz)}" pos="{_v(0.0, 0.0, hz)}" '
        f'mass="{BOARD_MASS:.4f}" rgba="{rgba}" {BOARD_SOLID}',
    ]
    stud_vis_z = BOARD_H + STUD_H / 2.0
    stud_col_z = BOARD_H + 0.00005  # dome top at BOARD_H + 1.90 mm
    blocked = MARKER_CELLS if marker_board else CORNER_CELLS
    for ix in range(BOARD_NX):
        for iy in range(BOARD_NY):
            if (ix, iy) in blocked:
                continue
            sx, sy = board_stud_xy(ix, iy)
            geoms.append(
                f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_vis_z)}" rgba="{rgba}" {VIS}'
            )
            geoms.append(
                f'name="{name}_stud_{ix}_{iy}" type="sphere" size="{STUD_COL_R:.5f}" '
                f'pos="{_v(sx, sy, stud_col_z)}" mass="0.00001" {COL_STUD}'
            )

    cy_z = BOARD_H + PLATE_H / 2.0
    if marker_board:
        # 2026-12-30 6-marker board: 4 corners (orange, white, yellow, brown) + 2 center 1x2s (black, tan)
        col_inset = 0.00028  # slight edge bevel on glued 3.2 mm marker plates so adjacent bricks slide smoothly into corner notches
        vis_inset = CLEARANCE / 2.0
        for mtag, ckey, rc_cells in MARKER_SPECS_RC:
            mc = COLORS[ckey]
            studs_ij = [rc_to_stud(r, c) for r, c in rc_cells]
            # Group horizontal 2-stud bar (first two cells share row r -> share iy) + optional 3rd corner-leg stud
            (ix0, iy0), (ix1, iy1) = studs_ij[0], studs_ij[1]
            s0x, s0y = board_stud_xy(ix0, iy0)
            s1x, s1y = board_stud_xy(ix1, iy1)
            bar_pos = (0.5 * (s0x + s1x), 0.5 * (s0y + s1y), cy_z)
            bar_col_sz = (PITCH - col_inset, PITCH / 2.0 - col_inset, PLATE_H / 2.0)
            bar_vis_sz = (PITCH - vis_inset, PITCH / 2.0 - vis_inset, PLATE_H / 2.0)
            geoms.append(
                f'name="{name}_mk_{mtag}_bar" type="box" size="{_v(*bar_col_sz)}" pos="{_v(*bar_pos)}" '
                f'mass="0.0004" group="3" contype="1" conaffinity="1" friction="1.25 0.010 0.0003" {CONTACT}'
            )
            geoms.append(
                f'type="box" size="{_v(*bar_vis_sz)}" pos="{_v(*bar_pos)}" rgba="{mc}" {VIS}'
            )
            if len(studs_ij) == 3:
                ix2, iy2 = studs_ij[2]
                s2x, s2y = board_stud_xy(ix2, iy2)
                leg_pos = (s2x, s2y, cy_z)
                leg_col_sz = (PITCH / 2.0 - col_inset, PITCH / 2.0 - col_inset, PLATE_H / 2.0)
                leg_vis_sz = (PITCH / 2.0 - vis_inset, PITCH / 2.0 - vis_inset, PLATE_H / 2.0)
                geoms.append(
                    f'name="{name}_mk_{mtag}_leg" type="box" size="{_v(*leg_col_sz)}" pos="{_v(*leg_pos)}" '
                    f'mass="0.0002" group="3" contype="1" conaffinity="1" friction="1.25 0.010 0.0003" {CONTACT}'
                )
                geoms.append(
                    f'type="box" size="{_v(*leg_vis_sz)}" pos="{_v(*leg_pos)}" rgba="{mc}" {VIS}'
                )
            for ix, iy in studs_ij:
                sx, sy = board_stud_xy(ix, iy)
                geoms.append(
                    f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" '
                    f'pos="{_v(sx, sy, BOARD_H + PLATE_H + STUD_H / 2.0)}" rgba="{mc}" {VIS}'
                )
                geoms.append(
                    f'name="{name}_stud_{ix}_{iy}" type="sphere" size="{STUD_COL_R:.5f}" '
                    f'pos="{_v(sx, sy, BOARD_H + PLATE_H + 0.00005)}" mass="0.00001" {COL_STUD}'
                )
    else:
        # Legacy 1-marker board: glued yellow 2x2 L-corner marker on (0, 0), (1, 0), (0, 1) -> (+X_local, +Y_local) corner
        yc = COLORS["yellow_corner"]
        s00x, s00y = board_stud_xy(0, 0)
        s10x, s10y = board_stud_xy(1, 0)
        s01x, s01y = board_stud_xy(0, 1)
        leg1_sz = (PITCH - CLEARANCE / 2, PITCH / 2 - CLEARANCE / 2, PLATE_H / 2)
        leg1_pos = (0.5 * (s00x + s10x), s00y, cy_z)
        geoms.append(
            f'name="{name}_yellow_leg1" type="box" size="{_v(*leg1_sz)}" pos="{_v(*leg1_pos)}" '
            f'mass="0.0004" rgba="{yc}" {BOARD_SOLID}'
        )
        leg2_sz = (PITCH / 2 - CLEARANCE / 2, PITCH / 2 - CLEARANCE / 2, PLATE_H / 2)
        leg2_pos = (s01x, s01y, cy_z)
        geoms.append(
            f'name="{name}_yellow_leg2" type="box" size="{_v(*leg2_sz)}" pos="{_v(*leg2_pos)}" '
            f'mass="0.0002" rgba="{yc}" {BOARD_SOLID}'
        )
        for ix, iy in sorted(CORNER_CELLS):
            sx, sy = board_stud_xy(ix, iy)
            geoms.append(
                f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" '
                f'pos="{_v(sx, sy, BOARD_H + PLATE_H + STUD_H / 2.0)}" rgba="{yc}" {VIS}'
            )
            geoms.append(
                f'name="{name}_stud_{ix}_{iy}" type="sphere" size="{STUD_COL_R:.5f}" '
                f'pos="{_v(sx, sy, BOARD_H + PLATE_H + 0.00005)}" mass="0.00001" {COL_STUD}'
            )

    # Group-5 board-wide region + per-piece exact target slot boxes for StepReward
    rx = hx - BOARD_REGION_INSET
    ry = hy - BOARD_REGION_INSET
    rz = BOARD_REGION_H / 2.0
    geoms.append(
        f'name="{name}_region" type="box" size="{_v(rx, ry, rz)}" pos="{_v(0.0, 0.0, BOARD_H + rz)}" {REGION}'
    )
    for marker in target_markers:
        if len(marker) == 4:
            marker_name, mx, my, mz = marker
            msx, msy, msz = TARGET_SLOT_XY_TOL, TARGET_SLOT_XY_TOL, TARGET_SLOT_Z_TOL
        else:
            marker_name, mx, my, mz, msx, msy, msz = marker
        geoms.append(
            f'name="{marker_name}" type="box" size="{_v(msx, msy, msz)}" '
            f'pos="{_v(mx, my, mz)}" {REGION}'
        )
    return _body(name, geoms)


def brick_body(
    name: str,
    nx: int,
    ny: int,
    color: str,
    plates: int = 3,
    tile: bool = False,
    *,
    marker_palette: bool = False,
) -> str:
    """Rectangular LEGO brick (hollow underside with walls + clutch tubes/pins + colliding top studs) or flat plate/tile."""
    lx = nx * PITCH - CLEARANCE
    ly = ny * PITCH - CLEARANCE
    h = plates * PLATE_H
    mass = _brick_mass(nx * ny, plates)
    # In the 2026-12-30 real kit, 'brown 2x4' is dark chocolate brown while 'brown 2x2' is warm caramel medium-brown.
    vis_color = "dark_brown" if (marker_palette and color == "brown" and (nx, ny) == (4, 2)) else color
    rgba = COLORS[vis_color]

    if plates == 1:
        geoms = [
            f'name="{name}_col" type="box" size="{_v(lx / 2, ly / 2, h / 2)}" mass="{mass:.5f}" {COL_ROOF}',
            f'type="box" size="{_v(lx / 2, ly / 2, h / 2)}" rgba="{rgba}" {VIS}',
        ]
    else:
        cav_h = h - ROOF_H
        roof_z = h / 2.0 - ROOF_H / 2.0
        wall_z = -h / 2.0 + cav_h / 2.0
        hx, hy = lx / 2.0, ly / 2.0
        wt = WALL_T
        m_roof = mass * 0.40
        m_wall = mass * 0.15
        walls = [
            ("north", (hx, wt / 2, cav_h / 2), (0.0,  hy - wt / 2, wall_z)),
            ("south", (hx, wt / 2, cav_h / 2), (0.0, -hy + wt / 2, wall_z)),
            ("east",  (wt / 2, hy - wt, cav_h / 2), ( hx - wt / 2, 0.0, wall_z)),
            ("west",  (wt / 2, hy - wt, cav_h / 2), (-hx + wt / 2, 0.0, wall_z)),
        ]
        geoms = [
            f'name="{name}_roof" type="box" size="{_v(hx, hy, ROOF_H / 2)}" pos="{_v(0.0, 0.0, roof_z)}" '
            f'mass="{m_roof:.5f}" {COL_ROOF}',
            f'type="box" size="{_v(hx, hy, ROOF_H / 2)}" pos="{_v(0.0, 0.0, roof_z)}" rgba="{rgba}" {VIS}',
        ]
        for tag, sz, pos in walls:
            geoms.append(
                f'name="{name}_wall_{tag}" type="box" size="{_v(*sz)}" pos="{_v(*pos)}" '
                f'mass="{m_wall:.5f}" {COL_HOLLOW}'
            )
            geoms.append(
                f'type="box" size="{_v(*sz)}" pos="{_v(*pos)}" rgba="{rgba}" {VIS}'
            )
        tube_h = cav_h - 0.0002
        tube_z = -h / 2.0 + 0.0002 + tube_h / 2.0
        if nx >= 2 and ny >= 2:
            # Underside centre clutch tubes between 2x2 stud quads
            tx0 = -(nx - 2) * PITCH / 2.0
            ty0 = -(ny - 2) * PITCH / 2.0
            for ix in range(nx - 1):
                for iy in range(ny - 1):
                    tx, ty = tx0 + ix * PITCH, ty0 + iy * PITCH
                    geoms.append(
                        f'name="{name}_tube_{ix}_{iy}" type="cylinder" size="{_v(TUBE_R, tube_h / 2)}" '
                        f'pos="{_v(tx, ty, tube_z)}" mass="0.00005" {COL_HOLLOW}'
                    )
                    geoms.append(
                        f'type="cylinder" size="{_v(TUBE_VIS_R, tube_h / 2)}" '
                        f'pos="{_v(tx, ty, tube_z)}" rgba="{rgba}" {VIS}'
                    )
        elif nx >= 2 and ny == 1:
            # Underside 1xN centre clutch pins between adjacent studs
            tx0 = -(nx - 2) * PITCH / 2.0
            for ix in range(nx - 1):
                tx = tx0 + ix * PITCH
                geoms.append(
                    f'name="{name}_pin_{ix}" type="cylinder" size="{_v(PIN_R, tube_h / 2)}" '
                    f'pos="{_v(tx, 0.0, tube_z)}" mass="0.00003" {COL_HOLLOW}'
                )
                geoms.append(
                    f'type="cylinder" size="{_v(PIN_VIS_R, tube_h / 2)}" '
                    f'pos="{_v(tx, 0.0, tube_z)}" rgba="{rgba}" {VIS}'
                )

    if not tile:
        stud_vis_z = h / 2.0 + STUD_H / 2.0
        stud_col_z = h / 2.0 + 0.00005
        for idx, (sx, sy) in enumerate(_stud_centers(nx, ny)):
            geoms.append(
                f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_vis_z)}" rgba="{rgba}" {VIS}'
            )
            geoms.append(
                f'name="{name}_stud_{idx}" type="sphere" size="{STUD_COL_R:.5f}" '
                f'pos="{_v(sx, sy, stud_col_z)}" mass="0.00001" {COL_STUD}'
            )
    return _body(name, geoms)


def corner_brick_body(name: str, color: str, plates: int = 3) -> str:
    """2x2 L-shaped 3-stud hollow LEGO corner brick (hollow walls around the L + colliding top studs)."""
    h = plates * PLATE_H
    cav_h = h - ROOF_H
    roof_z = h / 2.0 - ROOF_H / 2.0
    wall_z = -h / 2.0 + cav_h / 2.0
    mass = _brick_mass(3, plates)
    rgba = COLORS[color]
    wt = WALL_T
    # 2x2 grid centred at (0, 0); occupied cells: (-0.5,-0.5), (+0.5,-0.5), (-0.5,+0.5); open notch at (+0.5, +0.5)
    p = PITCH
    c = CLEARANCE / 2.0
    la_hx, la_hy = p - c, (p - CLEARANCE) / 2.0
    la_pos = (0.0, -p / 2.0, roof_z)
    lb_hx, lb_hy = (p - CLEARANCE) / 2.0, p / 2.0
    lb_pos = (-p / 2.0, p / 2.0 - c / 2.0, roof_z)
    geoms = [
        f'name="{name}_roof_a" type="box" size="{_v(la_hx, la_hy, ROOF_H / 2)}" pos="{_v(*la_pos)}" mass="{mass * 0.28:.5f}" {COL_ROOF}',
        f'name="{name}_roof_b" type="box" size="{_v(lb_hx, lb_hy, ROOF_H / 2)}" pos="{_v(*lb_pos)}" mass="{mass * 0.14:.5f}" {COL_ROOF}',
        f'type="box" size="{_v(la_hx, la_hy, ROOF_H / 2)}" pos="{_v(*la_pos)}" rgba="{rgba}" {VIS}',
        f'type="box" size="{_v(lb_hx, lb_hy, ROOF_H / 2)}" pos="{_v(*lb_pos)}" rgba="{rgba}" {VIS}',
    ]
    walls = [
        ("south", (p - c, wt / 2, cav_h / 2), (0.0, -p + c + wt / 2, wall_z)),
        ("west",  (wt / 2, p - c, cav_h / 2), (-p + c + wt / 2, 0.0, wall_z)),
        ("east",  (wt / 2, (p - CLEARANCE) / 2, cav_h / 2), (p - c - wt / 2, -p / 2, wall_z)),
        ("north", ((p - CLEARANCE) / 2, wt / 2, cav_h / 2), (-p / 2, p - c - wt / 2, wall_z)),
        ("in_y",  ((p - CLEARANCE) / 2, wt / 2, cav_h / 2), (p / 2, -c - wt / 2, wall_z)),
        ("in_x",  (wt / 2, (p - CLEARANCE) / 2, cav_h / 2), (-c - wt / 2, p / 2, wall_z)),
    ]
    mw = mass * 0.58 / len(walls)
    for tag, sz, pos in walls:
        geoms.append(f'name="{name}_wall_{tag}" type="box" size="{_v(*sz)}" pos="{_v(*pos)}" mass="{mw:.5f}" {COL_HOLLOW}')
        geoms.append(f'type="box" size="{_v(*sz)}" pos="{_v(*pos)}" rgba="{rgba}" {VIS}')

    stud_vis_z = h / 2.0 + STUD_H / 2.0
    stud_col_z = h / 2.0 + 0.00005
    for idx, (sx, sy) in enumerate(((-p / 2.0, -p / 2.0), (p / 2.0, -p / 2.0), (-p / 2.0, p / 2.0))):
        geoms.append(
            f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_vis_z)}" rgba="{rgba}" {VIS}'
        )
        geoms.append(
            f'name="{name}_stud_{idx}" type="sphere" size="{STUD_COL_R:.5f}" '
            f'pos="{_v(sx, sy, stud_col_z)}" mass="0.00001" {COL_STUD}'
        )
    return _body(name, geoms)


def body_xml(
    name: str,
    target_markers: list[tuple[str, float, float, float]] | tuple[tuple[str, float, float, float], ...] = (),
    *,
    marker_board: bool = False,
) -> str:
    """Generate MJCF XML for any LEGO board or piece body name."""
    if name == "lego_board":
        return lego_board_body(name, target_markers=target_markers, marker_board=marker_board)
    parsed = parse_piece_name(name)
    assert parsed is not None
    _, color, shape = parsed
    nx, ny, plates, is_corner, is_tile = SHAPES[shape]
    if is_corner:
        return corner_brick_body(name, color, plates=plates)
    return brick_body(name, nx, ny, color, plates=plates, tile=is_tile, marker_palette=marker_board)
