"""Procedural LEGO System pieces and 8x16 green baseplate for the reBot twin desk.

Models the pieces seen in the 2026-12-12 ``cijerezg/lego-v1`` recordings
("put the white pieces in the green board"):
- 8x16 green baseplate (63.8 x 127.8 x 3.2 mm slab + 1.7 mm studs) with the
  yellow/tan 2x2 L-corner marker on one corner.
- Standard LEGO bricks (9.6 mm tall + 1.7 mm studs): 2x6, 2x4, 2x2, and 2x2 L-corner.
- Flat plates/tiles (3.2 mm tall) for optional distractors (e.g. red 2x6 tile, yellow 2x4 plate).

All dimensions follow standard LEGO System geometry (8.0 mm stud pitch, 4.8 mm stud
diameter, 1.7 mm stud height, 3.2 mm plate / 9.6 mm brick height, 0.1 mm wall clearance).

Collision is clean box primitives (2 boxes for the L-corner brick) so grasps and resting
contacts are fast and jitter-free. The green board's collision slab is 3.2 mm tall (slab
height) while its 1.7 mm studs are visual-only (``contype="0" conaffinity="0"``): when a
brick rests on the board, its bottom sits flush on the plate surface and the studs tuck
inside the brick, matching the look of a snapped LEGO brick without rigid-body jamming.

Convention (matching ``small_objects.py``):
- Long axis of rectangular bricks is body ``x`` (``nx >= ny``), so top-pinch fingers close
  across body ``y`` (the 2-stud / 15.8 mm width).
- Brick origins are at the brick box centre (``REST_Z = h / 2``); the green board origin
  is at the bottom centre (``REST_Z = 0``).
- Target white pieces are named ``lego_white_<shape>[_<idx>]``; distractors are named
  ``lego_dist_<color>_<shape>[_<idx>]``; the board is ``lego_board`` with group-5 marker
  box ``lego_board_region`` for ``twin_tasks.PickPlaceLadder`` and ``rewards.StepReward``.
"""

from __future__ import annotations

import re

import numpy as np

CONTACT = 'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001 0.5 2"'
COL = f'group="3" friction="0.85 0.005 0.0001" {CONTACT}'
BOARD_SOLID = f'group="2" friction="1.10 0.008 0.0002" {CONTACT}'
VIS = 'mass="0" group="2" contype="0" conaffinity="0"'
REGION = 'mass="0" group="5" contype="0" conaffinity="0" rgba="0 1 0 0.2"'

# Standard LEGO System dimensions (metres)
PITCH = 0.008
CLEARANCE = 0.0002
STUD_R = 0.0024
STUD_H = 0.0017
PLATE_H = 0.0032
BRICK_H = 3 * PLATE_H  # 0.0096 m

# 8x16 green baseplate: long axis (16 studs) along x, short axis (8 studs) along y
BOARD_NX = 16
BOARD_NY = 8
BOARD_X = BOARD_NX * PITCH - CLEARANCE  # 0.1278 m
BOARD_Y = BOARD_NY * PITCH - CLEARANCE  # 0.0638 m
BOARD_H = PLATE_H                       # 0.0032 m (collision slab height)
BOARD_MASS = 0.090
BOARD_REGION_INSET = 0.004              # brick centre must be >= 4 mm inside board edge
BOARD_REGION_H = 0.025                  # rim_z = BOARD_H + 0.025 = 0.0282 m

# Calibrated LEGO colours sampled from lego-v1_20261212_* top frames
COLORS: dict[str, str] = {
    "white":         "0.95 0.95 0.94 1",
    "board_green":   "0.02 0.42 0.20 1",
    "yellow_corner": "0.92 0.84 0.45 1",
    "green":         "0.04 0.62 0.30 1",
    "dark_brown":    "0.26 0.12 0.06 1",
    "brown":         "0.58 0.32 0.20 1",
    "grey":          "0.52 0.56 0.60 1",
    "tan":           "0.76 0.72 0.58 1",
    "orange":        "0.92 0.56 0.12 1",
    "yellow":        "0.95 0.80 0.14 1",
    "red":           "0.82 0.12 0.10 1",
}

# Shape catalogue: (nx, ny, plates, is_corner, is_tile)
SHAPES: dict[str, tuple[int, int, int, bool, bool]] = {
    "2x6":       (6, 2, 3, False, False),
    "2x4":       (4, 2, 3, False, False),
    "2x2":       (2, 2, 3, False, False),
    "corner":    (2, 2, 3, True,  False),
    "plate_2x4": (4, 2, 1, False, False),
    "plate_1x6": (6, 1, 1, False, False),
    "tile_2x6":  (6, 2, 1, False, True),
    "tile_2x4":  (4, 2, 1, False, True),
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
    """Slightly stabilized ABS mass (3-10 g for standard bricks) for crisp MuJoCo contacts."""
    return max(0.0025, 0.00028 * n_studs * plates)


def parse_piece_name(name: str) -> tuple[str, str, str] | None:
    """Parse ``lego_white_<shape>[_<k>]`` or ``lego_dist_<color>_<shape>[_<k>]``.

    Returns ``(role, color, shape)`` where role is ``"white"`` or ``"dist"``, or None for ``lego_board``.
    """
    if name == "lego_board":
        return None
    # Strip optional trailing _2, _3, ...
    base = re.sub(r"_\d+$", "", name)
    if base.startswith("lego_white_"):
        shape = base[len("lego_white_"):]
        if shape in SHAPES:
            return ("white", "white", shape)
    if base.startswith("lego_dist_"):
        rest = base[len("lego_dist_"):]
        for color in sorted(COLORS, key=len, reverse=True):
            prefix = f"{color}_"
            if rest.startswith(prefix):
                shape = rest[len(prefix):]
                if shape in SHAPES:
                    return ("dist", color, shape)
    raise ValueError(f"Unrecognized LEGO body name: {name!r}")


def rest_z(name: str) -> float:
    """Body origin height above the resting surface (0 for lego_board, h/2 for bricks/plates)."""
    parsed = parse_piece_name(name)
    if parsed is None:
        return 0.0
    _, _, shape = parsed
    _, _, plates, _, _ = SHAPES[shape]
    return plates * PLATE_H / 2.0


def is_target(name: str) -> bool:
    return name.startswith("lego_white_")


def lego_board_body(name: str = "lego_board") -> str:
    """8x16 green LEGO baseplate with 128 visual studs, yellow 2x2 L-corner marker, and region box."""
    hx, hy, hz = BOARD_X / 2.0, BOARD_Y / 2.0, BOARD_H / 2.0
    rgba = COLORS["board_green"]
    geoms = [
        f'name="{name}_slab" type="box" size="{_v(hx, hy, hz)}" pos="{_v(0.0, 0.0, hz)}" '
        f'mass="{BOARD_MASS:.4f}" rgba="{rgba}" {BOARD_SOLID}',
    ]
    # Stud grid: 16 along x (ix=0..15), 8 along y (iy=0..7).
    # Yellow 2x2 L-corner marker sits on the (+x, -y) corner: (15, 0), (14, 0), (15, 1)
    # which appears at bottom-right in the top camera view, matching the real videos.
    corner_cells = {(BOARD_NX - 1, 0), (BOARD_NX - 2, 0), (BOARD_NX - 1, 1)}
    x0 = -(BOARD_NX - 1) * PITCH / 2.0
    y0 = -(BOARD_NY - 1) * PITCH / 2.0
    stud_z = BOARD_H + STUD_H / 2.0
    for ix in range(BOARD_NX):
        for iy in range(BOARD_NY):
            if (ix, iy) in corner_cells:
                continue
            sx = x0 + ix * PITCH
            sy = y0 + iy * PITCH
            geoms.append(
                f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_z)}" rgba="{rgba}" {VIS}'
            )

    # Yellow/tan 2x2 L-corner plate visual on the (+x, -y) corner (2 legs + 3 studs)
    yc = COLORS["yellow_corner"]
    cy_z = BOARD_H + PLATE_H / 2.0
    # Leg 1: 2 studs along x at iy=0 -> ix in {14, 15}, iy=0
    leg1_x = x0 + (BOARD_NX - 1.5) * PITCH
    leg1_y = y0
    geoms.append(
        f'type="box" size="{_v(PITCH - CLEARANCE / 2, PITCH / 2 - CLEARANCE / 2, PLATE_H / 2)}" '
        f'pos="{_v(leg1_x, leg1_y, cy_z)}" rgba="{yc}" {VIS}'
    )
    # Leg 2: 1 stud at ix=15, iy=1
    leg2_x = x0 + (BOARD_NX - 1) * PITCH
    leg2_y = y0 + PITCH
    geoms.append(
        f'type="box" size="{_v(PITCH / 2 - CLEARANCE / 2, PITCH / 2 - CLEARANCE / 2, PLATE_H / 2)}" '
        f'pos="{_v(leg2_x, leg2_y, cy_z)}" rgba="{yc}" {VIS}'
    )
    for ix, iy in sorted(corner_cells):
        sx = x0 + ix * PITCH
        sy = y0 + iy * PITCH
        geoms.append(
            f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" '
            f'pos="{_v(sx, sy, BOARD_H + PLATE_H + STUD_H / 2.0)}" rgba="{yc}" {VIS}'
        )

    # Group-5 scorer region box spanning the board surface
    rx = hx - BOARD_REGION_INSET
    ry = hy - BOARD_REGION_INSET
    rz = BOARD_REGION_H / 2.0
    geoms.append(
        f'name="{name}_region" type="box" size="{_v(rx, ry, rz)}" pos="{_v(0.0, 0.0, BOARD_H + rz)}" {REGION}'
    )
    return _body(name, geoms)


def brick_body(name: str, nx: int, ny: int, color: str, plates: int = 3, tile: bool = False) -> str:
    """Rectangular LEGO brick, plate, or smooth tile (long axis x, origin at box centre)."""
    lx = nx * PITCH - CLEARANCE
    ly = ny * PITCH - CLEARANCE
    h = plates * PLATE_H
    mass = _brick_mass(nx * ny, plates)
    rgba = COLORS[color]
    geoms = [
        f'name="{name}_col" type="box" size="{_v(lx / 2, ly / 2, h / 2)}" mass="{mass:.5f}" {COL}',
        f'type="box" size="{_v(lx / 2, ly / 2, h / 2)}" rgba="{rgba}" {VIS}',
    ]
    if not tile:
        stud_z = h / 2.0 + STUD_H / 2.0
        for sx, sy in _stud_centers(nx, ny):
            geoms.append(
                f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_z)}" rgba="{rgba}" {VIS}'
            )
    return _body(name, geoms)


def corner_brick_body(name: str, color: str, plates: int = 3) -> str:
    """2x2 L-shaped 3-stud LEGO corner brick (2 box colliders + 3 visual studs, origin at z=h/2)."""
    h = plates * PLATE_H
    mass = _brick_mass(3, plates)
    rgba = COLORS[color]
    # 2x2 grid centred at (0, 0): cells (-0.5, -0.5), (+0.5, -0.5), (-0.5, +0.5)
    # Leg A (2x1 along x at y = -PITCH/2): length 2*PITCH - CLEARANCE, width PITCH - CLEARANCE
    la_hx = PITCH - CLEARANCE / 2.0
    la_hy = (PITCH - CLEARANCE) / 2.0
    la_pos = (0.0, -PITCH / 2.0, 0.0)
    # Leg B (1x1 at x = -PITCH/2, y = +PITCH/2): joins seamlessly to Leg A
    lb_hx = (PITCH - CLEARANCE) / 2.0
    lb_hy = PITCH / 2.0
    lb_pos = (-PITCH / 2.0, PITCH / 2.0 - CLEARANCE / 4.0, 0.0)
    geoms = [
        f'name="{name}_col_a" type="box" size="{_v(la_hx, la_hy, h / 2)}" pos="{_v(*la_pos)}" mass="{mass * 2 / 3:.5f}" {COL}',
        f'name="{name}_col_b" type="box" size="{_v(lb_hx, lb_hy, h / 2)}" pos="{_v(*lb_pos)}" mass="{mass / 3:.5f}" {COL}',
        f'type="box" size="{_v(la_hx, la_hy, h / 2)}" pos="{_v(*la_pos)}" rgba="{rgba}" {VIS}',
        f'type="box" size="{_v(lb_hx, lb_hy, h / 2)}" pos="{_v(*lb_pos)}" rgba="{rgba}" {VIS}',
    ]
    stud_z = h / 2.0 + STUD_H / 2.0
    for sx, sy in ((-PITCH / 2.0, -PITCH / 2.0), (PITCH / 2.0, -PITCH / 2.0), (-PITCH / 2.0, PITCH / 2.0)):
        geoms.append(
            f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_z)}" rgba="{rgba}" {VIS}'
        )
    return _body(name, geoms)


def body_xml(name: str) -> str:
    """Generate MJCF XML for any LEGO board or piece body name."""
    if name == "lego_board":
        return lego_board_body(name)
    _, color, shape = parse_piece_name(name)
    nx, ny, plates, is_corner, is_tile = SHAPES[shape]
    if is_corner:
        return corner_brick_body(name, color, plates=plates)
    return brick_body(name, nx, ny, color, plates=plates, tile=is_tile)
