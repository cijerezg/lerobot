"""Procedural LEGO System pieces and 8x16 green baseplate for the reBot twin desk,
with hollow-underside brick geometry and colliding board studs for physical stud insertion.

Models the pieces seen in the 2026-12-12 ``cijerezg/lego-v1`` recordings
("put the white pieces in the green board"):
- 8x16 green baseplate (63.8 x 127.8 x 3.2 mm slab + 1.7 mm studs) with the
  yellow/tan 2x2 L-corner marker on one corner.
- Standard hollow LEGO bricks (9.6 mm tall + 1.7 mm studs): 2x6, 2x4, 2x2, and 2x2 L-corner,
  with 4 outer walls, top roof, and underside centre tubes between studs.
- Flat plates/tiles (3.2 mm tall) for optional distractors.

Physical stud insertion (contact bitmask separation):
- Bit 1 (contype/conaffinity 1): table, robot fingers, board slab, brick roofs/walls/tubes.
- Bit 2 (contype/conaffinity 2): board stud domes (r=1.85 mm spheres) <-> brick underside
  walls and centre tubes (contype/conaffinity 3).
  When a brick is aligned to the 8 mm stud grid and pressed down, the spherical stud domes
  self-centre into the hollow underside pockets and the brick seats flush on the 3.2 mm plate
  (z_bottom = 3.2 mm), physically locked laterally by the studs. When misaligned, the walls
  or tubes rest on top of the studs (~5.0 mm) until aligned and pressed in.
"""

from __future__ import annotations

import re

CONTACT = 'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001 0.5 2"'
STUD_CONTACT = 'condim="3" solref="0.006 1" solimp="0.90 0.98 0.001 0.5 2"'
COL_ROOF = f'group="3" contype="1" conaffinity="1" friction="0.85 0.005 0.0001" {CONTACT}'
COL_HOLLOW = f'group="3" contype="3" conaffinity="3" friction="0.85 0.005 0.0001" {CONTACT}'
COL_STUD = f'group="3" contype="2" conaffinity="2" friction="0.35 0.002 0.0001" {STUD_CONTACT}'
BOARD_SOLID = f'group="2" contype="1" conaffinity="1" friction="1.20 0.010 0.0003" {CONTACT}'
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
TUBE_R = 0.00305       # underside centre tube collider radius (real = 3.255 mm; 0.75 mm clearance to stud dome)
TUBE_VIS_R = 0.0032    # visual underside tube radius

# 8x16 green baseplate: long axis (16 studs) along x, short axis (8 studs) along y
BOARD_NX = 16
BOARD_NY = 8
BOARD_X = BOARD_NX * PITCH - CLEARANCE  # 0.1278 m
BOARD_Y = BOARD_NY * PITCH - CLEARANCE  # 0.0638 m
BOARD_H = PLATE_H                       # 0.0032 m (slab height)
BOARD_MASS = 0.120                      # stays planted during stud insertion press
BOARD_REGION_INSET = 0.004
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
    """Parse ``lego_white_<shape>[_<k>]`` or ``lego_dist_<color>_<shape>[_<k>]``."""
    if name == "lego_board":
        return None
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


def board_stud_xy(ix: int, iy: int) -> tuple[float, float]:
    """Local (x, y) of stud (ix, iy) on the 8x16 green board (ix in 0..15, iy in 0..7)."""
    x0 = -(BOARD_NX - 1) * PITCH / 2.0
    y0 = -(BOARD_NY - 1) * PITCH / 2.0
    return (x0 + ix * PITCH, y0 + iy * PITCH)


def slot_xy(ix_start: int, iy_start: int, nx: int, ny: int) -> tuple[float, float]:
    """Exact board-local (x, y) centre for placing an nx x ny brick starting at stud (ix_start, iy_start)."""
    x0, y0 = board_stud_xy(ix_start, iy_start)
    x1, y1 = board_stud_xy(ix_start + nx - 1, iy_start + ny - 1)
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def lego_board_body(name: str = "lego_board") -> str:
    """8x16 green LEGO baseplate with colliding stud domes, visual studs, yellow L-corner, and region box."""
    hx, hy, hz = BOARD_X / 2.0, BOARD_Y / 2.0, BOARD_H / 2.0
    rgba = COLORS["board_green"]
    geoms = [
        f'name="{name}_slab" type="box" size="{_v(hx, hy, hz)}" pos="{_v(0.0, 0.0, hz)}" '
        f'mass="{BOARD_MASS:.4f}" rgba="{rgba}" {BOARD_SOLID}',
    ]
    # Yellow 2x2 L-corner marker on (+x, -y) corner: (15, 0), (14, 0), (15, 1)
    corner_cells = {(BOARD_NX - 1, 0), (BOARD_NX - 2, 0), (BOARD_NX - 1, 1)}
    stud_vis_z = BOARD_H + STUD_H / 2.0
    # Spherical stud collider centred at BOARD_H + 0.00005 -> dome top at BOARD_H + 0.00190
    stud_col_z = BOARD_H + 0.00005
    for ix in range(BOARD_NX):
        for iy in range(BOARD_NY):
            if (ix, iy) in corner_cells:
                continue
            sx, sy = board_stud_xy(ix, iy)
            geoms.append(
                f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_vis_z)}" rgba="{rgba}" {VIS}'
            )
            geoms.append(
                f'name="{name}_stud_{ix}_{iy}" type="sphere" size="{STUD_COL_R:.5f}" '
                f'pos="{_v(sx, sy, stud_col_z)}" mass="0.00001" {COL_STUD}'
            )

    # Yellow/tan 2x2 L-corner plate visual on the (+x, -y) corner (2 legs + 3 studs)
    yc = COLORS["yellow_corner"]
    x0 = -(BOARD_NX - 1) * PITCH / 2.0
    y0 = -(BOARD_NY - 1) * PITCH / 2.0
    cy_z = BOARD_H + PLATE_H / 2.0
    leg1_x = x0 + (BOARD_NX - 1.5) * PITCH
    leg1_y = y0
    geoms.append(
        f'type="box" size="{_v(PITCH - CLEARANCE / 2, PITCH / 2 - CLEARANCE / 2, PLATE_H / 2)}" '
        f'pos="{_v(leg1_x, leg1_y, cy_z)}" rgba="{yc}" {VIS}'
    )
    leg2_x = x0 + (BOARD_NX - 1) * PITCH
    leg2_y = y0 + PITCH
    geoms.append(
        f'type="box" size="{_v(PITCH / 2 - CLEARANCE / 2, PITCH / 2 - CLEARANCE / 2, PLATE_H / 2)}" '
        f'pos="{_v(leg2_x, leg2_y, cy_z)}" rgba="{yc}" {VIS}'
    )
    for ix, iy in sorted(corner_cells):
        sx, sy = board_stud_xy(ix, iy)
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
    """Rectangular LEGO brick (hollow underside with walls + centre tubes) or flat plate/tile."""
    lx = nx * PITCH - CLEARANCE
    ly = ny * PITCH - CLEARANCE
    h = plates * PLATE_H
    mass = _brick_mass(nx * ny, plates)
    rgba = COLORS[color]

    if plates == 1:
        # Thin flat plates/tiles (distractors): clean solid box
        geoms = [
            f'name="{name}_col" type="box" size="{_v(lx / 2, ly / 2, h / 2)}" mass="{mass:.5f}" {COL_ROOF}',
            f'type="box" size="{_v(lx / 2, ly / 2, h / 2)}" rgba="{rgba}" {VIS}',
        ]
    else:
        # Hollow LEGO brick: top roof + 4 perimeter walls + underside centre tubes
        cav_h = h - ROOF_H
        roof_z = h / 2.0 - ROOF_H / 2.0
        wall_z = -h / 2.0 + cav_h / 2.0
        hx, hy = lx / 2.0, ly / 2.0
        wt = WALL_T
        # Distribute mass across roof and walls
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
        # Underside centre tubes between 2x2 stud quads (real LEGO clutch tubes)
        if nx >= 2 and ny >= 2:
            tube_h = cav_h - 0.0002
            tube_z = -h / 2.0 + 0.0002 + tube_h / 2.0
            tx0 = -(nx - 2) * PITCH / 2.0
            ty0 = -(ny - 2) * PITCH / 2.0
            for ix in range(nx - 1):
                for iy in range(ny - 1):
                    tx, ty = tx0 + ix * PITCH, ty0 + iy * PITCH
                    geoms.append(
                        f'name="{name}_tube_{ix}_{iy}" type="cylinder" size="{_v(TUBE_R, tube_h / 2)}" '
                        f'pos="{_v(tx, ty, tube_z)}" mass="0.0001" {COL_HOLLOW}'
                    )
                    geoms.append(
                        f'type="cylinder" size="{_v(TUBE_VIS_R, tube_h / 2)}" '
                        f'pos="{_v(tx, ty, tube_z)}" rgba="{rgba}" {VIS}'
                    )

    if not tile:
        stud_z = h / 2.0 + STUD_H / 2.0
        for sx, sy in _stud_centers(nx, ny):
            geoms.append(
                f'type="cylinder" size="{_v(STUD_R, STUD_H / 2.0)}" pos="{_v(sx, sy, stud_z)}" rgba="{rgba}" {VIS}'
            )
    return _body(name, geoms)


def corner_brick_body(name: str, color: str, plates: int = 3) -> str:
    """2x2 L-shaped 3-stud hollow LEGO corner brick (hollow walls around the L so it inserts onto 3 studs)."""
    h = plates * PLATE_H
    cav_h = h - ROOF_H
    roof_z = h / 2.0 - ROOF_H / 2.0
    wall_z = -h / 2.0 + cav_h / 2.0
    mass = _brick_mass(3, plates)
    rgba = COLORS[color]
    wt = WALL_T
    # 2x2 grid centred at (0, 0); cells occupied: (-0.5,-0.5), (+0.5,-0.5), (-0.5,+0.5)
    # Outer bounds: x in [-P+c/2, +P-c/2], y in [-P+c/2, +P-c/2], notch at x>0, y>0
    p = PITCH
    c = CLEARANCE / 2.0
    # Roof = 2 boxes forming L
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
    # 6 perimeter walls around the L-footprint (leaving all 3 stud pockets open!)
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

    stud_z = h / 2.0 + STUD_H / 2.0
    for sx, sy in ((-p / 2.0, -p / 2.0), (p / 2.0, -p / 2.0), (-p / 2.0, p / 2.0)):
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
