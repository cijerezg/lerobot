"""The small objects of the "tidy up the table" recordings (2026-11-25 / 26) for the twin desk: die + dice cup, wall plug +
compartment box, precision screwdriver + its case, hex nut + the printed holder with the pin ("peg").

Sizes are estimates from the top and wrist frames (the gripper pad, 10 x 14 mm, is the ruler), not measurements:
- die 16 mm; cup 74 mm across at the rim, 90 mm tall, dark outside, tan inside;
- plug (wall anchor) 6 x 30 mm, yellow / red / blue; box 120 x 80 x 26 mm clear plastic, six compartments 2 x 3: the front
  row holds yellow, red and blue plugs (one colour per compartment, a few plugs already in each), the back row screws and dark
  anchors; lid open behind it, orange latch in front;
- screwdriver 105 mm (steel handle 5 x 60 mm, dark shaft); case 76 x 140 x 12 mm blue tray with six lanes, 12 mm apart, kept
  apart by the clips (five fins in a V), the yellow card on the tray floor under the shafts, two screwdrivers already in it,
  clear lid open to the right;
- nut 8 mm across the flats, 4 mm thick, hexagonal outside, round 4.4 mm hole (M5-like; the real ones look like M4, ~7 mm);
  holder = black plate with a 2 mm steel pin 12 mm tall and the open hoop next to it. The nut goes over the pin.

Collision is primitives. Thin lying objects (plug, screwdriver) are boxes so they do not roll. Containers are hollow (floor +
walls). Each place has a marker box ``<container>_region[_<colour>]`` (group 5, no contact): the scorer's footprint and rim
(twin_tasks.PickPlaceLadder ``region``). The nut and the pin split the contact bits as the tube and its peg do
(../tube_peg/tube_peg.py): hole ring 2 / 2 touches only the pin, solid core 4 / 1 touches fingers, desk and plate, the pin has a
fingers-only copy 8 / 1. What the cameras see of the nut is one mesh (``asset_lines()``: every scene with a nut needs it in
its assets). Body origins: die, plug, nut at the centre; screwdriver at the handle centre (shaft toward +x);
containers at the bottom centre; the holder at the plate bottom under the pin.
"""

import numpy as np

CONTACT = 'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001 0.5 2"'
COL = f'group="3" friction="0.8 0.005 0.0001" {CONTACT}'
SOLID = COL.replace('group="3"', 'group="2"')  # a collision geom that is also what the cameras see
VIS = 'mass="0" group="2" contype="0" conaffinity="0"'
REGION = 'mass="0" group="5" contype="0" conaffinity="0" rgba="0 1 0 0.2"'

DIE = 0.016
DIE_MASS = 0.004
CUP_R_TOP, CUP_R_BOTTOM, CUP_H, CUP_WALL, CUP_FLOOR = 0.037, 0.031, 0.090, 0.003, 0.004
CUP_MASS = 0.080
CUP_SEG = 24
PLUG_LEN, PLUG_D = 0.030, 0.006
PLUG_MASS = 0.001
PLUG_RGBA = {"yellow": "0.95 0.80 0.10 1", "red": "0.85 0.15 0.12 1", "blue": "0.10 0.50 0.80 1"}
BOX = (0.120, 0.080, 0.026)  # plug box outer x, y, z
BOX_WALL = 0.0015
BOX_ROW_Y = 0.0  # the divider between the rows
BOX_MASS = 0.060
BOX_COLOURS = ("yellow", "red", "blue")  # front row, -x to +x
BOX_PLUG_Y = -0.008  # where a plug goes in its compartment, from the compartment centre: in front of the plugs already there
DRIVER_HANDLE, DRIVER_SHAFT, DRIVER_D, DRIVER_SHAFT_D = 0.060, 0.045, 0.005, 0.0024
DRIVER_MASS = 0.015
CASE = (0.076, 0.140, 0.012)  # screwdriver case outer x, y, z
CASE_WALL = 0.002
CASE_MASS = 0.120
CASE_LANE_X = tuple((i - 2.5) * (CASE[0] - 2 * CASE_WALL) / 6 for i in range(6))  # lane centres, -x to +x
CASE_FILLED = (0, 1)  # lanes of the two screwdrivers already in the case
CASE_FIN = (0.0045, 0.012, 0.008)  # a clip between two lanes: x, y, height above the tray floor (7.5 mm stay free for the 5 mm handle)
CASE_FIN_Y, CASE_FIN_V = -0.020, 0.5  # fin centre y on the middle line, and how far it moves to +y per metre off it (the V)
NUT_FLATS, NUT_H, NUT_HOLE_R = 0.008, 0.004, 0.0022
NUT_MASS = 0.001
NUT_SEG = 24  # sides of the round hole in the mesh
PIN_R = 0.0010
PIN_TOP = 0.015  # above the plate bottom
HOLDER_PLATE = (0.025, 0.022, 0.0015)  # half sizes
HOLDER_PLATE_X = 0.017  # plate centre from the pin
HOOP_X, HOOP_R, HOOP_H, HOOP_WALL = 0.035, 0.021, 0.020, 0.0016
HOOP_SEG = 20
HOLDER_MASS = 0.015

REST_Z = dict(die=DIE / 2, plug=PLUG_D / 2, screwdriver=DRIVER_D / 2, nut=NUT_H / 2)  # body origin above the surface it lies on
PLACE = dict(die="dice_cup", plug="plug_box", screwdriver="screwdriver_case", nut="nut_holder")  # body name prefixes: object -> where it goes


def kind_of(body):
    """die | plug | screwdriver | nut for an object body (die, die_2, plug_red, ...), None for a place."""
    return next((kind for kind, place in PLACE.items() if body.startswith(kind) and not body.startswith(place)), None)


def _quat(*turns):
    """Product of axis rotations ("x" | "y" | "z", radians), applied right to left."""
    q = np.array([1.0, 0, 0, 0])
    for axis, a in turns:
        w, v = np.cos(a / 2), np.sin(a / 2) * np.eye(3)["xyz".index(axis)]
        q = np.concatenate([[q[0] * w - q[1:] @ v], q[0] * v + w * q[1:] + np.cross(q[1:], v)])
    return " ".join(f"{x:.6f}" for x in q)


def _v(*xs):
    return " ".join(f"{x:.5f}" for x in xs)


def _body(name, geoms):
    return "\n".join([f'    <body name="{name}" pos="0 0 0" quat="1 0 0 0">', "      <freejoint />"] + [f"      <geom {g} />" for g in geoms]) + "\n    </body>\n"


def die_body(name="die"):
    h = DIE / 2
    geoms = [f'name="{name}_col" type="box" size="{_v(h, h, h)}" mass="{DIE_MASS}" {COL}',
             f'type="box" size="{_v(h, h, h)}" rgba="0.95 0.95 0.92 1" {VIS}']
    step = 0.0042
    spots = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
             5: [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)], 6: [(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0)]}
    faces = [(2, 1, 1), (2, -1, 6), (0, 1, 2), (0, -1, 5), (1, 1, 3), (1, -1, 4)]  # axis, side, number (opposite faces add to 7)
    turn = {0: ("y", np.pi / 2), 1: ("x", np.pi / 2), 2: ("z", 0.0)}
    for axis, side, number in faces:
        u, w = [k for k in range(3) if k != axis]
        for a, b in spots[number]:
            p = np.zeros(3); p[axis] = side * h; p[u] = a * step; p[w] = b * step
            geoms.append(f'type="cylinder" size="0.0015 0.0002" pos="{_v(*p)}" quat="{_quat(turn[axis])}" rgba="0.05 0.05 0.05 1" {VIS}')
    return _body(name, geoms)


def cup_body(name="dice_cup"):
    """Standing cup, open at the top; the wall is a ring of tilted boxes (wider at the rim)."""
    tilt = np.arctan2(CUP_R_TOP - CUP_R_BOTTOM, CUP_H)
    r_mid = (CUP_R_TOP + CUP_R_BOTTOM) / 2 - CUP_WALL / 2
    half_w = CUP_R_TOP * np.tan(np.pi / CUP_SEG)
    half_h = CUP_H / 2 / np.cos(tilt)
    geoms = [f'name="{name}_floor" type="cylinder" size="{_v(CUP_R_BOTTOM, CUP_FLOOR / 2)}" pos="0 0 {CUP_FLOOR / 2}" mass="{CUP_MASS / 4}" rgba="0.13 0.12 0.12 1" {SOLID}',
             f'type="cylinder" size="{_v(CUP_R_BOTTOM - CUP_WALL, 0.0003)}" pos="0 0 {CUP_FLOOR + 0.0003}" rgba="0.60 0.36 0.24 1" {VIS}']
    for i in range(CUP_SEG):
        a = 2 * np.pi * i / CUP_SEG
        quat = _quat(("z", a), ("y", tilt))
        geoms.append(f'name="{name}_wall_{i}" type="box" size="{_v(CUP_WALL / 2, half_w, half_h)}" pos="{_v(r_mid * np.cos(a), r_mid * np.sin(a), CUP_H / 2)}" quat="{quat}" '
                     f'mass="{0.75 * CUP_MASS / CUP_SEG:.5f}" rgba="0.13 0.12 0.12 1" {SOLID}')
        r_in = r_mid - CUP_WALL / 2 - 0.0003
        geoms.append(f'type="box" size="{_v(0.0003, half_w, half_h - 0.002)}" pos="{_v(r_in * np.cos(a), r_in * np.sin(a), CUP_H / 2)}" quat="{quat}" rgba="0.60 0.36 0.24 1" {VIS}')
    inside = (CUP_R_BOTTOM - CUP_WALL) / np.sqrt(2)  # the square inside the floor circle
    geoms.append(f'name="{name}_region" type="box" size="{_v(inside, inside, (CUP_H - CUP_FLOOR) / 2)}" pos="0 0 {(CUP_H + CUP_FLOOR) / 2}" {REGION}')
    return _body(name, geoms)


def plug_body(name, colour):
    """Lying wall plug, long axis = body x."""
    rgba = PLUG_RGBA[colour]
    h, r = PLUG_LEN / 2, PLUG_D / 2
    return _body(name, [f'name="{name}_col" type="box" size="{_v(h, r, r)}" mass="{PLUG_MASS}" {COL}'] + _plug_look(rgba))


def _plug_look(rgba, pos=(0.0, 0.0, 0.0), yaw=0.0):
    """The ribbed anchor as visual geoms: centre `pos`, long axis turned `yaw` from x."""
    r = PLUG_D / 2
    quat = _quat(("z", yaw), ("y", np.pi / 2))
    at = lambda x: _v(pos[0] + x * np.cos(yaw), pos[1] + x * np.sin(yaw), pos[2])  # noqa: E731
    return [f'type="cylinder" size="{_v(r * 0.8, PLUG_LEN / 2)}" pos="{at(0.0)}" quat="{quat}" rgba="{rgba}" {VIS}'] + [
        f'type="cylinder" size="{_v(r, 0.0015)}" pos="{at(x)}" quat="{quat}" rgba="{rgba}" {VIS}' for x in (-0.013, -0.006, 0.001, 0.008)]


def _box_compartments():
    """Inside (lo, hi) in x and y of the three front compartments of the plug box, by colour."""
    x0 = -BOX[0] / 2 + BOX_WALL
    pitch = (BOX[0] - 2 * BOX_WALL) / 3
    y_lo, y_hi = -BOX[1] / 2 + BOX_WALL, BOX_ROW_Y - BOX_WALL / 2
    return {colour: ((x0 + i * pitch + BOX_WALL / 2, y_lo), (x0 + (i + 1) * pitch - BOX_WALL / 2, y_hi)) for i, colour in enumerate(BOX_COLOURS)}


def plug_box_body(name="plug_box"):
    """x = the long side, 2 x 3 compartments: the front row (-y) holds the plugs, the back row screws; the open lid behind at +y."""
    X, Y, Z = BOX
    w = BOX_WALL
    clear = 'rgba="0.80 0.90 0.95 0.30"'
    edge = 'rgba="0.88 0.95 1.00 0.75"'
    walls = [("floor", (X / 2, Y / 2, w / 2), (0, 0, w / 2)), ("front", (X / 2, w / 2, Z / 2), (0, -Y / 2 + w / 2, Z / 2)), ("back", (X / 2, w / 2, Z / 2), (0, Y / 2 - w / 2, Z / 2)),
             ("left", (w / 2, Y / 2, Z / 2), (-X / 2 + w / 2, 0, Z / 2)), ("right", (w / 2, Y / 2, Z / 2), (X / 2 - w / 2, 0, Z / 2)), ("row", (X / 2, w / 2, Z / 2), (0, BOX_ROW_Y, Z / 2))]
    walls += [(f"divider_{i}", (w / 2, Y / 2, Z / 2), (x, 0, Z / 2)) for i, x in enumerate((-(X - 2 * w) / 6, (X - 2 * w) / 6))]
    geoms = [f'name="{name}_{tag}" type="box" size="{_v(*size)}" pos="{_v(*pos)}" mass="{BOX_MASS / 10:.4f}" {clear} {SOLID}' for tag, size, pos in walls]
    geoms += [f'type="box" size="{_v(size[0], size[1], 0.0004)}" pos="{_v(pos[0], pos[1], Z)}" {edge} {VIS}' for tag, size, pos in walls if tag != "floor"]  # the rims catch the light
    lid_tilt = np.radians(15)  # the open lid rests behind the box, its far edge up
    lid_pos, lid_quat = (0, Y / 2 + Y / 2 * np.cos(lid_tilt), Z + Y / 2 * np.sin(lid_tilt)), _quat(("x", lid_tilt))
    geoms.append(f'name="{name}_lid" type="box" size="{_v(X / 2, Y / 2, w / 2)}" pos="{_v(*lid_pos)}" quat="{lid_quat}" mass="{BOX_MASS / 5:.4f}" {clear} {SOLID}')
    for sx, sy, ox, oy in ((X / 2, 0.0008, 0, Y / 2), (X / 2, 0.0008, 0, -Y / 2), (0.0008, Y / 2, X / 2, 0), (0.0008, Y / 2, -X / 2, 0)):  # the lid's edge
        geoms.append(f'type="box" size="{_v(sx, sy, w / 2 + 0.0004)}" pos="{_v(lid_pos[0] + ox, lid_pos[1] + oy * np.cos(lid_tilt), lid_pos[2] + oy * np.sin(lid_tilt))}" quat="{lid_quat}" {edge} {VIS}')
    geoms.append(f'name="{name}_latch" type="box" size="0.010 0.004 0.006" pos="{_v(0, -Y / 2 - 0.004, 0.010)}" mass="0.002" rgba="0.95 0.35 0.10 1" {SOLID}')
    r = PLUG_D / 2
    cells = _box_compartments()
    for colour, ((x_lo, y_lo), (x_hi, y_hi)) in cells.items():
        cx = (x_lo + x_hi) / 2
        geoms.append(f'name="{name}_region_{colour}" type="box" size="{_v((x_hi - x_lo) / 2, (y_hi - y_lo) / 2, (Z - w) / 2)}" pos="{_v(cx, (y_lo + y_hi) / 2, (Z + w) / 2)}" {REGION}')
        # the plugs already there: two along the back of the compartment, one more lying across them
        for i, y in enumerate((y_hi - 0.005, y_hi - 0.012)):
            geoms.append(f'name="{name}_plug_{colour}_{i}" type="box" size="{_v(PLUG_LEN / 2, r, r)}" pos="{_v(cx, y, w + r)}" mass="{PLUG_MASS}" {COL}')
            geoms += _plug_look(PLUG_RGBA[colour], (cx, y, w + r))
        geoms += _plug_look(PLUG_RGBA[colour], (cx + 0.002, y_hi - 0.0085, w + 3 * r - 0.0008), np.radians(20))
    rng = np.random.default_rng(0)
    for i, (x_lo, x_hi) in enumerate(((lo[0], hi[0]) for lo, hi in cells.values())):  # the back row: screws, dark anchors in the middle one (visual only)
        y_lo, y_hi = BOX_ROW_Y + w / 2, Y / 2 - w
        for _ in range(7):
            x, y, yaw = rng.uniform(x_lo + 0.011, x_hi - 0.011), rng.uniform(y_lo + 0.011, y_hi - 0.011), rng.uniform(0, np.pi)
            z = w + rng.uniform(0.0015, 0.006)
            geoms.append(f'type="cylinder" size="0.0013 0.010" pos="{_v(x, y, z)}" quat="{_quat(("z", yaw), ("y", np.pi / 2))}" rgba="0.72 0.73 0.76 1" {VIS}')
            geoms.append(f'type="cylinder" size="0.0028 0.0008" pos="{_v(x - 0.010 * np.cos(yaw), y - 0.010 * np.sin(yaw), z)}" quat="{_quat(("z", yaw), ("y", np.pi / 2))}" rgba="0.80 0.81 0.84 1" {VIS}')
        if i == 1:
            for x, y, yaw in ((x_lo + 0.014, y_lo + 0.012, 0.3), (x_hi - 0.016, y_hi - 0.013, 1.9)):
                geoms += _plug_look("0.16 0.17 0.19 1", (x, y, w + 0.009), yaw)
    return _body(name, geoms)


def screwdriver_body(name="screwdriver"):
    """Lying precision screwdriver: origin at the handle centre, shaft toward +x."""
    hh, hs, r, rs = DRIVER_HANDLE / 2, DRIVER_SHAFT / 2, DRIVER_D / 2, DRIVER_SHAFT_D / 2
    along = _quat(("y", np.pi / 2))
    geoms = [f'name="{name}_col" type="box" size="{_v(hh, r, r)}" mass="{DRIVER_MASS * 0.85:.4f}" {COL}',
             f'name="{name}_shaft_col" type="box" size="{_v(hs, rs, rs)}" pos="{_v(hh + hs, 0, 0)}" mass="{DRIVER_MASS * 0.15:.4f}" {COL}',
             f'type="cylinder" size="{_v(r, hh)}" quat="{along}" rgba="0.78 0.78 0.80 1" {VIS}',
             f'type="cylinder" size="{_v(r * 1.1, 0.003)}" pos="{_v(-hh + 0.003, 0, 0)}" quat="{along}" rgba="0.60 0.60 0.63 1" {VIS}',
             f'type="cylinder" size="{_v(rs, hs)}" pos="{_v(hh + hs, 0, 0)}" quat="{along}" rgba="0.15 0.15 0.17 1" {VIS}']
    return _body(name, geoms)


def case_body(name="screwdriver_case", filled=CASE_FILLED):
    """y = the long side: handles at the near end (-y), shafts over the yellow card at the far end (+y), the open lid flat on the
    table at +x. Six lanes (CASE_LANE_X); between two lanes a clip, the five of them in a V. `filled` = lanes with a screwdriver in."""
    X, Y, Z = CASE
    w = CASE_WALL
    blue = 'rgba="0.10 0.25 0.50 1"'
    walls = [("floor", (X / 2, Y / 2, w / 2), (0, 0, w / 2)), ("near", (X / 2, w / 2, Z / 2), (0, -Y / 2 + w / 2, Z / 2)), ("far", (X / 2, w / 2, Z / 2), (0, Y / 2 - w / 2, Z / 2)),
             ("left", (w / 2, Y / 2, Z / 2), (-X / 2 + w / 2, 0, Z / 2)), ("right", (w / 2, Y / 2, Z / 2), (X / 2 - w / 2, 0, Z / 2))]
    geoms = [f'name="{name}_{tag}" type="box" size="{_v(*size)}" pos="{_v(*pos)}" mass="{CASE_MASS / 6:.4f}" {blue} {SOLID}' for tag, size, pos in walls]
    fx, fy, fz = CASE_FIN
    for i in range(5):
        x = (CASE_LANE_X[i] + CASE_LANE_X[i + 1]) / 2
        geoms.append(f'name="{name}_fin_{i}" type="box" size="{_v(fx / 2, fy / 2, fz / 2)}" pos="{_v(x, CASE_FIN_Y + CASE_FIN_V * abs(x), w + fz / 2)}" mass="0.001" rgba="0.14 0.32 0.62 1" {SOLID}')
    lid_x = X + 0.002
    geoms.append(f'name="{name}_lid" type="box" size="{_v(X / 2, Y / 2, 0.001)}" pos="{_v(lid_x, 0, 0.001)}" mass="{CASE_MASS / 6:.4f}" rgba="0.85 0.90 0.92 0.25" {SOLID}')
    for sx, sy, ox, oy in ((X / 2, 0.0008, 0, Y / 2), (X / 2, 0.0008, 0, -Y / 2), (0.0008, Y / 2, X / 2, 0), (0.0008, Y / 2, -X / 2, 0)):  # the lid's edge
        geoms.append(f'type="box" size="{_v(sx, sy, 0.0013)}" pos="{_v(lid_x + ox, oy, 0.0013)}" rgba="0.90 0.95 1.00 0.75" {VIS}')
    geoms.append(f'type="box" size="0.003 0.008 0.003" pos="{_v(X / 2 + 0.001, 0, 0.004)}" {blue} {VIS}')  # the hinge
    # the card on the tray floor: a band at the far end and a point toward the handles; the shafts lie on it
    yellow, ink = 'rgba="0.93 0.74 0.12 1"', 'rgba="0.10 0.10 0.10 1"'
    card_y = 0.012
    geoms.append(f'type="box" size="{_v(X / 2 - w - 0.002, (Y / 2 - w - 0.002 - card_y) / 2, 0.0003)}" pos="{_v(0, (Y / 2 - w - 0.002 + card_y) / 2, w + 0.0003)}" {yellow} {VIS}')
    side = (X / 2 - w - 0.002) / np.sqrt(2)
    geoms.append(f'type="box" size="{_v(side, side, 0.0003)}" pos="{_v(0, card_y, w + 0.00025)}" quat="{_quat(("z", np.pi / 4))}" {yellow} {VIS}')
    geoms.append(f'type="box" size="{_v(0.026, 0.0012, 0.0002)}" pos="{_v(0, Y / 2 - w - 0.009, w + 0.0007)}" {ink} {VIS}')  # the title line
    for x, y in ((-0.026, 0.050), (-0.016, 0.040), (0.026, 0.047), (0.017, 0.037), (-0.006, 0.022), (0.008, 0.028)):  # the six size marks
        geoms.append(f'type="cylinder" size="0.0022 0.0002" pos="{_v(x, y, w + 0.0007)}" {ink} {VIS}')
    geoms.append(f'name="{name}_region" type="box" size="{_v(X / 2 - w, Y / 2 - w, (Z - w) / 2)}" pos="0 0 {(Z + w) / 2}" {REGION}')
    hh, hs, r, rs = DRIVER_HANDLE / 2, DRIVER_SHAFT / 2, DRIVER_D / 2, DRIVER_SHAFT_D / 2
    across = _quat(("x", np.pi / 2))
    for i in filled:
        x, y = CASE_LANE_X[i], -Y / 2 + w + 0.004 + hh
        geoms.append(f'name="{name}_driver_{i}" type="box" size="{_v(r, hh, r)}" pos="{_v(x, y, w + r)}" mass="0.010" {COL}')
        geoms.append(f'type="cylinder" size="{_v(r, hh)}" pos="{_v(x, y, w + r)}" quat="{across}" rgba="0.78 0.78 0.80 1" {VIS}')
        geoms.append(f'type="cylinder" size="{_v(r * 1.1, 0.003)}" pos="{_v(x, y - hh + 0.003, w + r)}" quat="{across}" rgba="0.60 0.60 0.63 1" {VIS}')
        geoms.append(f'type="cylinder" size="{_v(rs, hs)}" pos="{_v(x, y + hh + hs, w + r)}" quat="{across}" rgba="0.15 0.15 0.17 1" {VIS}')
    return _body(name, geoms)


def _nut_mesh():
    """Vertices and faces of the nut the cameras see: hexagonal outside (flats as the core boxes), round hole."""
    half, h = NUT_FLATS / 2, NUT_H / 2
    verts = []
    for k in range(NUT_SEG):
        a = 2 * np.pi * k / NUT_SEG
        out = half / np.cos((a + np.pi / 6) % (np.pi / 3) - np.pi / 6)  # the hexagon's edge in direction a (corners at 30 + 60 k deg)
        for rad in (out, NUT_HOLE_R):
            verts += [(rad * np.cos(a), rad * np.sin(a), z) for z in (-h, h)]
    faces = []
    for k in range(NUT_SEG):
        ob, ot, ib, it = (4 * k + j for j in range(4))
        ob1, ot1, ib1, it1 = (4 * ((k + 1) % NUT_SEG) + j for j in range(4))
        faces += [(it, ot, ot1), (it, ot1, it1), (ib, ob1, ob), (ib, ib1, ob1),  # top, bottom
                  (ob, ob1, ot1), (ob, ot1, ot), (ib, it1, ib1), (ib, it, it1)]  # outside, hole
    return verts, faces


def asset_lines():
    """Asset lines the bodies of this module need (the nut mesh)."""
    verts, faces = _nut_mesh()
    return [f'    <mesh name="nut_hex" inertia="shell" vertex="{" ".join(f"{x:.6f}" for v in verts for x in v)}" face="{" ".join(str(i) for f in faces for i in f)}" />']


def nut_body(name="nut"):
    """Hex nut lying flat, axis = body z. Contact: six boxes around the hole (pin only) and three boxes making the hexagon."""
    half = NUT_FLATS / 2
    half_w = half * np.tan(np.pi / 6)
    half_t = (half - NUT_HOLE_R) / 2
    geoms = [f'type="mesh" mesh="nut_hex" rgba="0.20 0.20 0.22 1" {VIS}']
    for i in range(6):
        a = np.pi * i / 3
        pose = f'pos="{_v((NUT_HOLE_R + half_t) * np.cos(a), (NUT_HOLE_R + half_t) * np.sin(a), 0)}" quat="{_quat(("z", a))}" size="{_v(half_t, half_w, NUT_H / 2)}"'
        geoms.append(f'name="{name}_bore_{i}" type="box" {pose} mass="0" group="3" contype="2" conaffinity="2" friction="0.4 0.005 0.0001" {CONTACT}')
    for i in range(3):
        geoms.append(f'name="{name}_core_{i}" type="box" quat="{_quat(("z", np.pi * i / 3))}" size="{_v(half, half_w, NUT_H / 2)}" mass="{NUT_MASS / 3:.6f}" contype="4" conaffinity="1" {COL}')
    return _body(name, geoms)


def nut_holder_body(name="nut_holder"):
    """Printed holder: plate, the pin (origin under it, along body z) and the open hoop at +x."""
    hx, hy, hz = HOLDER_PLATE
    black = 'rgba="0.08 0.08 0.09 1"'
    geoms = [f'name="{name}_plate" type="box" size="{_v(hx, hy, hz)}" pos="{_v(HOLDER_PLATE_X, 0, hz)}" mass="{HOLDER_MASS * 0.7:.4f}" {black} {SOLID}',
             f'name="{name}_peg" type="capsule" size="{PIN_R}" fromto="0 0 {2 * hz} 0 0 {PIN_TOP - PIN_R}" mass="0.0005" contype="2" conaffinity="2" friction="0.4 0.005 0.0001" {CONTACT} rgba="0.75 0.75 0.78 1"',
             f'name="{name}_peg_fingers" type="capsule" size="{PIN_R}" fromto="0 0 {2 * hz} 0 0 {PIN_TOP - PIN_R}" mass="0" group="3" contype="8" conaffinity="1" friction="0.4 0.005 0.0001" {CONTACT}']
    half_w = HOOP_R * np.tan(np.pi / HOOP_SEG)
    for i in range(HOOP_SEG):
        a = 2 * np.pi * i / HOOP_SEG
        r = HOOP_R - HOOP_WALL / 2
        geoms.append(f'name="{name}_hoop_{i}" type="box" size="{_v(HOOP_WALL / 2, half_w, HOOP_H / 2)}" pos="{_v(HOOP_X + r * np.cos(a), r * np.sin(a), HOOP_H / 2)}" quat="{_quat(("z", a))}" '
                     f'mass="{HOLDER_MASS * 0.3 / HOOP_SEG:.6f}" {black} {SOLID}')
    geoms.append(f'type="box" size="0.004 0.0025 0.0002" pos="{_v(0.010, -0.008, 2 * hz)}" rgba="0.35 0.33 0.30 1" {VIS}')  # the slot in the plate
    return _body(name, geoms)
