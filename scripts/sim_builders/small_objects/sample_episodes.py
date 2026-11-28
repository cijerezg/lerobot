"""One small objects scene per episode, drawn from the base units: the objects (small_objects.py), the table top, the room and
where the top camera stands (looks.py). ``draw`` gives the episode as plain numbers, ``write`` the scene.xml of it.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/sample_episodes.py [n=24] [seed=0] [solved=8]

Draws n episodes, runs the 1 s settle on each, the scripted pick and place (verify_small_objects.py) on the first `solved`, and
writes renders/sampled_episodes.png (the top camera of each). The scene sits in scenes/_sampled_episode/ (removed at the end).

What is drawn:
- families on the desk (FAMILIES_P: mostly one), objects of each (COUNTS), the plug colours, the lanes of the case that are
  already filled and the free lanes the screwdrivers go to;
- poses: places near the robot (PLACE_X), objects anywhere the top pinch reaches (OBJECT_X, REACH_M), any yaw, footprints
  CLEAR_M apart (CLEAR_PLACES_M between two places). With the camera in front, objects stay at x >= FRONT_OBJECT_X (nearer,
  the arm hides them from it);
- a draw is kept only when the top pinch reaches every point of every move (``reachable``; about three draws in five);
- table: one of looks.TABLES, darkened and tinted a little; room: one of looks.ROOMS with wall, floor and light moved around it;
- top camera: one of looks.CAMERAS (CAMERA_P), moved CAMERA_EYE_M, aimed CAMERA_AIM_M off, rolled CAMERA_ROLL_DEG. It stays
  where it is for the whole episode. The wrist camera is the robot's.

Frame: x from the robot toward the far edge, y to the robot's left, z up, desk top at z = 0.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_small_layouts as B  # noqa: E402
import looks as L  # noqa: E402
import small_objects as SO  # noqa: E402
import verify_small_objects as V  # noqa: E402

V1 = V.V1
FAMILIES = ("die", "plug", "screwdriver", "nut")
FAMILIES_P = (0.55, 0.30, 0.10, 0.05)  # 1, 2, 3, 4 families on the desk
COUNTS = dict(die=(1, 3), plug=(1, 3), screwdriver=(1, 2), nut=(1, 2))
CASE_FILLED_MAX = 3
PLACE_X, OBJECT_X, FRONT_OBJECT_X, Y_M, REACH_M = (0.27, 0.40), (0.30, 0.46), 0.36, 0.28, 0.47
CLEAR_M, CLEAR_PLACES_M = 0.030, 0.012
CAMERA_P = dict(front=0.40, left=0.15, right=0.15, behind=0.15, above=0.15)
CAMERA_EYE_M, CAMERA_AIM_M, CAMERA_ROLL_DEG = 0.04, 0.03, 4.0
TABLE_DARKER, TABLE_TINT = 0.20, 0.06
ROOM_WALL, ROOM_FLOOR, ROOM_LIGHT = 0.08, 0.08, 0.15
FOLDER = V1.SCENES / "_sampled_episode"


def object_names(family, n, rng):
    if family == "plug":
        return [f"plug_{c}" for c in rng.permutation(SO.BOX_COLOURS)[:n]]
    return [family if i == 0 else f"{family}_{i + 1}" for i in range(n)]


def body_xml(name, spec):
    return SO.case_body(name, filled=tuple(spec["case_filled"])) if name == "screwdriver_case" else B.body_xml(name)


def footprints(twin):
    """Outline of every kind of body around its origin (yaw 0), from a scene with one of each."""
    names = ["die", "plug_red", "screwdriver", "nut", *SO.PLACE.values()]
    poses = {n: (np.array([0.2 + 0.3 * (i % 4), 0.3 * (i // 4), 0.0005 + SO.REST_Z.get(SO.kind_of(n), 0.0)]), V1.quat_z(0.0)) for i, n in enumerate(names)}
    twin.bodies.update({n: B.body_xml(n) for n in names})
    twin.pose.update(poses)
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "scene.xml").write_text(twin.scene_xml("scene_sampled_episode", names, poses))
    scene = V1.Scene(FOLDER / "scene.xml", names)
    return {SO.kind_of(n) or n: scene.footprint(n) - poses[n][0][:2] for n in names}


def draw_poses(names, front, outlines, rng):
    """{body: (x, y, yaw deg)} with the footprints apart, places first; None when a body found no room."""
    placed, out = [], {}
    for name in sorted(names, key=lambda n: SO.kind_of(n) is not None):
        kind = SO.kind_of(name)
        for _ in range(300):
            x = rng.uniform(*PLACE_X) if kind is None else rng.uniform(FRONT_OBJECT_X if front else OBJECT_X[0], OBJECT_X[1])
            y, yaw = rng.uniform(-Y_M, Y_M), rng.uniform(-180.0, 180.0)
            if np.hypot(x, y) > REACH_M or (name == "dice_cup" and not (x <= 0.30 or (x <= 0.40 and abs(y) <= 0.2))):
                continue
            poly = outlines[kind or name] @ V1.rz(np.radians(yaw))[:2, :2].T + (x, y)
            if all(V1.gap(poly, other) > (CLEAR_PLACES_M if kind is None and other_kind is None else CLEAR_M) for other, other_kind in placed):
                placed.append((poly, kind)); out[name] = (round(x, 4), round(y, 4), round(yaw, 1))
                break
        else:
            return None
    return out


def draw(rng, outlines, front):
    """One episode. `front` = (eye, up, look_at) of the real top camera (looks.front_camera)."""
    spec = dict(camera=dict(name=str(rng.choice(list(CAMERA_P), p=list(CAMERA_P.values())))))
    eye, up, aim = front if spec["camera"]["name"] == "front" else (*L.CAMERAS[spec["camera"]["name"]], L.LOOK_AT)
    eye = np.asarray(eye) + rng.uniform(-CAMERA_EYE_M, CAMERA_EYE_M, 3)
    aim = np.asarray(aim) + (*rng.uniform(-CAMERA_AIM_M, CAMERA_AIM_M, 2), 0.0)
    axis, roll = (eye - aim) / np.linalg.norm(eye - aim), np.radians(rng.uniform(-CAMERA_ROLL_DEG, CAMERA_ROLL_DEG))
    up = np.asarray(up, float) * np.cos(roll) + np.cross(axis, up) * np.sin(roll)
    spec["camera"].update(eye=eye.round(4).tolist(), up=up.round(4).tolist(), look_at=aim.round(4).tolist())
    spec["table"] = str(rng.choice(L.TABLES))
    spec["table_tone"] = ((1.0 - rng.uniform(0.0, TABLE_DARKER)) * (1.0 - rng.uniform(0.0, TABLE_TINT, 3))).round(3).tolist()
    room = L.ROOMS[str(rng.choice(list(L.ROOMS)))]
    spec["room"] = dict(wall=np.clip(room["wall"] + rng.uniform(-ROOM_WALL, ROOM_WALL, 3), 0, 1).round(3).tolist(),
                        floor=np.clip(room["floor"] + rng.uniform(-ROOM_FLOOR, ROOM_FLOOR, 3), 0, 1).round(3).tolist(),
                        light=round(room["light"] * rng.uniform(1.0 - ROOM_LIGHT, 1.0 + ROOM_LIGHT), 3))
    while True:
        families = [str(f) for f in rng.permutation(FAMILIES)[:1 + rng.choice(4, p=FAMILIES_P)]]
        objects = [name for f in families for name in object_names(f, rng.integers(COUNTS[f][0], COUNTS[f][1] + 1), rng)]
        poses = draw_poses(objects + [SO.PLACE[f] for f in families], spec["camera"]["name"] == "front", outlines, rng)
        if poses is not None:
            break
    lanes = [int(i) for i in rng.permutation(6)]
    drivers = [o for o in objects if o.startswith("screwdriver")]
    spec["case_filled"] = sorted(lanes[len(drivers):][:rng.integers(0, CASE_FILLED_MAX + 1)])
    spec["objects"] = poses
    spec["moves"] = []
    for name in objects:
        kind = SO.kind_of(name)
        at, yaw = dict(die=((0.0, 0.0), None), plug=(B.COMPARTMENT.get(name.split("_")[-1]), 0.0), nut=((0.0, 0.0), 0.0),
                       screwdriver=((SO.CASE_LANE_X[lanes[len([mv for mv in spec["moves"] if mv["place"] == "screwdriver_case"])]], -0.022), 90.0))[kind]
        spec["moves"].append(dict(body=name, place=SO.PLACE[kind], at=list(at), yaw=yaw, up=SO.NUT_H * len([mv for mv in spec["moves"] if mv["place"] == "nut_holder"])))
    return spec


def write(spec, twin, room_xml, folder=FOLDER):
    """scene.xml + episode.json of `spec` in `folder` (a folder under the package's scenes/, the scene reads ../assets)."""
    bodies = list(spec["objects"])
    twin.bodies.update({b: body_xml(b, spec) for b in bodies})
    poses = {b: (np.array([x, y, 0.0005 + SO.REST_Z.get(SO.kind_of(b), 0.0)]), V1.quat_z(np.radians(yaw))) for b, (x, y, yaw) in spec["objects"].items()}
    twin.pose.update(poses)
    cam = spec["camera"]
    xml = L.apply(twin.scene_xml(f"scene_{folder.name}", bodies, poses), room_xml, table=spec["table"], tone=spec["table_tone"], room=spec["room"],
                  camera=(cam["eye"], cam["up"], np.array(cam["look_at"])))
    folder.mkdir(exist_ok=True)
    (folder / "scene.xml").write_text(xml)
    (folder / "episode.json").write_text(json.dumps(spec, indent=1) + "\n")
    return bodies


def reachable(spec, folder=FOLDER):
    """The top pinch reaches every point of every scripted move of the written scene (any wrist yaw is not enough: the plug and
    the screwdriver go into their place one way round or the other)."""
    bodies = [b for mv in spec["moves"] for b in (mv["body"], mv["place"])]
    scene, pinch = V1.Scene(folder / "scene.xml", bodies), V.Pinch(folder, bodies)
    return all(V.top_pinches(scene.m, scene.d, pinch, mv)[-1] is not None for mv in spec["moves"])


def sample(rng, outlines, front, twin, room_xml, folder=FOLDER):
    """Draw and write episodes until one is within the top pinch's reach: (spec, bodies, draws it took)."""
    draws = 0
    while True:
        spec = draw(rng, outlines, front)
        bodies = write(spec, twin, room_xml, folder)
        draws += 1
        if reachable(spec, folder):
            return spec, bodies, draws


def placed(row):
    """The scripted move left the object where it belongs (its position in the place's frame right after the release)."""
    rel, goal = np.array(row["rel_mm"]) * 1e-3, np.array(row["goal_mm"]) * 1e-3
    kind = SO.kind_of(row["body"])
    return bool(dict(die=np.linalg.norm(rel[:2]) < SO.CUP_R_BOTTOM and rel[2] < SO.CUP_H / 2,
                     plug=np.abs(rel[:2] - goal).max() < 0.010 and rel[2] < SO.BOX[2],
                     screwdriver=abs(rel[0] - goal[0]) < 0.004 and rel[2] < SO.CASE[2],
                     nut=np.linalg.norm(rel[:2]) < 0.0015)[kind])


def main():
    n, seed, solved = (int(v) for v in (sys.argv[1:] + ["24", "0", "8"][len(sys.argv) - 1:]))
    twin = V1.TwinText()
    twin.asset_lines += SO.asset_lines()
    room_xml = (V1.ASSETS / "room/room.xml").read_text()
    L.write_textures(V1.ASSETS / "room", V1.ASSETS / "room/table_top_fit.png")
    outlines, front = footprints(twin), L.front_camera(twin.camera)
    rng = np.random.default_rng(seed)
    tiles, settled, done, draws = [], 0, [], 0
    for i in range(n):
        spec, bodies, k = sample(rng, outlines, front, twin, room_xml)
        draws += k
        settle = V1.settle(FOLDER, bodies)
        settled += settle["max_moved_mm"] < 1.0
        line = f"{i}: {spec['camera']['name']}, {spec['table']},{' case filled ' + str(spec['case_filled']) + ',' if 'screwdriver_case' in bodies else ''} settle {settle['max_moved_mm']} mm, {' '.join(bodies)}"
        if i < solved:
            try:
                rows = V.run(FOLDER, spec["moves"])
                done += [placed(row) for row in rows]
                line += f"  scripted: {[placed(row) for row in rows]}"
            except (AssertionError, ValueError) as err:  # no top pinch at a pose of the move (ValueError: lost on the way)
                done += [False] * len(spec["moves"])
                line += f"  scripted: no top pinch ({str(err)[:60]})"
        print(line, flush=True)
        tiles.append((f"{i}: camera {spec['camera']['name']}, table {spec['table']}", V1.render(FOLDER, ["ext"])["ext"]))
    print(f"{draws} draws for {n} episodes within reach; settled {settled} of {n}; scripted moves that placed the object {sum(done)} of {len(done)}")
    out = HERE / "renders"; out.mkdir(exist_ok=True)
    V1.sheet(tiles, out / "sampled_episodes.png", cols=6, size=(480, 360))
    shutil.rmtree(FOLDER)


if __name__ == "__main__":
    main()
