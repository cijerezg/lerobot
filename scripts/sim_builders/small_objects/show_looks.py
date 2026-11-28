"""Sheets of the small objects and of the looks (looks.py) on one desk with all four families.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/show_looks.py

Writes renders/objects_close.png (each family from close above, next to a real wrist frame where one is given on the command
line as family=path), renders/looks_tables.png, renders/looks_rooms.png and renders/looks_cameras.png. The scenes sit in
scenes/_check_small_looks/ (removed at the end).
"""
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import looks as L  # noqa: E402
import small_objects as SO  # noqa: E402
import verify_small_objects as V  # noqa: E402

V1 = V.V1
DESK = [("die", SO.die_body(), (0.40, 0.25, 20)), ("die_2", SO.die_body("die_2"), (0.37, 0.21, 70)), ("dice_cup", SO.cup_body(), (0.30, 0.26, 0)),
        ("plug_yellow", SO.plug_body("plug_yellow", "yellow"), (0.44, 0.10, 40)), ("plug_red", SO.plug_body("plug_red", "red"), (0.43, 0.05, -20)),
        ("plug_blue", SO.plug_body("plug_blue", "blue"), (0.45, 0.01, 80)), ("plug_box", SO.plug_box_body(), (0.33, 0.07, -90)),
        ("screwdriver", SO.screwdriver_body(), (0.44, -0.08, 70)), ("screwdriver_case", SO.case_body(), (0.34, -0.13, -90)),
        ("nut", SO.nut_body(), (0.40, -0.25, 0)), ("nut_2", SO.nut_body("nut_2"), (0.37, -0.28, 20)), ("nut_holder", SO.nut_holder_body(), (0.30, -0.27, 180))]
CLOSE = {  # family: (looked-at xy, eye height, eye offset back toward the robot)
    "plugs": ((0.37, 0.065), 0.26, 0.10), "screwdrivers": ((0.37, -0.11), 0.28, 0.10),
    "nuts": ((0.34, -0.27), 0.20, 0.05), "dice": ((0.35, 0.24), 0.26, 0.12),
}


def main():
    real = dict(arg.split("=") for arg in sys.argv[1:])
    twin = V1.TwinText()
    twin.asset_lines += SO.asset_lines()
    poses = {name: (np.array([x, y, 0.0005 + SO.REST_Z.get(SO.kind_of(name), 0.0)]), V1.quat_z(np.radians(yaw))) for name, _, (x, y, yaw) in DESK}
    twin.bodies.update({name: block for name, block, _ in DESK})
    twin.pose.update(poses)
    base = twin.scene_xml("scene_check_small_looks", list(poses), poses)
    room_xml = (V1.ASSETS / "room/room.xml").read_text()
    L.write_textures(V1.ASSETS / "room", V1.ASSETS / "room/table_top_fit.png")
    folder = V1.SCENES / "_check_small_looks"; folder.mkdir(exist_ok=True)
    close = "".join(L.camera_line(f"close_{fam}", (xy[0] - back, xy[1], h), (1, 0, 0), look_at=(*xy, 0.01), fovy=40.0) for fam, (xy, h, back) in CLOSE.items())

    def shots(cams, **look):
        (folder / "scene.xml").write_text(L.apply(base, room_xml, more_cameras=close, **look))
        return V1.render(folder, cams)

    out = HERE / "renders"; out.mkdir(exist_ok=True)
    tiles = []
    for fam, img in shots([f"close_{fam}" for fam in CLOSE]).items():
        fam = fam.removeprefix("close_")
        tiles.append((f"{fam}: sim", img))
        if fam in real:
            tiles.append((f"{fam}: real wrist frame", np.asarray(Image.open(real[fam]).convert("RGB"))))
    V1.sheet(tiles, out / "objects_close.png", cols=2, size=(640, 480))
    V1.sheet([(f"table {t}", shots(["ext"], table=t)["ext"]) for t in L.TABLES], out / "looks_tables.png", cols=4, size=(640, 480))
    V1.sheet([(f"room {r} ({cam})", shots(["ext"], room=r, camera=cam)["ext"]) for r in L.ROOMS for cam in ("left", "behind")], out / "looks_rooms.png", cols=4, size=(640, 480))
    mixes = [("oak", "fitted"), ("walnut", "blue"), ("white", "dark")]
    V1.sheet([(f"camera {cam}, table {t}, room {r}", shots(["ext"], table=t, room=r, camera=cam)["ext"]) for t, r in mixes for cam in L.CAMERAS],
             out / "looks_cameras.png", cols=5, size=(480, 360))
    shutil.rmtree(folder)


if __name__ == "__main__":
    main()
