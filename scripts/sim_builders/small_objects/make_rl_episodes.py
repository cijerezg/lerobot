"""Sampled small objects episodes (sample_episodes.py) written out as scenes for collecting RL data in the sim.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/make_rl_episodes.py <out root> [n=400] [seed=1000]

Writes <out root>/rebot_b601_sim/scenes/ep_<i>/scene.xml + episode.json (the drawn numbers, with the settled pose of every
body added as ``settled``) and .../scenes/sheet.png (the top camera of the first 48). The scenes read the robot file, its meshes
and the scene assets through relative paths, so <out root> gets links that give it the package's layout
(rebot_b601_follower, rebot_b601_sim/scenes/assets, .../rebot_b601_dm_photo.xml). Existing episode folders are kept as they are.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import looks as L  # noqa: E402
import sample_episodes as S  # noqa: E402
import small_objects as SO  # noqa: E402

V1 = S.V1


def setup(root):
    """The links that give `root` (<out root>/rebot_b601_sim/scenes) the package's layout, and what sample_episodes draws a scene from."""
    root.mkdir(parents=True, exist_ok=True)
    for link, target in ((root / "assets", V1.SCENES / "assets"), (root / "rebot_b601_dm_photo.xml", V1.SCENES / "rebot_b601_dm_photo.xml"),
                         (root.parents[1] / "rebot_b601_follower", V1.SCENES.parents[1] / "rebot_b601_follower")):
        if not link.exists():
            link.symlink_to(target.resolve())
    twin = V1.TwinText()
    twin.asset_lines += SO.asset_lines()
    room_xml = (V1.ASSETS / "room/room.xml").read_text()
    L.write_textures(V1.ASSETS / "room", V1.ASSETS / "room/table_top_fit.png")
    outlines, front = S.footprints(twin), L.front_camera(twin.camera)
    shutil.rmtree(S.FOLDER, ignore_errors=True)  # footprints() leaves its scratch scene in the package
    return outlines, front, twin, room_xml


def episode(folder, rng, drawn):
    """One sampled scene that stays where it is in the 1 s settle, written to `folder`; `drawn` = what setup returned."""
    while True:
        spec, bodies, _ = S.sample(rng, *drawn, folder)
        settle = V1.settle(folder, bodies)
        if settle["max_moved_mm"] < 1.0:
            break
    scene = V1.Scene(folder / "scene.xml", bodies)
    spec["settled"] = {b: [*scene.d.xpos[scene.m.body(b).id].round(4).tolist(), round(float(np.degrees(S.V.yaw_of(scene.d, scene.m.body(b).id))), 1)] for b in bodies}
    (folder / "episode.json").write_text(json.dumps(spec, indent=1) + "\n")
    return spec, bodies


def main():
    root = Path(sys.argv[1]).resolve() / "rebot_b601_sim" / "scenes"
    n, seed = (int(v) for v in (sys.argv[2:] + ["400", "1000"][len(sys.argv) - 2:]))
    drawn = setup(root)
    tiles = []
    for i in range(n):
        folder = root / f"ep_{i:04d}"
        if folder.exists():
            continue
        spec, bodies = episode(folder, np.random.default_rng(seed + i), drawn)
        print(i, spec["camera"]["name"], spec["table"], " ".join(bodies), flush=True)
        if len(tiles) < 48:
            tiles.append((f"{i}: {spec['camera']['name']}, {spec['table']}", V1.render(folder, ["ext"])["ext"]))
    if tiles:
        V1.sheet(tiles, root / "sheet.png", cols=8, size=(480, 360))


if __name__ == "__main__":
    main()
