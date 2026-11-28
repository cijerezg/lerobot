"""Looks of a twin desk scene: table top, room colours, where the top camera stands. ``apply`` rewrites a scene.xml text
(TwinText.scene_xml) for one choice of each; the physics is untouched.

- TABLES: the fitted photo of the real desk (``oak``), the same grain in other tones, and tops with no grain. The images are
  written by ``write_textures`` next to the package's room files (scenes/assets/twin/room/table_<name>.png).
- ROOMS: wall colour, a tint on the floor planks, how bright the room light is (1 = the fitted room).
- CAMERAS: the camera the scenes call ``ext`` (the policy's ``top`` image). ``front`` is the real one (in front of the robot,
  looking back at it); the others stand to the robot's left or right, behind it, and straight above the desk.

Frame: x from the robot toward the far edge, y to the robot's left, z up, desk top at z = 0.
"""
import re

import mujoco
import numpy as np
from PIL import Image, ImageFilter

TABLES = ("oak", "walnut", "grey_oak", "white", "black", "green_mat", "speckle", "blue")
ROOMS = {
    "fitted": dict(wall=(0.775, 0.713, 0.671), floor=(1.0, 1.0, 1.0), light=1.0),
    "white": dict(wall=(0.93, 0.93, 0.91), floor=(0.85, 0.85, 0.85), light=1.15),
    "dark": dict(wall=(0.22, 0.23, 0.26), floor=(0.45, 0.42, 0.40), light=0.75),
    "blue": dict(wall=(0.42, 0.55, 0.72), floor=(0.80, 0.85, 0.95), light=1.0),
    "green": dict(wall=(0.50, 0.66, 0.48), floor=(1.0, 0.92, 0.80), light=0.9),
    "yellow": dict(wall=(0.90, 0.80, 0.48), floor=(0.70, 0.55, 0.45), light=1.1),
    "red": dict(wall=(0.66, 0.30, 0.26), floor=(0.60, 0.60, 0.62), light=0.85),
}
LOOK_AT = (0.33, 0.0, 0.02)  # the middle of the work area
CAMERAS = {  # eye, the image's up direction in the world; all look at LOOK_AT. front = the scene's own camera line, kept as it is
    "front": None,
    "left": ((0.33, 0.78, 0.50), (0, 0, 1)),
    "right": ((0.33, -0.78, 0.50), (0, 0, 1)),
    "behind": ((-0.40, 0.30, 0.75), (0, 0, 1)),  # over the robot's left shoulder: straight behind, the arm hides the work area
    "above": ((0.33, 0.0, 1.05), (-1, 0, 0)),  # straight down, the robot at the top of the image as in the real top view
}
FOVY = 60.73
WALL = 'rgba="0.775 0.713 0.671 1"'
AMBIENT = 'ambient=".46 .46 .46"'


def write_textures(folder, photo):
    """table_<name>.png for every TABLES entry from the fitted desk photo `photo` (half size); existing files are kept."""
    todo = [name for name in TABLES if not (folder / f"table_{name}.png").exists()]
    if not todo:
        return
    oak = np.asarray(Image.open(photo).convert("RGB").resize((1011, 742)), np.float32) / 255.0
    grain = oak.mean(2, keepdims=True) / oak.mean()  # the planks and the grain as a brightness pattern around 1
    rng = np.random.default_rng(0)
    H, W = oak.shape[:2]
    made = dict(
        oak=oak,
        walnut=np.array([0.36, 0.22, 0.13]) * grain ** 2.5,
        grey_oak=np.array([0.56, 0.55, 0.53]) * grain ** 1.5,
        white=np.array([0.90, 0.90, 0.88]) * grain ** 0.25,
        black=np.array([0.10, 0.10, 0.11]) * grain ** 1.5,
        blue=np.array([0.20, 0.36, 0.60]) * grain ** 0.25,
    )
    mat = np.full((H, W, 3), (0.13, 0.42, 0.30), np.float32)  # cutting mat: 1 cm lines on the 1.219 x 0.762 m top
    px = W / 0.762
    for k in range(int(1.3 / 0.01)):
        i = int(k * 0.01 * px)
        if i < H:
            mat[i:i + 1 + (k % 5 == 0)] = (0.75, 0.85, 0.70)
        if i < W:
            mat[:, i:i + 1 + (k % 5 == 0)] = (0.75, 0.85, 0.70)
    made["green_mat"] = mat
    noise = np.asarray(Image.fromarray((rng.random((H, W)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255.0
    made["speckle"] = np.array([0.62, 0.62, 0.64]) * (0.55 + 0.9 * noise[..., None])
    for name in todo:
        Image.fromarray((np.clip(made[name], 0, 1) * 255).astype(np.uint8)).save(folder / f"table_{name}.png")


def camera_line(name, eye, up, look_at=LOOK_AT, fovy=FOVY):
    """A fixed camera at `eye` looking at `look_at`, image up = `up` (MuJoCo: the camera looks along its -z, +y is up)."""
    z = np.asarray(eye, float) - look_at; z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return f'    <camera name="{name}" pos="{eye[0]:.4f} {eye[1]:.4f} {eye[2]:.4f}" xyaxes="{" ".join(f"{v:.5f}" for v in (*x, *y))}" fovy="{fovy:.3f}" />\n'


def front_camera(xml):
    """(eye, up, look_at) of the scene's own ``ext`` camera line, look_at where its axis meets the height of LOOK_AT."""
    mt = re.search(r'<camera name="ext" pos="([^"]*)" quat="([^"]*)"', xml)
    eye, R = np.array(mt[1].split(), float), np.zeros(9)
    mujoco.mju_quat2Mat(R, np.array(mt[2].split(), float))
    R = R.reshape(3, 3)
    return eye, R[:, 1], eye - R[:, 2] * (eye[2] - LOOK_AT[2]) / R[2, 2]


def apply(xml, room_xml, table="oak", room="fitted", camera="front", more_cameras="", tone=(1.0, 1.0, 1.0)):
    """`xml` with the table top, room and top camera given: names of TABLES / ROOMS / CAMERAS, or a ROOMS-style dict and an
    (eye, up, look_at) camera. `tone` = rgb factors on the table top. `room_xml` = the text of the room include, written
    into the scene so its colours can change. `more_cameras` = camera lines added to the world as they are."""
    spec = ROOMS[room] if isinstance(room, str) else room
    camera = CAMERAS[camera] if isinstance(camera, str) else camera
    body = re.search(r"<mujocoinclude>\n(.*)</mujocoinclude>", room_xml, re.S)[1]
    body = body.replace('material="table_top"', f'material="table_{table}"')
    assert WALL in body
    body = body.replace(WALL, f'rgba="{spec["wall"][0]:.3f} {spec["wall"][1]:.3f} {spec["wall"][2]:.3f} 1"')
    body = body.replace('material="room_floor_mat"', f'material="room_floor_mat" rgba="{spec["floor"][0]:.3f} {spec["floor"][1]:.3f} {spec["floor"][2]:.3f} 1"')
    include = '    <include file="../assets/twin/room/room.xml" />\n'
    assert include in xml and AMBIENT in xml
    xml = xml.replace(include, body + more_cameras)
    xml = xml.replace(AMBIENT, f'ambient="{0.46 * spec["light"]:.3f} {0.46 * spec["light"]:.3f} {0.46 * spec["light"]:.3f}"')
    xml = re.sub(r'(<light [^\n]*?diffuse=")([^"]*)"', lambda mt: f'{mt[1]}{" ".join(f"{float(v) * spec["light"]:.3f}" for v in mt[2].split())}"', xml)
    assets = (f'    <texture name="table_{table}_tex" type="2d" file="assets/twin/room/table_{table}.png" />\n'
              f'    <material name="table_{table}" texture="table_{table}_tex" texrepeat="1 1" texuniform="false" specular="0.2" shininess="0.3" rgba="{tone[0]:.3f} {tone[1]:.3f} {tone[2]:.3f} 1" />\n')
    xml = xml.replace("  </asset>\n", assets + "  </asset>\n", 1)
    if camera is not None:
        xml, n = re.subn(r'    <camera name="ext"[^\n]*\n', camera_line("ext", *camera), xml)
        assert n == 1
    return xml
