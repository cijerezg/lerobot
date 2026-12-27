"""Render a visual proposal sheet for the 16 held-brick LEGO coordinate-following scenes.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/lego/render_held_proposal.py

For each of the 16 layouts:
- Builds the scene with the green board, any pre-seated layer-1 base bricks, and the target brick
  physically pinched between the closed gripper fingertips at carry height.
- Runs 0.5 s of MuJoCo physics settling (matching ``RebotB601Sim._reset_scene``) and verifies
  the brick stays securely held in the gripper without slipping or dropping.
- Renders ``top`` (with target footprint + arrow overlay) and ``wrist`` camera views.
- Saves 4 group sheets + 1 full 16-layout overview sheet under ``renders/held_proposal/``.
"""

from __future__ import annotations

import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "small_objects"))
sys.path.insert(0, str(HERE))
import build_lego_layouts as B  # noqa: E402
import lego_objects as LO  # noqa: E402
import verify_small_objects as V  # noqa: E402

from lerobot.robots.rebot_b601_sim.lego_task import LegoPlacement  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import (  # noqa: E402
    ARM_DOF,
    GRIPPER_DEG_OPEN,
    GRIPPER_SLIDE_OPEN,
    from_qpos,
    to_qpos,
    twin_spec,
)

V1 = B.V1
VT = B.VT
ZERO_DEG = np.array([0.0, -3.43, 0.0, 0.0, 0.0, 0.0, 0.0])
HOLD_Z = 0.054  # realistic carry height above desk (m), matches real lego2..lego5 move segments and clears layer-1 bricks
PRE_HOLD_DX_M = -0.045  # 2.0 s pre-roll starts 4.5 cm closer to robot (-X, north of board) just off table
PRE_HOLD_Z_M = 0.022
PREROLL_STEPS = 60  # 2.0 s at 30 Hz
REAL_CARRY_SEED_RAD = np.deg2rad([0.0, -112.7, -86.6, 55.3, 7.6, 0.0])


@dataclass(frozen=True)
class PreSeated:
    body: str
    span: tuple[int, int, int, int]
    layer: int = 1


@dataclass(frozen=True)
class HeldSpec:
    idx: int
    group: str
    name: str
    board: tuple[float, float, float]  # (x, y, yaw_deg)
    hold_xy: tuple[float, float]  # world (x, y) where arm starts holding brick
    hold_brick_yaw_board_deg: float  # brick yaw in board frame (0 = long axis along board x, 90 = along board y)
    placement: LegoPlacement
    pre_seated: tuple[PreSeated, ...] = ()
    direction_note: str = ""


SPECS: tuple[HeldSpec, ...] = (
    # --- Group 1 (reserve): Horizontal board (yaw = +90), matched Left (west) vs Right (east) from center ---
    HeldSpec(
        1, "Group 1: Horizontal Board (+90) -- Matched West vs. East",
        "lego_hold_h_left_2x2",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, 0.00),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement("lego_white_2x2", "white 2x2", (12, 4, 13, 5), grasp_side=None),
        direction_note="WEST (left) + mid",
    ),
    HeldSpec(
        2, "Group 1: Horizontal Board (+90) -- Matched West vs. East",
        "lego_hold_h_right_2x2",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, 0.00),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement("lego_white_2x2", "white 2x2", (2, 4, 3, 5), grasp_side=None),
        direction_note="EAST (right) + mid  [counterfactual to #1]",
    ),
    HeldSpec(
        3, "Group 1: Horizontal Board (+90) -- Matched West vs. East",
        "lego_hold_h_left_near_2x4",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement("lego_brown_2x4", "brown 2x4", (11, 1, 14, 2), grasp_side="narrow"),
        direction_note="WEST (left) + NORTH (near)",
    ),
    HeldSpec(
        4, "Group 1: Horizontal Board (+90) -- Matched West vs. East",
        "lego_hold_h_right_far_2x4",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement("lego_brown_2x4", "brown 2x4", (1, 6, 4, 7), grasp_side="narrow"),
        direction_note="EAST (right) + SOUTH (far)  [counterfactual to #3]",
    ),
    # --- Group 2: Horizontal board (yaw = +90), North/South + West/East ---
    HeldSpec(
        5, "Group 2: Horizontal Board (+90) -- Near/Far + West/East",
        "lego_hold_v_west_near_2x2",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, 0.00),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement("lego_light_blue_2x2", "light blue 2x2", (13, 1, 14, 2), grasp_side=None),
        direction_note="WEST (left) + NORTH (near)",
    ),
    HeldSpec(
        6, "Group 2: Horizontal Board (+90) -- Near/Far + West/East",
        "lego_hold_v_east_near_2x2",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, 0.00),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement("lego_light_blue_2x2", "light blue 2x2", (2, 1, 3, 2), grasp_side=None),
        direction_note="EAST (right) + NORTH (near)  [counterfactual to #5]",
    ),
    HeldSpec(
        7, "Group 2: Horizontal Board (+90) -- Near/Far + West/East",
        "lego_hold_v_west_far_2x6",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement("lego_white_2x6", "white 2x6", (9, 6, 14, 7), grasp_side="narrow"),
        direction_note="WEST (left) + SOUTH (far)",
    ),
    HeldSpec(
        8, "Group 2: Horizontal Board (+90) -- Near/Far + West/East",
        "lego_hold_v_east_far_2x4",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement("lego_green_2x4", "green 2x4", (1, 6, 4, 7), grasp_side="narrow"),
        direction_note="EAST (right) + SOUTH (far)  [counterfactual to #7]",
    ),
    # --- Group 3: Off-Center Starts & 90-deg Rotation ---
    HeldSpec(
        9, "Group 3: Off-Center Starts & 90-deg Wrist Rotation",
        "lego_hold_off_further_left",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, -0.045),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement("lego_white_2x2", "white 2x2", (13, 4, 14, 5), grasp_side=None),
        direction_note="Start west -> CONTINUE FURTHER WEST",
    ),
    HeldSpec(
        10, "Group 3: Off-Center Starts & 90-deg Wrist Rotation",
        "lego_hold_off_back_right",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, -0.045),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement("lego_white_2x2", "white 2x2", (2, 4, 3, 5), grasp_side=None),
        direction_note="Start west -> REVERSE EAST  [counterfactual to #9]",
    ),
    HeldSpec(
        11, "Group 3: Off-Center Starts & 90-deg Wrist Rotation",
        "lego_hold_rot_left_2x4",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement("lego_tan_2x4", "tan 2x4", (12, 3, 13, 6), grasp_side="narrow"),
        direction_note="ROTATE 90 deg (north-south) + WEST",
    ),
    HeldSpec(
        12, "Group 3: Off-Center Starts & 90-deg Wrist Rotation",
        "lego_hold_rot_right_2x4",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement("lego_tan_2x4", "tan 2x4", (2, 3, 3, 6), grasp_side="narrow"),
        direction_note="ROTATE 90 deg (north-south) + EAST  [counterfactual to #11]",
    ),
    # --- Group 4: 2nd-Layer Stacking ('stacked to ... from <corner> corner of [<pos> ]<support_piece>') ---
    HeldSpec(
        13, "Group 4: Stacking (2nd Layer) -- West vs. East",
        "lego_hold_top_color_left",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, 0.00),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement(
            "lego_light_blue_2x2", "light blue 2x2", (12, 3, 13, 4),
            layer=2, on_top_of="white 2x2", support_span=(12, 3, 13, 4), ref_corner="southwest", grasp_side=None,
        ),
        pre_seated=(
            PreSeated("lego_dist_white_2x2", (12, 3, 13, 4)),
            PreSeated("lego_dist_brown_2x2", (2, 3, 3, 4)),
        ),
        direction_note="WEST onto white 2x2  [color + coord]",
    ),
    HeldSpec(
        14, "Group 4: Stacking (2nd Layer) -- West vs. East",
        "lego_hold_top_color_right",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.310, 0.00),
        hold_brick_yaw_board_deg=90.0,
        placement=LegoPlacement(
            "lego_light_blue_2x2", "light blue 2x2", (2, 3, 3, 4),
            layer=2, on_top_of="brown 2x2", support_span=(2, 3, 3, 4), ref_corner="southeast", grasp_side=None,
        ),
        pre_seated=(
            PreSeated("lego_dist_white_2x2", (12, 3, 13, 4)),
            PreSeated("lego_dist_brown_2x2", (2, 3, 3, 4)),
        ),
        direction_note="EAST onto brown 2x2  [counterfactual to #13]",
    ),
    HeldSpec(
        15, "Group 4: Stacking (2nd Layer) -- West vs. East",
        "lego_hold_top_same_left",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement(
            "lego_green_2x4", "green 2x4", (10, 3, 13, 4),
            layer=2, on_top_of="west white 2x6", support_span=(9, 3, 14, 4), ref_corner="southwest", grasp_side="narrow",
        ),
        pre_seated=(
            PreSeated("lego_dist_white_2x6_1", (9, 3, 14, 4)),
            PreSeated("lego_dist_white_2x6_2", (1, 3, 6, 4)),
        ),
        direction_note="WEST onto west white 2x6",
    ),
    HeldSpec(
        16, "Group 4: Stacking (2nd Layer) -- West vs. East",
        "lego_hold_top_same_right",
        board=(0.39, 0.00, 90.0),
        hold_xy=(0.290, 0.00),
        hold_brick_yaw_board_deg=0.0,
        placement=LegoPlacement(
            "lego_green_2x4", "green 2x4", (2, 3, 5, 4),
            layer=2, on_top_of="east white 2x6", support_span=(1, 3, 6, 4), ref_corner="southeast", grasp_side="narrow",
        ),
        pre_seated=(
            PreSeated("lego_dist_white_2x6_1", (9, 3, 14, 4)),
            PreSeated("lego_dist_white_2x6_2", (1, 3, 6, 4)),
        ),
        direction_note="EAST onto east white 2x6  [counterfactual to #15]",
    ),
)


def board_local_to_world(board: tuple[float, float, float], lx: float, ly: float, lz: float = 0.0) -> np.ndarray:
    bx, by, byaw_deg = board
    c, s = np.cos(np.radians(byaw_deg)), np.sin(np.radians(byaw_deg))
    return np.array([bx + c * lx - s * ly, by + s * lx + c * ly, lz])


def stud_to_board_local(ix: float, iy: float) -> tuple[float, float]:
    return (((LO.BOARD_NX - 1) / 2.0 - ix) * LO.PITCH, ((LO.BOARD_NY - 1) / 2.0 - iy) * LO.PITCH)


def project_world_points(m: mujoco.MjModel, d: mujoco.MjData, cam_name: str, pts: np.ndarray, w: int, h: int) -> np.ndarray:
    cam_id = m.camera(cam_name).id
    cam_pos = d.cam_xpos[cam_id]
    cam_mat = d.cam_xmat[cam_id].reshape(3, 3)  # columns are camera x, y, z in world
    fovy = np.radians(m.cam_fovy[cam_id])
    fy = 0.5 * h / np.tan(0.5 * fovy)
    fx = fy
    cx, cy = w / 2.0, h / 2.0
    out = []
    for p in pts:
        v = cam_mat.T @ (p - cam_pos)
        # MuJoCo camera looks along -z, +x right, +y up
        z = -v[2]
        u = cx + fx * (v[0] / z)
        px = cy - fy * (v[1] / z)
        out.append([u, px])
    return np.array(out)


def draw_target_overlay(img: np.ndarray, m: mujoco.MjModel, d: mujoco.MjData, spec: HeldSpec) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    p = spec.placement
    x1, y1, x2, y2 = p.span
    # Four outer corners of the target stud footprint on top of board / lower layer
    sx0, sy0 = stud_to_board_local(x1 - 0.5, y1 - 0.5)
    sx1, sy1 = stud_to_board_local(x2 + 0.5, y2 + 0.5)
    z_top = LO.BOARD_H + (p.layer - 1) * LO.BRICK_H + LO.STUD_H
    corners_w = np.array([
        board_local_to_world(spec.board, sx0, sy0, z_top),
        board_local_to_world(spec.board, sx1, sy0, z_top),
        board_local_to_world(spec.board, sx1, sy1, z_top),
        board_local_to_world(spec.board, sx0, sy1, z_top),
    ])
    pts_2d = project_world_points(m, d, "ext", corners_w, w, h).astype(np.int32)
    # Semi-transparent fill + bright magenta/cyan outline
    overlay = out.copy()
    cv2.fillPoly(overlay, [pts_2d], (255, 60, 220))
    out = cv2.addWeighted(overlay, 0.28, out, 0.72, 0)
    cv2.polylines(out, [pts_2d], True, (255, 40, 220), 2, cv2.LINE_AA)

    # Arrow from held brick center to target center
    bid = m.body(p.body).id
    start_w = d.xpos[bid].copy()
    slot_x, slot_y, _, _, _ = p.slot_geometry()
    end_w = board_local_to_world(spec.board, slot_x, slot_y, z_top)
    se_2d = project_world_points(m, d, "ext", np.array([start_w, end_w]), w, h).astype(np.int32)
    cv2.arrowedLine(
        out,
        tuple(se_2d[0]),
        tuple(se_2d[1]),
        (255, 230, 0),
        3,
        cv2.LINE_AA,
        tipLength=0.18,
    )
    cv2.circle(out, tuple(se_2d[0]), 5, (0, 255, 255), -1, cv2.LINE_AA)
    return out


def render_one(spec: HeldSpec, twin: V1.TwinText, ext_cam: str, tmpdir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    p = spec.placement
    bodies = ["lego_board", p.body] + [ps.body for ps in spec.pre_seated]
    markers = B._target_markers((p,))
    for b in bodies:
        twin.bodies[b] = LO.body_xml(b, target_markers=markers if b == "lego_board" else ())

    # Initial poses: board + pre-seated bricks flush on studs, held brick temporarily off to side for IK
    bx, by, byaw = spec.board
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "lego_board": (np.array([bx, by, 0.0005]), V1.quat_z(np.radians(byaw))),
    }
    for ps in spec.pre_seated:
        _, _, shape = LO.parse_piece_name(ps.body)
        sx, sy, ez, syaw_deg = LO.span_slot(*ps.span, shape, layer=ps.layer)
        wpos = board_local_to_world(spec.board, sx, sy, 0.0005 + ez)
        poses[ps.body] = (wpos, V1.quat_z(np.radians(byaw + syaw_deg)))

    # Held brick target position in world
    hold_xy = np.array(spec.hold_xy, dtype=float)
    brick_world_yaw_rad = np.radians(byaw + spec.hold_brick_yaw_board_deg)
    poses[p.body] = (np.array([hold_xy[0], hold_xy[1], HOLD_Z]), V1.quat_z(brick_world_yaw_rad))

    twin.pose.update(poses)
    folder = tmpdir
    folder.mkdir(parents=True, exist_ok=True)
    xml = twin.scene_xml(f"scene_{spec.name}", bodies, poses)
    xml = re.sub(r'    <camera name="ext"[^\n]*\n', ext_cam, xml, count=1)
    (folder / "scene.xml").write_text(xml)

    # Solve top-pinch IK seeded from real lego1 carry posture (elbow-back, never blocking top camera)
    pinch = V.Pinch(folder, bodies)
    axis_offset = np.pi / 2.0  # closing along brick local Y (short 2-stud width)
    q_arm = None
    best_dist = 1e9
    for sign in (1.0, -1.0):
        a = brick_world_yaw_rad + axis_offset
        closing = sign * np.array([np.cos(a), np.sin(a), 0.0])
        seed_q = REAL_CARRY_SEED_RAD.copy()
        seed_q[0] = np.arctan2(hold_xy[1], hold_xy[0])
        pinch.last = seed_q
        q_try = pinch(hold_xy, HOLD_Z, closing)
        if q_try is not None:
            dist = float(np.linalg.norm(q_try[:4] - seed_q[:4]))
            if dist < best_dist:
                best_dist = dist
                q_arm = q_try
    assert q_arm is not None, f"{spec.name}: IK failed at hold_xy={hold_xy}, z={HOLD_Z}"

    # Compute exact fingertip midpoint at q_arm so the brick sits dead-center between fingers
    m_tmp = twin_spec(folder / "scene.xml", gravcomp=True, base_flex=35.0).compile()
    d_tmp = mujoco.MjData(m_tmp)
    q0 = int(m_tmp.jnt_qposadr[m_tmp.joint("joint1").id])
    # Start gripper slightly wider than 15.8 mm brick width? No: set qpos to ~16 mm opening, ctrl to 0 (closed) so it pinches immediately!
    start_deg = from_qpos(np.concatenate([q_arm, [0.0, 0.0]])) - ZERO_DEG
    start_deg[6] = 0.0  # closed gripper target

    d_tmp.qpos[q0 : q0 + 8] = to_qpos(start_deg + ZERO_DEG)
    mujoco.mj_forward(m_tmp, d_tmp)
    ge = m_tmp.body("gripper_end").id
    tip_pos = d_tmp.xpos[ge] + pinch.s.tip_len * (d_tmp.xmat[ge].reshape(3, 3) @ pinch.s.approach)
    # Place brick body center slightly below tip midpoint so rubber pads grip the full 9.6 mm brick walls
    brick_pos = np.array([tip_pos[0], tip_pos[1], tip_pos[2] + 0.001])
    poses[p.body] = (brick_pos, V1.quat_z(brick_world_yaw_rad))

    # Rewrite scene.xml with exact brick pose and start_deg (with slight finger squeeze)
    twin.pose.update(poses)
    xml = twin.scene_xml(f"scene_{spec.name}", bodies, poses)
    xml = re.sub(r'    <camera name="ext"[^\n]*\n', ext_cam, xml, count=1)
    numeric = (
        f'  <custom>\n'
        f'    <numeric name="start_deg" data="{" ".join(f"{v:.2f}" for v in start_deg.tolist())}" />\n'
        f'  </custom>\n</mujoco>'
    )
    xml = xml.replace("</mujoco>", numeric)
    (folder / "scene.xml").write_text(xml)

    # Settle for 0.5 s exactly like RebotB601Sim._reset_scene (with 10 N gripper force cap)
    m = twin_spec(folder / "scene.xml", gravcomp=True, base_flex=35.0).compile()
    fingers = [m.actuator("joint_left").id, m.actuator("joint_right").id]
    m.actuator_forcerange[fingers] = (-V.CAP_N, V.CAP_N)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    q0 = int(m.jnt_qposadr[m.joint("joint1").id])
    # Open fingers slightly to clear brick walls on frame 0, then ctrl=0 squeezes shut cleanly
    q_init = to_qpos(start_deg + ZERO_DEG)
    q_init[6:] = 0.010  # 20 mm opening around 15.8 mm brick
    d.qpos[q0 : q0 + 8] = q_init
    d.ctrl[:] = to_qpos(start_deg + ZERO_DEG)
    mujoco.mj_forward(m, d)
    for _ in range(int(0.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)

    bid = m.body(p.body).id
    z_after = float(d.xpos[bid][2])
    slip_mm = (brick_pos[2] - z_after) * 1e3

    renderer = mujoco.Renderer(m, 480, 640)
    renderer.update_scene(d, "ext")
    top_img = renderer.render().copy()
    renderer.update_scene(d, "wrist")
    wrist_img = renderer.render().copy()
    renderer.close()

    top_annotated = draw_target_overlay(top_img, m, d, spec)
    info = dict(
        z_after_mm=round(z_after * 1e3, 1),
        slip_mm=round(slip_mm, 1),
        task=p.subtasks()[2],
    )
    return top_annotated, wrist_img, info


def make_card(spec: HeldSpec, top_img: np.ndarray, wrist_img: np.ndarray, info: dict) -> np.ndarray:
    # Resize each camera to 480x360 and place side-by-side -> 960x360 + 74px header bar
    top_s = cv2.resize(top_img, (480, 360), interpolation=cv2.INTER_AREA)
    wrist_s = cv2.resize(wrist_img, (480, 360), interpolation=cv2.INTER_AREA)
    pair = np.hstack([top_s, wrist_s])
    bar_h = 74
    card = np.zeros((360 + bar_h, 960, 3), dtype=np.uint8)
    card[:bar_h] = (28, 30, 36)
    card[bar_h:] = pair

    # Text header
    line1 = f"#{spec.idx:02d}  {spec.name}   [{spec.direction_note}]"
    line2 = f"Task: {info['task']}"
    cv2.putText(card, line1, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 245), 2, cv2.LINE_AA)
    cv2.putText(card, line2, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 235, 255), 1, cv2.LINE_AA)
    # Camera corner tags
    cv2.putText(card, "top (+ target)", (10, bar_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(card, "wrist", (490, bar_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    # Thin border
    cv2.rectangle(card, (0, 0), (959, 360 + bar_h - 1), (80, 84, 96), 2)
    return card


def main() -> None:
    out_dir = HERE / "renders" / "held_proposal"
    out_dir.mkdir(parents=True, exist_ok=True)
    twin = V1.TwinText()
    ext_cam = B._closer_ext_camera_line()

    cards_by_group: dict[str, list[np.ndarray]] = {}
    top_tiles: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(dir=V1.SCENES, prefix="_tmp_held_preview_") as td:
        tmpdir = Path(td)
        for spec in SPECS:
            top_img, wrist_img, info = render_one(spec, twin, ext_cam, tmpdir)
            print(
                f"#{spec.idx:02d} {spec.name:28s}  z={info['z_after_mm']:5.1f}mm  slip={info['slip_mm']:+4.1f}mm  {info['task']}",
                flush=True,
            )
            card = make_card(spec, top_img, wrist_img, info)
            cards_by_group.setdefault(spec.group, []).append(card)

            # Compact top-only tile for 4x4 overview
            t = cv2.resize(top_img, (480, 360), interpolation=cv2.INTER_AREA)
            tile = np.zeros((360 + 56, 480, 3), dtype=np.uint8)
            tile[:56] = (28, 30, 36)
            tile[56:] = t
            cv2.putText(tile, f"#{spec.idx:02d} {spec.name}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 245), 1, cv2.LINE_AA)
            cv2.putText(tile, info["task"].replace("move ", ""), (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 235, 255), 1, cv2.LINE_AA)
            cv2.rectangle(tile, (0, 0), (479, 415), (80, 84, 96), 2)
            top_tiles.append(tile)

    # Save 4 group sheets (2x2 of top+wrist cards each)
    for g_idx, (g_title, cards) in enumerate(cards_by_group.items(), 1):
        row1 = np.hstack(cards[0:2])
        row2 = np.hstack(cards[2:4])
        body = np.vstack([row1, row2])
        hdr = np.zeros((52, body.shape[1], 3), dtype=np.uint8)
        hdr[:] = (18, 20, 26)
        cv2.putText(hdr, g_title, (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 225, 110), 2, cv2.LINE_AA)
        sheet = np.vstack([hdr, body])
        imageio.imwrite(out_dir / f"group{g_idx}.png", sheet)

    # Save full 4x4 top-view overview
    rows = [np.hstack(top_tiles[i : i + 4]) for i in range(0, 16, 4)]
    overview = np.vstack(rows)
    imageio.imwrite(out_dir / "overview_16.png", overview)
    print(f"Saved renders to {out_dir}")


if __name__ == "__main__":
    main()
