"""Capture 8 horizontal-board (``yaw = +90 deg``, yellow ``(0, 0)`` L-corner at top-right) held-brick scenes.

Matches the real horizontal board convention in ``lego2``, ``lego3``, ``lego4``, ``rebot_val``, and late ``lego1``:
- Horizontal 16x8 green board centred at ``(0.39, 0.00)`` with ``yaw = +90 deg``:
  - Yellow ``(0, 0)`` L-corner sits at **top-right** in the Top Camera (``+Y`` robot left, near ``+X``).
  - Stud ``x in 0..15`` runs right-to-left across the Top Camera (``+Y -> -Y``).
  - Stud ``y in 0..7`` runs top-to-bottom in the Top Camera (near ``+X -> far +X``).
- Each captured scene pairs two symmetric/contrasting target placements (``Target A`` and ``Target B``) on the
  **exact same visual observation** so side-by-side ``Q(s, c_A, a_slot)`` vs ``Q(s, c_B, a_slot)`` heatmaps
  (including a 2-stud off-board halo around all 4 edges) isolate target-coordinate grounding directly.

Usage:
    MUJOCO_GL=egl uv run python -m lerobot.rl.flowdpg.lego_hold_probe.horiz_captures
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import tempfile

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

from lerobot.rl.flowdpg.lego_hold_probe.capture import (
    ARRAY_KEYS,
    CAMERAS,
    _body_occupied_studs,
    all_same_orientation_spans,
    board_local_to_world,
    board_top_z,
    camera_params,
    project,
    stud_world_xy_table,
)
from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig
from lerobot.robots.rebot_b601_sim.lego_task import BOARD_NX, BOARD_NY, LegoPlacement
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import (
    GRIPPER_DEG_OPEN,
    GRIPPER_SLIDE_OPEN,
    RebotB601Sim,
    from_qpos,
    to_qpos,
    twin_spec,
)

HORIZ_CAPTURE_DIR = Path("outputs/analysis/critic_lego_hold/captures_horiz_v1")
HOLD_Z = 0.054
PRE_HOLD_DX_M = -0.045  # Start 4.5 cm closer to robot (straight back along -X, zero Y bias) at t = -2.0 s
PRE_HOLD_Z_M = 0.020    # Start low near table at t = -2.0 s, lifting + advancing smoothly to HOLD_Z at t = 0.0 s
REAL_CARRY_SEED_RAD = np.deg2rad([0.0, -112.7, -86.6, 55.3, 7.6, 0.0])
ZERO_OFFSET_DEG = [0.0, -3.43, 0.0, 0.0, 0.0, 0.0, 0.0]


@dataclass(frozen=True)
class PreSeatedBrick:
    body: str
    span: tuple[int, int, int, int]
    layer: int = 1


@dataclass(frozen=True)
class HorizHoldScenario:
    layout: str
    title: str
    board_xy_yaw: tuple[float, float, float]
    hold_xy: tuple[float, float]
    hold_brick_yaw_board_deg: float
    target_a: LegoPlacement
    target_b: LegoPlacement
    pre_seated: tuple[PreSeatedBrick, ...] = ()
    hold_z: float = HOLD_Z
    pre_dx_m: float = PRE_HOLD_DX_M
    pre_z_m: float = PRE_HOLD_Z_M
    arch_dome_z_m: float = 0.0
    use_fardesk_gooseneck_cam: bool = False


def fardesk_gooseneck_ext_camera_line(
    x: float = 0.560,
    y: float = 0.0,
    z: float = 0.325,
    tilt_deg: float = 30.5,
    fovy: float = 60.730,
) -> str:
    """Far-desk gooseneck top camera matching real lego3/lego4/val perspective under the wrist drum."""
    tilt = np.radians(tilt_deg)
    c45, s45 = np.cos(np.pi / 4), np.sin(np.pi / 4)
    ct, st = np.cos(tilt / 2), np.sin(tilt / 2)
    q = (c45 * ct, c45 * st, s45 * st, s45 * ct)
    q_str = " ".join(f"{v:.6f}" for v in q)
    return f'    <camera name="ext" pos="{x:.5f} {y:.5f} {z:.5f}" quat="{q_str}" fovy="{fovy:.3f}" />\n'


HORIZ_SCENARIOS: tuple[HorizHoldScenario, ...] = (
    HorizHoldScenario(
        layout="horiz_2x2_far_lr",
        title="2x2 Center Hold: Far-Left vs Far-Right",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, 0.00),
        hold_brick_yaw_board_deg=0.0,
        target_a=LegoPlacement("lego_white_2x2", "white 2x2", (13, 5, 14, 6), grasp_side=None),
        target_b=LegoPlacement("lego_white_2x2", "white 2x2", (2, 5, 3, 6), grasp_side=None),
    ),
    HorizHoldScenario(
        layout="horiz_2x2_diag_nr_fl",
        title="2x2 Diagonal: Near-Right (0,0) vs Far-Left",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, 0.00),
        hold_brick_yaw_board_deg=0.0,
        target_a=LegoPlacement("lego_grey_2x2", "grey 2x2", (2, 1, 3, 2), grasp_side=None),
        target_b=LegoPlacement("lego_grey_2x2", "grey 2x2", (13, 6, 14, 7), grasp_side=None),
    ),
    HorizHoldScenario(
        layout="horiz_2x4_long_lr",
        title="2x4 Horizontal: Left vs Right",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, 0.00),
        hold_brick_yaw_board_deg=0.0,
        target_a=LegoPlacement("lego_brown_2x4", "brown 2x4", (11, 3, 14, 4), grasp_side="long"),
        target_b=LegoPlacement("lego_brown_2x4", "brown 2x4", (2, 3, 5, 4), grasp_side="long"),
    ),
    HorizHoldScenario(
        layout="horiz_2x6_near_far",
        title="2x6 Horizontal: Near Row vs Far Row",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, 0.00),
        hold_brick_yaw_board_deg=0.0,
        target_a=LegoPlacement("lego_white_2x6", "white 2x6", (5, 1, 10, 2), grasp_side="long"),
        target_b=LegoPlacement("lego_white_2x6", "white 2x6", (5, 6, 10, 7), grasp_side="long"),
    ),
    HorizHoldScenario(
        layout="horiz_2x4_rot_lr",
        title="2x4 Wrist-Rotated 90°: Left vs Right",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, 0.00),
        hold_brick_yaw_board_deg=90.0,
        target_a=LegoPlacement("lego_tan_2x4", "tan 2x4", (12, 2, 13, 5), grasp_side="long"),
        target_b=LegoPlacement("lego_tan_2x4", "tan 2x4", (3, 2, 4, 5), grasp_side="long"),
    ),
    HorizHoldScenario(
        layout="horiz_offleft_2x2",
        title="2x2 Off-Center Left Start: Stay Left vs Cross Right",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, -0.045),
        hold_brick_yaw_board_deg=0.0,
        target_a=LegoPlacement("lego_light_blue_2x2", "light blue 2x2", (13, 3, 14, 4), grasp_side=None),
        target_b=LegoPlacement("lego_light_blue_2x2", "light blue 2x2", (2, 3, 3, 4), grasp_side=None),
    ),
    HorizHoldScenario(
        layout="horiz_stack_color_2x2",
        title="2nd-Layer Stack (Color Base): Right White vs Left Brown",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, 0.00),
        hold_brick_yaw_board_deg=0.0,
        target_a=LegoPlacement(
            "lego_light_blue_2x2", "light blue 2x2", (2, 3, 3, 4), layer=2, on_top_of="white 2x2", grasp_side=None
        ),
        target_b=LegoPlacement(
            "lego_light_blue_2x2", "light blue 2x2", (12, 3, 13, 4), layer=2, on_top_of="brown 2x2", grasp_side=None
        ),
        pre_seated=(
            PreSeatedBrick("lego_white_2x2", (2, 3, 3, 4), layer=1),
            PreSeatedBrick("lego_brown_2x2", (12, 3, 13, 4), layer=1),
        ),
    ),
    HorizHoldScenario(
        layout="horiz_stack_same_2x4",
        title="2nd-Layer Stack (Same Base Text): Right vs Left White 2x6",
        board_xy_yaw=(0.39, 0.00, 90.0),
        hold_xy=(0.275, 0.00),
        hold_brick_yaw_board_deg=0.0,
        target_a=LegoPlacement(
            "lego_green_2x4", "green 2x4", (2, 3, 5, 4), layer=2, on_top_of="white 2x6", grasp_side="long"
        ),
        target_b=LegoPlacement(
            "lego_green_2x4", "green 2x4", (10, 3, 13, 4), layer=2, on_top_of="white 2x6", grasp_side="long"
        ),
        pre_seated=(
            PreSeatedBrick("lego_white_2x6", (1, 3, 6, 4), layer=1),
            PreSeatedBrick("lego_white_2x6_2", (9, 3, 14, 4), layer=1),
        ),
    ),
)

HORIZ_HOLD_LAYOUTS: tuple[str, ...] = tuple(s.layout for s in HORIZ_SCENARIOS)


def _load_sim_builders():
    repo_root = Path(__file__).resolve().parents[5]
    lego_builders = repo_root / "scripts" / "sim_builders" / "lego"
    small_builders = repo_root / "scripts" / "sim_builders" / "small_objects"
    for p in (str(small_builders), str(lego_builders)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import build_lego_layouts as B  # type: ignore[import-not-found]
    import lego_objects as LO  # type: ignore[import-not-found]
    import render_held_proposal as P  # type: ignore[import-not-found]
    import verify_small_objects as V  # type: ignore[import-not-found]

    return B, LO, P, V


def capture_horiz_scenario(
    spec: HorizHoldScenario,
    *,
    history_ticks: int = 61,
    off_board_margin: int = 2,
) -> dict:
    """Build temporary MuJoCo scene for ``spec``, settle & record ``history_ticks`` observations + metadata."""
    B, LO, P, V = _load_sim_builders()
    V1 = B.V1
    twin = V1.TwinText()
    ext_cam = fardesk_gooseneck_ext_camera_line() if spec.use_fardesk_gooseneck_cam else B._closer_ext_camera_line()
    zero = np.asarray(ZERO_OFFSET_DEG, dtype=np.float64)

    p_a = spec.target_a
    p_b = spec.target_b
    bodies = ["lego_board", p_a.body] + [ps.body for ps in spec.pre_seated]
    for b in bodies:
        twin.bodies[b] = LO.body_xml(b, target_markers=())

    bx, by, byaw = spec.board_xy_yaw
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "lego_board": (np.array([bx, by, 0.0005]), V1.quat_z(np.radians(byaw))),
    }
    for ps in spec.pre_seated:
        _, _, shape = LO.parse_piece_name(ps.body)
        sx, sy, ez, syaw_deg = LO.span_slot(*ps.span, shape, layer=ps.layer)
        wpos = P.board_local_to_world(spec.board_xy_yaw, sx, sy, 0.0005 + ez)
        poses[ps.body] = (wpos, V1.quat_z(np.radians(byaw + syaw_deg)))

    hold_xy = np.asarray(spec.hold_xy, dtype=np.float64)
    hold_z = float(spec.hold_z)
    pre_z_m = float(spec.pre_z_m)
    arch_dome_z_m = float(spec.arch_dome_z_m)
    pre_xy = np.array([max(0.220, float(hold_xy[0]) + float(spec.pre_dx_m)), float(hold_xy[1])], dtype=np.float64)
    brick_world_yaw_rad = float(np.radians(byaw + spec.hold_brick_yaw_board_deg))
    poses[p_a.body] = (np.array([pre_xy[0], pre_xy[1], pre_z_m]), V1.quat_z(brick_world_yaw_rad))

    # Open fingers wide enough on tick 0 to clear the pinched face width before clamping
    _, _, shape_a = LO.parse_piece_name(p_a.body)
    nx_s, ny_s, _, _, _ = LO.SHAPES[shape_a]
    pinched_studs = nx_s if (not p_a.is_square and p_a.grasp_side == "short") else ny_s
    open_clear_slide = min(0.030, 0.5 * pinched_studs * 0.008 + 0.003)
    open_clear_deg = open_clear_slide / GRIPPER_SLIDE_OPEN * GRIPPER_DEG_OPEN

    with tempfile.TemporaryDirectory(dir=V1.SCENES, prefix=f"_tmp_{spec.layout}_") as td:
        folder = Path(td)
        scene_xml_path = folder / "scene.xml"
        twin.pose.update(poses)
        xml = twin.scene_xml(f"scene_{spec.layout}", bodies, poses)
        xml = re.sub(r'    <camera name="ext"[^\n]*\n', ext_cam, xml, count=1)
        scene_xml_path.write_text(xml)

        pinch = V.Pinch(folder, bodies)
        # Square 2x2 bricks and short-side grasps close along brick X (jaw horizontal along board -> wrist_roll ~ 0 deg,
        # upright wrist camera matching real teleop!); long-side grasps on rectangular bricks close across brick Y.
        axis_offset = 0.0 if (p_a.is_square or p_a.grasp_side == "short") else (np.pi / 2.0)
        q_start, best_closing, best_dist = None, None, 1.0e9
        for sign in (1.0, -1.0):
            ang = brick_world_yaw_rad + axis_offset
            closing = sign * np.array([np.cos(ang), np.sin(ang), 0.0])
            seed_q = REAL_CARRY_SEED_RAD.copy()
            seed_q[0] = np.arctan2(pre_xy[1], pre_xy[0])
            pinch.last = seed_q
            q_try = pinch(pre_xy, pre_z_m, closing)
            if q_try is not None:
                # Include wrist_roll (idx 5) in distance so upright wrist_roll ~ 0 deg beats upside-down +-180 deg!
                dist = float(np.linalg.norm(q_try[:6] - seed_q[:6]))
                if dist < best_dist:
                    best_dist = dist
                    q_start = q_try
                    best_closing = closing
        if q_start is None or best_closing is None:
            raise RuntimeError(f"{spec.layout}: failed to solve pre-hold pickup IK at pre_xy={pre_xy}")

        # Build smooth 2.0 s (history_ticks) non-committal lift + forward bring-up trajectory:
        # progresses smoothly from (pre_xy, PRE_HOLD_Z_M) at t=-2.0s to (hold_xy, HOLD_Z) at t=0.0s with non-zero
        # arrival glide velocity (0.35*tau + 0.65*smoothstep(tau)) so the arm never stalls before t=0!
        n_steps = max(int(history_ticks) - 1, 1)
        traj_cmds_deg: list[np.ndarray] = []
        pinch.last = q_start.copy()
        for step_k in range(int(history_ticks)):
            tau = float(step_k) / float(n_steps)
            prog = 0.30 * tau + 0.70 * (3.0 * tau * tau - 2.0 * tau * tau * tau)
            xy_k = pre_xy + prog * (hold_xy - pre_xy)
            z_dome = arch_dome_z_m * float(np.sin(np.pi * (tau ** 0.85))) if arch_dome_z_m > 0.0 else 0.0
            z_k = pre_z_m + prog * (hold_z - pre_z_m) + z_dome
            q_k = pinch(xy_k, z_k, best_closing)
            if q_k is None:
                raise RuntimeError(f"{spec.layout}: bring-up IK failed at step {step_k} xy={xy_k} z={z_k:.3f}")
            pinch.last = q_k.copy()
            cmd_k = from_qpos(np.concatenate([q_k, [0.0, 0.0]])) - zero
            cmd_k[6] = 0.0
            traj_cmds_deg.append(cmd_k)

        m_tmp = twin_spec(scene_xml_path, gravcomp=True, base_flex=500.0).compile()
        d_tmp = mujoco.MjData(m_tmp)
        q0 = int(m_tmp.jnt_qposadr[m_tmp.joint("joint1").id])
        start_deg = traj_cmds_deg[0].copy()
        start_qpos_deg = start_deg.copy()
        start_qpos_deg[6] = open_clear_deg

        d_tmp.qpos[q0 : q0 + 8] = to_qpos(start_deg + zero)
        mujoco.mj_forward(m_tmp, d_tmp)
        ge = m_tmp.body("gripper_end").id
        tip_pos = d_tmp.xpos[ge] + pinch.s.tip_len * (d_tmp.xmat[ge].reshape(3, 3) @ pinch.s.approach)
        brick_pos0 = np.array([tip_pos[0], tip_pos[1], tip_pos[2] + 0.001])
        poses[p_a.body] = (brick_pos0, V1.quat_z(brick_world_yaw_rad))

        twin.pose.update(poses)
        xml = twin.scene_xml(f"scene_{spec.layout}", bodies, poses)
        xml = re.sub(r'    <camera name="ext"[^\n]*\n', ext_cam, xml, count=1)
        numeric = (
            f"  <custom>\n"
            f'    <numeric name="start_deg" data="{" ".join(f"{v:.2f}" for v in start_deg.tolist())}" />\n'
            f'    <numeric name="start_qpos_deg" data="{" ".join(f"{v:.2f}" for v in start_qpos_deg.tolist())}" />\n'
            f"  </custom>\n</mujoco>"
        )
        xml = xml.replace("</mujoco>", numeric)
        scene_xml_path.write_text(xml)

        robot = RebotB601Sim(
            RebotB601SimRobotConfig(
                scene=str(scene_xml_path),
                id=f"rebot_sim_{spec.layout}",
                fps=30,
                substeps=17,
                gravcomp=True,
                pos_vel_velocity=[50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 180.0],
                gripper_force_cap=10.0,
                joint_zero_offset_deg=list(ZERO_OFFSET_DEG),
                base_flex=500.0,
                auto_subtasks=False,
                inference_delay_steps=13,
                cameras={
                    "wrist": MujocoCameraConfig(camera="wrist", use_depth=True, height=480, width=640, fps=30),
                    "top": MujocoCameraConfig(camera="ext", height=480, width=640, fps=30),
                },
            )
        )
        robot.connect()
        try:
            m, d = robot.model, robot.data
            names = robot.motor_names
            brick_id = m.body(p_a.body).id
            board_id = m.body("lego_board").id
            pads = [m.geom("gripper_left_pad").id, m.geom("gripper_right_pad").id]

            rec = {k: [] for k in ARRAY_KEYS}
            for t in range(history_ticks):
                obs = robot.get_observation()
                rec["top"].append(obs["top"].copy())
                rec["wrist"].append(obs["wrist"].copy())
                rec["wrist_depth"].append(obs["wrist.depth"].copy())
                for key in ("pos", "vel", "torque"):
                    rec[key].append([obs[f"{n}.{key}"] for n in names])
                rec["brick_pos"].append(d.xpos[brick_id].copy())
                rec["tcp_pos"].append(0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]]))
                if t < history_ticks - 1:
                    cmd_next = traj_cmds_deg[t + 1]
                    robot.send_action({f"{n}.pos": float(v) for n, v in zip(names, cmd_next, strict=True)})
            hold_deg = traj_cmds_deg[-1].copy()

            arrays = {k: np.asarray(v) for k, v in rec.items()}
            arrays["top"] = arrays["top"].astype(np.uint8)
            arrays["wrist"] = arrays["wrist"].astype(np.uint8)
            arrays["wrist_depth"] = arrays["wrist_depth"].astype(np.uint16)
            for k in ("pos", "vel", "torque", "brick_pos", "tcp_pos"):
                arrays[k] = arrays[k].astype(np.float32)

            bpos, bmat = d.xpos[board_id].copy(), d.xmat[board_id].reshape(3, 3).copy()
            brick_pos, brick_quat = d.xpos[brick_id].copy(), d.xquat[brick_id].copy()
            tcp = 0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]])
            sx_a, sy_a, sz_a, syaw_a, speriod_a = p_a.slot_geometry()
            sx_b, sy_b, sz_b, _, _ = p_b.slot_geometry()
            target_a_world = board_local_to_world(bpos, bmat, [sx_a, sy_a, sz_a])
            target_b_world = board_local_to_world(bpos, bmat, [sx_b, sy_b, sz_b])
            rel = bmat.T @ (brick_pos - bpos)
            rel_r = bmat.T @ d.xmat[brick_id].reshape(3, 3)
            brick_yaw = float(np.arctan2(rel_r[1, 0], rel_r[0, 0]))
            others = [b_i for b_i in range(m.nbody) if m.body(b_i).name.startswith("lego_") and b_i not in (brick_id, board_id)]
            occupied = {m.body(b_i).name: _body_occupied_studs(m, d, b_i, board_id) for b_i in others}
            cams = {k: camera_params(m, d, robot.config.cameras[k].camera, 480, 640) for k in CAMERAS}
            bz = arrays["brick_pos"][:, 2]
            if float(brick_pos[2]) < 0.025:
                raise RuntimeError(f"{spec.layout}: brick slipped/dropped during capture (z={brick_pos[2]:.4f})")

            r = lambda v: [round(float(x), 6) for x in np.ravel(v)]  # noqa: E731
            meta = dict(
                layout=spec.layout,
                title=spec.title,
                board_orientation="horizontal_top_right_origin_yaw_plus90",
                history_mode="non_committal_lift_advance_2s",
                off_board_margin=int(off_board_margin),
                motor_names=names,
                history_ticks=history_ticks,
                now_index=history_ticks - 1,
                fps=30,
                hold_action_deg=r(hold_deg),
                task="build on the green board",
                subtask=p_a.subtasks()[2],
                pair_subtask=p_b.subtasks()[2],
                placement=dict(
                    body=p_a.body,
                    piece=p_a.piece,
                    span=list(p_a.span),
                    layer=p_a.layer,
                    on_top_of=p_a.on_top_of,
                    grasp_side=p_a.grasp_side,
                    open_xy=p_a.open_xy,
                    location=p_a.location,
                ),
                pair_placement=dict(
                    body=p_b.body,
                    piece=p_b.piece,
                    span=list(p_b.span),
                    layer=p_b.layer,
                    on_top_of=p_b.on_top_of,
                    grasp_side=p_b.grasp_side,
                    open_xy=p_b.open_xy,
                    location=p_b.location,
                    world_center=r(target_b_world),
                ),
                board=dict(
                    pos=r(bpos),
                    xmat=r(bmat),
                    yaw_deg=float(byaw),
                    top_z=round(board_top_z(bpos, bmat), 6),
                    pitch_m=0.008,
                    nx=BOARD_NX,
                    ny=BOARD_NY,
                    stud_world_xy=np.round(stud_world_xy_table(bpos, bmat), 6).tolist(),
                ),
                brick=dict(
                    name=p_a.body,
                    pos=r(brick_pos),
                    quat_wxyz=r(brick_quat),
                    board_local=r(rel),
                    yaw_in_board_deg=round(float(np.degrees(brick_yaw)), 2),
                    z_drift_m=round(float(bz[-1] - bz[0]), 6),
                ),
                tcp=dict(
                    pos=r(tcp),
                    gripper_end=r(d.xpos[m.body("gripper_end").id]),
                    gripper_end_xmat=r(d.xmat[m.body("gripper_end").id]),
                ),
                brick_minus_tcp=r(brick_pos - tcp),
                target=dict(
                    world_center=r(target_a_world),
                    board_local=[round(sx_a, 6), round(sy_a, 6), round(sz_a, 6)],
                    yaw_deg=round(float(np.degrees(syaw_a)), 2),
                    yaw_period_deg=round(float(np.degrees(speriod_a)), 2),
                ),
                occupied_studs={k: sorted(map(list, v)) for k, v in occupied.items()},
                spans=all_same_orientation_spans(p_a, bpos, bmat, occupied, off_board_margin=off_board_margin),
                cameras=cams,
            )
            return dict(meta=meta, **arrays)
        finally:
            robot.disconnect()


def save_horiz_capture(capture: dict, out_dir: Path = HORIZ_CAPTURE_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    lay = capture["meta"]["layout"]
    npz_path = out_dir / f"{lay}.npz"
    np.savez_compressed(npz_path, **{k: capture[k] for k in ARRAY_KEYS})
    (out_dir / f"{lay}.json").write_text(json.dumps(capture["meta"], indent=1))

    # Also write quick visual verification PNG (Top | Wrist with Target A red & Target B cyan)
    top = capture["top"][-1].copy()
    wrist = capture["wrist"][-1].copy()
    cam_top = capture["meta"]["cameras"]["top"]
    pa = np.asarray(capture["meta"]["target"]["world_center"], dtype=np.float64)
    pb = np.asarray(capture["meta"]["pair_placement"]["world_center"], dtype=np.float64)
    for pt, col, lbl in ((pa, (239, 68, 68), "A"), (pb, (6, 182, 212), "B")):
        uv = project(cam_top, pt[None])[0]
        if np.all(np.isfinite(uv)):
            u_i, v_i = int(round(uv[0])), int(round(uv[1]))
            cv2.circle(top, (u_i, v_i), 10, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(top, (u_i, v_i), 10, col, 2, cv2.LINE_AA)
            cv2.putText(top, lbl, (u_i - 5, v_i + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)
    strip = np.hstack([top, wrist])
    cv2.imwrite(str(out_dir / f"{lay}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    return npz_path


def ensure_horiz_captures(out_dir: Path = HORIZ_CAPTURE_DIR, *, off_board_margin: int = 2) -> Path:
    """Ensure all 8 horizontal held-brick probe captures exist on disk."""
    if all((out_dir / f"{lay}.npz").is_file() and (out_dir / f"{lay}.json").is_file() for lay in HORIZ_HOLD_LAYOUTS):
        return out_dir
    for spec in HORIZ_SCENARIOS:
        cap = capture_horiz_scenario(spec, off_board_margin=off_board_margin)
        save_horiz_capture(cap, out_dir)
        print(
            f"[horiz_captures] {spec.layout:24s} | A={spec.target_a.subtasks()[2]!r} | B={spec.target_b.subtasks()[2]!r}",
            flush=True,
        )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture 8 horizontal-board lego_hold critic probe scenes.")
    ap.add_argument("--out", type=Path, default=HORIZ_CAPTURE_DIR)
    ap.add_argument("--off-board-margin", type=int, default=2)
    args = ap.parse_args()
    for spec in HORIZ_SCENARIOS:
        cap = capture_horiz_scenario(spec, off_board_margin=int(args.off_board_margin))
        save_horiz_capture(cap, args.out)
        print(f"Captured {spec.layout} -> {args.out / (spec.layout + '.npz')}", flush=True)


if __name__ == "__main__":
    main()
