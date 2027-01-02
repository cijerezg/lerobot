"""Build and verify the 12 reference 2026-12-30 6-marker LEGO benchmark environments (tasks.py tiers ``lego_marker_t1..t3``),
plus render ``outputs/analysis/lego_marker_sim_comparison.png`` comparing real vs simulated ``top`` and ``wrist`` views.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/lego/build_lego_marker_layouts.py

Writes ``scenes/<layout>_p1/{scene.xml,objects.json}`` inside ``lerobot/src/lerobot/robots/rebot_b601_sim/scenes/``,
overview sheet ``renders/marker_layouts.png``, scripted solution videos ``renders/marker_solutions/<layout>_p1.mp4``,
and real-vs-sim visual calibration check ``outputs/analysis/lego_marker_sim_comparison.png``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import av
import cv2
import imageio
import mujoco
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WS = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "small_objects"))
sys.path.insert(0, str(HERE))
import build_lego_layouts as B  # noqa: E402
import lego_objects as LO  # noqa: E402
import verify_small_objects as V  # noqa: E402

from lerobot.annotation.rebot.validate_window_labels import (  # noqa: E402
    FORBIDDEN_BOILERPLATE_RE,
    FORBIDDEN_COMPASS_RE,
    PICK_VERB_RE,
    PICK_WHERE_RE,
    PLACE_VERB_RE,
    PUSH_IN_RE,
    PUSH_OFF_RE,
    _check_piece_dims,
    _validate_target_body,
)
from lerobot.robots.rebot_b601_sim.lego_task import LegoMarkerPlacement, LegoPushOffSpec  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import scene_path, to_qpos, twin_spec  # noqa: E402
from lerobot.robots.rebot_b601_sim.rewards import StepReward  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import LEGO_MARKER_LAYOUTS, task_for  # noqa: E402

V1 = B.V1

# Calibrated 2026-12-30/31 3D board pose in robot base coordinates (fitted from 15 real push-in / release FK spans across
# lego6, lego7, and round1; median FK residual = 5.2 mm):
MARKER_BOARD_POSE: tuple[float, float, float] = (0.4109, 0.0141, 93.05)

# Calibrated 2026-12-31 far-edge gooseneck top (`ext`) webcam (0.57 px RMS across all 16 marker studs + 3D arm alignment):
MARKER_EXT_CAMERA_POS = (0.53303, 0.05045, 0.19076)
MARKER_EXT_CAMERA_QUAT = (0.702009, 0.146034, 0.218253, 0.661984)
MARKER_EXT_CAMERA_FOVY = 60.730

# Warm wood-grain tabletop tint matching the 2026-12-30/31 tabletop appearance:
WARM_TABLE_RGBA = "0.93 0.80 0.64 1"


def marker_ext_camera_line() -> str:
    p_str = " ".join(f"{x:.5f}" for x in MARKER_EXT_CAMERA_POS)
    q_str = " ".join(f"{x:.6f}" for x in MARKER_EXT_CAMERA_QUAT)
    return f'    <camera name="ext" pos="{p_str}" quat="{q_str}" fovy="{MARKER_EXT_CAMERA_FOVY:.3f}" />\n'


def apply_marker_visuals(xml: str) -> str:
    xml = re.sub(r'    <camera name="ext"[^\n]*\n', marker_ext_camera_line(), xml, count=1)
    xml = re.sub(
        r'(<material name="table_top" texture="table_top_tex"[^/]*?)(/>)',
        rf'\1 rgba="{WARM_TABLE_RGBA}" \2',
        xml,
        count=1,
    )
    return xml


def board_local_to_world(
    board_pose: tuple[float, float, float],
    lx: float,
    ly: float,
    z: float,
) -> np.ndarray:
    bx, by, byaw_deg = board_pose
    yaw = np.radians(byaw_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([bx + cy * lx - sy * ly, by + sy * lx + cy * ly, z], dtype=float)


def marker_centers_world(board_pose: tuple[float, float, float] = MARKER_BOARD_POSE) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for mname, _, rc_cells in LO.MARKER_SPECS_RC:
        pts = [
            board_local_to_world(board_pose, *LO.board_stud_xy(*LO.rc_to_stud(r, c)), 0.0)
            for r, c in rc_cells
        ]
        out[mname] = np.mean(pts, axis=0)[:2]
    return out


def validate_marker_subtasks(layout: str, subtasks: tuple[str, ...]) -> None:
    """Validate every eval_subtasks string against validate_window_labels.py's 2026-12-30 rubric regexes."""
    assert subtasks[-1] == "return home", f"{layout}: final subtask must be 'return home'"
    non_home = subtasks[:-1]
    if len(non_home) == 1 and PUSH_OFF_RE.match(non_home[0]):
        sub = non_home[0]
        assert not FORBIDDEN_COMPASS_RE.search(sub), f"{layout}[0] forbidden compass word in {sub!r}"
        assert not FORBIDDEN_BOILERPLATE_RE.search(sub), f"{layout}[0] forbidden boilerplate in {sub!r}"
        pm = PUSH_OFF_RE.match(sub)
        assert pm is not None
        errs = _check_piece_dims(pm.group("piece"), f"{layout}[0]")
        assert not errs, errs
        return
    assert len(non_home) % 3 == 0, f"{layout}: expected 3 subtasks per piece (pick, place, push in), got {len(non_home)}"
    for idx, sub in enumerate(non_home):
        assert not FORBIDDEN_COMPASS_RE.search(sub), f"{layout}[{idx}] forbidden compass word in {sub!r}"
        assert not FORBIDDEN_BOILERPLATE_RE.search(sub), f"{layout}[{idx}] forbidden boilerplate in {sub!r}"
        phase = idx % 3
        if phase == 0:
            pm = PICK_VERB_RE.match(sub)
            assert pm and pm.group("verb") == "pick", f"{layout}[{idx}] invalid pick syntax: {sub!r}"
            errs = _check_piece_dims(pm.group("piece"), f"{layout}[{idx}]")
            assert not errs, errs
            assert PICK_WHERE_RE.match(pm.group("where")), f"{layout}[{idx}] invalid pick location: {sub!r}"
        elif phase == 1:
            pm = PLACE_VERB_RE.match(sub)
            assert pm and pm.group("verb") == "place", f"{layout}[{idx}] invalid place syntax: {sub!r}"
            errs = _check_piece_dims(pm.group("piece"), f"{layout}[{idx}]")
            errs += _validate_target_body(pm.group("target"), pm.group("piece"), f"{layout}[{idx}]")
            assert not errs, errs
        else:
            pm = PUSH_IN_RE.match(sub)
            assert pm, f"{layout}[{idx}] invalid push in syntax: {sub!r}"
            errs = _check_piece_dims(pm.group("piece"), f"{layout}[{idx}]")
            assert not errs, errs


# 12 Reference Benchmark Scenes under the 2026-12-30 Marker Rubric:
# - `table`: body -> (x, y, yaw_deg) on table z=0
# - `pre_seated`: list of (body, (r1, r2), (c1, c2), layer) pre-placed onto lego_board at t=0
MARKER_LAYOUTS_SPEC: dict[str, dict] = {
    # --- Tier 1: Single-piece pick -> bare-board marker placement -> push in (6 scenes) ---
    "lego_marker_t1_r1_tan_2x4": dict(
        note="Tier 1 (Round 1 piece 1): tan 2x4 by brown marker -> 3 down from black marker (r=3..6, c=7..8)",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_tan_2x4=(0.340, -0.056, 4.0),
            lego_dist_white_2x6=(0.438, 0.122, 6.0),
            lego_dist_grey_2x4=(0.346, 0.118, -10.0),
            lego_dist_brown_2x2=(0.390, 0.134, 12.0),
        ),
    ),
    "lego_marker_t1_r1_white_2x6": dict(
        note="Tier 1 (Round 1 piece 2): white 2x6 by orange marker -> 1 down and 1 right from orange marker (r=1..6, c=1..2)",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_white_2x6=(0.434, 0.120, 6.0),
            lego_dist_grey_2x4=(0.346, 0.118, -10.0),
            lego_dist_brown_2x4=(0.336, -0.088, 8.0),
        ),
    ),
    "lego_marker_t1_r2_brown_2x4": dict(
        note="Tier 1 (Round 2 piece 1): brown 2x4 by tan marker -> 3 down and 1 left from white marker (r=3..6, c=13..14)",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_brown_2x4=(0.336, 0.014, 3.0),
            lego_dist_grey_2x2=(0.350, -0.092, 8.0),
            lego_dist_brown_2x2=(0.432, 0.120, 4.0),
        ),
    ),
    "lego_marker_t1_r2_grey_2x2": dict(
        note="Tier 1 (Round 2 piece 2): grey 2x2 by brown marker -> 4 down and 2 right from orange marker (r=4..5, c=2..3)",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_grey_2x2=(0.352, -0.088, 6.0),
            lego_dist_brown_2x4=(0.332, 0.118, -8.0),
            lego_dist_tan_2x4=(0.440, -0.100, 12.0),
        ),
    ),
    "lego_marker_t1_r1_grey_2x4": dict(
        note="Tier 1 (Round 1 piece 3): grey 2x4 by yellow marker -> 3 down and 2 left from white marker (r=3..6, c=12..13)",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_grey_2x4=(0.356, 0.116, -6.0),
            lego_dist_white_2x2=(0.438, 0.122, 10.0),
            lego_dist_tan_2x4=(0.344, -0.086, 8.0),
        ),
    ),
    "lego_marker_t1_l7_brown_2x2": dict(
        note="Tier 1 (lego7): brown 2x2 by yellow marker -> 4 down and 2 right from black marker (r=4..5, c=9..10)",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_brown_2x2=(0.362, 0.118, 8.0),
            lego_dist_green_2x4=(0.348, -0.092, 10.0),
            lego_dist_white_2x6=(0.438, 0.128, 4.0),
        ),
    ),
    # --- Tier 2: Pre-placed support brick on board + single-piece pick -> stack -> push in (4 scenes) ---
    "lego_marker_t2_r2_stack_2x2": dict(
        note="Tier 2 (Round 2 piece 3): brown 2x2 by orange marker -> on grey 2x2 (pre-seated at 4d 2r orange, r=4..5, c=2..3)",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_grey_2x2", (4, 5), (2, 3), 1),
        ],
        table=dict(
            lego_brown_2x2=(0.432, 0.116, 4.0),
            lego_dist_brown_2x4=(0.346, -0.092, 8.0),
            lego_dist_yellow_2x2=(0.340, 0.122, -12.0),
        ),
    ),
    "lego_marker_t2_r1_stack_2x4": dict(
        note="Tier 2 (Round 1 1-to-1 2x4 stack): brown 2x4 by yellow marker -> on tan 2x4 (pre-seated at 3d black, r=3..6, c=7..8)",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_tan_2x4", (3, 6), (7, 8), 1),
        ],
        table=dict(
            lego_brown_2x4=(0.348, 0.120, -6.0),
            lego_dist_white_2x6=(0.436, 0.124, 5.0),
            lego_dist_grey_2x2=(0.350, -0.092, 10.0),
        ),
    ),
    "lego_marker_t2_r1_mid_2x2_on_2x4": dict(
        note="Tier 2 (Round 1 partial stack): white 2x2 by yellow marker -> in the middle of grey 2x4 (pre-seated at 3d 2l white)",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_grey_2x4", (3, 6), (12, 13), 1),
        ],
        table=dict(
            lego_white_2x2=(0.354, 0.114, 5.0),
            lego_dist_yellow_2x2=(0.312, 0.112, -10.0),
            lego_dist_brown_2x4=(0.346, -0.094, 8.0),
        ),
    ),
    "lego_marker_t2_top_2x2_on_2x4": dict(
        note="Tier 2 (partial stack on top end): brown 2x2 by tan marker -> on the top of tan 2x4 (pre-seated at 2d 1r orange)",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_tan_2x4", (2, 5), (1, 2), 1),
        ],
        table=dict(
            lego_brown_2x2=(0.338, 0.014, 3.0),
            lego_dist_grey_2x4=(0.352, -0.094, 8.0),
            lego_dist_green_2x2=(0.350, 0.122, -8.0),
        ),
    ),
    "lego_marker_t2_bot_2x2_on_green_2x4": dict(
        note="Tier 2 (partial stack on bottom end): yellow 2x2 by yellow marker -> on the bottom of green 2x4 (pre-seated at 2d 2l black)",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_green_2x4", (2, 5), (5, 6), 1),
        ],
        table=dict(
            lego_yellow_2x2=(0.356, 0.118, 6.0),
            lego_dist_brown_2x4=(0.346, -0.092, 10.0),
            lego_dist_white_2x2=(0.436, 0.122, -8.0),
        ),
    ),
    "lego_marker_t2_mid_2x2_on_white_2x6": dict(
        note="Tier 2 (partial stack in middle of 2x6, lego7): green 2x2 by brown marker -> in the middle of white 2x6 (pre-seated at 1d 3l black)",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_white_2x6", (1, 6), (4, 5), 1),
        ],
        table=dict(
            lego_green_2x2=(0.352, -0.088, 6.0),
            lego_dist_tan_2x4=(0.344, 0.120, -8.0),
            lego_dist_yellow_2x2=(0.436, 0.120, 10.0),
        ),
    ),
    "lego_marker_t2_disambig_left_grey_2x4": dict(
        note="Tier 2 (left/right duplicate disambiguation, Round 2): white 2x2 by brown marker -> in the middle of left grey 2x4 (2d 1r black vs 3d 1l white)",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_grey_2x4", (2, 5), (8, 9), 1),
            ("lego_base_grey_2x4_2", (3, 6), (13, 14), 1),
        ],
        table=dict(
            lego_white_2x2=(0.352, -0.088, 6.0),
            lego_dist_brown_2x2=(0.434, 0.118, 8.0),
            lego_dist_green_2x4=(0.346, 0.122, -10.0),
        ),
    ),
    "lego_marker_t2_push_off_brown_2x4": dict(
        note="Tier 2 (Round 1 push off board clearing): pre-seated tan 2x4 at 3d black + loose upside-down brown 2x4 on board -> push brown 2x4 off the green board",
        board=MARKER_BOARD_POSE,
        pre_seated=[
            ("lego_base_tan_2x4", (3, 6), (7, 8), 1),
        ],
        # Loose tipped brown 2x4 resting on its side on the green board right of tan 2x4 (r_center=4.6, c_center=11.2)
        board_loose=[
            ("lego_brown_2x4", 4.6, 11.2, "side"),
        ],
        table=dict(
            lego_dist_white_2x6=(0.436, 0.122, 6.0),
            lego_dist_yellow_2x2=(0.348, 0.120, -8.0),
        ),
    ),
    # --- Tier 3: Multi-piece full episodes (2 scenes) ---
    "lego_marker_t3_round2_build": dict(
        note="Tier 3 (Round 2 3-piece build): brown 2x4 -> grey 2x2 -> brown 2x2 on grey 2x2 -> return home",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_brown_2x4=(0.336, 0.014, 3.0),
            lego_grey_2x2=(0.352, -0.088, 6.0),
            lego_brown_2x2=(0.432, 0.116, 4.0),
            lego_dist_tan_2x4=(0.440, -0.104, 10.0),
            lego_dist_yellow_2x2=(0.340, 0.126, -12.0),
            lego_dist_green_2x4=(0.300, -0.118, 15.0),
        ),
    ),
    "lego_marker_t3_round1_build": dict(
        note="Tier 3 (Round 1 3-piece build): tan 2x4 -> white 2x6 -> grey 2x4 -> return home",
        board=MARKER_BOARD_POSE,
        pre_seated=[],
        table=dict(
            lego_tan_2x4=(0.340, -0.058, 4.0),
            lego_white_2x6=(0.434, 0.120, 6.0),
            lego_grey_2x4=(0.354, 0.118, -6.0),
            lego_dist_white_2x2=(0.308, 0.110, 12.0),
            lego_dist_yellow_2x2=(0.308, 0.150, -8.0),
            lego_dist_brown_2x4=(0.304, -0.116, 14.0),
            lego_dist_green_2x2=(0.442, -0.102, 5.0),
        ),
    ),
}


def _marker_target_boxes(placements: tuple[LegoMarkerPlacement, ...]) -> list[tuple[str, float, float, float]]:
    boxes = []
    for p in placements:
        parsed = LO.parse_piece_name(p.body)
        assert parsed is not None
        _, _, shape = parsed
        assert LO.piece_label(p.body) == p.piece, f"{p.body}: {LO.piece_label(p.body)!r} != {p.piece!r}"
        sx, sy, ez, syaw_deg = LO.span_slot(*p.span, shape, layer=p.layer, marker_board=True)
        sx2, sy2, ez2, syaw_rad, _ = p.slot_geometry()
        assert np.allclose([sx, sy, ez, np.radians(syaw_deg)], [sx2, sy2, ez2, syaw_rad], atol=1e-6)
        boxes.append((f"{p.body}_target", sx, sy, ez))
    return boxes


def _check_closest_marker(
    layout: str,
    placements: tuple[LegoMarkerPlacement, ...],
    table_poses: dict[str, tuple[float, float, float]],
    board_pose: tuple[float, float, float],
) -> None:
    m_xy = marker_centers_world(board_pose)
    for p in placements:
        m = re.match(r"^by the (orange|black|white|yellow|tan|brown) marker$", p.pick_where)
        if not m:
            continue
        expected = m.group(1)
        px, py, _ = table_poses[p.body]
        b_xy = np.array([px, py])
        dists = {k: float(np.linalg.norm(b_xy - xy)) for k, xy in m_xy.items()}
        closest = min(dists, key=dists.__getitem__)
        assert closest == expected, (
            f"{layout} ({p.body}): pick_where says 'by the {expected} marker' (d={dists[expected]*100:.1f} cm), "
            f"but closest marker is {closest!r} (d={dists[closest]*100:.1f} cm); all={dists}"
        )


def _initial_max_penetration_mm(scene_xml_path: Path) -> float:
    m = twin_spec(scene_xml_path, gravcomp=True, base_flex=500.0).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    max_pen_m = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist < 0:
            max_pen_m = max(max_pen_m, -float(c.dist))
    return max_pen_m * 1e3


def render_real_vs_sim_comparison() -> Path:
    """Render side-by-side Real vs Sim comparison across f=0 (parked), f=956 (pick tan 2x4), and f=1577 (push in tan 2x4)."""
    out_path = WS / "outputs/analysis/lego_marker_sim_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    r1_root = WS / "outputs/train/2026-12-31/22-25-26_rebot-flux3-lego-20261231/inference_dataset"
    if not r1_root.exists():
        print(f"Skipping real-vs-sim comparison (missing {r1_root})")
        return out_path

    dfs = [pd.read_parquet(f) for f in sorted((r1_root / "data").rglob("*.parquet"))]
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["episode_index"] == 0].sort_values("frame_index").reset_index(drop=True)
    states = np.stack(df["observation.state"].to_numpy())

    frames_wanted = [0, 956, 1577]
    real_imgs: dict[str, dict[int, np.ndarray]] = {"top": {}, "wrist": {}}
    for cam in ("top", "wrist"):
        mp4 = r1_root / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        with av.open(str(mp4)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx in frames_wanted:
                    real_imgs[cam][idx] = frame.to_ndarray(format="rgb24")
                    if len(real_imgs[cam]) == len(frames_wanted):
                        break

    # Build a faithful Round-1 ep00 visual comparison scene on the calibrated 6-marker board
    # Note: in top camera, +X is down (closer to top camera) and -X is up (closer to robot); +Y is right and -Y is left.
    twin = V1.TwinText()
    comp_table = dict(
        lego_tan_2x4=(0.358, -0.092, 65.0),
        lego_white_2x6=(0.436, 0.118, 6.0),
        lego_dist_white_2x6=(0.352, -0.010, 86.0),
        lego_brown_2x2=(0.382, 0.106, 4.0),
        lego_dist_brown_2x2=(0.430, -0.088, 12.0),
        lego_grey_2x4=(0.342, 0.094, 72.0),
        lego_dist_grey_2x4=(0.388, -0.132, 16.0),
        lego_white_2x2=(0.326, 0.056, 25.0),
        lego_yellow_2x2=(0.300, 0.044, 22.0),
        lego_brown_2x4=(0.302, 0.108, -32.0),
        lego_dist_brown_2x4=(0.278, -0.004, 74.0),
        lego_green_2x4=(0.312, -0.086, 92.0),
        lego_grey_2x2=(0.310, -0.036, 4.0),
    )
    bodies = ["lego_board"] + list(comp_table)
    for b in bodies:
        twin.bodies[b] = LO.body_xml(b, marker_board=True)

    bx, by, byaw = MARKER_BOARD_POSE
    poses = {"lego_board": (np.array([bx, by, 0.0005]), V1.quat_z(np.radians(byaw)))}
    for b, (px, py, pyaw) in comp_table.items():
        poses[b] = (np.array([px, py, 0.0005 + LO.rest_z(b)]), V1.quat_z(np.radians(pyaw)))
    twin.pose.update(poses)

    tmp_folder = V1.SCENES / "_check_lego_marker_comp"
    tmp_folder.mkdir(parents=True, exist_ok=True)
    xml = apply_marker_visuals(twin.scene_xml("scene_check_marker_comp", bodies, poses))
    xml_path = tmp_folder / "scene.xml"
    xml_path.write_text(xml)

    zero_deg = np.array([0.0, -3.43, 0.0, 0.0, 0.0, 0.0, 0.0])
    spec = twin_spec(xml_path, gravcomp=True, base_flex=500.0)
    m = spec.compile()
    d = mujoco.MjData(m)
    q0 = int(m.jnt_qposadr[m.joint("joint1").id])
    tan_qadr = int(m.jnt_qposadr[m.body("lego_tan_2x4").jntadr[0]])

    # Seated pose of tan 2x4 at 3 down from black marker (r=3..6, c=7..8) for frame 1577
    sx_t, sy_t, ez_t, syaw_t = LO.span_slot(*LO.rc_span_to_board_span(3, 6, 7, 8), "2x4", layer=1, marker_board=True)
    tan_seated_pos = board_local_to_world(MARKER_BOARD_POSE, sx_t, sy_t, 0.0005 + ez_t)
    tan_seated_quat = V1.quat_z(np.radians(byaw + syaw_t))

    ren = mujoco.Renderer(m, 480, 640)
    rows_vis = []
    captions = [
        (0, "f=0 (Parked: 6-marker 8x16 board & warm wood desk)"),
        (956, "f=956 (pick tan 2x4 by the brown marker)"),
        (1577, "f=1577 (push in tan 2x4 at 3 down from black marker)"),
    ]
    for f_idx, title in captions:
        mujoco.mj_resetData(m, d)
        if f_idx == 956:
            # At f=956 the jaws have just clamped tan 2x4 by the brown marker (~(0.331, -0.036))
            d.qpos[tan_qadr : tan_qadr + 3] = np.array([0.333, -0.040, 0.0005 + LO.rest_z("lego_tan_2x4")])
            d.qpos[tan_qadr + 3 : tan_qadr + 7] = V1.quat_z(np.radians(3.0))
        elif f_idx == 1577:
            d.qpos[tan_qadr : tan_qadr + 3] = tan_seated_pos
            d.qpos[tan_qadr + 3 : tan_qadr + 7] = tan_seated_quat
        d.qpos[q0 : q0 + 8] = to_qpos(states[f_idx][:7] + zero_deg)
        mujoco.mj_forward(m, d)
        ren.update_scene(d, "ext")
        sim_top = ren.render().copy()
        ren.update_scene(d, "wrist")
        sim_wrist = ren.render().copy()

        real_top = real_imgs["top"][f_idx].copy()
        real_wrist = real_imgs["wrist"][f_idx].copy()

        def badge(im: np.ndarray, txt: str, col: tuple[int, int, int]) -> np.ndarray:
            out = im.copy()
            cv2.rectangle(out, (0, 0), (640, 32), (18, 22, 28), -1)
            cv2.putText(out, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 1, cv2.LINE_AA)
            return out

        row_im = np.hstack([
            badge(real_top, f"REAL top | {title}", (255, 220, 120)),
            badge(sim_top, f"SIM top | {title}", (120, 255, 180)),
            badge(real_wrist, f"REAL wrist | f={f_idx}", (255, 220, 120)),
            badge(sim_wrist, f"SIM wrist | f={f_idx}", (120, 255, 180)),
        ])
        rows_vis.append(row_im)

    ren.close()
    for p in tmp_folder.iterdir():
        p.unlink()
    tmp_folder.rmdir()

    full_sheet = np.vstack(rows_vis)
    cv2.imwrite(str(out_path), cv2.cvtColor(full_sheet, cv2.COLOR_RGB2BGR))
    print(f"Saved real-vs-sim comparison sheet -> {out_path}")
    return out_path


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def run_push_off_move(
    folder: Path,
    all_bodies: list[str],
    push_spec: LegoPushOffSpec,
    poll=None,
    video: Path | None = None,
    robot=None,
) -> tuple[list[dict], dict]:
    """Scripted verification for ``push <piece> off the green board``: lower jaws behind (+X) the loose brick and sweep -X off board."""
    scene = V1.Scene(folder / "scene.xml", all_bodies, robot)
    m, d = scene.m, scene.d
    pinch = V.Pinch(folder, all_bodies)
    fingers = [m.actuator("joint_left").id, m.actuator("joint_right").id]
    m.actuator_forcerange[fingers] = (-V.CAP_N, V.CAP_N)
    renderer = mujoco.Renderer(m, 480, 640) if video is not None else None
    writer = imageio.get_writer(video, fps=V1.FPS) if video is not None else None
    ge = m.body("gripper_end").id

    for _ in range(int(0.5 / B.VT.DT)):
        mujoco.mj_step(m, d)

    tick = poll(m, d) if poll is not None else None
    sr = StepReward(m, d, V1.FPS)

    def go(q, grip_deg: float, seconds: float):
        start = d.ctrl.copy()
        goal = np.concatenate([q, [grip_deg / B.VT.GRIPPER_DEG_OPEN * B.VT.SLIDE_OPEN] * 2])
        n = int(seconds / B.VT.DT)
        for i in range(n):
            d.ctrl[:] = start + (goal - start) * min(1.0, (i + 1) / (0.8 * n))
            mujoco.mj_step(m, d)
            if i % V1.SUBSTEPS == 0:
                if tick is not None:
                    tick()
                sr.step()
            if writer is not None and i % V1.SUBSTEPS == 0:
                shots = []
                for cam in ("ext", "wrist"):
                    renderer.update_scene(d, cam)
                    shots.append(renderer.render().copy())
                writer.append_data(np.hstack(shots))

    bias = np.zeros(3)

    def reach(xy, z: float, closing, grip_deg: float, seconds: float):
        q = pinch(np.asarray(xy) + bias[:2], z + bias[2], closing)
        assert q is not None, f"IK failed at xy={xy}, z={z}"
        go(q, grip_deg, seconds)

    def fix(xy, z: float, closing, grip_deg: float):
        bias[:] += np.array([*xy, z]) - d.xpos[ge] - scene.tip_len * (d.xmat[ge].reshape(3, 3) @ scene.approach)
        reach(xy, z, closing, grip_deg, 0.45)

    bid = m.body(push_spec.body).id
    board_id = m.body("lego_board").id
    Rb = d.xmat[board_id].reshape(3, 3)
    # Sweep along board +Y_local (which points toward robot -X, off the bottom r=7 edge of the green board in wrist)
    sweep_dir = Rb[:, 1][:2].copy()
    sweep_dir /= np.linalg.norm(sweep_dir)
    across_dir = Rb[:, 0][:2].copy()
    closing = np.array([across_dir[0], across_dir[1], 0.0])

    xy0 = d.xpos[bid][:2].copy()
    behind_xy = xy0 - 0.026 * sweep_dir
    off_xy = xy0 + 0.078 * sweep_dir
    sweep_z = float(d.xpos[board_id][2]) + LO.BOARD_H + 0.0020

    pinch.last = None
    bias[:] = 0.0
    reach(behind_xy, B.CARRY_Z, closing, V.CLOSE_DEG, 1.2)
    fix(behind_xy, B.CARRY_Z, closing, V.CLOSE_DEG)
    reach(behind_xy, sweep_z, closing, V.CLOSE_DEG, 0.6)
    for alpha in (0.35, 0.70, 1.0):
        wp = behind_xy + alpha * (off_xy - behind_xy)
        reach(wp, sweep_z, closing, V.CLOSE_DEG, 0.35)
    reach(off_xy, B.CARRY_Z, closing, V.CLOSE_DEG, 0.55)
    reach(off_xy, B.CARRY_Z, closing, V.CLOSE_DEG, 0.55)

    if renderer is not None:
        renderer.close()
    if writer is not None:
        writer.close()

    rel_end = Rb.T @ (d.xpos[bid] - d.xpos[board_id])
    row = dict(
        body=push_spec.body,
        piece=push_spec.piece,
        mode="push_off",
        end_world_xy=d.xpos[bid][:2].round(4).tolist(),
        end_board_rel_mm=(rel_end * 1e3).round(2).tolist(),
        seat_z_mm=0.0,
        grid_err_mm=0.0,
    )
    return [row], sr.episode_summary()


def main() -> None:
    names = [n[:-3] if n.endswith("_p1") else n for n in sys.argv[1:]] or list(LEGO_MARKER_LAYOUTS)
    twin = V1.TwinText()
    out = HERE / "renders"
    (out / "marker_solutions").mkdir(parents=True, exist_ok=True)
    tiles = []
    ok_all = True

    for base_name in names:
        spec = MARKER_LAYOUTS_SPEC[base_name]
        scene_name = f"{base_name}_p1"
        task = task_for(scene_name)
        validate_marker_subtasks(base_name, task.eval_subtasks)
        placements: tuple[LegoMarkerPlacement, ...] = getattr(task.scorer, "PLACEMENTS", ())
        push_spec: LegoPushOffSpec | None = getattr(task.scorer, "PUSH_OFF_SPEC", None)
        board_pose = spec["board"]
        table_poses: dict[str, tuple[float, float, float]] = spec["table"]
        pre_seated: list[tuple[str, tuple[int, int], tuple[int, int], int]] = spec["pre_seated"]
        board_loose: list[tuple[str, float, float, object]] = spec.get("board_loose", [])

        if push_spec is not None:
            assert [bl[0] for bl in board_loose] == [push_spec.body]
            # Off-board table landing zone along near r=7 edge (+Y_local in [+0.048, +0.176] m -> >= 16.1 mm past board edge onto table)
            markers = [(f"{push_spec.body}_target", 0.0, 0.112, 0.006, 0.095, 0.064, 0.015)]
            n_expected_targets = 1
        else:
            _check_closest_marker(base_name, placements, table_poses, board_pose)
            target_bodies_in_table = [b for b in table_poses if LO.is_target(b)]
            assert [p.body for p in placements] == target_bodies_in_table, (
                f"{base_name}: target bodies {target_bodies_in_table} must match task placements {[p.body for p in placements]}"
            )
            markers = _marker_target_boxes(placements)
            n_expected_targets = len(placements)

        bodies = ["lego_board"] + [ps[0] for ps in pre_seated] + [bl[0] for bl in board_loose] + list(table_poses)
        for b in bodies:
            twin.bodies[b] = LO.body_xml(b, target_markers=markers if b == "lego_board" else (), marker_board=True)

        bx, by, byaw = board_pose
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "lego_board": (np.array([bx, by, 0.0005]), V1.quat_z(np.radians(byaw))),
        }
        for sup_body, (r1, r2), (c1, c2), sup_layer in pre_seated:
            parsed = LO.parse_piece_name(sup_body)
            assert parsed is not None
            _, _, sup_shape = parsed
            b_span = LO.rc_span_to_board_span(r1, r2, c1, c2)
            sx, sy, ez, syaw_deg = LO.span_slot(*b_span, sup_shape, layer=sup_layer, marker_board=True)
            wpos = board_local_to_world(board_pose, sx, sy, 0.0005 + ez)
            poses[sup_body] = (wpos, V1.quat_z(np.radians(byaw + syaw_deg)))

        for loose_body, r_center, c_center, orient in board_loose:
            lx = (7.5 - c_center) * LO.PITCH
            ly = (r_center - 3.5) * LO.PITCH
            if orient == "side":
                # Lying on its 9.6 mm side wall (COL_HOLLOW rests smoothly on top of spherical board stud domes at BOARD_H + 1.90 mm)
                ez_loose = LO.BOARD_H + 0.00195 + 0.0079
                qz = V1.quat_z(np.radians(byaw + 98.0))
                q_pose = _quat_mul(qz, np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]))
            elif orient:
                ez_loose = LO.BOARD_H + LO.rest_z(loose_body) + 0.0001
                qz = V1.quat_z(np.radians(byaw + 90.0))
                q_pose = _quat_mul(qz, np.array([0.0, 1.0, 0.0, 0.0]))
            else:
                ez_loose = LO.BOARD_H + LO.rest_z(loose_body) + 0.0020
                q_pose = V1.quat_z(np.radians(byaw + 112.0))
            wpos = board_local_to_world(board_pose, lx, ly, 0.0005 + ez_loose)
            poses[loose_body] = (wpos, q_pose)

        for b, (px, py, pyaw) in table_poses.items():
            poses[b] = (np.array([px, py, 0.0005 + LO.rest_z(b)]), V1.quat_z(np.radians(pyaw)))

        twin.pose.update(poses)
        folder = V1.SCENES / scene_name
        folder.mkdir(parents=True, exist_ok=True)
        xml = apply_marker_visuals(twin.scene_xml(f"scene_{scene_name}", bodies, poses))
        (folder / "scene.xml").write_text(xml)

        max_pen_mm = _initial_max_penetration_mm(folder / "scene.xml")
        settle = V1.settle(folder, bodies)
        poll, made = B.scorer_poll(scene_name)
        if push_spec is not None:
            rows, rl_summary = run_push_off_move(
                folder,
                bodies,
                push_spec,
                poll=poll,
                video=out / "marker_solutions" / f"{scene_name}.mp4",
                robot=dict(base_flex=dict(task.robot)["base_flex"]),
            )
        else:
            rows, rl_summary = B.run_lego_moves(
                folder,
                bodies,
                placements,
                poll=poll,
                video=out / "marker_solutions" / f"{scene_name}.mp4",
                robot=dict(base_flex=dict(task.robot)["base_flex"]),
            )
        scorer = made["scorer"]
        visited_cursors = {0} | {int(e["cursor"]) for e in scorer.events}
        expected_cursors = set(range(len(task.eval_subtasks)))
        if push_spec is not None:
            raw_po = scorer.extra().get("raw") or {}
            seated_ok = bool(raw_po.get("cleared")) and bool(raw_po.get("supports_ok")) and float(raw_po.get("board_clearance_mm", 0.0)) >= 1.0
        else:
            seated_ok = all(abs(r["seat_z_mm"]) < 0.8 and r["grid_err_mm"] < 2.0 for r in rows)
        cursor_ok = (
            scorer.cursor == len(task.eval_subtasks) - 1
            and task.eval_subtasks[scorer.cursor] == "return home"
            and visited_cursors == expected_cursors
        )
        rl_ok = (
            bool(rl_summary.get("success"))
            and rl_summary.get("placed") == n_expected_targets
            and rl_summary.get("n_objects") == n_expected_targets
        )
        ok = (
            max_pen_mm < 0.5
            and settle["max_moved_mm"] < 1.0
            and scorer.reward == 1.0
            and seated_ok
            and cursor_ok
            and rl_ok
        )
        ok_all &= ok

        meta = dict(
            layout=scene_name,
            tier=task.tier,
            task=task.task,
            eval_subtasks=list(task.eval_subtasks),
            note=spec["note"],
            generator="scripts/sim_builders/lego/build_lego_marker_layouts.py",
            board=dict(xy=[bx, by], yaw_deg=byaw),
            pre_seated=[
                dict(body=sb, rows=list(rs), cols=list(cs), layer=ly)
                for sb, rs, cs, ly in pre_seated
            ],
            board_loose=[
                dict(body=lb, r_center=rc, c_center=cc, upside_down=inv)
                for lb, rc, cc, inv in board_loose
            ],
            objects={b: dict(xy=poses[b][0][:2].round(4).tolist(), z=round(float(poses[b][0][2]), 4)) for b in bodies},
            placements=[
                dict(
                    body=p.body,
                    piece=p.piece,
                    rows=list(p.rows),
                    cols=list(p.cols),
                    span=list(p.span),
                    layer=p.layer,
                    pick_where=p.pick_where,
                    place_target=p.place_target,
                    on_top_of=p.on_top_of,
                    support_body=p.support_body,
                )
                for p in placements
            ],
            checks=dict(
                max_initial_penetration_mm=round(max_pen_mm, 3),
                settle=settle,
                scripted_moves=rows,
                visited_cursors=sorted(visited_cursors),
                scorer=dict(reward=scorer.reward, cursor=scorer.cursor, events=scorer.events, **scorer.extra()),
                rl=rl_summary,
            ),
        )
        (folder / "objects.json").write_text(json.dumps(meta, indent=1, default=float) + "\n")
        print(
            f"{scene_name:36s}: {'ok' if ok else 'FAILED'}  pen={max_pen_mm:.2f}mm  settle={settle['max_moved_mm']:.2f}mm  "
            f"seat_z={[r['seat_z_mm'] for r in rows]}mm  grid_err={[r['grid_err_mm'] for r in rows]}mm  "
            f"cursors={sorted(visited_cursors)}  reward={scorer.reward}  rl_ret={rl_summary.get('ret')}  rl_ok={rl_ok}",
            flush=True,
        )
        tiles += [(f"{base_name.replace('lego_marker_', '')} ({cam})", img) for cam, img in V1.render(folder).items()]

    if len(names) == len(LEGO_MARKER_LAYOUTS):
        V1.sheet(tiles, out / "marker_layouts.png", cols=4, size=(640, 480))
    render_real_vs_sim_comparison()
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
