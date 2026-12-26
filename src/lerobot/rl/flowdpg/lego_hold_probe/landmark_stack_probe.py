"""Visual-landmark 1-block & 2-block stacking Q-map probe with close carry pose & training-matched 2-phase IK.

Improvements matching real ``lego2``/``lego3``/``lego4``/``rebot_val`` ``move`` distributions:
1. **Closer carry decision pose (``hold_xy = (0.345, 0.00), z = 0.068 m``):**
   - Glides smoothly up and forward over 2.0 s from ``(0.300, 0.00, 0.024 m)`` with upright ``wrist_roll ~ 0 deg``
     so the **entire 16x8 horizontal green board and all pre-seated blocks are clearly visible inside BOTH the
     Top Camera and the Wrist Camera / D405 Wrist Depth field of view** (8-15 cm range).
2. **Training-matched 2-phase "arch-over-target, then descend-onto-studs" IK trajectory (``build_place_chunks``):**
   - Phase 1 (``0.0 -> 1.20 s``, steps ``0..35``): Smooth minimum-jerk ``(X, Y)`` transit to ``(X_slot, Y_slot)``
     with a clearance arc over board bricks, finishing ``1.8 cm`` directly over the target studs at ``t = 1.20 s``.
   - Phase 2 (``1.20 -> 2.00 s``, steps ``36..59``): Holds ``(X_slot, Y_slot)`` centered steady while descending
     vertically in ``Z`` right down onto the studs / seated brick roof (``2.5 mm`` pre-release seating clearance)
     with compliant pinch preload (``cur_grip + 18 deg`` toward closed).
3. **8 controlled 1-block & 2-block Target A vs Target B comparisons:**
   - 1-Block Left vs Right mirror (stack on block vs place on empty board)
   - 2-Block Left vs Right color swap (``Blue Left / Brown Right`` AND ``Brown Left / Blue Right`` twin!)
   - 2-Block Near vs Far (``White 2x6 Near`` vs ``Light Blue 2x4 Far``)
   - 2-Block Diagonal Corners (``Tan 2x2 Near-Right`` vs ``Green 2x2 Far-Left``)
   - 2-Block Identical Color/Shape (``Two White 2x4s`` Left vs Right — pure coordinate disambiguation)
   - 2-Block Stack vs Empty Board (``Blue 2x4`` & ``White 2x6`` on board: stack on Blue vs empty far board)

Usage:
    MUJOCO_GL=egl uv run python -m lerobot.rl.flowdpg.lego_hold_probe.landmark_stack_probe \
        outputs/runs/flowdpg-critic-lego-v2/checkpoints/002000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.policies.flux3.f3.video_vae import load_video_vae
from lerobot.rl.flowdpg.config import Flux3CriticConfig
from lerobot.rl.flowdpg.episodes import render_critic_caption
from lerobot.rl.flowdpg.ik_redirects import _get_thread_arm
from lerobot.rl.flowdpg.lego_hold_probe.candidates import (
    IK_POS_TOL_M,
    IK_ROT_TOL_DEG,
    LIMITS_DEG,
    MAX_ARM_SPEED_DEG_S,
    brick_targets_to_tcp_targets,
    build_chunks,
    fingertip_world,
    kinematics,
    min_jerk,
)
from lerobot.rl.flowdpg.lego_hold_probe.capture import (
    all_same_orientation_spans,
    board_local_to_world,
    load_capture,
    project,
)
from lerobot.rl.flowdpg.lego_hold_probe.horiz_captures import (
    HorizHoldScenario,
    PreSeatedBrick,
    capture_horiz_scenario,
    save_horiz_capture,
)
from lerobot.rl.flowdpg.lego_hold_probe.live_val import (
    _board_outline_world_xy,
    _draw_board_outline_top_cam,
    _sim_tip_world,
    _style_top_cam_qmap_axes,
)
from lerobot.rl.flowdpg.lego_hold_probe.obs import RawHistory, build_obs_inputs
from lerobot.rl.flowdpg.lego_hold_probe.run import PITCH
from lerobot.rl.flowdpg.lego_hold_probe.score import CriticProbe
from lerobot.rl.flowdpg.modeling_critic import Flux3TwinCritic
from lerobot.rl.flowdpg.trainer import CaptionContextCache, load_critic_checkpoint
from lerobot.robots.rebot_b601_sim.lego_task import BOARD_H, BOARD_NX, BOARD_NY, BRICK_H, LegoPlacement

LANDMARK_CAPTURE_DIR = Path("outputs/analysis/critic_lego_hold/captures_landmarks_v3")
LANDMARK_CAPTURE_VERSION = "over_board_2s_lift_arch_hover_fardesk_v3"
LANDMARK_OFF_BOARD_MARGIN = 4

# Board at real dataset distance (X = 0.405 m -> spans X in [0.373, 0.437]), with held brick at t = 0.0 s
# ALREADY hovering directly over the green board interior (X = 0.388, Y = 0.00, Z = 0.038 m: ~2.3 cm above studs!)
# after a realistic 2.0 s table-pickup -> lift-arch (Z ~ 5.6 cm) -> low over-board hover trajectory.
BOARD_XY_YAW = (0.405, 0.00, 90.0)
CLOSE_HOLD_XY = (0.388, 0.00)
CLOSE_HOLD_Z = 0.038
CLOSE_PRE_DX = -0.060
CLOSE_PRE_Z = 0.020
CLOSE_ARCH_DOME_Z = 0.024

# Short, trivial over-board 3-phase human-like placement parameters (shift -> descend -> seated dwell)
TRANSIT_STEPS = 24          # 0.80 s short lateral XY shift directly over target studs
DESCEND_STEPS = 20          # 0.67 s vertical descent onto target studs (steps 44..59 = 0.53 s seated dwell!)
CHUNK_STEPS = 60
OVER_TARGET_CLEAR_M = 0.014 # low 14 mm clearance directly above target studs/brick at end of XY shift
SEAT_APPROACH_CLEAR_M = 0.0020  # final pre-release vertical clearance above studs/brick during dwell
MID_ARCH_LIFT_M = 0.005     # 5 mm micro-arch during lateral shift so seated bricks are cleared cleanly
GRIP_PRELOAD_DELTA_DEG = 18.0  # firm compliant pinch preload relative to measured jaw angle

BRICK_OUTLINE_HEX: dict[str, str] = {
    "light_blue": "#38bdf8",
    "white": "#f8fafc",
    "brown": "#b45309",
    "grey": "#94a3b8",
    "tan": "#eab308",
    "green": "#4ade80",
}

def _lm_scenario(
    layout: str,
    title: str,
    target_a: LegoPlacement,
    target_b: LegoPlacement,
    pre_seated: tuple[PreSeatedBrick, ...],
) -> HorizHoldScenario:
    return HorizHoldScenario(
        layout=layout,
        title=title,
        board_xy_yaw=BOARD_XY_YAW,
        hold_xy=CLOSE_HOLD_XY,
        hold_brick_yaw_board_deg=0.0,
        target_a=target_a,
        target_b=target_b,
        pre_seated=pre_seated,
        hold_z=CLOSE_HOLD_Z,
        pre_dx_m=CLOSE_PRE_DX,
        pre_z_m=CLOSE_PRE_Z,
        arch_dome_z_m=CLOSE_ARCH_DOME_Z,
        use_fardesk_gooseneck_cam=True,
    )


LANDMARK_SCENARIOS: tuple[HorizHoldScenario, ...] = (
    # 1. 1-Block Left vs Empty Right
    _lm_scenario(
        layout="lm2_1pc_left_blue",
        title="1-Block (Blue 2x4 Left): Stack on Blue vs Empty Board (Right)",
        target_a=LegoPlacement(
            "lego_brown_2x2", "brown 2x2", (11, 3, 12, 4), layer=2, on_top_of="light blue 2x4", grasp_side=None
        ),
        target_b=LegoPlacement("lego_brown_2x2", "brown 2x2", (3, 3, 4, 4), layer=1, grasp_side=None),
        pre_seated=(PreSeatedBrick("lego_light_blue_2x4", (10, 3, 13, 4), layer=1),),
    ),
    # 2. 1-Block Right (Mirrored) vs Empty Left
    _lm_scenario(
        layout="lm2_1pc_right_blue",
        title="1-Block Mirrored (Blue 2x4 Right): Stack on Blue vs Empty Board (Left)",
        target_a=LegoPlacement(
            "lego_brown_2x2", "brown 2x2", (3, 3, 4, 4), layer=2, on_top_of="light blue 2x4", grasp_side=None
        ),
        target_b=LegoPlacement("lego_brown_2x2", "brown 2x2", (11, 3, 12, 4), layer=1, grasp_side=None),
        pre_seated=(PreSeatedBrick("lego_light_blue_2x4", (2, 3, 5, 4), layer=1),),
    ),
    # 3. 2-Blocks Left vs Right (Blue 2x4 Left, Brown 2x4 Right; upright 2x2 grasp!)
    _lm_scenario(
        layout="lm2_2pc_blueL_brownR",
        title="2-Blocks L/R (Blue 2x4 Left, Brown 2x4 Right): Stack Blue vs Stack Brown",
        target_a=LegoPlacement(
            "lego_white_2x2", "white 2x2", (11, 3, 12, 4), layer=2, on_top_of="light blue 2x4", grasp_side=None
        ),
        target_b=LegoPlacement(
            "lego_white_2x2", "white 2x2", (3, 3, 4, 4), layer=2, on_top_of="brown 2x4", grasp_side=None
        ),
        pre_seated=(
            PreSeatedBrick("lego_light_blue_2x4", (10, 3, 13, 4), layer=1),
            PreSeatedBrick("lego_brown_2x4", (2, 3, 5, 4), layer=1),
        ),
    ),
    # 4. 2-Blocks Swapped Colors L/R (Brown 2x4 Left, Blue 2x4 Right — exact swapped twin of #3!)
    _lm_scenario(
        layout="lm2_2pc_brownL_blueR",
        title="2-Blocks Swapped Colors (Brown 2x4 Left, Blue 2x4 Right): Stack Blue (R) vs Brown (L)",
        target_a=LegoPlacement(
            "lego_white_2x2", "white 2x2", (3, 3, 4, 4), layer=2, on_top_of="light blue 2x4", grasp_side=None
        ),
        target_b=LegoPlacement(
            "lego_white_2x2", "white 2x2", (11, 3, 12, 4), layer=2, on_top_of="brown 2x4", grasp_side=None
        ),
        pre_seated=(
            PreSeatedBrick("lego_brown_2x4", (10, 3, 13, 4), layer=1),
            PreSeatedBrick("lego_light_blue_2x4", (2, 3, 5, 4), layer=1),
        ),
    ),
    # 5. 2-Blocks Near vs Far (White 2x6 Near vs Light Blue 2x4 Far)
    _lm_scenario(
        layout="lm2_2pc_near_white_far_blue",
        title="2-Blocks Near/Far (White 2x6 Near, Blue 2x4 Far): Stack White vs Stack Blue",
        target_a=LegoPlacement(
            "lego_brown_2x2", "brown 2x2", (7, 1, 8, 2), layer=2, on_top_of="white 2x6", grasp_side=None
        ),
        target_b=LegoPlacement(
            "lego_brown_2x2", "brown 2x2", (7, 5, 8, 6), layer=2, on_top_of="light blue 2x4", grasp_side=None
        ),
        pre_seated=(
            PreSeatedBrick("lego_white_2x6", (5, 1, 10, 2), layer=1),
            PreSeatedBrick("lego_light_blue_2x4", (6, 5, 9, 6), layer=1),
        ),
    ),
    # 6. 2-Blocks Diagonal Corners (Tan 2x2 Near-Right vs Green 2x2 Far-Left)
    _lm_scenario(
        layout="lm2_2pc_diag_tan_green",
        title="2-Blocks Diagonal (Tan 2x2 Near-Right, Green 2x2 Far-Left): Stack Tan vs Stack Green",
        target_a=LegoPlacement(
            "lego_white_2x2", "white 2x2", (2, 1, 3, 2), layer=2, on_top_of="tan 2x2", grasp_side=None
        ),
        target_b=LegoPlacement(
            "lego_white_2x2", "white 2x2", (13, 5, 14, 6), layer=2, on_top_of="green 2x2", grasp_side=None
        ),
        pre_seated=(
            PreSeatedBrick("lego_tan_2x2", (2, 1, 3, 2), layer=1),
            PreSeatedBrick("lego_green_2x2", (13, 5, 14, 6), layer=1),
        ),
    ),
    # 7. 2-Blocks Identical Color/Shape (Two White 2x4s Left & Right — pure coordinate test)
    _lm_scenario(
        layout="lm2_2pc_same_white2x4_lr",
        title="2-Blocks Same Color (Two White 2x4s L & R): Left Coords vs Right Coords",
        target_a=LegoPlacement(
            "lego_light_blue_2x2", "light blue 2x2", (11, 3, 12, 4), layer=2, on_top_of="white 2x4", grasp_side=None
        ),
        target_b=LegoPlacement(
            "lego_light_blue_2x2", "light blue 2x2", (3, 3, 4, 4), layer=2, on_top_of="white 2x4", grasp_side=None
        ),
        pre_seated=(
            PreSeatedBrick("lego_white_2x4", (10, 3, 13, 4), layer=1),
            PreSeatedBrick("lego_white_2x4_2", (2, 3, 5, 4), layer=1),
        ),
    ),
    # 8. 2-Blocks on Board: Stack on Block A vs Put on Empty Far Board
    _lm_scenario(
        layout="lm2_2pc_stack_vs_empty",
        title="2-Blocks + Empty Board (Blue 2x4 L, White 2x6 R): Stack Blue vs Empty Far Center",
        target_a=LegoPlacement(
            "lego_brown_2x2", "brown 2x2", (12, 1, 13, 2), layer=2, on_top_of="light blue 2x4", grasp_side=None
        ),
        target_b=LegoPlacement("lego_brown_2x2", "brown 2x2", (7, 5, 8, 6), layer=1, grasp_side=None),
        pre_seated=(
            PreSeatedBrick("lego_light_blue_2x4", (11, 1, 14, 2), layer=1),
            PreSeatedBrick("lego_white_2x6", (2, 1, 7, 2), layer=1),
        ),
    ),
)


def build_humanlike_place_chunks(
    cur_deg: np.ndarray,
    tcp_seat_targets_xyz: np.ndarray,
    *,
    fps: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 60-step (2.0 s) 2-phase human-like placement chunks ``(chunks_N_60_7, reachable_N)``.

    * Phase 1 (``k = 0..35``, 1.20 s): Smooth min-jerk XY carry to ``(X_slot, Y_slot)`` with gentle clearance dome,
      arriving ``18 mm`` directly above ``tcp_seat_targets_xyz`` at ``k = 35``.
    * Phase 2 (``k = 36..59``, 0.80 s): Holds ``(X_slot, Y_slot)`` centered steady while descending vertically
      down to ``tcp_seat_targets_xyz + 2.5 mm`` (pre-release stud contact height), with compliant pinch preload.
    """
    k_kin = kinematics()
    cur = np.clip(np.asarray(cur_deg, dtype=np.float64), LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])
    tip0, _, _ = k_kin.fk(cur)
    targets = np.atleast_2d(np.asarray(tcp_seat_targets_xyz, dtype=np.float64))
    n = len(targets)

    grip_cmd = float(np.clip(cur[6] + GRIP_PRELOAD_DELTA_DEG, -270.0, 0.0))
    chunks = np.repeat(cur[None, None], n, axis=0).repeat(CHUNK_STEPS, axis=1).astype(np.float32)
    chunks[:, :, 6] = grip_cmd
    reachable = np.zeros(n, dtype=bool)

    tau_p1 = np.arange(1, TRANSIT_STEPS + 1, dtype=np.float64) / float(TRANSIT_STEPS)
    s_p1 = min_jerk(tau_p1)
    dome_p1 = 4.0 * tau_p1 * (1.0 - tau_p1)  # 0 -> 1 -> 0 smooth clearance arch

    tau_p2 = np.arange(1, DESCEND_STEPS + 1, dtype=np.float64) / float(DESCEND_STEPS)
    s_p2 = min_jerk(tau_p2)
    p2_end = TRANSIT_STEPS + DESCEND_STEPS

    for i, seat_xyz in enumerate(targets):
        z_over = float(seat_xyz[2]) + OVER_TARGET_CLEAR_M
        z_end = float(seat_xyz[2]) + SEAT_APPROACH_CLEAR_M
        arch_amp = max(MID_ARCH_LIFT_M, max(0.0, z_over - float(tip0[2])) * 0.35)

        # Build 60 3D waypoints: 0.80 s XY shift -> 0.67 s vertical descent -> 0.53 s seated dwell on studs
        wps = np.zeros((CHUNK_STEPS, 3), dtype=np.float64)
        wps[:TRANSIT_STEPS, 0] = tip0[0] + s_p1 * (seat_xyz[0] - tip0[0])
        wps[:TRANSIT_STEPS, 1] = tip0[1] + s_p1 * (seat_xyz[1] - tip0[1])
        wps[:TRANSIT_STEPS, 2] = tip0[2] + s_p1 * (z_over - tip0[2]) + arch_amp * dome_p1

        wps[TRANSIT_STEPS:p2_end, 0] = seat_xyz[0]
        wps[TRANSIT_STEPS:p2_end, 1] = seat_xyz[1]
        wps[TRANSIT_STEPS:p2_end, 2] = z_over + s_p2 * (z_end - z_over)

        wps[p2_end:, 0] = seat_xyz[0]
        wps[p2_end:, 1] = seat_xyz[1]
        wps[p2_end:, 2] = z_end

        # Solve sequential damped-least-squares IK along the 60 waypoints
        q = cur.copy()
        out_q = np.zeros((CHUNK_STEPS, 7), dtype=np.float64)
        max_pr, max_rr = 0.0, 0.0
        aborted = False
        for step_k in range(CHUNK_STEPS):
            q, pr, rr = k_kin.ik(q, wps[step_k], iters=35)
            max_pr = max(max_pr, pr)
            max_rr = max(max_rr, rr)
            if max_pr > 4.0 * IK_POS_TOL_M or max_rr > 4.0 * IK_ROT_TOL_DEG:
                aborted = True
                break
            out_q[step_k] = q
            out_q[step_k, 6] = grip_cmd

        if aborted or max_pr > IK_POS_TOL_M or max_rr > IK_ROT_TOL_DEG:
            reachable[i] = False
            continue

        # Enforce follower joint speed cap smoothly if an extreme off-board corner exceeds 45 deg/s
        max_step_deg = MAX_ARM_SPEED_DEG_S / float(fps)
        prev = cur[:6].copy()
        for step_k in range(CHUNK_STEPS):
            dq = np.clip(out_q[step_k, :6] - prev, -max_step_deg, max_step_deg)
            prev = np.clip(prev + dq, LIMITS_DEG[:6, 0], LIMITS_DEG[:6, 1])
            out_q[step_k, :6] = prev

        end_tip = k_kin.fk(out_q[-1])[0]
        if float(np.linalg.norm(end_tip - wps[-1])) > 0.006:
            reachable[i] = False
            continue

        chunks[i] = out_q.astype(np.float32)
        reachable[i] = True

    return chunks, reachable


def ensure_landmark_captures(out_dir: Path = LANDMARK_CAPTURE_DIR) -> Path:
    def _is_fresh(lay: str) -> bool:
        jp, np_p = out_dir / f"{lay}.json", out_dir / f"{lay}.npz"
        if not (jp.is_file() and np_p.is_file()):
            return False
        try:
            return json.loads(jp.read_text()).get("landmark_capture_version") == LANDMARK_CAPTURE_VERSION
        except Exception:
            return False

    if all(_is_fresh(s.layout) for s in LANDMARK_SCENARIOS):
        return out_dir

    for spec in LANDMARK_SCENARIOS:
        cap = capture_horiz_scenario(spec, off_board_margin=LANDMARK_OFF_BOARD_MARGIN)
        cap["meta"]["landmark_capture_version"] = LANDMARK_CAPTURE_VERSION
        save_horiz_capture(cap, out_dir)
        print(f"[landmark_captures_v3] Captured {spec.layout}", flush=True)
    return out_dir


def _brick_footprint_polygon_world_xy(
    board_pos: np.ndarray,
    board_xmat: np.ndarray,
    span: tuple[int, int, int, int],
) -> np.ndarray:
    x1, y1, x2, y2 = span
    lx_hi = ((BOARD_NX - 1) / 2.0 - (x1 - 0.5)) * PITCH
    lx_lo = ((BOARD_NX - 1) / 2.0 - (x2 + 0.5)) * PITCH
    ly_hi = ((BOARD_NY - 1) / 2.0 - (y1 - 0.5)) * PITCH
    ly_lo = ((BOARD_NY - 1) / 2.0 - (y2 + 0.5)) * PITCH
    corners_local = [
        [lx_hi, ly_hi, BOARD_H + BRICK_H],
        [lx_lo, ly_hi, BOARD_H + BRICK_H],
        [lx_lo, ly_lo, BOARD_H + BRICK_H],
        [lx_hi, ly_lo, BOARD_H + BRICK_H],
    ]
    return np.array([board_local_to_world(board_pos, board_xmat, c)[:2] for c in corners_local], dtype=np.float64)


def _color_for_body(body_name: str) -> str:
    for key, col in BRICK_OUTLINE_HEX.items():
        if key in body_name:
            return col
    return "#f43f5e"


def _side_by_side_top_wrist_thumb(cap: dict, tgt_a_world: np.ndarray, tgt_b_world: np.ndarray) -> np.ndarray:
    """Render 2x3 2.0s history filmstrip (Top row: Top cam at -2s, -1s, 0s; Bottom row: Wrist cam at -2s, -1s, 0s)."""
    n_f = len(cap["top"])
    ticks = [(0, "t=-2s"), (max(0, n_f // 2), "t=-1s"), (n_f - 1, "t=0 (now)")]
    top_cells, wrist_cells = [], []
    for tick_i, lbl in ticks:
        top = cap["top"][tick_i].copy()
        wrist = cap["wrist"][tick_i].copy()
        if tick_i == n_f - 1:
            for img, cam_key in ((top, "top"), (wrist, "wrist")):
                cam = cap["meta"].get("cameras", {}).get(cam_key)
                if cam is None:
                    continue
                for pt, col, tag in ((tgt_a_world, (239, 68, 68), "A"), (tgt_b_world, (6, 182, 212), "B")):
                    uv = project(cam, np.asarray(pt, dtype=np.float64)[None])[0]
                    if np.all(np.isfinite(uv)):
                        u_i, v_i = int(round(uv[0])), int(round(uv[1]))
                        if 0 <= u_i < img.shape[1] and 0 <= v_i < img.shape[0]:
                            cv2.circle(img, (u_i, v_i), 14, (15, 15, 15), 3, cv2.LINE_AA)
                            cv2.circle(img, (u_i, v_i), 14, col, 2, cv2.LINE_AA)
                            cv2.putText(img, tag, (u_i - 5, v_i + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
        c_top = cv2.resize(top, (160, 120), interpolation=cv2.INTER_AREA)
        c_wr = cv2.resize(wrist, (160, 120), interpolation=cv2.INTER_AREA)
        cv2.putText(c_top, f"Top {lbl}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(c_wr, f"Wrist {lbl}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 180), 1, cv2.LINE_AA)
        top_cells.append(c_top)
        wrist_cells.append(c_wr)
    vsep = np.full((120, 2, 3), 255, dtype=np.uint8)
    row_top = np.hstack([top_cells[0], vsep, top_cells[1], vsep, top_cells[2]])
    row_wr = np.hstack([wrist_cells[0], vsep, wrist_cells[1], vsep, wrist_cells[2]])
    hsep = np.full((2, row_top.shape[1], 3), 255, dtype=np.uint8)
    return np.vstack([row_top, hsep, row_wr])


def evaluate_landmark_stack_probe(
    critic: Flux3TwinCritic,
    caption_cache: CaptionContextCache,
    cfg: Flux3CriticConfig,
    device: str | torch.device = "cuda",
    *,
    out_png: Path,
    out_json: Path | None = None,
    off_board_margin: int = LANDMARK_OFF_BOARD_MARGIN,
) -> dict[str, Any]:
    """Run the 8-scene close-carry + 2-phase humanlike IK visual-landmark stacking Q-map probe."""
    cap_dir = ensure_landmark_captures()
    dev = torch.device(device)
    was_training = critic.training
    critic.eval()

    vae = load_video_vae(cfg.video_vae_id, device=dev, compile_model=False)
    prepared: list[dict[str, Any]] = []
    try:
        for spec in LANDMARK_SCENARIOS:
            cap = load_capture(cap_dir / spec.layout)
            meta = cap["meta"]
            cur = cap["pos"][-1].astype(np.float64)
            tcp0 = fingertip_world(cur)
            brick0 = np.asarray(meta["brick"]["pos"], dtype=np.float64)
            bpos = np.asarray(meta["board"]["pos"], dtype=np.float64)
            bxmat = np.asarray(meta["board"]["xmat"], dtype=np.float64)
            occ = {k: {tuple(rc) for rc in v} for k, v in (meta.get("occupied_studs") or {}).items()}

            base_pl = LegoPlacement(
                body=spec.target_a.body,
                piece=spec.target_a.piece,
                span=spec.target_a.span,
                layer=1,
                grasp_side=spec.target_a.grasp_side,
            )
            raw_spans = all_same_orientation_spans(base_pl, bpos, bxmat, occ, off_board_margin=off_board_margin)
            spans = [
                s
                for s in raw_spans
                if (not s["overlaps_corner"])
                or tuple(s["span"]) in (tuple(spec.target_a.span), tuple(spec.target_b.span))
            ]
            tgt_a_i = next(i for i, s in enumerate(spans) if tuple(s["span"]) == tuple(spec.target_a.span))
            tgt_b_i = next(i for i, s in enumerate(spans) if tuple(s["span"]) == tuple(spec.target_b.span))

            # Seated brick-center Z: layer 2 (+BRICK_H) when overlapping a pre-seated brick, else layer 1 on board slab
            brick_seat_goals = np.array([s["world_center"] for s in spans], dtype=np.float64)
            for idx_s, s in enumerate(spans):
                if s["occupied_by"]:
                    brick_seat_goals[idx_s, 2] += BRICK_H

            tcp_seat_goals = brick_targets_to_tcp_targets(brick_seat_goals, tcp0, brick0)
            slot_chunks, slot_ok = build_humanlike_place_chunks(cur, tcp_seat_goals, fps=float(cfg.fps))
            hold_grip = float(np.clip(cur[6] + GRIP_PRELOAD_DELTA_DEG, -270.0, 0.0))
            hold_chunk = build_chunks(cur, tcp0[None], mode="hold", gripper_cmd=hold_grip)

            hist = RawHistory(cap["top"], cap["wrist"], cap["wrist_depth"], cap["pos"], cap["torque"])
            obs_cpu = {k: v.detach().cpu() for k, v in build_obs_inputs(hist, cfg, vae, dev).items()}

            board_corners_xy, yellow_corner_xy = _board_outline_world_xy(bpos, bxmat)
            seated_polys = [
                (_brick_footprint_polygon_world_xy(bpos, bxmat, ps.span), _color_for_body(ps.body), ps.body)
                for ps in spec.pre_seated
            ]
            sub_a = spec.target_a.subtasks()[2]
            sub_b = spec.target_b.subtasks()[2]
            cap_a = render_critic_caption(meta["task"], sub_a)
            cap_b = render_critic_caption(meta["task"], sub_b)
            thumb = _side_by_side_top_wrist_thumb(cap, brick_seat_goals[tgt_a_i], brick_seat_goals[tgt_b_i])

            prepared.append(
                {
                    "spec": spec,
                    "obs_cpu": obs_cpu,
                    "thumb": thumb,
                    "board_corners_xy": board_corners_xy,
                    "yellow_corner_xy": yellow_corner_xy,
                    "seated_polys": seated_polys,
                    "cur": cur.astype(np.float32),
                    "tcp0": tcp0,
                    "brick0": brick0,
                    "spans": spans,
                    "tgt_a_i": tgt_a_i,
                    "tgt_b_i": tgt_b_i,
                    "sub_a": sub_a,
                    "sub_b": sub_b,
                    "cap_a": cap_a,
                    "cap_b": cap_b,
                    "slot_chunks": slot_chunks,
                    "slot_ok": slot_ok,
                    "slot_on_board": np.array([bool(s.get("on_board", True)) for s in spans], dtype=bool),
                    "goals_xy": brick_seat_goals[:, :2],
                    "hold_chunk": hold_chunk.astype(np.float32),
                }
            )
    finally:
        del vae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    caption_cache.warm_and_offload({p["cap_a"] for p in prepared} | {p["cap_b"] for p in prepared}, device=dev)
    probe = CriticProbe(critic, cfg, caption_cache, dev)
    arm = _get_thread_arm()

    rows_out: list[dict[str, Any]] = []
    errs_all: list[float] = []
    errs_onboard_only: list[float] = []
    off_board_flags: list[float] = []
    pair_in_list: list[float] = []

    try:
        for p in prepared:
            obs = {k: v.to(dev, non_blocking=True) for k, v in p["obs_cpu"].items()}
            om_a = probe.observe(obs, p["cap_a"])
            om_b = probe.observe(obs, p["cap_b"])
            qa_all, va = probe.q_values(om_a, p["slot_chunks"], p["cur"])
            qb_all, vb = probe.q_values(om_b, p["slot_chunks"], p["cur"])

            pr_a = probe.proposals(om_a, p["hold_chunk"], p["cur"], trust_mult=3.0, gated=False)
            pr_b = probe.proposals(om_b, p["hold_chunk"], p["cur"], trust_mult=3.0, gated=False)
            sh_a = (_sim_tip_world(arm, pr_a["proposed"][0, -1]) - p["tcp0"])[:2]
            sh_b = (_sim_tip_world(arm, pr_b["proposed"][0, -1]) - p["tcp0"])[:2]

            ok = p["slot_ok"]
            on_b = p["slot_on_board"]
            gv = p["goals_xy"][ok]
            on_b_ok = on_b[ok]
            qa = qa_all[ok]
            qb = qb_all[ok]

            ta_xy = np.asarray(p["spans"][p["tgt_a_i"]]["world_center"][:2], dtype=np.float64)
            tb_xy = np.asarray(p["spans"][p["tgt_b_i"]]["world_center"][:2], dtype=np.float64)

            da = np.linalg.norm(gv - ta_xy[None, :], axis=1)
            db = np.linalg.norm(gv - tb_xy[None, :], axis=1)
            am_a = int(np.argmax(qa))
            am_b = int(np.argmax(qb))
            err_a = float(da[am_a] / PITCH)
            err_b = float(db[am_b] / PITCH)
            off_a = not bool(on_b_ok[am_a])
            off_b = not bool(on_b_ok[am_b])

            qa_on = qa[on_b_ok]
            qb_on = qb[on_b_ok]
            gv_on = gv[on_b_ok]
            am_a_on = int(np.argmax(qa_on))
            am_b_on = int(np.argmax(qb_on))
            err_a_on = float(np.linalg.norm(gv_on[am_a_on] - ta_xy) / PITCH)
            err_b_on = float(np.linalg.norm(gv_on[am_b_on] - tb_xy) / PITCH)

            it, ip = p["tgt_a_i"], p["tgt_b_i"]
            p_inter = 0.5 * float((qa_all[it] - qa_all[ip]) + (qb_all[ip] - qb_all[it]))
            d_sh = sh_b - sh_a
            d_tg = tb_xy - ta_xy
            denom = float(np.linalg.norm(d_sh) * np.linalg.norm(d_tg))
            cos_sw = float(np.dot(d_sh, d_tg) / denom) if denom > 1.0e-9 else 0.0

            errs_all.extend([err_a, err_b])
            errs_onboard_only.extend([err_a_on, err_b_on])
            off_board_flags.extend([float(off_a), float(off_b)])
            pair_in_list.append(p_inter)

            rows_out.append(
                {
                    "layout": p["spec"].layout,
                    "title": p["spec"].title,
                    "sub_a": p["sub_a"],
                    "sub_b": p["sub_b"],
                    "thumb": p["thumb"],
                    "board_corners_xy": p["board_corners_xy"],
                    "yellow_corner_xy": p["yellow_corner_xy"],
                    "seated_polys": p["seated_polys"],
                    "goals_xy": p["goals_xy"],
                    "slot_ok": ok,
                    "slot_on_board": on_b,
                    "qa": qa_all,
                    "qb": qb_all,
                    "va": va,
                    "vb": vb,
                    "brick0_xy": p["brick0"][:2],
                    "ta_xy": ta_xy,
                    "tb_xy": tb_xy,
                    "am_a_xy": gv[am_a],
                    "am_b_xy": gv[am_b],
                    "am_a_on_xy": gv_on[am_a_on],
                    "am_b_on_xy": gv_on[am_b_on],
                    "err_a": err_a,
                    "err_b": err_b,
                    "err_a_on": err_a_on,
                    "err_b_on": err_b_on,
                    "off_a": off_a,
                    "off_b": off_b,
                    "qa_at_a": float(qa_all[it]),
                    "qa_at_b": float(qa_all[ip]),
                    "qb_at_a": float(qb_all[it]),
                    "qb_at_b": float(qb_all[ip]),
                    "pair_inter": p_inter,
                    "sh_a": sh_a,
                    "sh_b": sh_b,
                    "cos_sw": cos_sw,
                }
            )
    finally:
        critic.train(was_training)

    summary_metrics = {
        "median_argmax_err_studs": float(np.median(errs_all)),
        "median_onboard_only_argmax_err_studs": float(np.median(errs_onboard_only)),
        "off_board_argmax_rate": float(np.mean(off_board_flags)),
        "pair_swap_win_rate": float(np.mean([x > 0.0 for x in pair_in_list])),
        "mean_pair_interaction_dq": float(np.mean(pair_in_list)),
    }
    _render_landmark_stack_png(rows_out, summary_metrics, out_png, off_board_margin=off_board_margin)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(
                {
                    "metrics": summary_metrics,
                    "scenes": [
                        {
                            "layout": r["layout"],
                            "title": r["title"],
                            "subtask_a": r["sub_a"],
                            "subtask_b": r["sub_b"],
                            "err_a_studs": r["err_a"],
                            "err_b_studs": r["err_b"],
                            "onboard_only_err_a_studs": r["err_a_on"],
                            "onboard_only_err_b_studs": r["err_b_on"],
                            "off_board_a": r["off_a"],
                            "off_board_b": r["off_b"],
                            "qa_at_a_minus_b": r["qa_at_a"] - r["qa_at_b"],
                            "qb_at_b_minus_a": r["qb_at_b"] - r["qb_at_a"],
                            "pair_interaction_dq": r["pair_inter"],
                            "grad_swap_cos": r["cos_sw"],
                        }
                        for r in rows_out
                    ],
                },
                indent=2,
            )
        )
    return summary_metrics


def _draw_seated_bricks(ax: Any, r: dict[str, Any]) -> None:
    for poly_xy, face_hex, _ in r["seated_polys"]:
        poly_uv = np.stack([poly_xy[:, 1], poly_xy[:, 0]], axis=1)
        ax.add_patch(Polygon(poly_uv, closed=True, facecolor="none", edgecolor="black", lw=3.2, zorder=5))
        ax.add_patch(Polygon(poly_uv, closed=True, facecolor="none", edgecolor=face_hex, lw=1.9, zorder=6))


def _render_landmark_stack_png(
    rows: list[dict[str, Any]],
    m: dict[str, Any],
    out_png: Path,
    *,
    off_board_margin: int,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    fig, axes = plt.subplots(
        n,
        4,
        figsize=(21.6, 3.85 * n),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.45, 1.12, 1.12, 1.12]},
    )

    for idx, r in enumerate(rows):
        ok = r["slot_ok"]
        g_all = r["goals_xy"]
        g_unreach = g_all[~ok]
        g = g_all[ok]
        on_b = r["slot_on_board"][ok]
        qa = r["qa"][ok]
        qb = r["qb"][ok]
        b0 = r["brick0_xy"]

        q_on_both = np.concatenate([qa[on_b], qb[on_b]]) if np.any(on_b) else np.concatenate([qa, qb])
        vmin_q = float(np.percentile(q_on_both, 2.0))
        vmax_q = float(np.max(q_on_both))
        if vmax_q - vmin_q < 1.0e-5:
            vmax_q = vmin_q + 1.0e-5

        ax0 = axes[idx, 0]
        ax0.imshow(r["thumb"])
        ax0.axis("off")
        ax0.set_title(
            f"{r['title']}\nA: {r['sub_a']}\nB: {r['sub_b']}",
            fontsize=7.4,
            loc="left",
        )

        # Col 1: Prompt A
        ax1 = axes[idx, 1]
        if len(g_unreach):
            ax1.scatter(g_unreach[:, 1], g_unreach[:, 0], s=10, marker="x", c="#d1d5db", linewidths=0.7, alpha=0.6)
        ax1.scatter(g[~on_b, 1], g[~on_b, 0], c=qa[~on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q, s=30, marker="s", alpha=0.88, edgecolors="#9ca3af", linewidths=0.25)
        sc1 = ax1.scatter(g[on_b, 1], g[on_b, 0], c=qa[on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q, s=36, marker="s")
        _draw_board_outline_top_cam(ax1, r)
        _draw_seated_bricks(ax1, r)
        plt.colorbar(sc1, ax=ax1, fraction=0.040, pad=0.02)
        ax1.scatter([r["ta_xy"][1]], [r["ta_xy"][0]], marker="*", s=205, c="#ef4444", edgecolors="black", zorder=8, label="Target A")
        ax1.scatter([r["am_a_xy"][1]], [r["am_a_xy"][0]], marker="X", s=105, c="#f97316", edgecolors="black", zorder=8, label="Global Q argmax")
        ax1.scatter([r["am_a_on_xy"][1]], [r["am_a_on_xy"][0]], marker="D", s=62, c="white", edgecolors="black", zorder=8, label="On-board Q argmax")
        ax1.scatter([b0[1]], [b0[0]], marker="o", s=52, c="white", edgecolors="black", zorder=7, label="Held brick (t=0)")
        if float(np.linalg.norm(r["sh_a"])) > 1.0e-9:
            ua = r["sh_a"] / float(np.linalg.norm(r["sh_a"])) * 0.022
            ax1.quiver(b0[1], b0[0], ua[1], ua[0], angles="xy", scale_units="xy", scale=1.0, color="#d946ef", width=0.008, zorder=8)
        ax1.set_title(
            f"Q(s, Prompt A, a_slot) | V={r['va']:+.3f}\n"
            f"global err={r['err_a']:.1f}st{' [OFF]' if r['off_a'] else ''} | on-board err={r['err_a_on']:.1f}st | Q(A)−Q(B_slot)={r['qa_at_a']-r['qa_at_b']:+.4f}",
            fontsize=7.6,
        )
        _style_top_cam_qmap_axes(ax1, g_all, b0, show_legend=(idx == 0))

        # Col 2: Prompt B
        ax2 = axes[idx, 2]
        if len(g_unreach):
            ax2.scatter(g_unreach[:, 1], g_unreach[:, 0], s=10, marker="x", c="#d1d5db", linewidths=0.7, alpha=0.6)
        ax2.scatter(g[~on_b, 1], g[~on_b, 0], c=qb[~on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q, s=30, marker="s", alpha=0.88, edgecolors="#9ca3af", linewidths=0.25)
        sc2 = ax2.scatter(g[on_b, 1], g[on_b, 0], c=qb[on_b], cmap="viridis", vmin=vmin_q, vmax=vmax_q, s=36, marker="s")
        _draw_board_outline_top_cam(ax2, r)
        _draw_seated_bricks(ax2, r)
        plt.colorbar(sc2, ax=ax2, fraction=0.040, pad=0.02)
        ax2.scatter([r["tb_xy"][1]], [r["tb_xy"][0]], marker="*", s=205, c="#06b6d4", edgecolors="black", zorder=8, label="Target B")
        ax2.scatter([r["am_b_xy"][1]], [r["am_b_xy"][0]], marker="X", s=105, c="#f97316", edgecolors="black", zorder=8, label="Global Q argmax")
        ax2.scatter([r["am_b_on_xy"][1]], [r["am_b_on_xy"][0]], marker="D", s=62, c="white", edgecolors="black", zorder=8, label="On-board Q argmax")
        ax2.scatter([b0[1]], [b0[0]], marker="o", s=52, c="white", edgecolors="black", zorder=7)
        if float(np.linalg.norm(r["sh_b"])) > 1.0e-9:
            ub = r["sh_b"] / float(np.linalg.norm(r["sh_b"])) * 0.022
            ax2.quiver(b0[1], b0[0], ub[1], ub[0], angles="xy", scale_units="xy", scale=1.0, color="#06b6d4", width=0.008, zorder=8)
        ax2.set_title(
            f"Q(s, Prompt B, a_slot) | V={r['vb']:+.3f}\n"
            f"global err={r['err_b']:.1f}st{' [OFF]' if r['off_b'] else ''} | on-board err={r['err_b_on']:.1f}st | Q(B)−Q(A_slot)={r['qb_at_b']-r['qb_at_a']:+.4f}",
            fontsize=7.6,
        )
        _style_top_cam_qmap_axes(ax2, g_all, b0, show_legend=(idx == 0))

        # Col 3: Difference map Q(Prompt A) - Q(Prompt B) (scaled to on-board contrast so single halo spikes don't wash out board)
        ax3 = axes[idx, 3]
        dq = qa - qb
        dq_ref = dq[on_b] if np.any(on_b) else dq
        dmax = max(float(np.max(np.abs(dq_ref))), 1.0e-4)
        if len(g_unreach):
            ax3.scatter(g_unreach[:, 1], g_unreach[:, 0], s=10, marker="x", c="#d1d5db", linewidths=0.7, alpha=0.6)
        ax3.scatter(g[~on_b, 1], g[~on_b, 0], c=dq[~on_b], cmap="RdBu_r", vmin=-dmax, vmax=dmax, s=30, marker="s", alpha=0.88, edgecolors="#9ca3af", linewidths=0.25)
        sc3 = ax3.scatter(g[on_b, 1], g[on_b, 0], c=dq[on_b], cmap="RdBu_r", vmin=-dmax, vmax=dmax, s=36, marker="s")
        _draw_board_outline_top_cam(ax3, r)
        _draw_seated_bricks(ax3, r)
        plt.colorbar(sc3, ax=ax3, fraction=0.040, pad=0.02)
        ax3.scatter([r["ta_xy"][1]], [r["ta_xy"][0]], marker="*", s=195, c="#ef4444", edgecolors="black", zorder=8, label="+ΔQ expected (A)")
        ax3.scatter([r["tb_xy"][1]], [r["tb_xy"][0]], marker="*", s=195, c="#06b6d4", edgecolors="black", zorder=8, label="−ΔQ expected (B)")
        ax3.set_title(
            f"Target Shift: Q(Prompt A) − Q(Prompt B)\n"
            f"2×2 swap win ΔQ = {r['pair_inter']:+.4f} | ∇Q steer cos = {r['cos_sw']:+.2f}",
            fontsize=7.8,
        )
        _style_top_cam_qmap_axes(ax3, g_all, b0, show_legend=(idx == 0))

    fig.suptitle(
        f"Over-Board Hover + 2.0s Pickup-Lift-Carry History Q-Maps ({n} 1-Block & 2-Block Scenes, +{off_board_margin}-Stud Halo)\n"
        f"Global Q argmax err = {m['median_argmax_err_studs']:.1f} studs (Off-board = {m['off_board_argmax_rate']*100:.0f}%) | "
        f"On-Board Q argmax err = {m['median_onboard_only_argmax_err_studs']:.1f} studs | "
        f"A-vs-B swap win = {m['pair_swap_win_rate']*100:.0f}% (mean ΔQ = {m['mean_pair_interaction_dq']:+.4f})",
        fontsize=10.3,
        y=0.997,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.986])
    fig.savefig(out_png, dpi=125)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 8-scene close-carry + 2-phase humanlike IK landmark stacking Q-map probe.")
    ap.add_argument("checkpoint", type=Path, help="Critic checkpoint directory.")
    ap.add_argument("--out-png", type=Path, default=None)
    ap.add_argument("--off-board-margin", type=int, default=LANDMARK_OFF_BOARD_MARGIN)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    ckpt = args.checkpoint.resolve()
    if args.out_png is not None:
        out_png = args.out_png
    elif ckpt.parent.name == "checkpoints":
        step_dir = f"step_{int(ckpt.name):08d}" if ckpt.name.isdigit() else f"step_{ckpt.name}"
        out_png = ckpt.parent.parent / "validation" / step_dir / "flowdpg_critic" / "sim_lego_landmark_stack_grid.png"
    else:
        out_png = Path("outputs/analysis/flowdpg_critic/sim_lego_landmark_stack_grid.png")
    out_json = out_png.with_suffix(".json")

    critic, cfg, ts = load_critic_checkpoint(ckpt, device=args.device)
    cc = CaptionContextCache(cfg, text_stem=ts, dtype=torch.bfloat16)
    m = evaluate_landmark_stack_probe(
        critic,
        cc,
        cfg,
        device=args.device,
        out_png=out_png,
        out_json=out_json,
        off_board_margin=int(args.off_board_margin),
    )
    print(json.dumps(m, indent=2), flush=True)

    idx_path = out_png.parent / "index.json"
    if idx_path.is_file():
        idx_d = json.loads(idx_path.read_text())
        panels = idx_d.get("panels", [])
        pan_obj = {
            "file": out_png.name,
            "kind": "image",
            "caption": "Over-Board Hover + 2.0s Pickup-Lift-Carry History Q-Maps (8 1-Block & 2-Block Variants)",
            "how": (
                "8 over-board scenes (held brick hovering 2.3 cm directly above the green board interior after a 2.0 s "
                "pickup-lift-arch-hover history, rendered with calibrated far-desk gooseneck Top camera + Wrist RGB/Depth "
                "and trivial 3-phase shift/descend/dwell placement IK). Tests 1-block and 2-block Target A vs Target B swaps."
            ),
            "primary": True,
        }
        replaced = False
        for i_p, p_old in enumerate(panels):
            if p_old.get("file") == out_png.name:
                panels[i_p] = pan_obj
                replaced = True
                break
        if not replaced:
            panels.insert(1, pan_obj)
        idx_d["panels"] = panels
        idx_path.write_text(json.dumps(idx_d, indent=2))


if __name__ == "__main__":
    main()
