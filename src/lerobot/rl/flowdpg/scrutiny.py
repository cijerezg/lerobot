"""FlowDPG Step-1 Critic Validation, Counterfactual Video & Action-Proposal Scrutiny Suite.

Evaluates a ``Flux3TwinCritic`` checkpoint strictly on held-out ``val`` with causal 60-step
deployment horizons (``valid_steps=None``), resurfaced physical trust-region proposals, and
video-first diagnostics, writing a ``compare_probes``-native probe directory
(``<step_dir>/flowdpg_critic/``):

1. **Scene + Critic Value Video (``scene_critic_video.mp4``, primary):**
   - Full-episode ``Top | Wrist`` real-scene video with live ``V(s_t)``, causal ``Q_60(s_t, a_t)``,
     ``A_t = Q_60 - V``, empirical ``G_t``, projected demonstrated chunk ``a_0`` vs resurfaced
     critic proposal ``a*(c_true)``, and a synchronized progressing value chart.
2. **Side-by-Side Switched Target-Coordinate Counterfactual Video (``counterfactual_coord_swap.mp4``, primary):**
   - Runs the normal critic side-by-side with a counterfactual critic whose target board coordinate
     is switched to an unoccupied location at ``move`` onset and held continuously across
     ``move -> adjust -> release -> push in`` while the robot physically places the brick at the
     original spot (plus a verb-pinned ``move <piece> to (x_true, y_true)`` control isolating pure
     coordinate sensitivity from stage-verb priors).
3. **Action-Suppression & Architecture Diagnostics (``diagnostics.png``, primary):**
   - Tests ``cos(a_0, grad_a Q)`` (ruling out ``a_0 = grad_a Q``), quantifies the two-layer
     suppression mechanism (``sg(v_logits)`` HL-Gauss variance clamping vs legacy ``0.015`` gate),
     plots the multi-scale trust-region curve ``dQ(alpha)``, decomposes prompt verb vs coordinate
     vs fixed-``(s, c)`` action sensitivity vs oracle ``valid_steps < 60`` masking, and plots the
     dataset-wide mean signed ``(60 x 7)`` action gradient.
4. **Falsification Summary & Interactive 3D Inspector (``overview.png``, ``proposals_3d.html``, ``anchors/*.png``):**
   - Four non-tautological falsification tests (T1 causal value calibration & fixed-``(s, c)`` action
     ranking, T2 cross-track tube drift, T3 paired ``+-IK`` & ``+-gripper`` basin recovery, T4
     pairwise differential XY target steering & physical integrity).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import Tensor

from lerobot.annotation.corrections.arm import (
    Arm,
    H as CAM_H,
    W as CAM_W,
    project as project_top,
)
from lerobot.annotation.rebot.build_counterfactual_roots import (
    BoardOccupancy,
    _center_dist,
    _deterministic_rng,
    _parse_box,
    _pick_k_coord_swaps,
)
from lerobot.annotation.rebot.validate_window_labels import MOVE_RE
from lerobot.policies.flux3.wrist_depth import DEFAULT_D405_INTRINSICS
from lerobot.probes.action_trace_probe import (
    _analyse as _analyse_action_trace,
    _figure as _action_trace_figure,
    _resolve_actuator_config,
    _write_dashboard_html,
)
from lerobot.probes.manifest import Metric, Panel, write_index
from lerobot.robots.rebot_b601_follower.kinematics import RebotKinematics
from lerobot.rl.flowdpg.config import DatasetSourceSpec, Flux3CriticConfig, ProposalConfig
from lerobot.rl.flowdpg.dataset import ChainedCriticDataset, PreparedRootData, _resolve_media_root
from lerobot.rl.flowdpg.episodes import (
    _normalize_piece_name,
    render_critic_caption,
    subtask_verb,
)
from lerobot.rl.flowdpg.latent_cache import _open_rgb_memmaps, find_rgb_memmap_dir
from lerobot.rl.flowdpg.modeling_critic import (
    Flux3TwinCritic,
    ObsMemory,
    expected_value,
    value_bin_centers,
)
from lerobot.rl.flowdpg.proposal import (
    ActionProposalResult,
    build_zero_pinned_sobolev_kernel,
    commands_to_normalized_anchor_chunk,
    propose_improved_actions,
)
from lerobot.rl.flowdpg.scrutiny_videos import (
    fit_board_box_to_world_fn,
    render_counterfactual_coord_video,
    render_diagnostics_figure,
    render_scene_critic_video,
)
from lerobot.rl.flowdpg.trainer import (
    CaptionContextCache,
    _get_or_build_real_val_spatial_cases,
    evaluate_real_val_spatial_grounding,
    load_critic_checkpoint,
)
from lerobot.rl.flux3.wrist_depth_data import load_causal_wrist_depth_png

logger = logging.getLogger(__name__)

JOINT_LABELS: tuple[str, ...] = ("sh_pan", "sh_lift", "elbow", "wr_flex", "wr_yaw", "wr_roll", "gripper")
SKELETON_BODIES: tuple[str, ...] = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "gripper_end")
GRIPPER_FULL_OPEN_DEG = -270.0
GRIPPER_HALF_SPAN_OPEN_M = 0.033

RESURFACED_ARM_TRUST_DEG = 1.5
RESURFACED_GRIPPER_TRUST_DEG = 8.0
RESURFACED_GRAD_GATE_NORM = 1.2e-4
LEGACY_SUPPRESSED_GATE_THRESHOLD = 0.005


# ── Geometry, FK/IK, Camera Projection & D405 RGB-D Unprojection ─────────────


def project_wrist_d405(
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    points_world: np.ndarray,
    intrinsics: tuple[float, float, float, float] = DEFAULT_D405_INTRINSICS,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(T, 3)`` world points into ``640x480`` D405 wrist image ``(uv [T, 2], in_bounds [T] bool)``."""
    fx, fy, cx, cy = intrinsics
    local = (points_world - cam_pos[None, :]) @ cam_mat
    z = local[:, 2]
    valid = z > 0.015
    z_safe = np.where(valid, z, 1.0)
    u = cx + fx * (local[:, 0] / z_safe)
    v = cy + fy * (local[:, 1] / z_safe)
    in_bounds = valid & (u >= 0) & (u < CAM_W) & (v >= 0) & (v < CAM_H)
    return np.stack([u, v], axis=-1), in_bounds


def unproject_wrist_rgbd_world(
    arm: Arm,
    q_deg: np.ndarray,
    depth_u16: np.ndarray,
    rgb_hwc: np.ndarray,
    *,
    stride: int = 6,
    z_min_m: float = 0.03,
    z_max_m: float = 0.42,
    intrinsics: tuple[float, float, float, float] = DEFAULT_D405_INTRINSICS,
) -> tuple[np.ndarray, list[str]]:
    """Unproject subsampled ``480x640`` D405 wrist depth + RGB into world-frame metres via ``Arm().gripper.wrist``."""
    if depth_u16.size == 0:
        return np.zeros((0, 3), dtype=np.float32), []
    dh, dw = depth_u16.shape[:2]
    if (rgb_hwc.shape[0], rgb_hwc.shape[1]) != (dh, dw):
        rgb_hwc = cv2.resize(rgb_hwc, (dw, dh), interpolation=cv2.INTER_LINEAR)

    fx, fy, cx, cy = intrinsics
    sx = dw / float(CAM_W)
    sy = dh / float(CAM_H)
    fx_s, cx_s = fx * sx, cx * sx
    fy_s, cy_s = fy * sy, cy * sy

    vs = np.arange(0, dh, stride, dtype=np.int32)
    us = np.arange(0, dw, stride, dtype=np.int32)
    vv, uu = np.meshgrid(vs, us, indexing="ij")
    z_m = depth_u16[vv, uu].astype(np.float64) * 1.0e-4
    mask = (z_m >= z_min_m) & (z_m <= z_max_m)
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32), []

    u_v = uu[mask].astype(np.float64)
    v_v = vv[mask].astype(np.float64)
    z_v = z_m[mask]
    x_cam = (u_v - cx_s) / fx_s * z_v
    y_cam = (v_v - cy_s) / fy_s * z_v
    local = np.stack([x_cam, y_cam, z_v], axis=-1)

    cam_pos, cam_mat = arm.gripper.wrist(q_deg)
    world = cam_pos[None, :] + local @ cam_mat.T
    cols_u8 = rgb_hwc[vv[mask], uu[mask]]
    colors = [f"rgb({int(c[0])},{int(c[1])},{int(c[2])})" for c in cols_u8]
    return world.astype(np.float32), colors


def fk_tip_trajectory(arm: Arm, commands_deg: np.ndarray) -> np.ndarray:
    """Compute ``(T, 3)`` world-frame fingertip midpoint coordinates (metres) across ``(T, 7)`` commands."""
    return np.stack([arm.gripper.fk(q)[0] for q in commands_deg], axis=0)


def fk_pose_trajectory(arm: Arm, commands_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(tips [T, 3], approaches [T, 3], jaws [T, 3])`` in world metres."""
    tips, apps, jaws = [], [], []
    for q in commands_deg:
        t, a, j = arm.gripper.fk(q)
        tips.append(t)
        apps.append(a)
        jaws.append(j)
    return np.stack(tips, axis=0), np.stack(apps, axis=0), np.stack(jaws, axis=0)


def arm_skeleton_polyline_cm(arm: Arm, q_deg: np.ndarray) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Return ``(xs, ys, zs)`` in cm for ``base -> link1..6 -> gripper_end -> tip`` + open finger jaw bar."""
    tip, _, jaw = arm.gripper.fk(q_deg)
    m, d = arm.gripper.m, arm.gripper.d
    pts_cm = []
    for bname in SKELETON_BODIES:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            pts_cm.append(d.xpos[bid].copy() * 100.0)
    pts_cm.append(tip * 100.0)

    half_span_cm = float(np.clip(abs(float(q_deg[6])) / abs(GRIPPER_FULL_OPEN_DEG), 0.0, 1.0)) * GRIPPER_HALF_SPAN_OPEN_M * 100.0
    half_span_cm = max(half_span_cm, 0.35)
    left_cm = tip * 100.0 - half_span_cm * jaw
    right_cm = tip * 100.0 + half_span_cm * jaw

    xs: list[float | None] = [float(p[0]) for p in pts_cm] + [None, float(left_cm[0]), float(right_cm[0])]
    ys: list[float | None] = [float(p[1]) for p in pts_cm] + [None, float(left_cm[1]), float(right_cm[1])]
    zs: list[float | None] = [float(p[2]) for p in pts_cm] + [None, float(left_cm[2]), float(right_cm[2])]
    return xs, ys, zs


def trajectory_jerk_rms(commands_deg: np.ndarray, fps: float = 30.0) -> float:
    """RMS 3rd finite difference on arm joints ``0..5`` (deg / s^3)."""
    if len(commands_deg) < 4:
        return 0.0
    d3 = np.diff(commands_deg[:, :6], n=3, axis=0) * (fps**3)
    return float(np.sqrt(np.mean(np.square(d3))))


def cross_track_tube_drift_mm(tips_prop_m: np.ndarray, tips_ref_m: np.ndarray) -> float:
    """Max point-to-polyline distance (mm) from ``tips_prop_m`` to the piecewise-linear curve ``tips_ref_m``."""
    if len(tips_prop_m) == 0 or len(tips_ref_m) == 0:
        return 0.0
    if len(tips_ref_m) == 1:
        return float(np.max(np.linalg.norm(tips_prop_m - tips_ref_m[0:1], axis=-1)) * 1000.0)

    a = tips_ref_m[:-1]
    ab = tips_ref_m[1:] - a
    ab_len_sq = np.sum(ab * ab, axis=-1)
    ap = tips_prop_m[:, None, :] - a[None, :, :]
    denom = np.where(ab_len_sq > 1.0e-12, ab_len_sq, 1.0)[None, :]
    t_proj = np.where(ab_len_sq[None, :] > 1.0e-12, np.sum(ap * ab[None, :, :], axis=-1) / denom, 0.0)
    t_clamped = np.clip(t_proj, 0.0, 1.0)
    closest = a[None, :, :] + t_clamped[:, :, None] * ab[None, :, :]
    dists_m = np.linalg.norm(tips_prop_m[:, None, :] - closest, axis=-1)
    min_per_step_m = np.min(dists_m, axis=-1)
    return float(np.max(min_per_step_m) * 1000.0)


def raw_vs_sobolev_cosine(
    grad_phys_weighted: Tensor,
    kernel: Tensor,
    valid_steps: Tensor | None = None,
) -> Tensor:
    """Per-sample cosine similarity ``cos(g, K g)`` measuring action-gradient SNR (white noise ~= 0.22)."""
    g = grad_phys_weighted.float()
    b, t, _ = g.shape
    if valid_steps is not None:
        mask = (torch.arange(t, device=g.device)[None, :] < valid_steps.to(g.device)[:, None]).unsqueeze(-1).float()
        g = g * mask
    kg = torch.einsum("tk,bkd->btd", kernel.to(device=g.device, dtype=torch.float32), g)
    if valid_steps is not None:
        kg = kg * mask
    return torch.nn.functional.cosine_similarity(g.reshape(b, -1), kg.reshape(b, -1), dim=-1)


def evaluate_proposal_pathology(
    init_cmds_deg: np.ndarray,
    prop_cmds_deg: np.ndarray,
    tips_init_m: np.ndarray,
    tips_prop_m: np.ndarray,
    *,
    is_interior_move_carry: bool = False,
    z_floor_margin_m: float = 0.005,
    mid_carry_open_limit_deg: float = 15.0,
    wrist_roll_spin_deg: float = 10.0,
    wrist_roll_min_tip_mm: float = 2.0,
) -> dict[str, Any]:
    """Non-tautological physical integrity checks on a single proposed chunk ``a*``."""
    z_plunge = bool(float(np.min(tips_prop_m[:, 2])) < float(np.min(tips_init_m[:, 2])) - z_floor_margin_m)
    min_grip_delta = float(np.min(prop_cmds_deg[:, 6] - init_cmds_deg[:, 6]))
    gripper_stage_cheat = bool(is_interior_move_carry and (min_grip_delta < -abs(mid_carry_open_limit_deg)))

    wr_rms_deg = float(np.sqrt(np.mean(np.square(prop_cmds_deg[:, 5] - init_cmds_deg[:, 5]))))
    tip_rms_mm = float(np.sqrt(np.mean(np.sum(np.square(tips_prop_m - tips_init_m), axis=-1))) * 1000.0)
    nullspace_wrist_roll = bool(wr_rms_deg > wrist_roll_spin_deg and tip_rms_mm < wrist_roll_min_tip_mm)

    violated = z_plunge or gripper_stage_cheat or nullspace_wrist_roll
    return {
        "violated": violated,
        "z_plunge": z_plunge,
        "gripper_stage_cheat": gripper_stage_cheat,
        "nullspace_wrist_roll": nullspace_wrist_roll,
        "wrist_roll_rms_deg": wr_rms_deg,
        "tip_rms_mm": tip_rms_mm,
    }


# ── Native 640x480 RGB & D405 Depth Loaders ──────────────────────────────────


def load_frames_rgb_640x480(
    root_path: Path,
    frame_indices: list[int],
    n_frames: int,
    cfg: Flux3CriticConfig,
    *,
    media_root: Path | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """Decode native ``640x480`` RGB frames for selected indices from MP4s (or RGB memmap fallback)."""
    mroot = _resolve_media_root(root_path, str(media_root) if media_root else None)
    unique_frames = sorted({int(f) for f in frame_indices if 0 <= int(f) < n_frames})
    result: dict[int, dict[str, np.ndarray]] = {
        f: {k.rsplit(".", 1)[-1]: np.full((CAM_H, CAM_W, 3), 235, dtype=np.uint8) for k in cfg.camera_keys}
        for f in unique_frames
    }
    if not unique_frames:
        return result

    info_file = mroot / "meta" / "info.json"
    data_files = sorted(mroot.glob("data/*/*.parquet"))
    if info_file.is_file() and data_files:
        try:
            import av

            df = (
                pd.concat((pd.read_parquet(p, columns=["index", "episode_index", "frame_index"]) for p in data_files))
                .sort_values("index")
                .reset_index(drop=True)
            )
            info = json.loads(info_file.read_text())
            fps = float(info.get("fps", 30.0))
            chunks_size = int(info.get("chunks_size", 1000))
            video_tpl = info.get(
                "video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            )
            ep_meta_files = sorted((mroot / "meta" / "episodes").rglob("*.parquet"))
            ep_meta_df = (
                pd.concat((pd.read_parquet(p) for p in ep_meta_files), ignore_index=True).set_index("episode_index")
                if ep_meta_files
                else None
            )

            sub_df = df.iloc[unique_frames]
            for ep_idx, grp in sub_df.groupby("episode_index"):
                ep_i = int(ep_idx)
                wanted = {int(r["frame_index"]): int(r["index"]) for _, r in grp.iterrows()}
                min_f, max_f = min(wanted), max(wanted)
                ep_chunk = ep_i // chunks_size

                for cam in cfg.camera_keys:
                    role = cam.rsplit(".", 1)[-1]
                    pre = f"videos/{cam}"
                    mp4_path: Path | None = None
                    t0 = 0.0
                    if (
                        ep_meta_df is not None
                        and ep_i in ep_meta_df.index
                        and f"{pre}/file_index" in ep_meta_df.columns
                    ):
                        erow = ep_meta_df.loc[ep_i]
                        if isinstance(erow, pd.DataFrame):
                            erow = erow.iloc[0]
                        v_chunk = int(erow[f"{pre}/chunk_index"])
                        v_file = int(erow[f"{pre}/file_index"])
                        t0 = float(erow.get(f"{pre}/from_timestamp", 0.0))
                        cand = mroot / pre / f"chunk-{v_chunk:03d}" / f"file-{v_file:03d}.mp4"
                        if cand.is_file():
                            mp4_path = cand
                    if mp4_path is None:
                        for cand in (
                            mroot / video_tpl.format(
                                episode_chunk=ep_chunk,
                                chunk_index=ep_chunk,
                                file_index=ep_i,
                                video_key=cam,
                                episode_index=ep_i,
                            ),
                            mroot / "videos" / cam / f"chunk-{ep_chunk:03d}" / f"file-{ep_i:03d}.mp4",
                        ):
                            if cand.is_file():
                                mp4_path = cand
                                break
                    if mp4_path is None:
                        continue

                    with av.open(str(mp4_path)) as container:
                        stream = container.streams.video[0]
                        tb = float(stream.time_base)
                        seek_t = max(t0 + (min_f / fps) - 0.5, 0.0)
                        container.seek(int(seek_t / tb), stream=stream, backward=True)
                        for frame in container.decode(stream):
                            if frame.pts is None:
                                continue
                            rel_t = float(frame.pts * tb) - t0
                            if rel_t < -0.5 / fps:
                                continue
                            f_local = int(round(rel_t * fps))
                            g_idx = wanted.get(f_local)
                            if g_idx is not None:
                                rgb = frame.to_ndarray(format="rgb24")
                                if (rgb.shape[0], rgb.shape[1]) != (CAM_H, CAM_W):
                                    rgb = cv2.resize(rgb, (CAM_W, CAM_H), interpolation=cv2.INTER_LINEAR)
                                result[g_idx][role] = rgb
                            if f_local >= max_f:
                                break
            return result
        except Exception as exc:
            logger.warning("[Scrutiny] MP4 frame decode fallback on %s: %s", mroot, exc)

    rgb_dir = find_rgb_memmap_dir(mroot, n_frames, cfg)
    if rgb_dir is not None:
        mmaps = _open_rgb_memmaps(rgb_dir, cfg.camera_keys, n_frames)
        for f_idx in unique_frames:
            for key in cfg.camera_keys:
                role = key.rsplit(".", 1)[-1]
                chw = np.asarray(mmaps[key][f_idx], dtype=np.uint8)
                hwc = np.transpose(chw, (1, 2, 0))
                result[f_idx][role] = cv2.resize(hwc, (CAM_W, CAM_H), interpolation=cv2.INTER_LINEAR)
    return result


def load_frame_wrist_depth_u16(
    root_data: PreparedRootData,
    frame_idx: int,
    *,
    depth_role: str = "wrist",
) -> np.ndarray:
    """Load native ``480x640`` (or cached ``416x416``) uint16 D405 wrist depth at ``frame_idx``."""
    mroot = _resolve_media_root(root_data.transitions.root, None)
    rec_ep = int(root_data.transitions.recording_episode[frame_idx])
    ep_start = int(root_data.transitions.recording_ep_start[frame_idx])
    local_frame = int(frame_idx - ep_start)
    try:
        return load_causal_wrist_depth_png(mroot, rec_ep, local_frame, depth_role=depth_role)
    except Exception:
        if root_data.depth_mmap is not None and root_data.depth_win_rows is not None:
            row = int(root_data.depth_win_rows[frame_idx, -1])
            return np.asarray(root_data.depth_mmap[row], dtype=np.uint16).copy()
        return np.zeros((0, 0), dtype=np.uint16)


# ── Episode FK Landmarks & Counterfactual Target Builder ─────────────────────


@dataclass
class UnitLandmark:
    chained_index: int
    recording_episode: int
    from_index: int
    to_index: int
    piece: str
    placed: bool
    from_table: bool
    approach_span: tuple[int, int] | None
    approach_subtask: str | None
    grasp_span: tuple[int, int] | None
    grasp_subtask: str | None
    grasp_tip_m: np.ndarray | None
    move_span: tuple[int, int] | None
    move_subtask: str | None
    target_box: tuple[int, int, int, int] | None
    target_coords_str: str
    layer_clause: str
    release_span: tuple[int, int] | None
    release_tip_m: np.ndarray | None
    cf_coord_move: str | None = None
    cf_coord_box: tuple[int, int, int, int] | None = None
    cf_coord_tip_m: np.ndarray | None = None
    cf_piece_approach: str | None = None
    cf_piece_grasp: str | None = None
    cf_piece_unit: int | None = None


def format_move_to_landmark(piece: str, target_unit: UnitLandmark) -> str | None:
    """Rewrite ``move <piece> to (x1, y1)-(x2, y2)[ on top of ...]`` fitting ``piece`` onto ``target_unit``'s spot."""
    if target_unit.target_box is None:
        return None
    norm_p = _normalize_piece_name(piece)
    is_corner = "corner" in norm_p
    tx1, ty1, tx2, ty2 = target_unit.target_box

    bx1, by1, bx2, by2 = tx1, ty1, tx2, ty2
    parts = norm_p.split()
    dims = next((p for p in parts if "x" in p and p.replace("x", "").isdigit()), None)
    if dims is not None:
        w_s, l_s = (int(v) for v in dims.split("x", 1))
        tdx, tdy = tx2 - tx1 + 1, ty2 - ty1 + 1
        if (tdx >= tdy and l_s >= w_s) or (tdx < tdy and l_s < w_s):
            sx, sy = l_s, w_s
        else:
            sx, sy = w_s, l_s
        cx = 0.5 * (tx1 + tx2)
        cy = 0.5 * (ty1 + ty2)
        bx1 = int(np.clip(round(cx - 0.5 * (sx - 1)), 0, max(16 - sx, 0)))
        by1 = int(np.clip(round(cy - 0.5 * (sy - 1)), 0, max(8 - sy, 0)))
        bx2 = bx1 + sx - 1
        by2 = by1 + sy - 1

    coords_str = f"({bx1}, {by1})-({bx2}, {by2})"
    open_clause = f" open ({bx1}, {by1})" if is_corner else ""
    layer_suffix = f" {target_unit.layer_clause}" if target_unit.layer_clause else ""
    cand = f"move {norm_p} to {coords_str}{open_clause}{layer_suffix}"
    if MOVE_RE.match(cand):
        return cand
    fallback = f"move {norm_p} to {coords_str}{open_clause}"
    return fallback if MOVE_RE.match(fallback) else None


def extract_unit_landmarks_and_cf(
    root_data: PreparedRootData,
    arm: Arm,
    *,
    seed: int = 42,
) -> list[UnitLandmark]:
    """Extract calibration-free 3D FK grasp/release landmarks + in-memory coord/piece swaps per episode."""
    tr = root_data.transitions
    root_path = tr.root
    ep_meta_path = root_path / "meta" / "episode_metadata.parquet"
    if ep_meta_path.is_file():
        ep_meta = pd.read_parquet(ep_meta_path).sort_values(["episode_index", "from_index"]).reset_index(drop=True)
    else:
        rows = []
        for rec_ep in np.unique(tr.recording_episode).tolist():
            idxs = np.flatnonzero(tr.recording_episode == rec_ep)
            if len(idxs) == 0:
                continue
            s_cur = int(tr.subtask_index[idxs[0]])
            f_start = int(idxs[0])
            for idx in idxs[1:]:
                s_i = int(tr.subtask_index[idx])
                if s_i != s_cur:
                    rows.append(
                        {"episode_index": int(rec_ep), "from_index": f_start, "to_index": int(idx), "subtask": tr.subtasks_list[s_cur]}
                    )
                    s_cur = s_i
                    f_start = int(idx)
            rows.append(
                {"episode_index": int(rec_ep), "from_index": f_start, "to_index": int(idxs[-1]) + 1, "subtask": tr.subtasks_list[s_cur]}
            )
        ep_meta = pd.DataFrame(rows)

    pos_deg = root_data.states_raw[:, :7]
    by_rec_ep: dict[int, list[Any]] = {}
    for cep in tr.episodes:
        by_rec_ep.setdefault(int(cep.recording_episode_index), []).append(cep)

    landmarks: list[UnitLandmark] = []
    for rec_ep, ceps in sorted(by_rec_ep.items()):
        ep_segs = ep_meta[ep_meta["episode_index"] == rec_ep]
        board = BoardOccupancy()
        ep_units: list[UnitLandmark] = []

        for cep in ceps:
            ov = ep_segs[(ep_segs["to_index"] > cep.from_index) & (ep_segs["from_index"] < cep.to_index)]
            apps = [(int(r["from_index"]), int(r["to_index"]), str(r["subtask"]).strip()) for _, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "approach"]
            grps = [(int(r["from_index"]), int(r["to_index"]), str(r["subtask"]).strip()) for _, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "grasp"]
            movs = [(int(r["from_index"]), int(r["to_index"]), str(r["subtask"]).strip()) for _, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "move"]
            rels = [(int(r["from_index"]), int(r["to_index"]), str(r["subtask"]).strip()) for _, r in ov.iterrows() if subtask_verb(str(r["subtask"])) == "release"]

            on_board = any("on the green board" in s[2] for s in (apps + grps))
            from_table = (not on_board) and bool(apps or grps)

            g_span = (grps[-1][0], grps[-1][1]) if grps else None
            g_sub = grps[-1][2] if grps else None
            g_tip = arm.gripper.fk(pos_deg[min(grps[-1][1] - 1, len(pos_deg) - 1)])[0] if grps else None

            a_span = None
            a_sub = None
            if apps:
                if g_span is not None:
                    matching = [a for a in apps if a[1] == g_span[0]]
                    chosen_a = matching[-1] if matching else apps[-1]
                else:
                    chosen_a = apps[-1]
                a_span = (chosen_a[0], chosen_a[1])
                a_sub = chosen_a[2]

            m_span = (movs[-1][0], movs[-1][1]) if movs else None
            m_sub = movs[-1][2] if movs else None
            t_box = _parse_box(cep.target_coords) or (_parse_box(m_sub) if m_sub else None)
            t_coords = f"({t_box[0]}, {t_box[1]})-({t_box[2]}, {t_box[3]})" if t_box is not None else ""
            layer_clause = ""
            if m_sub:
                mm = MOVE_RE.match(m_sub)
                if mm and mm.group("layer"):
                    layer_clause = str(mm.group("layer")).strip()

            r_span = (rels[-1][0], rels[-1][1]) if rels else None
            r_tip = None
            if rels:
                r_tip = arm.gripper.fk(pos_deg[min(rels[-1][0], len(pos_deg) - 1)])[0]
            elif m_span is not None and cep.placed:
                r_tip = arm.gripper.fk(pos_deg[min(m_span[1] - 1, len(pos_deg) - 1)])[0]

            cf_c_move, cf_c_box = None, None
            if cep.placed and m_span is not None and t_box is not None:
                rng_c = _deterministic_rng(seed, "val_coord", root_path.name, rec_ep, cep.chained_index)
                picked = _pick_k_coord_swaps(board, cep.piece, t_box, 1, rng_c)
                if not picked:
                    cands_near = board.enumerate_valid_swaps(cep.piece, t_box, min_dist_from_actual=1.5)
                    if cands_near:
                        picked = [(cands_near[0][1], cands_near[0][2], cands_near[0][3])]
                if picked:
                    cf_c_box, cf_c_move, _ = picked[0]

            if cep.placed and t_box is not None:
                board.mark_placed(cep.chained_index, cep.piece, t_box)

            ep_units.append(
                UnitLandmark(
                    chained_index=int(cep.chained_index),
                    recording_episode=rec_ep,
                    from_index=int(cep.from_index),
                    to_index=int(cep.to_index),
                    piece=_normalize_piece_name(cep.piece),
                    placed=bool(cep.placed),
                    from_table=from_table,
                    approach_span=a_span,
                    approach_subtask=a_sub,
                    grasp_span=g_span,
                    grasp_subtask=g_sub,
                    grasp_tip_m=g_tip,
                    move_span=m_span,
                    move_subtask=m_sub,
                    target_box=t_box,
                    target_coords_str=t_coords,
                    layer_clause=layer_clause,
                    release_span=r_span,
                    release_tip_m=r_tip,
                    cf_coord_move=cf_c_move,
                    cf_coord_box=cf_c_box,
                )
            )

        # Estimate 3D world poses for all counterfactual target boxes via 2D board Procrustes + exact later-unit FK
        board_mapper = fit_board_box_to_world_fn(ep_units)
        for u in ep_units:
            if u.cf_coord_box is not None:
                cf_layer = 2 if (u.cf_coord_move and " on top of " in u.cf_coord_move) else 1
                u.cf_coord_tip_m = board_mapper(u.cf_coord_box, cf_layer)

        # Populate visible later-unit piece swaps within the same recording episode
        for idx_u, u in enumerate(ep_units):
            if u.grasp_span is None:
                continue
            later = [
                lu
                for lu in ep_units[idx_u + 1 :]
                if lu.from_table and lu.piece != u.piece and lu.grasp_subtask is not None
            ]
            if later:
                rng_p = _deterministic_rng(seed, "val_piece", root_path.name, rec_ep, u.chained_index)
                picked_l = later[int(rng_p.integers(0, len(later)))]
                u.cf_piece_grasp = picked_l.grasp_subtask
                u.cf_piece_approach = (
                    picked_l.approach_subtask
                    if picked_l.approach_subtask is not None
                    else "approach " + str(picked_l.grasp_subtask)[len("grasp ") :]
                )
                u.cf_piece_unit = picked_l.chained_index

        landmarks.extend(ep_units)
    return landmarks


# ── Unified 10 Hz Causal Timeline + Continuous Counterfactual Evolution ──────


def _evenly_spaced_indices(pool: np.ndarray, k: int) -> list[int]:
    if len(pool) == 0 or k <= 0:
        return []
    if len(pool) <= k:
        return [int(x) for x in pool.tolist()]
    positions = np.linspace(0, len(pool) - 1, k).round().astype(np.int64)
    return [int(pool[p]) for p in positions.tolist()]


def _task_for_frame(tr, frame_idx: int, default_task: str) -> str:
    t_id = int(tr.task_index[frame_idx])
    if 0 <= t_id < len(tr.tasks_list) and tr.tasks_list[t_id]:
        return str(tr.tasks_list[t_id])
    return default_task


def _discounted_cf_rtg(
    frame_reward: np.ndarray,
    gamma: float,
    t_idx: int,
    t_end: int,
    v_wrong: float,
) -> float:
    n = max(int(t_end - t_idx), 0)
    if n == 0:
        return float(v_wrong)
    pows = gamma ** np.arange(n, dtype=np.float64)
    r_sum = float(np.sum(pows * frame_reward[t_idx:t_end].astype(np.float64)))
    return float(r_sum + (gamma**n) * float(v_wrong))


def run_timeline_and_counterfactual_stream(
    critic: Flux3TwinCritic,
    dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    arm: Arm,
    landmarks: list[UnitLandmark],
    cfg: Flux3CriticConfig,
    device: torch.device,
    *,
    root_idx: int = 0,
    stride: int = 3,
    batch_size: int = 32,
) -> dict[str, Any]:
    """T1a + Video Stream: Causal 60-step timeline & continuous post-switch target-coordinate counterfactuals."""
    r_data = dataset.roots[root_idx]
    tr = r_data.transitions
    q01, q99 = dataset.action_q01.to(device), dataset.action_q99.to(device)

    all_strided = np.arange(0, tr.num_frames, max(int(stride), 1), dtype=np.int32)
    n_eval = len(all_strided)
    is_valid_anchor = tr.valid_anchor[all_strided]
    is_terminal_window = is_valid_anchor & (tr.chunk_valid_steps[all_strided] < cfg.chunk_size)

    v_orig = np.full(n_eval, np.nan, dtype=np.float32)
    q_orig = np.full(n_eval, np.nan, dtype=np.float32)
    q_oracle = np.full(n_eval, np.nan, dtype=np.float32)
    rtg_orig = tr.return_to_go[all_strided].astype(np.float32)
    delta_q_orig = np.zeros(n_eval, dtype=np.float32)
    tip_shift_orig_mm = np.zeros(n_eval, dtype=np.float32)

    cur_pos_deg = np.zeros((n_eval, cfg.action_dim), dtype=np.float32)
    tips_init_m: list[np.ndarray] = []
    tips_prop_orig_m: list[np.ndarray] = []
    subtasks_orig: list[str] = [tr.subtasks_list[int(tr.subtask_index[f])] for f in all_strided.tolist()]
    unit_labels: list[str] = ["idle"] * n_eval
    target_true_m: list[np.ndarray | None] = [None] * n_eval
    target_swap_m: list[np.ndarray | None] = [None] * n_eval

    # Continuous post-switch target-coordinate counterfactual maps (evolves across move -> adjust -> release -> push in!)
    # slot -> (swapped_move_subtask, pinned_true_move_subtask, fail_end_frame, is_switched_active)
    coord_slot_plan: dict[int, tuple[str | None, str | None, int, bool]] = {}
    piece_slot_plan: dict[int, tuple[str | None, int]] = {}
    frame_to_slot = {int(f): idx for idx, f in enumerate(all_strided.tolist())}

    for u in landmarks:
        for f in all_strided:
            fi = int(f)
            if u.from_index <= fi < u.to_index:
                sl = frame_to_slot[fi]
                unit_labels[sl] = f"u{u.chained_index}: {u.piece}"
                if u.grasp_span is not None and fi < u.grasp_span[1]:
                    target_true_m[sl] = u.grasp_tip_m
                else:
                    target_true_m[sl] = u.release_tip_m

        if u.cf_coord_move is not None and u.move_span is not None:
            m_lo, _ = u.move_span
            for f in all_strided:
                fi = int(f)
                if u.from_index <= fi < m_lo:
                    sl = frame_to_slot[fi]
                    coord_slot_plan[sl] = (None, None, u.to_index, False)
                    target_swap_m[sl] = u.cf_coord_tip_m
                elif m_lo <= fi < u.to_index:
                    sl = frame_to_slot[fi]
                    coord_slot_plan[sl] = (u.cf_coord_move, u.move_subtask, u.to_index, True)
                    target_swap_m[sl] = u.cf_coord_tip_m

        if u.cf_piece_grasp is not None and u.grasp_span is not None:
            g_lo, g_hi = u.grasp_span
            a_lo = u.approach_span[0] if u.approach_span is not None else g_lo
            for f in all_strided:
                fi = int(f)
                if a_lo <= fi < g_lo:
                    piece_slot_plan[frame_to_slot[fi]] = (u.cf_piece_approach, g_hi)
                elif g_lo <= fi < g_hi:
                    piece_slot_plan[frame_to_slot[fi]] = (u.cf_piece_grasp, g_hi)

    # Pre-warm all counterfactual captions before GPU offload
    extra_caps: set[str] = set()
    for sl, (sw_sub, pin_sub, _, _) in coord_slot_plan.items():
        fi = int(all_strided[sl])
        t_str = _task_for_frame(tr, fi, cfg.task)
        if sw_sub is not None:
            extra_caps.add(render_critic_caption(t_str, sw_sub))
        if pin_sub is not None:
            extra_caps.add(render_critic_caption(t_str, pin_sub))
    for sl, (p_sub, _) in piece_slot_plan.items():
        fi = int(all_strided[sl])
        if p_sub is not None:
            extra_caps.add(render_critic_caption(_task_for_frame(tr, fi, cfg.task), p_sub))
    if extra_caps:
        caption_cache.warm_and_offload(extra_caps, device=device)

    # 1. Batched causal 60-step evaluation + resurfaced proposals on original episode stream
    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        picks = [(root_idx, int(f)) for f in all_strided[start:end]]
        b = dataset.build_batch_from_picks(picks, device=device, training=False)
        with torch.no_grad():
            txt = caption_cache.encode_batch(b["captions"], device)
            omem = critic.observe({**txt, **b["obs"]})
            omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)
            ev_or = critic.evaluate_actions(omem_f32, b["norm_actions"].float(), valid_steps=b["valid_steps"])
            q_oracle[start:end] = ev_or["q_lcb"].float().cpu().numpy()

        # Causal deployment evaluation & resurfaced 1-step action proposal (valid_steps=None)
        res_o = propose_improved_actions(
            critic,
            omem_f32,
            b["norm_actions"],
            b["current_pos_deg"],
            q01,
            q99,
            cfg=cfg,
            valid_steps=None,
        )
        v_orig[start:end] = res_o.v_state.float().cpu().numpy()
        q_orig[start:end] = res_o.q_lcb_init.float().cpu().numpy()
        delta_q_orig[start:end] = (res_o.q_lcb_proposed - res_o.q_lcb_init).float().cpu().numpy()
        cur_pos_deg[start:end] = b["current_pos_deg"].float().cpu().numpy()

        ic_np = res_o.init_commands_deg.float().cpu().numpy()
        pc_np = res_o.proposed_commands_deg.float().cpu().numpy()
        for k_i in range(end - start):
            ti = fk_tip_trajectory(arm, ic_np[k_i])
            tp = fk_tip_trajectory(arm, pc_np[k_i])
            tips_init_m.append(ti)
            tips_prop_orig_m.append(tp)
            tip_shift_orig_mm[start + k_i] = float(np.max(np.linalg.norm(tp - ti, axis=-1)) * 1000.0)

    # 2. Continuous Target-Coordinate Switch Counterfactual + Verb-Pinned True-Coordinate Control
    v_coord_cf = np.full(n_eval, np.nan, dtype=np.float32)
    q_coord_cf = np.full(n_eval, np.nan, dtype=np.float32)
    q_coord_pinned_orig = np.full(n_eval, np.nan, dtype=np.float32)
    rtg_coord_cf = np.full(n_eval, np.nan, dtype=np.float32)
    is_coord_switched = np.zeros(n_eval, dtype=bool)
    is_post_move_stage = np.zeros(n_eval, dtype=bool)
    swap_vs_orig_tip_mm = np.zeros(n_eval, dtype=np.float32)
    subtasks_coord_cf = list(subtasks_orig)
    tips_prop_swap_m: list[np.ndarray] = [t.copy() for t in tips_prop_orig_m]

    sw_slots: list[int] = []
    sw_caps: list[str] = []
    pin_slots: list[int] = []
    pin_caps: list[str] = []

    for sl, (sw_sub, pin_sub, f_end, active) in sorted(coord_slot_plan.items()):
        fi = int(all_strided[sl])
        rtg_coord_cf[sl] = _discounted_cf_rtg(tr.frame_reward, tr.gamma_frame, fi, f_end, cfg.v_wrong)
        if not active or sw_sub is None:
            v_coord_cf[sl] = v_orig[sl]
            q_coord_cf[sl] = q_orig[sl]
            q_coord_pinned_orig[sl] = q_orig[sl]
            continue

        is_coord_switched[sl] = True
        subtasks_coord_cf[sl] = sw_sub
        t_str = _task_for_frame(tr, fi, cfg.task)
        sw_slots.append(sl)
        sw_caps.append(render_critic_caption(t_str, sw_sub))

        if pin_sub is not None and pin_sub != subtasks_orig[sl]:
            is_post_move_stage[sl] = True
            pin_slots.append(sl)
            pin_caps.append(render_critic_caption(t_str, pin_sub))
        else:
            q_coord_pinned_orig[sl] = q_orig[sl]

    # Run switched-target critic + resurfaced counterfactual proposals across entire post-switch trajectory
    for st in range(0, len(sw_slots), batch_size):
        en = min(st + batch_size, len(sw_slots))
        sl_batch = sw_slots[st:en]
        picks = [(root_idx, int(all_strided[s])) for s in sl_batch]
        b = dataset.build_batch_from_picks(picks, device=device, training=False)
        with torch.no_grad():
            txt = caption_cache.encode_batch(sw_caps[st:en], device)
            omem = critic.observe({**txt, **b["obs"]})
            omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)

        res_sw = propose_improved_actions(
            critic,
            omem_f32,
            b["norm_actions"],
            b["current_pos_deg"],
            q01,
            q99,
            cfg=cfg,
            valid_steps=None,
        )
        v_coord_cf[sl_batch] = res_sw.v_state.float().cpu().numpy()
        q_coord_cf[sl_batch] = res_sw.q_lcb_init.float().cpu().numpy()
        pc_sw = res_sw.proposed_commands_deg.float().cpu().numpy()
        for k_i, sl_i in enumerate(sl_batch):
            tsw = fk_tip_trajectory(arm, pc_sw[k_i])
            tips_prop_swap_m[sl_i] = tsw
            swap_vs_orig_tip_mm[sl_i] = float(np.max(np.linalg.norm(tsw - tips_prop_orig_m[sl_i], axis=-1)) * 1000.0)

    # Run verb-pinned true-coordinate control on post-move stages (adjust / release / push in)
    with torch.no_grad():
        for st in range(0, len(pin_slots), batch_size):
            en = min(st + batch_size, len(pin_slots))
            sl_batch = pin_slots[st:en]
            picks = [(root_idx, int(all_strided[s])) for s in sl_batch]
            b = dataset.build_batch_from_picks(picks, device=device, training=False)
            txt = caption_cache.encode_batch(pin_caps[st:en], device)
            omem = critic.observe({**txt, **b["obs"]})
            omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)
            ev_pin = critic.evaluate_actions(omem_f32, b["norm_actions"].float(), valid_steps=None)
            q_coord_pinned_orig[sl_batch] = ev_pin["q_lcb"].float().cpu().numpy()

    # 3. Piece-Swap Counterfactual on Pickup Windows
    v_piece_cf = np.full(n_eval, np.nan, dtype=np.float32)
    q_piece_cf = np.full(n_eval, np.nan, dtype=np.float32)
    p_slots: list[int] = []
    p_caps: list[str] = []
    p_commit = np.zeros(n_eval, dtype=bool)
    for sl, (p_sub, g_end) in sorted(piece_slot_plan.items()):
        if p_sub is None:
            continue
        fi = int(all_strided[sl])
        if g_end - fi <= cfg.chunk_size:
            p_commit[sl] = True
        p_slots.append(sl)
        p_caps.append(render_critic_caption(_task_for_frame(tr, fi, cfg.task), p_sub))

    with torch.no_grad():
        for st in range(0, len(p_slots), batch_size):
            en = min(st + batch_size, len(p_slots))
            sl_batch = p_slots[st:en]
            picks = [(root_idx, int(all_strided[s])) for s in sl_batch]
            b = dataset.build_batch_from_picks(picks, device=device, training=False)
            txt = caption_cache.encode_batch(p_caps[st:en], device)
            omem = critic.observe({**txt, **b["obs"]})
            omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)
            ev_p = critic.evaluate_actions(omem_f32, b["norm_actions"].float(), valid_steps=None)
            v_piece_cf[sl_batch] = ev_p["v"].float().cpu().numpy()
            q_piece_cf[sl_batch] = ev_p["q_lcb"].float().cpu().numpy()

    # 4. Aggregate Causal Calibration & Counterfactual Evolution Metrics (strictly on valid anchors)
    fin = is_valid_anchor & np.isfinite(rtg_orig) & np.isfinite(q_orig)
    if int(fin.sum()) >= 3 and float(np.std(q_orig[fin])) > 1.0e-8 and float(np.std(rtg_orig[fin])) > 1.0e-8:
        corr_rtg = float(np.corrcoef(q_orig[fin], rtg_orig[fin])[0, 1])
    else:
        corr_rtg = 0.0
    fin_or = is_valid_anchor & np.isfinite(rtg_orig) & np.isfinite(q_oracle)
    if int(fin_or.sum()) >= 3 and float(np.std(q_oracle[fin_or])) > 1.0e-8 and float(np.std(rtg_orig[fin_or])) > 1.0e-8:
        corr_rtg_oracle = float(np.corrcoef(q_oracle[fin_or], rtg_orig[fin_or])[0, 1])
    else:
        corr_rtg_oracle = 0.0
    mae_rtg = float(np.mean(np.abs(q_orig[fin] - rtg_orig[fin]))) if np.any(fin) else float("nan")

    sw_valid = is_valid_anchor & is_coord_switched & np.isfinite(q_coord_cf) & np.isfinite(q_coord_pinned_orig)
    coord_pinned_gaps = (q_coord_pinned_orig - q_coord_cf)[sw_valid]
    coord_oper_gaps = (q_orig - q_coord_cf)[sw_valid]
    verb_lift_gaps = (q_orig - q_coord_pinned_orig)[is_valid_anchor & is_post_move_stage & np.isfinite(q_coord_pinned_orig)]
    piece_gaps = (q_orig - q_piece_cf)[is_valid_anchor & p_commit & np.isfinite(q_piece_cf)]

    # Headline counterfactual collapse strictly uses verb-controlled coordinate + piece gaps (immune to verb priors!)
    pure_cf_gaps = (
        np.concatenate([coord_pinned_gaps, piece_gaps])
        if (len(coord_pinned_gaps) + len(piece_gaps)) > 0
        else np.zeros(0, dtype=np.float32)
    )

    adv_orig = q_orig - v_orig
    adv_coord = q_coord_cf - v_coord_cf
    adv_piece = q_piece_cf - v_piece_cf
    adv_gaps = np.concatenate(
        [
            (adv_orig - adv_coord)[sw_valid & np.isfinite(adv_coord)],
            (adv_orig - adv_piece)[is_valid_anchor & p_commit & np.isfinite(adv_piece)],
        ]
    )
    term_drops = (q_orig - q_oracle)[is_terminal_window & np.isfinite(q_oracle)]

    return {
        "metrics": {
            "val_rtg_corr": corr_rtg,
            "val_rtg_corr_oracle_valid_steps": corr_rtg_oracle,
            "val_rtg_mae": mae_rtg,
            "val_cf_collapse_gap": float(np.mean(pure_cf_gaps)) if len(pure_cf_gaps) else 0.0,
            "val_cf_coord_gap": float(np.mean(coord_pinned_gaps)) if len(coord_pinned_gaps) else 0.0,
            "val_cf_coord_pinned_gap": float(np.mean(coord_pinned_gaps)) if len(coord_pinned_gaps) else 0.0,
            "val_cf_coord_operational_gap": float(np.mean(coord_oper_gaps)) if len(coord_oper_gaps) else 0.0,
            "val_verb_lift_gap": float(np.mean(verb_lift_gaps)) if len(verb_lift_gaps) else 0.0,
            "val_cf_piece_gap": float(np.mean(piece_gaps)) if len(piece_gaps) else 0.0,
            "val_cf_advantage_gap": float(np.mean(adv_gaps)) if len(adv_gaps) else 0.0,
            "oracle_mask_terminal_drop": float(np.mean(term_drops)) if len(term_drops) else 0.0,
            "mean_coord_swap_steer_mm": float(np.mean(swap_vs_orig_tip_mm[sw_valid])) if np.any(sw_valid) else 0.0,
            "num_strided_frames": int(is_valid_anchor.sum()),
        },
        "stream": {
            "frames": all_strided,
            "time_s": all_strided.astype(np.float32) / float(cfg.fps),
            "rtg_orig": rtg_orig,
            "v_orig": v_orig,
            "q_orig": q_orig,
            "q_oracle": q_oracle,
            "adv_orig": adv_orig,
            "delta_q_orig": delta_q_orig,
            "tip_shift_orig_mm": tip_shift_orig_mm,
            "rtg_coord_cf": rtg_coord_cf,
            "v_coord_cf": v_coord_cf,
            "q_coord_cf": q_coord_cf,
            "q_coord_pinned_orig": q_coord_pinned_orig,
            "v_piece_cf": v_piece_cf,
            "q_piece_cf": q_piece_cf,
            "is_coord_switched": is_coord_switched,
            "swap_vs_orig_tip_mm": swap_vs_orig_tip_mm,
            "cur_pos_deg": cur_pos_deg,
            "tips_init_m": tips_init_m,
            "tips_prop_orig_m": tips_prop_orig_m,
            "tips_prop_swap_m": tips_prop_swap_m,
            "target_true_m": target_true_m,
            "target_swap_m": target_swap_m,
            "subtasks_orig": subtasks_orig,
            "subtasks_coord_cf": subtasks_coord_cf,
            "unit_labels": unit_labels,
        },
    }


# ── Quantitative Tests T1b, T2, T3, T4 & Suppression Diagnostics ─────────────


def _apply_smooth_ik_offset(
    arm: Arm,
    good_cmds_np: np.ndarray,
    cur_pos_np: np.ndarray,
    offset_xyz_m: np.ndarray,
    *,
    ramp_frames: float = 12.0,
    ik_iters: int = 25,
) -> np.ndarray:
    """Apply a smooth 0.4 s ramped 3D world-frame fingertip offset via damped-least-squares IK."""
    b, t_len, _ = good_cmds_np.shape
    out = good_cmds_np.copy()
    ramp = np.minimum(np.arange(1, t_len + 1, dtype=np.float64) / max(ramp_frames, 1.0), 1.0)
    for i in range(b):
        seed_q = cur_pos_np[i].copy()
        for k in range(t_len):
            tip, app, jaw = arm.gripper.fk(out[i, k])
            q_ik = arm.gripper.ik(seed_q, tip + ramp[k] * offset_xyz_m, app, jaw, iters=ik_iters)
            out[i, k, :6] = q_ik
            seed_q[:6] = q_ik
    return out


def run_do_no_harm_and_paired_recovery_tests(
    critic: Flux3TwinCritic,
    dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    arm: Arm,
    landmarks: list[UnitLandmark],
    cfg: Flux3CriticConfig,
    device: torch.device,
    *,
    root_idx: int = 0,
    num_clean_anchors: int = 16,
    num_fault_anchors: int = 12,
    ik_offset_m: float = 0.016,
) -> dict[str, Any]:
    """T1b (fixed-s,c action ranking), T2 (cross-track tube drift), and T3 (paired +-IK & +-gripper recovery)."""
    r_data = dataset.roots[root_idx]
    tr = r_data.transitions
    q01, q99 = dataset.action_q01.to(device), dataset.action_q99.to(device)
    kernel = build_zero_pinned_sobolev_kernel(
        cfg.chunk_size, cfg.proposal.sobolev_vel_frames, cfg.proposal.sobolev_acc_frames, device=device
    )

    interior_move_carry = np.zeros(tr.num_frames, dtype=bool)
    for u in landmarks:
        if u.move_span is not None:
            m_lo, m_hi = u.move_span
            safe_hi = m_hi - int(cfg.chunk_size + round(0.5 * cfg.fps))
            if safe_hi > m_lo:
                interior_move_carry[m_lo:safe_hi] = True

    clean_pool = np.flatnonzero(
        tr.valid_anchor & (~tr.is_terminal) & (~tr.annot_mistake) & tr.annot_quality_high & (tr.chunk_valid_steps == cfg.chunk_size)
    )
    if len(clean_pool) < 4:
        clean_pool = np.flatnonzero(tr.valid_anchor & (~tr.is_terminal) & (~tr.annot_mistake))
    clean_frames = _evenly_spaced_indices(clean_pool, num_clean_anchors)
    b_clean = dataset.build_batch_from_picks([(root_idx, f) for f in clean_frames], device=device, training=False)
    with torch.no_grad():
        omem_clean = critic.observe({**caption_cache.encode_batch(b_clean["captions"], device), **b_clean["obs"]})
        omem_clean_f32 = ObsMemory(omem_clean.tokens.float(), omem_clean.pe, omem_clean.lengths, omem_clean.mask)

    res_clean = propose_improved_actions(
        critic, omem_clean_f32, b_clean["norm_actions"], b_clean["current_pos_deg"], q01, q99,
        cfg=cfg, valid_steps=None,
    )
    snr_clean = raw_vs_sobolev_cosine(res_clean.grad_phys_weighted, kernel, None).cpu().numpy()

    tube_drifts_mm: list[float] = []
    raw_tip_drifts_mm: list[float] = []
    grip_drifts_deg: list[float] = []
    pathology_records: list[dict[str, Any]] = []

    for i, f_idx in enumerate(clean_frames):
        ic = b_clean["commands_deg"][i].cpu().numpy()
        pc = res_clean.proposed_commands_deg[i].cpu().numpy()
        ti = fk_tip_trajectory(arm, ic)
        tp = fk_tip_trajectory(arm, pc)
        tube_drifts_mm.append(cross_track_tube_drift_mm(tp, ti))
        raw_tip_drifts_mm.append(float(np.max(np.linalg.norm(tp - ti, axis=-1)) * 1000.0))
        grip_drifts_deg.append(float(np.max(np.abs(pc[:, 6] - ic[:, 6]))))
        pathology_records.append(
            evaluate_proposal_pathology(ic, pc, ti, tp, is_interior_move_carry=bool(interior_move_carry[f_idx]))
        )

    precision_pool = np.flatnonzero(
        tr.valid_anchor
        & (~tr.annot_mistake)
        & (tr.chunk_valid_steps == cfg.chunk_size)
        & np.isin(tr.stage_code, [1, 2])
    )
    if len(precision_pool) == 0:
        precision_pool = np.flatnonzero(tr.valid_anchor)
    fault_frames = _evenly_spaced_indices(precision_pool, num_fault_anchors)
    b_fault = dataset.build_batch_from_picks([(root_idx, f) for f in fault_frames], device=device, training=False)
    with torch.no_grad():
        omem_fault = critic.observe({**caption_cache.encode_batch(b_fault["captions"], device), **b_fault["obs"]})
        omem_fault_f32 = ObsMemory(omem_fault.tokens.float(), omem_fault.pe, omem_fault.lengths, omem_fault.mask)
        q_true_instate = critic.evaluate_actions(
            omem_fault_f32, b_fault["norm_actions"].float(), valid_steps=None
        )["q_lcb"].float().cpu().numpy()

    good_np = b_fault["commands_deg"].cpu().numpy()
    cur_np = b_fault["current_pos_deg"].cpu().numpy()
    good_tips = [fk_tip_trajectory(arm, good_np[i]) for i in range(len(fault_frames))]

    ik_dirs = {
        "+x": np.array([+ik_offset_m, 0.0, 0.0], dtype=np.float64),
        "-x": np.array([-ik_offset_m, 0.0, 0.0], dtype=np.float64),
        "+y": np.array([0.0, +ik_offset_m, 0.0], dtype=np.float64),
        "-y": np.array([0.0, -ik_offset_m, 0.0], dtype=np.float64),
    }
    instate_q_diffs: list[float] = []
    ik_cos_by_dir: dict[str, np.ndarray] = {}
    ik_err_red_mm: list[float] = []
    snr_fault_list: list[np.ndarray] = [snr_clean]

    for d_name, d_vec in ik_dirs.items():
        corrupt_np = _apply_smooth_ik_offset(arm, good_np, cur_np, d_vec)
        corrupt_t = torch.from_numpy(corrupt_np).to(device=device, dtype=torch.float32)
        corrupt_norm = commands_to_normalized_anchor_chunk(
            corrupt_t, b_fault["current_pos_deg"], q01, q99,
            absolute_dims=cfg.delta_absolute_dims, clip=cfg.normalization_clip,
        )
        res_d = propose_improved_actions(
            critic, omem_fault_f32, corrupt_norm, b_fault["current_pos_deg"], q01, q99,
            cfg=cfg, valid_steps=None,
        )
        snr_fault_list.append(raw_vs_sobolev_cosine(res_d.grad_phys_weighted, kernel, None).cpu().numpy())
        q_corrupt = res_d.q_lcb_init.float().cpu().numpy()
        instate_q_diffs.extend((q_true_instate - q_corrupt).tolist())

        dir_cos = np.zeros(len(fault_frames), dtype=np.float32)
        for i, f_idx in enumerate(fault_frames):
            tb = fk_tip_trajectory(arm, corrupt_np[i])
            ta = fk_tip_trajectory(arm, res_d.proposed_commands_deg[i].cpu().numpy())
            tg = good_tips[i]
            v_rec = (tg - tb).reshape(-1)
            v_prop = (ta - tb).reshape(-1)
            denom = float(np.linalg.norm(v_rec) * np.linalg.norm(v_prop))
            dir_cos[i] = float(np.dot(v_prop, v_rec) / denom) if denom > 1.0e-9 else 0.0
            err_before = float(np.mean(np.linalg.norm(tb - tg, axis=-1)) * 1000.0)
            err_after = float(np.mean(np.linalg.norm(ta - tg, axis=-1)) * 1000.0)
            ik_err_red_mm.append(err_before - err_after)
            pathology_records.append(
                evaluate_proposal_pathology(
                    corrupt_np[i], res_d.proposed_commands_deg[i].cpu().numpy(), tb, ta,
                    is_interior_move_carry=bool(interior_move_carry[f_idx]),
                )
            )
        ik_cos_by_dir[d_name] = dir_cos

    both_x_pos = (ik_cos_by_dir["+x"] > 0.0) & (ik_cos_by_dir["-x"] > 0.0)
    both_y_pos = (ik_cos_by_dir["+y"] > 0.0) & (ik_cos_by_dir["-y"] > 0.0)
    all_ik_cos = np.concatenate(list(ik_cos_by_dir.values()))

    carry_pool = np.flatnonzero(tr.valid_anchor & (~tr.annot_mistake) & (tr.stage_code == 2))
    open_jaw_pool = np.flatnonzero(
        tr.valid_anchor
        & (~tr.annot_mistake)
        & np.isin(tr.stage_code, [0, 1, 3])
        & (r_data.commands_raw[:, 6] < -35.0)
    )
    carry_frames = _evenly_spaced_indices(carry_pool, min(6, max(len(carry_pool), 1)))
    open_frames = _evenly_spaced_indices(open_jaw_pool, min(6, max(len(open_jaw_pool), 1)))
    grip_cos_list: list[float] = []

    for g_frames, delta_deg in ((carry_frames, -45.0), (open_frames, +45.0)):
        if not g_frames:
            continue
        bg = dataset.build_batch_from_picks([(root_idx, f) for f in g_frames], device=device, training=False)
        with torch.no_grad():
            omg = critic.observe({**caption_cache.encode_batch(bg["captions"], device), **bg["obs"]})
            omg_f32 = ObsMemory(omg.tokens.float(), omg.pe, omg.lengths, omg.mask)
        g_corrupt = bg["commands_deg"].clone()
        g_corrupt[:, :, 6] = torch.clamp(bg["commands_deg"][:, :, 6] + float(delta_deg), min=-270.0, max=0.0)
        actual_shift = (bg["commands_deg"][:, :, 6] - g_corrupt[:, :, 6]).abs().mean(dim=-1)
        g_norm = commands_to_normalized_anchor_chunk(
            g_corrupt, bg["current_pos_deg"], q01, q99,
            absolute_dims=cfg.delta_absolute_dims, clip=cfg.normalization_clip,
        )
        res_g = propose_improved_actions(
            critic, omg_f32, g_norm, bg["current_pos_deg"], q01, q99, cfg=cfg, valid_steps=None
        )
        diff_true = bg["commands_deg"][:, :, 6] - g_corrupt[:, :, 6]
        diff_prop = res_g.proposed_commands_deg[:, :, 6] - g_corrupt[:, :, 6]
        cos_g = torch.nn.functional.cosine_similarity(diff_prop, diff_true, dim=-1).cpu().numpy()
        for idx_g in range(len(g_frames)):
            if float(actual_shift[idx_g].item()) >= 5.0:
                grip_cos_list.append(float(cos_g[idx_g]))

    pooled_rec_cos = np.concatenate([all_ik_cos, np.asarray(grip_cos_list, dtype=np.float32)]) if grip_cos_list else all_ik_cos
    all_snr = np.concatenate(snr_fault_list)
    instate_arr = np.asarray(instate_q_diffs, dtype=np.float32)

    return {
        "instate": {
            "instate_action_win_rate": float(np.mean(instate_arr > 0.0)) if len(instate_arr) else 0.0,
            "instate_mean_q_gap": float(np.mean(instate_arr)) if len(instate_arr) else 0.0,
            "q_diffs": instate_arr.tolist(),
        },
        "do_no_harm": {
            "clean_tube_drift_med_mm": float(np.median(tube_drifts_mm)) if tube_drifts_mm else 0.0,
            "clean_tube_drift_p90_mm": float(np.quantile(tube_drifts_mm, 0.90)) if tube_drifts_mm else 0.0,
            "clean_raw_tip_drift_med_mm": float(np.median(raw_tip_drifts_mm)) if raw_tip_drifts_mm else 0.0,
            "clean_gripper_drift_med_deg": float(np.median(grip_drifts_deg)) if grip_drifts_deg else 0.0,
            "tube_drifts_mm": tube_drifts_mm,
        },
        "paired_recovery": {
            "paired_recovery_cos_pos": float(np.mean(pooled_rec_cos > 0.0)) if len(pooled_rec_cos) else 0.0,
            "paired_ik_cos_pos": float(np.mean(all_ik_cos > 0.0)) if len(all_ik_cos) else 0.0,
            "paired_ik_both_signs_pos": float(0.5 * (np.mean(both_x_pos) + np.mean(both_y_pos))),
            "paired_ik_mean_cos": float(np.mean(all_ik_cos)) if len(all_ik_cos) else 0.0,
            "paired_ik_err_reduction_mm": float(np.mean(ik_err_red_mm)) if ik_err_red_mm else 0.0,
            "paired_gripper_cos_pos": float(np.mean(np.asarray(grip_cos_list) > 0.0)) if grip_cos_list else 0.0,
            "ik_cosines": all_ik_cos.tolist(),
            "gripper_cosines": grip_cos_list,
        },
        "integrity": {
            "grad_snr_cos": float(np.median(all_snr)) if len(all_snr) else 0.0,
            "pathology_records": pathology_records,
        },
    }


def run_pairwise_subtask_steering_test(
    critic: Flux3TwinCritic,
    dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    arm: Arm,
    landmarks: list[UnitLandmark],
    cfg: Flux3CriticConfig,
    device: torch.device,
    *,
    root_idx: int = 0,
    anchors_per_unit: int = 2,
    min_target_sep_m: float = 0.014,
    min_shift_mm: float = 3.0,
) -> dict[str, Any]:
    """T4a: Calibration-free pairwise differential steering against exact future-unit 3D FK landmarks."""
    r_data = dataset.roots[root_idx]
    tr = r_data.transitions
    q01, q99 = dataset.action_q01.to(device), dataset.action_q99.to(device)
    kernel = build_zero_pinned_sobolev_kernel(
        cfg.chunk_size, cfg.proposal.sobolev_vel_frames, cfg.proposal.sobolev_acc_frames, device=device
    )

    by_ep: dict[int, list[UnitLandmark]] = {}
    for u in landmarks:
        by_ep.setdefault(u.recording_episode, []).append(u)

    eval_specs: list[tuple[int, str, list[tuple[str, np.ndarray, bool]]]] = []
    all_caps_needed: set[str] = set()

    for _, ep_units in sorted(by_ep.items()):
        placed_boxes_so_far: list[tuple[int, tuple[int, int, int, int]]] = []
        for idx_u, u in enumerate(ep_units):
            if u.approach_span is not None:
                a_lo, a_hi = u.approach_span
                a_pool = np.array(
                    [f for f in range(a_lo, a_hi) if tr.valid_anchor[f] and tr.chunk_valid_steps[f] == cfg.chunk_size],
                    dtype=np.int32,
                )
                a_picks = _evenly_spaced_indices(a_pool, anchors_per_unit)
                piece_targets: list[tuple[str, np.ndarray, bool]] = []
                if u.from_table and u.approach_subtask and u.grasp_tip_m is not None:
                    piece_targets.append((u.approach_subtask, u.grasp_tip_m[:2].copy(), False))
                seen_p: set[str] = {u.piece}
                for lu in ep_units[idx_u + 1 :]:
                    if lu.from_table and lu.piece not in seen_p and lu.grasp_tip_m is not None:
                        sub_txt = lu.approach_subtask or (
                            "approach " + str(lu.grasp_subtask)[len("grasp ") :] if lu.grasp_subtask else None
                        )
                        if sub_txt:
                            seen_p.add(lu.piece)
                            piece_targets.append((sub_txt, lu.grasp_tip_m[:2].copy(), True))
                if len(piece_targets) >= 2:
                    for f_i in a_picks:
                        t_str = _task_for_frame(tr, f_i, cfg.task)
                        rendered = [(render_critic_caption(t_str, s), xy, sw) for (s, xy, sw) in piece_targets]
                        for c_txt, _, _ in rendered:
                            all_caps_needed.add(c_txt)
                        eval_specs.append((f_i, "piece", rendered))

            if u.move_span is not None and u.placed and u.release_tip_m is not None:
                m_lo, m_hi = u.move_span
                m_pool = np.array(
                    [f for f in range(m_lo, m_hi) if tr.valid_anchor[f] and tr.chunk_valid_steps[f] == cfg.chunk_size],
                    dtype=np.int32,
                )
                m_picks = _evenly_spaced_indices(m_pool, anchors_per_unit)
                coord_targets: list[tuple[str, np.ndarray, bool]] = []
                if u.move_subtask:
                    coord_targets.append((u.move_subtask, u.release_tip_m[:2].copy(), False))
                for lu in ep_units[idx_u + 1 :]:
                    if not lu.placed or lu.release_tip_m is None or lu.target_box is None:
                        continue
                    if lu.layer_clause:
                        support_exists = any(
                            _center_dist(prev_bx, lu.target_box) < 3.0 for _, prev_bx in placed_boxes_so_far
                        )
                        if not support_exists:
                            continue
                    if not lu.layer_clause and any(
                        _center_dist(prev_bx, lu.target_box) < 1.5 for _, prev_bx in placed_boxes_so_far
                    ):
                        continue
                    rewritten = format_move_to_landmark(u.piece, lu)
                    if rewritten:
                        coord_targets.append((rewritten, lu.release_tip_m[:2].copy(), True))
                if len(coord_targets) >= 2:
                    for f_i in m_picks:
                        t_str = _task_for_frame(tr, f_i, cfg.task)
                        rendered = [(render_critic_caption(t_str, s), xy, sw) for (s, xy, sw) in coord_targets]
                        for c_txt, _, _ in rendered:
                            all_caps_needed.add(c_txt)
                        eval_specs.append((f_i, "coord", rendered))

            if u.placed and u.target_box is not None:
                placed_boxes_so_far.append((u.chained_index, u.target_box))

    if not eval_specs:
        return {
            "pairwise_steer_xy_cos_pos": 0.0,
            "pairwise_steer_mean_xy_cos": 0.0,
            "swapped_only_xy_cos_pos": 0.0,
            "piece_steer_xy_cos_pos": 0.0,
            "coord_steer_xy_cos_pos": 0.0,
            "mean_shift_mm": 0.0,
            "num_pairs": 0,
            "cosines": [],
            "pathology_records": [],
            "snrs": [],
        }

    caption_cache.warm_and_offload(all_caps_needed, device=device)

    flat_picks: list[tuple[int, int]] = []
    flat_caps: list[str] = []
    spec_slices: list[tuple[int, int]] = []
    for f_i, _, targets in eval_specs:
        s0 = len(flat_picks)
        for cap_txt, _, _ in targets:
            flat_picks.append((root_idx, f_i))
            flat_caps.append(cap_txt)
        spec_slices.append((s0, len(flat_picks)))

    end_tips_xy_m = np.zeros((len(flat_picks), 2), dtype=np.float64)
    pathology_records: list[dict[str, Any]] = []
    snrs: list[float] = []

    batch_sz = 24
    for st in range(0, len(flat_picks), batch_sz):
        en = min(st + batch_sz, len(flat_picks))
        b = dataset.build_batch_from_picks(flat_picks[st:en], device=device, training=False)
        with torch.no_grad():
            txt = caption_cache.encode_batch(flat_caps[st:en], device)
            omem = critic.observe({**txt, **b["obs"]})
            omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)
        res = propose_improved_actions(
            critic, omem_f32, b["norm_actions"], b["current_pos_deg"], q01, q99,
            cfg=cfg, valid_steps=None,
        )
        snrs.extend(raw_vs_sobolev_cosine(res.grad_phys_weighted, kernel, None).cpu().numpy().tolist())
        for k_i in range(en - st):
            ic = b["commands_deg"][k_i].cpu().numpy()
            pc = res.proposed_commands_deg[k_i].cpu().numpy()
            ti = fk_tip_trajectory(arm, ic)
            tp = fk_tip_trajectory(arm, pc)
            tail = min(10, len(tp))
            end_tips_xy_m[st + k_i] = np.mean(tp[-tail:, :2], axis=0)
            pathology_records.append(evaluate_proposal_pathology(ic, pc, ti, tp, is_interior_move_carry=False))

    all_cos: list[float] = []
    all_aligned: list[bool] = []
    swapped_only_aligned: list[bool] = []
    piece_aligned: list[bool] = []
    coord_aligned: list[bool] = []
    shifts_mm: list[float] = []

    for (_, kind, targets), (s0, s1) in zip(eval_specs, spec_slices, strict=True):
        tips_grp = end_tips_xy_m[s0:s1]
        n_t = len(targets)
        for a_i in range(n_t):
            for b_i in range(a_i + 1, n_t):
                p_vec = targets[a_i][1] - targets[b_i][1]
                p_dist = float(np.linalg.norm(p_vec))
                if p_dist < min_target_sep_m:
                    continue
                d_tip = tips_grp[a_i] - tips_grp[b_i]
                shift_mm = float(np.linalg.norm(d_tip) * 1000.0)
                cos_val = float(np.dot(d_tip, p_vec) / (np.linalg.norm(d_tip) * p_dist)) if shift_mm > 1.0e-4 else 0.0
                aligned = bool((cos_val > 0.0) and (shift_mm >= min_shift_mm))
                all_cos.append(cos_val)
                all_aligned.append(aligned)
                shifts_mm.append(shift_mm)
                if targets[a_i][2] and targets[b_i][2]:
                    swapped_only_aligned.append(aligned)
                if kind == "piece":
                    piece_aligned.append(aligned)
                else:
                    coord_aligned.append(aligned)

    return {
        "pairwise_steer_xy_cos_pos": float(np.mean(all_aligned)) if all_aligned else 0.0,
        "pairwise_steer_mean_xy_cos": float(np.mean(all_cos)) if all_cos else 0.0,
        "swapped_only_xy_cos_pos": float(np.mean(swapped_only_aligned)) if swapped_only_aligned else (
            float(np.mean(all_aligned)) if all_aligned else 0.0
        ),
        "piece_steer_xy_cos_pos": float(np.mean(piece_aligned)) if piece_aligned else 0.0,
        "coord_steer_xy_cos_pos": float(np.mean(coord_aligned)) if coord_aligned else 0.0,
        "mean_shift_mm": float(np.mean(shifts_mm)) if shifts_mm else 0.0,
        "num_pairs": len(all_aligned),
        "cosines": all_cos,
        "pathology_records": pathology_records,
        "snrs": snrs,
    }


def run_suppression_and_sensitivity_diagnostics(
    critic: Flux3TwinCritic,
    dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    arm: Arm,
    cfg: Flux3CriticConfig,
    device: torch.device,
    *,
    instate_ik_q_gap: float = 0.0,
    root_idx: int = 0,
    num_diag_anchors: int = 24,
) -> dict[str, Any]:
    """Quantify why action proposals were suppressed and what ``Q_phi`` actually responds to."""
    tr = dataset.roots[root_idx].transitions
    pool = np.flatnonzero(tr.valid_anchor & (tr.chunk_valid_steps == cfg.chunk_size))
    if len(pool) < 4:
        pool = np.flatnonzero(tr.valid_anchor)
    diag_frames = _evenly_spaced_indices(pool, num_diag_anchors)

    b = dataset.build_batch_from_picks([(root_idx, f) for f in diag_frames], device=device, training=False)
    q01, q99 = dataset.action_q01.to(device), dataset.action_q99.to(device)
    centers = value_bin_centers(cfg, device)

    with torch.no_grad():
        txt = caption_cache.encode_batch(b["captions"], device)
        omem = critic.observe({**txt, **b["obs"]})
        omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)

        vlog = critic.predict_v_logits(omem_f32, target=False).float()
        v_probs = vlog.softmax(dim=-1)
        v_exp = expected_value(vlog, centers)
        v_std = torch.sqrt((v_probs * (centers[None, :] - v_exp[:, None]).square()).sum(dim=-1) + 1.0e-12)
        v_range = vlog.max(dim=-1).values - vlog.min(dim=-1).values

        a_orig = b["norm_actions"].float()
        roll_k = max(len(diag_frames) // 3, 1)
        a_shuf = a_orig.roll(roll_k, dims=0)

        dz_a = critic.q1_head(omem_f32, a_orig, valid_steps=None, v_logits=None).float()
        dz_shuf = critic.q1_head(omem_f32, a_shuf, valid_steps=None, v_logits=None).float()
        dz_l1 = float((dz_a - dz_shuf).abs().mean().item())
        raw_q_a = expected_value(dz_a, centers)
        raw_q_shuf = expected_value(dz_shuf, centers)
        raw_q_abs = float((raw_q_a - raw_q_shuf).abs().mean().item())

        q_a = critic.evaluate_actions(omem_f32, a_orig, valid_steps=None)["q_lcb"].float()
        q_shuf = critic.evaluate_actions(omem_f32, a_shuf, valid_steps=None)["q_lcb"].float()
        res_q_abs = float((q_a - q_shuf).abs().mean().item())
        shuf_q_gap = float((q_a - q_shuf).mean().item())

        # Half-speed time-dilation test at fixed (s_t, c_t)
        h_len = cfg.chunk_size
        half_h = max(h_len // 2, 1)
        t_grid = torch.linspace(0.0, float(half_h - 1), h_len, device=device)
        lo_i = t_grid.floor().long()
        hi_i = torch.clamp(lo_i + 1, max=half_h - 1)
        w_i = (t_grid - lo_i.float()).view(1, h_len, 1)
        first_half = b["commands_deg"][:, :half_h, :]
        stretched_cmds = (1.0 - w_i) * first_half[:, lo_i, :] + w_i * first_half[:, hi_i, :]
        a_half = commands_to_normalized_anchor_chunk(
            stretched_cmds,
            b["current_pos_deg"],
            q01,
            q99,
            absolute_dims=cfg.delta_absolute_dims,
            clip=cfg.normalization_clip,
        )
        q_half = critic.evaluate_actions(omem_f32, a_half.float(), valid_steps=None)["q_lcb"].float()
        moving_mask = (first_half[:, -1, :6] - b["current_pos_deg"][:, :6]).abs().max(dim=-1).values >= 1.0
        if bool(moving_mask.any()):
            half_speed_gap = float((q_a[moving_mask] - q_half[moving_mask]).mean().item())
        else:
            half_speed_gap = float((q_a - q_half).mean().item())

    # Resurfaced proposal vs Legacy suppressed gate (0.015)
    res_resurf = propose_improved_actions(
        critic, omem_f32, b["norm_actions"], b["current_pos_deg"], q01, q99, cfg=cfg, valid_steps=None
    )
    legacy_pcfg = ProposalConfig(
        arm_trust_rms_deg=3.0,
        gripper_trust_rms_deg=8.0,
        arm_grad_gate_norm=0.015,
        gripper_grad_gate_norm=0.015,
        num_ascent_steps=1,
    )
    res_legacy = propose_improved_actions(
        critic,
        omem_f32,
        b["norm_actions"],
        b["current_pos_deg"],
        q01,
        q99,
        cfg=cfg,
        proposal_cfg=legacy_pcfg,
        valid_steps=None,
    )

    cos_norm = torch.nn.functional.cosine_similarity(
        b["norm_actions"].float().flatten(1),
        res_resurf.grad_norm_space.float().flatten(1),
        dim=1,
    ).cpu().numpy()
    anchor_phys = b["commands_deg"].float() - b["current_pos_deg"].float()[:, None, :]
    cos_phys = torch.nn.functional.cosine_similarity(
        anchor_phys[:, :, :6].flatten(1),
        res_resurf.delta_commands_deg[:, :, :6].float().flatten(1),
        dim=1,
    ).cpu().numpy()

    leg_shifts, res_shifts, tip_dz_mm = [], [], []
    for i in range(len(diag_frames)):
        ti = fk_tip_trajectory(arm, res_resurf.init_commands_deg[i].cpu().numpy())
        tl = fk_tip_trajectory(arm, res_legacy.proposed_commands_deg[i].cpu().numpy())
        tr_p = fk_tip_trajectory(arm, res_resurf.proposed_commands_deg[i].cpu().numpy())
        leg_shifts.append(float(np.max(np.linalg.norm(tl - ti, axis=-1)) * 1000.0))
        res_shifts.append(float(np.max(np.linalg.norm(tr_p - ti, axis=-1)) * 1000.0))
        tip_dz_mm.append(float((tr_p[-1, 2] - ti[-1, 2]) * 1000.0))

    # Multi-scale un-gated trust-region sweep
    sweep_alphas = [0.25, 0.5, 1.0, 1.5, 2.5, 4.0]
    sweep_sub = min(len(diag_frames), 12)
    om_sub = ObsMemory(omem_f32.tokens[:sweep_sub], omem_f32.pe[:sweep_sub] if omem_f32.pe.shape[0] > 1 else omem_f32.pe, omem_f32.lengths, omem_f32.mask[:sweep_sub] if omem_f32.mask is not None else None)
    sweep_mm_list: list[float] = []
    sweep_dq_list: list[float] = []
    for alpha in sweep_alphas:
        pc_a = ProposalConfig(
            arm_trust_rms_deg=float(alpha),
            gripper_trust_rms_deg=float(alpha * (8.0 / 1.5)),
            arm_grad_gate_norm=0.0,
            gripper_grad_gate_norm=0.0,
            num_ascent_steps=1,
        )
        r_a = propose_improved_actions(
            critic,
            om_sub,
            b["norm_actions"][:sweep_sub],
            b["current_pos_deg"][:sweep_sub],
            q01,
            q99,
            cfg=cfg,
            proposal_cfg=pc_a,
            valid_steps=None,
        )
        sh_a = []
        for i in range(sweep_sub):
            ti = fk_tip_trajectory(arm, r_a.init_commands_deg[i].cpu().numpy())
            ta = fk_tip_trajectory(arm, r_a.proposed_commands_deg[i].cpu().numpy())
            sh_a.append(float(np.max(np.linalg.norm(ta - ti, axis=-1)) * 1000.0))
        sweep_mm_list.append(float(np.median(sh_a)) if sh_a else 0.0)
        sweep_dq_list.append(float((r_a.q_lcb_proposed - r_a.q_lcb_init).mean().item()))

    g_phys_np = res_resurf.grad_phys_weighted.float().cpu().numpy()  # (B, T, 7)
    mean_signed = np.mean(g_phys_np, axis=0)
    per_joint_e = np.sum(np.square(g_phys_np), axis=(0, 1))
    energy_share = per_joint_e / max(float(np.sum(per_joint_e)), 1.0e-12)

    leg_gate_med = float(res_legacy.arm_gate.median().item())
    res_gate_med = float(res_resurf.arm_gate.median().item())
    arm_knorm_med = (
        float(res_resurf.arm_k_norm.median().item())
        if res_resurf.arm_k_norm is not None
        else 0.0
    )

    return {
        "cos_a0_grad_norm_mean": float(np.mean(cos_norm)) if len(cos_norm) else 0.0,
        "cos_anchor_delta_mean": float(np.mean(cos_phys)) if len(cos_phys) else 0.0,
        "cos_a0_grad_norm_list": cos_norm.tolist(),
        "cos_anchor_delta_list": cos_phys.tolist(),
        "v_logit_range_mean": float(v_range.mean().item()),
        "v_dist_std_mean": float(v_std.mean().item()),
        "dz_q_action_shuffle_l1": dz_l1,
        "raw_qhead_action_shuffle_abs": raw_q_abs,
        "residual_q_action_shuffle_abs": res_q_abs,
        "residual_attenuation_ratio": float(raw_q_abs / max(res_q_abs, 1.0e-6)),
        "instate_shuffle_q_gap": shuf_q_gap,
        "instate_half_speed_q_gap": half_speed_gap,
        "instate_ik_q_gap": float(instate_ik_q_gap),
        "arm_k_norm_med": arm_knorm_med,
        "legacy_arm_gate_med": leg_gate_med,
        "resurfaced_arm_gate_med": res_gate_med,
        "legacy_effective_rms_deg": 3.0 * leg_gate_med,
        "resurfaced_effective_rms_deg": float(cfg.proposal.arm_trust_rms_deg) * res_gate_med,
        "legacy_tip_shift_med_mm": float(np.median(leg_shifts)) if leg_shifts else 0.0,
        "resurfaced_tip_shift_med_mm": float(np.median(res_shifts)) if res_shifts else 0.0,
        "mean_tip_dz_mm": float(np.mean(tip_dz_mm)) if tip_dz_mm else 0.0,
        "trust_sweep_deg": sweep_alphas,
        "trust_sweep_shift_mm": sweep_mm_list,
        "trust_sweep_delta_q": sweep_dq_list,
        "mean_signed_grad_phys": mean_signed.tolist(),
        "joint_grad_energy_share": energy_share.tolist(),
    }


# ── Visual Artifacts: overview.png, 8 Fixed 2D Cards, 1 Synced 3D Plotly HTML ─


@dataclass
class AnchorVisualSpec:
    slot: int
    frame_idx: int
    label: str
    kind: str  # "approach" | "move"
    true_subtask: str
    swap_subtask: str | None
    p_true_m: np.ndarray | None
    p_swap_m: np.ndarray | None


def select_fixed_visual_anchors(
    root_data: PreparedRootData,
    landmarks: list[UnitLandmark],
    *,
    max_anchors: int = 8,
) -> list[AnchorVisualSpec]:
    """Deterministically pick up to 8 anchors (4 ``approach`` + 4 ``move`` across placed units ``u0..u3``)."""
    tr = root_data.transitions
    by_ep: dict[int, list[UnitLandmark]] = {}
    for u in landmarks:
        by_ep.setdefault(u.recording_episode, []).append(u)

    app_specs: list[AnchorVisualSpec] = []
    mov_specs: list[AnchorVisualSpec] = []

    for _, ep_units in sorted(by_ep.items()):
        placed_so_far: list[tuple[int, int, int, int]] = []
        for idx_u, u in enumerate(ep_units):
            if not u.placed:
                continue
            if u.approach_span is not None:
                a_lo, a_hi = u.approach_span
                valid_a = [f for f in range(a_lo, a_hi) if tr.valid_anchor[f]]
                if valid_a:
                    f_mid = valid_a[len(valid_a) // 2]
                    p_swap = None
                    sw_sub = None
                    for lu in ep_units[idx_u + 1 :]:
                        if lu.from_table and lu.piece != u.piece and lu.grasp_tip_m is not None:
                            sw_sub = lu.approach_subtask or (
                                "approach " + str(lu.grasp_subtask)[len("grasp ") :] if lu.grasp_subtask else None
                            )
                            p_swap = lu.grasp_tip_m
                            break
                    app_specs.append(
                        AnchorVisualSpec(
                            slot=0,
                            frame_idx=int(f_mid),
                            label=f"u{u.chained_index} approach ({u.piece})",
                            kind="approach",
                            true_subtask=u.approach_subtask or tr.subtasks_list[int(tr.subtask_index[f_mid])],
                            swap_subtask=sw_sub,
                            p_true_m=u.grasp_tip_m,
                            p_swap_m=p_swap,
                        )
                    )

            if u.move_span is not None:
                m_lo, m_hi = u.move_span
                valid_m = [f for f in range(m_lo, m_hi) if tr.valid_anchor[f]]
                if valid_m:
                    f_mid = valid_m[len(valid_m) // 3]
                    sw_move, p_swap_m = None, None
                    for lu in ep_units[idx_u + 1 :]:
                        if not lu.placed or lu.release_tip_m is None or lu.target_box is None:
                            continue
                        if lu.layer_clause and not any(_center_dist(pb, lu.target_box) < 3.0 for pb in placed_so_far):
                            continue
                        cand = format_move_to_landmark(u.piece, lu)
                        if cand and (u.release_tip_m is None or np.linalg.norm(lu.release_tip_m[:2] - u.release_tip_m[:2]) >= 0.012):
                            sw_move = cand
                            p_swap_m = lu.release_tip_m
                            break
                    if sw_move is None and u.cf_coord_move is not None:
                        sw_move = u.cf_coord_move
                        p_swap_m = u.cf_coord_tip_m
                    mov_specs.append(
                        AnchorVisualSpec(
                            slot=0,
                            frame_idx=int(f_mid),
                            label=f"u{u.chained_index} move ({u.piece})",
                            kind="move",
                            true_subtask=u.move_subtask or tr.subtasks_list[int(tr.subtask_index[f_mid])],
                            swap_subtask=sw_move,
                            p_true_m=u.release_tip_m,
                            p_swap_m=p_swap_m,
                        )
                    )
            if u.target_box is not None:
                placed_so_far.append(u.target_box)

    half = max_anchors // 2
    chosen = app_specs[:half] + mov_specs[: max_anchors - len(app_specs[:half])]
    if not chosen:
        fallback_pool = np.flatnonzero(tr.valid_anchor)
        for f_i in _evenly_spaced_indices(fallback_pool, min(max_anchors, len(fallback_pool))):
            chosen.append(
                AnchorVisualSpec(
                    slot=0,
                    frame_idx=f_i,
                    label=f"frame {f_i}",
                    kind="move",
                    true_subtask=tr.subtasks_list[int(tr.subtask_index[f_i])],
                    swap_subtask=None,
                    p_true_m=None,
                    p_swap_m=None,
                )
            )
    for idx_s, sp in enumerate(chosen):
        sp.slot = idx_s
    return chosen


# ── Dense 3D Keyframes: every subtask segment, ~1 anchor/s, 3 critic proposals each ─


@dataclass
class DenseTraceSpec:
    frame_idx: int
    subtask: str
    verb: str
    unit_label: str
    seg_pos: str  # "start" | "mid" | "end" position inside its subtask segment
    swap_subtask: str | None
    swap_kind: str | None  # "piece" | "coord" | None
    swap_target_m: np.ndarray | None


def select_dense_trace_frames(
    root_data: PreparedRootData,
    landmarks: list[UnitLandmark],
    *,
    anchors_per_second: float = 1.0,
    min_per_segment: int = 2,
    max_per_segment: int = 6,
    edge_frames: int = 4,
) -> list[DenseTraceSpec]:
    """Deterministic dense keyframes covering every subtask segment of every brick unit.

    Each contiguous subtask segment inside a chained brick episode gets
    ``clamp(round(duration_s * anchors_per_second), min, max)`` evenly spaced anchors
    (``edge_frames`` in from each boundary), so short ``grasp``/``release`` stages and long
    ``push in`` stages are both covered. The selection depends only on the val labels, so
    the same frames line up across checkpoints in ``compare_probes``.
    """
    tr = root_data.transitions
    unit_of = np.full(tr.num_frames, -1, dtype=np.int32)
    for k_u, u in enumerate(landmarks):
        unit_of[u.from_index : u.to_index] = k_u
    piece_tip_by_unit = {u.chained_index: u.grasp_tip_m for u in landmarks}

    specs: list[DenseTraceSpec] = []
    f = 0
    n = tr.num_frames
    while f < n:
        g = f
        while (
            g + 1 < n
            and tr.subtask_index[g + 1] == tr.subtask_index[f]
            and tr.recording_episode[g + 1] == tr.recording_episode[f]
            and unit_of[g + 1] == unit_of[f]
        ):
            g += 1
        seg_lo, seg_hi = f, g + 1
        f = g + 1
        k_u = int(unit_of[seg_lo])
        if k_u < 0:
            continue
        u = landmarks[k_u]
        pool = np.array(
            [x for x in range(seg_lo + edge_frames, max(seg_hi - edge_frames, seg_lo + edge_frames + 1)) if x < n and tr.valid_anchor[x]],
            dtype=np.int32,
        )
        if len(pool) == 0:
            continue
        dur_s = (seg_hi - seg_lo) / float(tr.fps)
        k = int(np.clip(round(dur_s * anchors_per_second), min_per_segment, max_per_segment))
        picks = _evenly_spaced_indices(pool, k)
        sub = tr.subtasks_list[int(tr.subtask_index[seg_lo])]
        try:
            verb = subtask_verb(sub)
        except ValueError:
            verb = sub.split(" ", 1)[0]

        swap_sub, swap_kind, swap_tip = None, None, None
        if verb == "approach" and u.cf_piece_approach:
            swap_sub, swap_kind, swap_tip = u.cf_piece_approach, "piece", piece_tip_by_unit.get(u.cf_piece_unit)
        elif verb == "grasp" and u.cf_piece_grasp:
            swap_sub, swap_kind, swap_tip = u.cf_piece_grasp, "piece", piece_tip_by_unit.get(u.cf_piece_unit)
        elif verb == "move" and u.cf_coord_move:
            swap_sub, swap_kind, swap_tip = u.cf_coord_move, "coord", u.cf_coord_tip_m

        for j, fr in enumerate(picks):
            pos = "start" if j == 0 else ("end" if j == len(picks) - 1 else "mid")
            specs.append(
                DenseTraceSpec(
                    frame_idx=int(fr),
                    subtask=sub,
                    verb=verb,
                    unit_label=f"u{u.chained_index} {u.piece}",
                    seg_pos=pos,
                    swap_subtask=swap_sub,
                    swap_kind=swap_kind,
                    swap_target_m=swap_tip,
                )
            )
    return specs


AMPLIFIED_TRUST_MULT = 3.0


def build_dense_trace_records(
    critic: Flux3TwinCritic,
    dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    arm: Arm,
    specs: list[DenseTraceSpec],
    rgb_by_frame: dict[int, dict[str, np.ndarray]],
    cfg: Flux3CriticConfig,
    device: torch.device,
    *,
    root_idx: int = 0,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Three critic proposals per dense keyframe for the 3D inspector.

    Samples (fixed count so Plotly animation frames keep trace indices):
      0. ``a*(c_true)``: the resurfaced 1-step proposal Phase 2 would supervise toward.
      1. ``a*(c_swap)``: same state, swapped piece (approach/grasp) or target coordinate (move);
         stages whose prompt names no piece/coordinate repeat sample 0 (labelled as such).
      2. ``a*(c_true) x3``: un-gated, 3x arm/gripper trust region, to read the gradient direction
         at a glance (where ``grad_a Q`` keeps pushing if followed further).
    """
    r_data = dataset.roots[root_idx]
    tr = r_data.transitions
    q01, q99 = dataset.action_q01.to(device), dataset.action_q99.to(device)
    pc = cfg.proposal
    amp_cfg = ProposalConfig(
        lcb_beta=pc.lcb_beta,
        lcb_eps=pc.lcb_eps,
        joint_step_scales_deg=list(pc.joint_step_scales_deg),
        sobolev_vel_frames=pc.sobolev_vel_frames,
        sobolev_acc_frames=pc.sobolev_acc_frames,
        arm_trust_rms_deg=float(pc.arm_trust_rms_deg) * AMPLIFIED_TRUST_MULT,
        gripper_trust_rms_deg=float(pc.gripper_trust_rms_deg) * AMPLIFIED_TRUST_MULT,
        arm_grad_gate_norm=0.0,
        gripper_grad_gate_norm=0.0,
        num_ascent_steps=1,
        action_clamp_limits_deg=[list(x) for x in pc.action_clamp_limits_deg],
        action_step_limits_deg=list(pc.action_step_limits_deg),
    )
    kin = RebotKinematics()
    motor_speeds, joint_lower, joint_upper = _resolve_actuator_config(cfg, int(cfg.action_dim))

    swap_caps = {
        render_critic_caption(_task_for_frame(tr, sp.frame_idx, cfg.task), sp.swap_subtask)
        for sp in specs
        if sp.swap_subtask
    }
    if swap_caps:
        caption_cache.warm_and_offload(swap_caps, device=device)

    records: list[dict[str, Any]] = []
    contexts: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    blank = np.full((CAM_H, CAM_W, 3), 235, dtype=np.uint8)

    for st in range(0, len(specs), batch_size):
        chunk = specs[st : st + batch_size]
        b = dataset.build_batch_from_picks([(root_idx, sp.frame_idx) for sp in chunk], device=device, training=False)
        with torch.no_grad():
            om = critic.observe({**caption_cache.encode_batch(b["captions"], device), **b["obs"]})
            om = ObsMemory(om.tokens.float(), om.pe, om.lengths, om.mask)
            sw_caps = [
                render_critic_caption(_task_for_frame(tr, sp.frame_idx, cfg.task), sp.swap_subtask)
                if sp.swap_subtask
                else b["captions"][i]
                for i, sp in enumerate(chunk)
            ]
            om_sw = critic.observe({**caption_cache.encode_batch(sw_caps, device), **b["obs"]})
            om_sw = ObsMemory(om_sw.tokens.float(), om_sw.pe, om_sw.lengths, om_sw.mask)

        args = (b["norm_actions"], b["current_pos_deg"], q01, q99)
        r_true = propose_improved_actions(critic, om, *args, cfg=cfg, valid_steps=None)
        r_swap = propose_improved_actions(critic, om_sw, *args, cfg=cfg, valid_steps=None)
        r_amp = propose_improved_actions(critic, om, *args, cfg=cfg, proposal_cfg=amp_cfg, valid_steps=None)

        for i, sp in enumerate(chunk):
            cur = b["current_pos_deg"][i].cpu().numpy()
            ic = r_true.init_commands_deg[i].cpu().numpy()
            p_true = r_true.proposed_commands_deg[i].cpu().numpy()
            p_swap = r_swap.proposed_commands_deg[i].cpu().numpy()
            p_amp = r_amp.proposed_commands_deg[i].cpu().numpy()
            has_swap = sp.swap_subtask is not None

            ti = fk_tip_trajectory(arm, ic)
            tt = fk_tip_trajectory(arm, p_true)
            ts = fk_tip_trajectory(arm, p_swap)
            ta = fk_tip_trajectory(arm, p_amp)
            d_end = (tt[-1] - ti[-1]) * 1000.0
            d_amp = (ta[-1] - ti[-1]) * 1000.0
            q0 = float(r_true.q_lcb_init[i])
            q1 = float(r_true.q_lcb_proposed[i])
            q_sw0 = float(r_swap.q_lcb_init[i])
            v0 = float(r_true.v_state[i])
            rtg = float(b["return_to_go"][i].item())
            swap_mm = float(np.max(np.linalg.norm(ts - tt, axis=-1)) * 1000.0) if has_swap else 0.0
            grip_d = float(p_true[-1, 6] - ic[-1, 6])

            names = [
                "a*(c_true) critic proposal",
                f"a*(c_swap: {sp.swap_kind})" if has_swap else "a*(c_swap) n/a at this stage (= a*(c_true))",
                f"a*(c_true) x{AMPLIFIED_TRUST_MULT:g} ungated (gradient direction)",
            ]
            rec_ep = int(tr.recording_episode[sp.frame_idx])
            ep_local = int(sp.frame_idx - int(tr.recording_ep_start[sp.frame_idx]))
            t_rec = _analyse_action_trace(
                kin,
                cur,
                ic,
                [p_true, p_swap, p_amp],
                0.0,
                fps=float(cfg.fps),
                motor_speeds_deg_s=motor_speeds,
                joint_lower=joint_lower,
                joint_upper=joint_upper,
                smooth_samples=False,
            )
            k_global = st + i
            label = f"k{k_global:03d} · {sp.unit_label} · {sp.verb} ({sp.seg_pos}) · f{sp.frame_idx} ({sp.frame_idx / cfg.fps:.1f}s)"
            t_rec.update(
                episode=rec_ep,
                frame=ep_local,
                global_idx=int(sp.frame_idx),
                subtask=sp.subtask,
                trace_label=label,
                sample_names=names,
            )
            records.append(t_rec)

            notes = [
                f"time:       {sp.frame_idx / cfg.fps:.1f} s  ({sp.verb}, {sp.seg_pos} of segment)",
                f"V(s):       {v0:+.3f}    true G_t: {rtg:+.3f}",
                f"Q(a_0):     {q0:+.3f}  ->  Q(a*): {q1:+.3f}  (dQ {q1 - q0:+.4f})",
                f"critic a*:  end dXYZ = ({d_end[0]:+.0f}, {d_end[1]:+.0f}, {d_end[2]:+.0f}) mm   dGrip {grip_d:+.1f} deg",
                f"x{AMPLIFIED_TRUST_MULT:g} dir:     end dXYZ = ({d_amp[0]:+.0f}, {d_amp[1]:+.0f}, {d_amp[2]:+.0f}) mm",
                f"gate:       arm {float(r_true.arm_gate[i]):.2f}  grip {float(r_true.gripper_gate[i]):.2f}",
            ]
            if has_swap:
                notes.append(f"swap:       Q(a_0 | c_swap) {q_sw0:+.3f}  (true - swap {q0 - q_sw0:+.4f})")
                notes.append(f"swap steer: max |a*_swap - a*_true| = {swap_mm:.1f} mm")
                if sp.swap_target_m is not None:
                    tgt_d = (sp.swap_target_m - ti[-1]) * 1000.0
                    notes.append(f"swap tgt:   from a_0 end dXY = ({tgt_d[0]:+.0f}, {tgt_d[1]:+.0f}) mm")
            views = rgb_by_frame.get(sp.frame_idx, {})
            contexts.append(
                {
                    "episode": rec_ep,
                    "frame": ep_local,
                    "label": label,
                    "subtask": sp.subtask + (f"   [swap: {sp.swap_subtask}]" if has_swap else ""),
                    "notes": "\n".join(notes),
                    "cameras": [
                        {"label": "wrist", "src": _rgb_to_jpeg_data_uri(views.get("wrist", blank))},
                        {"label": "top", "src": _rgb_to_jpeg_data_uri(views.get("top", blank))},
                    ],
                }
            )
            rows.append(
                {
                    "k": k_global,
                    "frame_idx": int(sp.frame_idx),
                    "anchor": label,
                    "unit": sp.unit_label,
                    "verb": sp.verb,
                    "seg_pos": sp.seg_pos,
                    "subtask": sp.subtask,
                    "swap_subtask": sp.swap_subtask,
                    "swap_kind": sp.swap_kind,
                    "v": v0,
                    "rtg": rtg,
                    "q_init": q0,
                    "delta_q": q1 - q0,
                    "q_true_minus_swap": (q0 - q_sw0) if has_swap else None,
                    "end_dxyz_mm": d_end.tolist(),
                    "amp_end_dxyz_mm": d_amp.tolist(),
                    "max_shift_mm": float(np.max(np.linalg.norm(tt - ti, axis=-1)) * 1000.0),
                    "swap_steer_mm": swap_mm if has_swap else None,
                    "grip_end_delta_deg": grip_d,
                    "arm_gate": float(r_true.arm_gate[i]),
                }
            )
    return records, contexts, rows


def render_stage_tendencies_figure(rows: list[dict[str, Any]], out_png: Path) -> dict[str, Any]:
    """Per-stage summary of where the critic pushes the chunk end (dX, dY, dZ mm, dGrip deg) across dense keyframes."""
    order = ["approach", "grasp", "move", "adjust", "release", "push in"]
    verbs = [v for v in order if any(r["verb"] == v for r in rows)] + sorted(
        {r["verb"] for r in rows} - set(order)
    )
    stats: dict[str, Any] = {}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    comps = [("dX (fwd)", 0, "#2563eb"), ("dY (left)", 1, "#16a34a"), ("dZ (up)", 2, "#dc2626")]
    x = np.arange(len(verbs))
    w = 0.26
    for c_i, (nm, idx, col) in enumerate(comps):
        med = []
        for v in verbs:
            vals = np.array([r["end_dxyz_mm"][idx] for r in rows if r["verb"] == v], dtype=np.float64)
            med.append(float(np.median(vals)) if len(vals) else 0.0)
        axes[0].bar(x + (c_i - 1) * w, med, width=w, color=col, alpha=0.85, label=nm)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(verbs)
    axes[0].set_ylabel("median chunk-end shift a* - a_0 (mm)")
    axes[0].set_title("Where the critic pushes the fingertip, per stage")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    grip = [[r["grip_end_delta_deg"] for r in rows if r["verb"] == v] for v in verbs]
    axes[1].boxplot(grip, tick_labels=verbs, showfliers=True)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("chunk-end gripper delta (deg; + = close)")
    axes[1].set_title("Gripper push per stage")
    axes[1].grid(True, axis="y", alpha=0.3)

    sw_verbs = [v for v in verbs if any(r["verb"] == v and r["swap_steer_mm"] is not None for r in rows)]
    sw = [[r["swap_steer_mm"] for r in rows if r["verb"] == v and r["swap_steer_mm"] is not None] for v in sw_verbs]
    dq = [[r["q_true_minus_swap"] for r in rows if r["verb"] == v and r["q_true_minus_swap"] is not None] for v in sw_verbs]
    if sw_verbs:
        axes[2].boxplot(sw, tick_labels=sw_verbs, showfliers=True)
        ax_r = axes[2].twinx()
        ax_r.plot(np.arange(1, len(sw_verbs) + 1), [float(np.mean(d)) for d in dq], "D-", color="#9333ea", label="mean Q(true) - Q(swap)")
        ax_r.axhline(0.0, color="#9333ea", lw=0.6, ls=":")
        ax_r.set_ylabel("Q(a_0|c_true) - Q(a_0|c_swap)", color="#9333ea")
        ax_r.legend(fontsize=8, loc="upper right")
    axes[2].set_ylabel("max |a*(c_swap) - a*(c_true)| (mm)")
    axes[2].set_title("Does swapping the piece / target move the proposal?")
    axes[2].grid(True, axis="y", alpha=0.3)

    for v in verbs:
        rv = [r for r in rows if r["verb"] == v]
        e = np.array([r["end_dxyz_mm"] for r in rv], dtype=np.float64)
        stats[v] = {
            "n": len(rv),
            "median_end_dxyz_mm": np.median(e, axis=0).tolist(),
            "median_grip_delta_deg": float(np.median([r["grip_end_delta_deg"] for r in rv])),
            "median_max_shift_mm": float(np.median([r["max_shift_mm"] for r in rv])),
            "mean_delta_q": float(np.mean([r["delta_q"] for r in rv])),
        }
        s_rows = [r for r in rv if r["swap_steer_mm"] is not None]
        if s_rows:
            stats[v]["median_swap_steer_mm"] = float(np.median([r["swap_steer_mm"] for r in s_rows]))
            stats[v]["mean_q_true_minus_swap"] = float(np.mean([r["q_true_minus_swap"] for r in s_rows]))
    fig.suptitle(f"Critic proposal tendencies over {len(rows)} dense val keyframes", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return stats


def _rgb_to_jpeg_data_uri(rgb_hwc: np.ndarray, *, width: int = 320, quality: int = 82) -> str:
    h, w = rgb_hwc.shape[:2]
    new_h = max(int(round(h * (width / float(w)))), 1)
    pil = Image.fromarray(rgb_hwc).resize((width, new_h), Image.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_anchor_2d_figure(
    anchor_tag: str,
    caption: str,
    swap_caption: str | None,
    category: str,
    rgb_views: dict[str, np.ndarray],
    cur_pos_deg: np.ndarray,
    res_sobolev: ActionProposalResult,
    res_raw: ActionProposalResult,
    res_swap: ActionProposalResult | None,
    p_true_m: np.ndarray | None,
    p_swap_m: np.ndarray | None,
    rtg: float,
    snr_cos: float,
    arm: Arm,
    out_png: Path,
) -> dict[str, Any]:
    """Render calibrated D405 wrist + top 2D camera overlays, planar X-Y path, 7-DOF shifts, and dQ/dc heatmap."""
    init_cmds = res_sobolev.init_commands_deg[0].cpu().numpy()
    prop_cmds = res_sobolev.proposed_commands_deg[0].cpu().numpy()
    raw_cmds = res_raw.proposed_commands_deg[0].cpu().numpy()
    swap_cmds = res_swap.proposed_commands_deg[0].cpu().numpy() if res_swap is not None else None
    grad_phys = res_sobolev.grad_phys_weighted[0].cpu().numpy()

    tips_init = fk_tip_trajectory(arm, init_cmds)
    tips_prop = fk_tip_trajectory(arm, prop_cmds)
    tips_raw = fk_tip_trajectory(arm, raw_cmds)
    tips_swap = fk_tip_trajectory(arm, swap_cmds) if swap_cmds is not None else None
    tip_now = arm.gripper.fk(cur_pos_deg)[0]
    tube_mm = cross_track_tube_drift_mm(tips_prop, tips_init)

    fig = plt.figure(figsize=(18, 10.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05])

    # 1. Calibrated D405 Wrist Camera Overlay
    ax_w = fig.add_subplot(gs[0, 0])
    ax_w.imshow(rgb_views.get("wrist", np.full((CAM_H, CAM_W, 3), 235, dtype=np.uint8)))
    w_pos, w_mat = arm.gripper.wrist(cur_pos_deg)
    uv_i, ok_i = project_wrist_d405(w_pos, w_mat, tips_init)
    uv_p, ok_p = project_wrist_d405(w_pos, w_mat, tips_prop)
    if ok_i.any():
        ax_w.plot(uv_i[ok_i, 0], uv_i[ok_i, 1], "-", lw=2.3, color="#377eb8", label="Init $a_0$")
        ax_w.scatter(uv_i[ok_i, 0][-1], uv_i[ok_i, 1][-1], s=42, color="#377eb8")
    if ok_p.any():
        ax_w.plot(uv_p[ok_p, 0], uv_p[ok_p, 1], "-", lw=2.7, color="#ff7f00", label="Resurfaced $a^*(c_{\\mathrm{true}})$")
        ax_w.scatter(uv_p[ok_p, 0][-1], uv_p[ok_p, 1][-1], s=70, marker="*", color="#ff7f00")
    if tips_swap is not None:
        uv_s, ok_s = project_wrist_d405(w_pos, w_mat, tips_swap)
        if ok_s.any():
            ax_w.plot(uv_s[ok_s, 0], uv_s[ok_s, 1], "--", lw=2.5, color="#9333ea", label="Swapped $a^*(c_{\\mathrm{swap}})$")
            ax_w.scatter(uv_s[ok_s, 0][-1], uv_s[ok_s, 1][-1], s=58, marker="D", color="#9333ea")
    if p_true_m is not None:
        uv_pt, ok_pt = project_wrist_d405(w_pos, w_mat, p_true_m[None, :])
        if ok_pt.any():
            ax_w.scatter(uv_pt[0, 0], uv_pt[0, 1], s=110, marker="P", color="#16a34a", edgecolors="black", zorder=6, label="Target $P_{\\mathrm{true}}$")
    if p_swap_m is not None:
        uv_ps, ok_ps = project_wrist_d405(w_pos, w_mat, p_swap_m[None, :])
        if ok_ps.any():
            ax_w.scatter(uv_ps[0, 0], uv_ps[0, 1], s=105, marker="X", color="#d946ef", edgecolors="black", zorder=6, label="Swapped $P_{\\mathrm{swap}}$")
    ax_w.set_xlim(0, CAM_W)
    ax_w.set_ylim(CAM_H, 0)
    ax_w.set_title("Wrist Camera (Metric D405 Reprojection)")
    if ax_w.get_legend_handles_labels()[1]:
        ax_w.legend(loc="lower left", fontsize=7.6)
    ax_w.axis("off")

    # 2. Top Camera Overlay
    ax_t = fig.add_subplot(gs[0, 1])
    ax_t.imshow(rgb_views.get("top", np.full((CAM_H, CAM_W, 3), 235, dtype=np.uint8)))
    top_i = np.array([project_top(arm.top, p) for p in tips_init])
    top_p = np.array([project_top(arm.top, p) for p in tips_prop])
    ax_t.plot(top_i[:, 0], top_i[:, 1], "-", lw=2.2, color="#377eb8", label="Init $a_0$")
    ax_t.plot(top_p[:, 0], top_p[:, 1], "-", lw=2.6, color="#ff7f00", label="Resurfaced $a^*(c_{\\mathrm{true}})$")
    ax_t.scatter(top_p[-1, 0], top_p[-1, 1], s=65, marker="*", color="#ff7f00")
    if tips_swap is not None:
        top_s = np.array([project_top(arm.top, p) for p in tips_swap])
        ax_t.plot(top_s[:, 0], top_s[:, 1], "--", lw=2.4, color="#9333ea", label="Swapped $a^*(c_{\\mathrm{swap}})$")
        ax_t.scatter(top_s[-1, 0], top_s[-1, 1], s=52, marker="D", color="#9333ea")
    if p_true_m is not None:
        tp_t = project_top(arm.top, p_true_m)
        ax_t.scatter([tp_t[0]], [tp_t[1]], s=105, marker="P", color="#16a34a", edgecolors="black", zorder=6, label="Target $P_{\\mathrm{true}}$")
    if p_swap_m is not None:
        tp_s = project_top(arm.top, p_swap_m)
        ax_t.scatter([tp_s[0]], [tp_s[1]], s=100, marker="X", color="#d946ef", edgecolors="black", zorder=6, label="Swapped $P_{\\mathrm{swap}}$")
    ax_t.set_xlim(0, CAM_W)
    ax_t.set_ylim(CAM_H, 0)
    ax_t.set_title("Top Camera (Qualitative Reprojection)")
    ax_t.legend(loc="lower left", fontsize=7.6)
    ax_t.axis("off")

    # 3. Planar Base X-Y Trajectory (cm)
    ax_xy = fig.add_subplot(gs[0, 2])
    ax_xy.plot(tips_init[:, 0] * 100, tips_init[:, 1] * 100, "-", lw=2.2, color="#377eb8", label="Init $a_0$ (X-Y)")
    ax_xy.plot(tips_prop[:, 0] * 100, tips_prop[:, 1] * 100, "-", lw=2.6, color="#ff7f00", label="Sobolev $a^*(c_{\\mathrm{true}})$")
    ax_xy.plot(tips_raw[:, 0] * 100, tips_raw[:, 1] * 100, ":", lw=1.4, color="#dc2626", alpha=0.8, label="Raw $\\nabla_a Q$")
    if tips_swap is not None:
        ax_xy.plot(tips_swap[:, 0] * 100, tips_swap[:, 1] * 100, "--", lw=2.4, color="#9333ea", label="Swapped $a^*(c_{\\mathrm{swap}})$")
    if p_true_m is not None:
        ax_xy.scatter([p_true_m[0] * 100], [p_true_m[1] * 100], s=105, marker="P", color="#16a34a", edgecolors="black", zorder=6, label="$P_{\\mathrm{true}}$")
    if p_swap_m is not None:
        ax_xy.scatter([p_swap_m[0] * 100], [p_swap_m[1] * 100], s=100, marker="X", color="#d946ef", edgecolors="black", zorder=6, label="$P_{\\mathrm{swap}}$")
    ax_xy.scatter([tip_now[0] * 100], [tip_now[1] * 100], color="black", s=45, zorder=5, label="Now $s_t$")
    ax_xy.set_xlabel("Base X forward (cm)")
    ax_xy.set_ylabel("Base Y left (cm)")
    sw_diff_mm = float(np.max(np.linalg.norm(tips_swap - tips_prop, axis=-1)) * 1000.0) if tips_swap is not None else 0.0
    ax_xy.set_title(
        f"Planar X-Y Path | shift={np.linalg.norm(tips_prop[-1] - tips_init[-1])*1000:.1f} mm  swap_diff={sw_diff_mm:.1f} mm\n"
        f"tube={tube_mm:.1f} mm | min_z={np.min(tips_prop[:, 2])*100:.2f} cm (init {np.min(tips_init[:, 2])*100:.2f} cm)"
    )
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(fontsize=7.5)

    # 4. 7-DOF Joint + Gripper Command Shifts
    ax_j = fig.add_subplot(gs[1, :2])
    t_s = np.arange(len(init_cmds)) / float(30.0)
    colors = plt.cm.tab10(np.linspace(0, 0.7, 7))
    for d in range(7):
        ax_j.plot(t_s, init_cmds[:, d] - cur_pos_deg[d], "-", lw=1.4, alpha=0.50, color=colors[d])
        ax_j.plot(
            t_s,
            prop_cmds[:, d] - cur_pos_deg[d],
            "--",
            lw=2.1,
            color=colors[d],
            label=f"{JOINT_LABELS[d]} ($\\Delta$end={prop_cmds[-1, d] - init_cmds[-1, d]:+.1f}°)",
        )
    ax_j.axhline(0.0, color="black", lw=0.8, alpha=0.4)
    ax_j.set_xlabel("Chunk time (s)")
    ax_j.set_ylabel("Command relative to $s_t$ (deg; solid=$a_0$, dashed=$a^*$)")
    q0 = float(res_sobolev.q_lcb_init[0].item())
    q1 = float(res_sobolev.q_lcb_proposed[0].item())
    v0 = float(res_sobolev.v_state[0].item())
    ax_j.set_title(
        f"[{category}] {anchor_tag} | V(s)={v0:.3f}  Q: {q0:.3f} -> {q1:.3f} ({q1 - q0:+.4f})  true G_t={rtg:.3f}  "
        f"gate=({float(res_sobolev.arm_gate[0]):.2f}, {float(res_sobolev.gripper_gate[0]):.2f})"
    )
    ax_j.grid(True, alpha=0.3)
    ax_j.legend(ncol=4, fontsize=7.8, loc="upper left")

    # 5. (60 x 7) Physical-Weighted Critic Action-Gradient Heatmap
    ax_hm = fig.add_subplot(gs[1, 2])
    vmax = max(float(np.quantile(np.abs(grad_phys), 0.98)), 1.0e-6)
    im = ax_hm.imshow(grad_phys.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax_hm.set_yticks(np.arange(7))
    ax_hm.set_yticklabels(JOINT_LABELS)
    ax_hm.set_xlabel("Chunk step $k \\in [0, 59]$")
    ax_hm.set_title("Physical-Weighted $\\partial Q / \\partial c_{k,d}$")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    sup = caption if swap_caption is None else f"True: {caption}\nSwap: {swap_caption}"
    fig.suptitle(sup, fontsize=9.8, y=0.995)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=145)
    plt.close(fig)

    return {
        "anchor": anchor_tag,
        "category": category,
        "caption": caption,
        "swap_caption": swap_caption,
        "q_lcb_init": q0,
        "q_lcb_proposed": q1,
        "delta_q_lcb": q1 - q0,
        "v_state": v0,
        "empirical_rtg": rtg,
        "tube_drift_mm": tube_mm,
        "tip_shift_end_mm": float(np.linalg.norm(tips_prop[-1] - tips_init[-1]) * 1000.0),
        "tip_shift_max_mm": float(np.max(np.linalg.norm(tips_prop - tips_init, axis=-1)) * 1000.0),
        "swap_vs_true_max_mm": sw_diff_mm,
        "arm_gate": float(res_sobolev.arm_gate[0].item()),
        "gripper_gate": float(res_sobolev.gripper_gate[0].item()),
        "grad_snr_cos": snr_cos,
        "figure": str(out_png.name),
    }


@dataclass
class _TracePlotParams:
    trace_table_z: float = 0.0
    trace_clearance_warn_m: float = 0.01


STAGE_DISPLAY_ORDER: tuple[str, ...] = ("move", "approach", "grasp", "adjust", "release", "push in")


def stage_slug(verb: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", verb.strip().lower()).strip("_") or "other"


def select_stage_sim_picks(
    trace_rows: list[dict[str, Any]],
    *,
    max_per_stage: int = 6,
) -> list[tuple[str, int, int]]:
    """Return deterministic ``(verb, 1_based_slot_in_stage, trace_idx)`` picks for stage-grouped Action Sim."""
    present_verbs = [v for v in STAGE_DISPLAY_ORDER if any(r["verb"] == v for r in trace_rows)] + sorted(
        {r["verb"] for r in trace_rows} - set(STAGE_DISPLAY_ORDER)
    )
    picks_out: list[tuple[str, int, int]] = []
    for verb in present_verbs:
        idxs = np.array([i for i, r in enumerate(trace_rows) if r["verb"] == verb], dtype=np.int32)
        if len(idxs) == 0:
            continue
        chosen = idxs.tolist() if max_per_stage <= 0 else _evenly_spaced_indices(idxs, min(int(max_per_stage), len(idxs)))
        for slot_i, t_idx in enumerate(chosen, start=1):
            picks_out.append((verb, slot_i, int(t_idx)))
    return picks_out


def write_multi_anchor_plotly_3d(
    records: list[dict[str, Any]],
    contexts: list[dict[str, Any]],
    out_html: Path,
    *,
    fps: float = 30.0,
    arm_trust_deg: float = RESURFACED_ARM_TRUST_DEG,
    grip_trust_deg: float = RESURFACED_GRIPPER_TRUST_DEG,
    stage_label: str | None = None,
) -> None:
    """Write ``proposals_3d.html`` (or ``proposals_3d/<stage>.html``) using the standard 3D + pose + joint layout."""
    if not records:
        return
    fig = _action_trace_figure(
        records,
        _TracePlotParams(),
        fps=fps,
        gt_name="init a_0 (recorded command)",
        gt_short="Init a_0",
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    stage_suffix = f" — Stage: {stage_label} ({len(records)} frames)" if stage_label else f" — All Stages ({len(records)} frames)"
    _write_dashboard_html(
        fig,
        records,
        str(out_html),
        page_title=f"FlowDPG Critic Action Proposal Inspector{stage_suffix}",
        subtitle=(
            "Same task-space and joint-space layout as Action Inspector: black = recorded a_0, "
            "blue = resurfaced 1-step critic proposal a*(c_true), purple = a*(c_swap) (swapped piece on approach/grasp, "
            "swapped target coordinate on move; identical to blue on stages whose prompt names neither), "
            "green = a*(c_true) with a 3x un-gated trust region (where grad_a Q keeps pushing)."
        ),
        legend_note=(
            "Solid RGB axes = Init a_0 terminal tool orientation · dotted RGB axes = critic a*(c_true). "
            "The right-hand pose panel holds fixed cube axes across anchors."
        ),
        warning=(
            f"RESURFACED 1-STEP CRITIC UPDATE ({arm_trust_deg:.2f}° ARM / {grip_trust_deg:.1f}° GRIP, CAUSAL 60-STEP)",
            "Magenta: measured follower pose → first commanded target. Dotted spokes: the same initial gap for a*(c_true) and a*(c_swap).",
        ),
        contexts=contexts,
    )


def render_overview_figure(
    timeline: dict[str, Any],
    trace_rows: list[dict[str, Any]],
    landmarks: list[UnitLandmark],
    out_png: Path,
) -> None:
    """Write ``overview.png``: Row 1 = Causal 60-step value timeline & coord swap; Row 2 = Per-stage action tendencies."""
    s = timeline["stream"]
    t_s = s["time_s"]

    fig = plt.figure(figsize=(18.5, 9.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.22, 0.92])

    ax_tl = fig.add_subplot(gs[0, :])
    for idx_u, u in enumerate(landmarks):
        u_t0 = u.from_index / 30.0
        u_t1 = u.to_index / 30.0
        if idx_u % 2 == 0:
            ax_tl.axvspan(u_t0, u_t1, color="#e5e7eb", alpha=0.35)
        ax_tl.text(
            0.5 * (u_t0 + u_t1),
            0.03,
            f"u{u.chained_index}: {u.piece}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#374151",
        )
        if u.placed and u.move_span is not None and u.cf_coord_move is not None:
            ax_tl.axvline(u.move_span[0] / 30.0, color="#eab308", ls="--", lw=1.0, alpha=0.75)

    v_wrong_ref = float(timeline.get("v_wrong", -1.50))
    val_min_ref = float(timeline.get("value_min", -2.05))
    ax_tl.plot(t_s, s["rtg_orig"], "--", lw=1.6, color="#111827", alpha=0.75, label="Empirical $G_t$ (true)")
    ax_tl.plot(t_s, s["v_orig"], "-", lw=1.5, color="#2563eb", alpha=0.80, label="$V_\\psi(s_t, c_{\\mathrm{orig}})$")
    ax_tl.plot(t_s, s["q_orig"], "-", lw=2.3, color="#16a34a", label="Causal $Q_{60}(s_t, c_{\\mathrm{orig}}, a_t)$")
    ax_tl.plot(t_s, s["q_coord_pinned_orig"], "-", lw=1.5, color="#0d9488", alpha=0.88, label="$Q_{60}$ (orig `move` coord pinned)")
    ax_tl.plot(t_s, s["q_coord_cf"], "-", lw=2.1, color="#dc2626", label=f"$Q_{{60}}$ (switched target coord $\\to {v_wrong_ref:.2f}$)")
    ax_tl.plot(t_s, s["q_piece_cf"], "-", lw=1.9, color="#9333ea", label=f"$Q_{{60}}$ (piece swap $\\to {v_wrong_ref:.2f}$)")
    ax_tl.plot(t_s, s["q_oracle"], ":", lw=1.1, color="#b91c1c", alpha=0.55, label="Oracle-mask $Q_{n_t}$")
    ax_tl.axhline(0.0, color="#9ca3af", lw=0.8)
    ax_tl.axhline(v_wrong_ref, color="#dc2626", lw=0.9, ls=":", alpha=0.6)
    ax_tl.set_ylim(min(val_min_ref - 0.03, -1.08), 0.16)
    ax_tl.set_xlabel("Held-out val episode time (s) — yellow dashed lines mark target-coordinate switch onset")
    ax_tl.set_ylabel("Value / Return")
    m1 = timeline["metrics"]
    ax_tl.set_title(
        f"Causal 60-Step Val Value Timeline & Target-Switch Evolution | corr(Q_60, G_t) = {m1['val_rtg_corr']:.3f} "
        f"(oracle n_t: {m1['val_rtg_corr_oracle_valid_steps']:.3f})\n"
        f"Pure target-coord ΔQ (verb-pinned) = {m1['val_cf_coord_pinned_gap']:+.3f} | Operational ΔQ = {m1['val_cf_coord_operational_gap']:+.3f} "
        f"(stage-verb lift {m1['val_verb_lift_gap']:+.3f}) | Piece-swap ΔQ = {m1['val_cf_piece_gap']:+.3f}"
    )
    ax_tl.grid(True, alpha=0.28)
    ax_tl.legend(ncol=7, fontsize=7.8, loc="lower left")

    order = ["approach", "grasp", "move", "adjust", "release", "push in"]
    verbs = [v for v in order if any(r["verb"] == v for r in trace_rows)] + sorted(
        {r["verb"] for r in trace_rows} - set(order)
    )
    ax_a = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[1, 2])
    if verbs:
        comps = [("dX (fwd)", 0, "#2563eb"), ("dY (left)", 1, "#16a34a"), ("dZ (up)", 2, "#dc2626")]
        x = np.arange(len(verbs))
        w = 0.26
        for c_i, (nm, idx, col) in enumerate(comps):
            med = [
                float(np.median([r["end_dxyz_mm"][idx] for r in trace_rows if r["verb"] == v]))
                for v in verbs
            ]
            ax_a.bar(x + (c_i - 1) * w, med, width=w, color=col, alpha=0.85, label=nm)
        ax_a.axhline(0.0, color="black", lw=0.8)
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(verbs)
        ax_a.set_ylabel("Median chunk-end shift a* − a_0 (mm)")
        ax_a.set_title("Where critic pushes fingertip per stage")
        ax_a.legend(fontsize=8)
        ax_a.grid(True, axis="y", alpha=0.28)

        grip = [[r["grip_end_delta_deg"] for r in trace_rows if r["verb"] == v] for v in verbs]
        ax_b.boxplot(grip, tick_labels=verbs, showfliers=True)
        ax_b.axhline(0.0, color="black", lw=0.8)
        ax_b.set_ylabel("Chunk-end gripper delta (deg; + = close)")
        ax_b.set_title("What critic does to gripper per stage")
        ax_b.grid(True, axis="y", alpha=0.28)

        sw_verbs = [v for v in verbs if any(r["verb"] == v and r["swap_steer_mm"] is not None for r in trace_rows)]
        if sw_verbs:
            sw = [[r["swap_steer_mm"] for r in trace_rows if r["verb"] == v and r["swap_steer_mm"] is not None] for v in sw_verbs]
            dq = [[r["q_true_minus_swap"] for r in trace_rows if r["verb"] == v and r["q_true_minus_swap"] is not None] for v in sw_verbs]
            ax_c.boxplot(sw, tick_labels=sw_verbs, showfliers=True)
            ax_r = ax_c.twinx()
            ax_r.plot(np.arange(1, len(sw_verbs) + 1), [float(np.mean(d)) for d in dq], "D-", color="#9333ea", label="mean Q(true) − Q(swap)")
            ax_r.axhline(0.0, color="#9333ea", lw=0.6, ls=":")
            ax_r.set_ylabel("Q(a_0|c_true) − Q(a_0|c_swap)", color="#9333ea")
            ax_r.legend(fontsize=8, loc="upper right")
        ax_c.set_ylabel("max |a*(c_swap) − a*(c_true)| (mm)")
        ax_c.set_title("Does swapping piece / target coordinate steer a*?")
        ax_c.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=145)
    plt.close(fig)


# ── End-to-End Orchestrator (`run_critic_validation`) ────────────────────────


def resolve_probe_output_dir(ckpt_path: Path, out_arg: Path | None) -> Path:
    """Resolve ``<step_dir>/flowdpg_critic`` cleanly for both local CLI and ``remote_validate.sh``."""
    if out_arg is not None:
        out_p = Path(out_arg)
        return out_p if out_p.name == "flowdpg_critic" else (out_p / "flowdpg_critic")

    resolved = ckpt_path.resolve()
    if resolved.is_file():
        resolved = resolved.parent
    if resolved.parent.name == "checkpoints":
        run_root = resolved.parent.parent
        step_str = resolved.name
        step_dir = f"step_{int(step_str):08d}" if step_str.isdigit() else f"step_{step_str}"
        return run_root / "validation" / step_dir / "flowdpg_critic"
    return Path("outputs/analysis/flowdpg_critic")


def run_critic_validation(
    checkpoint: str | Path,
    *,
    out_dir: str | Path | None = None,
    val_root_override: str | Path | None = None,
    device: str | torch.device = "cuda",
    with_sim: bool | None = None,
    sim_max_per_stage: int = 6,
    with_videos: bool = True,
    timeline_stride: int = 3,
    max_visual_anchors: int = 8,
    trace_anchors_per_second: float = 1.0,
    trace_max_per_segment: int = 6,
    preserve_saved_proposal_cfg: bool = False,
    critic_override: tuple[Flux3TwinCritic, Flux3CriticConfig, Any] | None = None,
) -> dict[str, Any]:
    """Run the trajectory-first FlowDPG critic validation & video suite and write ``<step_dir>/flowdpg_critic/``."""
    ckpt_path = Path(checkpoint)
    probe_dir = resolve_probe_output_dir(ckpt_path, Path(out_dir) if out_dir is not None else None)
    probe_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    run_sim = (dev.type == "cuda") if with_sim is None else bool(with_sim)
    if critic_override is not None:
        critic, cfg, saved_text_stem = critic_override
        critic.to(dev).eval()
    else:
        critic, cfg, saved_text_stem = load_critic_checkpoint(ckpt_path, device=dev)

    # Upgrade legacy checkpoints that saved the 0.015 suppressed gate so proposals resurface cleanly
    if (not preserve_saved_proposal_cfg) and float(cfg.proposal.arm_grad_gate_norm) >= LEGACY_SUPPRESSED_GATE_THRESHOLD:
        logger.info(
            "[FlowDPG Validation] Upgrading legacy suppressed proposal gate (%.4f -> %.5f, arm_trust=%.2f deg) so critic actions resurface.",
            cfg.proposal.arm_grad_gate_norm,
            RESURFACED_GRAD_GATE_NORM,
            RESURFACED_ARM_TRUST_DEG,
        )
        cfg.proposal.arm_trust_rms_deg = RESURFACED_ARM_TRUST_DEG
        cfg.proposal.gripper_trust_rms_deg = RESURFACED_GRIPPER_TRUST_DEG
        cfg.proposal.arm_grad_gate_norm = RESURFACED_GRAD_GATE_NORM
        cfg.proposal.gripper_grad_gate_norm = RESURFACED_GRAD_GATE_NORM

    # Keep readout heads in fp32 for exact dQ/da gradients while trunk stays in configured dtype (bf16 on GPU)
    critic.v_head.float()
    critic.q1_head.float()
    if critic.q2_head is not None:
        critic.q2_head.float()

    if val_root_override is not None:
        val_spec = DatasetSourceSpec(name="val", root=str(val_root_override), weight=1.0)
    elif cfg.val_dataset_path and Path(cfg.val_dataset_path).exists():
        val_spec = DatasetSourceSpec(name="val", root=str(cfg.val_dataset_path), weight=1.0)
    elif cfg.sources:
        val_spec = cfg.sources[0]
    else:
        raise FileNotFoundError("No valid val_dataset_path or fallback source found in critic config")

    dataset = ChainedCriticDataset.from_config(
        cfg, [val_spec], normalization_stats=cfg.normalization_stats, device=dev
    )
    torch_dt = torch.bfloat16 if (cfg.dtype == "bfloat16" and dev.type == "cuda") else torch.float32
    caption_cache = CaptionContextCache(cfg, text_stem=saved_text_stem, dtype=torch_dt)
    spatial_cases = _get_or_build_real_val_spatial_cases(dataset, cfg)
    spatial_caps = {
        it[k]
        for items in spatial_cases.values()
        for it in items
        for k in ("true_caption", "swap_caption")
    }
    sim_bundle = None
    if cfg.sim_hold_val_enable and cfg.dit_config is None:
        from lerobot.rl.flowdpg.lego_hold_probe.live_val import load_or_build_sim_hold_bundle

        # Seeds caption_cache directly from bundle's pre-encoded frozen text_stem embeddings if signature matches!
        sim_bundle = load_or_build_sim_hold_bundle(cfg, caption_cache=caption_cache, device=dev)

    caption_cache.warm_and_offload(
        dataset.all_realized_captions(include_redirect_swaps=False) | spatial_caps,
        device=dev,
    )

    arm = Arm()
    r_data = dataset.roots[0]
    landmarks = extract_unit_landmarks_and_cf(r_data, arm, seed=cfg.seed)

    # 1. Unified 10 Hz Causal Timeline + Continuous Counterfactual Evolution + Falsification Tests + Diagnostics
    timeline = run_timeline_and_counterfactual_stream(
        critic, dataset, caption_cache, arm, landmarks, cfg, dev, stride=timeline_stride
    )
    timeline["v_wrong"] = float(cfg.v_wrong)
    timeline["value_min"] = float(cfg.value_min)
    t23 = run_do_no_harm_and_paired_recovery_tests(
        critic, dataset, caption_cache, arm, landmarks, cfg, dev
    )
    t4 = run_pairwise_subtask_steering_test(
        critic, dataset, caption_cache, arm, landmarks, cfg, dev
    )
    spatial_2x2 = evaluate_real_val_spatial_grounding(
        critic, dataset, caption_cache, cfg, dev
    )
    sim_hold_metrics: dict[str, float] = {}
    wrote_sim_hold_grid = False
    if sim_bundle is not None:
        from lerobot.rl.flowdpg.lego_hold_probe.live_val import (
            evaluate_sim_lego_hold_probe,
            sim_hold_all_captions,
        )

        caption_cache.warm_and_offload(sim_hold_all_captions(sim_bundle), device=dev)
        sim_hold_metrics = evaluate_sim_lego_hold_probe(
            critic,
            caption_cache,
            cfg,
            sim_bundle,
            dev,
            out_png=probe_dir / "sim_lego_hold_grid.png",
            out_json=probe_dir / "sim_lego_hold.json",
        )
        wrote_sim_hold_grid = (probe_dir / "sim_lego_hold_grid.png").is_file()
    diag = run_suppression_and_sensitivity_diagnostics(
        critic,
        dataset,
        caption_cache,
        arm,
        cfg,
        dev,
        instate_ik_q_gap=float(t23["instate"]["instate_mean_q_gap"]),
    )

    # 2. Decode native 640x480 RGB once for BOTH videos + 8 fixed anchor cards
    vis_specs = select_fixed_visual_anchors(r_data, landmarks, max_anchors=max_visual_anchors)
    swap_caps_vis = {
        render_critic_caption(_task_for_frame(r_data.transitions, sp.frame_idx, cfg.task), sp.swap_subtask)
        for sp in vis_specs
        if sp.swap_subtask is not None
    }
    if swap_caps_vis:
        caption_cache.warm_and_offload(swap_caps_vis, device=dev)

    needed_rgb_frames = [sp.frame_idx for sp in vis_specs]
    dense_specs = select_dense_trace_frames(
        r_data,
        landmarks,
        anchors_per_second=float(trace_anchors_per_second),
        max_per_segment=int(trace_max_per_segment),
    )
    needed_rgb_frames.extend(sp.frame_idx for sp in dense_specs)
    # Pre-select stage-grouped Action Sim keyframes so moving 2.0 s camera clips decode in the same single MP4 sweep!
    prelim_sim_picks = select_stage_sim_picks(
        [{"verb": sp.verb} for sp in dense_specs],
        max_per_stage=int(sim_max_per_stage),
    )
    if run_sim:
        for _, _, t_idx in prelim_sim_picks:
            f0 = int(dense_specs[t_idx].frame_idx)
            f1 = min(f0 + int(cfg.chunk_size), int(r_data.transitions.num_frames))
            needed_rgb_frames.extend(range(f0, f1))
    if with_videos:
        needed_rgb_frames.extend(int(f) for f in timeline["stream"]["frames"].tolist())

    rgb_by_frame = load_frames_rgb_640x480(
        r_data.transitions.root,
        needed_rgb_frames,
        r_data.transitions.num_frames,
        cfg,
    )

    # 3. Render Primary Scene + Critic Video & Side-by-Side Target-Coordinate Counterfactual Video
    video_fps = max(1, int(round(float(cfg.fps) / max(int(timeline_stride), 1))))
    wrote_scene_video = False
    wrote_cf_video = False
    if with_videos:
        wrote_scene_video = render_scene_critic_video(
            timeline["stream"],
            rgb_by_frame,
            landmarks,
            arm,
            probe_dir / "scene_critic_video.mp4",
            video_fps=video_fps,
            v_wrong=float(cfg.v_wrong),
            value_min=float(cfg.value_min),
        )
        wrote_cf_video = render_counterfactual_coord_video(
            timeline["stream"],
            rgb_by_frame,
            landmarks,
            arm,
            probe_dir / "counterfactual_coord_swap.mp4",
            video_fps=video_fps,
            v_wrong=float(cfg.v_wrong),
            value_min=float(cfg.value_min),
        )

    # 4. Fixed 8-Anchor 2D Cards + Interactive 3D Plotly HTML (+ Optional MuJoCo Sim Clips)
    q01, q99 = dataset.action_q01.to(dev), dataset.action_q99.to(dev)
    kernel = build_zero_pinned_sobolev_kernel(
        cfg.chunk_size, cfg.proposal.sobolev_vel_frames, cfg.proposal.sobolev_acc_frames, device=dev
    )

    anchor_records: list[dict[str, Any]] = []
    anchors_dir = probe_dir / "anchors"
    for sp in vis_specs:
        b1 = dataset.build_batch_from_picks([(0, sp.frame_idx)], device=dev, training=False)
        with torch.no_grad():
            txt = caption_cache.encode_batch(b1["captions"], dev)
            omem = critic.observe({**txt, **b1["obs"]})
            omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)

        res_sob = propose_improved_actions(
            critic, omem_f32, b1["norm_actions"], b1["current_pos_deg"], q01, q99,
            cfg=cfg, valid_steps=None, use_sobolev_smoothing=True,
        )
        res_raw = propose_improved_actions(
            critic, omem_f32, b1["norm_actions"], b1["current_pos_deg"], q01, q99,
            cfg=cfg, valid_steps=None, use_sobolev_smoothing=False, enforce_step_slew=False,
        )
        res_swap: ActionProposalResult | None = None
        swap_cap_str: str | None = None
        if sp.swap_subtask is not None:
            swap_cap_str = render_critic_caption(_task_for_frame(r_data.transitions, sp.frame_idx, cfg.task), sp.swap_subtask)
            with torch.no_grad():
                txt_sw = caption_cache.encode_batch([swap_cap_str], dev)
                omem_sw = critic.observe({**txt_sw, **b1["obs"]})
                omem_sw_f32 = ObsMemory(omem_sw.tokens.float(), omem_sw.pe, omem_sw.lengths, omem_sw.mask)
            res_swap = propose_improved_actions(
                critic, omem_sw_f32, b1["norm_actions"], b1["current_pos_deg"], q01, q99,
                cfg=cfg, valid_steps=None, use_sobolev_smoothing=True,
            )

        snr_1 = float(raw_vs_sobolev_cosine(res_sob.grad_phys_weighted, kernel, None)[0].item())
        cur_pos_np = b1["current_pos_deg"][0].cpu().numpy()
        rgb_views = rgb_by_frame[sp.frame_idx]
        tag = f"anchor{sp.slot:02d}"
        rec = render_anchor_2d_figure(
            anchor_tag=f"{tag} ({sp.label} @ f{sp.frame_idx})",
            caption=b1["captions"][0],
            swap_caption=swap_cap_str,
            category=sp.kind,
            rgb_views=rgb_views,
            cur_pos_deg=cur_pos_np,
            res_sobolev=res_sob,
            res_raw=res_raw,
            res_swap=res_swap,
            p_true_m=sp.p_true_m,
            p_swap_m=sp.p_swap_m,
            rtg=float(b1["return_to_go"][0].item()),
            snr_cos=snr_1,
            arm=arm,
            out_png=anchors_dir / f"{tag}.png",
        )
        rec["frame_idx"] = sp.frame_idx
        anchor_records.append(rec)

    # Dense keyframes: ~1 anchor/s over every subtask segment, 3 critic proposals each
    trace_records, trace_contexts, trace_rows = build_dense_trace_records(
        critic, dataset, caption_cache, arm, dense_specs, rgb_by_frame, cfg, dev
    )
    stage_stats = render_stage_tendencies_figure(trace_rows, probe_dir / "stage_tendencies.png") if trace_rows else {}
    logger.info("[FlowDPG Validation] 3D inspector: %d dense keyframes", len(trace_records))

    write_multi_anchor_plotly_3d(
        trace_records,
        trace_contexts,
        probe_dir / "proposals_3d.html",
        fps=float(cfg.fps),
        arm_trust_deg=float(cfg.proposal.arm_trust_rms_deg),
        grip_trust_deg=float(cfg.proposal.gripper_trust_rms_deg),
    )

    # Also write stage-organized 3D Proposal Inspectors (proposals_3d/<stage>.html)
    stage_html_panels: list[tuple[str, str, int]] = []
    present_verbs = [v for v in STAGE_DISPLAY_ORDER if any(r["verb"] == v for r in trace_rows)] + sorted(
        {r["verb"] for r in trace_rows} - set(STAGE_DISPLAY_ORDER)
    )
    for verb in present_verbs:
        v_slug = stage_slug(verb)
        v_idxs = [idx_r for idx_r, r in enumerate(trace_rows) if r["verb"] == verb]
        if not v_idxs:
            continue
        rel_html = f"proposals_3d/{v_slug}.html"
        write_multi_anchor_plotly_3d(
            [trace_records[idx_r] for idx_r in v_idxs],
            [trace_contexts[idx_r] for idx_r in v_idxs],
            probe_dir / rel_html,
            fps=float(cfg.fps),
            arm_trust_deg=float(cfg.proposal.arm_trust_rms_deg),
            grip_trust_deg=float(cfg.proposal.gripper_trust_rms_deg),
            stage_label=verb,
        )
        stage_html_panels.append((rel_html, verb, len(v_idxs)))

    # Stage-organized 4-arm MuJoCo Action Sim (init a_0 + a*(c_true) + a*(c_swap) + a*(c_true) x3 ungated)
    stage_sim_panels: list[tuple[str, str, int, dict[str, Any]]] = []
    sim_picks = select_stage_sim_picks(trace_rows, max_per_stage=int(sim_max_per_stage))
    if run_sim and sim_picks:
        from lerobot.probes.action_trace_sim import render_records_sim

        sim_states_list: list[np.ndarray] = []
        sim_gt_list: list[np.ndarray] = []
        sim_meas_list: list[np.ndarray] = []
        sim_samples_list: list[np.ndarray] = []
        sim_clear_list: list[np.ndarray] = []
        sim_ep_list: list[int] = []
        sim_fr_list: list[int] = []
        sim_sub_list: list[str] = []
        sim_wrist_stills: list[np.ndarray] = []
        sim_top_stills: list[np.ndarray] = []
        sim_wrist_clips: list[list[np.ndarray]] = []
        sim_top_clips: list[list[np.ndarray]] = []
        sim_rel_files: list[str] = []
        blank_cam = np.full((CAM_H, CAM_W, 3), 235, dtype=np.uint8)

        for verb, slot_i, t_idx in sim_picks:
            t_rec = trace_records[t_idx]
            row = trace_rows[t_idx]
            f0 = int(row["frame_idx"])
            end_meas = min(f0 + int(cfg.chunk_size), int(r_data.transitions.num_frames))
            meas_pad = np.full((int(cfg.chunk_size), 7), np.nan, dtype=np.float32)
            meas_slice = r_data.states_raw[f0:end_meas, :7]
            meas_pad[: len(meas_slice)] = meas_slice

            sim_states_list.append(np.asarray(t_rec["state"], dtype=np.float32))
            sim_gt_list.append(np.asarray(t_rec["gt_chunk"], dtype=np.float32))
            sim_meas_list.append(meas_pad)
            sim_samples_list.append(np.asarray(t_rec["sample_chunks"], dtype=np.float32))
            sim_clear_list.append(np.asarray(t_rec["sample_clearance"], dtype=np.float32))
            sim_ep_list.append(int(t_rec["episode"]))
            sim_fr_list.append(f0)
            sim_sub_list.append(
                f"[{verb} #{slot_i}] {row['subtask']}"
                + (f"  |  swap: {row['swap_subtask']}" if row.get("swap_subtask") else "")
            )
            views0 = rgb_by_frame.get(f0, {})
            sim_wrist_stills.append(views0.get("wrist", blank_cam))
            sim_top_stills.append(views0.get("top", blank_cam))
            sim_wrist_clips.append([rgb_by_frame.get(fk, views0).get("wrist", blank_cam) for fk in range(f0, end_meas)])
            sim_top_clips.append([rgb_by_frame.get(fk, views0).get("top", blank_cam) for fk in range(f0, end_meas)])

            rel_mp4 = f"sim_stage/{stage_slug(verb)}/sample_{slot_i:02d}.mp4"
            sim_rel_files.append(rel_mp4)
            stage_sim_panels.append((rel_mp4, verb, slot_i, row))

        sim_records = {
            "fps": float(cfg.fps),
            "table_z": 0.0,
            "joint_names": np.asarray(JOINT_LABELS),
            "episode": np.asarray(sim_ep_list, dtype=np.int32),
            "frame": np.asarray(sim_fr_list, dtype=np.int32),
            "subtask": np.asarray(sim_sub_list),
            "state": np.stack(sim_states_list, axis=0),
            "gt_chunk": np.stack(sim_gt_list, axis=0),
            "measured_states": np.stack(sim_meas_list, axis=0),
            "sample_chunks": np.stack(sim_samples_list, axis=0),
            "sample_clearance": np.stack(sim_clear_list, axis=0),
            "image_wrist": np.stack(sim_wrist_stills, axis=0),
            "image_top": np.stack(sim_top_stills, axis=0),
        }
        render_records_sim(
            sim_records,
            probe_dir,
            time_scale=2.0,
            execute_sim=True,
            no_video=True,
            demo_label="init a_0 (real follower)",
            sample_labels=[
                "a*(c_true) critic 1-step",
                "a*(c_swap) swapped target/piece",
                f"a*(c_true) x{AMPLIFIED_TRUST_MULT:g} ungated",
            ],
            sample_hex_colors=["#1f77b4", "#9467bd", "#2ca02c"],
            legend_override=(
                "grey = init a_0 command, black = real follower, blue = critic a*(c_true), "
                "purple = a*(c_swap), green = a*(c_true) x3 ungated (dashed = MuJoCo achieved)"
            ),
            filenames=sim_rel_files,
            video_clips={"wrist": sim_wrist_clips, "top": sim_top_clips},
            write_summary_json=False,
        )
        logger.info("[FlowDPG Validation] Action Sim: rendered %d stage-grouped 4-arm videos", len(sim_rel_files))

    # 5. Aggregate Headline Metrics, Go/No-Go Verdict, overview.png, diagnostics.png, summary.json & index.json
    all_pathologies = t23["integrity"]["pathology_records"] + t4["pathology_records"]
    pathology_rate = float(np.mean([p["violated"] for p in all_pathologies])) if all_pathologies else 0.0
    all_snrs = [t23["integrity"]["grad_snr_cos"], *t4["snrs"]]
    grad_snr_cos = float(np.median(all_snrs)) if all_snrs else 0.0

    headline = {
        "val_rtg_corr": float(timeline["metrics"]["val_rtg_corr"]),
        "val_cf_collapse_gap": float(timeline["metrics"]["val_cf_collapse_gap"]),
        "instate_action_win_rate": float(t23["instate"]["instate_action_win_rate"]),
        "clean_tube_drift_med_mm": float(t23["do_no_harm"]["clean_tube_drift_med_mm"]),
        "paired_recovery_cos_pos": float(t23["paired_recovery"]["paired_recovery_cos_pos"]),
        "pairwise_steer_xy_cos_pos": float(t4["pairwise_steer_xy_cos_pos"]),
        "pathology_rate": pathology_rate,
        "grad_snr_cos": grad_snr_cos,
    }
    gates_pass = {
        "t1_val_rtg_corr": headline["val_rtg_corr"] >= 0.75,
        "t1_cf_collapse_gap": headline["val_cf_collapse_gap"] >= 0.20,
        "t1_instate_action_ranking": headline["instate_action_win_rate"] >= 0.80,
        "t2_do_no_harm_tube_drift": headline["clean_tube_drift_med_mm"] <= 15.0,
        "t3_paired_basin_recovery": headline["paired_recovery_cos_pos"] >= 0.70,
        "t4_pairwise_subtask_steering": headline["pairwise_steer_xy_cos_pos"] >= 0.65,
        "t4_physical_integrity": headline["pathology_rate"] <= 0.05 and headline["grad_snr_cos"] >= 0.40,
    }
    go_no_go = bool(all(gates_pass.values()))

    render_overview_figure(timeline, trace_rows, landmarks, probe_dir / "overview.png")
    render_diagnostics_figure(diag, timeline["metrics"], probe_dir / "diagnostics.png")

    summary_payload: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "val_root": str(r_data.transitions.root),
        "proposal_config_used": {
            "arm_trust_rms_deg": float(cfg.proposal.arm_trust_rms_deg),
            "gripper_trust_rms_deg": float(cfg.proposal.gripper_trust_rms_deg),
            "arm_grad_gate_norm": float(cfg.proposal.arm_grad_gate_norm),
            "gripper_grad_gate_norm": float(cfg.proposal.gripper_grad_gate_norm),
        },
        "go_no_go": go_no_go,
        "gates_pass": gates_pass,
        "headline": headline,
        "t1_calibration": {
            **timeline["metrics"],
            "instate_action_win_rate": t23["instate"]["instate_action_win_rate"],
            "instate_mean_q_gap": t23["instate"]["instate_mean_q_gap"],
        },
        "t2_do_no_harm": {
            k: v for k, v in t23["do_no_harm"].items() if k != "tube_drifts_mm"
        },
        "t3_paired_recovery": {
            k: v for k, v in t23["paired_recovery"].items() if k not in ("ik_cosines", "gripper_cosines")
        },
        "t4_subtask_steering": {
            k: v for k, v in t4.items() if k not in ("cosines", "pathology_records", "snrs")
        },
        "t5_spatial_2x2_grounding": spatial_2x2,
        "t6_sim_lego_hold": sim_hold_metrics,
        "diagnostics": {
            k: v
            for k, v in diag.items()
            if k not in ("cos_a0_grad_norm_list", "cos_anchor_delta_list", "mean_signed_grad_phys")
        },
        "integrity": {
            "pathology_rate": pathology_rate,
            "z_plunge_rate": float(np.mean([p["z_plunge"] for p in all_pathologies])) if all_pathologies else 0.0,
            "gripper_stage_cheat_rate": float(np.mean([p["gripper_stage_cheat"] for p in all_pathologies])) if all_pathologies else 0.0,
            "nullspace_wrist_roll_rate": float(np.mean([p["nullspace_wrist_roll"] for p in all_pathologies])) if all_pathologies else 0.0,
            "grad_snr_cos": grad_snr_cos,
        },
        "anchors": anchor_records,
        "trace_anchors": trace_rows,
        "stage_tendencies": stage_stats,
    }
    (probe_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2))

    metrics = [
        Metric(
            "headline.val_rtg_corr",
            "Causal Val Q_60 vs G_t corr",
            good="high",
            warn=0.75,
            bad=0.55,
            primary=True,
            trend=True,
            note="Causal 60-step Pearson correlation between Q(s_t, c_orig, a_t) and empirical return-to-go G_t.",
        ),
        Metric(
            "t1_calibration.val_cf_coord_pinned_gap",
            "Pure target-coord ΔQ (verb-pinned)",
            good="high",
            warn=0.18,
            bad=0.05,
            primary=True,
            trend=True,
            note="Mean Q(move x_true) - Q(move x_swap) across move -> adjust -> release -> push in (with stage verb held fixed).",
        ),
        Metric(
            "t6_sim_lego_hold.val_sim_hold/lr_pair_win_rate",
            "Sim horizontal board A-vs-B target swap win rate",
            good="high",
            warn=0.85,
            bad=0.55,
            baseline=0.50,
            primary=True,
            trend=True,
            note="Fraction of horizontal held-brick scenes where swapping Target A <-> Target B flips Q preference toward the commanded slot.",
        ),
        Metric(
            "t6_sim_lego_hold.val_sim_hold/raw_slot_argmax_err_studs",
            "Sim horizontal board Q-argmax error (studs)",
            good="low",
            fmt=1,
            warn=2.5,
            bad=5.0,
            primary=True,
            trend=True,
            note="Median stud distance from argmax_slot Q(s, c, reach -> slot) (over 16x8 board + 2-stud halo) to the commanded target.",
        ),
        Metric(
            "t6_sim_lego_hold.val_sim_hold/off_board_argmax_rate",
            "Sim off-board Q-argmax rate (6-stud halo)",
            good="low",
            warn=0.05,
            bad=0.25,
            primary=True,
            trend=True,
            note="Fraction of held-brick evaluations where the critic's highest-Q IK reach lands outside the physical 16x8 green board.",
        ),
        Metric(
            "t5_spatial_2x2_grounding.val/ca_quad_win_far",
            "Real-val 2x2 coord × action quad win rate",
            good="high",
            warn=0.75,
            bad=0.40,
            baseline=0.25,
            primary=True,
            trend=True,
            note="Fraction of real val move frames where BOTH a_true wins under c_true AND a_redirect wins under c_swap (chance 0.25).",
        ),
        Metric(
            "t1_calibration.val_verb_lift_gap",
            "Stage-verb prior lift ΔQ",
            good="none",
            primary=False,
            trend=False,
            note="Mean Q(release/push_in) - Q(move x_true) on identical post-move states (measures reliance on stage verb alone).",
        ),
        Metric(
            "t6_sim_lego_hold.val_sim_hold/lr_pair_interaction",
            "Sim horizontal board A-vs-B swap ΔQ",
            good="high",
            warn=0.10,
            bad=0.01,
            primary=False,
            trend=True,
            note="Mean 0.5 * ((Q(c_A, a_A) - Q(c_A, a_B)) + (Q(c_B, a_B) - Q(c_B, a_A))) on identical visual observations.",
        ),
        Metric(
            "t6_sim_lego_hold.val_sim_hold/grad_pair_contrast_cos",
            "Sim held-brick ∇_a Q target-swap cosine",
            good="high",
            warn=0.50,
            bad=0.10,
            primary=False,
            trend=True,
            note="Cosine similarity between (a*(c_B) - a*(c_A)) fingertip shift and (P_B - P_A) from a stationary held-brick pose.",
        ),
        Metric(
            "diagnostics.resurfaced_tip_shift_med_mm",
            "Proposal fingertip shift (mm)",
            good="none",
            fmt=1,
            primary=False,
            trend=False,
            note="Median max 3D fingertip shift of 1-step resurfaced proposals.",
        ),
    ]

    panels: list[Panel] = []
    # --no-video reruns keep previously rendered videos registered in the manifest
    wrote_scene_video = wrote_scene_video or (probe_dir / "scene_critic_video.mp4").is_file()
    wrote_cf_video = wrote_cf_video or (probe_dir / "counterfactual_coord_swap.mp4").is_file()
    if wrote_sim_hold_grid or (probe_dir / "sim_lego_hold_grid.png").is_file():
        panels.append(
            Panel(
                "sim_lego_hold_grid.png",
                "Held-Brick Horizontal Board Q-Maps: Side-by-Side Target A vs Target B + 6-Stud Off-Board Halo",
                how=(
                    "8 horizontal-board (top-right yellow (0,0) corner) held-brick scenes in Top-Camera orientation. "
                    "Col 1: real Top Camera scene with Target A (red) & Target B (cyan). "
                    "Col 2 & 3: Q(s, Target A, IK -> slot) vs Q(s, Target B, IK -> slot) on the exact same observation "
                    "and shared color scale, including 6 stud-lines outside all 4 edges of the dashed 16x8 board. "
                    "Col 4: ΔQ = Q(Target A) - Q(Target B)."
                ),
                primary=True,
            )
        )
    panels.append(
        Panel(
            "overview.png",
            "Causal 60-step val value timeline & per-stage critic trajectory tendencies",
            how=(
                "Top: causal Q_60 vs empirical G_t, verb-pinned Q(move x_true), and switched-coordinate Q(move x_swap). "
                "Bottom: per-stage median fingertip push (dX, dY, dZ mm), gripper delta (deg), and piece/target swap steering."
            ),
            primary=True,
        )
    )
    if wrote_scene_video:
        panels.append(
            Panel(
                "scene_critic_video.mp4",
                "Held-out val scene video with live V, causal Q_60, Advantage, G_t & critic trajectory a*",
                how=(
                    "Top | Wrist native 640x480 views with cyan = demonstrated 2.0 s path a_0, orange = "
                    "critic-suggested path a*(c_true), green crosshair = target landmark, and synchronized "
                    "live V, Q_60, A, G_t curves underneath."
                ),
                primary=True,
            )
        )
    if wrote_cf_video:
        panels.append(
            Panel(
                "counterfactual_coord_swap.mp4",
                "Side-by-side counterfactual video: Original critic vs Switched Target Coordinate evolving over time",
                how=(
                    "Left = original target prompt; Right = target board coordinate switched at `move` onset (yellow dashed line) "
                    "and held across `move -> adjust -> release -> push in` as the robot places the brick at the original spot."
                ),
                primary=True,
            )
        )
    panels.append(
        Panel(
            "diagnostics.png",
            "Value/logit clamping & action-sensitivity diagnostic breakdown",
            how="Decomposes gradient orthogonality to a_0, v_logits clamping, trust-region ΔQ curve, and mean signed joint gradient bias.",
            primary=False,
        )
    )

    # Stage-organized Action Sim videos (primary trajectory view per stage)
    for rel_mp4, verb, slot_i, row in stage_sim_panels:
        panels.append(
            Panel(
                rel_mp4,
                f"Action Sim [{verb} #{slot_i}]: {row['unit']} ({row['seg_pos']}, f{row['frame_idx']}, {row['frame_idx'] / cfg.fps:.1f}s) — {row['subtask']}",
                how=(
                    "4-arm MuJoCo physics execution + real 2.0 s wrist/top camera clip: "
                    "grey/black = init a_0 (command + real follower), blue = critic a*(c_true), "
                    "purple = a*(c_swap), green = a*(c_true) x3 ungated."
                ),
                primary=True,
            )
        )

    # Stage-organized 3D Proposal Inspectors + full all-stage 3D inspector
    for rel_html, verb, n_v in stage_html_panels:
        panels.append(
            Panel(
                rel_html,
                f"3D Proposal Inspector — Stage: {verb} ({n_v} keyframes)",
                how=(
                    "Interactive 3D task-space & joint-space inspector filtered to `" + verb + "` frames: "
                    "black = recorded a_0, blue = critic a*(c_true), purple = a*(c_swap), green = a*(c_true) x3 ungated."
                ),
                primary=True,
            )
        )
    panels.append(
        Panel(
            "proposals_3d.html",
            f"3D Proposal Inspector — All Stages ({len(trace_records)} keyframes)",
            how=(
                "Black = recorded a_0; blue = critic a*(c_true); purple = a*(c_swap); "
                f"green = a*(c_true) x{AMPLIFIED_TRUST_MULT:g} ungated across all {len(trace_records)} val keyframes."
            ),
            primary=True,
        )
    )
    for idx_a, rec in enumerate(anchor_records):
        panels.append(
            Panel(
                f"anchors/anchor{idx_a:02d}.png",
                f"anchor{idx_a:02d}: {rec['category']} — {rec['caption']}",
                how="Wrist & top camera reprojections with a*(c_true) vs a*(c_swap), target landmarks, 7-DOF shifts, and dQ/dc heatmap.",
                primary=False,
            )
        )

    write_index(
        str(probe_dir),
        sys.modules[__name__],
        title="FlowDPG Critic Scrutiny",
        claim="Does Q_phi track causal returns, collapse when target coordinates switch, and produce unsuppressed, target-directed 7-DOF action gradients?",
        group="Critic",
        metrics=metrics,
        panels=panels,
        summary=summary_payload,
    )
    logger.info(
        "[FlowDPG Validation] Go/No-Go=%s | rtg_corr=%.3f coord_dQ=%+.3f verb_lift=%+.3f instate_win=%.1f%% shift=%.1fmm tube=%.1fmm rec=%.1f%% steer=%.1f%% -> %s",
        go_no_go,
        headline["val_rtg_corr"],
        timeline["metrics"]["val_cf_coord_pinned_gap"],
        timeline["metrics"]["val_verb_lift_gap"],
        headline["instate_action_win_rate"] * 100.0,
        diag["resurfaced_tip_shift_med_mm"],
        headline["clean_tube_drift_med_mm"],
        headline["paired_recovery_cos_pos"] * 100.0,
        headline["pairwise_steer_xy_cos_pos"] * 100.0,
        probe_dir,
    )
    return summary_payload
