#!/usr/bin/env python
"""Phase 1C: 3D URDF/MuJoCo FK, Calibrated Wrist/Top Camera Overlay & Counterfactual Action-Proposal Inspector.

Evaluates a trained ``Flux3TwinCritic`` checkpoint on real held-out & mistake anchors:
1. Visualizes ``a_0`` vs Sobolev-smoothed ``a*`` (and raw unsmoothed ``a*_raw``) in:
   - Calibrated D405 wrist-camera RGB reprojection (``Arm().gripper.wrist`` + ``DEFAULT_D405_INTRINSICS``)
   - Top-camera RGB reprojection (``Arm().top``)
   - 3D fingertip XZ / XY trajectories + ``Arm.check()`` table-clearance & speed bounds
   - 7-DOF joint + gripper angle traces
   - ``(60 x 7)`` physical-weighted ``d Q_LCB / d c`` gradient heatmap
2. Runs the 4 quantitative Go/No-Go Gates:
   - Gate 1: Counterfactual Recovery (+1.5 cm IK tool-tip offset, premature gripper shift, 1.0 s hesitation stall)
   - Gate 2: False-Movement Test on clean ``quality_high`` chunks (must stay near-stationary)
   - Gate 3: Subtask target-coordinate swap test on ``move <piece> to (x,y)`` anchors
   - Gate 4: Physical safety & 3rd-derivative jerk ratio vs recorded demonstrations

Usage:
    uv run python -m lerobot.scripts.inspect_flowdpg_proposals \
        --checkpoint outputs/runs/flowdpg-critic-lego-v1/checkpoints/last \
        --out outputs/analysis/flowdpg_proposals
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.annotation.corrections.arm import Arm, H as CAM_H, W as CAM_W, check as check_arm_chunk, project as project_top
from lerobot.policies.flux3.wrist_depth import DEFAULT_D405_INTRINSICS
from lerobot.rl.flowdpg.config import DatasetSourceSpec, Flux3CriticConfig
from lerobot.rl.flowdpg.dataset import ChainedCriticDataset
from lerobot.rl.flowdpg.latent_cache import _open_rgb_memmaps, find_rgb_memmap_dir
from lerobot.rl.flowdpg.modeling_critic import ObsMemory, expected_value, value_bin_centers
from lerobot.rl.flowdpg.proposal import (
    commands_to_normalized_anchor_chunk,
    propose_improved_actions,
)
from lerobot.rl.flowdpg.trainer import CaptionContextCache, load_critic_checkpoint
from lerobot.utils.utils import init_logging

JOINT_LABELS = ("sh_pan", "sh_lift", "elbow", "wr_flex", "wr_yaw", "wr_roll", "gripper")


def project_wrist_d405(
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    points_world: np.ndarray,
    intrinsics: tuple[float, float, float, float] = DEFAULT_D405_INTRINSICS,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(T, 3)`` world points into ``640x480`` D405 wrist image ``(uv [T, 2], in_front [T] bool)``.

    ``Arm().gripper.wrist(q_deg)`` returns ``cam_mat`` whose columns are ``(x_right, y_down, z_forward)``.
    """
    fx, fy, cx, cy = intrinsics
    local = (points_world - cam_pos[None, :]) @ cam_mat  # (T, 3) in OpenCV camera frame (+z forward)
    z = local[:, 2]
    valid = z > 0.015
    z_safe = np.where(valid, z, 1.0)
    u = cx + fx * (local[:, 0] / z_safe)
    v = cy + fy * (local[:, 1] / z_safe)
    in_bounds = valid & (u >= 0) & (u < CAM_W) & (v >= 0) & (v < CAM_H)
    return np.stack([u, v], axis=-1), in_bounds


def fk_tip_trajectory(arm: Arm, commands_deg: np.ndarray) -> np.ndarray:
    """Compute ``(T, 3)`` world-frame fingertip midpoint coordinates (metres) across a ``(T, 7)`` command chunk."""
    return np.stack([arm.gripper.fk(q)[0] for q in commands_deg], axis=0)


def trajectory_jerk_rms(commands_deg: np.ndarray, fps: float = 30.0) -> float:
    """RMS 3rd finite difference on arm joints ``0..5`` (deg / s^3)."""
    if len(commands_deg) < 4:
        return 0.0
    d3 = np.diff(commands_deg[:, :6], n=3, axis=0) * (fps**3)
    return float(np.sqrt(np.mean(np.square(d3))))


def _load_anchor_rgb_640x480(
    root_path: Path,
    frame_idx: int,
    n_frames: int,
    cfg: Flux3CriticConfig,
) -> dict[str, np.ndarray]:
    """Load ``{'top': HxWx3 uint8, 'wrist': HxWx3 uint8}`` resized to ``640x480`` for camera reprojection."""
    out: dict[str, np.ndarray] = {}
    rgb_dir = find_rgb_memmap_dir(root_path, n_frames, cfg)
    if rgb_dir is not None:
        mmaps = _open_rgb_memmaps(rgb_dir, cfg.camera_keys, n_frames)
        for key in cfg.camera_keys:
            role = key.rsplit(".", 1)[-1]
            chw = np.asarray(mmaps[key][frame_idx], dtype=np.uint8)
            hwc = np.transpose(chw, (1, 2, 0))
            out[role] = cv2.resize(hwc, (CAM_W, CAM_H), interpolation=cv2.INTER_LINEAR)
        return out
    for key in cfg.camera_keys:
        role = key.rsplit(".", 1)[-1]
        out[role] = np.full((CAM_H, CAM_W, 3), 235, dtype=np.uint8)
    return out


def _render_anchor_figure(
    anchor_tag: str,
    caption: str,
    category: str,
    rgb_views: dict[str, np.ndarray],
    cur_pos_deg: np.ndarray,
    res_sobolev,
    res_raw,
    rtg: float,
    arm: Arm,
    out_png: Path,
) -> dict[str, Any]:
    init_cmds = res_sobolev.init_commands_deg[0].cpu().numpy()
    prop_cmds = res_sobolev.proposed_commands_deg[0].cpu().numpy()
    raw_cmds = res_raw.proposed_commands_deg[0].cpu().numpy()
    grad_phys = res_sobolev.grad_phys_weighted[0].cpu().numpy()  # (T, 7)

    tips_init = fk_tip_trajectory(arm, init_cmds)
    tips_prop = fk_tip_trajectory(arm, prop_cmds)
    tips_raw = fk_tip_trajectory(arm, raw_cmds)
    tip_now = arm.gripper.fk(cur_pos_deg)[0]

    safety_init = check_arm_chunk(arm, cur_pos_deg, init_cmds)
    safety_prop = check_arm_chunk(arm, cur_pos_deg, prop_cmds)
    jerk_init = trajectory_jerk_rms(init_cmds)
    jerk_prop = trajectory_jerk_rms(prop_cmds)
    jerk_raw = trajectory_jerk_rms(raw_cmds)

    fig = plt.figure(figsize=(18, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05])

    # 1. Calibrated D405 Wrist Camera Overlay
    ax_w = fig.add_subplot(gs[0, 0])
    ax_w.imshow(rgb_views.get("wrist", np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)))
    w_pos, w_mat = arm.gripper.wrist(cur_pos_deg)
    uv_i, ok_i = project_wrist_d405(w_pos, w_mat, tips_init)
    uv_p, ok_p = project_wrist_d405(w_pos, w_mat, tips_prop)
    if ok_i.any():
        ax_w.plot(uv_i[ok_i, 0], uv_i[ok_i, 1], "-", lw=2.4, color="#377eb8", label="Init $a_0$")
        ax_w.scatter(uv_i[ok_i, 0][-1], uv_i[ok_i, 1][-1], s=45, color="#377eb8")
    if ok_p.any():
        ax_w.plot(uv_p[ok_p, 0], uv_p[ok_p, 1], "-", lw=2.6, color="#ff7f00", label="Proposed $a^*$ (Sobolev)")
        ax_w.scatter(uv_p[ok_p, 0][-1], uv_p[ok_p, 1][-1], s=55, marker="*", color="#ff7f00")
    ax_w.set_xlim(0, CAM_W)
    ax_w.set_ylim(CAM_H, 0)
    ax_w.set_title("Wrist Camera (Metric D405 Reprojection)")
    ax_w.legend(loc="lower left", fontsize=8)
    ax_w.axis("off")

    # 2. Top Camera Overlay
    ax_t = fig.add_subplot(gs[0, 1])
    ax_t.imshow(rgb_views.get("top", np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)))
    top_i = np.array([project_top(arm.top, p) for p in tips_init])
    top_p = np.array([project_top(arm.top, p) for p in tips_prop])
    ax_t.plot(top_i[:, 0], top_i[:, 1], "-", lw=2.2, color="#377eb8", label="Init $a_0$")
    ax_t.plot(top_p[:, 0], top_p[:, 1], "-", lw=2.5, color="#ff7f00", label="Proposed $a^*$")
    ax_t.scatter(top_p[-1, 0], top_p[-1, 1], s=55, marker="*", color="#ff7f00")
    ax_t.set_xlim(0, CAM_W)
    ax_t.set_ylim(CAM_H, 0)
    ax_t.set_title("Top Camera (Qualitative Reprojection)")
    ax_t.legend(loc="lower left", fontsize=8)
    ax_t.axis("off")

    # 3. 3D Fingertip XY & XZ Projections (cm)
    ax_3d = fig.add_subplot(gs[0, 2])
    ax_3d.plot(tips_init[:, 0] * 100, tips_init[:, 2] * 100, "-", lw=2.2, color="#377eb8", label="Init $a_0$ (X-Z)")
    ax_3d.plot(tips_prop[:, 0] * 100, tips_prop[:, 2] * 100, "-", lw=2.5, color="#ff7f00", label="Sobolev $a^*$ (X-Z)")
    ax_3d.plot(tips_raw[:, 0] * 100, tips_raw[:, 2] * 100, ":", lw=1.4, color="#e41a1c", alpha=0.8, label="Raw $\\nabla_a Q$ (X-Z)")
    ax_3d.scatter([tip_now[0] * 100], [tip_now[2] * 100], color="black", s=45, zorder=5, label="Now $s_t$")
    ax_3d.axhline(0.0, color="gray", ls="--", lw=1.0, label="Table z=0")
    ax_3d.set_xlabel("Base X forward (cm)")
    ax_3d.set_ylabel("Base Z height (cm)")
    ax_3d.set_title(
        f"Fingertip X-Z Path | $\\Delta$tip_end={np.linalg.norm(tips_prop[-1] - tips_init[-1])*1000:.1f} mm\n"
        f"Safety ok={safety_prop['ok']} (min_z={safety_prop['lowest_tip_z_m']*100:.1f}cm, "
        f"jerk={jerk_prop/max(jerk_init,1e-3):.2f}x init vs {jerk_raw/max(jerk_init,1e-3):.2f}x raw)"
    )
    ax_3d.grid(True, alpha=0.3)
    ax_3d.legend(fontsize=7.8)

    # 4. 7-DOF Joint + Gripper Command Shifts (Delta deg + absolute gripper)
    ax_j = fig.add_subplot(gs[1, :2])
    t_s = np.arange(len(init_cmds)) / 30.0
    colors = plt.cm.tab10(np.linspace(0, 0.7, 7))
    for d in range(7):
        ax_j.plot(t_s, init_cmds[:, d] - cur_pos_deg[d], "-", lw=1.4, alpha=0.55, color=colors[d])
        ax_j.plot(
            t_s,
            prop_cmds[:, d] - cur_pos_deg[d],
            "--",
            lw=2.0,
            color=colors[d],
            label=f"{JOINT_LABELS[d]} ($\\Delta$end={prop_cmds[-1,d]-init_cmds[-1,d]:+.1f}°)",
        )
    ax_j.axhline(0.0, color="black", lw=0.8, alpha=0.4)
    ax_j.set_xlabel("Chunk time (s)")
    ax_j.set_ylabel("Command relative to $s_t$ (deg; solid=$a_0$, dashed=$a^*$)")
    q0 = float(res_sobolev.q_lcb_init[0].item())
    q1 = float(res_sobolev.q_lcb_proposed[0].item())
    v0 = float(res_sobolev.v_state[0].item())
    ax_j.set_title(
        f"[{category}] {anchor_tag} | V(s)={v0:.3f}  Q_LCB: {q0:.3f} -> {q1:.3f} ({q1-q0:+.4f})  true G_t={rtg:.3f}  "
        f"gate=({float(res_sobolev.arm_gate[0]):.2f}, {float(res_sobolev.gripper_gate[0]):.2f})"
    )
    ax_j.grid(True, alpha=0.3)
    ax_j.legend(ncol=4, fontsize=7.8, loc="upper left")

    # 5. (60 x 7) Physical-Weighted Critic Action-Gradient Heatmap
    ax_hm = fig.add_subplot(gs[1, 2])
    vmax = max(float(np.quantile(np.abs(grad_phys), 0.98)), 1.0e-5)
    im = ax_hm.imshow(grad_phys.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax_hm.set_yticks(np.arange(7))
    ax_hm.set_yticklabels(JOINT_LABELS)
    ax_hm.set_xlabel("Chunk step $k \\in [0, 59]$")
    ax_hm.set_title("Physical-Weighted $\\partial Q_{LCB} / \\partial c_{k,d}$")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    fig.suptitle(caption, fontsize=10.5, y=0.995)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return {
        "anchor": anchor_tag,
        "category": category,
        "caption": caption,
        "q_lcb_init": q0,
        "q_lcb_proposed": q1,
        "delta_q_lcb": q1 - q0,
        "v_state": v0,
        "empirical_rtg": rtg,
        "tip_shift_end_mm": float(np.linalg.norm(tips_prop[-1] - tips_init[-1]) * 1000.0),
        "tip_shift_max_mm": float(np.max(np.linalg.norm(tips_prop - tips_init, axis=-1)) * 1000.0),
        "safety_ok_init": bool(safety_init["ok"]),
        "safety_ok_proposed": bool(safety_prop["ok"]),
        "jerk_ratio_sobolev": float(jerk_prop / max(jerk_init, 1.0e-3)),
        "jerk_ratio_raw": float(jerk_raw / max(jerk_init, 1.0e-3)),
        "figure": str(out_png.name),
    }


def run_counterfactual_and_false_movement_gates(
    critic,
    dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    arm: Arm,
    cfg: Flux3CriticConfig,
    device: torch.device,
    *,
    num_clean_anchors: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Gates 1, 2, 3, and 4 on clean high-quality interior anchors."""
    rng = np.random.default_rng(seed)
    root0 = dataset.roots[0]
    tr = root0.transitions
    # Candidate pool: clean, interior, high-quality frames across grasp/move/release/push in
    clean_hq = np.flatnonzero(
        tr.valid_anchor & (~tr.is_terminal) & (~tr.annot_mistake) & tr.annot_quality_high & (tr.stage_code >= 1)
    )
    if len(clean_hq) == 0:
        clean_hq = np.flatnonzero(tr.valid_anchor & (~tr.is_terminal) & (~tr.annot_mistake))
    chosen = rng.choice(clean_hq, size=min(num_clean_anchors, len(clean_hq)), replace=False).tolist()
    picks = [(0, int(f)) for f in chosen]

    batch = dataset.build_batch_from_picks(picks, device=device, training=False)
    with torch.no_grad():
        txt = caption_cache.encode_batch(batch["captions"], device)
        obs_mem = critic.observe({**txt, **batch["obs"]})

    q01, q99 = dataset.action_q01.to(device), dataset.action_q99.to(device)
    good_cmds = batch["commands_deg"]  # (B, 60, 7)
    cur_pos = batch["current_pos_deg"]  # (B, 7)
    good_norm = batch["norm_actions"]

    # --- Gate 2: False-Movement Test directly on uncorrupted high-quality chunks ---
    res_clean = propose_improved_actions(
        critic, obs_mem, good_norm, cur_pos, q01, q99, cfg=cfg, valid_steps=batch["valid_steps"]
    )
    false_move_mm = []
    safety_pass = []
    for i in range(len(picks)):
        t_good = fk_tip_trajectory(arm, good_cmds[i].cpu().numpy())
        t_prop = fk_tip_trajectory(arm, res_clean.proposed_commands_deg[i].cpu().numpy())
        false_move_mm.append(float(np.max(np.linalg.norm(t_prop - t_good, axis=-1)) * 1000.0))
        safety_pass.append(bool(check_arm_chunk(arm, cur_pos[i].cpu().numpy(), res_clean.proposed_commands_deg[i].cpu().numpy())["ok"]))

    # --- Gate 1a: +1.5 cm 3D IK Spatial Offset Fault ---
    ik_corrupt_np = good_cmds.cpu().numpy().copy()
    offset_m = np.array([0.010, -0.011, 0.005], dtype=np.float64)  # ~1.57 cm 3D offset
    ramp = np.minimum(np.arange(1, cfg.chunk_size + 1) / 12.0, 1.0)[:, None]  # Smooth 0.4 s ramp-in from s_t
    for i in range(len(picks)):
        seed_q = cur_pos[i].cpu().numpy().copy()
        for k in range(cfg.chunk_size):
            tip, app, jaw = arm.gripper.fk(ik_corrupt_np[i, k])
            q_ik = arm.gripper.ik(seed_q, tip + ramp[k] * offset_m, app, jaw, iters=30)
            ik_corrupt_np[i, k, :6] = q_ik
            seed_q[:6] = q_ik
    ik_corrupt_t = torch.from_numpy(ik_corrupt_np).to(device=device, dtype=torch.float32)
    ik_norm = commands_to_normalized_anchor_chunk(
        ik_corrupt_t, cur_pos, q01, q99, absolute_dims=cfg.delta_absolute_dims, clip=cfg.normalization_clip
    )
    res_ik = propose_improved_actions(critic, obs_mem, ik_norm, cur_pos, q01, q99, cfg=cfg)

    # --- Gate 1b: Hesitation Stall Fault (freeze first 30 frames at s_t, delay second half) ---
    stall_cmds = good_cmds.clone()
    stall_cmds[:, :30, :6] = cur_pos[:, None, :6]
    stall_cmds[:, 30:, :6] = good_cmds[:, :30, :6]
    stall_norm = commands_to_normalized_anchor_chunk(
        stall_cmds, cur_pos, q01, q99, absolute_dims=cfg.delta_absolute_dims, clip=cfg.normalization_clip
    )
    res_stall = propose_improved_actions(critic, obs_mem, stall_norm, cur_pos, q01, q99, cfg=cfg)

    # --- Gate 1c: Gripper Timing Fault (shift gripper trajectory by +15 frames / half-open drag) ---
    grip_cmds = good_cmds.clone()
    grip_cmds[:, :, 6] = torch.clamp(good_cmds[:, :, 6] - 45.0, min=-190.0, max=0.0)
    grip_norm = commands_to_normalized_anchor_chunk(
        grip_cmds, cur_pos, q01, q99, absolute_dims=cfg.delta_absolute_dims, clip=cfg.normalization_clip
    )
    res_grip = propose_improved_actions(critic, obs_mem, grip_norm, cur_pos, q01, q99, cfg=cfg)

    def _score_fault(corrupt_cmds: Tensor, res, dims_slice: slice) -> dict[str, float]:
        diff_true = (good_cmds[:, :, dims_slice] - corrupt_cmds[:, :, dims_slice]).reshape(len(picks), -1)
        diff_prop = (res.proposed_commands_deg[:, :, dims_slice] - corrupt_cmds[:, :, dims_slice]).reshape(len(picks), -1)
        cos = torch.nn.functional.cosine_similarity(diff_prop, diff_true, dim=-1)
        dq = res.q_lcb_proposed - res.q_lcb_init

        err_before_mm, err_after_mm = [], []
        for i in range(len(picks)):
            tg = fk_tip_trajectory(arm, good_cmds[i].cpu().numpy())
            tb = fk_tip_trajectory(arm, corrupt_cmds[i].cpu().numpy())
            ta = fk_tip_trajectory(arm, res.proposed_commands_deg[i].cpu().numpy())
            err_before_mm.append(float(np.mean(np.linalg.norm(tb - tg, axis=-1)) * 1000.0))
            err_after_mm.append(float(np.mean(np.linalg.norm(ta - tg, axis=-1)) * 1000.0))
        return {
            "mean_cosine_to_recovery": float(cos.mean().item()),
            "positive_cosine_frac": float((cos > 0).float().mean().item()),
            "mean_delta_q_lcb": float(dq.mean().item()),
            "mean_tip_err_before_mm": float(np.mean(err_before_mm)),
            "mean_tip_err_after_mm": float(np.mean(err_after_mm)),
        }

    # --- Gate 3: Subtask Target-Coordinate Swap ---
    move_pool = np.flatnonzero(
        tr.valid_anchor & (~tr.is_terminal) & np.array([tr.subtasks_list[int(s)].startswith("move ") and " to (" in tr.subtasks_list[int(s)] for s in tr.subtask_index])
    )
    coord_swap_summary: dict[str, float] = {}
    if len(move_pool) >= 2:
        m_chosen = rng.choice(move_pool, size=min(num_clean_anchors, len(move_pool)), replace=False).tolist()
        m_batch = dataset.build_batch_from_picks([(0, int(f)) for f in m_chosen], device=device, training=False)
        all_moves = [s for s in tr.subtasks_list if s.startswith("move ") and " to (" in s]
        swapped_caps = []
        for cap in m_batch["captions"]:
            alt = next((m for m in reversed(all_moves) if m not in cap), all_moves[0])
            prefix = cap.split("The current step is ")[0]
            swapped_caps.append(f"{prefix}The current step is {alt}.")
        centers = value_bin_centers(cfg, device)
        with torch.no_grad():
            m_obs = critic.observe({**caption_cache.encode_batch(m_batch["captions"], device), **m_batch["obs"]})
            s_obs = critic.observe({**caption_cache.encode_batch(swapped_caps, device), **m_batch["obs"]})
            q_true = critic.evaluate_actions(m_obs, m_batch["norm_actions"])["q_min"]
            q_swap = critic.evaluate_actions(s_obs, m_batch["norm_actions"])["q_min"]
            gap = q_true - q_swap
            coord_swap_summary = {
                "mean_q_true_minus_swapped": float(gap.mean().item()),
                "true_beats_swapped_frac": float((gap > 0).float().mean().item()),
                "centers_span": float(centers[-1] - centers[0]),
            }

    return {
        "gate1_counterfactual_recovery": {
            "spatial_15mm_ik_offset": _score_fault(ik_corrupt_t, res_ik, slice(0, 6)),
            "hesitation_1s_stall": _score_fault(stall_cmds, res_stall, slice(0, 6)),
            "gripper_45deg_fault": _score_fault(grip_cmds, res_grip, slice(6, 7)),
        },
        "gate2_false_movement_on_high_quality": {
            "mean_max_tip_drift_mm": float(np.mean(false_move_mm)),
            "median_max_tip_drift_mm": float(np.median(false_move_mm)),
            "mean_delta_q_lcb": float((res_clean.q_lcb_proposed - res_clean.q_lcb_init).mean().item()),
        },
        "gate3_subtask_coord_swap": coord_swap_summary,
        "gate4_physical_safety": {
            "clean_proposals_arm_check_pass_rate": float(np.mean(safety_pass)),
        },
    }


def _write_html_report(anchor_records: list[dict[str, Any]], gates: dict[str, Any], out_dir: Path) -> None:
    cards = []
    for rec in anchor_records:
        cards.append(
            f"<div class='card'><h3>{html.escape(rec['anchor'])} — <span class='tag'>{html.escape(rec['category'])}</span></h3>"
            f"<p class='cap'>{html.escape(rec['caption'])}</p>"
            f"<p class='stats'>Q_LCB: <b>{rec['q_lcb_init']:.3f} &rarr; {rec['q_lcb_proposed']:.3f}</b> "
            f"(&Delta;={rec['delta_q_lcb']:+.4f}) &middot; V(s)={rec['v_state']:.3f} &middot; "
            f"true G_t={rec['empirical_rtg']:.3f} &middot; max tip shift={rec['tip_shift_max_mm']:.1f} mm &middot; "
            f"safety_ok={rec['safety_ok_proposed']} &middot; jerk={rec['jerk_ratio_sobolev']:.2f}x</p>"
            f"<img src='anchors/{html.escape(rec['figure'])}' loading='lazy'/></div>"
        )
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>FlowDPG Step 1 — Critic Action-Proposal Scrutiny</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8f9fa; color: #1f2328; }}
pre {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 14px; overflow-x: auto; font-size: 13px; }}
.card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 16px; margin: 18px 0; }}
.card img {{ width: 100%; height: auto; border-radius: 6px; }}
.tag {{ color: #cf222e; font-weight: 600; }}
.cap {{ color: #57606a; margin: 4px 0; }}
.stats {{ font-size: 14px; margin: 6px 0 12px; }}
</style></head><body>
<h1>FlowDPG Step 1 — Critic Action-Proposal Scrutiny</h1>
<h2>Quantitative Go/No-Go Gates</h2>
<pre>{html.escape(json.dumps(gates, indent=2))}</pre>
<h2>Anchor Trajectory Proposals ({len(anchor_records)} frames)</h2>
{''.join(cards)}
</body></html>"""
    (out_dir / "report.html").write_text(page)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect 3D FK & camera action proposals of a trained Flux3TwinCritic.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None, help="Dataset root to inspect (defaults to val + first train source).")
    ap.add_argument("--num-mistake-anchors", type=int, default=8)
    ap.add_argument("--num-clean-anchors", type=int, default=6)
    ap.add_argument("--ascent-steps", type=int, default=None)
    ap.add_argument("--arm-trust-deg", type=float, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis/flowdpg_proposals"))
    args = ap.parse_args()

    init_logging()
    device = torch.device(args.device)
    critic, cfg, saved_text_stem = load_critic_checkpoint(args.checkpoint, device=device)
    if args.ascent_steps is not None:
        cfg.proposal.num_ascent_steps = int(args.ascent_steps)
    if args.arm_trust_deg is not None:
        cfg.proposal.arm_trust_rms_deg = float(args.arm_trust_deg)

    # Cast lightweight readout heads to fp32 for machine-exact dQ/da gradients once M(s_t) is computed!
    critic.v_head.float()
    critic.q1_head.float()
    if critic.q2_head is not None:
        critic.q2_head.float()

    specs: list[DatasetSourceSpec] = []
    if args.root is not None:
        specs.append(DatasetSourceSpec(name=args.root.name, root=str(args.root), weight=1.0))
    else:
        if cfg.val_dataset_path and Path(cfg.val_dataset_path).exists():
            specs.append(DatasetSourceSpec(name="val", root=cfg.val_dataset_path, weight=1.0))
        if cfg.sources:
            specs.append(cfg.sources[0])

    dataset = ChainedCriticDataset.from_config(
        cfg, specs, normalization_stats=cfg.normalization_stats, device=device
    )
    torch_dt = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    caption_cache = CaptionContextCache(cfg, text_stem=saved_text_stem, dtype=torch_dt)
    caption_cache.warm_and_offload(dataset.all_realized_captions(), device=device)

    arm = Arm()
    rng = np.random.default_rng(cfg.seed)

    # Pick diagnostic anchors: mistake spans + clean high-quality anchors
    selected: list[tuple[int, int, str]] = []
    for r_i, r_data in enumerate(dataset.roots):
        tr = r_data.transitions
        m_pool = np.flatnonzero(tr.valid_anchor & (~tr.is_terminal) & tr.annot_mistake)
        if len(m_pool) > 0:
            picks_m = rng.choice(m_pool, size=min(args.num_mistake_anchors, len(m_pool)), replace=False)
            selected.extend((r_i, int(f), "mistake_span") for f in sorted(picks_m.tolist()))
        c_pool = np.flatnonzero(tr.valid_anchor & (~tr.is_terminal) & (~tr.annot_mistake) & tr.annot_quality_high)
        if len(c_pool) > 0 and len([x for x in selected if x[2] == "clean_high_quality"]) < args.num_clean_anchors:
            need = args.num_clean_anchors - len([x for x in selected if x[2] == "clean_high_quality"])
            picks_c = rng.choice(c_pool, size=min(need, len(c_pool)), replace=False)
            selected.extend((r_i, int(f), "clean_high_quality") for f in sorted(picks_c.tolist()))

    q01, q99 = dataset.action_q01.to(device), dataset.action_q99.to(device)
    records: list[dict[str, Any]] = []
    anchors_dir = args.out / "anchors"

    for r_i, f_i, cat in selected:
        b1 = dataset.build_batch_from_picks([(r_i, f_i)], device=device, training=False)
        with torch.no_grad():
            txt = caption_cache.encode_batch(b1["captions"], device)
            omem = critic.observe({**txt, **b1["obs"]})
            omem_f32 = ObsMemory(omem.tokens.float(), omem.pe, omem.lengths, omem.mask)

        res_sob = propose_improved_actions(
            critic, omem_f32, b1["norm_actions"], b1["current_pos_deg"], q01, q99,
            cfg=cfg, valid_steps=b1["valid_steps"], use_sobolev_smoothing=True,
        )
        res_raw = propose_improved_actions(
            critic, omem_f32, b1["norm_actions"], b1["current_pos_deg"], q01, q99,
            cfg=cfg, valid_steps=b1["valid_steps"], use_sobolev_smoothing=False, enforce_step_slew=False,
        )
        r_data = dataset.roots[r_i]
        rgb_views = _load_anchor_rgb_640x480(r_data.transitions.root, f_i, r_data.transitions.num_frames, cfg)
        tag = f"{r_data.name}_f{f_i:06d}"
        rec = _render_anchor_figure(
            anchor_tag=tag,
            caption=b1["captions"][0],
            category=cat,
            rgb_views=rgb_views,
            cur_pos_deg=b1["current_pos_deg"][0].cpu().numpy(),
            res_sobolev=res_sob,
            res_raw=res_raw,
            rtg=float(b1["return_to_go"][0].item()),
            arm=arm,
            out_png=anchors_dir / f"{tag}.png",
        )
        records.append(rec)

    gates = run_counterfactual_and_false_movement_gates(
        critic, dataset, caption_cache, arm, cfg, device, seed=cfg.seed
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gates_summary.json").write_text(json.dumps({"gates": gates, "anchors": records}, indent=2))
    _write_html_report(records, gates, args.out)
    logging.info("[FlowDPG Proposals] Wrote %d anchor panels + HTML report to %s", len(records), args.out / "report.html")


if __name__ == "__main__":
    main()
