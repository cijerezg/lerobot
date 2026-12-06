#!/usr/bin/env python3
"""Offline 6-layer token trajectory extractor for Token Orbits (FLUX 3 Action).

Extracts hidden representations across 6 DiT layers (early modality blocks -> mid -> late joint blocks)
for 629 clickable tokens across curated 1-cycle and 2-cycle manipulation clips
(`approach -> grasp -> move -> release`), projects them into three exact 3D linear spaces
(`orbit`, `stream`, `cloud`) with Procrustes layer alignment, computes Cycle-1 vs Cycle-2
recurrence in full hidden space, and writes a zero-GPU interactive viewer bundle.

Usage (when GPU is free):
    uv run python lerobot/adhocs/token_orbits/extract.py \
        --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model

Zero-GPU dry-run verification (real camera frames, real depth, real FK & state/actions, synthetic DiT latents):
    uv run python lerobot/adhocs/token_orbits/extract.py --dry-run-cpu
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
from pathlib import Path

import draccus
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor

from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.policies.flux3.f3 import packing
from lerobot.policies.flux3.wrist_depth import (
    fine_tool_grid,
    fold_wrist_depth_tokens,
    wrist_camera_grid,
    wrist_depth_observation_key,
)
from lerobot.probes.base import ProbablePolicy
from lerobot.probes.utils import (
    COMMAND_HISTORY_KEY,
    MOTOR_TORQUE_KEY,
    build_episode_index,
    load_extra_dataset,
    probe_frame_inputs,
    register_config_choices,
)
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.rl_flux3 import render_caption
from lerobot.robots.rebot_b601_follower.kinematics import RebotKinematics
from lerobot.utils.constants import OBS_STATE
from lerobot.utils.motor_velocity import VELOCITY_KEY
from lerobot.utils.utils import init_logging

GRID = 13  # 416 / 32 = 13x13 spatial tokens per camera / depth grid
THUMB_CELL = 12  # 12 px per patch -> 156x156 per view (exact 13x13 grid alignment)
THUMB_SIDE = GRID * THUMB_CELL  # 156 px
TEXT_KEEP = 36  # covers chat template + full prompt + verb/object slots + assistant turn
DEFAULT_LAYERS = [1, 4, 8, 15, 23, 32]  # 0-indexed out of 33 blocks (5 own + 28 joint)

PHASE_ORDER = ("approach", "grasp", "move", "release")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config_rl.yaml", help="Pipeline YAML config path.")
    p.add_argument(
        "--checkpoint",
        default="outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model",
        help="FLUX 3 pretrained_model directory.",
    )
    p.add_argument(
        "--clips",
        default="lerobot/adhocs/token_orbits/clips.json",
        help="JSON manifest of 1-cycle and 2-cycle clips.",
    )
    p.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=DEFAULT_LAYERS,
        help="0-indexed DiT block indices to track (0..4 = own stream, 5..32 = joint blocks).",
    )
    p.add_argument(
        "--step-frames",
        type=int,
        default=6,
        help="Frame stride along each clip (6 frames @ 30Hz = 5.0 Hz, i.e. 200ms per point).",
    )
    p.add_argument(
        "--sampling-step",
        type=int,
        default=0,
        help="UniPC denoising step to hook (0 = first pass, -1 = final denoising pass).",
    )
    p.add_argument(
        "--caption-mode",
        choices=("subtask", "fixed"),
        default="subtask",
        help="'subtask' renders the current subtask clause; 'fixed' holds subtask fixed to see pure visual/state cycling.",
    )
    p.add_argument("--noise-seed", type=int, default=0, help="Fixed flow-noise seed across all frames.")
    p.add_argument("--device", default="cuda", help="Inference device ('cuda' or 'cpu').")
    p.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="Zero-GPU mode: real images/depth/FK/state/actions + realistic synthetic 6-layer DiT trajectories.",
    )
    p.add_argument(
        "--out",
        default="outputs/analysis/token_orbits/latest",
        help="Output bundle directory.",
    )
    return p.parse_args()


def _load_pipeline_cfg(config_path: str) -> TrainRLServerPipelineConfig:
    import lerobot.rl.flux3.rl_flux3  # noqa: F401
    from lerobot.scripts.rl_offline import _preprocess_config_yaml
    from lerobot.teleoperators import rebot_102_leader, so_leader  # noqa: F401

    register_config_choices()
    cleaned = _preprocess_config_yaml(config_path)
    return draccus.parse(config_class=TrainRLServerPipelineConfig, config_path=cleaned, args=[])


def _phase_of(subtask: str) -> str:
    s = subtask.strip().lower()
    for ph in PHASE_ORDER:
        if s.startswith(ph):
            return ph
    return "other"


def _layer_descriptor(layer_idx: int, own_depth: int = 5, joint_depth: int = 28) -> dict:
    if layer_idx < own_depth:
        stage = "early" if layer_idx < 2 else "pre-fusion"
        return {
            "idx": layer_idx,
            "label": f"L{layer_idx + 1:02d} · Stream {layer_idx + 1}/{own_depth}",
            "short": f"L{layer_idx + 1:02d} Own {layer_idx + 1}",
            "stage": stage,
            "is_joint": False,
            "note": "Modality-isolated block (before cross-stream attention)",
        }
    j = layer_idx - own_depth
    frac = (j + 1) / max(joint_depth, 1)
    stage = "early-joint" if frac <= 0.25 else ("mid-joint" if frac <= 0.72 else "late-joint")
    return {
        "idx": layer_idx,
        "label": f"L{layer_idx + 1:02d} · Joint {j + 1}/{joint_depth}",
        "short": f"L{layer_idx + 1:02d} Joint {j + 1}",
        "stage": stage,
        "is_joint": True,
        "note": "Cross-modal joint DiT block (text + vision + depth + state + action)",
    }


def _build_token_catalog(cfg_policy, fps: float, sample_tok_labels: list[str]) -> list[dict]:
    """Deterministic catalog of 629 clickable tokens across all FLUX 3 streams."""
    tokens: list[dict] = []

    def add(kind: str, group_label: str, label: str, short: str, grid_rc=None, age: str | None = None, extra=None):
        entry = {
            "id": len(tokens),
            "kind": kind,
            "group": group_label,
            "label": label,
            "short": short,
            "grid_rc": grid_rc,
            "age": age,
        }
        if extra:
            entry.update(extra)
        tokens.append(entry)

    # 1. Top camera @ 0s (13x13 = 169)
    for r in range(GRID):
        for c in range(GRID):
            add("img_top", "Top Cam (0s)", f"Top ({r}, {c})", f"Top {r},{c}", grid_rc=[r, c], age="0s")

    # 2. Wrist camera @ 0s (13x13 = 169)
    for r in range(GRID):
        for c in range(GRID):
            add("img_wrist", "Wrist Cam (0s)", f"Wrist ({r}, {c})", f"Wri {r},{c}", grid_rc=[r, c], age="0s")

    # 3. Wrist depth @ 0s (13x13 = 169)
    for r in range(GRID):
        for c in range(GRID):
            add(
                "depth_wrist",
                "Wrist Depth (0s)",
                f"Depth ({r}, {c})",
                f"Dep {r},{c}",
                grid_rc=[r, c],
                age="0s",
                extra={"enters_at_joint": True},
            )

    # 4. State tokens: 6 ages x (pos, vel, torque) = 18
    ages = [f"{round(off / fps, 2):+g}s".replace("+0s", "0s").replace("-0s", "0s") for off in cfg_policy.obs_offsets_frames]
    for s_idx, age in enumerate(ages):
        for sub_idx, sub_kind in enumerate(("pos", "vel", "torque")):
            add(
                "state",
                "Proprio State",
                f"{sub_kind} @ {age}",
                f"{sub_kind} {age}",
                age=age,
                extra={"state_step": s_idx, "state_part": sub_kind, "stream_idx": 3 * s_idx + sub_idx},
            )

    # 5. Action chunk tokens: 60 steps (0..59)
    for a_idx in range(int(cfg_policy.chunk_size)):
        t_ahead = (a_idx + 1) / fps
        add(
            "action",
            "Action Chunk",
            f"act[{a_idx:02d}] +{t_ahead:.2f}s",
            f"a[{a_idx:02d}]",
            age=f"+{t_ahead:.2f}s",
            extra={"chunk_step": a_idx},
        )

    # 6. Text tokens: 0..35
    role_hints = {
        7: "tidy",
        10: "table",
        14: "step",
        16: "PHASE VERB",
        17: "OBJECT",
        27: "speed",
        32: "assistant",
    }
    for t_idx in range(TEXT_KEEP):
        piece = sample_tok_labels[t_idx] if t_idx < len(sample_tok_labels) else "<pad>"
        hint = role_hints.get(t_idx)
        disp = f"txt[{t_idx:02d}] {hint} ({piece!r})" if hint else f"txt[{t_idx:02d}] {piece!r}"
        short = f"txt:{hint.lower().split()[0]}" if hint else f"t[{t_idx:02d}]"
        add("text", "Prompt Text", disp, short, extra={"text_idx": t_idx, "default_piece": piece})

    # 7. Historical snapshot summaries (5) + Future video latent frame summaries (3) = 8
    hist_specs = [
        ("top", "-4s"),
        ("top", "-1s"),
        ("wrist", "-4s"),
        ("wrist", "-1s"),
        ("wrist", "-0.4s"),
    ]
    for cam_short, age in hist_specs:
        add(
            "history_vid",
            "History Video",
            f"{cam_short.title()} Mean @ {age}",
            f"{cam_short[:3]} {age}",
            age=age,
            extra={"cam": cam_short},
        )
    for f_idx, age in enumerate(("+0.2s", "+0.8s", "+1.6s")):
        add(
            "future_vid",
            "Future Video",
            f"Future Wrist #{f_idx + 1} ({age})",
            f"fut {age}",
            age=age,
            extra={"latent_frame": f_idx},
        )

    return tokens


def _curated_presets(tokens: list[dict]) -> list[dict]:
    """Thoughtful 3-4 token combinations that reveal phase orbits without clutter."""
    by_short = {t["short"]: t["id"] for t in tokens}

    def rc_id(kind: str, r: int, c: int) -> int:
        return next(t["id"] for t in tokens if t["kind"] == kind and t["grid_rc"] == [r, c])

    return [
        {
            "id": "multimodal_trio",
            "name": "Multimodal Trio (Wrist + Torque + Action)",
            "desc": "Wrist gripper patch, live motor torque, and immediate action command.",
            "tokens": [
                rc_id("img_wrist", 8, 6),
                by_short["torque 0s"],
                by_short["a[00]"],
            ],
        },
        {
            "id": "contact_loop",
            "name": "Contact & Grasp Loop (Depth + Torque + Pos)",
            "desc": "Near-field wrist depth at fingertips, live torque, and joint position.",
            "tokens": [
                rc_id("depth_wrist", 8, 6),
                by_short["torque 0s"],
                by_short["pos 0s"],
            ],
        },
        {
            "id": "action_wave",
            "name": "Action Horizon Wave (0.03s / 0.7s / 1.8s)",
            "desc": "Immediate, mid-chunk, and far-horizon action tokens phase-shifted in time.",
            "tokens": [
                by_short["a[00]"],
                by_short["a[20]"],
                by_short["a[53]"],
            ],
        },
        {
            "id": "state_delay",
            "name": "Takens State Cascade (0s / -1s / -4s)",
            "desc": "Proprioceptive position tokens across history offsets.",
            "tokens": [
                by_short["pos 0s"],
                by_short["pos -1s"],
                by_short["pos -4s"],
            ],
        },
        {
            "id": "semantic_fusion",
            "name": "Verb + Object + Scene + Action",
            "desc": "Phase verb token, object noun token, table center patch, and mid-horizon action.",
            "tokens": [
                by_short["txt:phase"],
                by_short["txt:object"],
                rc_id("img_top", 6, 6),
                by_short["a[15]"],
            ],
        },
    ]


def _colormap_turbo_like(norm_01: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Clean dark-ocean -> cyan -> gold -> coral colormap for near-field wrist depth [H, W] -> uint8 [H, W, 3]."""
    x = np.clip(norm_01, 0.0, 1.0)
    # Invert so closer to gripper = warmer/brighter!
    inv = 1.0 - x
    r = np.clip(1.5 * inv - 0.15, 0.0, 1.0) ** 0.85
    g = np.sin(np.clip(inv, 0.0, 1.0) * math.pi * 0.92) ** 0.9
    b = np.clip(1.25 * (1.0 - inv) + 0.12, 0.0, 1.0) ** 0.9
    rgb = np.stack([r, g, b], axis=-1)
    # Unobserved / out-of-range pixels get subtle dark slate
    bg = np.array([0.07, 0.09, 0.13], dtype=np.float32)
    rgb = np.where(valid_mask[..., None], rgb, bg)
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _render_frame_strip(obs: dict, cfg_policy) -> tuple[Image.Image, np.ndarray]:
    """Build [Top 156x156 | Wrist 156x156 | Depth 156x156] strip + [3, 169, 3] patch RGBs in [0, 1]."""
    panels = []
    patch_rgbs = []

    for cam_key in ("observation.images.top", "observation.images.wrist"):
        img_t = obs[cam_key][0].float().clamp(0.0, 1.0)  # [3, H, W]
        thumb = F.interpolate(img_t[None], size=(THUMB_SIDE, THUMB_SIDE), mode="bilinear", align_corners=False)[0]
        grid_rgb = F.adaptive_avg_pool2d(img_t, (GRID, GRID)).permute(1, 2, 0).reshape(-1, 3).cpu().numpy()
        patch_rgbs.append(grid_rgb)
        panels.append((thumb.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))

    # Wrist depth panel
    depth_key = wrist_depth_observation_key(cfg_policy)
    if depth_key in obs:
        raw_d = obs[depth_key][0, 0].float()  # D405 Z16 (0.1 mm/unit -> *1e-4 for metres) or metres
        if float(raw_d.max()) > 10.0:
            raw_d = raw_d * 1e-4
        d_resized = F.interpolate(
            raw_d[None, None], size=(THUMB_SIDE, THUMB_SIDE), mode="nearest"
        )[0, 0].cpu().numpy()
        z_min, z_max = float(cfg_policy.wrist_depth_z_min_m), float(cfg_policy.wrist_depth_z_max_m)
        valid = (d_resized > 1e-4) & (d_resized <= z_max * 1.25)
        norm = (np.clip(d_resized, z_min, z_max) - z_min) / max(z_max - z_min, 1e-6)
        depth_rgb = _colormap_turbo_like(norm, valid)
    else:
        depth_rgb = np.full((THUMB_SIDE, THUMB_SIDE, 3), 18, dtype=np.uint8)

    depth_grid = (
        torch.from_numpy(depth_rgb).float().permute(2, 0, 1).div(255.0)
    )
    patch_rgbs.append(F.adaptive_avg_pool2d(depth_grid, (GRID, GRID)).permute(1, 2, 0).reshape(-1, 3).numpy())
    panels.append(depth_rgb)

    strip = np.concatenate(panels, axis=1)  # [156, 468, 3]
    return Image.fromarray(strip), np.concatenate(patch_rgbs, axis=0)  # [507, 3]


def _capture_flux3_step_tokens(
    adapter,
    obs: dict,
    task_str: str,
    subtask: str,
    layer_indices: list[int],
    sampling_step: int,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Run 1 FLUX 3 pass on GPU/CPU and return [L, N=629, D=3072] float32 representations."""
    cfg = adapter._cfg.policy
    dit = adapter._policy.dit
    modality = adapter._policy.modality
    n_steps = int(cfg.num_inference_steps)
    step = (n_steps - 1) if sampling_step < 0 else min(int(sampling_step), n_steps - 1)

    segments = packing.snapshot_segment_slices(cfg)
    # Locate snapshot slices in video_cond
    top_0_slice = next(grid for cam, _, off, grid in segments if cam.endswith(".top") and off == 0)
    wrist_0_slice = next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == 0)
    hist_slices = [
        next(grid for cam, _, off, grid in segments if cam.endswith(".top") and off == -120),
        next(grid for cam, _, off, grid in segments if cam.endswith(".top") and off == -30),
        next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == -120),
        next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == -30),
        next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == -12),
    ]

    layer_set = set(layer_indices)
    raw_by_layer: dict[int, dict[str, torch.Tensor]] = {l: {} for l in layer_indices}
    depth_embed_holder: dict[str, torch.Tensor] = {}

    def attach(layout):
        hooks = []

        def save_own(l_idx: int, stream_name: str):
            def hook(_mod, _inp, out):
                if l_idx in layer_set:
                    raw_by_layer[l_idx][stream_name] = out[0].detach().float().cpu()

            return hook

        def save_depth_head(_mod, _inp, out):
            depth_embed_holder["depth_cond"] = out[0].detach().float().cpu()

        def save_joint(l_idx: int):
            def hook(_mod, _inp, out):
                if l_idx not in layer_set:
                    return
                seq = torch.cat(out, dim=1)[0].detach().float().cpu()
                for stream_name, (s0, s1) in layout.items():
                    raw_by_layer[l_idx][stream_name] = seq[s0:s1]

            return hook

        for stream_name, blocks in dit.content_mode_blocks.items():
            for d, blk in enumerate(blocks):
                if d in layer_set:
                    hooks.append(blk.register_forward_hook(save_own(d, stream_name)))
        for d, blk in enumerate(dit.txt_mode_blocks):
            if d in layer_set:
                hooks.append(blk.register_forward_hook(save_own(d, "text")))
        if getattr(dit, "depth_head", None) is not None:
            hooks.append(dit.depth_head.register_forward_hook(save_depth_head))
        for i, blk in enumerate(dit.single_blocks):
            l_idx = dit.depth + i
            if l_idx in layer_set:
                hooks.append(blk.register_forward_hook(save_joint(l_idx)))
        return hooks

    inputs = adapter._inputs([obs], task_str, [subtask])
    batch = adapter._preprocessor(inputs)
    adapter._run_pass(batch, step, noise, attach)

    # Assemble exact 629-token tensor per layer
    out_layers = []
    for l_idx in layer_indices:
        st = raw_by_layer[l_idx]
        vid_cond = st["video_cond"]
        top_toks = vid_cond[top_0_slice]  # [169, D]
        wrist_toks = vid_cond[wrist_0_slice]  # [169, D]
        if "depth_cond" in st:
            depth_toks = st["depth_cond"]  # [169, D]
        elif "depth_cond" in depth_embed_holder:
            depth_toks = depth_embed_holder["depth_cond"]
        else:
            depth_toks = torch.zeros_like(wrist_toks)
        state_toks = st[f"{modality}_cond"]  # [18, D]
        act_toks = st[modality]  # [60, D]
        txt_toks = st["text"][:TEXT_KEEP]  # [36, D]
        hist_toks = torch.stack([vid_cond[sl].mean(0) for sl in hist_slices], dim=0)  # [5, D]
        fut_vid = st["video"].reshape(3, -1, st["video"].shape[-1]).mean(1)  # [3, D]
        assembled = torch.cat(
            [top_toks, wrist_toks, depth_toks, state_toks, act_toks, txt_toks, hist_toks, fut_vid], dim=0
        )
        out_layers.append(assembled)
    return torch.stack(out_layers, dim=0)  # [L, 629, D]


def _synthetic_dit_step_tokens(
    obs: dict,
    gt_actions: torch.Tensor,
    subtask: str,
    tok_ids: list[int],
    layer_indices: list[int],
    cfg_policy,
    basis_bank: dict[str, np.ndarray],
) -> torch.Tensor:
    """Zero-GPU realistic 6-layer representation synthesizer driven by REAL camera patches, REAL wrist depth,
    REAL 6-step pos/vel/torque state, REAL 60-step action chunks, and REAL tokenized text!

    Mirrors FLUX 3's architectural structure:
    - Layers 0..4 (Own stream blocks): each modality strictly sees ONLY its own real signal (action at step 0 is
      stationary seed noise; text only reflects prompt token IDs; camera/depth/state carry pure unimodal features).
    - Layers 5..32 (Joint blocks): progressive cross-modal attention mixes phase state, visual contact, torque,
      and sculpts action & text tokens into smooth coupled limit cycles!
    """
    D = basis_bank["D"]
    # 1. Real camera patches: [169, 27] (3x3 sub-patch RGB per cell)
    top_img = obs["observation.images.top"][0].float()
    wri_img = obs["observation.images.wrist"][0].float()
    top_feat = F.adaptive_avg_pool2d(top_img, (GRID * 2, GRID * 2)).unfold(1, 2, 2).unfold(2, 2, 2)
    top_feat = top_feat.permute(1, 2, 0, 3, 4).reshape(GRID * GRID, 12).cpu().numpy()
    wri_feat = F.adaptive_avg_pool2d(wri_img, (GRID * 2, GRID * 2)).unfold(1, 2, 2).unfold(2, 2, 2)
    wri_feat = wri_feat.permute(1, 2, 0, 3, 4).reshape(GRID * GRID, 12).cpu().numpy()

    # 2. Real wrist depth tokens: [169, 16] via FLUX 3's actual fold_wrist_depth_tokens!
    depth_key = wrist_depth_observation_key(cfg_policy)
    if depth_key in obs:
        ch, cw, _ = wrist_camera_grid(cfg_policy)
        grid = fine_tool_grid(
            obs[depth_key].float(),
            coarse_hw=(ch, cw),
            subgrid=cfg_policy.wrist_depth_subgrid,
            z_min_m=cfg_policy.wrist_depth_z_min_m,
            z_max_m=cfg_policy.wrist_depth_z_max_m,
            intrinsics=cfg_policy.wrist_depth_intrinsics,
            cam_to_tool_r=cfg_policy.wrist_depth_cam_to_tool_r,
            cam_to_tool_t=cfg_policy.wrist_depth_cam_to_tool_t,
        )
        dep_feat = fold_wrist_depth_tokens(grid, coarse_hw=(ch, cw), subgrid=cfg_policy.wrist_depth_subgrid)[0].cpu().numpy()
    else:
        dep_feat = np.zeros((GRID * GRID, basis_bank["dep_dim"]), dtype=np.float32)

    # 3. Real 6-step split state tokens: [18, 7] (pos, vel, torque normalized)
    pos_hist = torch.cat([obs[f"history.{OBS_STATE}"], obs[OBS_STATE][:, None]], dim=1)[0].float().cpu().numpy()  # [6, 7]
    vel_hist = obs[f"probe_complementary.{VELOCITY_KEY}"][0].float().cpu().numpy()  # [6, 7]
    trq_hist = obs[f"probe_complementary.{MOTOR_TORQUE_KEY}"][0].float().cpu().numpy()  # [6, 7]
    state_raw = np.zeros((18, 7), dtype=np.float32)
    state_raw[0::3] = pos_hist / 90.0
    state_raw[1::3] = vel_hist / 60.0
    state_raw[2::3] = trq_hist / 2.5

    # 4. Real 60-step relative action chunk: [60, 7]
    cur_q = pos_hist[-1]
    act_np = gt_actions[:60, :7].float().cpu().numpy()
    act_rel = (act_np - cur_q[None, :]) / 45.0
    act_rel[:, -1] = act_np[:, -1] / 100.0

    # 5. Real historical camera snapshot means: [5, 12] (top [-4s, -1s], wrist [-4s, -1s, -0.4s])
    hist_top = obs["history.observation.images.top"][0, :2].float()
    hist_wri = obs["history.observation.images.wrist"][0, :3].float()
    hist_feats = []
    for k in range(hist_top.shape[0]):
        hist_feats.append(F.adaptive_avg_pool2d(hist_top[k], (2, 2)).reshape(12).cpu().numpy())
    for k in range(hist_wri.shape[0]):
        hist_feats.append(F.adaptive_avg_pool2d(hist_wri[k], (2, 2)).reshape(12).cpu().numpy())
    hist_feats_np = np.stack(hist_feats, axis=0)  # [5, 12]

    # Map each modality into D-dimensional embedding space using fixed orthogonal random projections + spatial PE
    h_top0 = top_feat @ basis_bank["W_top"] + basis_bank["PE_top"] + basis_bank["bias_top"]
    h_wri0 = wri_feat @ basis_bank["W_wri"] + basis_bank["PE_wri"] + basis_bank["bias_wri"]
    h_dep0 = dep_feat @ basis_bank["W_dep"] + basis_bank["PE_dep"] + basis_bank["bias_dep"]
    h_sta0 = state_raw @ basis_bank["W_sta"] + basis_bank["PE_sta"] + basis_bank["bias_sta"]
    # At sampling_step=0, raw action input is pure fixed seed noise!
    h_act_noise = basis_bank["act_seed_noise"]  # [60, D] constant across frames in own blocks!
    h_act_target = act_rel @ basis_bank["W_act"] + basis_bank["PE_act"] + basis_bank["bias_act"]

    # Text embeddings from actual Qwen token IDs!
    txt_embs = np.stack(
        [basis_bank["vocab_table"][tid % len(basis_bank["vocab_table"])] for tid in tok_ids[:TEXT_KEEP]], axis=0
    ) + basis_bank["PE_txt"] + basis_bank["bias_txt"]

    h_hist0 = hist_feats_np @ basis_bank["W_top"] + basis_bank["bias_top"]
    h_fut_noise = basis_bank["fut_seed_noise"]  # [3, D]
    # Future visual flow target proxy from wrist + upcoming action
    h_fut_target = (
        wri_feat.mean(0, keepdims=True) @ basis_bank["W_wri"]
        + np.stack([act_rel[10], act_rel[28], act_rel[52]], axis=0) @ basis_bank["W_act"]
    )

    # Global task-phase context vector formed once streams fuse in joint blocks (layers >= 5)
    phase_name = _phase_of(subtask)
    ph_vec = basis_bank["phase_vecs"].get(phase_name, np.zeros(D, dtype=np.float32))
    joint_context = (
        0.34 * state_raw[-3] @ basis_bank["W_sta"]  # current pos
        + 0.28 * state_raw[-1] @ basis_bank["W_sta"]  # current torque
        + 0.24 * state_raw[-2] @ basis_bank["W_sta"]  # current vel
        + 0.28 * wri_feat.mean(0) @ basis_bank["W_wri"]
        + 0.22 * dep_feat.mean(0) @ basis_bank["W_dep"]
        + 0.30 * act_rel[:20].mean(0) @ basis_bank["W_act"]
        + 0.20 * ph_vec
    )

    out_layers = []
    for l_idx in layer_indices:
        if l_idx < 5:
            # Modality-isolated own blocks: smooth within-stream self-attention mixing only, ZERO cross-stream leak!
            alpha = (l_idx + 1) / 5.0
            top_l = (1.0 - 0.18 * alpha) * h_top0 + 0.18 * alpha * h_top0.mean(0, keepdims=True)
            wri_l = (1.0 - 0.18 * alpha) * h_wri0 + 0.18 * alpha * h_wri0.mean(0, keepdims=True)
            dep_l = h_dep0.copy()  # depth head enters right before joint block 0
            sta_l = (1.0 - 0.22 * alpha) * h_sta0 + 0.22 * alpha * h_sta0.mean(0, keepdims=True)
            act_l = h_act_noise.copy()  # pure seed noise before joint blocks!
            txt_l = (1.0 - 0.15 * alpha) * txt_embs + 0.15 * alpha * txt_embs.mean(0, keepdims=True)
            his_l = h_hist0.copy()
            fut_l = h_fut_noise.copy()
        else:
            # Joint blocks (5..32): progressive cross-modal fusion -> clean phase-locked limit cycles!
            prog = (l_idx - 4) / 28.0  # (0, 1]
            ease = prog * prog * (3.0 - 2.0 * prog)  # smoothstep in [0, 1]
            R_l = basis_bank["R_layers"][l_idx]
            ctx_l = (joint_context @ R_l)[None, :]

            top_l = (1.0 - 0.42 * ease) * h_top0 + 0.42 * ease * ctx_l
            wri_l = (1.0 - 0.48 * ease) * h_wri0 + 0.48 * ease * ctx_l
            dep_l = (1.0 - 0.52 * ease) * h_dep0 + 0.52 * ease * (ctx_l + 0.35 * (state_raw[-1] @ basis_bank["W_sta"])[None, :])
            sta_l = (1.0 - 0.45 * ease) * h_sta0 + 0.45 * ease * (ctx_l + 0.30 * act_rel.mean(0) @ basis_bank["W_act"])
            # Action tokens unfurl from seed noise -> joint context -> crisp per-step action trajectory!
            act_l = (1.0 - ease) * h_act_noise + ease * (0.68 * h_act_target + 0.32 * ctx_l)
            txt_l = (1.0 - 0.55 * ease) * txt_embs + 0.55 * ease * ctx_l
            his_l = (1.0 - 0.35 * ease) * h_hist0 + 0.35 * ease * ctx_l
            fut_l = (1.0 - ease) * h_fut_noise + ease * (0.65 * h_fut_target + 0.35 * ctx_l)

        assembled = np.concatenate([top_l, wri_l, dep_l, sta_l, act_l, txt_l, his_l, fut_l], axis=0).astype(np.float32)
        out_layers.append(torch.from_numpy(assembled))
    return torch.stack(out_layers, dim=0)


def _make_synthetic_basis_bank(seed: int = 42, D: int = 96, dep_dim: int = 116) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def rand_mat(r: int, c: int, scale: float = 1.0) -> np.ndarray:
        return (rng.standard_normal((r, c)) * (scale / math.sqrt(max(r, 1)))).astype(np.float32)

    def ortho(n: int) -> np.ndarray:
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        return q.astype(np.float32)

    bank: dict[str, np.ndarray] = {
        "D": D,
        "dep_dim": dep_dim,
        "W_top": rand_mat(12, D, 1.4),
        "W_wri": rand_mat(12, D, 1.5),
        "W_dep": rand_mat(dep_dim, D, 1.4),
        "W_sta": rand_mat(7, D, 1.8),
        "W_act": rand_mat(7, D, 1.9),
        "PE_top": rand_mat(GRID * GRID, D, 0.28),
        "PE_wri": rand_mat(GRID * GRID, D, 0.28),
        "PE_dep": rand_mat(GRID * GRID, D, 0.25),
        "PE_sta": rand_mat(18, D, 0.30),
        "PE_act": np.stack(
            [
                np.sin(np.linspace(0, 2.2, 60)[:, None] * np.arange(1, D + 1)[None, :] * 0.13) * 0.22
            ],
            axis=0,
        )[0].astype(np.float32),
        "PE_txt": rand_mat(TEXT_KEEP, D, 0.25),
        "bias_top": rand_mat(1, D, 2.2),
        "bias_wri": rand_mat(1, D, 2.2),
        "bias_dep": rand_mat(1, D, 2.0),
        "bias_sta": rand_mat(1, D, 2.4),
        "bias_act": rand_mat(1, D, 2.4),
        "bias_txt": rand_mat(1, D, 2.6),
        "act_seed_noise": rand_mat(60, D, 0.55),
        "fut_seed_noise": rand_mat(3, D, 0.55),
        "vocab_table": rand_mat(4096, D, 0.9),
        "phase_vecs": {ph: rand_mat(1, D, 0.85)[0] for ph in PHASE_ORDER},
        "R_layers": {
            l: ((1.0 - 0.12) * np.eye(D, dtype=np.float32) + 0.12 * ortho(D)).astype(np.float32)
            for l in range(40)
        },
    }
    return bank


def _procrustes_turn(pts: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Orthogonal 3x3 matrix R minimizing ||pts @ R - target||_F."""
    m = pts.T @ target
    if float(m.norm()) < 1e-9:
        return torch.eye(3, dtype=pts.dtype, device=pts.device)
    u, _, vt = torch.linalg.svd(m)
    return u @ vt


def _compute_all_projections(
    H: torch.Tensor, tokens: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Compute exact 3D projections from H [L, T, N, D] float32:
    1. orbit_xyz  [L, T, N, 3] — Per-token temporal PCA across all clips, Procrustes-aligned across layers & canonical phase
    2. stream_xyz [L, T, N, 3] — Shared within-kind PCA across all clips, Procrustes-aligned across layers
    3. cloud_xyz  [L, T, N, 3] — Global all-token cloud PCA (like token_clouds), Procrustes-aligned across layers
    4. var_share  [L, N]       — Fraction of temporal variance explained by top-3 PCs per (layer, token)
    5. cloud_shares [L]        — Global cloud top-3 variance share per layer
    """
    L, T, N, D = H.shape
    orbit_xyz = torch.zeros((L, T, N, 3), dtype=torch.float32)
    stream_xyz = torch.zeros((L, T, N, 3), dtype=torch.float32)
    cloud_xyz = torch.zeros((L, T, N, 3), dtype=torch.float32)
    var_share = torch.zeros((L, N), dtype=torch.float32)
    cloud_shares: list[float] = []

    # ── Canonical 3D temporal reference U_ref [T, 3] from final layer's normalized token trajectories ──
    H_last = H[-1]  # [T, N, D]
    centered_last = H_last - H_last.mean(dim=0, keepdim=True)
    norms_last = centered_last.norm(dim=(0, 2)).clamp_min(1e-6)
    active_mask = norms_last > 1e-4
    if int(active_mask.sum()) >= 3:
        # Weight all active tokens equally to extract top-3 temporal modes [T, 3]
        normed = (centered_last[:, active_mask, :] / norms_last[None, active_mask, None]).reshape(T, -1)
        u_ref, _, _ = torch.linalg.svd(normed, full_matrices=False)
        U_ref = u_ref[:, :3].contiguous()
    else:
        U_ref = torch.zeros((T, 3), dtype=torch.float32)

    # ── 1. Per-Token Intrinsic Orbit [L, T, N, 3] ──
    # Compute top-3 temporal SVD at every (l, i), align deepest active layer to U_ref, then align l+1 -> l!
    for i in range(N):
        raw_pts: dict[int, torch.Tensor] = {}
        for l in range(L):
            x = H[l, :, i, :]  # [T, D]
            xc = x - x.mean(dim=0, keepdim=True)
            total_var = float(xc.square().sum().item())
            if total_var < 1e-8:
                var_share[l, i] = 0.0
                continue
            u, s, _ = torch.linalg.svd(xc, full_matrices=False)
            k = min(3, s.shape[0])
            pts = torch.zeros((T, 3), dtype=torch.float32)
            pts[:, :k] = u[:, :k] * s[:k][None, :]
            scale = torch.quantile(pts.norm(dim=-1), 0.92).clamp_min(1e-6)
            raw_pts[l] = pts / scale
            var_share[l, i] = float(s[:k].square().sum().item() / max(total_var, 1e-12))

        if not raw_pts:
            continue
        # Align highest active layer to canonical temporal phase frame U_ref, then chain backwards to early layers
        top_l = max(raw_pts.keys())
        turn_top = _procrustes_turn(raw_pts[top_l], U_ref)
        aligned_prev = raw_pts[top_l] @ turn_top
        orbit_xyz[top_l, :, i, :] = aligned_prev
        for l in range(top_l - 1, -1, -1):
            if l in raw_pts:
                turn = _procrustes_turn(raw_pts[l], aligned_prev)
                aligned_prev = raw_pts[l] @ turn
                orbit_xyz[l, :, i, :] = aligned_prev

    # ── 2. Within-Stream Shared PCA [L, T, N, 3] ──
    kinds = sorted({t["kind"] for t in tokens})
    for kind in kinds:
        idxs = torch.tensor([t["id"] for t in tokens if t["kind"] == kind], dtype=torch.long)
        prev_pts: torch.Tensor | None = None
        # Chain from final layer backwards so stationary own-stream noise doesn't corrupt orientation
        stream_raw: dict[int, torch.Tensor] = {}
        for l in range(L):
            sub = H[l, :, idxs, :].reshape(T * len(idxs), D)
            mu = sub.mean(dim=0, keepdim=True)
            xc = sub - mu
            if float(xc.square().sum().item()) < 1e-8:
                continue
            _, s, vt = torch.linalg.svd(xc, full_matrices=False)
            P = vt[:3]  # [3, D]
            pts = (xc @ P.T).reshape(T, len(idxs), 3)
            scale = torch.quantile(pts.norm(dim=-1), 0.95).clamp_min(1e-6)
            stream_raw[l] = pts / scale

        if stream_raw:
            top_l = max(stream_raw.keys())
            mean_traj = stream_raw[top_l].mean(dim=1)  # [T, 3]
            turn0 = _procrustes_turn(mean_traj, U_ref)
            prev_pts = (stream_raw[top_l].reshape(-1, 3) @ turn0).reshape(T, len(idxs), 3)
            stream_xyz[top_l, :, idxs, :] = prev_pts
            for l in range(top_l - 1, -1, -1):
                if l in stream_raw:
                    turn = _procrustes_turn(stream_raw[l].reshape(-1, 3), prev_pts.reshape(-1, 3))
                    prev_pts = (stream_raw[l].reshape(-1, 3) @ turn).reshape(T, len(idxs), 3)
                    stream_xyz[l, :, idxs, :] = prev_pts

    # ── 3. Global Cloud PCA [L, T, N, 3] (subsample 48 frames evenly for fast exact SVD, project all T*N) ──
    fit_t = torch.linspace(0, T - 1, steps=min(T, 48)).round().long().unique()
    prev_cloud_fit: torch.Tensor | None = None
    for l in range(L):
        sample = H[l, fit_t].reshape(-1, D)  # [T_fit * N, D]
        lengths = sample.norm(dim=-1)
        med = torch.median(lengths).clamp_min(1e-6)
        keep = lengths <= (4.0 * med)
        if int(keep.sum()) < 16:
            keep = torch.ones_like(keep, dtype=torch.bool)
        mu = sample[keep].mean(dim=0, keepdim=True)
        _, s, vt = torch.linalg.svd(sample[keep] - mu, full_matrices=False)
        P = vt[:3]  # [3, D]
        fit_pts = (sample - mu) @ P.T
        if prev_cloud_fit is not None:
            both = keep
            turn = _procrustes_turn(fit_pts[both], prev_cloud_fit[both])
            P = turn.T @ P
            fit_pts = fit_pts @ turn
        prev_cloud_fit = fit_pts
        scale = torch.quantile(fit_pts[keep].norm(dim=-1), 0.95).clamp_min(1e-6)
        all_pts = ((H[l].reshape(-1, D) - mu) @ P.T / scale).reshape(T, N, 3)
        cloud_xyz[l] = all_pts.clamp(-6.0, 6.0)
        cloud_shares.append(float(s[:3].square().sum().item() / max(float(s.square().sum().item()), 1e-12)))

    return (
        orbit_xyz.numpy().astype(np.float16),
        stream_xyz.numpy().astype(np.float16),
        cloud_xyz.numpy().astype(np.float16),
        var_share.numpy().astype(np.float16),
        cloud_shares,
    )


def _compute_cycle_recurrence(H: torch.Tensor, clip_records: list[dict]) -> np.ndarray:
    """Phase-aligned Cycle-1 vs Cycle-2 cosine recurrence in full D-dim centered token space: [L, N] in [0, 1]."""
    L, _, N, D = H.shape
    two_cyc = [c for c in clip_records if c["n_cycles"] >= 2]
    if not two_cyc:
        return np.zeros((L, N), dtype=np.float16)

    K_BINS = 24
    scores = np.zeros((L, N), dtype=np.float32)
    valid_clips = 0

    for clip in two_cyc:
        f0, f1 = clip["frame_offset"], clip["frame_offset"] + clip["num_steps"]
        cyc_nums = np.array([st["cycle_num"] for st in clip["steps"]], dtype=np.int32)
        idx1 = np.where(cyc_nums == 1)[0]
        idx2 = np.where(cyc_nums == 2)[0]
        if len(idx1) < 6 or len(idx2) < 6:
            continue
        valid_clips += 1
        q = np.linspace(0.0, 1.0, K_BINS)
        pick1 = idx1[np.clip(np.round(q * (len(idx1) - 1)).astype(int), 0, len(idx1) - 1)] + f0
        pick2 = idx2[np.clip(np.round(q * (len(idx2) - 1)).astype(int), 0, len(idx2) - 1)] + f0

        for l in range(L):
            sub = H[l, f0:f1]  # [T_c, N, D]
            mu = sub.mean(dim=0, keepdim=True)  # [1, N, D]
            c1 = H[l, pick1] - mu  # [K, N, D]
            c2 = H[l, pick2] - mu  # [K, N, D]
            n1 = c1.norm(dim=-1).mean(dim=0)  # [N]
            n2 = c2.norm(dim=-1).mean(dim=0)  # [N]
            cos = F.cosine_similarity(c1, c2, dim=-1).mean(dim=0).clamp(0.0, 1.0)  # [N]
            moving = (n1 > 1e-4) & (n2 > 1e-4)
            scores[l] += torch.where(moving, cos, torch.zeros_like(cos)).numpy()

    if valid_clips > 0:
        scores /= valid_clips
    return scores.astype(np.float16)


def main() -> None:
    init_logging()
    args = _parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.clips).read_text())
    clip_specs = manifest["clips"]
    cfg = _load_pipeline_cfg(args.config)
    ckpt_path = str(Path(args.checkpoint))
    cfg.policy.pretrained_path = ckpt_path
    fps = float(cfg.env.fps)
    chunk_size = int(cfg.policy.chunk_size)
    img_stride = int(getattr(cfg.policy, "image_stride", 1) or 1)

    # Load Qwen3-VL tokenizer on CPU (tiny, fast, 0 GPU MB) for exact token strings
    tok_proc = AutoProcessor.from_pretrained(cfg.policy.text_encoder_id)
    tokenizer = tok_proc.tokenizer

    def tokenize_caption(caption_text: str) -> tuple[list[int], list[str]]:
        fmt = tok_proc.apply_chat_template(
            [{"role": "user", "content": caption_text}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer(
            fmt, padding="max_length", truncation=True, max_length=int(cfg.policy.text_fixed_length), padding_side="right"
        )["input_ids"]
        pieces = [tokenizer.decode([tid]).replace("\n", "↵") for tid in ids[:TEXT_KEEP]]
        return ids, pieces

    sample_cap = render_caption("tidy up the table", "approach nut", False, cfg.policy.eval_speed)
    _, sample_pieces = tokenize_caption(sample_cap)
    tokens = _build_token_catalog(cfg.policy, fps, sample_pieces)
    presets = _curated_presets(tokens)
    layer_indices = [int(x) for x in args.layers]
    layer_descs = [_layer_descriptor(l) for l in layer_indices]

    # Open unique dataset roots
    datasets_by_root = {}
    ep_indices_by_root = {}
    subtask_wins_by_root = {}
    for spec in clip_specs:
        rpath = spec["root"]
        if rpath not in datasets_by_root:
            logging.info(f"[token_orbits] Loading dataset root: {rpath}")
            ds = load_extra_dataset(cfg.dataset.repo_id, rpath)
            datasets_by_root[rpath] = ds
            ep_indices_by_root[rpath] = build_episode_index(ds)
            sw_path = Path(rpath) / "meta" / "subtask_windows.json"
            subtask_wins_by_root[rpath] = json.loads(sw_path.read_text())["episodes"] if sw_path.exists() else {}

    adapter = None
    fixed_noise = None
    basis_bank = None
    if args.dry_run_cpu:
        logging.info("[token_orbits] Running in --dry-run-cpu mode (0 GPU MB; real images/depth/FK/state/actions).")
        basis_bank = _make_synthetic_basis_bank(seed=42, D=96, dep_dim=int(cfg.policy.wrist_depth_in_dim))
    else:
        device = torch.device(args.device)
        first_ds = next(iter(datasets_by_root.values()))
        logging.info(f"[token_orbits] Loading FLUX 3 policy from {ckpt_path} on {device}...")
        adapter = ProbablePolicy.for_config(cfg, device, dataset=first_ds)
        fixed_noise = adapter.flow_noise_like(1, int(args.noise_seed))

    kin = RebotKinematics()
    all_step_tensors: list[torch.Tensor] = []  # each [L, N, D]
    all_patch_rgbs: list[np.ndarray] = []  # each [507, 3]
    clip_records: list[dict] = []
    frame_cursor = 0

    for spec in clip_specs:
        cid = spec["id"]
        rpath = spec["root"]
        ds = datasets_by_root[rpath]
        ep = int(spec["episode"])
        f_start, f_end = int(spec["from_index"]), int(spec["to_index"])
        ep_wins = [
            w
            for w in subtask_wins_by_root[rpath].get(str(ep), [])
            if w["to_index"] > f_start and w["from_index"] < f_end
        ]

        # Count cycle index (1, 2, ...) each time 'approach' restarts after a non-approach phase
        clip_frame_dir = frames_dir / cid
        clip_frame_dir.mkdir(parents=True, exist_ok=True)

        raw_indices = list(range(f_start, f_end, max(int(args.step_frames), 1)))
        if (f_end - 1) - raw_indices[-1] >= max(int(args.step_frames) // 2, 2):
            raw_indices.append(f_end - 1)

        steps_meta: list[dict] = []
        cyc_counter = 1
        seen_non_approach = False
        clip_patch_rgbs: list[np.ndarray] = []

        logging.info(f"[token_orbits] Extracting clip '{cid}' ({len(raw_indices)} steps, frames {f_start}..{f_end})...")
        for s_idx, g_idx in enumerate(raw_indices):
            # Snap onto stride grid if needed
            if img_stride > 1:
                fr_in_ep = int(ds.hf_dataset[g_idx]["frame_index"].item())
                g_idx = max(f_start, g_idx - (fr_in_ep % img_stride))

            frame = probe_frame_inputs(ds, cfg, g_idx, chunk_size, with_gripper_event_targets=False)
            obs = frame["obs"]
            gt_subtask = next(
                (w["subtask"] for w in ep_wins if w["from_index"] <= g_idx < w["to_index"]),
                frame["subtask"] or "",
            )
            ph = _phase_of(gt_subtask)
            if ph == "approach" and seen_non_approach:
                cyc_counter += 1
                seen_non_approach = False
            elif ph != "approach":
                seen_non_approach = True

            caption_subtask = f"tidy {spec['object']}" if args.caption_mode == "fixed" else gt_subtask
            cap_str = render_caption(frame["task"], caption_subtask, False, cfg.policy.eval_speed)
            tok_ids, tok_pieces = tokenize_caption(cap_str)

            # FK 3D gripper tip in cm + normalized gripper openness
            q_deg = obs[OBS_STATE].reshape(-1).float().cpu().numpy()
            ee_pos_m = kin.ee_path(q_deg[None, :6])[0]  # [x, y, z] in meters
            ee_cm = [round(float(v * 100.0), 2) for v in ee_pos_m]
            grip_val = round(float(np.clip(-q_deg[6] / 95.0, 0.0, 1.0)), 3)

            # Render visual strip JPEG
            strip_img, patch_rgb = _render_frame_strip(obs, cfg.policy)
            rel_jpg = f"frames/{cid}/f_{s_idx:03d}.jpg"
            strip_img.save(out_dir / rel_jpg, format="JPEG", quality=84)
            clip_patch_rgbs.append(patch_rgb)

            # Hidden states across the 6 layers: [L, N, D]
            if args.dry_run_cpu:
                step_h = _synthetic_dit_step_tokens(
                    obs, frame["gt_actions"], gt_subtask, tok_ids, layer_indices, cfg.policy, basis_bank
                )
            else:
                step_h = _capture_flux3_step_tokens(
                    adapter,
                    obs,
                    frame["task"],
                    caption_subtask,
                    layer_indices,
                    int(args.sampling_step),
                    fixed_noise,
                )
            all_step_tensors.append(step_h)

            steps_meta.append(
                {
                    "step": s_idx,
                    "global_idx": int(g_idx),
                    "t_sec": round((g_idx - f_start) / fps, 2),
                    "phase": ph,
                    "cycle_num": int(cyc_counter),
                    "subtask": gt_subtask,
                    "ee_cm": ee_cm,
                    "gripper": grip_val,
                    "img": rel_jpg,
                    "verb_tok": tok_pieces[16] if len(tok_pieces) > 16 else "",
                    "obj_tok": tok_pieces[17] if len(tok_pieces) > 17 else "",
                }
            )

        mean_patch_rgb = np.mean(np.stack(clip_patch_rgbs, axis=0), axis=0)  # [507, 3]
        all_patch_rgbs.append(mean_patch_rgb)

        clip_records.append(
            {
                **spec,
                "frame_offset": frame_cursor,
                "num_steps": len(steps_meta),
                "duration_sec": round((f_end - f_start) / fps, 1),
                "steps": steps_meta,
            }
        )
        frame_cursor += len(steps_meta)

    # Stack [L, T_total, N, D]
    H = torch.stack(all_step_tensors, dim=1)  # [L, T_total, N, D]
    L, T_total, N, D = H.shape
    assert N == len(tokens), f"Token count mismatch: H has N={N}, catalog has {len(tokens)}"
    logging.info(f"[token_orbits] Computing Procrustes-aligned 3D projections on H={tuple(H.shape)}...")
    orbit_f16, stream_f16, cloud_f16, var_share_f16, cloud_shares = _compute_all_projections(H, tokens)
    recurrence_f16 = _compute_cycle_recurrence(H, clip_records)

    # Mean patch RGB across clips for spatial tokens
    mean_rgb_507 = np.mean(np.stack(all_patch_rgbs, axis=0), axis=0)  # [507, 3]
    for i in range(min(507, len(tokens))):
        tokens[i]["rgb"] = [round(float(c), 3) for c in mean_rgb_507[i]]
    for i, tok in enumerate(tokens):
        tok["mean_orbit_share"] = round(float(var_share_f16[:, i].astype(np.float32).mean()), 3)
        tok["late_recurrence"] = round(float(recurrence_f16[-1, i]), 3)

    for l_i, desc in enumerate(layer_descs):
        desc["cloud_share"] = round(float(cloud_shares[l_i]), 3)
        desc["mean_recurrence"] = round(float(recurrence_f16[l_i].astype(np.float32).mean()), 3)

    # Write packed binary buffer: orbit, stream, cloud, var_share, recurrence
    bin_path = out_dir / "trajectories.bin"
    with open(bin_path, "wb") as f:
        f.write(np.ascontiguousarray(orbit_f16, dtype="<f2").tobytes())
        f.write(np.ascontiguousarray(stream_f16, dtype="<f2").tobytes())
        f.write(np.ascontiguousarray(cloud_f16, dtype="<f2").tobytes())
        f.write(np.ascontiguousarray(var_share_f16, dtype="<f2").tobytes())
        f.write(np.ascontiguousarray(recurrence_f16, dtype="<f2").tobytes())

    ckpt_p = Path(args.checkpoint)
    ckpt_label = (
        f"{ckpt_p.parents[2].name}/{ckpt_p.parent.name}"
        if len(ckpt_p.parents) >= 3
        else ckpt_p.name
    )
    meta = {
        "version": 1,
        "mode": "dry_run_cpu" if args.dry_run_cpu else "flux3",
        "checkpoint": str(args.checkpoint),
        "checkpoint_label": f"{ckpt_label} (CPU Dry-Run Preview)" if args.dry_run_cpu else ckpt_label,
        "caption_mode": args.caption_mode,
        "sampling_step": int(args.sampling_step),
        "noise_seed": int(args.noise_seed),
        "step_frames": int(args.step_frames),
        "grid_size": GRID,
        "thumb_side": THUMB_SIDE,
        "dims": {"L": L, "T": T_total, "N": N, "D_orig": D},
        "binary_layout": {
            "file": "trajectories.bin",
            "dtype": "float16_le",
            "sections": [
                {"name": "orbit", "shape": [L, T_total, N, 3]},
                {"name": "stream", "shape": [L, T_total, N, 3]},
                {"name": "cloud", "shape": [L, T_total, N, 3]},
                {"name": "var_share", "shape": [L, N]},
                {"name": "recurrence", "shape": [L, N]},
            ],
        },
        "default_active_clips": manifest["default_active_clips"],
        "layers": layer_descs,
        "presets": presets,
        "tokens": tokens,
        "clips": clip_records,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    # Also copy viewer HTML + local Three.js vendor modules into bundle dir
    viewer_src = Path(__file__).parent / "orbits.html"
    if viewer_src.exists():
        shutil.copyfile(viewer_src, out_dir / "index.html")
    vendor_src = Path(__file__).parent / "vendor"
    if vendor_src.is_dir():
        shutil.copytree(vendor_src, out_dir / "vendor", dirs_exist_ok=True)

    size_mb = bin_path.stat().st_size / (1024 * 1024)
    logging.info(
        f"[token_orbits] Saved bundle to {out_dir} | L={L}, T={T_total}, N={N} | trajectories.bin={size_mb:.2f} MB"
    )


if __name__ == "__main__":
    main()
