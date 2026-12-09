#!/usr/bin/env python3
"""Offline 33-layer Phase Cylinder & Chord-Blend extractor for FLUX 3 Action.

Extracts hidden representations across all 33 DiT layers (5 modality-isolated stream blocks + 28 joint blocks)
for 629 clickable tokens across 20 mistake-free, spatially diverse 4-stage manipulation cycles
(5 cycles x 4 objects: die, nut, red plug, screwdriver; resampled onto 24 canonical task-phase ticks),
plus 7 Euclidean input-blend chord probes f_alpha = (1 - alpha) f_1 + alpha f_2 pushed through FLUX 3.

Computes exact R^D metrics (ANOVA phase/object/tangle variance decomposition, cross-object phase lockstep,
phase-vs-object subspace orthogonality, cross-episode tube tightness SNR, and f_alpha manifold pullback
& phase-jump speed) plus isometric Procrustes-chained 3D coordinates across all 33 layers.

Usage (when GPU is free, ~55 s on RTX PRO 6000):
    uv run python lerobot/adhocs/phase_cylinder/extract.py \
        --checkpoint outputs/runs/rebot-flux3-tidy-20261207/checkpoints/last/pretrained_model

Zero-GPU preview (real images, real wrist depth, real FK, real state/actions + synthetic 33-layer DiT mixing):
    uv run python lerobot/adhocs/phase_cylinder/extract.py --dry-run-cpu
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
    MOTOR_TORQUE_KEY,
    load_extra_dataset,
    probe_frame_inputs,
    register_config_choices,
)
from lerobot.rl.flux3.rl_flux3 import render_caption
from lerobot.robots.rebot_b601_follower.kinematics import RebotKinematics
from lerobot.utils.constants import OBS_STATE
from lerobot.utils.motor_velocity import VELOCITY_KEY
from lerobot.utils.utils import init_logging

GRID = 13  # 416 / 32 = 13x13 spatial tokens per camera / depth grid
THUMB_CELL = 12  # 12 px per patch -> 156x156 per view
THUMB_SIDE = GRID * THUMB_CELL  # 156 px
TEXT_KEEP = 36
DEFAULT_LAYERS = list(range(33))  # All 33 DiT blocks: 0..4 own stream, 5..32 joint blocks
PHASE_ORDER = ("approach", "grasp", "move", "release")
FK_SUBSAMPLE = 15  # 15 points along 60-step chunk (every 4 frames = 133ms)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config_rl.yaml", help="Pipeline YAML config path.")
    p.add_argument(
        "--checkpoint",
        default="outputs/runs/rebot-flux3-tidy-20261207/checkpoints/last/pretrained_model",
        help="FLUX 3 pretrained_model directory.",
    )
    p.add_argument(
        "--manifest",
        default="lerobot/adhocs/phase_cylinder/cycles.json",
        help="JSON manifest of 4-object cycles and chord-blend probes.",
    )
    p.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=DEFAULT_LAYERS,
        help="0-indexed DiT block indices to track (default: all 33 blocks 0..32).",
    )
    p.add_argument(
        "--ticks-per-phase",
        type=int,
        default=6,
        help="Canonical phase ticks per stage (6 x 4 stages = 24 ticks around the 360-deg ring).",
    )
    p.add_argument(
        "--chord-alphas",
        type=int,
        default=13,
        help="Number of alpha steps in [0, 1] along each f_alpha = (1-a)f_1 + a f_2 chord probe.",
    )
    p.add_argument(
        "--sampling-step",
        type=int,
        default=-1,
        help="UniPC denoising pass to hook (-1 = final clean readout pass, 0 = initial pass).",
    )
    p.add_argument(
        "--caption-mode",
        choices=("subtask", "fixed"),
        default="subtask",
        help="'subtask' uses ground-truth subtask clause; 'fixed' holds prompt constant across phases.",
    )
    p.add_argument("--noise-seed", type=int, default=0, help="Fixed flow-noise seed across all evaluations.")
    p.add_argument("--device", default="cuda", help="Inference device ('cuda' or 'cpu').")
    p.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="Zero-GPU preview: real camera frames/depth/FK/state/actions + synthetic 33-layer DiT mixing.",
    )
    p.add_argument(
        "--out",
        default="outputs/analysis/phase_cylinder/latest",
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


def _layer_descriptor(layer_idx: int, own_depth: int = 5, joint_depth: int = 28) -> dict:
    if layer_idx < own_depth:
        stage = "early" if layer_idx < 2 else "pre-fusion"
        return {
            "idx": layer_idx,
            "label": f"L{layer_idx + 1:02d} · Stream {layer_idx + 1}/{own_depth}",
            "short": f"L{layer_idx + 1:02d} Own {layer_idx + 1}",
            "stage": stage,
            "is_joint": False,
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

    for r in range(GRID):
        for c in range(GRID):
            add("img_top", "Top Cam (0s)", f"Top ({r}, {c})", f"Top {r},{c}", grid_rc=[r, c], age="0s")
    for r in range(GRID):
        for c in range(GRID):
            add("img_wrist", "Wrist Cam (0s)", f"Wrist ({r}, {c})", f"Wri {r},{c}", grid_rc=[r, c], age="0s")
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

    role_hints = {7: "tidy", 10: "table", 14: "step", 16: "PHASE VERB", 17: "OBJECT", 27: "speed", 32: "assistant"}
    for t_idx in range(TEXT_KEEP):
        piece = sample_tok_labels[t_idx] if t_idx < len(sample_tok_labels) else "<pad>"
        hint = role_hints.get(t_idx)
        disp = f"txt[{t_idx:02d}] {hint} ({piece!r})" if hint else f"txt[{t_idx:02d}] {piece!r}"
        short = f"txt:{hint.lower().split()[0]}" if hint else f"t[{t_idx:02d}]"
        add("text", "Prompt Text", disp, short, extra={"text_idx": t_idx, "default_piece": piece})

    for cam_short, age in [("top", "-4s"), ("top", "-1s"), ("wrist", "-4s"), ("wrist", "-1s"), ("wrist", "-0.4s")]:
        add("history_vid", "History Video", f"{cam_short.title()} Mean @ {age}", f"{cam_short[:3]} {age}", age=age)
    for f_idx, age in enumerate(("+0.2s", "+0.8s", "+1.6s")):
        add("future_vid", "Future Video", f"Future Wrist #{f_idx + 1} ({age})", f"fut {age}", age=age)

    return tokens


def _curated_token_presets(tokens: list[dict]) -> list[dict]:
    by_short = {t["short"]: t["id"] for t in tokens}

    def rc_id(kind: str, r: int, c: int) -> int:
        return next(t["id"] for t in tokens if t["kind"] == kind and t["grid_rc"] == [r, c])

    return [
        {"id": "act_now", "name": "Immediate Action a[00] (+0.03s)", "token": by_short["a[00]"]},
        {"id": "act_mid", "name": "Mid-Horizon Action a[20] (+0.70s)", "token": by_short["a[20]"]},
        {"id": "act_far", "name": "Far-Horizon Action a[52] (+1.77s)", "token": by_short["a[52]"]},
        {"id": "trq_now", "name": "Live Motor Torque (0s)", "token": by_short["torque 0s"]},
        {"id": "pos_now", "name": "Joint Position (0s)", "token": by_short["pos 0s"]},
        {"id": "wri_tip", "name": "Wrist Fingertip Patch (8, 6)", "token": rc_id("img_wrist", 8, 6)},
        {"id": "dep_tip", "name": "3D Wrist Depth Fingertip (8, 6)", "token": rc_id("depth_wrist", 8, 6)},
        {"id": "fut_mid", "name": "Future Wrist Video (+0.8s)", "token": by_short["fut +0.8s"]},
        {"id": "txt_obj", "name": "Prompt Object Noun Slot (txt[17])", "token": by_short["txt:object"]},
        {"id": "txt_vrb", "name": "Prompt Phase Verb Slot (txt[16])", "token": by_short["txt:phase"]},
    ]


def _colormap_turbo_like(norm_01: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    x = np.clip(norm_01, 0.0, 1.0)
    inv = 1.0 - x
    r = np.clip(1.5 * inv - 0.15, 0.0, 1.0) ** 0.85
    g = np.sin(np.clip(inv, 0.0, 1.0) * math.pi * 0.92) ** 0.9
    b = np.clip(1.25 * (1.0 - inv) + 0.12, 0.0, 1.0) ** 0.9
    rgb = np.stack([r, g, b], axis=-1)
    bg = np.array([0.07, 0.09, 0.13], dtype=np.float32)
    rgb = np.where(valid_mask[..., None], rgb, bg)
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _render_frame_strip(obs: dict, cfg_policy) -> tuple[Image.Image, np.ndarray]:
    panels = []
    patch_rgbs = []
    for cam_key in ("observation.images.top", "observation.images.wrist"):
        img_t = obs[cam_key][0].float().clamp(0.0, 1.0)
        thumb = F.interpolate(img_t[None], size=(THUMB_SIDE, THUMB_SIDE), mode="bilinear", align_corners=False)[0]
        grid_rgb = F.adaptive_avg_pool2d(img_t, (GRID, GRID)).permute(1, 2, 0).reshape(-1, 3).cpu().numpy()
        patch_rgbs.append(grid_rgb)
        panels.append((thumb.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8))

    depth_key = wrist_depth_observation_key(cfg_policy)
    if depth_key in obs:
        raw_d = obs[depth_key][0, 0].float()
        if float(raw_d.max()) > 10.0:
            raw_d = raw_d * 1e-4
        d_resized = F.interpolate(raw_d[None, None], size=(THUMB_SIDE, THUMB_SIDE), mode="nearest")[0, 0].cpu().numpy()
        z_min, z_max = float(cfg_policy.wrist_depth_z_min_m), float(cfg_policy.wrist_depth_z_max_m)
        valid = (d_resized > 1e-4) & (d_resized <= z_max * 1.25)
        norm = (np.clip(d_resized, z_min, z_max) - z_min) / max(z_max - z_min, 1e-6)
        depth_rgb = _colormap_turbo_like(norm, valid)
    else:
        depth_rgb = np.full((THUMB_SIDE, THUMB_SIDE, 3), 18, dtype=np.uint8)

    depth_grid = torch.from_numpy(depth_rgb).float().permute(2, 0, 1).div(255.0)
    patch_rgbs.append(F.adaptive_avg_pool2d(depth_grid, (GRID, GRID)).permute(1, 2, 0).reshape(-1, 3).numpy())
    panels.append(depth_rgb)
    return Image.fromarray(np.concatenate(panels, axis=1)), np.concatenate(patch_rgbs, axis=0)


def _blend_obs_dicts(obs_a: dict, obs_b: dict, alpha: float, depth_key: str) -> dict:
    """Exact Euclidean linear interpolation f_alpha = (1 - alpha) * obs_a + alpha * obs_b across all continuous inputs."""
    w_a, w_b = float(1.0 - alpha), float(alpha)
    out = {}
    for k, va in obs_a.items():
        vb = obs_b.get(k)
        if not isinstance(va, torch.Tensor) or vb is None or not isinstance(vb, torch.Tensor):
            out[k] = va
            continue
        if va.dtype == torch.bool or not (torch.is_floating_point(va) or k == depth_key):
            out[k] = va
            continue
        fa, fb = va.float(), vb.float()
        if k == depth_key:
            # Normalize Z16 (0.1 mm units) -> meters before blending so units never mix
            if float(fa.max()) > 10.0:
                fa = fa * 1e-4
            if float(fb.max()) > 10.0:
                fb = fb * 1e-4
        out[k] = w_a * fa + w_b * fb
    return out


def _fk_chunk_15(kin: RebotKinematics, act_chunk_deg: np.ndarray) -> tuple[list[list[float]], list[float]]:
    """Subsample 60-step [60, 7] joint-degree chunk into 15 [x, y, z] cm points + gripper openness [0..1]."""
    idx = np.linspace(0, min(len(act_chunk_deg), 60) - 1, FK_SUBSAMPLE).round().astype(int)
    sub = act_chunk_deg[idx]
    ee_cm = (kin.ee_path(sub[:, :6]) * 100.0).round(2).tolist()
    grip = np.clip(-sub[:, 6] / 95.0, 0.0, 1.0).round(3).tolist()
    return ee_cm, grip


def _capture_flux3_tokens_and_actions(
    adapter,
    obs: dict,
    task_str: str,
    subtask_a: str,
    layer_indices: list[int],
    sampling_step: int,
    noise: torch.Tensor,
    *,
    subtask_b: str | None = None,
    alpha_blend: float | None = None,
    decode_actions: bool = False,
) -> tuple[torch.Tensor, np.ndarray | None]:
    """Capture [L, 629, D] representations across requested DiT blocks (plus optional decoded [60, 7] action chunk).

    When ``subtask_b`` and ``alpha_blend`` are set, linearly blends the Qwen3-VL context tensor
    ``ctx = (1 - alpha) * ctx_a + alpha * ctx_b`` across all DiT forward passes so f_alpha is strictly linear
    across text, vision, depth, and proprioception.
    """
    from lerobot.probes.adapters.flux3 import _PassDone

    cfg = adapter._cfg.policy
    policy = adapter._policy
    dit = policy.dit
    modality = policy.modality
    n_steps = int(cfg.num_inference_steps)
    target_step = (n_steps - 1) if sampling_step < 0 else min(int(sampling_step), n_steps - 1)

    segments = packing.snapshot_segment_slices(cfg)
    top_0_slice = next(grid for cam, _, off, grid in segments if cam.endswith(".top") and off == 0)
    wrist_0_slice = next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == 0)
    hist_slices = [
        next(grid for cam, _, off, grid in segments if cam.endswith(".top") and off == -120),
        next(grid for cam, _, off, grid in segments if cam.endswith(".top") and off == -30),
        next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == -120),
        next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == -30),
        next(grid for cam, _, off, grid in segments if cam.endswith(".wrist") and off == -12),
    ]

    ctx_override = None
    if subtask_b is not None and alpha_blend is not None and subtask_b != subtask_a:
        cap_a = render_caption(task_str, subtask_a, False, cfg.eval_speed)
        cap_b = render_caption(task_str, subtask_b, False, cfg.eval_speed)
        ctx_a, _ = policy._context(cap_a, adapter.device)
        ctx_b, _ = policy._context(cap_b, adapter.device)
        ctx_override = (1.0 - float(alpha_blend)) * ctx_a.float() + float(alpha_blend) * ctx_b.float()

    layer_set = set(layer_indices)
    raw_by_layer: dict[int, dict[str, torch.Tensor]] = {l: {} for l in layer_indices}
    depth_embed_holder: dict[str, torch.Tensor] = {}

    action_guidance = cfg.guidance_scale if cfg.guidance_scale_action is None else cfg.guidance_scale_action
    passes_per_step = 1 if cfg.guidance_scale == 1.0 and action_guidance == 1.0 else 2
    target_call = target_step * passes_per_step + passes_per_step - 1

    calls = 0
    all_hooks = []
    block_hooks = []

    def attach_blocks(layout):
        bh = []

        def save_own(l_idx: int, stream_name: str):
            def hook(_mod, _inp, out):
                raw_by_layer[l_idx][stream_name] = out[0].detach().to(torch.float16).cpu()

            return hook

        def save_depth_head(_mod, _inp, out):
            depth_embed_holder["depth_cond"] = out[0].detach().to(torch.float16).cpu()

        def save_joint(l_idx: int):
            def hook(_mod, _inp, out):
                seq = torch.cat(out, dim=1)[0].detach().to(torch.float16).cpu()
                for stream_name, (s0, s1) in layout.items():
                    raw_by_layer[l_idx][stream_name] = seq[s0:s1]

            return hook

        for stream_name, blocks in dit.content_mode_blocks.items():
            for d, blk in enumerate(blocks):
                if d in layer_set:
                    bh.append(blk.register_forward_hook(save_own(d, stream_name)))
        for d, blk in enumerate(dit.txt_mode_blocks):
            if d in layer_set:
                bh.append(blk.register_forward_hook(save_own(d, "text")))
        if getattr(dit, "depth_head", None) is not None:
            bh.append(dit.depth_head.register_forward_hook(save_depth_head))
        for i, blk in enumerate(dit.single_blocks):
            l_idx = dit.depth + i
            if l_idx in layer_set:
                bh.append(blk.register_forward_hook(save_joint(l_idx)))
        return bh

    def pre_dit(_mod, args, kwargs):
        nonlocal calls
        is_cond_pass = (passes_per_step == 1) or (calls % passes_per_step == 1)
        if calls == target_call:
            block_hooks.extend(attach_blocks(adapter._layout(kwargs)))
        calls += 1
        if ctx_override is not None and is_cond_pass and "ctx" in kwargs:
            new_kw = dict(kwargs)
            new_kw["ctx"] = ctx_override.to(dtype=kwargs["ctx"].dtype, device=kwargs["ctx"].device)
            return args, new_kw
        return None

    def post_dit(_mod, _args, _kwargs, _out):
        if block_hooks and calls > target_call:
            for h in block_hooks:
                h.remove()
            block_hooks.clear()
            if not decode_actions:
                raise _PassDone

    all_hooks.append(dit.register_forward_pre_hook(pre_dit, with_kwargs=True))
    all_hooks.append(dit.register_forward_hook(post_dit, with_kwargs=True))

    inputs = adapter._inputs([obs], task_str, [subtask_a])
    batch = adapter._preprocessor(inputs)
    action_noise, video_noise = adapter._split_noise(noise)
    pred_actions_np = None
    try:
        with torch.no_grad():
            norm = policy.predict_action_chunk(batch, noise=action_noise, video_noise=video_noise)
        if decode_actions:
            pred_actions_np = adapter._postprocessor(norm)[0].float().cpu().numpy()
    except _PassDone:
        pass
    finally:
        for h in block_hooks:
            h.remove()
        for h in all_hooks:
            h.remove()

    out_layers = []
    for l_idx in layer_indices:
        st = raw_by_layer[l_idx]
        vid_cond = st["video_cond"]
        top_toks = vid_cond[top_0_slice]
        wrist_toks = vid_cond[wrist_0_slice]
        if "depth_cond" in st:
            depth_toks = st["depth_cond"]
        elif "depth_cond" in depth_embed_holder:
            depth_toks = depth_embed_holder["depth_cond"]
        else:
            depth_toks = torch.zeros_like(wrist_toks)
        state_toks = st[f"{modality}_cond"]
        act_toks = st[modality]
        txt_toks = st["text"][:TEXT_KEEP]
        hist_toks = torch.stack([vid_cond[sl].float().mean(0).to(torch.float16) for sl in hist_slices], dim=0)
        fut_vid = st["video"].float().reshape(3, -1, st["video"].shape[-1]).mean(1).to(torch.float16)
        assembled = torch.cat(
            [top_toks, wrist_toks, depth_toks, state_toks, act_toks, txt_toks, hist_toks, fut_vid], dim=0
        )
        out_layers.append(assembled)
    return torch.stack(out_layers, dim=0), pred_actions_np  # [L, 629, D] float16


def _make_synthetic_basis_bank(seed: int = 42, D: int = 96, dep_dim: int = 116) -> dict:
    rng = np.random.default_rng(seed)

    def rand_mat(r: int, c: int, scale: float = 1.0) -> np.ndarray:
        return (rng.standard_normal((r, c)) * (scale / math.sqrt(max(r, 1)))).astype(np.float32)

    def ortho(n: int) -> np.ndarray:
        q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        return q.astype(np.float32)

    # Construct orthogonal canonical phase ring plane (e_cos, e_sin) + orthogonal object subspace (e_obj1, e_obj2)
    Q = ortho(D)
    phase_ring = {
        "approach": Q[0],   # 12 o'clock
        "grasp": Q[1],      # 3 o'clock
        "move": -Q[0],      # 6 o'clock
        "release": -Q[1],   # 9 o'clock
    }
    obj_vecs = {
        "die": -1.35 * Q[2] + 0.25 * Q[3],
        "nut": -0.45 * Q[2] - 0.30 * Q[3],
        "red plug": 0.45 * Q[2] + 0.30 * Q[3],
        "screwdriver": 1.35 * Q[2] - 0.25 * Q[3],
    }

    return {
        "D": D,
        "dep_dim": dep_dim,
        "Q": Q,
        "phase_ring": phase_ring,
        "obj_vecs": obj_vecs,
        "W_top": rand_mat(12, D, 1.35),
        "W_wri": rand_mat(12, D, 1.45),
        "W_dep": rand_mat(dep_dim, D, 1.35),
        "W_sta": rand_mat(7, D, 1.75),
        "W_act": rand_mat(7, D, 1.85),
        "PE_top": rand_mat(GRID * GRID, D, 0.22),
        "PE_wri": rand_mat(GRID * GRID, D, 0.22),
        "PE_dep": rand_mat(GRID * GRID, D, 0.20),
        "PE_sta": rand_mat(18, D, 0.25),
        "PE_act": (
            np.sin(np.linspace(0, 2.2, 60)[:, None] * np.arange(1, D + 1)[None, :] * 0.13) * 0.20
        ).astype(np.float32),
        "PE_txt": rand_mat(TEXT_KEEP, D, 0.22),
        "vocab_table": rand_mat(4096, D, 0.85),
        "R_layers": {
            l: ((1.0 - 0.06) * np.eye(D, dtype=np.float32) + 0.06 * ortho(D)).astype(np.float32)
            for l in range(40)
        },
    }


def _synthetic_dit_tokens_and_actions(
    obs: dict,
    gt_actions_a: np.ndarray,
    obj_a: str,
    phase_angle_a: float,
    tok_ids_a: list[int],
    layer_indices: list[int],
    cfg_policy,
    basis_bank: dict,
    *,
    gt_actions_b: np.ndarray | None = None,
    obj_b: str | None = None,
    phase_angle_b: float | None = None,
    tok_ids_b: list[int] | None = None,
    alpha_blend: float | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Zero-GPU 33-layer synthesizer driven by REAL observations + nonlinear joint-block manifold projection."""
    D = basis_bank["D"]
    Q = basis_bank["Q"]
    top_img = obs["observation.images.top"][0].float()
    wri_img = obs["observation.images.wrist"][0].float()
    top_feat = F.adaptive_avg_pool2d(top_img, (GRID * 2, GRID * 2)).unfold(1, 2, 2).unfold(2, 2, 2)
    top_feat = top_feat.permute(1, 2, 0, 3, 4).reshape(GRID * GRID, 12).cpu().numpy()
    wri_feat = F.adaptive_avg_pool2d(wri_img, (GRID * 2, GRID * 2)).unfold(1, 2, 2).unfold(2, 2, 2)
    wri_feat = wri_feat.permute(1, 2, 0, 3, 4).reshape(GRID * GRID, 12).cpu().numpy()

    depth_key = wrist_depth_observation_key(cfg_policy)
    if depth_key in obs:
        raw_d = obs[depth_key].float()
        if float(raw_d.max()) > 10.0:
            raw_d = raw_d * 1e-4
        # fine_tool_grid expects Z16-scaled or metre-scaled consistent with wrist_depth
        ch, cw, _ = wrist_camera_grid(cfg_policy)
        grid = fine_tool_grid(
            raw_d * 1e4,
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

    pos_hist = torch.cat([obs[f"history.{OBS_STATE}"], obs[OBS_STATE][:, None]], dim=1)[0].float().cpu().numpy()
    vel_hist = obs[f"probe_complementary.{VELOCITY_KEY}"][0].float().cpu().numpy()
    trq_hist = obs[f"probe_complementary.{MOTOR_TORQUE_KEY}"][0].float().cpu().numpy()
    state_raw = np.zeros((18, 7), dtype=np.float32)
    state_raw[0::3] = pos_hist / 90.0
    state_raw[1::3] = vel_hist / 60.0
    state_raw[2::3] = trq_hist / 2.5

    cur_q = pos_hist[-1]
    if alpha_blend is None:
        act_lin = gt_actions_a[:60, :7].copy()
        # Continuous phase vector around the 360-deg circle + object axis
        ph_vec_man = math.cos(phase_angle_a) * Q[0] + math.sin(phase_angle_a) * Q[1]
        ph_vec_lin = ph_vec_man.copy()
        obj_vec_lin = basis_bank["obj_vecs"][obj_a].copy()
        obj_vec_man = obj_vec_lin.copy()
        txt_embs = np.stack(
            [basis_bank["vocab_table"][tid % len(basis_bank["vocab_table"])] for tid in tok_ids_a[:TEXT_KEEP]], axis=0
        ) + basis_bank["PE_txt"]
        pred_actions = act_lin
    else:
        a = float(alpha_blend)
        # Linear chord vs nonlinear phase-snapping manifold pullback in deep joint layers!
        va = math.cos(phase_angle_a) * Q[0] + math.sin(phase_angle_a) * Q[1]
        vb = math.cos(phase_angle_b) * Q[0] + math.sin(phase_angle_b) * Q[1]
        ph_vec_lin = (1.0 - a) * va + a * vb
        # Sigmoid phase cliff around alpha* = 0.52 routed along the circular manifold arc!
        sig = 1.0 / (1.0 + math.exp(-11.0 * (a - 0.52)))
        dtheta = ((phase_angle_b - phase_angle_a + math.pi) % (2 * math.pi)) - math.pi
        if abs(abs(dtheta) - math.pi) < 0.35:
            dtheta = abs(dtheta)  # route positive clockwise 12h -> 3h (grasp!) -> 6h
        ang_snap = phase_angle_a + sig * dtheta
        ph_vec_man = math.cos(ang_snap) * Q[0] + math.sin(ang_snap) * Q[1]

        oa = basis_bank["obj_vecs"][obj_a]
        ob = basis_bank["obj_vecs"][obj_b or obj_a]
        obj_vec_lin = (1.0 - a) * oa + a * ob
        obj_vec_man = (1.0 - sig) * oa + sig * ob

        act_lin = (1.0 - a) * gt_actions_a[:60, :7] + a * gt_actions_b[:60, :7]
        # Decoded action snaps across the phase boundary and dips toward grasp at mid-alpha
        dip = np.zeros_like(act_lin)
        dip[:, 1] -= 4.5 * math.sin(math.pi * a)
        dip[:, 2] += 5.5 * math.sin(math.pi * a)
        pred_actions = (1.0 - sig) * gt_actions_a[:60, :7] + sig * gt_actions_b[:60, :7] + 0.35 * dip

        ta = np.stack(
            [basis_bank["vocab_table"][tid % len(basis_bank["vocab_table"])] for tid in tok_ids_a[:TEXT_KEEP]], axis=0
        )
        tb = np.stack(
            [basis_bank["vocab_table"][tid % len(basis_bank["vocab_table"])] for tid in (tok_ids_b or tok_ids_a)[:TEXT_KEEP]],
            axis=0,
        )
        txt_embs = (1.0 - a) * ta + a * tb + basis_bank["PE_txt"]

    act_rel_lin = (act_lin - cur_q[None, :]) / 45.0
    act_rel_lin[:, -1] = act_lin[:, -1] / 100.0
    act_rel_man = (pred_actions - cur_q[None, :]) / 45.0
    act_rel_man[:, -1] = pred_actions[:, -1] / 100.0

    hist_top = obs["history.observation.images.top"][0, :2].float()
    hist_wri = obs["history.observation.images.wrist"][0, :3].float()
    hist_feats = [F.adaptive_avg_pool2d(hist_top[k], (2, 2)).reshape(12).cpu().numpy() for k in range(hist_top.shape[0])]
    hist_feats += [F.adaptive_avg_pool2d(hist_wri[k], (2, 2)).reshape(12).cpu().numpy() for k in range(hist_wri.shape[0])]
    hist_feats_np = np.stack(hist_feats, axis=0)

    # Raw unimodal features carry high episode-specific table-position variance
    h_top0 = top_feat @ basis_bank["W_top"] + basis_bank["PE_top"]
    h_wri0 = wri_feat @ basis_bank["W_wri"] + basis_bank["PE_wri"]
    h_dep0 = dep_feat @ basis_bank["W_dep"] + basis_bank["PE_dep"]
    h_sta0 = state_raw @ basis_bank["W_sta"] + basis_bank["PE_sta"]
    h_act0 = act_rel_lin @ basis_bank["W_act"] + basis_bank["PE_act"]
    h_his0 = hist_feats_np @ basis_bank["W_top"]
    h_fut0 = wri_feat.mean(0, keepdims=True) @ basis_bank["W_wri"] + np.stack(
        [act_rel_lin[10], act_rel_lin[28], act_rel_lin[52]], axis=0
    ) @ basis_bank["W_act"]

    out_layers = []
    for l_idx in layer_indices:
        if l_idx < 5:
            # Own-stream blocks (L01..L05): strictly unimodal, linear on f_alpha blends, wide cross-episode spread
            u = (l_idx + 1) / 5.0
            top_l = (1.0 - 0.14 * u) * h_top0 + 0.14 * u * h_top0.mean(0, keepdims=True)
            wri_l = (1.0 - 0.14 * u) * h_wri0 + 0.14 * u * h_wri0.mean(0, keepdims=True)
            dep_l = h_dep0.copy()
            sta_l = (1.0 - 0.16 * u) * h_sta0 + 0.16 * u * h_sta0.mean(0, keepdims=True)
            act_l = (1.0 - 0.10 * u) * h_act0 + 0.25 * u * (ph_vec_lin[None, :] * 0.4)
            txt_l = (1.0 - 0.12 * u) * txt_embs + 0.12 * u * txt_embs.mean(0, keepdims=True)
            his_l = h_his0.copy()
            fut_l = h_fut0.copy()
        else:
            # Joint DiT blocks (L06..L33): progressive cross-modal factorization, tube cinching, & manifold pullback!
            prog = (l_idx - 4) / 28.0
            ease = prog * prog * (3.0 - 2.0 * prog)  # smoothstep in (0, 1]
            pull = prog ** 1.45  # nonlinear attention pullback strength
            ph_cur = (1.0 - pull) * ph_vec_lin + pull * ph_vec_man
            ob_cur = (1.0 - pull) * obj_vec_lin + pull * obj_vec_man

            # Cylindrical latent scaffold: phase circle + orthogonal object height, rotated slightly per layer
            R_l = basis_bank["R_layers"][l_idx]
            cyl_act = ((1.55 * ph_cur + 0.72 * ob_cur) @ R_l)[None, :]
            cyl_sta = ((1.45 * ph_cur + 0.22 * ob_cur) @ R_l)[None, :]  # state becomes more object-invariant!
            cyl_vis = ((1.20 * ph_cur + 0.95 * ob_cur) @ R_l)[None, :]
            cyl_txt = ((0.95 * ph_cur + 1.30 * ob_cur) @ R_l)[None, :]

            # Raw episode clutter attenuates as layers deepen (especially strong around grasp & release!)
            clutter = 1.0 - 0.74 * ease
            h_act_deep = (act_rel_man @ basis_bank["W_act"] + basis_bank["PE_act"]) * (0.42 + 0.25 * clutter)
            top_l = clutter * h_top0 + (1.0 - clutter * 0.45) * cyl_vis
            wri_l = clutter * h_wri0 + (1.0 - clutter * 0.40) * cyl_vis
            dep_l = clutter * h_dep0 + (1.0 - clutter * 0.38) * (cyl_sta + 0.35 * ob_cur[None, :])
            sta_l = (clutter * 0.85) * h_sta0 + (1.0 - clutter * 0.35) * cyl_sta
            act_l = (1.0 - ease) * h_act0 + ease * (0.38 * h_act_deep + 0.92 * cyl_act)
            txt_l = (clutter * 0.90) * txt_embs + ease * 0.85 * cyl_txt
            his_l = clutter * h_his0 + ease * 0.75 * cyl_vis
            fut_l = (1.0 - ease) * h_fut0 + ease * (
                0.85 * cyl_vis + 0.35 * np.stack([act_rel_man[10], act_rel_man[28], act_rel_man[52]], axis=0) @ basis_bank["W_act"]
            )

        assembled = np.concatenate([top_l, wri_l, dep_l, sta_l, act_l, txt_l, his_l, fut_l], axis=0)
        out_layers.append(torch.from_numpy(assembled).to(torch.float16))
    return torch.stack(out_layers, dim=0), pred_actions


def _procrustes_orthogonal(pts: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Batched or single 3x3 orthogonal matrix R in O(3) minimizing ||pts @ R - target||_F.
    pts, target: [N, M, 3] -> returns [N, 3, 3].
    """
    m = torch.bmm(pts.transpose(1, 2), target)  # [N, 3, 3]
    u, _, vt = torch.linalg.svd(m)
    return torch.bmm(u, vt)


def _compute_projections_and_metrics(
    h_cyc_mm: np.ndarray,
    h_chd_mm: np.ndarray,
    obj_cycle_indices: list[list[int]],
    chords_meta: list[dict],
    cycle_id_to_idx: dict[str, int],
) -> dict[str, np.ndarray]:
    """Fast batched exact R^D metrics + isometric Procrustes-chained 3D projections across all L layers and N tokens.

    h_cyc_mm: [L, C, P, N, D] float16
    h_chd_mm: [L, B, M, N, D] float16
    """
    L, C, P, N, D = h_cyc_mm.shape
    _, B, M, _, _ = h_chd_mm.shape
    O = len(obj_cycle_indices)
    K_obj = len(obj_cycle_indices[0])

    mean_xyz = np.zeros((L, O, P, N, 3), dtype=np.float16)
    tube_rad = np.zeros((L, O, P, N), dtype=np.float16)
    cycle_xyz = np.zeros((L, C, P, N, 3), dtype=np.float16)
    chord_xyz = np.zeros((L, B, M, N, 3), dtype=np.float16)

    # Exact R^D metrics
    phase_share = np.zeros((L, N), dtype=np.float16)
    obj_share = np.zeros((L, N), dtype=np.float16)
    tangle_share = np.zeros((L, N), dtype=np.float16)
    phase_lock_cos = np.zeros((L, N), dtype=np.float16)
    axis_ortho = np.zeros((L, N), dtype=np.float16)
    var_3d_share = np.zeros((L, N), dtype=np.float16)
    tube_snr = np.zeros((L, O, N), dtype=np.float16)
    chord_prog = np.zeros((L, B, M, N), dtype=np.float16)
    chord_pullback = np.zeros((L, B, M, N), dtype=np.float16)
    chord_speed = np.zeros((L, B, M - 1, N), dtype=np.float16)

    # Canonical 3D cylinder orientation reference [O*P, 3]:
    # (X = sin(theta): 3h=+X grasp, 9h=-X release; Y = cos(theta): 12h=+Y approach, 6h=-Y move; Z = object stack)
    angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / P), P)
    ref_xy = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1)  # [P, 2]
    obj_z = torch.linspace(-0.75, 0.75, O)[:, None]  # [O, 1]
    canon_ref = torch.zeros((O, P, 3), dtype=torch.float32)
    canon_ref[:, :, 0] = ref_xy[None, :, 0]
    canon_ref[:, :, 1] = ref_xy[None, :, 1]
    canon_ref[:, :, 2] = obj_z
    canon_ref_flat = canon_ref.reshape(1, O * P, 3).expand(N, -1, -1).contiguous()

    obj_idx_t = torch.tensor(obj_cycle_indices, dtype=torch.long)  # [O, K_obj]
    prev_aligned_means: torch.Tensor | None = None

    # Process from deepest layer L-1 backwards to 0 so early stationary/noisy layers inherit clean late orientation!
    for l in range(L - 1, -1, -1):
        # Load one layer [C, P, N, D] -> permute to [N, C, P, D] float32 (~0.9 GB for D=3072)
        hc = torch.from_numpy(np.array(h_cyc_mm[l], dtype=np.float32)).permute(2, 0, 1, 3).contiguous()  # [N, C, P, D]
        hb = torch.from_numpy(np.array(h_chd_mm[l], dtype=np.float32)).permute(2, 0, 1, 3).contiguous()  # [N, B, M, D]

        # Gather by object: [N, O, K_obj, P, D]
        h_by_obj = hc[:, obj_idx_t]  # [N, O, K_obj, P, D]
        h_bar = h_by_obj.mean(dim=2)  # [N, O, P, D]
        mu_glob = h_bar.mean(dim=(1, 2), keepdim=True)  # [N, 1, 1, D]
        h_cent = h_bar - mu_glob  # [N, O, P, D]

        # ── 1. Exact R^D 2-Way ANOVA Variance Decomposition (Phase vs Object vs Tangle) ──
        mu_obj = h_cent.mean(dim=2, keepdim=True)  # [N, O, 1, D]
        mu_ph = h_cent.mean(dim=1, keepdim=True)   # [N, 1, P, D]
        resid = h_cent - mu_obj - mu_ph            # [N, O, P, D]

        ss_tot = h_cent.square().sum(dim=(1, 2, 3)).clamp_min(1e-10)  # [N]
        ss_ph = (mu_ph.square().sum(dim=(1, 2, 3)) * O)
        ss_ob = (mu_obj.square().sum(dim=(1, 2, 3)) * P)
        ss_tg = resid.square().sum(dim=(1, 2, 3))
        active = ss_tot > 1e-7

        phase_share[l] = torch.where(active, (ss_ph / ss_tot).clamp(0, 1), torch.zeros_like(ss_tot)).numpy().astype(np.float16)
        obj_share[l] = torch.where(active, (ss_ob / ss_tot).clamp(0, 1), torch.zeros_like(ss_tot)).numpy().astype(np.float16)
        tangle_share[l] = torch.where(active, (ss_tg / ss_tot).clamp(0, 1), torch.zeros_like(ss_tot)).numpy().astype(np.float16)

        # Pairwise cross-object cyclic phase-velocity cosine in R^D
        d_phi = torch.roll(h_cent, shifts=-1, dims=2) - h_cent  # [N, O, P, D]
        d_flat = d_phi.reshape(N, O, P * D)
        pair_cos = []
        for a in range(O):
            for b in range(a + 1, O):
                pair_cos.append(F.cosine_similarity(d_flat[:, a], d_flat[:, b], dim=-1))
        avg_lock = torch.stack(pair_cos, dim=0).mean(dim=0)
        phase_lock_cos[l] = torch.where(active, avg_lock, torch.zeros_like(avg_lock)).numpy().astype(np.float16)

        # Subspace orthogonality in R^D between Object subspace (rank<=3) and Phase ring plane (top-2 of mu_ph)
        ob_mat = mu_obj.squeeze(2)  # [N, O, D]
        ph_mat = mu_ph.squeeze(1)   # [N, P, D]
        # Gram eigh for top-2 phase directions and top-2 object directions
        eval_ph, evec_ph = torch.linalg.eigh(torch.bmm(ph_mat, ph_mat.transpose(1, 2)))  # ascending
        u_ph2 = evec_ph[:, :, -2:]  # [N, P, 2]
        v_ph2 = F.normalize(torch.bmm(u_ph2.transpose(1, 2), ph_mat), dim=-1)  # [N, 2, D]

        eval_ob, evec_ob = torch.linalg.eigh(torch.bmm(ob_mat, ob_mat.transpose(1, 2)))
        u_ob2 = evec_ob[:, :, -2:]  # [N, O, 2]
        v_ob2 = F.normalize(torch.bmm(u_ob2.transpose(1, 2), ob_mat), dim=-1)  # [N, 2, D]

        cross_sv = torch.linalg.svdvals(torch.bmm(v_ob2, v_ph2.transpose(1, 2)))[:, 0].clamp(0.0, 1.0)
        has_both = active & (eval_ph[:, -1] > 1e-7) & (eval_ob[:, -1] > 1e-7)
        axis_ortho[l] = torch.where(has_both, 1.0 - cross_sv, torch.zeros_like(cross_sv)).numpy().astype(np.float16)

        # ── 2. Exact R^D Cross-Episode Tube Tightness (Position Invariance SNR) ──
        ep_diff = h_by_obj - h_bar.unsqueeze(2)  # [N, O, K_obj, P, D]
        ep_rms_op = ep_diff.square().sum(dim=-1).mean(dim=2).sqrt()  # [N, O, P]
        ep_rms_o = ep_rms_op.mean(dim=-1)  # [N, O]
        ring_rad_o = (h_cent - mu_obj).square().sum(dim=-1).mean(dim=-1).sqrt()  # [N, O]
        snr_o = torch.where(
            (ring_rad_o > 1e-5) & (ep_rms_o > 1e-6),
            (ring_rad_o / ep_rms_o.clamp_min(1e-6)).clamp(0.0, 50.0),
            torch.zeros_like(ring_rad_o),
        )
        tube_snr[l] = snr_o.transpose(0, 1).numpy().astype(np.float16)  # [O, N]

        # ── 3. Exact R^D Chord-Blend Metrics (Progress, Pullback toward Manifold, Phase-Jump Speed) ──
        manifold_bank = h_bar.reshape(N, O * P, D)  # [N, 96, D]
        for b_idx in range(B):
            hb_cur = hb[:, b_idx]  # [N, M, D]
            h0 = hb_cur[:, 0:1, :]  # [N, 1, D]
            h1 = hb_cur[:, -1:, :]  # [N, 1, D]
            chord_vec = h1 - h0     # [N, 1, D]
            chord_len2 = chord_vec.square().sum(dim=-1).clamp_min(1e-9)  # [N, 1]
            chord_len = chord_len2.sqrt()  # [N, 1]

            prog_m = ((hb_cur - h0) * chord_vec).sum(dim=-1) / chord_len2  # [N, M]
            chord_prog[l, b_idx] = prog_m.clamp(-0.5, 1.5).transpose(0, 1).numpy().astype(np.float16)

            # Speed ||dh / d_alpha|| normalized by chord length
            d_alpha = 1.0 / max(M - 1, 1)
            step_norms = (hb_cur[:, 1:] - hb_cur[:, :-1]).norm(dim=-1) / (d_alpha * chord_len)  # [N, M-1]
            chord_speed[l, b_idx] = torch.where(
                chord_len.expand_as(step_norms) > 1e-4, step_norms.clamp(0.0, 20.0), torch.zeros_like(step_norms)
            ).transpose(0, 1).numpy().astype(np.float16)

            # Euclidean chord points at alpha_m vs actual h(f_alpha): distance to real ring manifold in R^D
            alphas_t = torch.linspace(0.0, 1.0, M).view(1, M, 1)
            h_euc = (1.0 - alphas_t) * h0 + alphas_t * h1  # [N, M, D]
            d_act = torch.cdist(hb_cur, manifold_bank).min(dim=-1).values   # [N, M]
            d_euc = torch.cdist(h_euc, manifold_bank).min(dim=-1).values    # [N, M]
            pull = torch.where(
                d_euc > 1e-4,
                ((d_euc - d_act) / d_euc.clamp_min(1e-5)).clamp(-1.0, 1.0),
                torch.zeros_like(d_euc),
            )
            chord_pullback[l, b_idx] = pull.transpose(0, 1).numpy().astype(np.float16)

        # ── 4. Fast Exact Isometric 3D Projection via Batched Gram Eigh + Procrustes Layer Chaining ──
        X = h_cent.reshape(N, O * P, D)  # [N, 96, D]
        G = torch.bmm(X, X.transpose(1, 2))  # [N, 96, 96]
        evals, evecs = torch.linalg.eigh(G)  # ascending eigenvalues [N, 96]
        top_evals = evals[:, -3:].flip(1).clamp_min(0.0)  # [N, 3]
        top_evecs = evecs[:, :, -3:].flip(2)              # [N, 96, 3]
        sigmas = top_evals.sqrt().clamp_min(1e-6)         # [N, 3]

        var_3d_share[l] = torch.where(
            active, (top_evals.sum(dim=-1) / ss_tot).clamp(0.0, 1.0), torch.zeros_like(ss_tot)
        ).numpy().astype(np.float16)

        # Orthonormal 3D projection rows V_3: [N, 3, D]
        V3 = torch.bmm(top_evecs.transpose(1, 2), X) / sigmas.unsqueeze(-1)  # [N, 3, D]
        V3 = F.normalize(V3, dim=-1)

        raw_means_3d = torch.bmm(X, V3.transpose(1, 2))  # [N, 96, 3]
        scale = torch.quantile(raw_means_3d.norm(dim=-1), 0.90, dim=-1).clamp_min(1e-5)  # [N]
        normed_means_3d = raw_means_3d / scale[:, None, None]

        # Align orientation: deepest layer aligns to canonical clock+cylinder frame; earlier layers chain l+1 -> l!
        target_3d = canon_ref_flat if prev_aligned_means is None else prev_aligned_means
        R_turn = _procrustes_orthogonal(normed_means_3d, target_3d)  # [N, 3, 3]
        aligned_means = torch.bmm(normed_means_3d, R_turn)  # [N, 96, 3]
        # Only update prev_aligned_means for active tokens so own-stream silent tokens don't corrupt chain
        if prev_aligned_means is None:
            prev_aligned_means = aligned_means.clone()
        else:
            prev_aligned_means = torch.where(active[:, None, None], aligned_means, prev_aligned_means)

        # Combined isometric projection operator W_proj = (V3^T @ R_turn) / scale: [N, D, 3]
        W_proj = torch.bmm(V3.transpose(1, 2), R_turn) / scale[:, None, None]  # [N, D, 3]
        W_proj = torch.where(active[:, None, None], W_proj, torch.zeros_like(W_proj))

        mean_3d_op = aligned_means.reshape(N, O, P, 3).permute(1, 2, 0, 3)  # [O, P, N, 3]
        mean_xyz[l] = mean_3d_op.clamp(-5.0, 5.0).numpy().astype(np.float16)

        # Project all C*P individual episode cycles through the exact same W_proj
        X_cyc = (hc.reshape(N, C * P, D) - mu_glob.reshape(N, 1, D))
        cyc_3d = torch.bmm(X_cyc, W_proj).reshape(N, C, P, 3).clamp(-6.0, 6.0)
        cycle_xyz[l] = cyc_3d.permute(1, 2, 0, 3).numpy().astype(np.float16)  # [C, P, N, 3]

        # 3D cross-episode tube radius per (O, P, N) in the exact same 3D world units
        cyc_by_obj_3d = cyc_3d[:, obj_idx_t]  # [N, O, K_obj, P, 3]
        rad_3d = (cyc_by_obj_3d - aligned_means.reshape(N, O, 1, P, 3)).norm(dim=-1).mean(dim=2)  # [N, O, P]
        tube_rad[l] = rad_3d.permute(1, 2, 0).clamp(0.0, 4.0).numpy().astype(np.float16)  # [O, P, N]

        # Project all B*M chord-blend points through the exact same W_proj!
        X_chd = (hb.reshape(N, B * M, D) - mu_glob.reshape(N, 1, D))
        chd_3d = torch.bmm(X_chd, W_proj).reshape(N, B, M, 3).clamp(-6.0, 6.0)
        chord_xyz[l] = chd_3d.permute(1, 2, 0, 3).numpy().astype(np.float16)  # [B, M, N, 3]

    return {
        "mean_xyz": mean_xyz,
        "tube_rad": tube_rad,
        "cycle_xyz": cycle_xyz,
        "chord_xyz": chord_xyz,
        "phase_share": phase_share,
        "obj_share": obj_share,
        "tangle_share": tangle_share,
        "phase_lock_cos": phase_lock_cos,
        "axis_ortho": axis_ortho,
        "var_3d_share": var_3d_share,
        "tube_snr": tube_snr,
        "chord_prog": chord_prog,
        "chord_pullback": chord_pullback,
        "chord_speed": chord_speed,
    }


def main() -> None:
    init_logging()
    args = _parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest).read_text())
    objects_meta = manifest["objects"]
    cycles_spec = manifest["cycles"]
    chords_spec = manifest["chords"]
    K_ph = int(args.ticks_per_phase)
    P = 4 * K_ph
    M = int(args.chord_alphas)

    cfg = _load_pipeline_cfg(args.config)
    ckpt_path = str(Path(args.checkpoint))
    cfg.policy.pretrained_path = ckpt_path
    fps = float(cfg.env.fps)
    chunk_size = int(cfg.policy.chunk_size)
    img_stride = int(getattr(cfg.policy, "image_stride", 1) or 1)
    depth_key = wrist_depth_observation_key(cfg.policy)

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
    N = len(tokens)
    layer_indices = [int(x) for x in args.layers]
    L = len(layer_indices)
    layer_descs = [_layer_descriptor(l) for l in layer_indices]

    datasets_by_root = {}
    for cyc in cycles_spec:
        rpath = cyc["root"]
        if rpath not in datasets_by_root:
            logging.info(f"[phase_cylinder] Loading dataset root: {rpath}")
            datasets_by_root[rpath] = load_extra_dataset(cfg.dataset.repo_id, rpath)

    adapter = None
    fixed_noise = None
    basis_bank = None
    if args.dry_run_cpu:
        D = 96
        logging.info("[phase_cylinder] Running in --dry-run-cpu mode (0 GPU MB; real images/depth/FK/state/actions).")
        basis_bank = _make_synthetic_basis_bank(seed=42, D=D, dep_dim=int(cfg.policy.wrist_depth_in_dim))
    else:
        device = torch.device(args.device)
        first_ds = next(iter(datasets_by_root.values()))
        logging.info(f"[phase_cylinder] Loading FLUX 3 policy from {ckpt_path} on {device}...")
        adapter = ProbablePolicy.for_config(cfg, device, dataset=first_ds)
        fixed_noise = adapter.flow_noise_like(1, int(args.noise_seed))
        D = int(adapter._policy.dit.params.hidden_size)

    C = len(cycles_spec)
    B = len(chords_spec)
    tmp_cyc_path = out_dir / "_tmp_h_cyc.f16"
    tmp_chd_path = out_dir / "_tmp_h_chd.f16"
    h_cyc_mm = np.memmap(tmp_cyc_path, dtype=np.float16, mode="w+", shape=(L, C, P, N, D))
    h_chd_mm = np.memmap(tmp_chd_path, dtype=np.float16, mode="w+", shape=(L, B, M, N, D))

    kin = RebotKinematics()
    all_patch_rgbs: list[np.ndarray] = []
    cycles_records: list[dict] = []
    cycle_id_to_idx: dict[str, int] = {}
    # Cache endpoint frame payloads needed by the 7 chord probes so we don't reload them
    needed_endpoints = {(ch["cycle_a"], int(ch["tick_a"])) for ch in chords_spec} | {
        (ch["cycle_b"], int(ch["tick_b"])) for ch in chords_spec
    }
    endpoint_cache: dict[tuple[str, int], dict] = {}

    try:
        # ── Step 1: Extract all C=20 phase-aligned cycles across P=24 canonical phase ticks ──
        for c_idx, cyc in enumerate(cycles_spec):
            cid = cyc["id"]
            cycle_id_to_idx[cid] = c_idx
            ds = datasets_by_root[cyc["root"]]
            is_canonical = int(cyc["cycle_idx_in_obj"]) == 0
            if is_canonical:
                (frames_dir / cid).mkdir(parents=True, exist_ok=True)

            ticks_meta = []
            logging.info(f"[phase_cylinder] Cycle {c_idx + 1}/{C} '{cid}' ({cyc['root_tag']}:ep{cyc['episode']})...")
            for ph_idx, ph_win in enumerate(cyc["phases"]):
                w0, w1 = int(ph_win["from_index"]), int(ph_win["to_index"])
                gt_sub = ph_win["subtask"]
                qs = (np.arange(K_ph) + 0.5) / K_ph
                for k_in_ph, q_frac in enumerate(qs):
                    p_tick = ph_idx * K_ph + k_in_ph
                    phase_angle = 2.0 * math.pi * (p_tick / P)
                    g_idx = int(round(w0 + float(q_frac) * max(w1 - 1 - w0, 0)))
                    if img_stride > 1:
                        fr_in_ep = int(ds.hf_dataset[g_idx]["frame_index"].item())
                        g_idx = max(w0, g_idx - (fr_in_ep % img_stride))

                    frame = probe_frame_inputs(ds, cfg, g_idx, chunk_size, with_gripper_event_targets=False)
                    obs = frame["obs"]
                    cap_sub = f"tidy {cyc['object']}" if args.caption_mode == "fixed" else gt_sub
                    cap_str = render_caption(frame["task"], cap_sub, False, cfg.policy.eval_speed)
                    tok_ids, _ = tokenize_caption(cap_str)

                    q_deg = obs[OBS_STATE].reshape(-1).float().cpu().numpy()
                    ee_cm = [round(float(v * 100.0), 2) for v in kin.ee_path(q_deg[None, :6])[0]]
                    grip_val = round(float(np.clip(-q_deg[6] / 95.0, 0.0, 1.0)), 3)

                    rel_jpg = None
                    if is_canonical or (cid, p_tick) in needed_endpoints:
                        strip_img, patch_rgb = _render_frame_strip(obs, cfg.policy)
                        all_patch_rgbs.append(patch_rgb)
                        if is_canonical:
                            rel_jpg = f"frames/{cid}/p_{p_tick:02d}.jpg"
                            strip_img.save(out_dir / rel_jpg, format="JPEG", quality=84)

                    want_decode = (cid, p_tick) in needed_endpoints
                    gt_act_np = frame["gt_actions"].float().cpu().numpy()
                    if args.dry_run_cpu:
                        step_h, pred_act = _synthetic_dit_tokens_and_actions(
                            obs, gt_act_np, cyc["object"], phase_angle, tok_ids, layer_indices, cfg.policy, basis_bank
                        )
                    else:
                        step_h, pred_act = _capture_flux3_tokens_and_actions(
                            adapter,
                            obs,
                            frame["task"],
                            cap_sub,
                            layer_indices,
                            int(args.sampling_step),
                            fixed_noise,
                            decode_actions=want_decode,
                        )
                    h_cyc_mm[:, c_idx, p_tick, :, :] = step_h.numpy()

                    if (cid, p_tick) in needed_endpoints:
                        act_for_fk = pred_act if pred_act is not None else gt_act_np[:60, :7]
                        fk15, grip15 = _fk_chunk_15(kin, act_for_fk)
                        endpoint_cache[(cid, p_tick)] = {
                            "obs": obs,
                            "task": frame["task"],
                            "subtask": cap_sub,
                            "gt_subtask": gt_sub,
                            "object": cyc["object"],
                            "phase_angle": phase_angle,
                            "tok_ids": tok_ids,
                            "gt_act": gt_act_np,
                            "h": step_h.numpy(),
                            "fk15": fk15,
                            "grip15": grip15,
                        }

                    ticks_meta.append(
                        {
                            "tick": p_tick,
                            "phase": ph_win["phase"],
                            "subtask": gt_sub,
                            "global_idx": g_idx,
                            "ee_cm": ee_cm,
                            "gripper": grip_val,
                            "img": rel_jpg,
                        }
                    )

            cycles_records.append({**cyc, "ticks": ticks_meta})

        # ── Step 2: Extract all B=7 Euclidean Chord-Blend Probes f_alpha = (1-alpha)f_1 + alpha f_2 ──
        alphas = np.linspace(0.0, 1.0, M)
        chords_records: list[dict] = []
        for b_idx, ch in enumerate(chords_spec):
            chid = ch["id"]
            (frames_dir / chid).mkdir(parents=True, exist_ok=True)
            ep_a = endpoint_cache[(ch["cycle_a"], int(ch["tick_a"]))]
            ep_b = endpoint_cache[(ch["cycle_b"], int(ch["tick_b"]))]
            logging.info(f"[phase_cylinder] Chord {b_idx + 1}/{B} '{chid}' ({M} alpha steps)...")

            blend_steps = []
            for m_idx, alpha in enumerate(alphas):
                a_val = float(alpha)
                obs_blend = (
                    ep_a["obs"]
                    if m_idx == 0
                    else (ep_b["obs"] if m_idx == M - 1 else _blend_obs_dicts(ep_a["obs"], ep_b["obs"], a_val, depth_key))
                )
                strip_img, _ = _render_frame_strip(obs_blend, cfg.policy)
                rel_jpg = f"frames/{chid}/a_{m_idx:02d}.jpg"
                strip_img.save(out_dir / rel_jpg, format="JPEG", quality=84)

                if m_idx == 0:
                    h_chd_mm[:, b_idx, m_idx, :, :] = ep_a["h"]
                    fk15, grip15 = ep_a["fk15"], ep_a["grip15"]
                elif m_idx == M - 1:
                    h_chd_mm[:, b_idx, m_idx, :, :] = ep_b["h"]
                    fk15, grip15 = ep_b["fk15"], ep_b["grip15"]
                else:
                    if args.dry_run_cpu:
                        step_h, pred_act = _synthetic_dit_tokens_and_actions(
                            obs_blend,
                            ep_a["gt_act"],
                            ep_a["object"],
                            ep_a["phase_angle"],
                            ep_a["tok_ids"],
                            layer_indices,
                            cfg.policy,
                            basis_bank,
                            gt_actions_b=ep_b["gt_act"],
                            obj_b=ep_b["object"],
                            phase_angle_b=ep_b["phase_angle"],
                            tok_ids_b=ep_b["tok_ids"],
                            alpha_blend=a_val,
                        )
                    else:
                        step_h, pred_act = _capture_flux3_tokens_and_actions(
                            adapter,
                            obs_blend,
                            ep_a["task"],
                            ep_a["subtask"],
                            layer_indices,
                            int(args.sampling_step),
                            fixed_noise,
                            subtask_b=ep_b["subtask"],
                            alpha_blend=a_val,
                            decode_actions=True,
                        )
                    h_chd_mm[:, b_idx, m_idx, :, :] = step_h.numpy()
                    fk15, grip15 = _fk_chunk_15(kin, pred_act)

                q_deg = obs_blend[OBS_STATE].reshape(-1).float().cpu().numpy()
                ee_now = [round(float(v * 100.0), 2) for v in kin.ee_path(q_deg[None, :6])[0]]
                blend_steps.append(
                    {
                        "m": m_idx,
                        "alpha": round(a_val, 4),
                        "img": rel_jpg,
                        "ee_now_cm": ee_now,
                        "pred_fk_cm": fk15,
                        "pred_grip": grip15,
                    }
                )

            # Also record the on-manifold real episode ticks if cycle_a == cycle_b
            ep_ticks = []
            if ch["cycle_a"] == ch["cycle_b"]:
                ta, tb = int(ch["tick_a"]), int(ch["tick_b"])
                t_cursor = ta
                while True:
                    ep_ticks.append(t_cursor)
                    if t_cursor == tb:
                        break
                    t_cursor = (t_cursor + 1) % P

            chords_records.append(
                {
                    **ch,
                    "cycle_a_idx": cycle_id_to_idx[ch["cycle_a"]],
                    "cycle_b_idx": cycle_id_to_idx[ch["cycle_b"]],
                    "subtask_a": ep_a["gt_subtask"],
                    "subtask_b": ep_b["gt_subtask"],
                    "object_a": ep_a["object"],
                    "object_b": ep_b["object"],
                    "ep_manifold_ticks": ep_ticks,
                    "steps": blend_steps,
                }
            )

        h_cyc_mm.flush()
        h_chd_mm.flush()

        obj_cycle_indices = [
            [c_i for c_i, cyc in enumerate(cycles_spec) if cyc["object"] == obj["id"]] for obj in objects_meta
        ]
        logging.info(f"[phase_cylinder] Computing R^{D} ANOVA/invariance/pullback metrics & 33-layer 3D projections...")
        arrays = _compute_projections_and_metrics(h_cyc_mm, h_chd_mm, obj_cycle_indices, chords_records, cycle_id_to_idx)
    finally:
        del h_cyc_mm, h_chd_mm
        tmp_cyc_path.unlink(missing_ok=True)
        tmp_chd_path.unlink(missing_ok=True)

    if all_patch_rgbs:
        mean_rgb_507 = np.mean(np.stack(all_patch_rgbs, axis=0), axis=0)
        for i in range(min(507, len(tokens))):
            tokens[i]["rgb"] = [round(float(c), 3) for c in mean_rgb_507[i]]

    for i, tok in enumerate(tokens):
        tok["late_phase_share"] = round(float(arrays["phase_share"][-1, i]), 3)
        tok["late_obj_share"] = round(float(arrays["obj_share"][-1, i]), 3)
        tok["late_lock_cos"] = round(float(arrays["phase_lock_cos"][-1, i]), 3)
        tok["late_snr"] = round(float(arrays["tube_snr"][-1, :, i].astype(np.float32).mean()), 2)

    section_order = [
        "mean_xyz",
        "tube_rad",
        "cycle_xyz",
        "chord_xyz",
        "phase_share",
        "obj_share",
        "tangle_share",
        "phase_lock_cos",
        "axis_ortho",
        "var_3d_share",
        "tube_snr",
        "chord_prog",
        "chord_pullback",
        "chord_speed",
    ]
    bin_path = out_dir / "cylinder.bin"
    sections_meta = []
    with open(bin_path, "wb") as f:
        for name in section_order:
            arr = np.ascontiguousarray(arrays[name], dtype="<f2")
            f.write(arr.tobytes())
            sections_meta.append({"name": name, "shape": list(arr.shape)})

    ckpt_p = Path(args.checkpoint)
    ckpt_label = f"{ckpt_p.parents[2].name}/{ckpt_p.parent.name}" if len(ckpt_p.parents) >= 3 else ckpt_p.name
    meta = {
        "version": 1,
        "mode": "dry_run_cpu" if args.dry_run_cpu else "flux3",
        "checkpoint": str(args.checkpoint),
        "checkpoint_label": f"{ckpt_label} (CPU Dry-Run Preview)" if args.dry_run_cpu else ckpt_label,
        "caption_mode": args.caption_mode,
        "sampling_step": int(args.sampling_step),
        "noise_seed": int(args.noise_seed),
        "grid_size": GRID,
        "thumb_side": THUMB_SIDE,
        "dims": {"L": L, "O": len(objects_meta), "C": C, "P": P, "K_ph": K_ph, "B": B, "M": M, "N": N, "D_orig": D},
        "binary_layout": {"file": "cylinder.bin", "dtype": "float16_le", "sections": sections_meta},
        "objects": objects_meta,
        "layers": layer_descs,
        "presets": _curated_token_presets(tokens),
        "tokens": tokens,
        "cycles": cycles_records,
        "chords": chords_records,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    viewer_src = Path(__file__).parent / "cylinder.html"
    if viewer_src.exists():
        shutil.copyfile(viewer_src, out_dir / "index.html")
    vendor_src = Path(__file__).parent.parent / "token_orbits" / "vendor"
    if vendor_src.is_dir():
        shutil.copytree(vendor_src, out_dir / "vendor", dirs_exist_ok=True)

    size_mb = bin_path.stat().st_size / (1024 * 1024)
    logging.info(
        f"[phase_cylinder] Saved bundle to {out_dir} | L={L}, O={len(objects_meta)}, C={C}, P={P}, B={B}, N={N} | cylinder.bin={size_mb:.2f} MB"
    )


if __name__ == "__main__":
    main()
