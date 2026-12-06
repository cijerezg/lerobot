#!/usr/bin/env python3
"""Bidirectional Video <-> Action Oracle & Counterfactual Coupling Study for FLUX 3.

Tests on strictly out-of-training frames (held-out VAL_20261203 + newly annotated INF_20261205):
  1. Video -> Action: Given ground-truth future wrist video x_{v,0}, how accurately does FLUX 3
     generate the 60-tick action trajectory compared to raw joint generation, across:
       - Synchronized 1/t conditional bridge (normal shift=5.0 video schedule)
       - Oracle-First lead conditioning from Step 0 at t_v in {0.35, 0.15, 0.00}
       - Counterfactuals: Static wrist hold (0 ego-motion) & Paired opposite-motion donor video
  2. Action -> Video: Given ground-truth future actions x_{a,0}, how accurately does FLUX 3
     generate the 3-latent (9-frame, ~1.7s) future wrist video compared to raw joint generation,
     across:
       - Synchronized 1/t conditional bridge (normal shift=2.0 action schedule)
       - Oracle-First lead conditioning from Step 0 at t_a in {0.15, 0.00}
       - Counterfactuals: Zero-delta hold action & Paired opposite-motion donor action

Usage:
    uv run python lerobot/adhocs/video_action_coupling/run.py \
        --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model \
        --n-seeds 8
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as F_vision
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.flux3 import Flux3Policy
from lerobot.policies.flux3.processor_flux3 import make_flux3_pre_post_processors_from_pretrained
from lerobot.policies.flux3.f3 import VEC_DIM, batched_prc_audio, batched_prc_vid, packing, sampling, times_to_ids
from lerobot.policies.flux3.wrist_depth import wrist_depth_observation_key
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.inference import COMMAND_HISTORY
from lerobot.rl.flux3.rl_flux3 import render_caption
from lerobot.rl.flux3.wrist_depth_data import load_causal_wrist_depth_png, wrist_depth_role
from lerobot.robots.rebot_b601_follower.kinematics import RebotKinematics
from lerobot.utils.constants import ACTION, OBS_STATE


FONT_MD = ImageFont.load_default(size=13)
FONT_SM = ImageFont.load_default(size=11)


@dataclass
class PackedAnchor:
    meta: dict[str, Any]
    caption: str
    ep_idx: int
    frame_idx: int
    state_now: np.ndarray  # (7,)
    gt_chunk: np.ndarray  # (60, 7) raw commands in deg
    gt_ee: np.ndarray  # (60, 3) in metres
    start_ee: np.ndarray  # (3,) in metres
    cond: dict[str, torch.Tensor]  # CPU tensors (1, ...)
    x_video_gt: torch.Tensor  # (1, 507, 96) float32 CPU
    x_video_hold: torch.Tensor  # (1, 507, 96) float32 CPU (static wrist t=0 repeated)
    x_action_gt: torch.Tensor  # (1, 60, 7) float32 CPU (scaled by action_scale)
    x_action_hold: torch.Tensor  # (1, 60, 7) float32 CPU (zero-delta hold)
    obs_top_rgb: np.ndarray  # (H, W, 3) uint8
    obs_wrist_rgb: np.ndarray  # (416, 416, 3) uint8
    gt_wrist_seq: torch.Tensor  # (9, 3, 416, 416) float32 CPU in [0, 1]
    vae_wrist_seq: torch.Tensor  # (9, 3, 416, 416) float32 CPU in [0, 1]


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model"),
    )
    ap.add_argument(
        "--anchors",
        type=Path,
        default=Path("lerobot/adhocs/video_action_coupling/anchors.json"),
    )
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=20261205)
    ap.add_argument("--out", type=Path, default=None)
    return ap.parse_args()


@torch.no_grad()
def decode_future_wrist(vae, x_video_tokens: torch.Tensor, config) -> torch.Tensor:
    """Decode (B, 507, 96) video tokens -> (B, 9, 3, H, W) float32 in [0, 1] on CPU."""
    h, w = config.future_latent_hw
    latent = rearrange(x_video_tokens.float(), "b (t h w) c -> b c t h w", h=h, w=w)
    t_lat = latent.shape[2]
    n_frames = 1 + 4 * (t_lat - 1)
    if 1 < t_lat < 5:
        latent = torch.cat([latent, latent[:, :, -1:].expand(-1, -1, 5 - t_lat, -1, -1)], dim=2)
    # Decode per sample to keep peak VRAM modest
    outs = []
    for i in range(latent.shape[0]):
        dec = vae.decode(latent[i : i + 1].to("cuda", torch.bfloat16))[0].float()  # (3, T_pad, H, W) in [-1, 1]
        dec = dec[:, :n_frames].clamp(-1.0, 1.0).add(1.0).mul(0.5)  # (3, 9, H, W) in [0, 1]
        outs.append(dec.permute(1, 0, 2, 3).cpu())  # (9, 3, H, W)
    return torch.stack(outs, dim=0)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample PSNR in dB for (B, T, C, H, W) tensors in [0, 1]."""
    mse = (pred - target).square().flatten(1).mean(dim=1).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def compute_ssim_batch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard 11x11 box-window SSIM averaged over frames/channels for (B, T, C, H, W) in [0, 1]."""
    b, t, c, h, w = pred.shape
    x = pred.reshape(b * t * c, 1, h, w)
    y = target.reshape(b * t * c, 1, h, w)
    c1, c2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    mu_x2, mu_y2, mu_xy = mu_x.square(), mu_y.square(), mu_x * mu_y
    sig_x2 = F.avg_pool2d(x.square(), 11, stride=1, padding=5) - mu_x2
    sig_y2 = F.avg_pool2d(y.square(), 11, stride=1, padding=5) - mu_y2
    sig_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    ssim_map = (num / den).mean(dim=(-3, -2, -1)).reshape(b, t * c).mean(dim=1)
    return ssim_map


def pairwise_spread_3d_mm(ee_paths: np.ndarray) -> tuple[float, float]:
    """Mean pairwise 3D spread (path-mean and terminal, in mm) across K samples (K, T, 3)."""
    k = ee_paths.shape[0]
    if k < 2:
        return 0.0, 0.0
    ii, jj = np.triu_indices(k, 1)
    dists = np.linalg.norm(ee_paths[ii] - ee_paths[jj], axis=-1) * 1000.0  # (pairs, T)
    return float(dists.mean()), float(dists[:, -1].mean())


def unnormalize_on_anchor(post, policy: Flux3Policy, x_action_scaled: torch.Tensor, state_anchor: np.ndarray) -> np.ndarray:
    """Decode (B, 60, 7) scaled DiT action tokens relative to ``state_anchor`` -> (B, 60, 7) raw commands."""
    # Ensure the postprocessor's connected history step holds this anchor's state_anchor
    b = x_action_scaled.shape[0]
    for step in post.steps:
        hist = getattr(step, "history", None)
        if hist is not None:
            hist.state_anchor = torch.as_tensor(state_anchor, dtype=torch.float32)[None].expand(b, -1).clone()
    norm_act = policy._flip(x_action_scaled.float().cpu() / float(policy.config.action_scale))
    return post(norm_act).float().cpu().numpy()


@torch.no_grad()
def pack_all_anchors(
    manifest: dict[str, Any],
    policy: Flux3Policy,
    pre,
    post,
    kin: RebotKinematics,
    device: torch.device,
) -> dict[str, PackedAnchor]:
    cfg = policy.config
    vae = policy.frozen.video_vae
    cameras = cfg.camera_order
    fut_cams = cfg.future_camera_order
    fut_layout = "single" if len(fut_cams) == 1 else cfg.camera_layout
    fps = float(cfg.fps)
    horizon = int(cfg.chunk_size)
    stride = int(cfg.future_video_stride)
    n_img_obs = int(cfg.n_image_obs_steps)
    ak = f"x_{policy.modality}"
    fut_canvas_hw = tuple(
        cfg.future_canvas_hw
        or (
            (cfg.canvas_hw[0], cfg.canvas_hw[1] // len(cameras))
            if len(fut_cams) == 1 and len(cameras) > 1
            else cfg.canvas_hw
        )
    )

    times = [offset / fps for offset in cfg.image_obs_offsets] + [
        (1 + k) / fps for k in range(0, horizon, stride)
    ]

    # Group anchors by dataset root so each root is opened once
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["anchors"]:
        by_ds.setdefault(entry["dataset"], []).append(entry)

    packed: dict[str, PackedAnchor] = {}
    for ds_key, entries in by_ds.items():
        root = Path(manifest["datasets"][ds_key])
        print(f"[pack] Loading dataset {ds_key} from {root}...")
        ds = LeRobotDataset(root.name, root=root, delta_timestamps={k: times for k in cameras})
        table = windows.read_frames(root)
        all_states = windows.states(table)
        state_wins = windows.windows(all_states, table, cfg.obs_offsets)
        raw_actions = np.stack(table[ACTION]).astype(np.float32)
        cmd_wins = windows.windows(raw_actions, table, range(-cfg.n_obs_steps, horizon))
        gt_chunks = windows.windows(raw_actions, table, range(0, horizon))

        for entry in entries:
            idx = int(entry["index"])
            item = ds[idx]
            ep_idx = int(table.episode_index.iloc[idx])
            fr_idx = int(item["frame_index"])
            caption = render_caption(item["task"], entry["subtask"], bool(entry["mistake"]), entry["speed"])

            # Match uint8 replay-buffer storage pipeline (448x448 uint8)
            views_u8 = {
                k: (F_vision.resize(item[k], list(cfg.image_storage_size)) * 255.0)
                .round()
                .clamp(0.0, 255.0)
                .to(torch.uint8)
                for k in cameras
            }
            obs_batch: dict[str, Any] = {
                k: views_u8[k][None, :n_img_obs] for k in cameras
            }
            obs_batch[OBS_STATE] = torch.as_tensor(state_wins[idx])[None]
            obs_batch[COMMAND_HISTORY] = torch.as_tensor(cmd_wins[idx, : cfg.n_obs_steps])[None]
            obs_batch[ACTION] = torch.as_tensor(cmd_wins[idx])[None]
            obs_batch["task"] = [caption]
            if cfg.use_wrist_depth:
                raw_d = load_causal_wrist_depth_png(root, ep_idx, fr_idx, depth_role=wrist_depth_role(cfg))
                obs_batch[wrist_depth_observation_key(cfg)] = torch.from_numpy(raw_d.astype(np.float32))[None]

            proc = pre(dict(obs_batch))

            # Roundtrip action normalization sanity check
            state_now = state_wins[idx, -1, : cfg.action_dim].astype(np.float64)
            gt_chunk = gt_chunks[idx].astype(np.float64)
            rt_unnorm = post(proc[ACTION])[0].float().cpu().numpy()
            rt_err = float(np.abs(rt_unnorm - gt_chunk).max())
            if rt_err > 0.25:
                print(f"  [note] {entry['id']}: max action clip diff = {rt_err:.3f} deg (within clip=6.0)")

            # Zero-motion hold action window (past commands unchanged, all 60 future commands = state_now)
            hold_cmds = cmd_wins[idx].copy()
            hold_cmds[cfg.n_obs_steps :] = state_now.astype(np.float32)
            hold_batch = dict(obs_batch)
            hold_batch[ACTION] = torch.as_tensor(hold_cmds)[None]
            proc_hold = pre(hold_batch)

            states_norm, past_norm = policy._conditioning_inputs(proc)
            act_pack_gt = policy.packer.pack_actions(
                cfg, states_norm, past_norm, policy._flip(proc[ACTION].float()), targets=True
            )
            act_pack_hold = policy.packer.pack_actions(
                cfg, states_norm, past_norm, policy._flip(proc_hold[ACTION].float()), targets=True
            )

            # Full 14-frame video canvas -> x_video_cond + x_video_gt
            cams_all = torch.stack([views_u8[k] for k in cameras], dim=0)  # (n_cams, 14, 3, H, W)
            full_canvas = packing.materialize_video(
                cams_all, None, device, layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw
            )[None]
            vid_pack_gt = policy.packer.pack_video(cfg, vae, full_canvas, targets=True)

            # Static wrist video counterfactual: repeat t=0 observation frame across the 10 future slots
            n_fut = cams_all.shape[1] - n_img_obs
            cams_hold = torch.cat(
                [cams_all[:, :n_img_obs], cams_all[:, n_img_obs - 1 : n_img_obs].expand(-1, n_fut, -1, -1, -1)],
                dim=1,
            )
            hold_canvas = packing.materialize_video(
                cams_hold, None, device, layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw
            )[None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vid_pack_hold = packing.pack_future_video(cfg, vae, hold_canvas)

            depth_pack = policy._depth_conditioning(proc, [0], device, apply_dropout=False)

            # Recorded 9-frame future wrist video & VAE reconstruction ceiling
            gt_fut_canvas = packing.materialize_video(
                torch.stack([views_u8[k][n_img_obs : n_img_obs + 9] for k in fut_cams], dim=0),
                None,
                device,
                layout=fut_layout,
                canvas_hw=fut_canvas_hw,
            )  # (3, 9, 416, 416) in [-1, 1]
            gt_wrist_seq = gt_fut_canvas.clamp(-1.0, 1.0).add(1.0).mul(0.5).permute(1, 0, 2, 3).float().cpu()
            vae_wrist_seq = decode_future_wrist(vae, vid_pack_gt["x_video"], cfg)[0]

            obs_wrist_canvas = packing.materialize_video(
                torch.stack([views_u8[k][n_img_obs - 1 : n_img_obs] for k in fut_cams], dim=0),
                None,
                device,
                layout=fut_layout,
                canvas_hw=fut_canvas_hw,
            )[:, 0]
            obs_wrist_u8 = ((obs_wrist_canvas.clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
            obs_top_u8 = views_u8["observation.images.top"][n_img_obs - 1].permute(1, 2, 0).cpu().numpy()

            cond_cpu = {
                "x_video_cond": vid_pack_gt["x_video_cond"].cpu(),
                "x_video_cond_ids": vid_pack_gt["x_video_cond_ids"].cpu(),
                "x_video_ids": vid_pack_gt["x_video_ids"].cpu(),
                f"{ak}_cond": act_pack_gt[f"{ak}_cond"].cpu(),
                f"{ak}_cond_ids": act_pack_gt[f"{ak}_cond_ids"].cpu(),
                f"{ak}_ids": act_pack_gt[f"{ak}_ids"].cpu(),
            }
            for dk, dv in depth_pack.items():
                cond_cpu[dk] = dv.cpu()

            packed[entry["id"]] = PackedAnchor(
                meta=entry,
                caption=caption,
                ep_idx=ep_idx,
                frame_idx=fr_idx,
                state_now=state_now,
                gt_chunk=gt_chunk,
                gt_ee=kin.ee_path(gt_chunk),
                start_ee=kin.ee_path(state_now[None])[0],
                cond=cond_cpu,
                x_video_gt=vid_pack_gt["x_video"].float().cpu(),
                x_video_hold=vid_pack_hold["x_video"].float().cpu(),
                x_action_gt=act_pack_gt[ak].float().cpu(),
                x_action_hold=act_pack_hold[ak].float().cpu(),
                obs_top_rgb=obs_top_u8,
                obs_wrist_rgb=obs_wrist_u8,
                gt_wrist_seq=gt_wrist_seq,
                vae_wrist_seq=vae_wrist_seq,
            )
            print(
                f"  [packed] {entry['id']:26s} | {ds_key} idx={idx:5d} | sub='{entry['subtask']}' | "
                f"VAE ceiling PSNR={compute_psnr(vae_wrist_seq[None], gt_wrist_seq[None]).item():.2f} dB"
            )
    return packed


def build_fixed_batch(policy: Flux3Policy, anchor: PackedAnchor, b: int, device: torch.device):
    cfg, m, mdt = policy.config, policy.modality, policy.dtype_
    ak, ck = f"x_{m}", f"x_{m}_cond"

    def exp(t: torch.Tensor, dtype=None) -> torch.Tensor:
        out = t.to(device=device, dtype=dtype if dtype is not None else t.dtype)
        return out.expand(b, *([-1] * (out.ndim - 1))).contiguous()

    fixed = {
        "x_video_ids": exp(anchor.cond["x_video_ids"]),
        f"{ak}_ids": exp(anchor.cond[f"{ak}_ids"]),
        "x_video_cond": exp(anchor.cond["x_video_cond"], mdt),
        "x_video_cond_ids": exp(anchor.cond["x_video_cond_ids"]),
        "x_video_cond_timesteps": torch.zeros(b, anchor.cond["x_video_cond"].shape[1], device=device),
        ck: exp(anchor.cond[ck], mdt),
        f"{ck}_ids": exp(anchor.cond[f"{ck}_ids"]),
        f"{ck}_timesteps": torch.zeros(b, anchor.cond[ck].shape[1], device=device),
        "vector": torch.zeros(b, VEC_DIM, device=device, dtype=mdt),
    }
    if "x_depth_cond" in anchor.cond:
        fixed["x_depth_cond"] = exp(anchor.cond["x_depth_cond"], mdt)
        fixed["x_depth_cond_ids"] = exp(anchor.cond["x_depth_cond_ids"])

    ctx0, ctx_ids0 = policy._context(anchor.caption, device)
    ctx_c = (ctx0.expand(b, -1, -1).contiguous(), ctx_ids0.expand(b, -1, -1).contiguous().to(device))
    guidance = {
        "x_video": cfg.guidance_scale,
        ak: cfg.guidance_scale if cfg.guidance_scale_action is None else cfg.guidance_scale_action,
    }
    if any(g != 1.0 for g in guidance.values()):
        uc0, uc_ids0 = policy._context("", device)
        ctx_uc = (uc0.expand(b, -1, -1).contiguous(), uc_ids0.expand(b, -1, -1).contiguous().to(device))
    else:
        ctx_uc = None
    return fixed, ctx_c, ctx_uc, guidance


def draw_paired_noise_tokens(
    policy: Flux3Policy, anchor_idx: int, n_seeds: int, base_seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic per-seed initial Gaussian tokens (x_video_1, x_action_1) shared across all modes."""
    cfg = policy.config
    n_pred = policy.packer.predicted_latent_frames(cfg)
    v_rows, a_rows = [], []
    for s in range(n_seeds):
        rng = torch.Generator().manual_seed(base_seed + anchor_idx * 1009 + s * 37)
        v_rows.append(torch.randn(1, packing.LATENT_CHANNELS, n_pred, *cfg.future_latent_hw, generator=rng))
        a_rows.append(torch.randn(1, cfg.action_dim, cfg.chunk_size, generator=rng))
    v_noise = torch.cat(v_rows, dim=0).to(device=device, dtype=torch.float32)
    a_noise = torch.cat(a_rows, dim=0).to(device=device, dtype=torch.float32)
    x_vid_1, _ = batched_prc_vid(v_noise, policy.packer.predicted_video_times(cfg, n_seeds))
    x_act_1, _ = batched_prc_audio(a_noise, times_to_ids(policy.packer.action_times(cfg, n_seeds)))
    return x_vid_1.to(device), x_act_1.to(device)


@torch.no_grad()
def run_anchor_modes(
    policy: Flux3Policy,
    anchor: PackedAnchor,
    donor: PackedAnchor,
    anchor_idx: int,
    n_seeds: int,
    base_seed: int,
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    """Run Raw + 5 Vid->Act modes + 5 Act->Vid modes with exact Common Random Numbers."""
    cfg, m, mdt = policy.config, policy.modality, policy.dtype_
    ak = f"x_{m}"
    dit = policy._inference_dit()
    n_steps = int(cfg.num_inference_steps)
    shift_vid = float(cfg.sampler_shift)
    shift_act = float(cfg.sampler_shift if cfg.sampler_shift_action is None else cfg.sampler_shift_action)

    fixed, ctx_c, ctx_uc, guidance = build_fixed_batch(policy, anchor, n_seeds, device)
    eps_v, eps_a = draw_paired_noise_tokens(policy, anchor_idx, n_seeds, base_seed, device)

    def dit_call(model_in: dict[str, torch.Tensor], t_vid: float, t_act: float) -> dict[str, torch.Tensor]:
        timesteps = {
            "x_video_timesteps": torch.full((n_seeds, eps_v.shape[1]), t_vid, device=device),
            f"{ak}_timesteps": torch.full((n_seeds, cfg.chunk_size), t_act, device=device),
        }
        cast_in = {k: v.to(mdt) for k, v in model_in.items()}
        if ctx_uc is None:
            pred = dit(
                **cast_in,
                **fixed,
                **timesteps,
                ctx=ctx_c[0],
                ctx_ids=ctx_c[1],
                timesteps_ctx=torch.zeros(ctx_c[0].shape[:2], device=device),
            )
            return {k: pred[k].float() for k in cast_in}
        pred = sampling.cfg_two_pass(dit, cast_in, fixed, timesteps, ctx_uc, ctx_c, guidance)
        return {k: v.float() for k, v in pred.items()}

    def _tick_float(v) -> float:
        return float(v) / 1000.0 if isinstance(v, torch.Tensor) and not v.is_floating_point() else float(v)

    # 1. Raw Joint Generation (both x_video and x_action evolve freely)
    def predict_raw(samples: dict[str, torch.Tensor], t) -> dict[str, torch.Tensor]:
        return dit_call(samples, _tick_float(t["x_video"]), _tick_float(t[ak]))

    raw_out = sampling.cosmos_unipc_order2(
        {"x_video": eps_v.clone(), ak: eps_a.clone()},
        predict_raw,
        n_steps=n_steps,
        shift={"x_video": shift_vid, ak: shift_act},
    )

    # 2. Synchronized 1/t Conditional Bridge (exact conditional marginal along standard 4-step schedule)
    sched_map = {
        "x_video": sampling.cosmos_unipc_schedule(n_steps, shift_vid)[0],
        ak: sampling.cosmos_unipc_schedule(n_steps, shift_act)[0],
    }

    def run_sync(oracle_key: str, y0_cpu: torch.Tensor) -> dict[str, torch.Tensor]:
        y0 = y0_cpu.to(device=device, dtype=torch.float32).expand(n_seeds, -1, -1).contiguous()
        step_box = [0]

        def predict_sync(samples: dict[str, torch.Tensor], t) -> dict[str, torch.Tensor]:
            out = dit_call(samples, _tick_float(t["x_video"]), _tick_float(t[ak]))
            sig = float(sched_map[oracle_key][step_box[0]].item())
            step_box[0] += 1
            out[oracle_key] = (samples[oracle_key].float() - y0) / sig
            return out

        res = sampling.cosmos_unipc_order2(
            {"x_video": eps_v.clone(), ak: eps_a.clone()},
            predict_sync,
            n_steps=n_steps,
            shift={"x_video": shift_vid, ak: shift_act},
        )
        max_err = float((res[oracle_key] - y0).abs().max().item())
        assert max_err < 1e-4, f"Sync bridge fixed-point mismatch on {oracle_key}: {max_err}"
        return res

    # 3. Oracle-First / Lead Conditioning (oracle held at fixed t_oracle from Step 0 while gen integrates 1 -> 0)
    def run_lead(
        gen_key: str,
        gen_eps: torch.Tensor,
        gen_shift: float,
        oracle_key: str,
        y0_cpu: torch.Tensor,
        oracle_eps: torch.Tensor,
        t_oracle: float,
    ) -> torch.Tensor:
        y0 = y0_cpu.to(device=device, dtype=mdt).expand(n_seeds, -1, -1).contiguous()
        if t_oracle <= 0.0:
            x_oracle = y0
            t_o_used = 0.0
        else:
            tt = torch.tensor(t_oracle, device=device, dtype=mdt)
            x_oracle = (1.0 - tt) * y0 + tt * oracle_eps.to(mdt)
            t_o_used = float(tt.float().item())

        def predict_lead(samples_gen: dict[str, torch.Tensor], tick_gen) -> dict[str, torch.Tensor]:
            t_g = _tick_float(tick_gen)
            t_vid = t_g if gen_key == "x_video" else t_o_used
            t_act = t_g if gen_key == ak else t_o_used
            full_in = {gen_key: samples_gen[gen_key], oracle_key: x_oracle}
            pred = dit_call(full_in, t_vid, t_act)
            return {gen_key: pred[gen_key]}

        out_gen = sampling.cosmos_unipc_order2(
            {gen_key: gen_eps.clone()},
            predict_lead,
            n_steps=n_steps,
            shift=gen_shift,
        )
        return out_gen[gen_key]

    results: dict[str, dict[str, torch.Tensor]] = {
        "raw": {"x_video": raw_out["x_video"].cpu(), "x_action": raw_out[ak].cpu()},
    }

    # --- Direction A: Video -> Action ---
    sync_v2a = run_sync("x_video", anchor.x_video_gt)
    results["vid2act_sync_gt"] = {"x_action": sync_v2a[ak].cpu()}
    results["vid2act_lead_t035"] = {
        "x_action": run_lead(ak, eps_a, shift_act, "x_video", anchor.x_video_gt, eps_v, 0.35).cpu()
    }
    results["vid2act_lead_t015"] = {
        "x_action": run_lead(ak, eps_a, shift_act, "x_video", anchor.x_video_gt, eps_v, 0.15).cpu()
    }
    results["vid2act_lead_t000"] = {
        "x_action": run_lead(ak, eps_a, shift_act, "x_video", anchor.x_video_gt, eps_v, 0.00).cpu()
    }
    results["vid2act_cf_hold"] = {
        "x_action": run_lead(ak, eps_a, shift_act, "x_video", anchor.x_video_hold, eps_v, 0.15).cpu()
    }
    results["vid2act_cf_swap"] = {
        "x_action": run_lead(ak, eps_a, shift_act, "x_video", donor.x_video_gt, eps_v, 0.15).cpu()
    }

    # --- Direction B: Action -> Video ---
    sync_a2v = run_sync(ak, anchor.x_action_gt)
    results["act2vid_sync_gt"] = {"x_video": sync_a2v["x_video"].cpu()}
    results["act2vid_lead_t015"] = {
        "x_video": run_lead("x_video", eps_v, shift_vid, ak, anchor.x_action_gt, eps_a, 0.15).cpu()
    }
    results["act2vid_lead_t000"] = {
        "x_video": run_lead("x_video", eps_v, shift_vid, ak, anchor.x_action_gt, eps_a, 0.00).cpu()
    }
    results["act2vid_cf_hold"] = {
        "x_video": run_lead("x_video", eps_v, shift_vid, ak, anchor.x_action_hold, eps_a, 0.00).cpu()
    }
    results["act2vid_cf_swap"] = {
        "x_video": run_lead("x_video", eps_v, shift_vid, ak, donor.x_action_gt, eps_a, 0.00).cpu()
    }
    return results


def evaluate_action_mode(
    unnorm_chunks: np.ndarray,
    anchor: PackedAnchor,
    cf_donor_ee: np.ndarray,
    kin: RebotKinematics,
) -> dict[str, Any]:
    """Compute joint, gripper, 3D FK end-effector, spread, and counterfactual steering metrics."""
    k = unnorm_chunks.shape[0]
    gt = anchor.gt_chunk[None]  # (1, 60, 7)
    arm_err = np.abs(unnorm_chunks[:, :, :6] - gt[:, :, :6])  # (K, 60, 6)
    grip_err = np.abs(unnorm_chunks[:, :, 6] - gt[:, :, 6])  # (K, 60)

    ee_paths = np.stack([kin.ee_path(unnorm_chunks[i].astype(np.float64)) for i in range(k)], axis=0)  # (K, 60, 3)
    ee_err_mm = np.linalg.norm(ee_paths - anchor.gt_ee[None], axis=-1) * 1000.0  # (K, 60)
    ee_to_cf_end_mm = np.linalg.norm(ee_paths[:, -1] - cf_donor_ee[-1][None], axis=-1) * 1000.0  # (K,)
    disp_mm = np.linalg.norm(ee_paths[:, -1] - anchor.start_ee[None], axis=-1) * 1000.0  # (K,)
    spread_path_mm, spread_end_mm = pairwise_spread_3d_mm(ee_paths)

    # 3D cosine alignment of 2s net displacement vector with GT vs Donor displacement
    gt_vec = anchor.gt_ee[-1] - anchor.start_ee
    cf_vec = cf_donor_ee[-1] - anchor.start_ee
    pred_vecs = ee_paths[:, -1] - anchor.start_ee[None]
    pred_norms = np.linalg.norm(pred_vecs, axis=-1).clip(1e-6)
    cos_gt = (pred_vecs @ gt_vec) / (pred_norms * max(float(np.linalg.norm(gt_vec)), 1e-6))
    cos_cf = (pred_vecs @ cf_vec) / (pred_norms * max(float(np.linalg.norm(cf_vec)), 1e-6))

    return {
        "arm_l1_deg": float(arm_err.mean()),
        "arm_l1_early_deg": float(arm_err[:, :20].mean()),
        "arm_l1_late_deg": float(arm_err[:, 20:].mean()),
        "grip_l1_deg": float(grip_err.mean()),
        "ee_mean_mm": float(ee_err_mm.mean()),
        "ee_end_mm": float(ee_err_mm[:, -1].mean()),
        "ee_best_end_mm": float(ee_err_mm[:, -1].min()),
        "ee_to_cf_end_mm": float(ee_to_cf_end_mm.mean()),
        "disp_2s_mm": float(disp_mm.mean()),
        "spread_path_mm": spread_path_mm,
        "spread_end_mm": spread_end_mm,
        "dir_cos_gt": float(cos_gt.mean()),
        "dir_cos_cf": float(cos_cf.mean()),
        "per_seed_ee_end_mm": [round(float(x), 2) for x in ee_err_mm[:, -1]],
        "_ee_paths": ee_paths,
        "_chunks": unnorm_chunks,
    }


def evaluate_video_mode(
    x_video_pred: torch.Tensor,
    decoded_seq: torch.Tensor,
    anchor: PackedAnchor,
    donor: PackedAnchor,
    config,
) -> dict[str, Any]:
    """Compute per-latent-frame MSE, temporal latent change cosine, late-frame RGB PSNR/SSIM, and motion."""
    k = x_video_pred.shape[0]
    h, w = config.future_latent_hw
    hw = h * w
    pred_f = x_video_pred.float().reshape(k, -1, hw, x_video_pred.shape[-1])  # (K, 3, 169, 96)
    gt_f = anchor.x_video_gt.float().reshape(1, -1, hw, x_video_pred.shape[-1])
    cf_f = donor.x_video_gt.float().reshape(1, -1, hw, x_video_pred.shape[-1])

    lat_sq = (pred_f - gt_f).square().mean(dim=(-2, -1))  # (K, 3)
    lat_mse_all = float(lat_sq.mean().item())
    lat_mse_f0 = float(lat_sq[:, 0].mean().item())
    lat_mse_f1 = float(lat_sq[:, 1].mean().item())
    lat_mse_f2 = float(lat_sq[:, 2].mean().item())

    # Latent change direction from latent 0 (+0.03s) -> latent 2 (+1.63s)
    d_pred = (pred_f[:, 2] - pred_f[:, 0]).flatten(1)  # (K, 169*96)
    d_gt = (gt_f[:, 2] - gt_f[:, 0]).flatten(1)
    d_cf = (cf_f[:, 2] - cf_f[:, 0]).flatten(1)
    lat_change_cos_gt = float(F.cosine_similarity(d_pred, d_gt.expand_as(d_pred), dim=-1).mean().item())
    lat_change_cos_cf = float(F.cosine_similarity(d_pred, d_cf.expand_as(d_pred), dim=-1).mean().item())
    lat_change_norm = float(d_pred.norm(dim=-1).mean().item() / math.sqrt(d_pred.shape[1]))

    # Pairwise latent spread across seeds on final latent frame (f2)
    if k >= 2:
        ii, jj = np.triu_indices(k, 1)
        f2_flat = pred_f[:, 2].flatten(1)
        lat_spread_f2 = float((f2_flat[ii] - f2_flat[jj]).square().mean(dim=-1).sqrt().mean().item())
    else:
        lat_spread_f2 = 0.0

    # Decoded RGB metrics (all 9 frames vs late frames [5:9] = +1.03s..+1.63s)
    gt_seq_b = anchor.gt_wrist_seq[None].expand(k, -1, -1, -1, -1)
    vae_seq_b = anchor.vae_wrist_seq[None].expand(k, -1, -1, -1, -1)
    psnr_gt_all = compute_psnr(decoded_seq, gt_seq_b)
    psnr_gt_late = compute_psnr(decoded_seq[:, 5:], gt_seq_b[:, 5:])
    psnr_vae_late = compute_psnr(decoded_seq[:, 5:], vae_seq_b[:, 5:])
    ssim_gt_late = compute_ssim_batch(decoded_seq[:, 5:], gt_seq_b[:, 5:])

    obs0_t = torch.from_numpy(anchor.obs_wrist_rgb).float().div(255.0).permute(2, 0, 1)  # (3, H, W)
    vid_motion_l1 = float((decoded_seq[:, -1] - obs0_t[None]).abs().mean().item())
    gt_motion_l1 = float((anchor.gt_wrist_seq[-1] - obs0_t).abs().mean().item())

    return {
        "lat_mse_all": lat_mse_all,
        "lat_mse_f0": lat_mse_f0,
        "lat_mse_f1": lat_mse_f1,
        "lat_mse_f2": lat_mse_f2,
        "lat_change_cos_gt": lat_change_cos_gt,
        "lat_change_cos_cf": lat_change_cos_cf,
        "lat_change_rms": lat_change_norm,
        "lat_spread_f2": lat_spread_f2,
        "psnr_gt_all_db": float(psnr_gt_all.mean().item()),
        "psnr_gt_late_db": float(psnr_gt_late.mean().item()),
        "psnr_vae_late_db": float(psnr_vae_late.mean().item()),
        "ssim_gt_late": float(ssim_gt_late.mean().item()),
        "vid_motion_l1": vid_motion_l1,
        "gt_motion_l1": gt_motion_l1,
        "per_seed_psnr_late_db": [round(float(x), 3) for x in psnr_gt_late.tolist()],
        "_seed0_seq": decoded_seq[0],  # (9, 3, H, W) CPU
        "_mean_seq": decoded_seq.mean(dim=0),
    }


def render_anchor_gallery(anchors: list[PackedAnchor], out_path: Path) -> None:
    """Visual overview sheet of all 20 curated out-of-training anchors."""
    tw, th = 156, 117
    cols = 5  # [top t=0, wrist t=0, wrist +0.63s, wrist +1.23s, wrist +1.63s]
    rows = len(anchors)
    hdr_h = 22
    canvas = Image.new("RGB", (cols * tw, rows * (th + hdr_h)), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for r, a in enumerate(anchors):
        y0 = r * (th + hdr_h)
        gt_disp = float(np.linalg.norm(a.gt_ee[-1] - a.start_ee) * 1000.0)
        grip_d = float(a.gt_chunk[-1, 6] - a.state_now[6])
        title = (
            f"[{r + 1:02d}] {a.meta['id']} ({a.meta['dataset']} idx={a.meta['index']}) | "
            f"regime={a.meta['regime']} | sub='{a.meta['subtask']}' | 2s_disp={gt_disp:.0f}mm Δgrip={grip_d:+.0f}"
        )
        col_txt = (255, 220, 120) if a.meta["dataset"] == "inf_20261205" else (150, 235, 175)
        draw.text((6, y0 + 4), title, fill=col_txt, font=FONT_SM)
        seq_u8 = (a.gt_wrist_seq.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
        panels = [
            ("TOP t=0", a.obs_top_rgb),
            ("WRIST t=0", a.obs_wrist_rgb),
            ("GT +0.63s", seq_u8[3]),
            ("GT +1.23s", seq_u8[6]),
            ("GT +1.63s", seq_u8[8]),
        ]
        for c, (lab, arr) in enumerate(panels):
            im = Image.fromarray(arr).resize((tw, th), Image.BILINEAR)
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 74, 15), fill=(0, 0, 0))
            d.text((3, 1), lab, fill=(255, 255, 255), font=FONT_SM)
            canvas.paste(im, (c * tw, y0 + hdr_h))
    canvas.save(out_path, quality=90)


def render_act_to_vid_filmstrips(
    showcase_ids: list[str],
    packed: dict[str, PackedAnchor],
    eval_store: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """High-res wrist filmstrips comparing Recorded GT, VAE Ceiling, Raw, GT Act->Vid, and Counterfactuals."""
    tile = 148
    frame_idxs = [0, 2, 4, 6, 8]
    time_labels = ["+0.03s", "+0.43s", "+0.83s", "+1.23s", "+1.63s"]
    mode_rows = [
        ("gt", "Recorded GT Wrist"),
        ("vae", "VAE Ceiling (GT Enc->Dec)"),
        ("raw", "Raw Joint (seed 0)"),
        ("act2vid_sync_gt", "Sync Bridge GT Act->Vid"),
        ("act2vid_lead_t000", "Lead (t=0) GT Act->Vid"),
        ("act2vid_cf_hold", "CF Hold Action (Δa = 0)"),
        ("act2vid_cf_swap", "CF Opposite Action->Vid"),
    ]
    label_w = 210
    block_h = 28 + len(mode_rows) * tile + 12
    total_w = label_w + (1 + len(frame_idxs)) * tile
    total_h = len(showcase_ids) * block_h
    sheet = Image.new("RGB", (total_w, total_h), (16, 19, 24))
    draw = ImageDraw.Draw(sheet)

    for b_idx, aid in enumerate(showcase_ids):
        a = packed[aid]
        ev = eval_store[aid]
        by = b_idx * block_h
        hdr = (
            f"{aid}  |  subtask: '{a.meta['subtask']}'  |  regime: {a.meta['regime']}  "
            f"(CF donor: {a.meta['cf_donor_id']} -> '{packed[a.meta['cf_donor_id']].meta['subtask']}')"
        )
        draw.text((8, by + 6), hdr, fill=(255, 230, 140), font=FONT_MD)

        for r_idx, (mkey, mlabel) in enumerate(mode_rows):
            ry = by + 28 + r_idx * tile
            if mkey == "gt":
                seq = a.gt_wrist_seq
                sub_metric = "Reference"
            elif mkey == "vae":
                seq = a.vae_wrist_seq
                p_db = compute_psnr(a.vae_wrist_seq[None, 5:], a.gt_wrist_seq[None, 5:]).item()
                sub_metric = f"late PSNR {p_db:.1f} dB"
            else:
                v_ev = ev["video"][mkey]
                seq = v_ev["_seed0_seq"]
                sub_metric = (
                    f"late {v_ev['psnr_gt_late_db']:.1f}dB | f2_mse {v_ev['lat_mse_f2']:.3f}\n"
                    f"cosΔ={v_ev['lat_change_cos_gt']:+.2f} | mot={v_ev['vid_motion_l1']:.3f}"
                )

            draw.text((8, ry + 36), mlabel, fill=(235, 240, 248), font=FONT_SM)
            for li, line in enumerate(sub_metric.split("\n")):
                draw.text((8, ry + 54 + 15 * li), line, fill=(165, 185, 210), font=FONT_SM)

            # Column 0: Conditioning wrist t=0
            im0 = Image.fromarray(a.obs_wrist_rgb).resize((tile, tile), Image.BILINEAR)
            if r_idx == 0:
                d0 = ImageDraw.Draw(im0)
                d0.rectangle((0, 0, 82, 16), fill=(0, 0, 0))
                d0.text((3, 1), "Cond t=0.00s", fill=(255, 255, 255), font=FONT_SM)
            sheet.paste(im0, (label_w, ry))

            seq_u8 = (seq.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
            for c_idx, fi in enumerate(frame_idxs):
                im = Image.fromarray(seq_u8[fi]).resize((tile, tile), Image.BILINEAR)
                if r_idx == 0:
                    di = ImageDraw.Draw(im)
                    di.rectangle((0, 0, 56, 16), fill=(0, 0, 0))
                    di.text((3, 1), time_labels[c_idx], fill=(255, 255, 255), font=FONT_SM)
                sheet.paste(im, (label_w + (c_idx + 1) * tile, ry))

    sheet.save(out_path, quality=92)


def render_vid_to_act_trajectories(
    showcase_ids: list[str],
    packed: dict[str, PackedAnchor],
    eval_store: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot XY & XZ 3D end-effector trajectories + gripper trace across Raw, GT Vid->Act, and Counterfactuals."""
    n = len(showcase_ids)
    fig, axes = plt.subplots(n, 3, figsize=(15.5, 3.6 * n), dpi=140)
    if n == 1:
        axes = axes[None, :]

    styles = [
        ("raw", "Raw Joint (8 seeds)", "#64748b", 1.1, 0.45),
        ("vid2act_sync_gt", "Sync GT Vid→Act", "#f59e0b", 1.5, 0.70),
        ("vid2act_lead_t015", "Lead GT Vid→Act (t=0.15)", "#10b981", 1.8, 0.85),
        ("vid2act_cf_hold", "CF Static Vid→Act", "#ef4444", 1.4, 0.65),
        ("vid2act_cf_swap", "CF Donor Vid→Act", "#8b5cf6", 1.4, 0.65),
    ]
    t_s = np.arange(60) / 30.0

    for row, aid in enumerate(showcase_ids):
        a = packed[aid]
        ev = eval_store[aid]
        ax_xy, ax_z, ax_g = axes[row]
        gt_ee_mm = a.gt_ee * 1000.0
        cf_ee_mm = ev["cf_donor_ee"] * 1000.0
        s_mm = a.start_ee * 1000.0

        for mkey, mlab, col, lw, alpha in styles:
            paths_mm = ev["action"][mkey]["_ee_paths"] * 1000.0  # (K, 60, 3)
            chunks = ev["action"][mkey]["_chunks"]  # (K, 60, 7)
            for k_i in range(paths_mm.shape[0]):
                lbl = mlab if (row == 0 and k_i == 0) else None
                ax_xy.plot(paths_mm[k_i, :, 0], paths_mm[k_i, :, 1], color=col, lw=lw * 0.7, alpha=alpha * 0.55)
                ax_xy.scatter(paths_mm[k_i, -1, 0], paths_mm[k_i, -1, 1], color=col, s=16, alpha=alpha, label=lbl)
                ax_z.plot(t_s, paths_mm[k_i, :, 2], color=col, lw=lw * 0.75, alpha=alpha * 0.55)
                ax_g.plot(t_s, chunks[k_i, :, 6], color=col, lw=lw * 0.75, alpha=alpha * 0.55)

        ax_xy.plot(gt_ee_mm[:, 0], gt_ee_mm[:, 1], color="#111827", lw=2.8, label="GT Trajectory" if row == 0 else None)
        ax_xy.scatter(gt_ee_mm[-1, 0], gt_ee_mm[-1, 1], color="#111827", marker="*", s=130, zorder=10, label="GT End" if row == 0 else None)
        ax_xy.scatter(s_mm[0], s_mm[1], color="#0ea5e9", marker="o", s=55, zorder=10, label="Start (t=0)" if row == 0 else None)
        ax_xy.plot(cf_ee_mm[:, 0], cf_ee_mm[:, 1], color="#8b5cf6", lw=1.8, ls="--", label="CF Donor Path" if row == 0 else None)

        ax_z.plot(t_s, gt_ee_mm[:, 2], color="#111827", lw=2.6)
        ax_z.plot(t_s, cf_ee_mm[:, 2], color="#8b5cf6", lw=1.6, ls="--")
        ax_g.plot(t_s, a.gt_chunk[:, 6], color="#111827", lw=2.6)

        r_err = ev["action"]["raw"]["ee_end_mm"]
        l_err = ev["action"]["vid2act_lead_t015"]["ee_end_mm"]
        s_err = ev["action"]["vid2act_sync_gt"]["ee_end_mm"]
        ax_xy.set_title(
            f"{aid} ({a.meta['regime']})\nEnd err: Raw {r_err:.1f}mm → Sync {s_err:.1f}mm → Lead {l_err:.1f}mm",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_xy.set_xlabel("X (mm)")
        ax_xy.set_ylabel("Y (mm)")
        ax_xy.grid(True, alpha=0.25)
        ax_xy.set_aspect("equal", adjustable="datalim")

        ax_z.set_title(f"Height Z(t) — '{a.meta['subtask']}'", fontsize=9.5)
        ax_z.set_xlabel("Time (s)")
        ax_z.set_ylabel("Z height (mm)")
        ax_z.grid(True, alpha=0.25)

        ax_g.set_title("Gripper Command (deg)", fontsize=9.5)
        ax_g.set_xlabel("Time (s)")
        ax_g.set_ylabel("Gripper (deg)")
        ax_g.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path)
    plt.close(fig)


def render_quantitative_dashboard(agg: dict[str, Any], per_anchor: list[dict[str, Any]], out_path: Path) -> None:
    """4-panel quantitative summary across all 20 out-of-training anchors."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8), dpi=150)

    # Panel 1: Vid -> Act 3D EE terminal error & multi-seed spread
    ax = axes[0, 0]
    a_modes = [
        ("raw", "Raw\nJoint"),
        ("vid2act_sync_gt", "Sync GT\nBridge"),
        ("vid2act_lead_t035", "Lead GT\n(t=0.35)"),
        ("vid2act_lead_t015", "Lead GT\n(t=0.15)"),
        ("vid2act_lead_t000", "Lead GT\n(t=0.00)"),
        ("vid2act_cf_hold", "CF Hold\n(Static)"),
        ("vid2act_cf_swap", "CF Swap\n(Donor)"),
    ]
    x = np.arange(len(a_modes))
    end_vals = [agg["action"][k]["ee_end_mm"] for k, _ in a_modes]
    mean_vals = [agg["action"][k]["ee_mean_mm"] for k, _ in a_modes]
    spread_vals = [agg["action"][k]["spread_end_mm"] for k, _ in a_modes]
    w = 0.27
    ax.bar(x - w, end_vals, width=w, label="Terminal 3D Err @2s (mm)", color="#2563eb")
    ax.bar(x, mean_vals, width=w, label="Path-Mean 3D Err (mm)", color="#60a5fa")
    ax.bar(x + w, spread_vals, width=w, label="8-Seed Terminal Spread (mm)", color="#94a3b8")
    for xi, v in enumerate(end_vals):
        ax.text(xi - w, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x, [lbl for _, lbl in a_modes], fontsize=8.5)
    ax.set_ylabel("Millimetres (mm)")
    ax.set_title("A. Future Video → Actions (20 Out-of-Training Anchors × 8 Seeds)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 2: Per-anchor scatter Raw vs Lead GT Vid->Act (colored by regime)
    ax = axes[0, 1]
    reg_colors = {
        "teleop_recovery": ("#ef4444", "Teleop Recovery (Policy Failed)"),
        "approach_ambiguous": ("#f59e0b", "Ambiguous / Blind Approach"),
        "precision_grasp": ("#10b981", "Precision Grasp / Release"),
        "transport_place": ("#3b82f6", "Container Transport"),
    }
    lim = 0.0
    for reg, (col, rlab) in reg_colors.items():
        pts = [p for p in per_anchor if p["regime"] == reg]
        rx = [p["action"]["raw"]["ee_end_mm"] for p in pts]
        ly = [p["action"]["vid2act_lead_t015"]["ee_end_mm"] for p in pts]
        if rx:
            lim = max(lim, max(rx), max(ly))
            ax.scatter(rx, ly, c=col, s=58, alpha=0.9, edgecolors="#111827", linewidth=0.7, label=rlab)
    lim = lim * 1.1 + 5.0
    ax.plot([0, lim], [0, lim], "k--", lw=1.1, alpha=0.5, label="Parity (y = x)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Raw Joint Generation — Terminal 3D Error (mm)")
    ax.set_ylabel("GT Video → Action (Lead t=0.15) — Terminal 3D Error (mm)")
    ax.set_title("B. Per-Anchor Terminal Error: Points Below Diagonal = GT Video Wins", fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Panel 3: Act -> Vid Latent MSE (f2 @ +1.63s) & Late RGB PSNR vs VAE Ceiling
    ax = axes[1, 0]
    v_modes = [
        ("raw", "Raw\nJoint"),
        ("act2vid_sync_gt", "Sync GT\nBridge"),
        ("act2vid_lead_t015", "Lead GT\n(t=0.15)"),
        ("act2vid_lead_t000", "Lead GT\n(t=0.00)"),
        ("act2vid_cf_hold", "CF Hold\n(Δa = 0)"),
        ("act2vid_cf_swap", "CF Swap\n(Donor)"),
    ]
    xv = np.arange(len(v_modes))
    f2_mse = [agg["video"][k]["lat_mse_f2"] for k, _ in v_modes]
    psnr_late = [agg["video"][k]["psnr_vae_late_db"] for k, _ in v_modes]
    ax2 = ax.twinx()
    b1 = ax.bar(xv - 0.18, f2_mse, width=0.34, color="#dc2626", alpha=0.85, label="Latent MSE @ +1.63s (↓ better)")
    b2 = ax2.bar(xv + 0.18, psnr_late, width=0.34, color="#059669", alpha=0.85, label="Late RGB PSNR vs VAE (dB, ↑ better)")
    for xi, v in enumerate(f2_mse):
        ax.text(xi - 0.18, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for xi, v in enumerate(psnr_late):
        ax2.text(xi + 0.18, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xv, [lbl for _, lbl in v_modes], fontsize=8.5)
    ax.set_ylabel("Latent MSE @ f2 (+1.63s)", color="#991b1b")
    ax2.set_ylabel("Late Wrist PSNR vs VAE Ceiling (dB)", color="#065f46")
    ax2.set_ylim(max(12.0, min(psnr_late) - 3.0), max(psnr_late) + 2.5)
    ax.set_title("C. Future Actions → Wrist Video (Latent & Decoded RGB Fidelity)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    # Panel 4: Causal Steering Proof (Motion Braking under CF Hold & Directional Cosine)
    ax = axes[1, 1]
    cats = [
        "Vid→Act:\n2s Arm Disp (% of GT)",
        "Act→Vid:\nPixel Motion (% of GT)",
        "Vid→Act:\n3D Dir Cosine w/ GT (×100)",
        "Act→Vid:\nLatent ΔCos w/ GT (×100)",
    ]
    xc = np.arange(len(cats))
    gt_disp_ref = agg["gt_disp_2s_mm"]
    gt_mot_ref = agg["video"]["raw"]["gt_motion_l1"]

    raw_bar = [
        100.0 * agg["action"]["raw"]["disp_2s_mm"] / gt_disp_ref,
        100.0 * agg["video"]["raw"]["vid_motion_l1"] / gt_mot_ref,
        100.0 * agg["action"]["raw"]["dir_cos_gt"],
        100.0 * agg["video"]["raw"]["lat_change_cos_gt"],
    ]
    gt_bar = [
        100.0 * agg["action"]["vid2act_lead_t015"]["disp_2s_mm"] / gt_disp_ref,
        100.0 * agg["video"]["act2vid_lead_t000"]["vid_motion_l1"] / gt_mot_ref,
        100.0 * agg["action"]["vid2act_lead_t015"]["dir_cos_gt"],
        100.0 * agg["video"]["act2vid_lead_t000"]["lat_change_cos_gt"],
    ]
    hold_bar = [
        100.0 * agg["action"]["vid2act_cf_hold"]["disp_2s_mm"] / gt_disp_ref,
        100.0 * agg["video"]["act2vid_cf_hold"]["vid_motion_l1"] / gt_mot_ref,
        100.0 * agg["action"]["vid2act_cf_hold"]["dir_cos_gt"],
        100.0 * agg["video"]["act2vid_cf_hold"]["lat_change_cos_gt"],
    ]
    swap_bar = [
        100.0 * agg["action"]["vid2act_cf_swap"]["disp_2s_mm"] / gt_disp_ref,
        100.0 * agg["video"]["act2vid_cf_swap"]["vid_motion_l1"] / gt_mot_ref,
        100.0 * agg["action"]["vid2act_cf_swap"]["dir_cos_gt"],
        100.0 * agg["video"]["act2vid_cf_swap"]["lat_change_cos_gt"],
    ]
    wb = 0.20
    ax.bar(xc - 1.5 * wb, raw_bar, width=wb, label="Raw Joint", color="#64748b")
    ax.bar(xc - 0.5 * wb, gt_bar, width=wb, label="Lead GT Oracle", color="#10b981")
    ax.bar(xc + 0.5 * wb, hold_bar, width=wb, label="CF Hold (Static/Zero)", color="#ef4444")
    ax.bar(xc + 1.5 * wb, swap_bar, width=wb, label="CF Swap (Opposite)", color="#8b5cf6")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(xc, cats, fontsize=8.3)
    ax.set_ylabel("Percentage / Scaled Cosine (×100)")
    ax.set_title("D. Causal Cross-Modal Steering vs. Counterfactual Controls", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    args = _parse_args()
    device = torch.device("cuda")
    ckpt_path = args.checkpoint.expanduser().resolve()
    run_tag = f"{ckpt_path.parents[2].name}_{ckpt_path.parent.name}"
    out_dir = args.out or (Path("outputs/analysis/video_action_coupling") / run_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print(f"[init] Loading FLUX 3 policy from {ckpt_path}...")
    policy = Flux3Policy.from_pretrained(ckpt_path).to(device).eval()
    pre, post = make_flux3_pre_post_processors_from_pretrained(policy.config, str(ckpt_path))
    kin = RebotKinematics()

    manifest = json.loads(args.anchors.read_text())
    packed = pack_all_anchors(manifest, policy, pre, post, kin, device)
    ordered_ids = [e["id"] for e in manifest["anchors"]]
    ordered_anchors = [packed[aid] for aid in ordered_ids]

    render_anchor_gallery(ordered_anchors, out_dir / "overview_anchors.jpg")
    print(f"[gallery] Wrote {out_dir / 'overview_anchors.jpg'}")

    action_mode_keys = [
        "raw",
        "vid2act_sync_gt",
        "vid2act_lead_t035",
        "vid2act_lead_t015",
        "vid2act_lead_t000",
        "vid2act_cf_hold",
        "vid2act_cf_swap",
    ]
    video_mode_keys = [
        "raw",
        "act2vid_sync_gt",
        "act2vid_lead_t015",
        "act2vid_lead_t000",
        "act2vid_cf_hold",
        "act2vid_cf_swap",
    ]

    eval_store: dict[str, dict[str, Any]] = {}
    per_anchor_json: list[dict[str, Any]] = []

    for idx, aid in enumerate(ordered_ids):
        a = packed[aid]
        donor = packed[a.meta["cf_donor_id"]]
        t0 = time.perf_counter()
        raw_modes = run_anchor_modes(policy, a, donor, idx, args.n_seeds, args.base_seed, device)

        # Donor action trajectory applied relative to THIS anchor's state_now
        cf_donor_chunk = unnormalize_on_anchor(post, policy, donor.x_action_gt, a.state_now)[0]
        cf_donor_ee = kin.ee_path(cf_donor_chunk.astype(np.float64))

        act_evals: dict[str, Any] = {}
        for mk in action_mode_keys:
            unnorm = unnormalize_on_anchor(post, policy, raw_modes[mk]["x_action"], a.state_now)
            act_evals[mk] = evaluate_action_mode(unnorm, a, cf_donor_ee, kin)

        vid_evals: dict[str, Any] = {}
        for mk in video_mode_keys:
            dec_seq = decode_future_wrist(policy.frozen.video_vae, raw_modes[mk]["x_video"], policy.config)
            vid_evals[mk] = evaluate_video_mode(raw_modes[mk]["x_video"], dec_seq, a, donor, policy.config)

        eval_store[aid] = {"action": act_evals, "video": vid_evals, "cf_donor_ee": cf_donor_ee}
        vae_late_psnr = float(compute_psnr(a.vae_wrist_seq[None, 5:], a.gt_wrist_seq[None, 5:]).item())

        row_json = {
            "id": aid,
            "dataset": a.meta["dataset"],
            "index": int(a.meta["index"]),
            "object": a.meta["object"],
            "regime": a.meta["regime"],
            "subtask": a.meta["subtask"],
            "cf_donor_id": a.meta["cf_donor_id"],
            "notes": a.meta["notes"],
            "gt_disp_2s_mm": round(float(np.linalg.norm(a.gt_ee[-1] - a.start_ee) * 1000.0), 2),
            "vae_ceiling_late_psnr_db": round(vae_late_psnr, 3),
            "action": {mk: strip_private(act_evals[mk]) for mk in action_mode_keys},
            "video": {mk: strip_private(vid_evals[mk]) for mk in video_mode_keys},
        }
        per_anchor_json.append(row_json)

        dt = time.perf_counter() - t0
        print(
            f"[{idx + 1:02d}/{len(ordered_ids)}] {aid:26s} ({dt:4.1f}s) | "
            f"Vid->Act EndErr: raw={act_evals['raw']['ee_end_mm']:5.1f}mm "
            f"sync={act_evals['vid2act_sync_gt']['ee_end_mm']:5.1f}mm "
            f"lead15={act_evals['vid2act_lead_t015']['ee_end_mm']:5.1f}mm "
            f"lead00={act_evals['vid2act_lead_t000']['ee_end_mm']:5.1f}mm | "
            f"Act->Vid LatePSNR: raw={vid_evals['raw']['psnr_gt_late_db']:5.2f} "
            f"sync={vid_evals['act2vid_sync_gt']['psnr_gt_late_db']:5.2f} "
            f"lead00={vid_evals['act2vid_lead_t000']['psnr_gt_late_db']:5.2f}dB"
        )

    # Aggregate means across all 20 anchors & by regime / dataset
    def mean_dict(rows: list[dict[str, Any]], section: str, keys: list[str]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for mk in keys:
            scalar_keys = [
                k for k, v in rows[0][section][mk].items() if isinstance(v, int | float)
            ]
            out[mk] = {sk: float(np.mean([r[section][mk][sk] for r in rows])) for sk in scalar_keys}
        return out

    agg_all = {
        "n_anchors": len(per_anchor_json),
        "n_seeds": args.n_seeds,
        "gt_disp_2s_mm": float(np.mean([r["gt_disp_2s_mm"] for r in per_anchor_json])),
        "vae_ceiling_late_psnr_db": float(np.mean([r["vae_ceiling_late_psnr_db"] for r in per_anchor_json])),
        "action": mean_dict(per_anchor_json, "action", action_mode_keys),
        "video": mean_dict(per_anchor_json, "video", video_mode_keys),
        "by_regime": {},
        "by_dataset": {},
    }
    for reg in ("teleop_recovery", "approach_ambiguous", "precision_grasp", "transport_place"):
        sub_rows = [r for r in per_anchor_json if r["regime"] == reg]
        if sub_rows:
            agg_all["by_regime"][reg] = {
                "n": len(sub_rows),
                "action": mean_dict(sub_rows, "action", action_mode_keys),
                "video": mean_dict(sub_rows, "video", video_mode_keys),
            }
    for dsk in ("inf_20261205", "val_20261203"):
        sub_rows = [r for r in per_anchor_json if r["dataset"] == dsk]
        if sub_rows:
            agg_all["by_dataset"][dsk] = {
                "n": len(sub_rows),
                "action": mean_dict(sub_rows, "action", action_mode_keys),
                "video": mean_dict(sub_rows, "video", video_mode_keys),
            }

    # Win-rate & paired Wilcoxon / sign statistics
    v2a_wins_lead15 = sum(
        r["action"]["vid2act_lead_t015"]["ee_end_mm"] < r["action"]["raw"]["ee_end_mm"] for r in per_anchor_json
    )
    v2a_wins_sync = sum(
        r["action"]["vid2act_sync_gt"]["ee_end_mm"] < r["action"]["raw"]["ee_end_mm"] for r in per_anchor_json
    )
    a2v_wins_lead00_mse = sum(
        r["video"]["act2vid_lead_t000"]["lat_mse_f2"] < r["video"]["raw"]["lat_mse_f2"] for r in per_anchor_json
    )
    a2v_wins_lead00_psnr = sum(
        r["video"]["act2vid_lead_t000"]["psnr_gt_late_db"] > r["video"]["raw"]["psnr_gt_late_db"]
        for r in per_anchor_json
    )
    agg_all["win_counts"] = {
        "vid2act_lead_t015_beats_raw_ee_end": f"{v2a_wins_lead15}/{len(per_anchor_json)}",
        "vid2act_sync_gt_beats_raw_ee_end": f"{v2a_wins_sync}/{len(per_anchor_json)}",
        "act2vid_lead_t000_beats_raw_f2_mse": f"{a2v_wins_lead00_mse}/{len(per_anchor_json)}",
        "act2vid_lead_t000_beats_raw_late_psnr": f"{a2v_wins_lead00_psnr}/{len(per_anchor_json)}",
    }

    # Render figures on 6 diverse showcase anchors across both datasets & all 4 regimes
    showcase = [
        "inf_die_interv_recovery",
        "inf_screw_approach_blind",
        "val_nut_many_far",
        "inf_die_move_cup",
        "inf_plug_interv_recovery",
        "val_die_blind_approach",
    ]
    render_vid_to_act_trajectories(showcase, packed, eval_store, out_dir / "vid_to_act_trajectories.png")
    render_act_to_vid_filmstrips(showcase[:5], packed, eval_store, out_dir / "act_to_vid_strips.jpg")
    render_quantitative_dashboard(agg_all, per_anchor_json, out_dir / "quantitative_dashboard.png")

    summary_payload = {
        "checkpoint": str(ckpt_path),
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "aggregate": agg_all,
        "anchors": per_anchor_json,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2))
    print(f"\n[done] Saved full metrics and figures to {out_dir} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
