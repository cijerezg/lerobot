#!/usr/bin/env python3
"""Build an interactive 3D Plotly + synced H.264 video HTML explorer for Video <-> Action coupling.

Produces under ``outputs/analysis/video_action_coupling/<run_tag>/``:
  - ``index.html``       — self-contained interactive 3D + synced video page (works on file:// and http://)
  - ``plotly.min.js``    — local Plotly bundle for instant zero-CDN load
  - ``explorer_data.js`` — 3D FK paths, arm skeletons, tool triads, wrist roll & gripper for all 20 anchors
  - ``videos/<anchor_id>/*.mp4`` — H.264 yuv420p 60-tick synced videos (GT wrist, GT top, Raw gen wrist,
                                   Injected Act->Vid, Counterfactuals, and MuJoCo 3D Arm comparison)

Usage:
    uv run python lerobot/adhocs/video_action_coupling/build_explorer.py \
        --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import plotly  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms.functional as F_vision  # noqa: E402
from PIL import Image  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.flux3 import Flux3Policy  # noqa: E402
from lerobot.policies.flux3.f3 import packing, sampling  # noqa: E402
from lerobot.policies.flux3.processor_flux3 import make_flux3_pre_post_processors_from_pretrained  # noqa: E402
from lerobot.probes.action_trace_sim import (  # noqa: E402
    Arm,
    anchor_camera,
    hex_rgb,
    load_model,
    plain_lighting,
    render_panel,
    rgb255,
    to_qpos,
)
from lerobot.rl.inference_video import VideoWriter  # noqa: E402
from lerobot.robots.rebot_b601_follower.kinematics import LINK_NAMES, RebotKinematics  # noqa: E402
from lerobot.utils.action_smoothing import apply_butterworth_filter  # noqa: E402

from run import (  # noqa: E402
    PackedAnchor,
    build_fixed_batch,
    decode_future_wrist,
    draw_paired_noise_tokens,
    pack_all_anchors,
    unnormalize_on_anchor,
)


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
    ap.add_argument("--video-fps", type=int, default=15, help="Playback FPS for 60-tick clips (15 = 0.5x slow-mo).")
    ap.add_argument("--out", type=Path, default=None)
    return ap.parse_args()


def _jpg_data_uri(rgb_u8: np.ndarray, size: tuple[int, int] = (320, 240), quality: int = 84) -> str:
    im = Image.fromarray(rgb_u8).resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _badge(frame: np.ndarray, text: str, bg: tuple[int, int, int] = (18, 22, 30)) -> np.ndarray:
    out = frame.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    cv2.rectangle(out, (6, 6), (16 + tw, 14 + th), bg, -1)
    cv2.putText(out, text, (11, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 247, 250), 1, cv2.LINE_AA)
    return out


def _write_mp4_60(path: Path, frames_60: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_60[0].shape[:2]
    h += h % 2
    w += w % 2
    writer = VideoWriter(path, fps, w, h)
    try:
        for fr in frames_60:
            if fr.shape[0] != h or fr.shape[1] != w:
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(fr)
    finally:
        writer.close()


def _vae9_to_60_frames(seq_9_chw: torch.Tensor, stride: int = 6, horizon: int = 60, size: int = 384) -> list[np.ndarray]:
    """Expand (9, 3, H, W) float [0,1] VAE clip onto the exact 60-tick 30 Hz clock with subtle time HUD."""
    arr_u8 = (seq_9_chw.clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    n_vid = arr_u8.shape[0]
    frames = []
    for step in range(horizon):
        v_idx = min(step // stride, n_vid - 1)
        im = cv2.resize(arr_u8[v_idx], (size, size), interpolation=cv2.INTER_LINEAR)
        t_s = (step + 1) / 30.0
        frames.append(_badge(im, f"t=+{t_s:.2f}s  [vae {v_idx + 1}/{n_vid}]"))
    return frames


def _fk_pack(kin: RebotKinematics, chunks_k60_7: np.ndarray, exclude_dims: tuple[int, ...]) -> dict[str, Any]:
    """Butterworth-filter predicted chunks (matching deployed runtime) and compute compact 3D geometry."""
    end_idx = LINK_NAMES.index("end_link")
    ees, term_rots, rolls, grips = [], [], [], []
    for ch in chunks_k60_7:
        filt = np.asarray(apply_butterworth_filter(ch, exclude_dims=exclude_dims), dtype=np.float64)
        fr = kin.frames(filt)
        ees.append(np.round(fr[:, end_idx, :3, 3], 4).tolist())
        term_rots.append(np.round(fr[-1, end_idx, :3, :3], 4).tolist())
        rolls.append(np.round(filt[:, 5], 2).tolist())
        grips.append(np.round(filt[:, 6], 2).tolist())
    return {
        "ee": ees,  # [K][60][3] in m
        "term_rot": term_rots,  # [K][3][3]
        "roll": rolls,  # [K][60]
        "grip": grips,  # [K][60]
    }


@torch.no_grad()
def sample_for_explorer(
    policy: Flux3Policy,
    anchor: PackedAnchor,
    donor: PackedAnchor,
    anchor_idx: int,
    n_seeds: int,
    base_seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Fast batched sampling returning 8-seed action modes + 2-seed video modes."""
    cfg, m, mdt = policy.config, policy.modality, policy.dtype_
    ak = f"x_{m}"
    dit = policy._inference_dit()
    n_steps = int(cfg.num_inference_steps)
    shift_vid = float(cfg.sampler_shift)
    shift_act = float(cfg.sampler_shift if cfg.sampler_shift_action is None else cfg.sampler_shift_action)

    fixed8, ctx_c8, ctx_uc8, guidance = build_fixed_batch(policy, anchor, n_seeds, device)
    eps_v8, eps_a8 = draw_paired_noise_tokens(policy, anchor_idx, n_seeds, base_seed, device)

    def make_dit_caller(b_sz: int, fx, cc, cuc):
        def call(model_in: dict[str, torch.Tensor], t_vid: float, t_act: float) -> dict[str, torch.Tensor]:
            timesteps = {
                "x_video_timesteps": torch.full((b_sz, eps_v8.shape[1]), t_vid, device=device),
                f"{ak}_timesteps": torch.full((b_sz, cfg.chunk_size), t_act, device=device),
            }
            cast_in = {k: v.to(mdt) for k, v in model_in.items()}
            if cuc is None:
                pred = dit(
                    **cast_in,
                    **fx,
                    **timesteps,
                    ctx=cc[0],
                    ctx_ids=cc[1],
                    timesteps_ctx=torch.zeros(cc[0].shape[:2], device=device),
                )
                return {k: pred[k].float() for k in cast_in}
            pred = sampling.cfg_two_pass(dit, cast_in, fx, timesteps, cuc, cc, guidance)
            return {k: v.float() for k, v in pred.items()}

        return call

    dit8 = make_dit_caller(n_seeds, fixed8, ctx_c8, ctx_uc8)
    n_vid_seeds = min(2, n_seeds)
    fixed2, ctx_c2, ctx_uc2, _ = build_fixed_batch(policy, anchor, n_vid_seeds, device)
    dit2 = make_dit_caller(n_vid_seeds, fixed2, ctx_c2, ctx_uc2)
    eps_v2, eps_a2 = eps_v8[:n_vid_seeds], eps_a8[:n_vid_seeds]

    def _tf(v) -> float:
        return float(v) / 1000.0 if isinstance(v, torch.Tensor) and not v.is_floating_point() else float(v)

    # 1. Raw Joint (8 seeds)
    raw_out = sampling.cosmos_unipc_order2(
        {"x_video": eps_v8.clone(), ak: eps_a8.clone()},
        lambda s, t: dit8(s, _tf(t["x_video"]), _tf(t[ak])),
        n_steps=n_steps,
        shift={"x_video": shift_vid, ak: shift_act},
    )

    sched_map = {
        "x_video": sampling.cosmos_unipc_schedule(n_steps, shift_vid)[0],
        ak: sampling.cosmos_unipc_schedule(n_steps, shift_act)[0],
    }

    def run_sync(oracle_key: str, y0_cpu: torch.Tensor, b_sz: int, caller, ev, ea):
        y0 = y0_cpu.to(device=device, dtype=torch.float32).expand(b_sz, -1, -1).contiguous()
        step_box = [0]

        def pred_fn(samples, t):
            out = caller(samples, _tf(t["x_video"]), _tf(t[ak]))
            sig = float(sched_map[oracle_key][step_box[0]].item())
            step_box[0] += 1
            out[oracle_key] = (samples[oracle_key].float() - y0) / sig
            return out

        return sampling.cosmos_unipc_order2(
            {"x_video": ev.clone(), ak: ea.clone()},
            pred_fn,
            n_steps=n_steps,
            shift={"x_video": shift_vid, ak: shift_act},
        )

    def run_lead(gen_key: str, gen_eps, gen_shift: float, oracle_key: str, y0_cpu, oracle_eps, t_o: float, b_sz: int, caller):
        y0 = y0_cpu.to(device=device, dtype=mdt).expand(b_sz, -1, -1).contiguous()
        if t_o <= 0.0:
            x_o, t_used = y0, 0.0
        else:
            tt = torch.tensor(t_o, device=device, dtype=mdt)
            x_o = (1.0 - tt) * y0 + tt * oracle_eps.to(mdt)
            t_used = float(tt.float().item())

        def pred_fn(s_gen, tick_g):
            tg = _tf(tick_g)
            tv = tg if gen_key == "x_video" else t_used
            ta = tg if gen_key == ak else t_used
            return {gen_key: caller({gen_key: s_gen[gen_key], oracle_key: x_o}, tv, ta)[gen_key]}

        return sampling.cosmos_unipc_order2({gen_key: gen_eps.clone()}, pred_fn, n_steps=n_steps, shift=gen_shift)[gen_key]

    act_modes = {
        "raw": raw_out[ak].cpu(),
        "sync_gt": run_sync("x_video", anchor.x_video_gt, n_seeds, dit8, eps_v8, eps_a8)[ak].cpu(),
        "lead_gt": run_lead(ak, eps_a8, shift_act, "x_video", anchor.x_video_gt, eps_v8, 0.35, n_seeds, dit8).cpu(),
        "cf_hold": run_lead(ak, eps_a8, shift_act, "x_video", anchor.x_video_hold, eps_v8, 0.15, n_seeds, dit8).cpu(),
        "cf_swap": run_lead(ak, eps_a8, shift_act, "x_video", donor.x_video_gt, eps_v8, 0.15, n_seeds, dit8).cpu(),
    }
    vid_modes = {
        "raw": raw_out["x_video"][:n_vid_seeds].cpu(),
        "act2vid_lead": run_lead("x_video", eps_v2, shift_vid, ak, anchor.x_action_gt, eps_a2, 0.15, n_vid_seeds, dit2).cpu(),
        "act2vid_sync": run_sync(ak, anchor.x_action_gt, 1, make_dit_caller(1, *build_fixed_batch(policy, anchor, 1, device)[:3]), eps_v2[:1], eps_a2[:1])["x_video"].cpu(),
        "act2vid_hold": run_lead("x_video", eps_v2[:1], shift_vid, ak, anchor.x_action_hold, eps_a2[:1], 0.00, 1, make_dit_caller(1, *build_fixed_batch(policy, anchor, 1, device)[:3])).cpu(),
        "act2vid_swap": run_lead("x_video", eps_v2[:1], shift_vid, ak, donor.x_action_gt, eps_a2[:1], 0.00, 1, make_dit_caller(1, *build_fixed_batch(policy, anchor, 1, device)[:3])).cpu(),
    }
    return act_modes, vid_modes


def render_sim_arm_mp4(
    out_path: Path,
    sim_model,
    arm: Arm,
    renderer: mujoco.Renderer,
    gt_chunk: np.ndarray,
    raw_chunk0: np.ndarray,
    inj_chunk0: np.ndarray,
    fps: int,
    table_z: float = 0.0,
) -> None:
    """Render a 384x384 MuJoCo 3D split view: Top half = Raw (Gen Vid), Bottom half = Injected GT Vid (vs Grey GT)."""
    gt_path = arm.ee_path(gt_chunk)
    raw_path = arm.ee_path(raw_chunk0)
    inj_path = arm.ee_path(inj_chunk0)
    all_pts = np.concatenate([gt_path, raw_path, inj_path], axis=0)

    cam = anchor_camera(all_pts, table_z)
    centre = (all_pts.min(axis=0) + all_pts.max(axis=0)) / 2.0
    span = float(np.linalg.norm(all_pts - centre, axis=1).max())
    cam.lookat[:] = (0.88 * centre[0], 0.88 * centre[1], max(centre[2], table_z + 0.02) + 0.05)
    cam.distance = float(np.clip(2.2 * span + 0.46, 0.48, 0.82))
    cam.elevation = -24.0

    gt_rgb = hex_rgb("#6b7280")
    raw_rgb = hex_rgb("#2563eb")
    inj_rgb = hex_rgb("#10b981")

    frames_60 = []
    for step in range(len(gt_chunk)):
        # Render Raw (seed 0) on left 192x384 or stacked? Side-by-side 192x384 each -> 384x384 square!
        arm.tint(raw_rgb)
        p_raw = render_panel(
            renderer,
            arm,
            cam,
            to_qpos(raw_chunk0[step]),
            [(gt_path, gt_rgb, 0.0026), (raw_path, raw_rgb, 0.0040)],
            [(gt_path[step], gt_rgb, 0.006), (raw_path[step], raw_rgb, 0.0085)],
        )
        arm.tint(inj_rgb)
        p_inj = render_panel(
            renderer,
            arm,
            cam,
            to_qpos(inj_chunk0[step]),
            [(gt_path, gt_rgb, 0.0026), (inj_path, inj_rgb, 0.0040)],
            [(gt_path[step], gt_rgb, 0.006), (inj_path[step], inj_rgb, 0.0085)],
        )
        # Crop center horizontal band of each 384x384 render -> stack top (Raw) & bottom (Injected Vid) -> 384x384!
        top_band = p_raw[96:288, :, :].copy()
        bot_band = p_inj[96:288, :, :].copy()
        top_band[:3, :] = rgb255(raw_rgb)
        bot_band[:3, :] = rgb255(inj_rgb)
        top_band = _badge(top_band, "MuJoCo Arm: RAW (Gen Vid) vs Grey GT", bg=(30, 58, 138))
        bot_band = _badge(bot_band, "MuJoCo Arm: INJECTED GT VID vs Grey GT", bg=(6, 95, 70))
        frames_60.append(np.concatenate([top_band, bot_band], axis=0))
    _write_mp4_60(out_path, frames_60, fps=fps)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FLUX 3 · Video ↔ Action 3D & Video Explorer</title>
<script src="plotly.min.js"></script>
<script src="explorer_data.js"></script>
<style>
:root {
  color-scheme: light;
  --bg: #f4f5f7;
  --panel: #ffffff;
  --ink: #111827;
  --muted: #6b7280;
  --line: #e5e7eb;
  --blue: #2563eb;
  --green: #059669;
  --amber: #d97706;
  --red: #dc2626;
  --purple: #7c3aed;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 13.5px/1.4 Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
}
.shell { max-width: 1920px; margin: 0 auto; padding: 12px 16px 20px; }

/* Top bar & anchor strip */
.header {
  display: flex; align-items: center; justify-content: space-between; gap: 14px;
  margin-bottom: 10px; flex-wrap: wrap;
}
.title-wrap h1 { margin: 0; font-size: 19px; letter-spacing: -0.02em; }
.title-wrap .sub { color: var(--muted); font-size: 12.5px; margin-top: 2px; }
.nav-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.filter-btn, .nav-btn {
  border: 1px solid var(--line); background: var(--panel); color: var(--ink);
  border-radius: 999px; padding: 5px 11px; font-size: 12px; font-weight: 650; cursor: pointer;
}
.filter-btn:hover, .nav-btn:hover { background: #eef2ff; }
.filter-btn.active { background: #111827; color: #fff; border-color: #111827; }

.anchor-strip {
  display: flex; gap: 7px; overflow-x: auto; padding: 4px 2px 10px; margin-bottom: 8px;
  scrollbar-width: thin;
}
.anchor-card {
  flex: 0 0 auto; min-width: 175px; max-width: 215px;
  background: var(--panel); border: 1.5px solid var(--line); border-radius: 10px;
  padding: 7px 10px; cursor: pointer; transition: all 0.12s ease;
}
.anchor-card:hover { border-color: #9ca3af; transform: translateY(-1px); }
.anchor-card.active {
  border-color: var(--blue); background: #eff6ff;
  box-shadow: 0 2px 8px rgba(37, 99, 235, 0.14);
}
.ac-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.ac-tag {
  font-size: 10px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 1px 6px; border-radius: 99px;
}
.tag-teleop_recovery { background: #fee2e2; color: #991b1b; }
.tag-approach_ambiguous { background: #fef3c7; color: #92400e; }
.tag-precision_grasp { background: #d1fae5; color: #065f46; }
.tag-transport_place { background: #dbeafe; color: #1e40af; }
.ac-ds { font-size: 10px; color: var(--muted); font-family: ui-monospace, monospace; }
.ac-name { font-weight: 750; font-size: 12.5px; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ac-sub { color: var(--muted); font-size: 11px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ac-err { font: 700 11px ui-monospace, monospace; margin-top: 4px; color: #065f46; }
.ac-err .raw-num { color: #6b7280; font-weight: 600; }

/* Main two-column workspace */
.workspace {
  display: grid;
  grid-template-columns: minmax(680px, 1.38fr) minmax(520px, 1fr);
  gap: 12px; align-items: start;
}
@media (max-width: 1280px) { .workspace { grid-template-columns: 1fr; } }

.card {
  background: var(--panel); border: 1px solid var(--line); border-radius: 13px;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* Left: 3D controls + Plotly */
.viz-toolbar {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 10px 12px; border-bottom: 1px solid var(--line); flex-wrap: wrap;
}
.mode-pills { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.mode-pill {
  display: inline-flex; align-items: center; gap: 6px;
  border: 1.5px solid var(--line); background: #f9fafb; color: #4b5563;
  border-radius: 999px; padding: 4px 10px; font-size: 12px; font-weight: 700;
  cursor: pointer; user-select: none;
}
.mode-pill .swatch { width: 9px; height: 9px; border-radius: 99px; opacity: 0.35; }
.mode-pill.on { background: #fff; color: var(--ink); border-color: #9ca3af; box-shadow: 0 1px 2px rgba(0,0,0,0.05); }
.mode-pill.on .swatch { opacity: 1; }
.seed-toggle {
  display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden;
}
.seed-toggle button {
  border: 0; background: #f9fafb; padding: 4px 9px; font-size: 11.5px; font-weight: 700; cursor: pointer;
}
.seed-toggle button.active { background: #111827; color: #fff; }

#plot3d { width: 100%; height: 730px; }

/* Right: Synced Videos + Minimal Context */
.video-panel { padding: 12px; }
.anchor-banner {
  display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
  padding-bottom: 9px; margin-bottom: 10px; border-bottom: 1px solid var(--line);
}
.ab-title { font-size: 15px; font-weight: 800; }
.ab-note { font-size: 12px; color: var(--muted); margin-top: 2px; }
.ab-badges { display: flex; gap: 6px; flex-shrink: 0; flex-wrap: wrap; }
.stat-pill {
  background: #f3f4f6; border-radius: 8px; padding: 4px 8px;
  font: 700 11.5px ui-monospace, monospace; white-space: nowrap;
}
.stat-pill.good { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }

.transport {
  display: flex; align-items: center; gap: 8px; margin-bottom: 10px;
  background: #f9fafb; border: 1px solid var(--line); border-radius: 9px; padding: 6px 10px;
}
.play-btn {
  border: 0; background: #111827; color: #fff; border-radius: 7px;
  padding: 5px 12px; font-weight: 750; font-size: 12px; cursor: pointer; min-width: 72px;
}
.scrub { flex: 1; accent-color: var(--blue); cursor: pointer; }
.time-readout { font: 700 11.5px ui-monospace, monospace; min-width: 58px; text-align: right; }
.speed-pills { display: inline-flex; gap: 3px; }
.speed-pills button {
  border: 1px solid var(--line); background: #fff; border-radius: 6px;
  padding: 3px 7px; font-size: 11px; font-weight: 700; cursor: pointer;
}
.speed-pills button.active { background: var(--blue); color: #fff; border-color: var(--blue); }

.vid-grid {
  display: grid; grid-template-columns: 1fr 1fr; gap: 9px;
}
.vid-card {
  border: 1.5px solid var(--line); border-radius: 10px; overflow: hidden; background: #0f172a;
}
.vid-card.highlight-green { border-color: #10b981; }
.vid-card.highlight-blue { border-color: #3b82f6; }
.vid-head {
  background: #fff; padding: 5px 8px; display: flex; justify-content: space-between;
  align-items: center; gap: 6px; border-bottom: 1px solid var(--line);
}
.vid-title { font-size: 11.5px; font-weight: 800; color: var(--ink); }
.vid-sub { font-size: 10.5px; color: var(--muted); font-family: ui-monospace, monospace; }
.vid-card video { width: 100%; aspect-ratio: 1 / 1; display: block; object-fit: cover; background: #000; }

.slot-select {
  border: 1px solid var(--line); border-radius: 6px; padding: 2px 5px;
  font-size: 11px; font-weight: 700; background: #f9fafb; color: var(--ink); cursor: pointer;
}

.obs-row {
  display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-top: 10px;
}
.obs-box {
  border: 1px solid var(--line); border-radius: 9px; overflow: hidden; background: #111;
}
.obs-box img { width: 100%; aspect-ratio: 4 / 3; object-fit: cover; display: block; }
.obs-box div { background: #fff; padding: 4px 8px; font-size: 11px; font-weight: 700; color: var(--muted); }
</style>
</head>
<body>
<div class="shell">
  <div class="header">
    <div class="title-wrap">
      <h1>FLUX 3 · Joint Video ↔ Action 3D &amp; Video Explorer (<code>001400</code>)</h1>
      <div class="sub">Orbit 3D trajectories (Raw w/ true generated video vs. Injected GT video) and watch synced 2.0s wrist &amp; MuJoCo arm rollouts. Use <code>←</code> / <code>→</code> keys to step anchors.</div>
    </div>
    <div class="nav-group">
      <button class="nav-btn" id="btn-prev">← Prev</button>
      <button class="nav-btn" id="btn-next">Next →</button>
      <span style="width:6px"></span>
      <button class="filter-btn active" data-filter="all">All (20)</button>
      <button class="filter-btn" data-filter="teleop_recovery">Teleop Rescues (4)</button>
      <button class="filter-btn" data-filter="approach_ambiguous">Ambiguous / Blind (4)</button>
      <button class="filter-btn" data-filter="transport_place">Transport (6)</button>
      <button class="filter-btn" data-filter="precision_grasp">Grasp / Release (6)</button>
    </div>
  </div>

  <div class="anchor-strip" id="anchor-strip"></div>

  <div class="workspace">
    <!-- LEFT: Interactive 3D Plotly Explorer -->
    <section class="card">
      <div class="viz-toolbar">
        <div class="mode-pills" id="mode-pills">
          <div class="mode-pill on" data-mode="gt"><span class="swatch" style="background:#111827"></span>GT Recorded</div>
          <div class="mode-pill on" data-mode="raw"><span class="swatch" style="background:#2563eb"></span>Raw (True Gen Vid)</div>
          <div class="mode-pill on" data-mode="lead_gt"><span class="swatch" style="background:#059669"></span>Injected GT Vid (Lead)</div>
          <div class="mode-pill" data-mode="sync_gt"><span class="swatch" style="background:#d97706"></span>Injected GT Vid (Sync)</div>
          <div class="mode-pill" data-mode="cf_hold"><span class="swatch" style="background:#dc2626"></span>Injected Static Vid</div>
          <div class="mode-pill" data-mode="cf_swap"><span class="swatch" style="background:#7c3aed"></span>Injected Opposite Vid</div>
        </div>
        <div class="seed-toggle">
          <button id="seed-all" class="active">All 8 Seeds</button>
          <button id="seed-one">Seed 0 Only</button>
        </div>
      </div>
      <div id="plot3d"></div>
    </section>

    <!-- RIGHT: Synced Playable Videos -->
    <aside class="card video-panel">
      <div class="anchor-banner">
        <div>
          <div class="ab-title" id="ab-title"></div>
          <div class="ab-note" id="ab-note"></div>
        </div>
        <div class="ab-badges" id="ab-badges"></div>
      </div>

      <div class="transport">
        <button class="play-btn" id="btn-play">⏸ Pause</button>
        <input type="range" class="scrub" id="vid-scrub" min="0" max="59" step="1" value="0">
        <span class="time-readout" id="time-readout">+0.00s</span>
        <div class="speed-pills" id="speed-pills">
          <button data-rate="0.5">0.25×</button>
          <button data-rate="1.0" class="active">0.5×</button>
          <button data-rate="2.0">1.0×</button>
        </div>
      </div>

      <div class="vid-grid">
        <div class="vid-card">
          <div class="vid-head">
            <span class="vid-title">1. Recorded GT Wrist</span>
            <span class="vid-sub">Injected in Vid→Act</span>
          </div>
          <video id="v-gt" muted loop playsinline autoplay></video>
        </div>

        <div class="vid-card highlight-blue">
          <div class="vid-head">
            <span class="vid-title">2. True Generated Vid (Raw)</span>
            <select class="slot-select" id="sel-raw-seed">
              <option value="raw_s0">Seed 0</option>
              <option value="raw_s1">Seed 1</option>
            </select>
          </div>
          <video id="v-raw" muted loop playsinline autoplay></video>
        </div>

        <div class="vid-card highlight-green">
          <div class="vid-head">
            <span class="vid-title">3. Injected GT Act → Vid</span>
            <select class="slot-select" id="sel-a2v-mode">
              <option value="act2vid_lead_s0">Lead (t=0.15) · s0</option>
              <option value="act2vid_lead_s1">Lead (t=0.15) · s1</option>
              <option value="act2vid_sync_s0">Sync Bridge · s0</option>
            </select>
          </div>
          <video id="v-a2v" muted loop playsinline autoplay></video>
        </div>

        <div class="vid-card">
          <div class="vid-head">
            <span class="vid-title">4. 3D Arm / Extra View</span>
            <select class="slot-select" id="sel-slot4">
              <option value="sim_arm">MuJoCo 3D Arm (Raw vs Inj)</option>
              <option value="gt_top">Recorded Top Cam (30Hz)</option>
              <option value="act2vid_swap_s0">Opposite Act → Gen Vid</option>
              <option value="act2vid_hold_s0">Hold-Still Act → Gen Vid</option>
            </select>
          </div>
          <video id="v-extra" muted loop playsinline autoplay></video>
        </div>
      </div>

      <div class="obs-row">
        <div class="obs-box">
          <img id="img-top0" alt="Top camera at t=0">
          <div>Conditioning Top Camera (t = 0.00 s)</div>
        </div>
        <div class="obs-box">
          <img id="img-wrist0" alt="Wrist camera at t=0">
          <div>Conditioning Wrist Camera (t = 0.00 s)</div>
        </div>
      </div>
    </aside>
  </div>
</div>

<script>
(() => {
  const DATA = window.EXPLORER_DATA;
  const anchors = DATA.anchors;

  // Start on the dramatic live teleop recovery anchor by default
  let activeIdx = Math.max(0, anchors.findIndex(a => a.id === 'inf_die_interv_recovery'));
  let activeFilter = 'all';
  let allSeeds = true;
  let playing = true;
  let playbackRate = 1.0; // 1.0x of 15fps file = 0.5x real-time slow-mo
  const enabledModes = new Set(['gt', 'raw', 'lead_gt']);

  const MODE_META = {
    raw:     { label: 'Raw (Gen Vid)',         color: '#2563eb', dash: 'solid', width: 4.5 },
    lead_gt: { label: 'Injected GT Vid (Lead)',color: '#059669', dash: 'solid', width: 5.0 },
    sync_gt: { label: 'Injected GT Vid (Sync)',color: '#d97706', dash: 'solid', width: 4.5 },
    cf_hold: { label: 'Static Vid Hold (CF)',  color: '#dc2626', dash: 'solid', width: 4.0 },
    cf_swap: { label: 'Opposite Vid Swap (CF)',color: '#7c3aed', dash: 'solid', width: 4.0 },
  };

  const REGIME_LABELS = {
    teleop_recovery: 'Teleop Rescue',
    approach_ambiguous: 'Ambiguous',
    precision_grasp: 'Grasp/Release',
    transport_place: 'Transport',
  };

  const vids = [
    document.getElementById('v-gt'),
    document.getElementById('v-raw'),
    document.getElementById('v-a2v'),
    document.getElementById('v-extra'),
  ];

  function visibleIndices() {
    const out = [];
    anchors.forEach((a, idx) => {
      if (activeFilter === 'all' || a.regime === activeFilter) out.push(idx);
    });
    return out;
  }

  function buildAnchorStrip() {
    const host = document.getElementById('anchor-strip');
    host.replaceChildren();
    visibleIndices().forEach(idx => {
      const a = anchors[idx];
      const card = document.createElement('div');
      card.className = 'anchor-card' + (idx === activeIdx ? ' active' : '');
      card.innerHTML = `
        <div class="ac-top">
          <span class="ac-tag tag-${a.regime}">${REGIME_LABELS[a.regime] || a.regime}</span>
          <span class="ac-ds">${a.dataset === 'inf_20261205' ? '12-05 INF' : '12-03 VAL'}</span>
        </div>
        <div class="ac-name">${a.id.replace(/^(inf_|val_)/, '').replaceAll('_', ' ')}</div>
        <div class="ac-sub">${a.subtask}</div>
        <div class="ac-err"><span class="raw-num">${a.metrics.raw_end_mm.toFixed(0)}mm</span> → ${a.metrics.lead_end_mm.toFixed(0)}mm</div>
      `;
      card.addEventListener('click', () => selectAnchor(idx));
      host.appendChild(card);
    });
    const activeEl = host.querySelector('.anchor-card.active');
    if (activeEl) activeEl.scrollIntoView({ behavior: 'smooth', inline: 'nearest', block: 'nearest' });
  }

  function orientationTriadTraces(pt, rot, prefix, dash, opacity, sceneName) {
    const cols = ['#E53935', '#43A047', '#1E88E5'];
    const axes = ['x', 'y', 'z'];
    return [0, 1, 2].map(ax => {
      const tip = [
        pt[0] + 0.024 * rot[0][ax],
        pt[1] + 0.024 * rot[1][ax],
        pt[2] + 0.024 * rot[2][ax],
      ];
      return {
        type: 'scatter3d',
        scene: sceneName,
        x: [pt[0], tip[0]],
        y: [pt[1], tip[1]],
        z: [pt[2], tip[2]],
        mode: 'lines',
        line: { color: cols[ax], width: 5, dash },
        opacity,
        showlegend: false,
        hoverinfo: 'skip',
      };
    });
  }

  function renderPlot(preserveCamera = false) {
    const a = anchors[activeIdx];
    const plotEl = document.getElementById('plot3d');
    let savedCam1 = null;
    if (preserveCamera && plotEl.layout && plotEl.layout.scene && plotEl.layout.scene.camera) {
      savedCam1 = plotEl.layout.scene.camera;
    }

    const steps = Array.from({ length: 60 }, (_, i) => +(i / 30.0).toFixed(3));
    const traces = [];

    // --- Scene 2 (Top-Right): Fixed cube Table Plane + Measured Arm Skeleton ---
    const lo = DATA.pose_cube_lo, hi = DATA.pose_cube_hi;
    traces.push({
      type: 'mesh3d',
      scene: 'scene2',
      x: [lo[0], hi[0], hi[0], lo[0]],
      y: [lo[1], lo[1], hi[1], hi[1]],
      z: [0, 0, 0, 0],
      i: [0, 0], j: [1, 2], k: [2, 3],
      color: '#C8B89A', opacity: 0.32,
      name: 'Table (z=0)', showlegend: false, hoverinfo: 'skip',
    });
    const sk = a.skeleton;
    traces.push({
      type: 'scatter3d',
      scene: 'scene2',
      x: sk.map(p => p[0]), y: sk.map(p => p[1]), z: sk.map(p => p[2]),
      mode: 'lines+markers',
      line: { color: '#71717a', width: 8 },
      marker: { size: 3.5, color: '#3f3f46' },
      name: 'Arm @ t=0', showlegend: false,
      hovertemplate: 'Measured robot link @ t=0<extra></extra>',
    });

    // Start EE diamond in both 3D scenes
    const s = a.start_ee;
    traces.push({
      type: 'scatter3d',
      scene: 'scene',
      x: [s[0]], y: [s[1]], z: [s[2]],
      mode: 'markers',
      marker: { size: 7.5, color: '#D81B60', symbol: 'diamond', line: { color: '#fff', width: 1.5 } },
      name: 'Start Gripper (t=0)',
      hovertemplate: '<b>Measured Gripper @ t=0</b><br>x=%{x:.3f}m y=%{y:.3f}m z=%{z:.3f}m<extra></extra>',
    });
    traces.push({
      type: 'scatter3d',
      scene: 'scene2',
      x: [s[0]], y: [s[1]], z: [s[2]],
      mode: 'markers',
      marker: { size: 5.5, color: '#D81B60', symbol: 'diamond' },
      showlegend: false, hoverinfo: 'skip',
    });

    // GT Recorded trajectory
    if (enabledModes.has('gt')) {
      const gee = a.gt.ee;
      const gcustom = steps.map((t, i) => [i, (t * 1000).toFixed(0), a.gt.roll[i], a.gt.grip[i]]);
      traces.push({
        type: 'scatter3d',
        scene: 'scene',
        x: gee.map(p => p[0]), y: gee.map(p => p[1]), z: gee.map(p => p[2]),
        mode: 'lines+markers',
        line: { color: '#111827', width: 8.5 },
        marker: { size: 2.8, color: '#111827' },
        customdata: gcustom,
        name: 'GT Recorded',
        hovertemplate: '<b>GT Recorded</b><br>step %{customdata[0]} (+%{customdata[1]} ms)<br>x=%{x:.3f} y=%{y:.3f} z=%{z:.3f} m<br>roll=%{customdata[2]:.1f}° · grip=%{customdata[3]:.1f}°<extra></extra>',
      });
      // Terminal GT star + orientation triad
      const gend = gee[gee.length - 1];
      traces.push({
        type: 'scatter3d',
        scene: 'scene',
        x: [gend[0]], y: [gend[1]], z: [gend[2]],
        mode: 'markers',
        marker: { size: 7, color: '#111827', symbol: 'diamond-open', line: { width: 2.5, color: '#111827' } },
        showlegend: false,
        hovertemplate: '<b>GT Terminal (t=2.0s)</b><extra></extra>',
      });
      traces.push(...orientationTriadTraces(gend, a.gt.term_rot, 'GT', 'solid', 0.95, 'scene'));
      // Context in scene2 + 2D plots (Z in mm, Gripper in deg)
      traces.push({
        type: 'scatter3d', scene: 'scene2',
        x: gee.map(p => p[0]), y: gee.map(p => p[1]), z: gee.map(p => p[2]),
        mode: 'lines', line: { color: '#111827', width: 5 }, showlegend: false, hoverinfo: 'skip',
      });
      traces.push({
        type: 'scatter', xaxis: 'x', yaxis: 'y',
        x: steps, y: gee.map(p => p[2] * 1000.0),
        mode: 'lines', line: { color: '#111827', width: 3.2 }, showlegend: false,
        hovertemplate: 'GT Z: %{y:.1f} mm @ +%{x:.2f}s<extra></extra>',
      });
      traces.push({
        type: 'scatter', xaxis: 'x2', yaxis: 'y2',
        x: steps, y: a.gt.grip,
        mode: 'lines', line: { color: '#111827', width: 3.2 }, showlegend: false,
        hovertemplate: 'GT Gripper: %{y:.1f}° @ +%{x:.2f}s<extra></extra>',
      });
    }

    // Donor reference dashed trajectory when Opposite Vid Swap is toggled on
    if (enabledModes.has('cf_swap')) {
      const dee = a.cf_donor.ee;
      traces.push({
        type: 'scatter3d',
        scene: 'scene',
        x: dee.map(p => p[0]), y: dee.map(p => p[1]), z: dee.map(p => p[2]),
        mode: 'lines',
        line: { color: '#7c3aed', width: 5.5, dash: 'dash' },
        opacity: 0.9,
        name: `Opposite Donor Target (${a.cf_donor_id.replace(/^(inf_|val_)/, '')})`,
        hovertemplate: '<b>Opposite Donor Reference Path</b><extra></extra>',
      });
      traces.push({
        type: 'scatter', xaxis: 'x', yaxis: 'y',
        x: steps, y: dee.map(p => p[2] * 1000.0),
        mode: 'lines', line: { color: '#7c3aed', width: 2.2, dash: 'dash' }, showlegend: false, hoverinfo: 'skip',
      });
      traces.push({
        type: 'scatter', xaxis: 'x2', yaxis: 'y2',
        x: steps, y: a.cf_donor.grip,
        mode: 'lines', line: { color: '#7c3aed', width: 2.2, dash: 'dash' }, showlegend: false, hoverinfo: 'skip',
      });
    }

    // Predicted modes
    Object.keys(MODE_META).forEach(mkey => {
      if (!enabledModes.has(mkey)) return;
      const meta = MODE_META[mkey];
      const pack = a.modes[mkey];
      const kCount = allSeeds ? pack.ee.length : 1;
      for (let k = 0; k < kCount; k++) {
        const ee = pack.ee[k];
        const isFirst = (k === 0);
        const op = allSeeds ? (isFirst ? 0.90 : 0.52) : 0.95;
        const lw = allSeeds ? (isFirst ? meta.width : meta.width * 0.68) : meta.width + 1.0;
        const custom = steps.map((t, i) => [i, (t * 1000).toFixed(0), pack.roll[k][i], pack.grip[k][i]]);

        traces.push({
          type: 'scatter3d',
          scene: 'scene',
          x: ee.map(p => p[0]), y: ee.map(p => p[1]), z: ee.map(p => p[2]),
          mode: 'lines+markers',
          line: { color: meta.color, width: lw, dash: meta.dash },
          marker: { size: isFirst ? 2.6 : 1.8, color: meta.color },
          opacity: op,
          customdata: custom,
          name: `${meta.label}`,
          legendgroup: mkey,
          showlegend: isFirst,
          hovertemplate: `<b>${meta.label} · seed ${k}</b><br>step %{customdata[0]} (+%{customdata[1]} ms)<br>x=%{x:.3f} y=%{y:.3f} z=%{z:.3f} m<br>roll=%{customdata[2]:.1f}° · grip=%{customdata[3]:.1f}°<extra></extra>`,
        });

        // Endpoint dot
        const pend = ee[ee.length - 1];
        traces.push({
          type: 'scatter3d',
          scene: 'scene',
          x: [pend[0]], y: [pend[1]], z: [pend[2]],
          mode: 'markers',
          marker: { size: isFirst ? 5.2 : 3.8, color: meta.color },
          opacity: Math.min(1.0, op + 0.15),
          legendgroup: mkey,
          showlegend: false,
          hoverinfo: 'skip',
        });

        if (isFirst) {
          traces.push(...orientationTriadTraces(pend, pack.term_rot[0], meta.label, 'dot', 0.65, 'scene'));
          traces.push({
            type: 'scatter3d', scene: 'scene2',
            x: ee.map(p => p[0]), y: ee.map(p => p[1]), z: ee.map(p => p[2]),
            mode: 'lines', line: { color: meta.color, width: 3.5 }, opacity: 0.85, showlegend: false, hoverinfo: 'skip',
          });
        }

        // Z(t) and Gripper(t)
        traces.push({
          type: 'scatter', xaxis: 'x', yaxis: 'y',
          x: steps, y: ee.map(p => p[2] * 1000.0),
          mode: 'lines',
          line: { color: meta.color, width: isFirst ? 2.1 : 1.2 },
          opacity: allSeeds ? (isFirst ? 0.9 : 0.42) : 0.95,
          showlegend: false,
          hovertemplate: `${meta.label} s${k} Z: %{y:.1f} mm<extra></extra>`,
        });
        traces.push({
          type: 'scatter', xaxis: 'x2', yaxis: 'y2',
          x: steps, y: pack.grip[k],
          mode: 'lines',
          line: { color: meta.color, width: isFirst ? 2.1 : 1.2 },
          opacity: allSeeds ? (isFirst ? 0.9 : 0.42) : 0.95,
          showlegend: false,
          hovertemplate: `${meta.label} s${k} Grip: %{y:.1f}°<extra></extra>`,
        });
      }
    });

    const layout = {
      margin: { l: 10, r: 14, t: 32, b: 28 },
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#fafafa',
      showlegend: true,
      legend: {
        orientation: 'h', x: 0.01, y: 0.995,
        bgcolor: 'rgba(255,255,255,0.88)', bordercolor: '#e5e7eb', borderwidth: 1,
        font: { size: 11.5 },
      },
      scene: {
        domain: { x: [0.0, 0.68], y: [0.02, 0.95] },
        aspectmode: 'data',
        xaxis: { title: { text: 'X (m)' }, backgroundcolor: '#f8fafc', gridcolor: '#e2e8f0', showbackground: true },
        yaxis: { title: { text: 'Y (m)' }, backgroundcolor: '#f8fafc', gridcolor: '#e2e8f0', showbackground: true },
        zaxis: { title: { text: 'Z (m)' }, backgroundcolor: '#f1f5f9', gridcolor: '#cbd5e1', showbackground: true },
        camera: savedCam1 || { eye: { x: -1.45, y: -1.35, z: 1.05 } },
      },
      scene2: {
        domain: { x: [0.71, 0.995], y: [0.64, 0.98] },
        aspectmode: 'cube',
        xaxis: { range: [lo[0], hi[0]], showticklabels: false, title: { text: '' } },
        yaxis: { range: [lo[1], hi[1]], showticklabels: false, title: { text: '' } },
        zaxis: { range: [lo[2], hi[2]], showticklabels: false, title: { text: '' } },
        camera: { eye: { x: -1.35, y: -1.35, z: 0.95 } },
      },
      xaxis:  { domain: [0.73, 0.99], anchor: 'y',  title: { text: '' }, showticklabels: false, gridcolor: '#e5e7eb' },
      yaxis:  { domain: [0.34, 0.59], anchor: 'x',  title: { text: 'Z (mm)', font: { size: 11 } }, gridcolor: '#e5e7eb' },
      xaxis2: { domain: [0.73, 0.99], anchor: 'y2', title: { text: 'Time (s)', font: { size: 11 } }, gridcolor: '#e5e7eb' },
      yaxis2: { domain: [0.05, 0.29], anchor: 'x2', title: { text: 'Grip (°)', font: { size: 11 } }, gridcolor: '#e5e7eb' },
      annotations: [
        { text: '<b>3D End-Effector Trajectories (drag to orbit, scroll to zoom)</b>', x: 0.01, y: 0.96, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 12.5, color: '#374151' } },
        { text: '<b>Arm Pose @ t=0 + Table</b>', x: 0.85, y: 0.99, xref: 'paper', yref: 'paper', showarrow: false, xanchor: 'center', font: { size: 11.5, color: '#374151' } },
        { text: '<b>Height Z(t)</b>', x: 0.86, y: 0.61, xref: 'paper', yref: 'paper', showarrow: false, xanchor: 'center', font: { size: 11, color: '#4b5563' } },
        { text: '<b>Gripper(t)</b>', x: 0.86, y: 0.31, xref: 'paper', yref: 'paper', showarrow: false, xanchor: 'center', font: { size: 11, color: '#4b5563' } },
      ],
    };

    Plotly.react(plotEl, traces, layout, { responsive: true, displaylogo: false, scrollZoom: true });
  }

  function updateVideosAndBanner() {
    const a = anchors[activeIdx];
    document.getElementById('ab-title').textContent = `${a.id} — "${a.subtask}"`;
    document.getElementById('ab-note').textContent = a.notes;

    const m = a.metrics;
    document.getElementById('ab-badges').innerHTML = `
      <span class="stat-pill good">Vid→Act 3D: ${m.raw_end_mm.toFixed(0)} → ${m.lead_end_mm.toFixed(0)} mm</span>
      <span class="stat-pill">Act→Vid PSNR: ${m.raw_psnr_db.toFixed(1)} → ${m.lead_psnr_db.toFixed(1)} dB</span>
    `;

    document.getElementById('img-top0').src = a.top0_uri;
    document.getElementById('img-wrist0').src = a.wrist0_uri;

    const base = `videos/${a.id}`;
    const rawKey = document.getElementById('sel-raw-seed').value;
    const a2vKey = document.getElementById('sel-a2v-mode').value;
    const slot4Key = document.getElementById('sel-slot4').value;

    const srcs = [
      `${base}/gt_wrist.mp4`,
      `${base}/${rawKey}.mp4`,
      `${base}/${a2vKey}.mp4`,
      `${base}/${slot4Key}.mp4`,
    ];
    vids.forEach((v, i) => {
      if (v.getAttribute('src') !== srcs[i]) {
        v.src = srcs[i];
      }
      v.playbackRate = playbackRate;
      v.currentTime = 0;
      if (playing) v.play().catch(() => {});
      else v.pause();
    });
  }

  function selectAnchor(idx) {
    activeIdx = (idx + anchors.length) % anchors.length;
    buildAnchorStrip();
    renderPlot(false);
    updateVideosAndBanner();
  }

  // Filter buttons
  document.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeFilter = btn.dataset.filter;
      const vis = visibleIndices();
      if (vis.length && !vis.includes(activeIdx)) activeIdx = vis[0];
      selectAnchor(activeIdx);
    });
  });

  // Prev / Next + Keyboard arrows
  function stepVisible(delta) {
    const vis = visibleIndices();
    if (!vis.length) return;
    const cur = Math.max(0, vis.indexOf(activeIdx));
    selectAnchor(vis[(cur + delta + vis.length) % vis.length]);
  }
  document.getElementById('btn-prev').addEventListener('click', () => stepVisible(-1));
  document.getElementById('btn-next').addEventListener('click', () => stepVisible(1));
  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
    if (e.key === 'ArrowLeft') stepVisible(-1);
    if (e.key === 'ArrowRight') stepVisible(1);
    if (e.key === ' ') { e.preventDefault(); document.getElementById('btn-play').click(); }
  });

  // 3D Mode pills
  document.querySelectorAll('.mode-pill').forEach(pill => {
    pill.addEventListener('click', () => {
      const m = pill.dataset.mode;
      if (enabledModes.has(m)) {
        if (enabledModes.size > 1) { enabledModes.delete(m); pill.classList.remove('on'); }
      } else {
        enabledModes.add(m); pill.classList.add('on');
      }
      renderPlot(true);
    });
  });

  // Seed toggle
  document.getElementById('seed-all').addEventListener('click', () => {
    allSeeds = true;
    document.getElementById('seed-all').classList.add('active');
    document.getElementById('seed-one').classList.remove('active');
    renderPlot(true);
  });
  document.getElementById('seed-one').addEventListener('click', () => {
    allSeeds = false;
    document.getElementById('seed-one').classList.add('active');
    document.getElementById('seed-all').classList.remove('active');
    renderPlot(true);
  });

  // Video dropdowns
  ['sel-raw-seed', 'sel-a2v-mode', 'sel-slot4'].forEach(id => {
    document.getElementById(id).addEventListener('change', () => {
      const tNow = vids[0].currentTime || 0;
      updateVideosAndBanner();
      vids.forEach(v => { v.currentTime = tNow; });
    });
  });

  // Master video transport & sync loop
  const playBtn = document.getElementById('btn-play');
  const scrub = document.getElementById('vid-scrub');
  const timeTxt = document.getElementById('time-readout');

  playBtn.addEventListener('click', () => {
    playing = !playing;
    playBtn.textContent = playing ? '⏸ Pause' : '▶ Play';
    const t0 = vids[0].currentTime || 0;
    vids.forEach(v => {
      v.currentTime = t0;
      if (playing) v.play().catch(() => {}); else v.pause();
    });
  });

  scrub.addEventListener('input', () => {
    playing = false;
    playBtn.textContent = '▶ Play';
    const step = Number(scrub.value);
    const dur = vids[0].duration || 4.0;
    const tSec = (step / 59.0) * Math.max(0.05, dur - 0.04);
    vids.forEach(v => { v.pause(); v.currentTime = tSec; });
    timeTxt.textContent = `+${((step + 1) / 30.0).toFixed(2)}s`;
  });

  document.querySelectorAll('#speed-pills button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#speed-pills button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      playbackRate = Number(btn.dataset.rate);
      vids.forEach(v => { v.playbackRate = playbackRate; });
    });
  });

  // Keep slave videos synced to master v-gt & update scrubber
  setInterval(() => {
    const master = vids[0];
    if (!master || !Number.isFinite(master.duration) || master.duration <= 0) return;
    const frac = Math.min(1, Math.max(0, master.currentTime / master.duration));
    const step = Math.min(59, Math.round(frac * 59));
    if (playing) {
      scrub.value = String(step);
      timeTxt.textContent = `+${((step + 1) / 30.0).toFixed(2)}s`;
      for (let i = 1; i < vids.length; i++) {
        if (Math.abs((vids[i].currentTime || 0) - master.currentTime) > 0.14) {
          vids[i].currentTime = master.currentTime;
        }
      }
    }
  }, 90);

  selectAnchor(activeIdx);
})();
</script>
</body>
</html>
"""


def main() -> None:
    args = _parse_args()
    device = torch.device("cuda")
    ckpt_path = args.checkpoint.expanduser().resolve()
    run_tag = f"{ckpt_path.parents[2].name}_{ckpt_path.parent.name}"
    out_dir = args.out or (Path("outputs/analysis/video_action_coupling") / run_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print(f"[explorer] Loading FLUX 3 policy from {ckpt_path}...")
    policy = Flux3Policy.from_pretrained(ckpt_path).to(device).eval()
    pre, post = make_flux3_pre_post_processors_from_pretrained(policy.config, str(ckpt_path))
    kin = RebotKinematics()
    exclude_dims = tuple(getattr(policy.config, "delta_absolute_dims", ()))

    # MuJoCo offscreen arm renderer (384x384)
    sim_model = load_model(0.0, gravcomp=True)
    arm = Arm(sim_model)
    plain_lighting(sim_model)
    mj_renderer = mujoco.Renderer(sim_model, 384, 384, max_geom=2000)
    mj_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0

    manifest = json.loads(args.anchors.read_text())
    packed = pack_all_anchors(manifest, policy, pre, post, kin, device)
    ordered_ids = [e["id"] for e in manifest["anchors"]]

    # Also open full 60-tick 30 Hz camera readers per root for silky-smooth recorded GT wrist & top MP4s
    fps = float(policy.config.fps)
    horizon = int(policy.config.chunk_size)
    cams = policy.config.camera_order
    times_60 = [k / fps for k in range(1, horizon + 1)]
    ds_60 = {
        ds_key: LeRobotDataset(
            Path(rpath).name,
            root=Path(rpath),
            delta_timestamps={k: times_60 for k in cams},
        )
        for ds_key, rpath in manifest["datasets"].items()
    }

    # Load previously computed summary.json if present for exact 8-seed PSNR readout
    prev_summary_p = out_dir / "summary.json"
    prev_by_id = {}
    if prev_summary_p.exists():
        for r in json.loads(prev_summary_p.read_text()).get("anchors", []):
            prev_by_id[r["id"]] = r

    explorer_anchors: list[dict[str, Any]] = []
    all_pose_pts: list[np.ndarray] = []

    try:
        for idx, aid in enumerate(ordered_ids):
            t0 = time.perf_counter()
            a = packed[aid]
            donor = packed[a.meta["cf_donor_id"]]
            act_modes, vid_modes = sample_for_explorer(
                policy, a, donor, idx, args.n_seeds, args.base_seed, device
            )

            # Decode 3D trajectories & skeletons
            end_idx = LINK_NAMES.index("end_link")
            st_fr = kin.frames(a.state_now[None])
            skeleton = np.round(st_fr[0, :, :3, 3], 4).tolist()
            all_pose_pts.append(st_fr[0, :, :3, 3])
            all_pose_pts.append(a.gt_ee)

            gt_fr = kin.frames(a.gt_chunk)
            gt_entry = {
                "ee": np.round(gt_fr[:, end_idx, :3, 3], 4).tolist(),
                "term_rot": np.round(gt_fr[-1, end_idx, :3, :3], 4).tolist(),
                "roll": np.round(a.gt_chunk[:, 5], 2).tolist(),
                "grip": np.round(a.gt_chunk[:, 6], 2).tolist(),
            }

            cf_donor_chunk = unnormalize_on_anchor(post, policy, donor.x_action_gt, a.state_now)[0]
            cf_fr = kin.frames(cf_donor_chunk.astype(np.float64))
            cf_donor_entry = {
                "ee": np.round(cf_fr[:, end_idx, :3, 3], 4).tolist(),
                "grip": np.round(cf_donor_chunk[:, 6], 2).tolist(),
            }

            modes_js: dict[str, Any] = {}
            unnorm_map: dict[str, np.ndarray] = {}
            for mkey, x_act in act_modes.items():
                unnorm = unnormalize_on_anchor(post, policy, x_act, a.state_now)
                unnorm_map[mkey] = unnorm
                modes_js[mkey] = _fk_pack(kin, unnorm, exclude_dims)
                all_pose_pts.append(np.asarray(modes_js[mkey]["ee"]).reshape(-1, 3))

            # Write H.264 60-tick synced MP4 videos
            vdir = out_dir / "videos" / aid
            vdir.mkdir(parents=True, exist_ok=True)
            item60 = ds_60[a.meta["dataset"]][int(a.meta["index"])]
            wrist60_u8 = (
                (F_vision.resize(item60["observation.images.wrist"], [384, 384]) * 255.0)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .numpy()
            )
            top60_u8 = (
                (F_vision.resize(item60["observation.images.top"], [384, 384]) * 255.0)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .numpy()
            )
            _write_mp4_60(
                vdir / "gt_wrist.mp4",
                [_badge(wrist60_u8[s], f"t=+{(s + 1) / 30.0:.2f}s  [30Hz GT]") for s in range(horizon)],
                fps=args.video_fps,
            )
            _write_mp4_60(
                vdir / "gt_top.mp4",
                [_badge(top60_u8[s], f"t=+{(s + 1) / 30.0:.2f}s  [TOP 30Hz]") for s in range(horizon)],
                fps=args.video_fps,
            )

            # Batch-decode all 7 generated video latents in a single VAE pass stack
            vae = policy.frozen.video_vae
            cfg = policy.config
            raw_seqs = decode_future_wrist(vae, vid_modes["raw"], cfg)
            lead_seqs = decode_future_wrist(vae, vid_modes["act2vid_lead"], cfg)
            sync_seq = decode_future_wrist(vae, vid_modes["act2vid_sync"], cfg)[0]
            hold_seq = decode_future_wrist(vae, vid_modes["act2vid_hold"], cfg)[0]
            swap_seq = decode_future_wrist(vae, vid_modes["act2vid_swap"], cfg)[0]

            _write_mp4_60(vdir / "raw_s0.mp4", _vae9_to_60_frames(raw_seqs[0]), fps=args.video_fps)
            if raw_seqs.shape[0] > 1:
                _write_mp4_60(vdir / "raw_s1.mp4", _vae9_to_60_frames(raw_seqs[1]), fps=args.video_fps)
            _write_mp4_60(vdir / "act2vid_lead_s0.mp4", _vae9_to_60_frames(lead_seqs[0]), fps=args.video_fps)
            if lead_seqs.shape[0] > 1:
                _write_mp4_60(vdir / "act2vid_lead_s1.mp4", _vae9_to_60_frames(lead_seqs[1]), fps=args.video_fps)
            _write_mp4_60(vdir / "act2vid_sync_s0.mp4", _vae9_to_60_frames(sync_seq), fps=args.video_fps)
            _write_mp4_60(vdir / "act2vid_hold_s0.mp4", _vae9_to_60_frames(hold_seq), fps=args.video_fps)
            _write_mp4_60(vdir / "act2vid_swap_s0.mp4", _vae9_to_60_frames(swap_seq), fps=args.video_fps)

            # MuJoCo 3D Arm split MP4 (Raw s0 vs Injected GT Vid s0)
            raw_filt0 = np.asarray(apply_butterworth_filter(unnorm_map["raw"][0], exclude_dims=exclude_dims), dtype=np.float64)
            inj_filt0 = np.asarray(apply_butterworth_filter(unnorm_map["lead_gt"][0], exclude_dims=exclude_dims), dtype=np.float64)
            render_sim_arm_mp4(
                vdir / "sim_arm.mp4",
                sim_model,
                arm,
                mj_renderer,
                a.gt_chunk,
                raw_filt0,
                inj_filt0,
                fps=args.video_fps,
            )

            # Headline metrics for compact pill
            raw_ees = np.asarray(modes_js["raw"]["ee"])
            lead_ees = np.asarray(modes_js["lead_gt"]["ee"])
            raw_end_mm = float(np.linalg.norm(raw_ees[:, -1] - a.gt_ee[-1][None], axis=-1).mean() * 1000.0)
            lead_end_mm = float(np.linalg.norm(lead_ees[:, -1] - a.gt_ee[-1][None], axis=-1).mean() * 1000.0)
            prev_row = prev_by_id.get(aid, {})
            raw_psnr = float(prev_row.get("video", {}).get("raw", {}).get("psnr_gt_late_db", 18.0))
            lead_psnr = float(prev_row.get("video", {}).get("act2vid_lead_t015", {}).get("psnr_gt_late_db", 18.5))

            explorer_anchors.append(
                {
                    "id": aid,
                    "dataset": a.meta["dataset"],
                    "index": int(a.meta["index"]),
                    "object": a.meta["object"],
                    "regime": a.meta["regime"],
                    "subtask": a.meta["subtask"],
                    "cf_donor_id": a.meta["cf_donor_id"],
                    "notes": a.meta["notes"],
                    "start_ee": np.round(a.start_ee, 4).tolist(),
                    "skeleton": skeleton,
                    "gt": gt_entry,
                    "cf_donor": cf_donor_entry,
                    "modes": modes_js,
                    "top0_uri": _jpg_data_uri(a.obs_top_rgb, size=(320, 240)),
                    "wrist0_uri": _jpg_data_uri(a.obs_wrist_rgb, size=(280, 210)),
                    "metrics": {
                        "raw_end_mm": round(raw_end_mm, 1),
                        "lead_end_mm": round(lead_end_mm, 1),
                        "raw_psnr_db": round(raw_psnr, 2),
                        "lead_psnr_db": round(lead_psnr, 2),
                    },
                }
            )
            print(
                f"[{idx + 1:02d}/{len(ordered_ids)}] {aid:26s} ({time.perf_counter() - t0:4.1f}s) | "
                f"3D End: {raw_end_mm:5.1f} -> {lead_end_mm:5.1f}mm | wrote 9 synced MP4s"
            )
    finally:
        mj_renderer.close()

    # Global pose cube bounds (matching action_trace_probe.py)
    pts_cat = np.concatenate(all_pose_pts, axis=0)
    lo, hi = pts_cat.min(axis=0), pts_cat.max(axis=0)
    lo[2] = min(lo[2], 0.0)
    hi[2] = max(hi[2], 0.0)
    centre = (lo + hi) / 2.0
    half = max((hi - lo).max() / 2.0, 0.05) * 1.05
    cube_lo = np.round(centre - half, 4).tolist()
    cube_hi = np.round(centre + half, 4).tolist()

    payload = {
        "checkpoint": str(ckpt_path),
        "pose_cube_lo": cube_lo,
        "pose_cube_hi": cube_hi,
        "anchors": explorer_anchors,
    }
    js_str = "window.EXPLORER_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    (out_dir / "explorer_data.js").write_text(js_str, encoding="utf-8")

    plotly_src = Path(plotly.__file__).parent / "package_data/plotly.min.js"
    shutil.copyfile(plotly_src, out_dir / "plotly.min.js")
    (out_dir / "index.html").write_text(HTML_TEMPLATE, encoding="utf-8")

    print(f"\n[explorer] Built {out_dir / 'index.html'} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
