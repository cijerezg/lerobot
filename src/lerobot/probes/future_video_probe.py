"""Future Video + Sim Arm probe: predicted future video, MuJoCo arm motion, and train-vs-val video fit.

For ``flux3_rl`` policies that jointly denoise future video latents and action chunks, this probe
evaluates anchored rollouts on both **held-out (``val``)** and **training (``train``)** splits:

1. **In-process DiT + Video VAE pass** (reusing ``rl_offline``'s already-loaded policy on GPU):
   draws ``future_video_n_seeds`` independent seeded samples per anchor, decodes the predicted
   Video VAE latents into RGB frames, and scores pixel-space future-video fidelity against both
   the ground-truth strided future frames and a **static hold-$t{=}0$ baseline** (repeating the
   current observation frame):

       $$\\mathrm{skill}_{\\mathrm{video}} = 1 - \\frac{\\mathrm{MSE}(\\hat{v}, v_{\\mathrm{GT}})}{\\mathrm{MSE}(v_{t=0}, v_{\\mathrm{GT}})}$$

   Positive values mean predicted future frames capture real upcoming motion beyond copying the
   current camera view; comparing ``train`` against ``val`` shows whether future-video generation
   memorises training scenes or generalises to held-out rollouts.

2. **Isolated MuJoCo + MP4 subprocess** (``--render-pack``): poses (or steps under ``--execute``)
   the MuJoCo reBot arm on ground-truth and per-seed predicted chunks alongside the recorded and
   predicted future video rows and 7-DOF joint strip, keeping ``mujoco`` and ``EGL`` out of the
   training process.

Outputs under ``<validation_step>/future_video/``:
  - ``train_vs_val_video.png`` — overview comparing decoded video MSE, motion skill vs static hold,
    PSNR, and action-vs-video error across ``train`` and ``val`` anchors
  - ``val/ep<EE>_frame<FFFF>.mp4`` — held-out future video + MuJoCo sim arm clips
  - ``train/<source>_ep<EE>_frame<FFFF>.mp4`` — training future video + MuJoCo sim arm clips
  - ``summary.json`` and ``index.json`` — manifest and headline metrics for ``view_probes`` / ``compare_probes``

Registered probe: enable with ``probe_parameters.enable_future_video``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lerobot.configs import parser
from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.probes.manifest import Metric, Panel, write_index
from lerobot.probes.utils import (
    action_inspector_sample_seed,
    joint_names_for_dim,
    load_probe_dataset,
    makedirs,
    register_config_choices,
    sample_multi_source_anchors,
)


@dataclass
class FutureVideoProbeConfig(TrainRLServerPipelineConfig):
    """Tunables live under ``cfg.probe_parameters`` (the ``future_video_*`` fields)."""

TITLE_H = 40
TRAIN_COLOR = "#457B9D"
VAL_COLOR = "#E63946"


def _sem(values: np.ndarray) -> float:
    return float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0


def _gap_z(val: np.ndarray, train: np.ndarray) -> float:
    spread = float(np.hypot(_sem(val), _sem(train)))
    return float((val.mean() - train.mean()) / spread) if spread > 0 else 0.0


def _to_uint8_video(tensor_cthw: torch.Tensor) -> np.ndarray:
    """Convert a ``(3, T, H, W)`` tensor in ``[-1, 1]`` to ``uint8 (T, H, W, 3)``."""
    return ((tensor_cthw.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()


def score_decoded_video(
    pred_videos: list[torch.Tensor],
    gt_strided: torch.Tensor,
    obs_frame_t0: torch.Tensor,
) -> dict[str, float]:
    """Score decoded future video samples against ground-truth strided frames and static $t=0$ hold.

    All inputs are float tensors in ``[-1, 1]``:
      - ``pred_videos``: list of $K$ tensors, each ``(3, T_vid, H, W)``
      - ``gt_strided``: ``(3, T_vid, H, W)`` ground-truth future frames at the VAE's strided times
      - ``obs_frame_t0``: ``(3, 1, H, W)`` or ``(3, H, W)`` current observation frame at $t=0$
    Metrics are computed in ``[0, 1]`` RGB units so PSNR uses peak $= 1.0$.
    """
    if not pred_videos:
        raise ValueError("score_decoded_video requires at least one predicted video sample.")
    n_vid = min(int(gt_strided.shape[1]), *(int(v.shape[1]) for v in pred_videos))
    gt_01 = ((gt_strided[:, :n_vid].float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
    preds_01 = torch.stack(
        [((v[:, :n_vid].float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu() for v in pred_videos], dim=0
    )  # (K, 3, n_vid, H, W)
    if obs_frame_t0.ndim == 3:
        obs_frame_t0 = obs_frame_t0[:, None]
    hold_01 = ((obs_frame_t0[:, :1].float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu().expand_as(gt_01)

    per_seed_mse = (preds_01 - gt_01[None]).square().mean(dim=(1, 2, 3, 4))
    best_mse = float(per_seed_mse.min().item())
    sample0_mse = float(per_seed_mse[0].item())
    mean_pred = preds_01.mean(dim=0)
    mean_mse = float((mean_pred - gt_01).square().mean().item())
    hold_mse = float((hold_01 - gt_01).square().mean().item())
    psnr_db = float(-10.0 * math.log10(max(mean_mse, 1e-10)))
    best_psnr_db = float(-10.0 * math.log10(max(best_mse, 1e-10)))
    skill_vs_static = float(1.0 - mean_mse / max(hold_mse, 1e-6))
    seed_std = float(preds_01.std(dim=0, unbiased=True).mean().item()) if len(pred_videos) > 1 else 0.0

    return {
        "n_vae_frames": int(n_vid),
        "video_rgb_mse": mean_mse,
        "video_rgb_mse_best": best_mse,
        "video_rgb_mse_sample0": sample0_mse,
        "video_hold_rgb_mse": hold_mse,
        "video_psnr_db": psnr_db,
        "video_psnr_best_db": best_psnr_db,
        "video_skill_vs_static": skill_vs_static,
        "video_seed_std": seed_std,
    }


def _short_source_map(cfg) -> dict[str, str]:
    """Map normalized dataset root paths (and basenames) to compact ``dataset.sources`` names."""
    mapping: dict[str, str] = {}
    sources = getattr(getattr(cfg, "dataset", None), "sources", None) or []
    for src in sources:
        root = getattr(src, "root", None) if not isinstance(src, dict) else src.get("root")
        name = getattr(src, "name", None) if not isinstance(src, dict) else src.get("name")
        if root and name:
            norm = os.path.normpath(str(root))
            mapping[norm] = str(name)
            mapping[os.path.basename(norm)] = str(name)
    return mapping


def _short_label(src_name: str, root_path: str, mapping: dict[str, str]) -> str:
    for candidate in (os.path.normpath(root_path), os.path.basename(os.path.normpath(root_path)), src_name):
        if candidate in mapping:
            return mapping[candidate]
    base = os.path.basename(os.path.normpath(src_name))
    return base[:20] if base else "train"


class _RootWindowCache:
    """Per-root cached state/command windows and strided-future LeRobotDataset views."""

    def __init__(self, policy_cfg, video_backend: str | None):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.rl.flux3 import windows
        from lerobot.utils.constants import ACTION

        self._policy_cfg = policy_cfg
        self._video_backend = video_backend
        self._LeRobotDataset = LeRobotDataset
        self._windows = windows
        self._action_key = ACTION
        self._entries: dict[str, dict] = {}

    def get(self, root: Path) -> dict:
        key = str(root.resolve())
        if key in self._entries:
            return self._entries[key]
        cfg = self._policy_cfg
        fps = float(cfg.fps)
        horizon = int(cfg.chunk_size)
        cameras = cfg.camera_order
        times = [offset / fps for offset in cfg.image_obs_offsets] + [k / fps for k in range(1, horizon + 1)]
        ds = self._LeRobotDataset(
            root.name,
            root=root,
            delta_timestamps={cam: times for cam in cameras},
            video_backend=self._video_backend,
        )
        inc_vel = bool(getattr(cfg, "include_velocity", True))
        table = self._windows.read_frames(root, include_velocity=inc_vel)
        all_states = self._windows.states(table, include_velocity=inc_vel)
        states = self._windows.windows(all_states, table, cfg.obs_offsets)
        raw_actions = np.stack(table[self._action_key]).astype(np.float32)
        commands = self._windows.windows(raw_actions, table, range(-cfg.n_obs_steps, 0))
        gt_chunks = self._windows.windows(raw_actions, table, range(0, horizon))
        measured_chunks = self._windows.windows(all_states[:, : cfg.action_dim], table, range(1, horizon + 1))
        speeds = self._windows.speed_levels(root, len(table))
        has_quality = (root / "meta/quality_level.parquet").exists() or (root / "meta/quality_high.parquet").exists()
        qualities = self._windows.quality_levels(root, len(table)) if has_quality else None
        has_motion = (root / "meta/motion_level.parquet").exists()
        motions = self._windows.motion_levels(root, len(table)) if has_motion else None
        subtask_file = root / "meta/subtask_windows.json"
        steps = (
            [
                window
                for episode in json.loads(subtask_file.read_text())["episodes"].values()
                for window in episode
            ]
            if subtask_file.exists()
            else []
        )
        entry = {
            "dataset": ds,
            "table": table,
            "states": states,
            "commands": commands,
            "gt_chunks": gt_chunks,
            "measured_chunks": measured_chunks,
            "speeds": speeds,
            "qualities": qualities,
            "motions": motions,
            "steps": steps,
        }
        self._entries[key] = entry
        return entry


def summarize_splits(val_anchors: list[dict], train_anchors: list[dict]) -> dict:
    """Aggregate per-split future-video + sim-arm metrics and train-vs-val generalization gaps."""

    def _agg(rows: list[dict]) -> dict | None:
        if not rows:
            return None

        def _col(k: str) -> np.ndarray:
            return np.asarray([r[k] for r in rows if r.get(k) is not None], dtype=np.float64)

        out: dict[str, float | int] = {"n_anchors": len(rows)}
        for key in (
            "video_rgb_mse",
            "video_rgb_mse_best",
            "video_hold_rgb_mse",
            "video_psnr_db",
            "video_psnr_best_db",
            "video_skill_vs_static",
            "video_seed_std",
            "ee_err_best_mm",
            "ee_err_sample0_mm",
            "final_spread_mm",
            "max_lag_mm",
        ):
            vals = _col(key)
            if vals.size:
                out[key] = float(vals.mean())
                out[f"{key}_sem"] = _sem(vals)
        contacts = _col("any_contact")
        if contacts.size:
            out["contact_anchor_fraction"] = float(contacts.mean())
        return out

    val_primary = [r for r in val_anchors if not r.get("mistake", False)]
    train_primary = [r for r in train_anchors if not r.get("mistake", False)]
    val_summary = _agg(val_primary)
    train_summary = _agg(train_primary)

    summary: dict = {
        "val": val_summary,
        "train": train_summary,
        "anchors": val_anchors + train_anchors,
    }
    if val_summary and train_summary:
        val_mse = np.asarray([r["video_rgb_mse"] for r in val_primary], dtype=np.float64)
        train_mse = np.asarray([r["video_rgb_mse"] for r in train_primary], dtype=np.float64)
        t_mean = float(train_mse.mean())
        summary["video_mse_gap"] = float(val_mse.mean() - t_mean)
        summary["video_mse_ratio"] = float(val_mse.mean() / t_mean) if t_mean > 1e-12 else None
        summary["video_mse_gap_z"] = _gap_z(val_mse, train_mse)
        summary["video_psnr_gap_db"] = float(train_summary["video_psnr_db"] - val_summary["video_psnr_db"])
        summary["video_skill_gap"] = float(
            train_summary["video_skill_vs_static"] - val_summary["video_skill_vs_static"]
        )
        if "ee_err_best_mm" in val_summary and "ee_err_best_mm" in train_summary:
            summary["ee_err_gap_mm"] = float(val_summary["ee_err_best_mm"] - train_summary["ee_err_best_mm"])
    return summary


def render_train_vs_val_video_plot(summary: dict, output_dir: str) -> bool:
    """Render ``train_vs_val_video.png`` comparing future-video and sim-arm fit across splits."""
    val_s = summary.get("val")
    if not val_s:
        return False
    train_s = summary.get("train")
    anchors = [a for a in summary.get("anchors", []) if not a.get("mistake", False)]
    val_rows = [a for a in anchors if a["split"] == "val"]
    train_rows = [a for a in anchors if a["split"] == "train"]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), constrained_layout=True)

    # Panel 0: Decoded RGB MSE vs static hold baseline
    splits_present = [("train", train_s, TRAIN_COLOR), ("val", val_s, VAL_COLOR)]
    splits_present = [(name, s, col) for name, s, col in splits_present if s is not None]
    xs = np.arange(len(splits_present))
    for idx, (name, s, col) in enumerate(splits_present):
        axes[0].errorbar(
            [idx - 0.08],
            [s["video_rgb_mse"]],
            yerr=[s.get("video_rgb_mse_sem", 0.0)],
            fmt="o",
            color=col,
            capsize=4,
            markersize=8,
            label=f"{name} mean pred (n={s['n_anchors']})",
        )
        axes[0].scatter([idx + 0.08], [s["video_rgb_mse_best"]], marker="D", s=42, color=col, alpha=0.8)
        axes[0].hlines(
            s["video_hold_rgb_mse"], idx - 0.25, idx + 0.25, colors=col, linestyles=":", linewidth=1.4
        )
    axes[0].set_xticks(xs, [name for name, _, _ in splits_present])
    axes[0].set_ylabel("decoded RGB MSE in [0, 1] (dotted = freeze t=0)")
    gap_note = (
        f" (ratio {summary['video_mse_ratio']:.2f}x, z={summary['video_mse_gap_z']:+.1f})"
        if summary.get("video_mse_ratio") is not None
        else ""
    )
    axes[0].set_title(f"Decoded future video MSE{gap_note}")
    axes[0].legend(fontsize=8, loc="best")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 1: Motion skill vs static frame & PSNR
    ax1 = axes[1]
    width = 0.34
    skill_vals = [s["video_skill_vs_static"] for _, s, _ in splits_present]
    skill_sems = [s.get("video_skill_vs_static_sem", 0.0) for _, s, _ in splits_present]
    cols = [col for _, _, col in splits_present]
    ax1.bar(xs, skill_vals, width=width, yerr=skill_sems, capsize=4, color=cols, alpha=0.85)
    ax1.axhline(0.0, color="#666", linestyle=":", linewidth=1.1)
    ax1.set_xticks(xs, [f"{name}\n({s['video_psnr_db']:.1f} dB)" for name, s, _ in splits_present])
    ax1.set_ylabel("video motion skill  1 − MSE / MSE(static t=0)")
    ax1.set_title("Does predicted video beat holding t=0 static?")
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Per-anchor video MSE vs best-seed sim EE error
    for rows, col, label in ((train_rows, TRAIN_COLOR, "train"), (val_rows, VAL_COLOR, "val")):
        if not rows:
            continue
        vx = [r["video_rgb_mse"] for r in rows]
        ey = [r.get("ee_err_best_mm", 0.0) for r in rows]
        axes[2].scatter(vx, ey, color=col, s=48, alpha=0.8, edgecolors="white", linewidth=0.6, label=label)
    axes[2].set_xlabel("decoded future video RGB MSE (↓)")
    axes[2].set_ylabel("best-seed MuJoCo EE endpoint error vs GT (mm, ↓)")
    axes[2].set_title("Per-anchor video error vs sim arm error")
    axes[2].legend(fontsize=8, loc="best")
    axes[2].grid(alpha=0.25)

    fig.suptitle(
        "Future Video + Sim Arm — Train vs Held-Out Generalisation",
        fontweight="bold",
    )
    fig.savefig(os.path.join(output_dir, "train_vs_val_video.png"), dpi=160)
    plt.close(fig)
    return True


def _write_manifest(summary: dict, output_dir: str, *, execute: bool = False) -> dict:
    how = (
        "Row 0 shows the recorded future video beside the MuJoCo reBot arm posed on the ground-truth "
        "command chunk (grey). Rows 1..K show each flow sample's decoded Video VAE prediction beside "
        "the MuJoCo arm posed on that sample's smoothed action chunk (with the GT grey end-effector "
        "ribbon kept for reference). Bottom: 7-DOF joint + gripper trajectories with a live cursor."
    )
    if execute:
        how += (
            " Physics is enabled: the arm renders achieved MuJoCo position-actuator motion, with "
            "table-contact ticks and peak tracking lag badged on each row."
        )

    panels: list[Panel] = [
        Panel(
            "train_vs_val_video.png",
            "Train vs held-out decoded future-video & sim-arm fit",
            how="Left: decoded Video VAE RGB MSE against ground truth on train vs val (diamonds = best seed, dotted = static t=0 baseline). Middle: fraction of static-frame error removed by the predicted video, with mean PSNR. Right: per-anchor video MSE against MuJoCo end-effector error.",
            primary=True,
        )
    ]
    for i, a in enumerate(summary.get("anchors", [])):
        split = a["split"]
        mistake_note = ' ("Mistakes are made.")' if a.get("mistake") else ""
        src_part = f"{a['short_source']} · " if split == "train" else ""
        panels.append(
            Panel(
                a["file"],
                f"{split} · {src_part}ep {a['episode']} frame {a['frame']}: {a['subtask'] or 'task'}{mistake_note} "
                f"(PSNR {a['video_psnr_db']:.1f} dB, EE {a.get('ee_err_best_mm', 0.0):.0f} mm)",
                how=how,
                primary=(split == "val" and not a.get("mistake") and i < 2),
            )
        )

    metrics = [
        Metric(
            "val.video_rgb_mse",
            "Decoded future video MSE (val)",
            good="low",
            fmt=5,
            primary=True,
            trend=True,
            note="Pixel-space MSE in [0, 1] between the mean of K decoded Video VAE predictions and the strided ground-truth future frames on held-out anchors.",
        ),
        Metric(
            "train.video_rgb_mse",
            "Decoded future video MSE (train)",
            good="low",
            fmt=5,
            primary=True,
            trend=True,
            note="Same decoded Video VAE RGB MSE on sampled training anchors across all training sources.",
        ),
        Metric(
            "video_mse_ratio",
            "Decoded video val/train MSE ratio",
            good="low",
            fmt=3,
            baseline=1.0,
            primary=True,
            trend=True,
            note="Held-out decoded video RGB MSE divided by training decoded video RGB MSE. Above 1 means sharper/closer future video on training clips than held-out clips.",
        ),
        Metric(
            "video_mse_gap_z",
            "Decoded video val−train gap (standard errors)",
            good="low",
            fmt=1,
            baseline=0.0,
            warn=2.0,
            bad=5.0,
            primary=True,
            trend=True,
            note="Pooled-SEM z-score of (val decoded video MSE − train decoded video MSE).",
        ),
        Metric(
            "val.video_skill_vs_static",
            "Video motion skill vs static t=0 (val)",
            good="high",
            fmt=3,
            baseline=0.0,
            bad=0.0,
            primary=True,
            trend=True,
            note="1 − MSE(predicted, GT) / MSE(static t=0, GT) on held-out anchors. 0 means no better than freezing the current camera image; positive means genuine future motion prediction.",
        ),
        Metric(
            "train.video_skill_vs_static",
            "Video motion skill vs static t=0 (train)",
            good="high",
            fmt=3,
            baseline=0.0,
            note="Same motion skill against static t=0 on training anchors.",
        ),
        Metric(
            "val.video_psnr_db",
            "Future video PSNR (val, dB)",
            good="high",
            fmt=2,
            note="Peak signal-to-noise ratio (dB) of decoded future video on held-out anchors.",
        ),
        Metric(
            "train.video_psnr_db",
            "Future video PSNR (train, dB)",
            good="high",
            fmt=2,
            note="Peak signal-to-noise ratio (dB) of decoded future video on training anchors.",
        ),
        Metric(
            "val.ee_err_best_mm",
            "Best-seed sim EE endpoint error (val, mm)",
            good="low",
            fmt=1,
            primary=True,
            note="Closest flow sample's chunk-end MuJoCo end-effector distance to ground truth on held-out anchors (mm).",
        ),
        Metric(
            "train.ee_err_best_mm",
            "Best-seed sim EE endpoint error (train, mm)",
            good="low",
            fmt=1,
            note="Same best-seed chunk-end MuJoCo end-effector distance on training anchors (mm).",
        ),
        Metric(
            "val.final_spread_mm",
            "Sim EE multimodal spread (val, mm)",
            good="none",
            fmt=1,
            note="Max pairwise chunk-end distance across the K seeds on held-out anchors (mm).",
        ),
        Metric("val.n_anchors", "Val anchors rendered", good="none", fmt=0),
        Metric("train.n_anchors", "Train anchors rendered", good="none", fmt=0),
    ]
    return write_index(
        output_dir,
        sys.modules[__name__],
        title="Future Video",
        group="Actions",
        claim="What future camera view and MuJoCo arm motion does the policy imagine on held-out vs training states?",
        summary=summary,
        metrics=metrics,
        panels=panels,
        see_also=["objective", "action_trace"],
    )


def run(adapter, dataset, cfg, output_dir: str, train_dataset=None) -> dict | None:
    """Probe entry point called by ``rl_offline`` or standalone CLI."""
    makedirs(output_dir)
    policy = getattr(adapter, "_policy", None)
    policy_cfg = cfg.policy
    if policy is None or not hasattr(policy, "frozen") or getattr(policy.frozen, "video_vae", None) is None:
        logging.info("[future_video] policy has no Video VAE; skipping future_video probe.")
        return _write_manifest({"val": None, "train": None, "anchors": []}, output_dir)

    from einops import rearrange
    import torchvision.transforms.functional as F_vision

    from lerobot.policies.flux3.f3 import packing, sampling
    from lerobot.policies.flux3.wrist_depth import wrist_depth_observation_key
    from lerobot.rl.flux3.inference import COMMAND_HISTORY
    from lerobot.rl.flux3.rl_flux3 import MOTION_LEVELS, QUALITY_LEVELS, SPEED_LEVELS, render_caption
    from lerobot.rl.flux3.wrist_depth_data import (
        load_causal_wrist_depth_png,
        load_causal_wrist_depth_window,
        wrist_depth_role,
    )
    from lerobot.utils.action_smoothing import apply_butterworth_filter
    from lerobot.utils.constants import OBS_STATE

    p = cfg.probe_parameters
    preprocessor = adapter._preprocessor
    postprocessor = adapter._postprocessor
    device = adapter._device
    vae = policy.frozen.video_vae

    cameras = policy_cfg.camera_order
    fut_cams = policy_cfg.future_camera_order
    fut_layout = "single" if len(fut_cams) == 1 else policy_cfg.camera_layout
    fps = float(policy_cfg.fps)
    horizon = int(policy_cfg.chunk_size)
    stride = int(policy_cfg.future_video_stride)
    img_stride = int(getattr(policy_cfg, "image_stride", 1))
    canvas_hw = tuple(
        policy_cfg.future_canvas_hw
        or (
            (policy_cfg.canvas_hw[0], policy_cfg.canvas_hw[1] // len(cameras))
            if len(fut_cams) == 1 and len(cameras) > 1
            else policy_cfg.canvas_hw
        )
    )
    exclude_dims = tuple(getattr(policy_cfg, "delta_absolute_dims", ()))
    n_target = max(int(getattr(p, "future_video_n_frames", 12)), 1)
    n_seeds = max(int(getattr(p, "future_video_n_seeds", 3)), 1)
    include_train = bool(train_dataset is not None and getattr(p, "future_video_include_train", True))
    include_mistake = bool(getattr(p, "future_video_include_mistake", False))
    execute_sim = bool(getattr(p, "future_video_execute", False))
    substeps = int(getattr(p, "future_video_substeps", 17))
    time_scale = float(getattr(p, "future_video_time_scale", 2.0))
    table_z = float(getattr(p, "trace_table_z", 0.0))

    val_items = sample_multi_source_anchors(
        [("val", dataset)],
        n_total=n_target,
        seed=int(p.random_seed),
        stride=img_stride,
        min_tail_frames=horizon,
        explicit=getattr(p, "future_video_frames", None),
    )
    train_items: list[tuple[str, object, int, int, int]] = []
    if include_train:
        from lerobot.probes.actions import reference_datasets

        train_sources = reference_datasets(cfg, train_dataset)
        train_items = sample_multi_source_anchors(
            train_sources,
            n_total=n_target,
            seed=int(p.random_seed) + 20_011,
            stride=img_stride,
            min_tail_frames=horizon,
            explicit=getattr(p, "future_video_train_frames", None),
        )

    short_map = _short_source_map(cfg)
    cache = _RootWindowCache(policy_cfg, getattr(getattr(cfg, "dataset", None), "video_backend", None))

    denoised: dict[str, torch.Tensor] = {}
    orig_unipc = sampling.cosmos_unipc_order2
    orig_euler = sampling.euler
    orig_seed = int(policy_cfg.inference_seed)

    def _keep_unipc(*a, **kw):
        out = orig_unipc(*a, **kw)
        denoised["x_video"] = out["x_video"]
        return out

    def _keep_euler(*a, **kw):
        out = orig_euler(*a, **kw)
        denoised["x_video"] = out["x_video"]
        return out

    sampling.cosmos_unipc_order2 = _keep_unipc
    sampling.euler = _keep_euler
    adapter._set_probe_cuda_graph_enabled(False)

    anchor_Specs: list[dict] = []
    try:
        with tempfile.TemporaryDirectory(prefix="future_vid_pack_") as pack_dir:
            pack_index: list[dict] = []
            mistake_flags = (False, True) if include_mistake else (False,)

            for split, items in (("val", val_items), ("train", train_items)):
                for src_name, ds, ep_idx, fr_idx, global_idx in items:
                    root_path = Path(ds.root)
                    entry = cache.get(root_path)
                    item = entry["dataset"][int(global_idx)]
                    subtask = next(
                        (w["subtask"] for w in entry["steps"] if w["from_index"] <= global_idx < w["to_index"]),
                        "",
                    )
                    speed_idx = int(entry["speeds"][global_idx])
                    speed_str = SPEED_LEVELS[speed_idx] if 0 <= speed_idx < len(SPEED_LEVELS) else str(policy_cfg.eval_speed)

                    views = {
                        cam: F_vision.resize(item[cam], list(policy_cfg.image_storage_size))
                        for cam in cameras
                    }
                    n_img_obs = int(policy_cfg.n_image_obs_steps)
                    base_batch: dict = {
                        cam: views[cam][None, :n_img_obs] for cam in cameras
                    }
                    base_batch[OBS_STATE] = torch.as_tensor(entry["states"][global_idx])[None]
                    base_batch[COMMAND_HISTORY] = torch.as_tensor(entry["commands"][global_idx])[None]
                    if getattr(policy_cfg, "use_wrist_depth", False):
                        role = wrist_depth_role(policy_cfg)
                        if policy_cfg.n_wrist_depth_steps > 1:
                            raw_d = load_causal_wrist_depth_window(
                                root_path,
                                int(ep_idx),
                                int(fr_idx),
                                policy_cfg.wrist_depth_offsets,
                                depth_role=role,
                            )
                        else:
                            raw_d = load_causal_wrist_depth_png(
                                root_path, int(ep_idx), int(fr_idx), depth_role=role
                            )
                        base_batch[wrist_depth_observation_key(policy_cfg)] = torch.from_numpy(
                            raw_d.astype(np.float32)
                        )[None]

                    with torch.no_grad():
                        obs_t0_canvas = packing.materialize_video(
                            torch.stack([views[cam][n_img_obs - 1 : n_img_obs] for cam in fut_cams]),
                            None,
                            device,
                            layout=fut_layout,
                            canvas_hw=canvas_hw,
                        )
                        recorded_full = packing.materialize_video(
                            torch.stack([views[cam][n_img_obs : n_img_obs + horizon] for cam in fut_cams]),
                            None,
                            device,
                            layout=fut_layout,
                            canvas_hw=canvas_hw,
                        )
                    rec_uint8 = _to_uint8_video(recorded_full)
                    short_src = _short_label(src_name, str(root_path), short_map)
                    seed_offset = int(zlib.crc32(short_src.encode("utf-8")) % 100_000) if split == "train" else 0
                    seeds = [
                        action_inspector_sample_seed(int(p.random_seed) + seed_offset, int(global_idx), k)
                        for k in range(n_seeds)
                    ]

                    inc_qual = bool(getattr(policy_cfg, "caption_include_quality", False))
                    inc_spd = bool(getattr(policy_cfg, "caption_include_speed", True))
                    inc_mot = bool(getattr(policy_cfg, "caption_include_motion", False))
                    qual_arr = entry["qualities"]
                    qual_val = (
                        (
                            QUALITY_LEVELS[int(qual_arr[global_idx])]
                            if qual_arr is not None
                            else str(getattr(policy_cfg, "eval_quality", "high"))
                        )
                        if inc_qual
                        else None
                    )
                    mot_arr = entry.get("motions")
                    mot_val = (
                        (
                            MOTION_LEVELS[int(mot_arr[global_idx])]
                            if (mot_arr is not None and 0 <= int(mot_arr[global_idx]) < len(MOTION_LEVELS))
                            else str(getattr(policy_cfg, "eval_motion", "neutral"))
                        )
                        if inc_mot
                        else None
                    )
                    for mistake_flag in mistake_flags:
                        q_for_cap = "bad" if (inc_qual and mistake_flag) else qual_val
                        caption = render_caption(
                            item["task"],
                            subtask,
                            mistake_flag,
                            speed_str,
                            quality=q_for_cap,
                            include_speed=inc_spd,
                            motion=mot_val,
                        )
                        batch = dict(base_batch)
                        batch["task"] = [caption]

                        pred_decoded: list[torch.Tensor] = []
                        pred_chunks: list[np.ndarray] = []
                        h_lat, w_lat = policy_cfg.future_latent_hw
                        with torch.no_grad():
                            for s_val in seeds:
                                policy_cfg.inference_seed = int(s_val)
                                action_noise, video_noise, torque_noise = None, None, None
                                if hasattr(adapter, "flow_noise_like"):
                                    combined = adapter.flow_noise_like(1, int(s_val))
                                    if hasattr(adapter, "_split_noise_all"):
                                        action_noise, video_noise, torque_noise = adapter._split_noise_all(combined)
                                    elif hasattr(adapter, "_split_noise"):
                                        action_noise, video_noise = adapter._split_noise(combined)
                                norm_actions = policy.predict_action_chunk(
                                    preprocessor(dict(batch)),
                                    noise=action_noise,
                                    video_noise=video_noise,
                                    torque_noise=torque_noise,
                                )
                                unnorm = postprocessor(norm_actions)[0].float().cpu().numpy()
                                pred_chunks.append(
                                    np.asarray(
                                        apply_butterworth_filter(unnorm, exclude_dims=exclude_dims),
                                        dtype=np.float64,
                                    )
                                )
                                latent = rearrange(
                                    denoised["x_video"], "b (t h w) c -> b c t h w", h=h_lat, w=w_lat
                                )
                                t_lat = int(latent.shape[2])
                                if 1 < t_lat < 5:
                                    latent = torch.cat(
                                        [latent, latent[:, :, -1:].expand(-1, -1, 5 - t_lat, -1, -1)], dim=2
                                    )
                                decoded = vae.decode(latent.to(device, torch.bfloat16))[0].float()
                                if 1 < t_lat < 5:
                                    decoded = decoded[:, : 1 + 4 * (t_lat - 1)]
                                pred_decoded.append(decoded.cpu())

                        n_vid = int(pred_decoded[0].shape[1])
                        gt_strided = recorded_full[:, : n_vid * stride : stride][:, :n_vid].cpu()
                        v_metrics = score_decoded_video(pred_decoded, gt_strided, obs_t0_canvas.cpu())
                        pred_uint8 = np.stack([_to_uint8_video(v) for v in pred_decoded], axis=0)

                        suffix = "_mistake" if mistake_flag else ""
                        rel_file = (
                            f"val/ep{int(ep_idx):02d}_frame{int(fr_idx):04d}{suffix}.mp4"
                            if split == "val"
                            else f"train/{short_src}_ep{int(ep_idx):02d}_frame{int(fr_idx):04d}{suffix}.mp4"
                        )
                        item_id = len(pack_index)
                        npz_path = os.path.join(pack_dir, f"item_{item_id:04d}.npz")
                        np.savez(
                            npz_path,
                            rec_frames=rec_uint8,
                            pred_frames=pred_uint8,
                            gt_chunk=np.asarray(entry["gt_chunks"][global_idx], dtype=np.float64),
                            measured_chunk=np.asarray(entry["measured_chunks"][global_idx], dtype=np.float64),
                            state_now=np.asarray(
                                entry["states"][global_idx, -1, : policy_cfg.action_dim], dtype=np.float64
                            ),
                            pred_chunks=np.stack(pred_chunks, axis=0),
                        )
                        meta = {
                            "id": item_id,
                            "npz": f"item_{item_id:04d}.npz",
                            "file": rel_file,
                            "split": split,
                            "source": src_name,
                            "short_source": short_src,
                            "episode": int(ep_idx),
                            "frame": int(fr_idx),
                            "global_idx": int(global_idx),
                            "subtask": subtask,
                            "caption": caption,
                            "mistake": bool(mistake_flag),
                            "seed_labels": list(range(n_seeds)),
                            **v_metrics,
                        }
                        pack_index.append(meta)

            pack_manifest = {
                "fps": fps,
                "horizon": horizon,
                "stride": stride,
                "canvas_hw": list(canvas_hw),
                "action_dim": int(policy_cfg.action_dim),
                "future_cameras": list(fut_cams),
                "execute": execute_sim,
                "substeps": substeps,
                "time_scale": time_scale,
                "table_z": table_z,
                "items": pack_index,
            }
            manifest_file = os.path.join(pack_dir, "pack.json")
            with open(manifest_file, "w") as f:
                json.dump(pack_manifest, f)

            if pack_index:
                env = os.environ.copy()
                env.setdefault("MUJOCO_GL", "egl")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "lerobot.probes.future_video_probe",
                        "--render-pack",
                        manifest_file,
                        "--out",
                        output_dir,
                    ],
                    check=True,
                    env=env,
                )
                with open(os.path.join(pack_dir, "render_metrics.json")) as f:
                    sim_by_id = {int(k): v for k, v in json.load(f).items()}
                for meta in pack_index:
                    meta.update(sim_by_id.get(meta["id"], {}))
            anchor_Specs = [{k: v for k, v in m.items() if k not in ("id", "npz")} for m in pack_index]
    finally:
        sampling.cosmos_unipc_order2 = orig_unipc
        sampling.euler = orig_euler
        policy_cfg.inference_seed = orig_seed
        adapter._restore_probe_cuda_graph_enabled()

    val_rows = [a for a in anchor_Specs if a["split"] == "val"]
    train_rows = [a for a in anchor_Specs if a["split"] == "train"]
    summary = summarize_splits(val_rows, train_rows)
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    render_train_vs_val_video_plot(summary, output_dir)
    _write_manifest(summary, output_dir, execute=execute_sim)

    if summary.get("val"):
        v_s = summary["val"]
        t_s = summary.get("train")
        msg = (
            f"[future_video] val mse={v_s['video_rgb_mse']:.5f} psnr={v_s['video_psnr_db']:.2f}dB "
            f"skill={v_s['video_skill_vs_static']:+.3f} ee={v_s.get('ee_err_best_mm', 0.0):.1f}mm"
        )
        if t_s:
            msg += (
                f"  |  train mse={t_s['video_rgb_mse']:.5f} psnr={t_s['video_psnr_db']:.2f}dB "
                f"skill={t_s['video_skill_vs_static']:+.3f} ee={t_s.get('ee_err_best_mm', 0.0):.1f}mm "
                f"(mse ratio={summary.get('video_mse_ratio', 0.0):.2f}x, z={summary.get('video_mse_gap_z', 0.0):+.1f})"
            )
        logging.info(msg)
    return summary


def render_pack_subprocess(pack_json_path: str, output_dir: str) -> None:
    """Isolated subprocess entry point: MuJoCo arm rendering + VideoWriter encoding."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from lerobot.probes.action_trace_probe import SAMPLE_COLORS
    from lerobot.probes.action_trace_sim import (
        DEMO_COLOR,
        MEASURED_COLOR,
        PLOT_H,
        Arm,
        anchor_camera,
        execute,
        from_qpos,
        hex_rgb,
        joint_strip,
        load_model,
        plain_lighting,
        render_panel,
        rgb255,
        to_qpos,
    )
    from lerobot.rl.inference_video import VideoWriter

    font = ImageFont.load_default(size=13)
    font_sm = ImageFont.load_default(size=12)

    def _draw_pill(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
        bbox = draw.textbbox(xy, text, font=font_sm)
        draw.rounded_rectangle(
            (bbox[0] - 5, bbox[1] - 2, bbox[2] + 5, bbox[3] + 2),
            radius=4,
            fill=(17, 24, 39, 190),
        )
        draw.text(xy, text, fill=(255, 255, 255), font=font_sm)

    pack_dir = os.path.dirname(os.path.abspath(pack_json_path))
    with open(pack_json_path) as f:
        pack = json.load(f)

    fps = float(pack["fps"])
    horizon = int(pack["horizon"])
    stride = int(pack["stride"])
    vid_h, vid_w = int(pack["canvas_hw"][0]), int(pack["canvas_hw"][1])
    arm_w = vid_h
    action_dim = int(pack["action_dim"])
    do_execute = bool(pack["execute"])
    substeps = int(pack["substeps"])
    time_scale = float(pack["time_scale"])
    table_z = float(pack["table_z"])
    cam_label = " | ".join(c.split(".")[-1] for c in pack.get("future_cameras", [])) or "camera"

    sim_model = load_model(table_z, gravcomp=True)
    sim_model.opt.timestep = 1.0 / fps / substeps
    sim_data = mujoco.MjData(sim_model)
    arm = Arm(sim_model)
    plain_lighting(sim_model)
    renderer = mujoco.Renderer(sim_model, vid_h, arm_w, max_geom=2000)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0

    joint_names = joint_names_for_dim(action_dim)
    demo_rgb = hex_rgb(DEMO_COLOR)
    measured_rgb = hex_rgb(MEASURED_COLOR)
    render_metrics: dict[str, dict] = {}

    try:
        for meta in pack["items"]:
            arrays = np.load(os.path.join(pack_dir, meta["npz"]))
            rec_frames = arrays["rec_frames"]  # (horizon, vid_h, vid_w, 3)
            pred_frames = arrays["pred_frames"]  # (K, n_vid, vid_h, vid_w, 3)
            gt_chunk = arrays["gt_chunk"]
            measured = arrays["measured_chunk"]
            state_now = arrays["state_now"]
            pred_chunks = [arrays["pred_chunks"][k] for k in range(arrays["pred_chunks"].shape[0])]

            n_seeds = len(pred_chunks)
            n_vid = int(pred_frames.shape[1])
            vae_end_s = (1 + (n_vid - 1) * stride) / fps
            sample_colors = [hex_rgb(SAMPLE_COLORS[k % len(SAMPLE_COLORS)]) for k in range(n_seeds)]

            gt_path = arm.ee_path(gt_chunk)
            measured_path = arm.ee_path(measured)
            pred_paths = [arm.ee_path(chunk) for chunk in pred_chunks]
            runs = (
                [execute(sim_model, sim_data, state_now, chunk, substeps) for chunk in pred_chunks]
                if do_execute
                else None
            )

            drawn_pts = [gt_path, *pred_paths]
            if do_execute and runs is not None:
                drawn_pts.append(measured_path)
                drawn_pts.extend(ee for _, ee, _ in runs)
            all_pts = np.concatenate(drawn_pts)
            camera = anchor_camera(all_pts, table_z)
            centre = (all_pts.min(axis=0) + all_pts.max(axis=0)) / 2.0
            span = float(np.linalg.norm(all_pts - centre, axis=1).max())
            camera.lookat[:] = (0.88 * centre[0], 0.88 * centre[1], max(centre[2], table_z + 0.02) + 0.06)
            camera.distance = float(np.clip(2.3 * span + 0.48, 0.50, 0.85))
            camera.elevation = -25.0

            final_spread_mm = (
                max(
                    (
                        float(np.linalg.norm(pred_paths[i][-1] - pred_paths[j][-1]) * 1000.0)
                        for i in range(n_seeds)
                        for j in range(i + 1, n_seeds)
                    ),
                    default=0.0,
                )
                if n_seeds > 1
                else 0.0
            )
            gt_path_mm = float(np.linalg.norm(np.diff(gt_path, axis=0), axis=1).sum() * 1000.0)
            end_errs_mm: list[float] = []
            max_lags_mm: list[float] = []
            any_contact = False
            seed_badges: list[tuple[str, str]] = []
            for k, p_path in enumerate(pred_paths):
                path_mm = float(np.linalg.norm(np.diff(p_path, axis=0), axis=1).sum() * 1000.0)
                end_pose = runs[k][1][-1] if (do_execute and runs is not None) else p_path[-1]
                end_vs_gt_mm = float(np.linalg.norm(end_pose - gt_path[-1]) * 1000.0)
                end_errs_mm.append(end_vs_gt_mm)
                line1 = f"sample {k} action | path {path_mm:.0f}mm | vs GT {end_vs_gt_mm:.0f}mm"
                if do_execute and runs is not None:
                    _, ee_ach, touched = runs[k]
                    lag_mm = float(np.linalg.norm(ee_ach - p_path, axis=1).max() * 1000.0)
                    max_lags_mm.append(lag_mm)
                    any_contact = any_contact or bool(touched.any())
                    line2 = f"contact {int(touched.sum())}t | max lag {lag_mm:.0f}mm"
                else:
                    line2 = ""
                seed_badges.append((line1, line2))

            achieved = (
                [np.stack([from_qpos(q) for q in qpos]) for qpos, _, _ in runs]
                if (do_execute and runs is not None)
                else None
            )
            n_rows = 1 + n_seeds
            width = vid_w + arm_w
            height = TITLE_H + n_rows * vid_h + PLOT_H
            width += width % 2
            height += height % 2

            strip, geometry = joint_strip(
                width,
                joint_names,
                fps,
                gt_chunk,
                pred_chunks,
                sample_colors,
                measured if do_execute else None,
                achieved,
            )
            if n_vid * stride < horizon:
                for x0, x_per_s, y_top, y_bottom in geometry:
                    x_vae = int(round(x0 + x_per_s * vae_end_s))
                    if 0 <= x_vae < strip.shape[1]:
                        strip[y_top:y_bottom:4, x_vae : x_vae + 1] = (150, 150, 150)

            out_path = Path(output_dir) / meta["file"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            video_fps = max(1, int(round(fps / time_scale)))
            writer = VideoWriter(out_path, video_fps, width, height)
            plot_y = TITLE_H + n_rows * vid_h
            split_badge = (
                "VAL"
                if meta["split"] == "val"
                else f"TRAIN ({meta['short_source']})"
            )

            for step in range(horizon):
                canvas = np.full((height, width, 3), 248, dtype=np.uint8)
                y0 = TITLE_H
                rec_step = min(step, len(rec_frames) - 1)
                canvas[y0 : y0 + vid_h, :vid_w] = rec_frames[rec_step]

                gt_paths_draw = [(gt_path, demo_rgb, 0.0025)]
                if do_execute:
                    gt_paths_draw.append((measured_path, measured_rgb, 0.0025))
                    qpos_gt = to_qpos(measured[step])
                    gt_markers = [(gt_path[step], demo_rgb, 0.005), (measured_path[step], measured_rgb, 0.0075)]
                else:
                    qpos_gt = to_qpos(gt_chunk[step])
                    gt_markers = [(gt_path[step], demo_rgb, 0.0075)]
                arm.tint(demo_rgb)
                canvas[y0 : y0 + vid_h, vid_w : vid_w + arm_w] = render_panel(
                    renderer, arm, camera, qpos_gt, gt_paths_draw, gt_markers
                )
                canvas[y0 : y0 + 4, vid_w : vid_w + arm_w] = rgb255(demo_rgb)

                v_idx = min(step // stride, n_vid - 1)
                for k in range(n_seeds):
                    yk = TITLE_H + (k + 1) * vid_h
                    canvas[yk : yk + vid_h, :vid_w] = pred_frames[k, v_idx]
                    col = sample_colors[k]
                    paths_k = [(gt_path, demo_rgb, 0.0025), (pred_paths[k], col, 0.0038)]
                    if do_execute and runs is not None:
                        qpos_run, ee_ach, _ = runs[k]
                        qpos_k = qpos_run[step]
                        paths_k.append((ee_ach[: step + 1], col, 0.0042))
                        markers_k = [(pred_paths[k][step], col, 0.0065)]
                    else:
                        qpos_k = to_qpos(pred_chunks[k][step])
                        markers_k = [(pred_paths[k][step], col, 0.0085)]
                    arm.tint(col)
                    canvas[yk : yk + vid_h, vid_w : vid_w + arm_w] = render_panel(
                        renderer, arm, camera, qpos_k, paths_k, markers_k
                    )
                    canvas[yk : yk + 4, vid_w : vid_w + arm_w] = rgb255(col)
                    canvas[yk : yk + 1, :vid_w] = (220, 220, 220)

                canvas[plot_y : plot_y + strip.shape[0], : strip.shape[1]] = strip
                for x0, x_per_s, y_top, y_bottom in geometry:
                    cursor = int(round(x0 + x_per_s * (step / fps)))
                    canvas[plot_y + y_top : plot_y + y_bottom, max(0, cursor - 1) : cursor + 1] = (25, 25, 25)

                img = Image.fromarray(canvas)
                draw = ImageDraw.Draw(img, "RGBA")
                t_s = (step + 1) / fps
                header_1 = (
                    f"[{split_badge}] ep {meta['episode']} frame {meta['frame']}  |  "
                    f"t = +{t_s:.2f}s ({step + 1}/{horizon})  |  "
                    f"PSNR {meta['video_psnr_db']:.1f}dB (skill {meta['video_skill_vs_static']:+.2f})  |  "
                    f"EE spread {final_spread_mm:.0f}mm"
                )
                draw.text((10, 4), header_1, fill=(20, 20, 20), font=font)
                draw.text((10, 21), meta["caption"], fill=(85, 85, 85), font=font_sm)

                _draw_pill(draw, (10, TITLE_H + 8), f"recorded ({cam_label})")
                gt_lbl = (
                    f"GT follower + cmd | path {gt_path_mm:.0f}mm"
                    if do_execute
                    else f"GT action | path {gt_path_mm:.0f}mm"
                )
                _draw_pill(draw, (vid_w + 10, TITLE_H + 10), gt_lbl)

                held = step >= n_vid * stride
                for k in range(n_seeds):
                    yk = TITLE_H + (k + 1) * vid_h
                    vid_badge = (
                        f"sample {k} video (held @ +{vae_end_s:.2f}s)"
                        if held
                        else f"sample {k} video (vae {v_idx + 1}/{n_vid})"
                    )
                    _draw_pill(draw, (10, yk + 8), vid_badge)
                    line1, line2 = seed_badges[k]
                    _draw_pill(draw, (vid_w + 10, yk + 10), line1)
                    if line2:
                        _draw_pill(draw, (vid_w + 10, yk + 30), line2)

                writer.write(np.asarray(img))
            writer.close()

            item_metrics: dict[str, float | bool] = {
                "ee_err_best_mm": float(min(end_errs_mm)),
                "ee_err_sample0_mm": float(end_errs_mm[0]),
                "final_spread_mm": final_spread_mm,
            }
            if do_execute:
                item_metrics["any_contact"] = any_contact
                item_metrics["max_lag_mm"] = float(max(max_lags_mm, default=0.0))
            render_metrics[str(meta["id"])] = item_metrics
    finally:
        renderer.close()

    with open(os.path.join(pack_dir, "render_metrics.json"), "w") as f:
        json.dump(render_metrics, f)


def _resolve_cli_output_dir(cfg: FutureVideoProbeConfig) -> str:
    base = os.path.normpath(cfg.probe_parameters.output_dir)
    if os.path.basename(base).startswith("step_"):
        return os.path.join(base, "future_video")
    step = 0
    for part in str(getattr(cfg.policy, "pretrained_path", "") or "").split(os.sep):
        if part.isdigit():
            step = int(part)
    return os.path.join(base, "validation", f"step_{step:08d}", "future_video")


@parser.wrap()
def cli(cfg: FutureVideoProbeConfig):
    from lerobot.probes.base import ProbablePolicy
    from lerobot.utils.device_utils import get_safe_torch_device
    from lerobot.utils.utils import init_logging

    init_logging()
    device = get_safe_torch_device(try_device=cfg.policy.device)
    dataset = load_probe_dataset(cfg)
    adapter = ProbablePolicy.for_config(cfg, device, dataset=dataset)
    output_dir = _resolve_cli_output_dir(cfg)
    val_path = getattr(cfg, "val_dataset_path", None)
    if val_path and getattr(cfg.dataset, "root", None) is None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        val_dataset = LeRobotDataset(
            repo_id=cfg.dataset.repo_id,
            root=val_path,
            video_backend=cfg.dataset.video_backend,
        )
        val_dataset.delta_timestamps = None
        val_dataset.delta_indices = None
        run(adapter, val_dataset, cfg, output_dir, train_dataset=dataset)
    else:
        run(adapter, dataset, cfg, output_dir)
    logging.info(f"Done. Output in {output_dir}/")


def _standalone_cli() -> None:
    import lerobot.rl.flux3.rl_flux3  # noqa: F401
    import lerobot.rl.molmoact2.rl_molmoact2  # noqa: F401
    import lerobot.rl.pi05.rl_pi05  # noqa: F401
    from lerobot.robots import rebot_b601_follower, so_follower  # noqa: F401
    from lerobot.scripts.rl_offline import _extract_config_path_args, _preprocess_config_yaml
    from lerobot.teleoperators import rebot_102_leader, so_leader  # noqa: F401

    register_config_choices()
    config_path, remaining_args = _extract_config_path_args(sys.argv[1:])
    if config_path:
        sys.argv = [sys.argv[0], *remaining_args, f"--config_path={_preprocess_config_yaml(config_path)}"]
    cli()


def main() -> None:
    if "--render-pack" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--render-pack", required=True)
        ap.add_argument("--out", required=True)
        args = ap.parse_args()
        render_pack_subprocess(args.render_pack, args.out)
        return
    _standalone_cli()


if __name__ == "__main__":
    main()
