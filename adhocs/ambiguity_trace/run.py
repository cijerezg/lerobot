#!/usr/bin/env python3
"""Many-vs-Single object ambiguity probe built on the 3D Plotly Action Inspector.

Evaluates a FLUX 3 checkpoint under ``--n-seeds`` independent flow-noise draws on
pose-matched starting frames where the table either has MANY instances of the target
object (4-7 nuts, 5-6 dice, 4 red plugs) or a SINGLE remaining instance (1 nut, 1 die,
1 red plug), before the arm leaves the container (peg / cup / organizer box).

Usage (once GPU is free, or on a remote GPU):
    uv run python lerobot/adhocs/ambiguity_trace/run.py \
        --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model \
        --n-seeds 16

Optional flags:
    --flow-steps 4          Override num_inference_steps (e.g. 1, 4, 16)
    --sampler-shift-action  Override action rational time shift (default from config_rl.yaml: 2.0)
    --dry-run-cpu           Verify dataset loading, FK, 3D candidate markers, and Plotly HTML on CPU (0 GPU MB)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch

import draccus
from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.probes import action_trace_probe as atp
from lerobot.probes.base import ProbablePolicy
from lerobot.probes.utils import (
    action_inspector_sample_seed,
    joint_names_for_dim,
    load_extra_dataset,
    makedirs,
    probe_frame_inputs,
    register_config_choices,
)
from lerobot.robots.rebot_b601_follower.kinematics import RebotKinematics
from lerobot.utils.constants import OBS_STATE
from lerobot.utils.utils import init_logging


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config_rl.yaml", help="Pipeline YAML config path.")
    p.add_argument(
        "--checkpoint",
        default="outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model",
        help="Path to FLUX 3 pretrained_model checkpoint directory.",
    )
    p.add_argument(
        "--anchors",
        default="lerobot/adhocs/ambiguity_trace/anchors.json",
        help="JSON manifest of pose-matched many-vs-single approach anchors.",
    )
    p.add_argument("--n-seeds", type=int, default=16, help="Independent flow noise seeds per anchor.")
    p.add_argument(
        "--flow-steps",
        type=int,
        default=None,
        help="Optional override for policy.num_inference_steps (e.g. 1, 4, 16).",
    )
    p.add_argument(
        "--sampler-shift-action",
        type=float,
        default=None,
        help="Optional override for policy.sampler_shift_action.",
    )
    p.add_argument("--seed-batch", type=int, default=4, help="Max seeds batched per DiT pass on GPU.")
    p.add_argument(
        "--hit-radius-cm",
        type=float,
        default=4.0,
        help="XY distance threshold (cm) to count a trajectory tail as hitting a candidate object.",
    )
    p.add_argument("--out", default=None, help="Output directory (auto-named under outputs/analysis/ambiguity_trace/).")
    p.add_argument("--device", default="cuda", help="Device for inference (cuda or cpu).")
    p.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="Build full HTML + 3D markers + summary on CPU with synthetic trajectories (no model load).",
    )
    return p.parse_args()


def _load_pipeline_cfg(config_path: str) -> TrainRLServerPipelineConfig:
    import lerobot.rl.flux3.rl_flux3  # noqa: F401
    import lerobot.rl.gym_manipulator  # noqa: F401
    import lerobot.rl.molmoact2.rl_molmoact2  # noqa: F401
    import lerobot.rl.pi05.rl_pi05  # noqa: F401
    from lerobot.robots import rebot_b601_follower, so_follower  # noqa: F401
    from lerobot.scripts.rl_offline import _preprocess_config_yaml
    from lerobot.teleoperators import rebot_102_leader, so_leader  # noqa: F401

    register_config_choices()
    cleaned = _preprocess_config_yaml(config_path)
    return draccus.parse(config_class=TrainRLServerPipelineConfig, config_path=cleaned, args=[])


def _xy_direction_angles_deg(start_xy: np.ndarray, end_xys: np.ndarray) -> np.ndarray:
    deltas = end_xys - start_xy[None, :]
    return np.rad2deg(np.arctan2(deltas[:, 1], deltas[:, 0]))


def _mean_pairwise_angle_deg(angles_deg: np.ndarray) -> float:
    k = len(angles_deg)
    if k < 2:
        return 0.0
    diff = np.abs((angles_deg[:, None] - angles_deg[None, :] + 180.0) % 360.0 - 180.0)
    return float(diff[np.triu_indices(k, 1)].mean())


def _compute_ambiguity_stats(
    record: dict, entry: dict, *, hit_radius_m: float
) -> dict[str, float | int | list | str]:
    """Quantify directional fan, candidate targeting, and midpoint mode-averaging."""
    sample_ee = np.asarray(record["sample_ee"], dtype=np.float64)  # (K, T, 3)
    start_ee = np.asarray(record["start_ee"], dtype=np.float64)  # (3,)
    cands = np.asarray(entry["candidate_objects_xyz"], dtype=np.float64)  # (M, 3)
    k, horizon, _ = sample_ee.shape
    m = len(cands)

    end_xy = sample_ee[:, -1, :2]
    start_xy = start_ee[:2]
    disp_norms = np.linalg.norm(end_xy - start_xy[None, :], axis=-1)
    sample_angles = _xy_direction_angles_deg(start_xy, end_xy)
    cand_angles = _xy_direction_angles_deg(start_xy, cands[:, :2])

    angular_fan_deg = _mean_pairwise_angle_deg(sample_angles)
    terminal_spread_mm = float(record["metrics"]["spread_terminal"] * 1000.0)
    path_mean_spread_mm = float(record["metrics"]["spread_mean"] * 1000.0)

    # Tail window [T//2 : T]: closest XY approach to each candidate (handles reaching target before step 59)
    tail_xy = sample_ee[:, horizon // 2 :, :2]  # (K, T_tail, 2)
    dists_kc = np.linalg.norm(tail_xy[:, :, None, :] - cands[None, None, :, :2], axis=-1).min(axis=1)  # (K, M)
    nearest_cand_dist_m = dists_kc.min(axis=1)  # (K,)
    nearest_cand_idx = dists_kc.argmin(axis=1)  # (K,)

    # Angular ray alignment from start_xy to each candidate
    ang_diff_kc = np.abs((sample_angles[:, None] - cand_angles[None, :] + 180.0) % 360.0 - 180.0)
    nearest_ray_err_deg = ang_diff_kc.min(axis=1)
    nearest_ray_idx = ang_diff_kc.argmin(axis=1)

    hits_mask = nearest_cand_dist_m <= hit_radius_m
    cand_hit_counts = [int(((nearest_cand_idx == ci) & hits_mask).sum()) for ci in range(m)]
    cand_ray_counts = [int(((nearest_ray_idx == ci) & (nearest_ray_err_deg <= 12.0)).sum()) for ci in range(m)]

    # Distance of mean predicted endpoint to candidate centroid vs nearest candidate (detects midpoint averaging)
    mean_end_xy = end_xy.mean(axis=0)
    centroid_xy = cands[:, :2].mean(axis=0)
    mean_to_centroid_mm = float(np.linalg.norm(mean_end_xy - centroid_xy) * 1000.0)
    mean_to_nearest_cand_mm = float(np.linalg.norm(cands[:, :2] - mean_end_xy[None, :], axis=1).min() * 1000.0)

    return {
        "id": entry["id"],
        "regime": entry["regime"],
        "category": entry.get("category", entry["object"]),
        "object": entry["object"],
        "n_candidates": m,
        "n_seeds": k,
        "terminal_spread_mm": round(terminal_spread_mm, 1),
        "path_mean_spread_mm": round(path_mean_spread_mm, 1),
        "angular_fan_deg": round(angular_fan_deg, 1),
        "mean_2s_xy_disp_mm": round(float(disp_norms.mean() * 1000.0), 1),
        "seed_hit_rate": round(float(hits_mask.mean()), 3),
        "distinct_cands_hit_xy": int(sum(c > 0 for c in cand_hit_counts)),
        "distinct_cands_hit_ray12deg": int(sum(c > 0 for c in cand_ray_counts)),
        "cand_hit_counts_xy": cand_hit_counts,
        "cand_ray_counts_12deg": cand_ray_counts,
        "mean_nearest_cand_mm": round(float(nearest_cand_dist_m.mean() * 1000.0), 1),
        "mean_nearest_ray_deg": round(float(nearest_ray_err_deg.mean()), 1),
        "mean_end_to_nearest_cand_mm": round(mean_to_nearest_cand_mm, 1),
        "mean_end_to_cand_centroid_mm": round(mean_to_centroid_mm, 1),
    }


def _candidate_marker_trace(entry: dict, *, show_legend: bool, label_suffix: str = "") -> go.Scatter3d:
    """Single Scatter3d trace for all candidate objects of an anchor (constant trace count across frames)."""
    pts = np.asarray(entry["candidate_objects_xyz"], dtype=np.float64)
    colors = ["#FFD700" if i == 0 else "#FF5722" for i in range(len(pts))]
    sizes = [9 if i == 0 else 7 for i in range(len(pts))]
    texts = [f"#{i + 1} (demo)" if i == 0 else f"#{i + 1}" for i in range(len(pts))]
    hovers = [
        (
            f"<b>Candidate {entry['object']} #{i + 1}{' (picked in demo)' if i == 0 else ''}</b>"
            f"<br>({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m"
        )
        for i, p in enumerate(pts)
    ]
    return go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers+text",
        marker=dict(
            size=sizes,
            color=colors,
            symbol="diamond",
            line=dict(color="#111111", width=2),
        ),
        text=texts,
        textposition="top center",
        textfont=dict(size=10, color="#111111"),
        name=f"table {entry['object']} candidates (gold = demo){label_suffix}",
        showlegend=show_legend,
        hovertext=hovers,
        hovertemplate="%{hovertext}<extra></extra>",
    )


def _inject_candidate_markers(fig: go.Figure, entries: list[dict]) -> go.Figure:
    """Append 3D candidate object markers to both 3D scenes across initial data and all slider frames."""
    t_main_0 = _candidate_marker_trace(entries[0], show_legend=True)
    t_pose_0 = _candidate_marker_trace(entries[0], show_legend=False, label_suffix=" (pose)")
    fig.add_trace(t_main_0, row=1, col=1)
    idx_main = len(fig.data) - 1
    fig.add_trace(t_pose_0, row=1, col=2)
    idx_pose = len(fig.data) - 1

    scene_main = fig.data[idx_main].scene
    scene_pose = fig.data[idx_pose].scene

    for frame, entry in zip(fig.frames, entries, strict=True):
        tm = _candidate_marker_trace(entry, show_legend=True)
        tp = _candidate_marker_trace(entry, show_legend=False, label_suffix=" (pose)")
        tm.scene = scene_main
        tp.scene = scene_pose
        frame.data = tuple(frame.data) + (tm, tp)
        frame.traces = list(frame.traces) + [idx_main, idx_pose]

    # Readable short labels on the bottom slider
    for step, entry in zip(fig.layout.sliders[0].steps, entries, strict=True):
        step.label = entry["id"]
    return fig


def _build_sidebar_contexts(records: list[dict], entries: list[dict], stats_list: list[dict], hit_cm: float) -> list[dict]:
    contexts = []
    for rec, entry, st in zip(records, entries, stats_list, strict=True):
        ctx = atp._dashboard_context(rec)
        lines = [
            f"Regime:           {entry['regime'].upper()} ({st['n_candidates']} {entry['object']}{'s' if st['n_candidates'] > 1 else ''})",
            f"Prev subtask:     {entry['prev_subtask']}",
            f"Source frame:     {entry['source']} ep{entry['episode']} f{entry['frame']}",
            f"Seeds sampled:    {st['n_seeds']}",
            f"Terminal spread:  {st['terminal_spread_mm']:5.1f} mm",
            f"XY angle spread:  {st['angular_fan_deg']:5.1f} deg",
            f"Mean 2s XY move:  {st['mean_2s_xy_disp_mm']:5.1f} mm",
            f"Seeds <={hit_cm:.0f}cm obj:  {int(round(st['seed_hit_rate'] * st['n_seeds']))}/{st['n_seeds']} ({st['seed_hit_rate'] * 100:.0f}%)",
            f"Distinct hit XY:  {st['distinct_cands_hit_xy']}/{st['n_candidates']}  counts={st['cand_hit_counts_xy']}",
            f"Distinct ray<=12°:{st['distinct_cands_hit_ray12deg']}/{st['n_candidates']}  counts={st['cand_ray_counts_12deg']}",
            f"Mean->near cand:  {st['mean_end_to_nearest_cand_mm']:5.1f} mm",
            f"Mean->centroid:   {st['mean_end_to_cand_centroid_mm']:5.1f} mm",
        ]
        ctx["notes"] = "\n".join(lines)
        contexts.append(ctx)
    return contexts


def _sample_anchor_batched(
    adapter,
    obs: dict,
    task_str: str,
    subtask: str,
    *,
    global_idx: int,
    n_seeds: int,
    base_seed: int,
    seed_batch: int,
) -> tuple[list[np.ndarray], torch.Tensor]:
    """Draw deterministic per-seed (action_noise, video_noise) and run batched DiT inference."""
    noise_rows = []
    for sample_idx in range(n_seeds):
        seed = action_inspector_sample_seed(base_seed, global_idx, sample_idx)
        noise_rows.append(adapter.flow_noise_like(1, seed))
    all_noise = torch.cat(noise_rows, dim=0)

    samples: list[np.ndarray] = []
    pred_norm_0: torch.Tensor | None = None
    for s in range(0, n_seeds, max(seed_batch, 1)):
        chunk_noise = all_noise[s : s + seed_batch]
        b = len(chunk_noise)
        unnorm, norm = adapter._predict([obs] * b, task_str, [subtask] * b, chunk_noise)
        for i in range(b):
            samples.append(unnorm[i].numpy())
        if pred_norm_0 is None:
            pred_norm_0 = norm[0]
    assert pred_norm_0 is not None
    return samples, pred_norm_0


def _synthetic_samples_cpu(gt_actions: np.ndarray, n_seeds: int, global_idx: int) -> tuple[list[np.ndarray], torch.Tensor]:
    rng = np.random.default_rng(global_idx + 123)
    samples = []
    t_ramp = np.linspace(0.0, 1.0, len(gt_actions))[:, None]
    for _ in range(n_seeds):
        pert = rng.normal(0.0, 2.5, size=(1, gt_actions.shape[1])) * t_ramp
        pert[:, -1] = 0.0
        samples.append((gt_actions + pert).astype(np.float32))
    return samples, torch.zeros_like(torch.as_tensor(gt_actions))


def _write_subset_page(
    records: list[dict],
    entries: list[dict],
    stats_list: list[dict],
    probe_cfg,
    *,
    fps: float,
    hit_cm: float,
    html_path: Path,
    title: str,
    subtitle: str,
) -> None:
    fig = atp._figure(records, probe_cfg, fps=fps)
    _inject_candidate_markers(fig, entries)
    contexts = _build_sidebar_contexts(records, entries, stats_list, hit_cm)
    atp._write_dashboard_html(
        fig,
        records,
        str(html_path),
        page_title=title,
        subtitle=subtitle,
        legend_note=(
            "Gold diamond (#1) = object grasped in the demonstration · Orange diamonds (#2..#M) = other "
            "same-class objects sitting on the table (from subsequent grasp FK in the same episode). "
            "Solid RGB axes = GT terminal tool orientation · dotted RGB axes = sample 0."
        ),
        contexts=contexts,
    )


def _format_summary_markdown(
    stats_list: list[dict],
    *,
    checkpoint_label: str,
    n_seeds: int,
    flow_steps: int,
    shift_action: float,
    hit_cm: float,
) -> str:
    lines = [
        f"# Many-vs-Single Object Ambiguity Trace (`{checkpoint_label}`)",
        "",
        f"- **Seeds per anchor:** `{n_seeds}`  |  **Flow steps:** `{flow_steps}`  |  **`sampler_shift_action`:** `{shift_action}`  |  **Candidate hit radius:** `{hit_cm:.1f} cm`",
        "",
        "## 1. Per-Anchor Results (Pose-Matched Pairs)",
        "",
        "| Anchor ID | Regime | Object | Cands | Term Spread (`mm`) | XY Angle Fan (`deg`) | Distinct Hit XY (`<=4cm`) | Distinct Ray (`<=12°`) | Hit Counts by Candidate | Mean End → Near Cand (`mm`) | Mean End → Centroid (`mm`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ]
    for s in stats_list:
        lines.append(
            f"| `{s['id']}` | **{s['regime'].upper()}** | `{s['object']}` | `{s['n_candidates']}` | "
            f"`{s['terminal_spread_mm']:.1f}` | `{s['angular_fan_deg']:.1f}°` | "
            f"`{s['distinct_cands_hit_xy']}/{s['n_candidates']}` | `{s['distinct_cands_hit_ray12deg']}/{s['n_candidates']}` | "
            f"`{s['cand_hit_counts_xy']}` | `{s['mean_end_to_nearest_cand_mm']:.1f}` | `{s['mean_end_to_cand_centroid_mm']:.1f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Regime Averages by Object Class (`MANY` vs `SINGLE`)",
            "",
            "| Object | Regime | Mean Term Spread (`mm`) | Mean XY Angle Fan (`deg`) | Mean Seed Hit Rate | Mean Distinct Cands Hit (XY / Ray) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cat in ("nut", "die", "plug"):
        for reg in ("many", "single"):
            rows = [s for s in stats_list if s.get("category", s["object"]) == cat and s["regime"] == reg]
            if not rows:
                continue
            ts = float(np.mean([r["terminal_spread_mm"] for r in rows]))
            af = float(np.mean([r["angular_fan_deg"] for r in rows]))
            hr = float(np.mean([r["seed_hit_rate"] for r in rows]))
            dh_xy = float(np.mean([r["distinct_cands_hit_xy"] for r in rows]))
            dh_ray = float(np.mean([r["distinct_cands_hit_ray12deg"] for r in rows]))
            lines.append(
                f"| `{cat}` | **{reg.upper()}** | `{ts:.1f}` | `{af:.1f}°` | `{hr * 100:.1f}%` | `{dh_xy:.2f}` / `{dh_ray:.2f}` |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    init_logging()
    args = _parse_args()
    cfg = _load_pipeline_cfg(args.config)

    if args.flow_steps is not None:
        cfg.policy.num_inference_steps = int(args.flow_steps)
    if args.sampler_shift_action is not None:
        cfg.policy.sampler_shift_action = float(args.sampler_shift_action)

    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    if not args.dry_run_cpu:
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")
        cfg.policy.pretrained_path = ckpt_path

    manifest_data = json.loads(Path(args.anchors).read_text())
    entries: list[dict] = manifest_data["anchors"]

    if args.out:
        out_dir = Path(args.out)
    else:
        if args.dry_run_cpu:
            tag = "dry_run_cpu"
        else:
            step_name = ckpt_path.parent.name
            run_name = ckpt_path.parents[2].name
            steps_suffix = f"_steps{cfg.policy.num_inference_steps}"
            tag = f"{run_name}_{step_name}_s{args.n_seeds}{steps_suffix}"
        out_dir = Path("outputs/analysis/ambiguity_trace") / tag
    makedirs(str(out_dir))

    # Load each referenced dataset root once (lightweight single-frame reader, no buffer cache)
    datasets_by_root: dict[str, object] = {}
    for entry in entries:
        rpath = entry["root"]
        if rpath not in datasets_by_root:
            logging.info(f"[ambiguity_trace] Loading root {entry['source']} -> {rpath}")
            datasets_by_root[rpath] = load_extra_dataset(cfg.dataset.repo_id, rpath)

    adapter = None
    if not args.dry_run_cpu:
        device = torch.device(args.device)
        first_ds = next(iter(datasets_by_root.values()))
        logging.info(f"[ambiguity_trace] Loading policy from {ckpt_path} on {device}...")
        adapter = ProbablePolicy.for_config(cfg, device, dataset=first_ds)

    kin = RebotKinematics()
    p = cfg.probe_parameters
    p.trace_n_samples = int(args.n_seeds)
    chunk_size = int(cfg.policy.chunk_size)
    fps = float(cfg.env.fps)
    motor_speeds, joint_lower, joint_upper = atp._resolve_actuator_config(cfg, int(cfg.policy.action_dim))
    hit_radius_m = float(args.hit_radius_cm) / 100.0

    records: list[dict] = []
    stats_list: list[dict] = []

    for idx, entry in enumerate(entries):
        ds = datasets_by_root[entry["root"]]
        global_idx = int(entry["global_idx"])
        frame = probe_frame_inputs(ds, cfg, global_idx, chunk_size)
        obs = frame["obs"]
        gt_actions = frame["gt_actions"]
        subtask = frame["subtask"]
        task_str = frame["task"]
        frame_idx = int(frame["frame_idx"])
        if frame_idx != int(entry["frame"]):
            raise RuntimeError(
                f"Anchor {entry['id']} expected frame {entry['frame']}, got {frame_idx} at global_idx={global_idx}"
            )
        state_tensor = obs[OBS_STATE].reshape(-1).float().cpu()

        if args.dry_run_cpu:
            samples, pred_norm = _synthetic_samples_cpu(gt_actions.numpy(), int(args.n_seeds), global_idx)
            norm_dict = {
                "pred": pred_norm.float(),
                "gt": torch.zeros_like(pred_norm).float(),
                "hold": torch.ones_like(pred_norm).float() * 0.25,
            }
        else:
            samples, pred_norm = _sample_anchor_batched(
                adapter,
                obs,
                task_str,
                subtask,
                global_idx=global_idx,
                n_seeds=int(args.n_seeds),
                base_seed=int(p.random_seed),
                seed_batch=int(args.seed_batch),
            )
            norm_dict = atp._normalized_chunks(adapter, pred_norm, gt_actions, state_tensor)

        record = atp._analyse(
            kin,
            state_tensor.numpy(),
            gt_actions.numpy(),
            samples,
            p.trace_table_z,
            fps=fps,
            motor_speeds_deg_s=motor_speeds,
            joint_lower=joint_lower,
            joint_upper=joint_upper,
        )
        record.update(
            source=entry["source"],
            episode=int(entry["episode"]),
            frame=frame_idx,
            global_idx=global_idx,
            subtask=subtask,
            trace_label=f"{entry['label']} · {entry['source']} ep{entry['episode']}:f{frame_idx}",
            cameras=atp._camera_context(obs),
            camera_frames=atp._camera_frames(obs),
            measured_states=atp._measured_states(ds, global_idx, int(entry["episode"]), int(gt_actions.shape[0])),
            norm=norm_dict,
        )
        record["metrics"].update(atp._trajectory_metrics(record["norm"]))
        record["metrics"]["mse_norm"] = record["metrics"]["path_mse"]
        joint_names = joint_names_for_dim(int(gt_actions.shape[-1]))
        gripper_indices = [j for j, name in enumerate(joint_names) if "gripper" in name.lower()]
        record["metrics"]["gripper_transition"] = any(
            float(gt_actions[:, j].max() - gt_actions[:, j].min()) > 1e-6 for j in gripper_indices
        )

        st = _compute_ambiguity_stats(record, entry, hit_radius_m=hit_radius_m)
        record["ambiguity_stats"] = st
        records.append(record)
        stats_list.append(st)
        logging.info(
            f"[{idx + 1:2d}/{len(entries)}] {entry['id']:18s} | cands={st['n_candidates']} | "
            f"spread={st['terminal_spread_mm']:5.1f}mm | fan={st['angular_fan_deg']:4.1f}° | "
            f"hit_xy={st['distinct_cands_hit_xy']}/{st['n_candidates']} {st['cand_hit_counts_xy']}"
        )

    # 1. Combined 12-anchor paired inspector (toggle MANY <-> SINGLE right next to each other)
    _write_subset_page(
        records,
        entries,
        stats_list,
        p,
        fps=fps,
        hit_cm=float(args.hit_radius_cm),
        html_path=out_dir / "action_trace_all.html",
        title="Ambiguity Action Inspector · Many vs Single (All 6 Pairs)",
        subtitle=(
            "Pose-matched starting frames before leaving the container (peg / cup / box). "
            "Step through even/odd anchors to compare MANY candidates vs a SINGLE candidate on the table."
        ),
    )

    # 2. Split pages: MANY-only and SINGLE-only
    for reg, fname, title in (
        ("many", "action_trace_many.html", "Ambiguity Action Inspector · MANY Objects (4–7 Candidates)"),
        ("single", "action_trace_single.html", "Ambiguity Action Inspector · SINGLE Object (1 Candidate)"),
    ):
        idxs = [i for i, e in enumerate(entries) if e["regime"] == reg]
        _write_subset_page(
            [records[i] for i in idxs],
            [entries[i] for i in idxs],
            [stats_list[i] for i in idxs],
            p,
            fps=fps,
            hit_cm=float(args.hit_radius_cm),
            html_path=out_dir / fname,
            title=title,
            subtitle=f"{len(idxs)} curated '{reg.upper()}' anchors across nuts, dice, and red plugs ({args.n_seeds} noise seeds each).",
        )

    atp._write_records_npz(
        records,
        str(out_dir),
        fps=fps,
        table_z=float(p.trace_table_z),
        dataset_repo_id=str(cfg.dataset.repo_id),
        dataset_root="multi_source_ambiguity",
    )

    shift_act = (
        cfg.policy.sampler_shift
        if cfg.policy.sampler_shift_action is None
        else cfg.policy.sampler_shift_action
    )
    ckpt_label = "dry-run-cpu" if args.dry_run_cpu else f"{ckpt_path.parents[2].name}/{ckpt_path.parent.name}"
    md_text = _format_summary_markdown(
        stats_list,
        checkpoint_label=ckpt_label,
        n_seeds=int(args.n_seeds),
        flow_steps=int(cfg.policy.num_inference_steps),
        shift_action=float(shift_act),
        hit_cm=float(args.hit_radius_cm),
    )
    (out_dir / "summary.md").write_text(md_text)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt_path) if not args.dry_run_cpu else "dry_run_cpu",
                "n_seeds": int(args.n_seeds),
                "flow_steps": int(cfg.policy.num_inference_steps),
                "sampler_shift_action": float(shift_act),
                "hit_radius_cm": float(args.hit_radius_cm),
                "anchors": stats_list,
            },
            indent=2,
        )
    )
    print("\n" + md_text)
    logging.info(f"[ambiguity_trace] Wrote 3D Plotly pages and summary to {out_dir}/")


if __name__ == "__main__":
    main()
