#!/usr/bin/env python
"""Validate & falsify a FlowDPG Step-1 Critic checkpoint with scene + counterfactual videos.

Runs causal 60-step timeline & continuous target-coordinate switch counterfactuals, resurfaces
physical action proposals, diagnoses action-gradient suppression mechanisms, and writes a single
``compare_probes``-native probe directory (``<step_dir>/flowdpg_critic/``) containing:
* ``scene_critic_video.mp4``: Real Top | Wrist scene video with live V, Q_60, A, G_t & resurfaced a*.
* ``counterfactual_coord_swap.mp4``: Side-by-side Original vs Switched Target Coordinate video over time.
* ``diagnostics.png``: Quantitative breakdown of proposal suppression & prompt/action sensitivity.
* ``overview.png``, ``proposals_3d.html``, ``anchors/anchor00..07.png``, ``summary.json``, ``index.json``.

Usage:
    uv run python -m lerobot.scripts.validate_flowdpg_critic \\
        outputs/runs/flowdpg-critic-lego-v1/checkpoints/001600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot.rl.flowdpg.scrutiny import run_critic_validation
from lerobot.rl.flowdpg.trainer import load_critic_checkpoint
from lerobot.utils.utils import init_logging


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FlowDPG Step-1 critic validation, videos & diagnostic suite.")
    ap.add_argument("checkpoint", nargs="?", type=Path, default=None, help="Critic checkpoint directory or file.")
    ap.add_argument("--checkpoint", dest="checkpoint_flag", type=Path, default=None, help="Alias for positional checkpoint.")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Step or probe output directory (default: <run>/validation/step_<step>/flowdpg_critic).",
    )
    ap.add_argument("--val-root", type=Path, default=None, help="Override held-out dataset root.")
    ap.add_argument("--with-sim", action="store_true", help="Force-enable stage-organized 4-arm MuJoCo Action Sim MP4s (default: auto on CUDA).")
    ap.add_argument("--no-sim", action="store_true", help="Disable rendering MuJoCo Action Sim MP4s.")
    ap.add_argument("--sim-per-stage", type=int, default=6, help="Action Sim keyframes per stage (0 = all dense keyframes).")
    ap.add_argument("--no-video", action="store_true", help="Skip rendering scene_critic_video.mp4 and counterfactual_coord_swap.mp4.")
    ap.add_argument("--timeline-stride", type=int, default=3, help="Timeline & video frame stride (3 = 10 Hz @ 30 fps).")
    ap.add_argument("--num-anchors", type=int, default=8, help="Number of fixed 2D anchor cards to render.")
    ap.add_argument("--trace-per-second", type=float, default=1.0, help="Dense 3D keyframes per second of each subtask segment.")
    ap.add_argument("--trace-max-per-segment", type=int, default=6, help="Cap on 3D keyframes per subtask segment.")
    ap.add_argument("--arm-trust-deg", type=float, default=None, help="Optional arm trust-region override (deg RMS).")
    ap.add_argument("--grad-gate-norm", type=float, default=None, help="Optional gradient gate norm override.")
    ap.add_argument(
        "--use-saved-proposal-cfg",
        action="store_true",
        help="Keep legacy suppressed proposal gate from checkpoint JSON instead of upgrading to resurfaced defaults.",
    )
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    ckpt = args.checkpoint or args.checkpoint_flag
    if ckpt is None:
        ap.error("checkpoint path is required")

    init_logging()
    critic_override = None
    preserve_saved = bool(args.use_saved_proposal_cfg)
    if args.arm_trust_deg is not None or args.grad_gate_norm is not None:
        critic, cfg, saved_text_stem = load_critic_checkpoint(ckpt, device=args.device)
        if args.arm_trust_deg is not None:
            cfg.proposal.arm_trust_rms_deg = float(args.arm_trust_deg)
        if args.grad_gate_norm is not None:
            cfg.proposal.arm_grad_gate_norm = float(args.grad_gate_norm)
            cfg.proposal.gripper_grad_gate_norm = float(args.grad_gate_norm)
        else:
            preserve_saved = False
        if args.grad_gate_norm is not None:
            preserve_saved = True
        critic_override = (critic, cfg, saved_text_stem)

    with_sim_opt: bool | None = False if args.no_sim else (True if args.with_sim else None)
    summary = run_critic_validation(
        ckpt,
        out_dir=args.out,
        val_root_override=args.val_root,
        device=args.device,
        with_sim=with_sim_opt,
        sim_max_per_stage=int(args.sim_per_stage),
        with_videos=not bool(args.no_video),
        timeline_stride=int(args.timeline_stride),
        max_visual_anchors=int(args.num_anchors),
        trace_anchors_per_second=float(args.trace_per_second),
        trace_max_per_segment=int(args.trace_max_per_segment),
        preserve_saved_proposal_cfg=preserve_saved,
        critic_override=critic_override,
    )
    print(
        json.dumps(
            {
                "go_no_go": summary["go_no_go"],
                "headline": summary["headline"],
                "t1_calibration": summary["t1_calibration"],
                "diagnostics": {
                    k: summary["diagnostics"][k]
                    for k in (
                        "cos_a0_grad_norm_mean",
                        "residual_attenuation_ratio",
                        "legacy_tip_shift_med_mm",
                        "resurfaced_tip_shift_med_mm",
                        "instate_half_speed_q_gap",
                    )
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
