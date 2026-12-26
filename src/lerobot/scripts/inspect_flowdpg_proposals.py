#!/usr/bin/env python
"""Thin CLI wrapper over ``lerobot.rl.flowdpg.scrutiny`` (superseded by ``validate_flowdpg_critic``).

Kept for CLI backward compatibility while delegating all geometry, native 640x480 MP4 decoding,
3D RGB-D Plotly generation, and T1–T4 falsification gates to ``lerobot.rl.flowdpg.scrutiny``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot.rl.flowdpg.scrutiny import (
    cross_track_tube_drift_mm,
    fk_tip_trajectory,
    project_wrist_d405,
    run_critic_validation,
    trajectory_jerk_rms,
)
from lerobot.rl.flowdpg.trainer import load_critic_checkpoint
from lerobot.utils.utils import init_logging

__all__ = [
    "cross_track_tube_drift_mm",
    "fk_tip_trajectory",
    "main",
    "project_wrist_d405",
    "trajectory_jerk_rms",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect 3D FK & camera action proposals of a trained Flux3TwinCritic.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None, help="Dataset root to inspect (defaults to val_dataset_path).")
    ap.add_argument("--num-anchors", type=int, default=8)
    ap.add_argument("--ascent-steps", type=int, default=None)
    ap.add_argument("--arm-trust-deg", type=float, default=None)
    ap.add_argument("--with-sim", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis/flowdpg_proposals"))
    args = ap.parse_args()

    init_logging()
    critic_override = None
    if args.ascent_steps is not None or args.arm_trust_deg is not None:
        critic, cfg, saved_text_stem = load_critic_checkpoint(args.checkpoint, device=args.device)
        if args.ascent_steps is not None:
            cfg.proposal.num_ascent_steps = int(args.ascent_steps)
        if args.arm_trust_deg is not None:
            cfg.proposal.arm_trust_rms_deg = float(args.arm_trust_deg)
        critic_override = (critic, cfg, saved_text_stem)

    summary = run_critic_validation(
        args.checkpoint,
        out_dir=args.out,
        val_root_override=args.root,
        device=args.device,
        with_sim=bool(args.with_sim),
        max_visual_anchors=int(args.num_anchors),
        critic_override=critic_override,
    )
    print(json.dumps({"go_no_go": summary["go_no_go"], "headline": summary["headline"]}, indent=2))


if __name__ == "__main__":
    main()
