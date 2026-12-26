#!/usr/bin/env python
"""Phase 1B: Train the standalone FLUX 3 Twin-Critic IQL model on ReBot Lego datasets.

Usage:
    # Build 12.8 GB VideoVAE snapshot-latent cache + run full critic training:
    uv run python -m lerobot.scripts.train_flowdpg_critic --config config_critic_lego.yaml

    # Pre-encode VideoVAE snapshot latents only (no critic training):
    uv run python -m lerobot.scripts.train_flowdpg_critic --config config_critic_lego.yaml --cache-only
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import time
import yaml

import numpy as np
import torch

from lerobot.rl.flowdpg.config import DatasetSourceSpec, Flux3CriticConfig, ProposalConfig
from lerobot.rl.flowdpg.dataset import ChainedCriticDataset
from lerobot.rl.flowdpg.lego_hold_probe.live_val import (
    evaluate_sim_lego_hold_probe,
    load_or_build_sim_hold_bundle,
    sim_hold_all_captions,
)
from lerobot.rl.flowdpg.modeling_critic import Flux3TwinCritic
from lerobot.rl.flowdpg.trainer import (
    CaptionContextCache,
    _lr_multiplier,
    build_critic_optimizer,
    compute_critic_microbatch_loss,
    evaluate_validation_metrics,
    save_critic_checkpoint,
)
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging


def load_critic_yaml(path: Path) -> Flux3CriticConfig:
    raw = yaml.safe_load(path.read_text())
    raw["sources"] = [DatasetSourceSpec(**s) for s in raw.get("sources", ())]
    raw["proposal"] = ProposalConfig(**raw.get("proposal", {}))
    if "canvas_hw" in raw:
        raw["canvas_hw"] = tuple(raw["canvas_hw"])
    if "image_storage_size" in raw:
        raw["image_storage_size"] = tuple(raw["image_storage_size"])
    if "optimizer_betas" in raw:
        raw["optimizer_betas"] = tuple(raw["optimizer_betas"])
    return Flux3CriticConfig(**raw)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train standalone FLUX 3 Twin-Critic IQL on Lego roots.")
    ap.add_argument("--config", type=Path, default=Path("config_critic_lego.yaml"))
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--no-aim", action="store_true")
    ap.add_argument("--cache-only", action="store_true", help="Pre-build VideoVAE snapshot latent caches and exit.")
    ap.add_argument(
        "--local-sim-hold-val",
        action="store_true",
        help="Run 16-scene sim lego_hold probe locally on save steps (off by default when chase_validate runs on Spark).",
    )
    args = ap.parse_args()

    init_logging()
    cfg = load_critic_yaml(args.config)
    if args.steps is not None:
        cfg.total_steps = int(args.steps)
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
    if args.no_aim:
        cfg.aim_enable = False

    set_seed(cfg.seed)
    device = torch.device(args.device)

    # 1. Load datasets (building 12.8 GB VideoVAE snapshot-latent memmaps once if missing, then unloading VideoVAE).
    train_dataset = ChainedCriticDataset.from_config(cfg, cfg.sources, device=device)
    val_dataset: ChainedCriticDataset | None = None
    if cfg.val_dataset_path and Path(cfg.val_dataset_path).exists():
        val_spec = [DatasetSourceSpec(name="val", root=cfg.val_dataset_path, weight=1.0)]
        val_dataset = ChainedCriticDataset.from_config(
            cfg,
            val_spec,
            normalization_stats=train_dataset.normalization_stats,
            device=device,
        )

    sim_hold_bundle = None
    if cfg.sim_hold_val_enable and (args.cache_only or args.local_sim_hold_val):
        sim_hold_bundle = load_or_build_sim_hold_bundle(cfg, device=device)

    if args.cache_only:
        if sim_hold_bundle is not None:
            torch_dt_c = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
            cc_warm = CaptionContextCache(cfg, dtype=torch_dt_c)
            load_or_build_sim_hold_bundle(cfg, caption_cache=cc_warm, device=device)
        logging.info("[FlowDPGCritic] VideoVAE snapshot caches verified/built for all sources. Exiting (--cache-only).")
        return

    # 2. Warm & offload Qwen3-VL text encoder on all realized causal captions before allocating 6.2B trunk on GPU!
    torch_dt = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    caption_cache = CaptionContextCache(cfg, dtype=torch_dt)
    all_caps = set(train_dataset.all_realized_captions())
    if val_dataset is not None:
        all_caps.update(val_dataset.all_realized_captions())
    if args.local_sim_hold_val and sim_hold_bundle is not None:
        all_caps.update(sim_hold_all_captions(sim_hold_bundle))
    caption_cache.warm_and_offload(all_caps, device=device)

    # 3. Build Flux3TwinCritic, load pretrained Lego FLUX 3 pathways, move to GPU.
    critic = Flux3TwinCritic(cfg).to(dtype=torch_dt)
    if cfg.init_checkpoint_path or cfg.fallback_trunk_weights:
        load_info = critic.load_pretrained_flux3()
        logging.info("[FlowDPGCritic] Loaded pretrained weights: %s", load_info)
    else:
        critic.apply_permanent_freeze()
    critic.to(device)

    n_total = sum(p.numel() for p in critic.parameters())
    n_train = sum(p.numel() for p in critic.parameters() if p.requires_grad)
    logging.info(
        "[FlowDPGCritic] Ready on %s (%s): %.2fB trainable / %.2fB total params",
        device,
        cfg.dtype,
        n_train / 1e9,
        n_total / 1e9,
    )

    optimizer = build_critic_optimizer(critic, cfg)
    aim_run = None
    if cfg.aim_enable:
        try:
            import aim

            aim_run = aim.Run(repo=cfg.aim_repo, experiment=cfg.aim_experiment)
            aim_run["hparams"] = {
                "total_steps": cfg.total_steps,
                "micro_batch_size": cfg.micro_batch_size,
                "grad_accum": cfg.gradient_accumulation_steps,
                "trunk_lr": cfg.trunk_lr,
                "heads_lr": cfg.heads_lr,
                "expectile_tau": cfg.expectile_tau,
                "discount_per_sec": cfg.discount_per_sec,
            }
        except Exception as exc:
            logging.warning("[FlowDPGCritic] Could not initialize Aim (%s); continuing with console logging.", exc)

    rng = np.random.default_rng(cfg.seed)
    ema_gen = torch.Generator(device=device).manual_seed(cfg.seed + 999)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(1, cfg.total_steps + 1):
        t0 = time.perf_counter()
        should_freeze_trunk = step <= cfg.freeze_trunk_warmup_steps
        if critic._trunk_frozen != should_freeze_trunk:
            critic.set_trunk_frozen(should_freeze_trunk)
            logging.info(
                "[FlowDPGCritic] Step %d: trunk %s",
                step,
                "frozen (head calibration)" if should_freeze_trunk else "unfrozen (joint training)",
            )

        lr_mult = _lr_multiplier(step - 1, cfg.warmup_steps, cfg.cooldown_steps, cfg.total_steps)
        for grp in optimizer.param_groups:
            base_lr = cfg.trunk_lr if grp.get("name") == "trunk" else cfg.heads_lr
            grp["lr"] = 0.0 if (grp.get("name") == "trunk" and should_freeze_trunk) else (base_lr * lr_mult)

        optimizer.zero_grad(set_to_none=True)
        agg: dict[str, list[float]] = {}
        critic.train()

        for _ in range(cfg.gradient_accumulation_steps):
            batch = train_dataset.sample_batch(cfg.micro_batch_size, rng, device, training=True)
            loss, m = compute_critic_microbatch_loss(critic, batch, caption_cache, cfg)
            (loss / float(cfg.gradient_accumulation_steps)).backward()
            for k, v in m.items():
                agg.setdefault(k, []).append(v)
            del batch, loss

        trainable_params = [p for p in critic.parameters() if p.requires_grad and p.grad is not None]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, cfg.optimizer_grad_clip_norm).item())
        optimizer.step()
        critic.update_ema(generator=ema_gen)

        step_sec = time.perf_counter() - t0
        step_metrics = {k: float(np.mean(vals)) for k, vals in agg.items()}
        step_metrics["optim/grad_norm"] = grad_norm
        for grp in optimizer.param_groups:
            gname = grp.get("name", "param")
            step_metrics[f"optim/lr_{gname}"] = float(grp["lr"])
        step_metrics["run/step_seconds"] = step_sec
        if device.type == "cuda":
            step_metrics["run/gpu_peak_gib"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))

        is_log_step = step == 1 or step % cfg.log_freq == 0
        is_val_step = step == 1 or (cfg.val_freq > 0 and step % cfg.val_freq == 0)
        is_save_step = (cfg.save_freq > 0 and step % cfg.save_freq == 0) or step == cfg.total_steps
        if is_val_step and val_dataset is not None:
            # Fixed stationary seed (cfg.seed + 12345) so step-to-step changes reflect critic weights only!
            val_m = evaluate_validation_metrics(
                critic,
                val_dataset,
                caption_cache,
                cfg,
                device,
                num_batches=cfg.val_eval_batches,
                seed=cfg.seed + 12345,
            )
            step_metrics.update(val_m)

        if args.local_sim_hold_val and (step == 1 or is_save_step) and sim_hold_bundle is not None:
            sim_val_dir = out_dir / "local_sim_hold" / f"step_{step:08d}"
            sim_m = evaluate_sim_lego_hold_probe(
                critic,
                caption_cache,
                cfg,
                sim_hold_bundle,
                device,
                out_png=sim_val_dir / "lego_hold_grid.png",
                out_json=sim_val_dir / "lego_hold_summary.json",
            )
            step_metrics.update(sim_m)

        if is_log_step or is_val_step or is_save_step:
            headline = (
                f"[CRITIC] step={step:04d}/{cfg.total_steps}  "
                f"L_q={step_metrics['loss/q']:.4f}  L_v={step_metrics['loss/v']:.4f}  "
                f"L_red={step_metrics.get('loss/ik_redirect', 0.0):.4f}  "
                f"Q={step_metrics['critic/q_mean']:.3f}  V-Q={step_metrics['critic/v_minus_q']:+.3f}  "
                f"corr_G={step_metrics['critic/corr_return_to_go']:.3f}  "
                f"Q>shuf={step_metrics['critic/q_data_above_other']:.2f}  "
                f"gnorm={grad_norm:.2f}  ({step_sec:.1f}s)"
            )
            if "critic/redir_ca_interaction" in step_metrics:
                headline += (
                    f"  red_CA={step_metrics['critic/redir_ca_interaction']:+.3f}"
                    f"({step_metrics.get('critic/redir_quad_win', 0.0):.2f})"
                )
            tier_parts = [
                f"{lbl}={step_metrics[k]:.3f}"
                for lbl, k in (
                    ("Q_succ", "critic/q_on_success"),
                    ("Q_wrong", "critic/q_on_wrong_subtask"),
                    ("Q_fail", "critic/q_on_hard_fail"),
                )
                if k in step_metrics
            ]
            if tier_parts:
                headline += "  [" + " ".join(tier_parts) + "]"
            if "heldout/q_clean_minus_mistake" in step_metrics:
                headline += f"  clean-mist={step_metrics['heldout/q_clean_minus_mistake']:+.3f}"
            logging.info(headline)

            if "val/loss_q" in step_metrics:
                val_line = (
                    f"[CRITIC VAL] step={step:04d}  "
                    f"val_L_q={step_metrics['val/loss_q']:.4f}  "
                    f"val_td={step_metrics['val/td_error']:.4f}  "
                    f"val_corr={step_metrics['val/corr_return_to_go']:.3f}  "
                    f"val_Q>shuf={step_metrics['val/q_data_above_other']:.2f}"
                )
                for lbl, k, signed in (
                    ("CA_far", "val/ca_interaction_far", True),
                    ("quad_win", "val/ca_quad_win_far", False),
                    ("near_win", "val/instate_near_win", False),
                    ("g_steer", "val/grad_steer_cos", True),
                    ("coord_gap", "val/subtask_coord_swap_gap", True),
                    ("v_coord_gap", "val/v_only_coord_swap_gap", True),
                    ("piece_gap", "val/subtask_piece_swap_gap", True),
                    ("swap_img", "val/swap_image", False),
                    ("swap_dep", "val/swap_depth", False),
                ):
                    if k in step_metrics:
                        fmt = f"{step_metrics[k]:+.4f}" if signed else f"{step_metrics[k]:.3f}"
                        val_line += f"  {lbl}={fmt}"
                logging.info(val_line)

            if "val_sim_hold/ca_interaction" in step_metrics:
                logging.info(
                    "[CRITIC SIM HOLD] step=%04d  CA_int=%+.4f  top1=%.2f  err_studs=%.1f(resid %.1f)  rho=%+.2f  LR_win=%.2f  grad_cos=%+.2f  swap_cos=%+.2f",
                    step,
                    step_metrics["val_sim_hold/ca_interaction"],
                    step_metrics["val_sim_hold/ca_row_top1"],
                    step_metrics["val_sim_hold/raw_slot_argmax_err_studs"],
                    step_metrics["val_sim_hold/resid_slot_argmax_err_studs"],
                    step_metrics["val_sim_hold/slot_spearman_rho"],
                    step_metrics["val_sim_hold/lr_pair_win_rate"],
                    step_metrics["val_sim_hold/grad_hold_to_target_cos"],
                    step_metrics["val_sim_hold/grad_pair_contrast_cos"],
                )

            if aim_run is not None:
                for k, v in step_metrics.items():
                    track_name = k if k.startswith(("val/", "val_sim_hold/")) else f"train/{k}"
                    aim_run.track(v, name=track_name, step=step)

        if is_save_step:
            save_critic_checkpoint(out_dir, step, critic, cfg, text_stem=caption_cache.text_stem)

    if aim_run is not None:
        aim_run.close()


if __name__ == "__main__":
    main()
