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

    if args.cache_only:
        logging.info("[FlowDPGCritic] VideoVAE snapshot caches verified/built for all sources. Exiting (--cache-only).")
        return

    # 2. Warm & offload Qwen3-VL text encoder on all realized causal captions before allocating 6.2B trunk on GPU!
    torch_dt = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    caption_cache = CaptionContextCache(cfg, dtype=torch_dt)
    all_caps = set(train_dataset.all_realized_captions())
    if val_dataset is not None:
        all_caps.update(val_dataset.all_realized_captions())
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
        step_metrics["run/step_seconds"] = step_sec
        if device.type == "cuda":
            step_metrics["run/gpu_peak_gib"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))

        if step % cfg.val_freq == 0 and val_dataset is not None:
            val_m = evaluate_validation_metrics(
                critic,
                val_dataset,
                caption_cache,
                cfg,
                device,
                num_batches=cfg.val_eval_batches,
                seed=cfg.seed + step,
            )
            step_metrics.update(val_m)

        if step == 1 or step % cfg.log_freq == 0 or step % cfg.val_freq == 0:
            headline = (
                f"[CRITIC] step={step:04d}/{cfg.total_steps}  "
                f"L_q={step_metrics['loss/q']:.4f}  L_v={step_metrics['loss/v']:.4f}  "
                f"Q={step_metrics['critic/q_mean']:.3f}  V-Q={step_metrics['critic/v_minus_q']:+.3f}  "
                f"corr_G={step_metrics['critic/corr_return_to_go']:.3f}  "
                f"Q>shuf={step_metrics['critic/q_data_above_other']:.2f}  "
                f"|dQ_shuf|={step_metrics['critic/q_other_abs_change']:.3f}  "
                f"gnorm={grad_norm:.2f}  ({step_sec:.1f}s)"
            )
            if "heldout/q_clean_minus_mistake" in step_metrics:
                headline += f"  clean-mist={step_metrics['heldout/q_clean_minus_mistake']:+.3f}"
            if "heldout/q_quality_high_minus_std" in step_metrics:
                headline += f"  hiQ-stdQ={step_metrics['heldout/q_quality_high_minus_std']:+.3f}"
            if "val/corr_return_to_go" in step_metrics:
                headline += f"  val_corr={step_metrics['val/corr_return_to_go']:.3f}"
            if "val/subtask_coord_swap_gap" in step_metrics:
                headline += f"  val_coord_gap={step_metrics['val/subtask_coord_swap_gap']:+.3f}"
            logging.info(headline)

            if aim_run is not None:
                for k, v in step_metrics.items():
                    aim_run.track(v, name=f"train/{k}", step=step)

        if step % cfg.save_freq == 0 or step == cfg.total_steps:
            save_critic_checkpoint(out_dir, step, critic, cfg, text_stem=caption_cache.text_stem)

    if aim_run is not None:
        aim_run.close()


if __name__ == "__main__":
    main()
