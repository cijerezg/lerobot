"""Trainer seam for tinyflux_rl: SAC on chunk-level transitions in the offline loop (docs/notes/tinyflux.md)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from lerobot.rl.flux3 import windows
from lerobot.rl.offline_dataset_utils import (
    _install_buffer_column,
    get_offline_dataset_sources,
    resolve_task_strings,
)
from lerobot.rl.rl_trainer import Trainer
from lerobot.rl.tinyflux import sac, transitions
from lerobot.rl.tinyflux.rl_tinyflux import TinyFluxPolicy, render_caption
from lerobot.utils.constants import ACTION
from lerobot.utils.transition import move_transition_to_device

# Buffer columns of one frame's transition (rl/tinyflux/transitions.py).
STATE = "tinyflux_state"  # [observations, 21] at the observation offsets
NEXT_STATE = "tinyflux_next_state"  # the same, one chunk later
CHUNK = "tinyflux_chunk"  # [chunk_size, 7] actions t .. t + chunk_size - 1, the last one held past the episode end
RETURN = "tinyflux_return"
BOOTSTRAP = "tinyflux_bootstrap"
VALID = "tinyflux_valid"
TO_GO = "tinyflux_return_to_go"  # the discounted return to the end of the unit, for the log
TERMS = "tinyflux_return_terms"  # [6] the return of each reward term alone (transitions.REWARD_TERMS), for the log
SIM = "tinyflux_sim"  # the root holds the reward columns, for the log


class TinyFluxTrainer(Trainer):
    dataset = None  # the first buffer's dataset: the task strings
    sources = None  # the buffers' source_index -> source name, for the log

    def make_policy(self, cfg) -> nn.Module:
        policy_cfg = cfg.policy
        if policy_cfg.pretrained_path is not None:
            # a later round: the weights and the quantiles of the checkpoint
            saved = json.loads((Path(policy_cfg.pretrained_path) / "config.json").read_text())
            policy_cfg.normalization_stats = saved["normalization_stats"]
            policy = TinyFluxPolicy.from_pretrained(policy_cfg.pretrained_path, config=policy_cfg)
        else:
            roots = [source.root for source in get_offline_dataset_sources(cfg)]
            policy_cfg.normalization_stats = windows.normalization_stats(roots, policy_cfg.delta_absolute_dims)
            policy = TinyFluxPolicy(policy_cfg)
        for stream, q in policy_cfg.normalization_stats.items():
            logging.info(f"[TINYFLUX] {stream} q01 {np.round(q['q01'], 2).tolist()}")
            logging.info(f"[TINYFLUX] {stream} q99 {np.round(q['q99'], 2).tolist()}")
        return policy.to(policy_cfg.device)

    def make_processors(self, cfg, dataset=None, is_main_process: bool = True) -> tuple:
        return None, None  # the policy scales states and commands itself

    def freeze_model(self, policy: nn.Module, cfg) -> None:
        pass  # the target copies are built without a gradient; the VAE and the word table are not parameters

    def get_optimizer_groups(self, policy: nn.Module, cfg) -> list[dict]:
        model = policy.model
        return [
            {
                "name": "critic",
                "lr": cfg.policy.critic_lr,
                "params": [*model.trunk.parameters(), *model.critic.parameters()],
            },
            {"name": "policy", "lr": cfg.policy.actor_lr, "params": list(model.actor.parameters())},
            {"name": "alpha", "lr": cfg.policy.alpha_lr, "params": [policy.log_alpha]},
        ]

    def prepare_buffer(self, buffer, cfg) -> None:
        policy_cfg = cfg.policy
        chunk = policy_cfg.model.chunk_size
        if self.dataset is None:
            self.dataset = buffer.dataset
            self.sources = {}
        self.sources[int(buffer.complementary_info["source_index"][0])] = buffer.offline_source.name
        root = buffer.dataset.root
        frames = windows.read_frames(root)
        states = windows.states(frames)
        weights = buffer.offline_source.reward_weights
        if weights is None:
            weights = policy_cfg.reward_weights
        terms, done, truncated = transitions.read_rewards(root, weights, round(policy_cfg.unit_max_s * buffer.dataset.fps))
        # done is the end of a unit (one object) and lives in the chunk columns only. The buffer keeps the recorded
        # episodes for the lookback and the frames of s': every last frame of one is a boundary.
        last = windows.episode_bounds(frames)[1]
        buffer.truncateds[: len(last)] = torch.as_tensor(last == np.arange(len(last)))
        columns = transitions.chunk_transitions(terms, done, frames, chunk, policy_cfg.discount)
        offsets = np.asarray(policy_cfg.obs_offsets)
        commands = np.stack(frames[ACTION]).astype(np.float32)
        actions = windows.command_targets(commands, frames, policy_cfg.delta_absolute_dims)
        # an episode's first command steps up from the measured position, as in collect_round.py
        starts = np.unique(windows.episode_bounds(frames)[0])
        actions[starts, :6] = commands[starts, :6] - states[starts, :6]
        _install_buffer_column(buffer, STATE, torch.as_tensor(windows.windows(states, frames, offsets)), fill_value=0)
        _install_buffer_column(
            buffer, NEXT_STATE, torch.as_tensor(windows.windows(states, frames, offsets + chunk)), fill_value=0
        )
        _install_buffer_column(
            buffer, CHUNK, torch.as_tensor(windows.windows(actions, frames, range(chunk))), fill_value=0
        )
        _install_buffer_column(buffer, RETURN, torch.as_tensor(columns["return"]), fill_value=0)
        _install_buffer_column(buffer, BOOTSTRAP, torch.as_tensor(columns["bootstrap"]), fill_value=0)
        _install_buffer_column(buffer, VALID, torch.as_tensor(columns["valid"]), fill_value=False)
        _install_buffer_column(buffer, TERMS, torch.as_tensor(columns["terms"]), fill_value=0)
        to_go = transitions.returns_to_go(terms.sum(axis=1), done, frames, policy_cfg.discount).astype(np.float32)
        _install_buffer_column(buffer, TO_GO, torch.as_tensor(to_go), fill_value=0)
        sim = torch.full((len(frames),), transitions.has_reward_columns(root))
        _install_buffer_column(buffer, SIM, sim, fill_value=False)
        buffer.use_drq = False
        # the frames of s_{t + chunk} that are not already frames of s_t
        buffer.configure_future_images(self.future_offsets(policy_cfg), policy_cfg.camera_keys)
        logging.info(
            f"[TINYFLUX] {root}: {len(frames)} transitions, {int(done.sum())} done, {int(truncated.sum())} truncated, "
            f"{1 - columns['valid'].mean():.4f} without s', "
            f"chunk return {columns['return'].min():.3f} .. {columns['return'].max():.3f}, reward weights {weights}"
        )

    @staticmethod
    def future_offsets(policy_cfg) -> list[int]:
        chunk = policy_cfg.model.chunk_size
        return [o + chunk for o in policy_cfg.obs_offsets if o + chunk > 0]

    @torch.no_grad()
    def transition(self, policy: nn.Module, raw: dict, cfg, with_next: bool) -> tuple:
        """One buffer batch -> the inputs of ``TinyFlux.observe`` for s and (``with_next``) for s'."""
        policy_cfg = cfg.policy
        chunk = policy_cfg.model.chunk_size
        observations, info = raw["state"], raw["complementary_info"]
        offsets = policy_cfg.obs_offsets
        keys = policy_cfg.camera_keys
        # cameras by frame offset: (B, n_cams, 3, H, W) uint8
        frames = {0: torch.stack([observations[key] for key in keys], dim=1)}
        for i, offset in enumerate(offsets[:-1]):
            frames[offset] = torch.stack([observations[f"history.{key}"][:, i] for key in keys], dim=1)
        if with_next:
            for i, offset in enumerate(self.future_offsets(policy_cfg)):
                frames[offset] = torch.stack([info[f"future.{key}"][:, i] for key in keys], dim=1)
        next_offsets = [o + chunk for o in offsets]
        needed = sorted({*offsets, *(next_offsets if with_next else [])})
        latents = {offset: policy.encode(frames[offset].float() / 255) for offset in needed}
        tasks = resolve_task_strings(raw, self.dataset, policy_cfg.task, len(info[STATE]))
        captions = [render_caption(task) for task in tasks]
        s = policy.inputs(captions, [latents[o] for o in offsets], info[STATE])
        if not with_next:
            return s, None
        return s, policy.inputs(captions, [latents[o] for o in next_offsets], info[NEXT_STATE])

    def update_critic(self, policy, optimizers, online_iter, offline_iter, device, cfg, **kwargs) -> dict[str, Any]:
        policy_cfg = cfg.policy
        policy = getattr(policy, "module", policy)
        model = policy.model
        updates = int(policy.critic_updates)
        if policy_cfg.reset_period is not None and updates > 0 and updates % policy_cfg.reset_period == 0:
            sac.reset(model, optimizers, policy_cfg.reset_parts)
            logging.info(f"[TINYFLUX] reset of {policy_cfg.reset_parts} at critic update {updates}")
        steps = int(policy_cfg.gradient_accumulation_steps)
        start = time.perf_counter()
        optimizer = optimizers["critic"]
        optimizer.zero_grad()
        alpha = policy.log_alpha.exp().detach()
        totals: dict[str, float] = {}
        q, sim, source, to_go = [], [], [], []
        for _ in range(steps):
            raw = move_transition_to_device(next(online_iter), device)
            info = raw["complementary_info"]
            s, s_next = self.transition(policy, raw, cfg, with_next=True)
            action = policy.scale(info[CHUNK].float(), "action")
            loss, q_data, metrics = sac.critic_loss(
                model, s, action, info[RETURN], info[BOOTSTRAP], info[VALID], s_next, alpha, policy_cfg
            )
            (loss / steps).backward()
            for i, term in enumerate(transitions.REWARD_TERMS):
                metrics[f"batch/return_{term}"] = sac.masked_mean(info[TERMS][:, i], info[VALID])
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value / steps
            q.append(q_data)
            sim.append(info[SIM])
            to_go.append(info[TO_GO])
            source.append(info["source_index"])
        params = [*model.trunk.parameters(), *model.critic.parameters()]
        totals["critic/grad_norm"] = nn.utils.clip_grad_norm_(params, policy_cfg.optimizer_grad_clip_norm).item()
        optimizer.step()
        policy.critic_updates += 1
        # over the samples of all the step's batches
        q, sim, source, to_go = torch.cat(q), torch.cat(sim), torch.cat(source), torch.cat(to_go)
        totals["critic/q_data_minus_return_to_go"] = (q - to_go).mean().item()
        dq, dg = q - q.mean(), to_go - to_go.mean()
        totals["critic/q_data_return_to_go_corr"] = ((dq * dg).sum() / (dq.norm() * dg.norm()).clamp(min=1e-8)).item()
        for name, rows in (("sim", sim), ("real", ~sim)):
            if rows.any():
                totals[f"critic/q_data_{name}"] = q[rows].mean().item()
        for index, name in self.sources.items():
            totals[f"batch/samples_{name}"] = (source == index).sum().item()
        totals["lr/critic"] = optimizer.param_groups[0]["lr"]
        totals["run/critic_seconds"] = time.perf_counter() - start
        return totals

    def update_target_networks(self, policy: nn.Module) -> None:
        policy = getattr(policy, "module", policy)
        if int(policy.critic_updates) % policy.config.target_update_period == 0:
            policy.model.update_target()

    def update_actor(
        self, policy, optimizers, online_iter, offline_iter, preprocessor, dataset, device, cfg, **kwargs
    ) -> dict[str, Any]:
        policy_cfg = cfg.policy
        policy = getattr(policy, "module", policy)
        model = policy.model
        steps = int(policy_cfg.gradient_accumulation_steps)
        start = time.perf_counter()
        optimizers["policy"].zero_grad()
        optimizers["alpha"].zero_grad()
        alpha = policy.log_alpha.exp().detach()
        totals: dict[str, float] = {}
        model.critic.requires_grad_(False)  # Q is differentiated with respect to the chunk only
        for _ in range(steps):
            raw = move_transition_to_device(next(online_iter), device)
            s, _ = self.transition(policy, raw, cfg, with_next=False)
            action = policy.scale(raw["complementary_info"][CHUNK].float(), "action")
            loss, log_prob, metrics = sac.actor_loss(model, s, action, alpha, policy_cfg)
            (loss / steps).backward()
            temperature_loss = sac.alpha_loss(policy.log_alpha, log_prob, policy_cfg.target_entropy)
            (temperature_loss / steps).backward()
            metrics["actor/alpha_loss"] = temperature_loss.item()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value / steps
        model.critic.requires_grad_(True)
        totals["actor/grad_norm"] = nn.utils.clip_grad_norm_(
            model.actor.parameters(), policy_cfg.optimizer_grad_clip_norm
        ).item()
        optimizers["policy"].step()
        optimizers["alpha"].step()
        totals["actor/alpha"] = policy.log_alpha.exp().item()
        totals["lr/policy"] = optimizers["policy"].param_groups[0]["lr"]
        totals["lr/alpha"] = optimizers["alpha"].param_groups[0]["lr"]
        totals["run/actor_seconds"] = time.perf_counter() - start
        return totals

    def log_metrics(self, training_infos: dict, step: int, aim_logger, _policy: nn.Module) -> None:
        """One console line per group of names (critic / actor / batch / lr / run), then Aim (not at step 0)."""
        seconds = training_infos["run/critic_seconds"] + training_infos.get("run/actor_seconds", 0.0)
        training_infos["run/seconds_per_step"] = seconds
        training_infos["run/gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        lines: dict[str, list[str]] = {}
        for key, value in training_infos.items():
            group, _, name = key.partition("/")
            if name:
                lines.setdefault(group, []).append(f"{name} {value:.4g}")
        for group, parts in lines.items():
            logging.info(f"[TINYFLUX] step {step} {group}: " + "  ".join(parts))
        super().log_metrics(training_infos, step, aim_logger, _policy)

    # -- the loop's other hooks -------------------------------------------------------------------------
    def build_training_batch(self, *_, **__):
        raise NotImplementedError("tinyflux_rl builds its batches in transition()")

    def actor_forward(self, *_, **__):
        raise NotImplementedError("tinyflux_rl: the actor loss is sac.actor_loss")

    def build_inference_batch(self, *_, **__):
        raise NotImplementedError("tinyflux_rl runs in the sim collector, not in the RTC runtime")

    def critic_value_for_logging(self, policy, transition, device, cfg) -> float | None:
        return None

    def push_weights(self, policy: nn.Module, parameters_queue) -> None:
        raise NotImplementedError("tinyflux_rl trains in offline rounds; nothing is pushed to an actor process")
