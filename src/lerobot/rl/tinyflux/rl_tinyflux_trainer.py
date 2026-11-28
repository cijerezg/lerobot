"""Trainer seam for tinyflux_rl: SAC on chunk-level transitions in the offline loop (docs/notes/tinyflux.md)."""

from __future__ import annotations

import json
import logging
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


class TinyFluxTrainer(Trainer):
    dataset = None  # the first buffer's dataset: the task strings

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
        root = buffer.dataset.root
        frames = windows.read_frames(root)
        states = windows.states(frames)
        weights = buffer.offline_source.reward_weights
        if weights is None:
            weights = policy_cfg.reward_weights
        reward, done, truncated = transitions.read_rewards(root, weights, round(policy_cfg.unit_max_s * buffer.dataset.fps))
        # done is the end of a unit (one object) and lives in the chunk columns only. The buffer keeps the recorded
        # episodes for the lookback and the frames of s': every last frame of one is a boundary.
        last = windows.episode_bounds(frames)[1]
        buffer.truncateds[: len(last)] = torch.as_tensor(last == np.arange(len(last)))
        columns = transitions.chunk_transitions(reward, done, frames, chunk, policy_cfg.discount)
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
        optimizer = optimizers["critic"]
        optimizer.zero_grad()
        alpha = policy.log_alpha.exp().detach()
        totals: dict[str, float] = {}
        for _ in range(steps):
            raw = move_transition_to_device(next(online_iter), device)
            info = raw["complementary_info"]
            s, s_next = self.transition(policy, raw, cfg, with_next=True)
            action = policy.scale(info[CHUNK].float(), "action")
            loss, metrics = sac.critic_loss(
                model, s, action, info[RETURN], info[BOOTSTRAP], info[VALID], s_next, alpha, policy_cfg
            )
            (loss / steps).backward()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value / steps
        params = [*model.trunk.parameters(), *model.critic.parameters()]
        totals["critic_grad_norm"] = nn.utils.clip_grad_norm_(params, policy_cfg.optimizer_grad_clip_norm).item()
        optimizer.step()
        policy.critic_updates += 1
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
        optimizers["policy"].zero_grad()
        optimizers["alpha"].zero_grad()
        alpha = policy.log_alpha.exp().detach()
        totals: dict[str, float] = {}
        model.critic.requires_grad_(False)  # Q is differentiated with respect to the chunk only
        for _ in range(steps):
            raw = move_transition_to_device(next(online_iter), device)
            s, _ = self.transition(policy, raw, cfg, with_next=False)
            loss, log_prob, metrics = sac.actor_loss(model, s, alpha, policy_cfg)
            (loss / steps).backward()
            temperature_loss = sac.alpha_loss(policy.log_alpha, log_prob, policy_cfg.target_entropy)
            (temperature_loss / steps).backward()
            metrics["loss_alpha"] = temperature_loss.item()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value / steps
        model.critic.requires_grad_(True)
        totals["actor_grad_norm"] = nn.utils.clip_grad_norm_(
            model.actor.parameters(), policy_cfg.optimizer_grad_clip_norm
        ).item()
        optimizers["policy"].step()
        optimizers["alpha"].step()
        totals["alpha"] = policy.log_alpha.exp().item()
        if kwargs["optimization_step"] % cfg.log_freq == 0:
            logging.info("[TINYFLUX] " + "  ".join(f"{key} {value:.4f}" for key, value in totals.items()))
        return totals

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
