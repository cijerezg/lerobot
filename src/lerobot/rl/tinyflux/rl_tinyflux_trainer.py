"""Trainer seam for tinyflux_rl: hybrid online-sim + offline-real SAC on chunk transitions (docs/notes/tinyflux.md)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from lerobot.rl.flux3 import windows
from lerobot.rl.offline_dataset_utils import (
    _idx_to_task_name,
    _install_buffer_column,
    _label_key,
    _weighted_batch_sizes,
    get_offline_dataset_sources,
    resolve_task_strings,
)
from lerobot.rl.rl_trainer import Trainer
from lerobot.rl.tinyflux import sac, transitions
from lerobot.rl.tinyflux.online_sim import (
    BOOTSTRAP,
    CHUNK,
    EXPERT,
    NEXT_STATE,
    RETURN,
    SIM,
    STATE,
    TERMS,
    TO_GO,
    VALID,
    OnlineSimRunner,
)
from lerobot.rl.tinyflux.rl_tinyflux import TinyFluxPolicy, render_caption
from lerobot.utils.constants import ACTION
from lerobot.utils.transition import move_transition_to_device


def _slice_tensor_dict(d: dict[str, Any], idx: torch.Tensor) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] >= int(idx.max().item()) + 1:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def _concat_raw_batches(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    shared_state = set(a["state"]).intersection(b["state"])
    state = {k: torch.cat([a["state"][k], b["state"][k]], dim=0) for k in shared_state}
    info = {}
    shared_keys = set(a["complementary_info"]).intersection(b["complementary_info"])
    for k in shared_keys:
        va, vb = a["complementary_info"][k], b["complementary_info"][k]
        info[k] = torch.cat([va, vb], dim=0) if isinstance(va, torch.Tensor) else va
    return {
        "state": state,
        "next_state": {},
        "action": torch.cat([a["action"], b["action"]], dim=0),
        "reward": torch.cat([a["reward"], b["reward"]], dim=0),
        "done": torch.cat([a["done"], b["done"]], dim=0),
        "truncated": torch.cat([a["truncated"], b["truncated"]], dim=0),
        "complementary_info": info,
    }


def _stratified_subsample(raw: dict[str, Any], n_keep: int) -> dict[str, Any]:
    """Subsample ``n_keep`` rows from ``raw`` while preserving per-source representation."""
    info = raw["complementary_info"]
    src = info["source_index"]
    total = len(src)
    if n_keep >= total:
        return raw
    unique_sources = src.unique(sorted=True)
    if n_keep < len(unique_sources):
        perm = torch.randperm(total, device=src.device)[:n_keep]
    else:
        groups = [torch.nonzero(src == s, as_tuple=False).reshape(-1) for s in unique_sources]
        quotas = _weighted_batch_sizes(n_keep, [float(len(g)) for g in groups])
        chosen = [g[torch.randperm(len(g), device=g.device)[:q]] for g, q in zip(groups, quotas, strict=True)]
        perm = torch.cat(chosen, dim=0)
    return {
        "state": _slice_tensor_dict(raw["state"], perm),
        "next_state": {},
        "action": raw["action"][perm],
        "reward": raw["reward"][perm],
        "done": raw["done"][perm],
        "truncated": raw["truncated"][perm],
        "complementary_info": _slice_tensor_dict(info, perm),
    }


class TinyFluxTrainer(Trainer):
    dataset = None  # the first buffer's dataset: the task strings
    sources = None  # the buffers' source_index -> source name, for the log
    online_sim: OnlineSimRunner | None = None
    _last_sim_opt_step: int = -1

    def make_policy(self, cfg) -> nn.Module:
        policy_cfg = cfg.policy
        if policy_cfg.pretrained_path is not None:
            saved = json.loads((Path(policy_cfg.pretrained_path) / "config.json").read_text())
            policy_cfg.normalization_stats = saved["normalization_stats"]
            policy = TinyFluxPolicy.from_pretrained(policy_cfg.pretrained_path, config=policy_cfg)
        else:
            roots = [source.root for source in get_offline_dataset_sources(cfg)]
            policy_cfg.normalization_stats = windows.normalization_stats(
                roots,
                policy_cfg.delta_absolute_dims,
                symmetric_deltas=True,
                first_step_from_state=True,
            )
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
        critic_lr = cfg.policy.critic_lr
        head_lr = critic_lr * cfg.policy.critic_head_lr_multiplier
        return [
            {
                "name": "critic",
                "lr": critic_lr,
                "params": [
                    {"params": list(model.trunk.parameters()), "lr": critic_lr},
                    {"params": model.critic_parameters(), "lr": head_lr},
                ],
            },
            {"name": "policy", "lr": cfg.policy.actor_lr, "params": list(model.actor.parameters())},
            {"name": "alpha", "lr": cfg.policy.alpha_lr, "params": [policy.log_alpha], "weight_decay": 0.0},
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
        unit_frames = round(policy_cfg.unit_max_s * buffer.dataset.fps)
        terms, done, truncated = transitions.read_rewards(root, weights, unit_frames)
        is_sim = transitions.has_reward_columns(root)
        if weights.get("failure", 0.0) > 0:
            failed_done = terms[:, 5] < 0
        else:
            probe_terms, _, _ = transitions.read_rewards(root, {**weights, "failure": 1.0}, unit_frames)
            failed_done = probe_terms[:, 5] < 0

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
        sim = torch.full((len(frames),), is_sim)
        _install_buffer_column(buffer, SIM, sim, fill_value=False)
        expert = transitions.unit_succeeded(done, failed_done, frames, truncated_ok=not is_sim)
        _install_buffer_column(buffer, EXPERT, torch.as_tensor(expert), fill_value=False)
        buffer.use_drq = False
        # the frames of s_{t + chunk} that are not already frames of s_t
        buffer.configure_future_images(self.future_offsets(policy_cfg), policy_cfg.camera_keys)
        logging.info(
            f"[TINYFLUX] {root}: {len(frames)} transitions, {int(done.sum())} done, {int(truncated.sum())} truncated, "
            f"expert {expert.mean():.3f}, {1 - columns['valid'].mean():.4f} without s', "
            f"chunk return {columns['return'].min():.3f} .. {columns['return'].max():.3f}, reward weights {weights}"
        )

    @staticmethod
    def future_offsets(policy_cfg) -> list[int]:
        chunk = policy_cfg.model.chunk_size
        return [o + chunk for o in policy_cfg.obs_offsets if o + chunk > 0]

    def _ensure_online_sim(self, cfg, process_index: int = 0) -> OnlineSimRunner:
        if self.online_sim is not None:
            return self.online_sim
        if self.sources is None:
            self.sources = {}
        online_source_idx = max(self.sources, default=-1) + 1
        self.sources[online_source_idx] = "online_sim"

        # Register or find the small-objects sim task string in self.dataset.meta.tasks so captions resolve cleanly
        from lerobot.robots.rebot_b601_sim.tasks import task_for

        sim_task = task_for("die_cup_left_p1").task
        task_idx = 0
        if self.dataset is not None and getattr(self.dataset, "meta", None) is not None:
            mapping = _idx_to_task_name(self.dataset)
            by_key = {_label_key(name): idx for idx, name in mapping.items()}
            key = _label_key(sim_task)
            if key in by_key:
                task_idx = by_key[key]
            else:
                task_idx = max(mapping, default=-1) + 1
                table = getattr(self.dataset.meta, "tasks", None)
                addition = pd.DataFrame({"task_index": [task_idx]}, index=pd.Index([sim_task], name="task"))
                self.dataset.meta.tasks = addition if table is None else pd.concat([table, addition])

        seed = int(getattr(cfg, "seed", 0) or 0) + 1000 * process_index
        out_dir = getattr(cfg, "output_dir", None) or getattr(cfg, "offline_output_dir", None)
        self.online_sim = OnlineSimRunner(
            policy_cfg=cfg.policy,
            output_dir=out_dir,
            source_index=online_source_idx,
            task_index=task_idx,
            seed=seed,
        )
        logging.info(
            f"[TINYFLUX] Initialized in-process OnlineSimRunner (source_index={online_source_idx}, "
            f"capacity={cfg.policy.online_sim_buffer_capacity}, scenes={len(self.online_sim.scene_folders)})"
        )
        return self.online_sim

    def _draw_batch(self, online_iter, device, policy_cfg) -> dict[str, Any]:
        raw = move_transition_to_device(next(online_iter), device)
        if (
            self.online_sim is None
            or policy_cfg.online_sim_batch_fraction <= 0.0
            or self.online_sim.buffer.num_ready < policy_cfg.online_sim_min_frames
        ):
            return raw
        total = len(raw["complementary_info"][STATE])
        if total <= 1:
            if torch.rand(()) < policy_cfg.online_sim_batch_fraction:
                return self.online_sim.buffer.sample(1, device=device, generator=self.online_sim.sample_rng)
            return raw
        n_on = min(total - 1, max(1, round(total * policy_cfg.online_sim_batch_fraction)))
        n_off = total - n_on
        off_part = _stratified_subsample(raw, n_off)
        on_part = self.online_sim.buffer.sample(n_on, device=device, generator=self.online_sim.sample_rng)
        return _concat_raw_batches(off_part, on_part)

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
        runtime = kwargs.get("training_runtime")
        raw_policy = getattr(policy, "module", policy)
        model = raw_policy.model
        updates = int(raw_policy.critic_updates)
        opt_step = int(kwargs.get("optimization_step", updates))

        sim_metrics: dict[str, float] = {}
        if policy_cfg.online_sim_enabled and opt_step >= policy_cfg.online_sim_start_step:
            proc_idx = int(getattr(runtime, "process_index", 0)) if runtime is not None else 0
            runner = self._ensure_online_sim(cfg, process_index=proc_idx)
            if (
                opt_step != self._last_sim_opt_step
                and (opt_step - policy_cfg.online_sim_start_step) % max(1, policy_cfg.online_sim_every) == 0
            ):
                self._last_sim_opt_step = opt_step
                sim_metrics = runner.step_chunks(raw_policy)
            else:
                sim_metrics = runner.metrics(sim_seconds=0.0)

        if policy_cfg.reset_period is not None and updates > 0 and updates % policy_cfg.reset_period == 0:
            sac.reset(model, optimizers, policy_cfg.reset_parts)
            logging.info(f"[TINYFLUX] reset of {policy_cfg.reset_parts} at critic update {updates}")
        steps = int(policy_cfg.gradient_accumulation_steps)
        start = time.perf_counter()
        optimizer = optimizers["critic"]
        optimizer.zero_grad()
        alpha = raw_policy.log_alpha.exp().detach()
        totals: dict[str, float] = {}
        q, sim, source, to_go = [], [], [], []
        for _ in range(steps):
            raw = self._draw_batch(online_iter, device, policy_cfg)
            info = raw["complementary_info"]
            s, s_next = self.transition(raw_policy, raw, cfg, with_next=True)
            action = raw_policy.scale(info[CHUNK].float(), "action")
            loss, q_data, metrics = sac.critic_loss(
                model, s, action, info[RETURN], info[BOOTSTRAP], info[VALID], s_next, alpha, policy_cfg
            )
            scaled_loss = loss / steps
            if runtime is not None:
                runtime.backward(scaled_loss)
            else:
                scaled_loss.backward()
            for i, term in enumerate(transitions.REWARD_TERMS):
                metrics[f"batch/return_{term}"] = sac.masked_mean(info[TERMS][:, i], info[VALID])
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value / steps
            q.append(q_data)
            sim.append(info[SIM])
            to_go.append(info[TO_GO])
            source.append(info["source_index"])
        params = [*model.trunk.parameters(), *model.critic_parameters()]
        if runtime is not None:
            grad_norm = runtime.clip_grad_norm_(params, policy_cfg.optimizer_grad_clip_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(params, policy_cfg.optimizer_grad_clip_norm)
        totals["critic/grad_norm"] = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
        optimizer.step()
        raw_policy.critic_updates += 1
        # over the samples of all the step's batches
        q_cat, sim_cat, source_cat, to_go_cat = torch.cat(q), torch.cat(sim), torch.cat(source), torch.cat(to_go)
        totals["critic/q_data_minus_return_to_go"] = (q_cat - to_go_cat).mean().item()
        dq, dg = q_cat - q_cat.mean(), to_go_cat - to_go_cat.mean()
        totals["critic/q_data_return_to_go_corr"] = ((dq * dg).sum() / (dq.norm() * dg.norm()).clamp(min=1e-8)).item()
        for name, rows in (("sim", sim_cat), ("real", ~sim_cat)):
            if rows.any():
                totals[f"critic/q_data_{name}"] = q_cat[rows].mean().item()
        for index, name in (self.sources or {}).items():
            totals[f"batch/samples_{name}"] = (source_cat == index).sum().item()
        totals["lr/critic"] = optimizer.param_groups[0]["lr"]
        totals["lr/critic_head"] = optimizer.param_groups[-1]["lr"]
        totals["run/critic_seconds"] = time.perf_counter() - start
        totals.update(sim_metrics)
        return totals

    def update_target_networks(self, policy: nn.Module) -> None:
        raw_policy = getattr(policy, "module", policy)
        cfg = raw_policy.config
        if int(raw_policy.critic_updates) % max(1, cfg.target_update_period) == 0:
            raw_policy.model.update_target(tau=cfg.target_tau, generator=raw_policy.target_generator())

    def update_actor(
        self, policy, optimizers, online_iter, offline_iter, preprocessor, dataset, device, cfg, **kwargs
    ) -> dict[str, Any]:
        policy_cfg = cfg.policy
        runtime = kwargs.get("training_runtime")
        raw_policy = getattr(policy, "module", policy)
        model = raw_policy.model
        opt_step = int(kwargs.get("optimization_step", raw_policy.critic_updates))
        bc_only = opt_step < policy_cfg.rl_warmup_steps

        steps = int(policy_cfg.gradient_accumulation_steps)
        start = time.perf_counter()
        optimizers["policy"].zero_grad()
        optimizers["alpha"].zero_grad()
        alpha = raw_policy.log_alpha.exp().detach()
        totals: dict[str, float] = {}
        for head in model.critic_modules(target=False):
            head.requires_grad_(False)  # Q is differentiated with respect to the chunk only
        try:
            for _ in range(steps):
                raw = self._draw_batch(online_iter, device, policy_cfg)
                info = raw["complementary_info"]
                s, _ = self.transition(raw_policy, raw, cfg, with_next=False)
                action = raw_policy.scale(info[CHUNK].float(), "action")
                expert = info.get(EXPERT)
                loss, log_prob, metrics = sac.actor_loss(
                    model, s, action, alpha, policy_cfg, expert=expert, bc_only=bc_only
                )
                scaled_loss = loss / steps
                if runtime is not None:
                    runtime.backward(scaled_loss)
                else:
                    scaled_loss.backward()
                if not bc_only:
                    temperature_loss = sac.alpha_loss(raw_policy.log_alpha, log_prob, policy_cfg.target_entropy)
                    scaled_alpha = temperature_loss / steps
                    if runtime is not None:
                        runtime.backward(scaled_alpha)
                    else:
                        scaled_alpha.backward()
                    metrics["actor/alpha_loss"] = temperature_loss.item()
                else:
                    metrics["actor/alpha_loss"] = 0.0
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + value / steps
        finally:
            for head in model.critic_modules(target=False):
                head.requires_grad_(True)

        actor_params = list(model.actor.parameters())
        if runtime is not None:
            grad_norm = runtime.clip_grad_norm_(actor_params, policy_cfg.optimizer_grad_clip_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(actor_params, policy_cfg.optimizer_grad_clip_norm)
        totals["actor/grad_norm"] = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
        optimizers["policy"].step()
        if not bc_only:
            optimizers["alpha"].step()
        totals["actor/alpha"] = raw_policy.log_alpha.exp().item()
        totals["actor/bc_warmup"] = float(bc_only)
        totals["lr/policy"] = optimizers["policy"].param_groups[0]["lr"]
        totals["lr/alpha"] = optimizers["alpha"].param_groups[0]["lr"]
        totals["run/actor_seconds"] = time.perf_counter() - start
        return totals

    def log_metrics(self, training_infos: dict, step: int, aim_logger, _policy: nn.Module) -> None:
        """One console line per group of names (critic / actor / online / batch / lr / run), then Aim (not at step 0)."""
        seconds = (
            training_infos["run/critic_seconds"]
            + training_infos.get("run/actor_seconds", 0.0)
            + training_infos.get("run/sim_seconds", 0.0)
        )
        training_infos["run/seconds_per_step"] = seconds
        if torch.cuda.is_available():
            training_infos["run/gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        lines: dict[str, list[str]] = {}
        for key, value in training_infos.items():
            group, _, name = key.partition("/")
            if name and isinstance(value, (int, float)):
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
        raise NotImplementedError("tinyflux_rl uses OnlineSimRunner / collect_round.py, not the RTC runtime")

    def critic_value_for_logging(self, policy, transition, device, cfg) -> float | None:
        return None

    def push_weights(self, policy: nn.Module, parameters_queue) -> None:
        raise NotImplementedError("tinyflux_rl steps MuJoCo in-process via OnlineSimRunner")
