"""SAC on tinyFLUX: tanh-squashed chunk actions, twin categorical critics, Polyak target EMA, BC anchor, resets.

docs/notes/tinyflux.md has the formulas. ``s`` and ``s_next`` are the five inputs of ``TinyFlux.observe``;
``config`` is the policy config (``TinyFluxRLConfig``) and ``model`` its ``TinyFlux``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.flux3.utils import default_dtype
from lerobot.policies.tinyflux import TinyFlux, TinyFluxConfig


def build(config: TinyFluxConfig) -> TinyFlux:
    with default_dtype(torch.bfloat16):
        model = TinyFlux(config)
    if config.base_weights is not None:
        model.load_base()
    return model


def bin_centers(config, device) -> Tensor:
    return torch.linspace(config.value_min, config.value_max, config.model.num_value_bins, device=device)


def expected_value(logits: Tensor, centers: Tensor) -> Tensor:
    return (logits.float().softmax(-1) * centers).sum(-1)  # float32: the model runs in bfloat16


def hl_gauss(value: Tensor, centers: Tensor, sigma_ratio: float) -> Tensor:
    """``value (B,)`` -> probabilities ``(B, bins)``: a Gaussian around the value, integrated over each bin.

    As ``rl/molmoact2/hybrid_critic.py``: sigma = sigma_ratio * bin width, the two outer bins take the tails.
    """
    sigma = sigma_ratio * (centers[1] - centers[0])
    edges = (centers[:-1] + centers[1:]) / 2
    cdf = 0.5 * (1 + torch.erf((edges[None] - value[:, None]) / (sigma * 2**0.5)))
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf, torch.ones_like(cdf[:, :1])], dim=1)
    return cdf.diff(dim=1)


def masked_mean(value: Tensor, mask: Tensor) -> float:
    return ((value.float() * mask).sum() / mask.sum().clamp(min=1)).item()


def critic_loss(
    model: TinyFlux, s, action, chunk_return, bootstrap, valid, s_next, alpha, config
) -> tuple[Tensor, Tensor, dict]:
    """Cross-entropy of Q1, Q2(s, stored chunk) against the clipped double-Q HL-Gauss target.

    ``action (B, chunk, 7)`` normalized; ``chunk_return``, ``bootstrap``, ``valid`` ``(B,)`` (rl/tinyflux/transitions.py).
    Returns the loss, conservative ``min(Q1, Q2)(s, stored chunk)`` ``(B,)`` without a gradient, and the metrics.
    """
    centers = bin_centers(config, action.device)
    with torch.no_grad():
        next_raw_mean, next_log_std = model.act(model.observe(*s_next))
        next_chunk, next_log_prob = model.actor.sample(next_raw_mean, next_log_std)
        next_obs_t = model.observe(*s_next, target=True)
        next_l1, next_l2 = model.q_twin(next_obs_t, next_chunk, target=True)
        next_q = torch.minimum(expected_value(next_l1, centers), expected_value(next_l2, centers))
        entropy_term = alpha * (next_log_prob + config.target_entropy) if config.backup_entropy else 0.0
        y_raw = chunk_return + bootstrap * (next_q - entropy_term)
        y = y_raw.clamp(config.value_min, config.value_max)
        target = hl_gauss(y, centers, config.hl_gauss_sigma_ratio)

    obs = model.observe(*s)
    logits1, logits2 = model.q_twin(obs, action)
    valid_f = valid.float()
    denom = valid_f.sum().clamp(min=1)
    loss1 = (F.cross_entropy(logits1.float(), target, reduction="none") * valid_f).sum() / denom
    if model.critic2 is not None:
        loss2 = (F.cross_entropy(logits2.float(), target, reduction="none") * valid_f).sum() / denom
        loss = 0.5 * (loss1 + loss2)
    else:
        loss = loss1

    q1 = expected_value(logits1.detach(), centers)
    q2 = expected_value(logits2.detach(), centers)
    q = torch.minimum(q1, q2)
    with torch.no_grad():  # the same states with the stored chunk of the next sample of the batch
        o1, o2 = model.q_twin(obs, action.roll(1, dims=0))
        q_other = torch.minimum(expected_value(o1, centers), expected_value(o2, centers))

    return loss, q, {
        "critic/loss": loss.item(),
        "critic/q_data": q.mean().item(),
        "critic/q_twin_gap": (q1 - q2).abs().mean().item(),
        "critic/q_data_std": q.std().item() if q.numel() > 1 else 0.0,
        "critic/q_other_minus_q_data": (q_other - q).mean().item(),
        "critic/q_other_abs_change": (q_other - q).abs().mean().item(),
        "critic/q_data_above_other": (q > q_other).float().mean().item(),
        "critic/target": masked_mean(y, valid_f),
        "critic/td_error": masked_mean((y - q).abs(), valid_f),
        "critic/target_below_min": masked_mean(y_raw < config.value_min, valid_f),
        "critic/target_above_max": masked_mean(y_raw > config.value_max, valid_f),
        "critic/next_log_prob": masked_mean(next_log_prob, valid_f),
        "critic/valid": valid_f.mean().item(),
        "critic/done": (valid_f * (bootstrap == 0)).mean().item(),
    }


def actor_loss(
    model: TinyFlux,
    s,
    action: Tensor,
    alpha: Tensor,
    config,
    *,
    expert: Tensor | None = None,
    bc_only: bool = False,
) -> tuple[Tensor, Tensor, dict]:
    """Actor objective: ``alpha * log pi(a | s) - min(Q1, Q2)(s, a) + bc_weight * ||mean - a_data||^2`` on expert chunks.

    During ``bc_only`` warmup, trains ``mean`` with behavior cloning on expert chunks (and holds ``log_std`` near
    ``log_std_init``) so online RL begins from a working policy instead of zero outputs.
    """
    centers = bin_centers(config, action.device)
    with torch.no_grad():
        obs = model.observe(*s)
        d1, d2 = model.q_twin(obs, action)
        q_data = torch.minimum(expected_value(d1, centers), expected_value(d2, centers))

    raw_mean, log_std = model.act(obs)
    mean = model.actor.mean(raw_mean)
    chunk, log_prob = model.actor.sample(raw_mean, log_std)
    l1, l2 = model.q_twin(obs, chunk)
    q = torch.minimum(expected_value(l1, centers), expected_value(l2, centers))

    if expert is None:
        expert_f = torch.ones(action.shape[0], device=action.device, dtype=torch.float32)
    else:
        expert_f = expert.float()
    per_sample_mse = (mean - action).square().mean(dim=(1, 2))
    has_expert = expert_f.sum() > 0
    bc_loss = (per_sample_mse * expert_f).sum() / expert_f.sum().clamp(min=1.0) if has_expert else mean.new_zeros(())

    if bc_only:
        spread_reg = 0.01 * (log_std - config.model.log_std_init).square().mean()
        loss = bc_loss + spread_reg
    else:
        rl_loss = (alpha * log_prob - q).mean()
        loss = rl_loss + config.bc_weight * bc_loss

    bound = config.model.action_clip
    return loss, log_prob.detach(), {
        "actor/loss": loss.item(),
        "actor/bc_loss": bc_loss.item(),
        "actor/q": q.mean().item(),
        "actor/q_minus_q_data": (q - q_data).mean().item(),
        "actor/q_above_q_data": (q > q_data).float().mean().item(),
        "actor/log_prob": log_prob.mean().item(),
        "actor/log_std_mean": log_std.mean().item(),
        "actor/log_std_min": log_std.min().item(),
        "actor/log_std_max": log_std.max().item(),
        "actor/log_std_near_min": (log_std <= config.model.log_std_min + 0.05).float().mean().item(),
        "actor/log_std_near_max": (log_std >= config.model.log_std_max - 0.05).float().mean().item(),
        "actor/mean_to_data": (mean - action).abs().mean().item(),
        "actor/mean_abs": mean.abs().mean().item(),
        "actor/data_abs": action.abs().mean().item(),
        "actor/mean_near_bound": (mean.abs() > 0.95 * bound).float().mean().item(),
        "actor/data_beyond_bound": (action.abs() > bound).float().mean().item(),
        "actor/mean_std_states": mean.mean(dim=1).std(dim=0).mean().item() if mean.shape[0] > 1 else 0.0,
        "actor/data_std_states": action.mean(dim=1).std(dim=0).mean().item() if action.shape[0] > 1 else 0.0,
    }


def alpha_loss(log_alpha: Tensor, log_prob: Tensor, target_entropy: float) -> Tensor:
    """alpha grows while the entropy -log_prob is under the target, and shrinks above it."""
    return -(log_alpha.exp() * (log_prob + target_entropy)).mean()


def reset(model: TinyFlux, optimizers: dict, parts: list[str]) -> None:
    """Primacy reset: ``parts`` (of trunk / actor / critic) go back to how ``build`` makes them.

    The target becomes a copy of the result, and the optimizers forget the moments of the reset parameters.
    """
    fresh = build(model.config)
    expanded: list[str] = []
    for part in parts:
        expanded.append(part)
        if part == "critic" and model.critic2 is not None:
            expanded.append("critic2")
    for name in expanded:
        getattr(model, name).load_state_dict(getattr(fresh, name).state_dict())
    model.update_target(tau=1.0)
    for optimizer in optimizers.values():
        for name in expanded:
            for p in getattr(model, name).parameters():
                optimizer.state.pop(p, None)
