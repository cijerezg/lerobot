"""SAC on tinyFLUX: chunk actions, one categorical critic, a target copy, a learned temperature, resets.

docs/notes/tinyflux.md has the formulas. ``s`` and ``s_next`` are the five inputs of ``TinyFlux.observe``;
``config`` is the policy config (``TinyFluxRLConfig``) and ``model`` its ``TinyFlux``.
"""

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


def critic_loss(model: TinyFlux, s, action, chunk_return, bootstrap, valid, s_next, alpha, config) -> tuple[Tensor, Tensor, dict]:
    """Cross-entropy of Q(s, stored chunk) against the binned soft target; trains the trunk and the critic head.

    ``action (B, chunk, 7)`` normalized; ``chunk_return``, ``bootstrap``, ``valid`` ``(B,)`` (rl/tinyflux/transitions.py).
    Returns the loss, Q(s, stored chunk) ``(B,)`` without a gradient, and the metrics (docs/notes/tinyflux.md, "Logged").
    """
    centers = bin_centers(config, action.device)
    with torch.no_grad():
        next_chunk, next_log_prob = model.actor.sample(*model.act(model.observe(*s_next)))
        next_q = expected_value(model.q(model.observe(*s_next, target=True), next_chunk, target=True), centers)
        y_raw = chunk_return + bootstrap * (next_q - alpha * next_log_prob)
        y = y_raw.clamp(config.value_min, config.value_max)
        target = hl_gauss(y, centers, config.hl_gauss_sigma_ratio)
    obs = model.observe(*s)
    logits = model.q(obs, action)
    valid = valid.float()
    loss = (F.cross_entropy(logits.float(), target, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    q = expected_value(logits.detach(), centers)
    with torch.no_grad():  # the same states with the stored chunk of the next sample of the batch
        q_other = expected_value(model.q(obs, action.roll(1, dims=0)), centers)
    return loss, q, {
        "critic/loss": loss.item(),
        "critic/q_data": q.mean().item(),
        "critic/q_data_std": q.std().item(),
        "critic/q_other_minus_q_data": (q_other - q).mean().item(),
        "critic/q_other_abs_change": (q_other - q).abs().mean().item(),
        "critic/q_data_above_other": (q > q_other).float().mean().item(),
        "critic/target": masked_mean(y, valid),
        "critic/td_error": masked_mean((y - q).abs(), valid),
        "critic/target_below_min": masked_mean(y_raw < config.value_min, valid),
        "critic/target_above_max": masked_mean(y_raw > config.value_max, valid),
        "critic/next_log_prob": masked_mean(next_log_prob, valid),
        "critic/valid": valid.mean().item(),
        "critic/done": (valid * (bootstrap == 0)).mean().item(),
    }


def actor_loss(model: TinyFlux, s, action, alpha, config) -> tuple[Tensor, Tensor, dict]:
    """alpha * log pi(a | s) - Q(s, a), a = mean chunk + knot noise; the gradient reaches the actor head only.

    The trunk runs without a gradient, and the caller holds the critic head's parameters fixed. ``action`` is the
    stored chunk, for the metrics only. Returns the loss and the log prob ``(B,)`` (for ``alpha_loss``).
    """
    centers = bin_centers(config, action.device)
    with torch.no_grad():
        obs = model.observe(*s)
        q_data = expected_value(model.q(obs, action), centers)
    mean, log_std = model.act(obs)
    chunk, log_prob = model.actor.sample(mean, log_std)
    q = expected_value(model.q(obs, chunk), centers)
    loss = (alpha * log_prob - q).mean()
    return loss, log_prob.detach(), {
        "actor/loss": loss.item(),
        "actor/q": q.mean().item(),
        "actor/q_minus_q_data": (q - q_data).mean().item(),
        "actor/q_above_q_data": (q > q_data).float().mean().item(),
        "actor/log_prob": log_prob.mean().item(),
        "actor/log_std_mean": log_std.mean().item(),
        "actor/log_std_min": log_std.min().item(),
        "actor/log_std_max": log_std.max().item(),
        "actor/log_std_at_min": (log_std <= config.model.log_std_min).float().mean().item(),
        "actor/log_std_at_max": (log_std >= config.model.log_std_max).float().mean().item(),
        "actor/mean_to_data": (mean - action).abs().mean().item(),
        "actor/mean_abs": mean.abs().mean().item(),
        "actor/data_abs": action.abs().mean().item(),
        "actor/mean_beyond_2": (mean.abs() > 2).float().mean().item(),
        "actor/data_beyond_2": (action.abs() > 2).float().mean().item(),
        "actor/mean_std_states": mean.mean(dim=1).std(dim=0).mean().item(),
        "actor/data_std_states": action.mean(dim=1).std(dim=0).mean().item(),
    }


def alpha_loss(log_alpha: Tensor, log_prob: Tensor, target_entropy: float) -> Tensor:
    """alpha grows while the entropy -log_prob is under the target, and shrinks above it."""
    return -(log_alpha.exp() * (log_prob + target_entropy)).mean()


def reset(model: TinyFlux, optimizers: dict, parts: list[str]) -> None:
    """Primacy reset: ``parts`` (of trunk / actor / critic) go back to how ``build`` makes them.

    The target becomes a copy of the result, and the optimizers forget the moments of the reset parameters.
    """
    fresh = build(model.config)
    for part in parts:
        getattr(model, part).load_state_dict(getattr(fresh, part).state_dict())
    model.update_target()
    for optimizer in optimizers.values():
        for part in parts:
            for p in getattr(model, part).parameters():
                optimizer.state.pop(p, None)
