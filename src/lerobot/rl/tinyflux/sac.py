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
    return (logits.softmax(-1) * centers).sum(-1)


def hl_gauss(value: Tensor, centers: Tensor, sigma_ratio: float) -> Tensor:
    """``value (B,)`` -> probabilities ``(B, bins)``: a Gaussian around the value, integrated over each bin.

    As ``rl/molmoact2/hybrid_critic.py``: sigma = sigma_ratio * bin width, the two outer bins take the tails.
    """
    sigma = sigma_ratio * (centers[1] - centers[0])
    edges = (centers[:-1] + centers[1:]) / 2
    cdf = 0.5 * (1 + torch.erf((edges[None] - value[:, None]) / (sigma * 2**0.5)))
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf, torch.ones_like(cdf[:, :1])], dim=1)
    return cdf.diff(dim=1)


def critic_loss(model: TinyFlux, s, action, chunk_return, bootstrap, valid, s_next, alpha, config) -> tuple[Tensor, dict]:
    """Cross-entropy of Q(s, stored chunk) against the binned soft target; trains the trunk and the critic head.

    ``action (B, chunk, 7)`` normalized; ``chunk_return``, ``bootstrap``, ``valid`` ``(B,)`` (rl/tinyflux/transitions.py).
    """
    centers = bin_centers(config, action.device)
    with torch.no_grad():
        next_chunk, next_log_prob = model.actor.sample(*model.act(model.observe(*s_next)))
        next_q = expected_value(model.q(model.observe(*s_next, target=True), next_chunk, target=True), centers)
        y = (chunk_return + bootstrap * (next_q - alpha * next_log_prob)).clamp(config.value_min, config.value_max)
        target = hl_gauss(y, centers, config.hl_gauss_sigma_ratio)
    logits = model.q(model.observe(*s), action)
    valid = valid.float()
    loss = (F.cross_entropy(logits, target, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    q = expected_value(logits.detach(), centers)
    return loss, {
        "loss_critic": loss.item(),
        "critic_value_mean": q.mean().item(),
        "target_value_mean": y.mean().item(),
        "td_error_mean": (y - q).abs().mean().item(),
        "next_log_prob_mean": next_log_prob.mean().item(),
        "critic_valid_fraction": valid.mean().item(),
    }


def actor_loss(model: TinyFlux, s, alpha, config) -> tuple[Tensor, Tensor, dict]:
    """alpha * log pi(a | s) - Q(s, a), a = mean chunk + knot noise; the gradient reaches the actor head only.

    The trunk runs without a gradient, and the caller holds the critic head's parameters fixed. Returns the
    loss and the log prob ``(B,)`` (for ``alpha_loss``).
    """
    with torch.no_grad():
        obs = model.observe(*s)
    mean, log_std = model.act(obs)
    chunk, log_prob = model.actor.sample(mean, log_std)
    q = expected_value(model.q(obs, chunk), bin_centers(config, chunk.device))
    loss = (alpha * log_prob - q).mean()
    return loss, log_prob.detach(), {
        "loss_actor": loss.item(),
        "actor_q_mean": q.mean().item(),
        "log_prob_mean": log_prob.mean().item(),
        "log_std_mean": log_std.mean().item(),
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
