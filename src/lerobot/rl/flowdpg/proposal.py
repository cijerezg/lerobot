"""Metric-consistent physical-space Sobolev action-proposal engine for FlowDPG Step 1.

Solves three structural pitfalls of naive normalized-space ``a + alpha * (||a|| / ||g||) * g`` updates:
1. Per-timestep ``(60, 7)`` anchor quantile spans ``s_{k,d} = q99[k,d] - q01[k,d]`` grow up to 9.34x across
   the 2.0 s chunk: pulling ``dQ / d a_norm`` into physical degrees removes the 87x late-horizon distortion.
2. Arm anchor deltas (dims ``0..5``) and absolute gripper angle (dim ``6``) use decoupled fixed physical trust
   regions gated by ``tanh(||g||_K / g_0)`` (never proportional to ``||a||``), so stalled trajectories still
   receive decisive corrective steps while already-optimal trajectories stay stationary (``Delta -> 0``).
3. Zero-pinned Sobolev / minimum-jerk smoothing ``K = (I + l1^2 D1^T D1 + l2^4 D2^T D2)^{-1}`` enforces
   ``Delta c_{-1} = 0`` (smooth ramp-in from current ``s_t``) and smooth 30 Hz joint profiles, followed by
   exact physical joint-limit and per-frame slew clamping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lerobot.rl.flowdpg.config import Flux3CriticConfig, ProposalConfig
from lerobot.rl.flowdpg.modeling_critic import Flux3TwinCritic, ObsMemory, expected_value, q_lcb, value_bin_centers


def normalize_With_quantiles(
    value: Tensor,
    q01: Tensor,
    q99: Tensor,
    clip: float = 6.0,
) -> Tensor:
    span = (q99 - q01).clamp(min=1.0e-6)
    return (2.0 * (value - q01) / span - 1.0).clamp(-float(clip), float(clip))


def unnormalize_with_quantiles(
    norm_value: Tensor,
    q01: Tensor,
    q99: Tensor,
) -> Tensor:
    span = (q99 - q01).clamp(min=1.0e-6)
    return 0.5 * (norm_value + 1.0) * span + q01


def commands_to_normalized_anchor_chunk(
    commands_deg: Tensor,
    current_pos_deg: Tensor,
    q01: Tensor,
    q99: Tensor,
    *,
    absolute_dims: list[int],
    clip: float = 6.0,
) -> Tensor:
    """Convert absolute commands ``(B, T, D)`` + current joint pos ``(B, D)`` -> normalized anchor chunk ``(B, T, D)``."""
    d_act = commands_deg.shape[-1]
    abs_idx = [d % d_act for d in absolute_dims]
    anchor = commands_deg - current_pos_deg[:, None, :]
    if abs_idx:
        anchor = anchor.clone()
        anchor[..., abs_idx] = commands_deg[..., abs_idx]
    return normalize_With_quantiles(anchor, q01, q99, clip=clip)


def normalized_anchor_chunk_to_commands(
    norm_action: Tensor,
    current_pos_deg: Tensor,
    q01: Tensor,
    q99: Tensor,
    *,
    absolute_dims: list[int],
) -> Tensor:
    """Convert normalized anchor chunk ``(B, T, D)`` + current joint pos ``(B, D)`` -> physical commands ``(B, T, D)`` (deg)."""
    d_act = norm_action.shape[-1]
    abs_idx = [d % d_act for d in absolute_dims]
    anchor = unnormalize_with_quantiles(norm_action, q01, q99)
    commands = anchor + current_pos_deg[:, None, :]
    if abs_idx:
        commands = commands.clone()
        commands[..., abs_idx] = anchor[..., abs_idx]
    return commands


def build_zero_pinned_sobolev_kernel(
    horizon: int,
    vel_frames: float,
    acc_frames: float,
    device: torch.device | str,
) -> Tensor:
    """Return ``K = (I + l1^2 D1^T D1 + l2^4 D2^T D2)^{-1}`` ``(T, T)`` fp32 with zero-pinned pre-step ``Delta c_{-1} = 0``.

    Let ``u = [0, Delta c_0, ..., Delta c_{T-1}]`` of length ``T + 1`` (with ``u_{-1} = 0``).
    * First differences ``(D1 Delta c)_k = Delta c_k - Delta c_{k-1}`` for ``k = 0..T-1`` (penalizing ``Delta c_0 - 0``!).
    * Second differences ``(D2 Delta c)_k = Delta c_{k+1} - 2 Delta c_k + Delta c_{k-1}`` for ``k = 0..T-2``.
    """
    eye = torch.eye(horizon, dtype=torch.float64)
    # D1: (T, T) lower bidiagonal with +1 on diagonal and -1 on subdiagonal (encodes Delta c_0 - 0 at row 0).
    d1 = torch.eye(horizon, dtype=torch.float64)
    for k in range(1, horizon):
        d1[k, k - 1] = -1.0

    # D2: (T - 1, T) second-difference operator using Delta c_{-1} = 0 at row 0 (Delta c_1 - 2 Delta c_0 + 0).
    d2 = torch.zeros((max(horizon - 1, 1), horizon), dtype=torch.float64)
    if horizon >= 2:
        for k in range(horizon - 1):
            d2[k, k] = -2.0
            d2[k, k + 1] = 1.0
            if k >= 1:
                d2[k, k - 1] = 1.0

    prec = eye
    if vel_frames > 0.0:
        prec = prec + (float(vel_frames) ** 2) * (d1.T @ d1)
    if acc_frames > 0.0 and horizon >= 2:
        prec = prec + (float(acc_frames) ** 4) * (d2.T @ d2)
    kernel = torch.linalg.inv(prec).to(dtype=torch.float32, device=device)
    return kernel


def clamp_physical_trajectory(
    commands_deg: Tensor,
    reference_commands_deg: Tensor,
    clamp_limits_deg: list[list[float]],
    step_limits_deg: list[float] | None = None,
) -> Tensor:
    """Enforce physical joint angle bounds and inter-step command slew limits without erasing compliant grip preload.

    Note: ``s_t`` is the *measured* follower pose (which lags ``c_t`` during compliant brick grasping/pressing),
    whereas ``reference_commands_deg[:, 0]`` is the initial *commanded* target at ``k = 0``. Anchoring ``k = 0``
    slew around ``reference_commands_deg[:, 0]`` ensures ``Delta == 0`` preserves valid grip preload ``0.0 deg``
    while still bounding ``|c*_0 - c_0| <= max_step`` and ``|c*_k - c*_{k-1}| <= max_step`` for ``k >= 1``.
    """
    dev = commands_deg.device
    bounds = torch.tensor(clamp_limits_deg, dtype=torch.float32, device=dev)  # (D, 2)
    lo, hi = bounds[:, 0], bounds[:, 1]
    clamped = torch.clamp(commands_deg.float(), min=lo, max=hi)
    if step_limits_deg is None:
        return clamped

    max_step = torch.tensor(step_limits_deg, dtype=torch.float32, device=dev)  # (D,)
    out = clamped.clone()
    ref0 = torch.clamp(reference_commands_deg[:, 0, :].float(), min=lo, max=hi)
    delta0 = (out[:, 0, :] - ref0).clamp(min=-max_step, max=max_step)
    prev = torch.clamp(ref0 + delta0, min=lo, max=hi)
    out[:, 0, :] = prev
    for k in range(1, out.shape[1]):
        delta = (out[:, k, :] - prev).clamp(min=-max_step, max=max_step)
        prev = torch.clamp(prev + delta, min=lo, max=hi)
        out[:, k, :] = prev
    return out


@dataclass
class ActionProposalResult:
    init_norm_action: Tensor  # (B, T, D)
    proposed_norm_action: Tensor  # (B, T, D)
    init_commands_deg: Tensor  # (B, T, D)
    proposed_commands_deg: Tensor  # (B, T, D)
    grad_norm_space: Tensor  # (B, T, D) d Q_LCB / d a_norm (first step)
    grad_phys_weighted: Tensor  # (B, T, D) physical-space step-weighted gradient (first step)
    delta_commands_deg: Tensor  # (B, T, D) proposed_commands_deg - init_commands_deg
    q_lcb_init: Tensor  # (B,)
    q_lcb_proposed: Tensor  # (B,)
    q_min_init: Tensor  # (B,)
    q_min_proposed: Tensor  # (B,)
    v_state: Tensor  # (B,)
    arm_gate: Tensor  # (B,) in [0, 1]
    gripper_gate: Tensor  # (B,) in [0, 1]
    arm_k_norm: Tensor | None = None  # (B,) Sobolev norm sqrt(<g_arm, K g_arm>)
    gripper_k_norm: Tensor | None = None  # (B,) Sobolev norm sqrt(<g_grip, K g_grip>)


def _evaluate_proposal_objective(
    critic: Flux3TwinCritic,
    obs: ObsMemory,
    norm_action: Tensor,
    *,
    cfg: Flux3CriticConfig,
    valid_steps: Tensor | None,
    lcb_beta: float,
    lcb_eps: float,
    ignore_v_residual: bool = False,
) -> dict[str, Tensor]:
    """Evaluate critic Q/V, optionally bypassing ``sg(v_logits)`` to diagnose residual-logit clamping."""
    if not ignore_v_residual:
        return critic.evaluate_actions(
            obs,
            norm_action,
            valid_steps=valid_steps,
            lcb_beta=lcb_beta,
            lcb_eps=lcb_eps,
        )
    centers = value_bin_centers(cfg, norm_action.device)
    v_logits = critic.predict_v_logits(obs, target=False)
    v_val = expected_value(v_logits, centers)
    q1_raw = critic.q1_head(obs, norm_action, valid_steps=valid_steps, v_logits=None)
    q1_val = expected_value(q1_raw, centers)
    if critic.q2_head is not None:
        q2_raw = critic.q2_head(obs, norm_action, valid_steps=valid_steps, v_logits=None)
        q2_val = expected_value(q2_raw, centers)
        q_min_v = torch.minimum(q1_val, q2_val)
        q_lcb_v = q_lcb(q1_val, q2_val, beta=lcb_beta, eps=lcb_eps)
    else:
        q_min_v = q1_val
        q_lcb_v = q1_val
    return {"v": v_val, "q_min": q_min_v, "q_lcb": q_lcb_v}


def propose_improved_actions(
    critic: Flux3TwinCritic,
    obs: ObsMemory,
    init_norm_action: Tensor,
    current_pos_deg: Tensor,
    q01: Tensor,
    q99: Tensor,
    *,
    cfg: Flux3CriticConfig,
    proposal_cfg: ProposalConfig | None = None,
    valid_steps: Tensor | None = None,
    use_sobolev_smoothing: bool = True,
    enforce_step_slew: bool = True,
    ignore_v_residual: bool = False,
) -> ActionProposalResult:
    """Compute FlowDPG action-chunk proposal ``a*`` from ``(M(s_t), a_0)`` in fp32 with reused ``ObsMemory``."""
    pcfg = cfg.proposal if proposal_cfg is None else proposal_cfg
    dev = init_norm_action.device
    b, t, d_act = init_norm_action.shape
    q01_f = q01.to(device=dev, dtype=torch.float32)
    q99_f = q99.to(device=dev, dtype=torch.float32)
    if q01_f.ndim == 1:
        q01_f = q01_f.unsqueeze(0).expand(t, -1)
        q99_f = q99_f.unsqueeze(0).expand(t, -1)
    span = (q99_f - q01_f).clamp(min=1.0e-6)  # (T, D)
    cur_pos = current_pos_deg.to(device=dev, dtype=torch.float32)

    w_d = torch.tensor(pcfg.joint_step_scales_deg, dtype=torch.float32, device=dev)  # (D,)
    if use_sobolev_smoothing:
        kernel = build_zero_pinned_sobolev_kernel(
            t, pcfg.sobolev_vel_frames, pcfg.sobolev_acc_frames, device=dev
        )
    else:
        kernel = torch.eye(t, dtype=torch.float32, device=dev)

    abs_dims = sorted({d % d_act for d in cfg.delta_absolute_dims})
    arm_dims = [d for d in range(d_act) if d not in abs_dims]

    init_cmds = normalized_anchor_chunk_to_commands(
        init_norm_action.float(), cur_pos, q01_f, q99_f, absolute_dims=cfg.delta_absolute_dims
    )
    a_cur = init_norm_action.detach().float().clone()
    cmds_cur = init_cmds.clone()

    first_grad_norm: Tensor | None = None
    first_grad_phys: Tensor | None = None
    first_eval: dict[str, Tensor] | None = None
    last_arm_gate = torch.zeros(b, dtype=torch.float32, device=dev)
    last_grip_gate = torch.zeros(b, dtype=torch.float32, device=dev)
    first_arm_knorm = torch.zeros(b, dtype=torch.float32, device=dev)
    first_grip_knorm = torch.zeros(b, dtype=torch.float32, device=dev)

    n_iters = max(int(pcfg.num_ascent_steps), 1)
    step_scale = 1.0 / np.sqrt(float(n_iters))

    was_training = critic.training
    critic.eval()
    try:
        for step_i in range(n_iters):
            a_leaf = a_cur.detach().requires_grad_(True)
            with torch.enable_grad():
                ev = _evaluate_proposal_objective(
                    critic,
                    obs,
                    a_leaf,
                    cfg=cfg,
                    valid_steps=valid_steps,
                    lcb_beta=pcfg.lcb_beta,
                    lcb_eps=pcfg.lcb_eps,
                    ignore_v_residual=ignore_v_residual,
                )
                grad_a = torch.autograd.grad(ev["q_lcb"].sum(), a_leaf, retain_graph=False, create_graph=False)[0].float()

            # Pull gradient into physical joint coordinates weighted by per-joint step scales w_d:
            # dQ / d c_{k,d} = (2 / span_{k,d}) * (dQ / d a_{k,d})
            g_phys_w = grad_a * (2.0 * w_d[None, None, :] / span[None, :, :])  # (B, T, D)
            if valid_steps is not None:
                v_mask = (torch.arange(t, device=dev)[None, :] < valid_steps.to(dev)[:, None]).unsqueeze(-1).float()
                g_phys_w = g_phys_w * v_mask

            if step_i == 0:
                first_grad_norm = grad_a.detach()
                first_grad_phys = g_phys_w.detach()
                first_eval = {k: v.detach() for k, v in ev.items()}

            # Apply zero-pinned Sobolev kernel along time axis: d_tilde = K @ g_phys_w
            d_tilde = torch.einsum("tk,bkd->btd", kernel, g_phys_w)

            delta_cmds = torch.zeros_like(cmds_cur)
            # 1. Arm update (dims 0..5)
            if arm_dims:
                g_arm = g_phys_w[:, :, arm_dims]
                d_arm = d_tilde[:, :, arm_dims]
                k_norm_sq = (g_arm * d_arm).sum(dim=(1, 2)).clamp(min=0.0)
                k_norm = torch.where(k_norm_sq > 0.0, torch.sqrt(k_norm_sq), torch.zeros_like(k_norm_sq))
                if step_i == 0:
                    first_arm_knorm = k_norm.detach()
                gate_denom = float(pcfg.arm_grad_gate_norm)
                gate_arm = (
                    torch.tanh(k_norm / gate_denom)
                    if gate_denom > 0.0
                    else (k_norm > 1.0e-12).to(k_norm.dtype)
                )
                last_arm_gate = gate_arm.detach()

                # Physical degree step direction: w_d * d_tilde
                dir_deg = d_arm * w_d[None, None, arm_dims]
                rms_deg = torch.sqrt(dir_deg.square().mean(dim=(1, 2)) + 1.0e-12)
                scale_arm = (float(pcfg.arm_trust_rms_deg) * step_scale * gate_arm / rms_deg)[:, None, None]
                delta_cmds[:, :, arm_dims] = dir_deg * scale_arm

            # 2. Gripper / absolute-dim update (dim 6)
            if abs_dims:
                g_grip = g_phys_w[:, :, abs_dims]
                d_grip = d_tilde[:, :, abs_dims]
                k_norm_g_sq = (g_grip * d_grip).sum(dim=(1, 2)).clamp(min=0.0)
                k_norm_g = torch.where(k_norm_g_sq > 0.0, torch.sqrt(k_norm_g_sq), torch.zeros_like(k_norm_g_sq))
                if step_i == 0:
                    first_grip_knorm = k_norm_g.detach()
                gate_g_denom = float(pcfg.gripper_grad_gate_norm)
                gate_grip = (
                    torch.tanh(k_norm_g / gate_g_denom)
                    if gate_g_denom > 0.0
                    else (k_norm_g > 1.0e-12).to(k_norm_g.dtype)
                )
                last_grip_gate = gate_grip.detach()

                dir_g_deg = d_grip * w_d[None, None, abs_dims]
                rms_g_deg = torch.sqrt(dir_g_deg.square().mean(dim=(1, 2)) + 1.0e-12)
                scale_grip = (float(pcfg.gripper_trust_rms_deg) * step_scale * gate_grip / rms_g_deg)[:, None, None]
                delta_cmds[:, :, abs_dims] = dir_g_deg * scale_grip

            if valid_steps is not None:
                v_mask = (torch.arange(t, device=dev)[None, :] < valid_steps.to(dev)[:, None]).unsqueeze(-1).float()
                delta_cmds = delta_cmds * v_mask

            cmds_next = clamp_physical_trajectory(
                cmds_cur + delta_cmds,
                cmds_cur,
                pcfg.action_clamp_limits_deg,
                pcfg.action_step_limits_deg if enforce_step_slew else None,
            )
            a_next = commands_to_normalized_anchor_chunk(
                cmds_next,
                cur_pos,
                q01_f,
                q99_f,
                absolute_dims=cfg.delta_absolute_dims,
                clip=cfg.normalization_clip,
            )
            cmds_cur = cmds_next
            a_cur = a_next

        with torch.no_grad():
            final_ev = _evaluate_proposal_objective(
                critic,
                obs,
                a_cur,
                cfg=cfg,
                valid_steps=valid_steps,
                lcb_beta=pcfg.lcb_beta,
                lcb_eps=pcfg.lcb_eps,
                ignore_v_residual=ignore_v_residual,
            )
    finally:
        critic.train(was_training)

    assert first_eval is not None and first_grad_norm is not None and first_grad_phys is not None
    return ActionProposalResult(
        init_norm_action=init_norm_action.detach().float(),
        proposed_norm_action=a_cur.detach(),
        init_commands_deg=init_cmds.detach(),
        proposed_commands_deg=cmds_cur.detach(),
        grad_norm_space=first_grad_norm,
        grad_phys_weighted=first_grad_phys,
        delta_commands_deg=(cmds_cur - init_cmds).detach(),
        q_lcb_init=first_eval["q_lcb"],
        q_lcb_proposed=final_ev["q_lcb"].detach(),
        q_min_init=first_eval["q_min"],
        q_min_proposed=final_ev["q_min"].detach(),
        v_state=first_eval["v"],
        arm_gate=last_arm_gate,
        gripper_gate=last_grip_gate,
        arm_k_norm=first_arm_knorm,
        gripper_k_norm=first_grip_knorm,
    )
