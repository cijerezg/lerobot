"""Training, evaluation, and checkpointing engine for ``Flux3TwinCritic`` (Proposal C 3.21B Single-Critic default)."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from lerobot.policies.flux3.f3.text_encoder import load_text_encoder, text_context
from lerobot.rl.flowdpg.config import Flux3CriticConfig
from lerobot.rl.flowdpg.dataset import ChainedCriticDataset
from lerobot.rl.flowdpg.ik_redirects import _get_thread_arm, synthesize_ik_redirect_pair
from lerobot.rl.flowdpg.modeling_critic import (
    Flux3TextStem,
    Flux3TwinCritic,
    ObsMemory,
    _resolve_dit_params,
    _resolve_safetensors_file,
    expected_value,
    hl_gauss_target,
    pack_text_context,
    q_lcb,
    smooth_expectile_weights,
    value_bin_centers,
)
from lerobot.rl.flowdpg.proposal import commands_to_normalized_anchor_chunk, propose_improved_actions
from lerobot.rl.stochastic_rounding_adamw import StochasticRoundingAdamW

logger = logging.getLogger(__name__)


def _eval_q_pair(q1_logits: Tensor, q2_logits: Tensor | None, centers: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(q_min, q_lcb_val, twin_gap)`` seamlessly for single-critic (``q2_logits is None``) or twin."""
    q1 = expected_value(q1_logits, centers)
    if q2_logits is None:
        return q1, q1, torch.zeros_like(q1)
    q2 = expected_value(q2_logits, centers)
    return torch.minimum(q1, q2), q_lcb(q1, q2), (q1 - q2).abs()


class CaptionContextCache:
    """CPU-resident Qwen3-VL (+ optional frozen 5-block ``Flux3TextStem``) cache with automatic GPU offload."""

    def __init__(
        self,
        cfg: Flux3CriticConfig,
        *,
        text_encoder: nn.Module | None = None,
        text_stem: Flux3TextStem | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.cfg = cfg
        self.dtype = dtype
        self.text_encoder = text_encoder
        self.text_stem = text_stem
        if self.text_stem is None and cfg.precompute_text_stem:
            self.text_stem = Flux3TextStem(_resolve_dit_params(cfg)).to(dtype=dtype)
            ckpt_src = cfg.init_checkpoint_path or cfg.fallback_trunk_weights
            if ckpt_src is not None:
                try:
                    resolved = _resolve_safetensors_file(ckpt_src)
                except FileNotFoundError:
                    resolved = _resolve_safetensors_file(cfg.fallback_trunk_weights) if cfg.fallback_trunk_weights else None
                if resolved is not None:
                    self.text_stem.load_from_flux3_checkpoint(resolved)
        self._cache: dict[str, tuple[Tensor, Tensor]] = {}  # caption -> (emb [L, D], mask [L] bool)
        self.offloaded: bool = False

    def ensure_encoder(self, device: torch.device | str) -> nn.Module:
        if self.text_encoder is None:
            self.text_encoder = load_text_encoder(
                self.cfg.text_encoder_id, device=str(device), compile_model=False
            )
            self.text_encoder.eval()
            self.text_encoder.requires_grad_(False)
        return self.text_encoder

    @torch.no_grad()
    def _encode_single(self, caption: str, device: torch.device | str) -> tuple[Tensor, Tensor]:
        enc = self.ensure_encoder(device)
        raw_ctx = text_context(enc, caption, device, fixed_length=self.cfg.text_fixed_length)  # (1, L, 20480)
        mask = (raw_ctx[0] != 0).any(dim=-1)
        if mask.numel() > 0:
            mask = mask.clone()
            mask[0] = True
        if self.text_stem is not None:
            self.text_stem.to(device)
            out = self.text_stem(raw_ctx.to(device=device, dtype=self.dtype), ctx_mask=mask.unsqueeze(0).to(device))[0]
        else:
            out = raw_ctx[0]
        return out.detach().to(device="cpu", dtype=self.dtype), mask.detach().to(device="cpu", dtype=torch.bool)

    @torch.no_grad()
    def warm_and_offload(self, captions: set[str], device: torch.device | str) -> None:
        missing = sorted(c for c in captions if c not in self._cache)
        if missing:
            enc = self.ensure_encoder(device)
            enc.to(device)
            if self.text_stem is not None:
                self.text_stem.to(device)
            for cap in missing:
                self._cache[cap] = self._encode_single(cap, device)
        if self.cfg.offload_text_encoder and not self.offloaded:
            if self.text_encoder is not None:
                self.text_encoder.to("cpu")
            if self.text_stem is not None:
                self.text_stem.to("cpu")
            self.offloaded = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info(
                "[CaptionContextCache] Warmed %d captions (precompute_text_stem=%s) and offloaded text models to CPU",
                len(self._cache),
                bool(self.text_stem is not None),
            )

    @torch.no_grad()
    def encode_batch(self, captions: list[str], device: torch.device | str) -> dict[str, Tensor]:
        rows: list[Tensor] = []
        masks: list[Tensor] = []
        for cap in captions:
            hit = self._cache.get(cap)
            if hit is None:
                enc_dev = "cpu" if self.offloaded else device
                hit = self._encode_single(cap, enc_dev)
                self._cache[cap] = hit
            rows.append(hit[0])
            masks.append(hit[1])

        if len({r.shape[0] for r in rows}) == 1:
            stacked = torch.stack(rows, dim=0).to(device=device, non_blocking=True)
            stacked_mask = torch.stack(masks, dim=0).to(device=device, non_blocking=True)
        else:
            max_len = max(r.shape[0] for r in rows)
            feat_dim = rows[0].shape[1]
            stacked_cpu = torch.zeros((len(rows), max_len, feat_dim), dtype=self.dtype)
            mask_cpu = torch.zeros((len(rows), max_len), dtype=torch.bool)
            for i, (r, m) in enumerate(zip(rows, masks, strict=True)):
                stacked_cpu[i, : r.shape[0]] = r
                mask_cpu[i, : m.shape[0]] = m
            stacked = stacked_cpu.to(device=device, non_blocking=True)
            stacked_mask = mask_cpu.to(device=device, non_blocking=True)
        return pack_text_context(stacked, ctx_mask=stacked_mask)


def slice_obs_memory(obs: ObsMemory, indices: Tensor) -> ObsMemory:
    k = int(indices.numel())
    pe = obs.pe[indices] if obs.pe.shape[0] == obs.tokens.shape[0] else obs.pe.expand(k, *obs.pe.shape[1:])
    mask = obs.mask[indices] if obs.mask is not None else None
    return ObsMemory(tokens=obs.tokens[indices], pe=pe, lengths=obs.lengths, mask=mask)


def _repeat_obs_memory_2x(obs: ObsMemory) -> ObsMemory:
    tok2 = torch.cat([obs.tokens, obs.tokens], dim=0)
    k = obs.tokens.shape[0]
    pe_k = obs.pe if obs.pe.shape[0] == k else obs.pe.expand(k, *obs.pe.shape[1:])
    pe2 = torch.cat([pe_k, pe_k], dim=0)
    mask2 = torch.cat([obs.mask, obs.mask], dim=0) if obs.mask is not None else None
    return ObsMemory(tokens=tok2, pe=pe2, lengths=obs.lengths, mask=mask2)


def compute_critic_microbatch_loss(
    critic: Flux3TwinCritic,
    batch: dict[str, Any],
    caption_cache: CaptionContextCache,
    cfg: Flux3CriticConfig,
) -> tuple[Tensor, dict[str, float]]:
    """Compute IQL Critic TD loss + Smooth Distributional Expectile V loss + Time-Dilation + Lip GP."""
    dev = batch["norm_actions"].device
    centers = value_bin_centers(cfg, dev)

    # 1. Bootstrap target y_Q = R_t + b_t * V_target(s_{t+60}) + terminal_value_t
    with torch.no_grad():
        y_raw = batch["chunk_return"].float() + batch["terminal_value"].float()
        if batch["next_obs"] is not None and batch["interior_slots"].numel() > 0:
            next_txt = caption_cache.encode_batch(batch["next_captions"], dev)
            next_mem = critic.observe({**next_txt, **batch["next_obs"]})
            next_v_logits = critic.predict_v_logits(next_mem, target=True)
            next_v = expected_value(next_v_logits, centers)
            slots = batch["interior_slots"]
            y_raw[slots] = batch["chunk_return"][slots].float() + batch["bootstrap"][slots].float() * next_v
        y_q = y_raw.clamp(cfg.value_min, cfg.value_max)
        q_target_dist = hl_gauss_target(y_q, centers, cfg.hl_gauss_sigma_ratio)

    # 2. Single trunk forward on s_t shared across V, Q, EMA Q_target, time-dilation, IK redirects, and grad penalty!
    q_valid_steps = batch["valid_steps"] if cfg.use_oracle_valid_steps_in_q else None
    cur_txt = caption_cache.encode_batch(batch["captions"], dev)
    obs_mem = critic.observe({**cur_txt, **batch["obs"]})

    v_logits = critic.predict_v_logits(obs_mem, target=False)
    v_pred = expected_value(v_logits, centers)

    q1_logits, q2_logits = critic.predict_q_twin_logits(
        obs_mem,
        batch["norm_actions"],
        valid_steps=q_valid_steps,
        v_logits=v_logits,
        target=False,
    )
    loss_q1 = F.cross_entropy(q1_logits.float(), q_target_dist, reduction="mean")
    if q2_logits is not None:
        loss_q2 = F.cross_entropy(q2_logits.float(), q_target_dist, reduction="mean")
        loss_q = 0.5 * (loss_q1 + loss_q2)
    else:
        loss_q = loss_q1

    # 3. Distributional expectile V loss against EMA target critic q_bar
    with torch.no_grad():
        tq1_logits, tq2_logits = critic.predict_q_twin_logits(
            obs_mem,
            batch["norm_actions"],
            valid_steps=q_valid_steps,
            target=True,
        )
        q_bar, _, _ = _eval_q_pair(tq1_logits, tq2_logits, centers)
        q_bar = q_bar.clamp(cfg.value_min, cfg.value_max)
        v_target_dist = hl_gauss_target(q_bar, centers, cfg.hl_gauss_sigma_ratio)
        exp_weights = smooth_expectile_weights(q_bar, v_pred, cfg.expectile_tau, cfg.expectile_smooth_delta)

    v_ce = F.cross_entropy(v_logits.float(), v_target_dist, reduction="none")
    tv_mask = batch.get("train_v_mask")
    if tv_mask is not None:
        if bool(tv_mask.any()):
            ew_sub = exp_weights[tv_mask]
            loss_v = (ew_sub * v_ce[tv_mask]).mean() / max(float(ew_sub.mean().item()), 1.0e-6)
        else:
            loss_v = v_logits.float().sum() * 0.0
    else:
        loss_v = (exp_weights * v_ce).mean() / max(float(exp_weights.mean().item()), 1.0e-6)

    # 4. Optional 25% in-state half-speed time-dilation counterfactuals (reuses obs_mem[dil_slots]!)
    loss_dilated = torch.zeros((), device=dev, dtype=torch.float32)
    q_true_minus_dilated = 0.0
    q_true_above_dilated = 0.0
    dil = batch.get("dilated")
    if dil is not None and dil["batch_slots"].numel() > 0:
        d_slots = dil["batch_slots"]
        with torch.no_grad():
            d_next_txt = caption_cache.encode_batch(dil["next_captions"], dev)
            d_next_mem = critic.observe({**d_next_txt, **dil["next_obs"]})
            d_next_v = expected_value(critic.predict_v_logits(d_next_mem, target=True), centers)
            y_dil = (dil["chunk_return"].float() + float(dil["bootstrap"]) * d_next_v).clamp(
                cfg.value_min, cfg.value_max
            )
            dil_target_dist = hl_gauss_target(y_dil, centers, cfg.hl_gauss_sigma_ratio)

        sub_mem = slice_obs_memory(obs_mem, d_slots)
        sub_v_logits = v_logits[d_slots].detach()
        dq1_logits, dq2_logits = critic.predict_q_twin_logits(
            sub_mem,
            dil["norm_actions"],
            valid_steps=None,
            v_logits=sub_v_logits,
            target=False,
        )
        d_loss1 = F.cross_entropy(dq1_logits.float(), dil_target_dist, reduction="mean")
        loss_dilated = (
            0.5 * (d_loss1 + F.cross_entropy(dq2_logits.float(), dil_target_dist, reduction="mean"))
            if dq2_logits is not None
            else d_loss1
        )
        with torch.no_grad():
            q_dil, _, _ = _eval_q_pair(dq1_logits, dq2_logits, centers)
            q_orig, _, _ = _eval_q_pair(
                q1_logits[d_slots].detach(),
                q2_logits[d_slots].detach() if q2_logits is not None else None,
                centers,
            )
            q_true_minus_dilated = float((q_orig - q_dil).mean().item())
            q_true_above_dilated = float((q_orig > q_dil).float().mean().item())

    # 4b. In-state 2x2 spatial IK-redirect supervision: {c_true, c_swap} x {a_recon, a_redirect} at fixed s_t
    # Strictly trains Q + trunk (never V!) so q1_head and trunk cross-attention ground board coordinates to action destinations.
    loss_redirect = torch.zeros((), device=dev, dtype=torch.float32)
    has_redir_metrics = False
    redir_instate_gap = 0.0
    redir_swapped_gap = 0.0
    redir_ca_interaction = 0.0
    redir_quad_win = 0.0
    redir = batch.get("ik_redirect")
    if redir is not None and redir["batch_slots"].numel() > 0 and cfg.ik_redirect_loss_weight > 0.0:
        r_slots = redir["batch_slots"]
        k_red = int(r_slots.numel())
        with torch.no_grad():
            y_pos_r = y_q[r_slots]
            y_w_full = redir["wrong_target_rtg"].float().clamp(cfg.value_min, cfg.value_max)
            alpha_r = redir["penalty_alpha"].float().clamp(0.0, 1.0)
            y_neg_r = ((1.0 - alpha_r) * y_pos_r + alpha_r * y_w_full).clamp(cfg.value_min, cfg.value_max)
            pos_dist_r = hl_gauss_target(y_pos_r, centers, cfg.hl_gauss_sigma_ratio)
            neg_dist_r = hl_gauss_target(y_neg_r, centers, cfg.hl_gauss_sigma_ratio)

        act_2k = torch.cat([redir["recon_norm_actions"], redir["redirect_norm_actions"]], dim=0)

        # Row 1 (true caption c_true): reuses obs_mem[r_slots] (0 extra trunk forward!)
        mem_tc = slice_obs_memory(obs_mem, r_slots)
        v_tc_2k = (
            torch.cat([v_logits[r_slots].detach(), v_logits[r_slots].detach()], dim=0)
            if cfg.use_advantage_residual_logits
            else None
        )
        tc_q1, tc_q2 = critic.predict_q_twin_logits(
            _repeat_obs_memory_2x(mem_tc),
            act_2k,
            valid_steps=None,
            v_logits=v_tc_2k,
            target=False,
        )
        tc_tgt = torch.cat([pos_dist_r, neg_dist_r], dim=0)

        # Row 2 (swapped target caption c_swap): runs trunk on identical visual/state/depth tensors + swapped text
        sub_obs = {k_o: v_o[r_slots] for k_o, v_o in batch["obs"].items()}
        sw_txt = caption_cache.encode_batch(redir["swap_captions"], dev)
        mem_sc = critic.observe({**sw_txt, **sub_obs})
        if cfg.ik_redirect_include_swapped_positive:
            v_sc_2k = None
            if cfg.use_advantage_residual_logits:
                with torch.no_grad():
                    v_sc_1 = critic.predict_v_logits(mem_sc, target=False).detach()
                v_sc_2k = torch.cat([v_sc_1, v_sc_1], dim=0)
            sc_q1, sc_q2 = critic.predict_q_twin_logits(
                _repeat_obs_memory_2x(mem_sc),
                act_2k,
                valid_steps=None,
                v_logits=v_sc_2k,
                target=False,
            )
            sc_tgt = torch.cat([neg_dist_r, pos_dist_r], dim=0)
        else:
            v_sc_1 = None
            if cfg.use_advantage_residual_logits:
                with torch.no_grad():
                    v_sc_1 = critic.predict_v_logits(mem_sc, target=False).detach()
            sc_q1, sc_q2 = critic.predict_q_twin_logits(
                mem_sc,
                redir["recon_norm_actions"],
                valid_steps=None,
                v_logits=v_sc_1,
                target=False,
            )
            sc_tgt = neg_dist_r

        all_rq1 = torch.cat([tc_q1, sc_q1], dim=0)
        all_rtgt = torch.cat([tc_tgt, sc_tgt], dim=0)
        r_loss1 = F.cross_entropy(all_rq1.float(), all_rtgt, reduction="mean")
        if tc_q2 is not None and sc_q2 is not None:
            all_rq2 = torch.cat([tc_q2, sc_q2], dim=0)
            loss_redirect = 0.5 * (r_loss1 + F.cross_entropy(all_rq2.float(), all_rtgt, reduction="mean"))
        else:
            loss_redirect = r_loss1

        with torch.no_grad():
            has_redir_metrics = True
            q_tc_all, _, _ = _eval_q_pair(tc_q1.detach(), tc_q2.detach() if tc_q2 is not None else None, centers)
            q_tc_rec, q_tc_red = q_tc_all[:k_red], q_tc_all[k_red:]
            redir_instate_gap = float((q_tc_rec - q_tc_red).mean().item())
            if cfg.ik_redirect_include_swapped_positive:
                q_sc_all, _, _ = _eval_q_pair(sc_q1.detach(), sc_q2.detach() if sc_q2 is not None else None, centers)
                q_sc_rec, q_sc_red = q_sc_all[:k_red], q_sc_all[k_red:]
                redir_swapped_gap = float((q_sc_red - q_sc_rec).mean().item())
                redir_ca_interaction = float((0.5 * ((q_tc_rec - q_tc_red) + (q_sc_red - q_sc_rec))).mean().item())
                redir_quad_win = float(((q_tc_rec > q_tc_red) & (q_sc_red > q_sc_rec)).float().mean().item())

    # 5. One-sided smooth-perturbation Lipschitz gradient penalty on dQ / da (detached trunk M(s_t))
    loss_gp = torch.zeros((), device=dev, dtype=torch.float32)
    grad_a_rms = 0.0
    if cfg.grad_penalty_weight > 0.0:
        det_mem = ObsMemory(obs_mem.tokens.detach(), obs_mem.pe, obs_mem.lengths, obs_mem.mask)
        b_sz, t_sz, d_sz = batch["norm_actions"].shape
        knots = torch.randn((b_sz, 3, d_sz), device=dev, dtype=torch.float32) * float(cfg.grad_penalty_noise_std)
        noise = F.interpolate(knots.transpose(1, 2), size=t_sz, mode="linear", align_corners=True).transpose(1, 2)
        a_noisy = (batch["norm_actions"].detach().float() + noise).clamp(
            -cfg.normalization_clip, cfg.normalization_clip
        )
        a_noisy.requires_grad_(True)
        with sdpa_kernel(SDPBackend.MATH):
            nq1_logits, nq2_logits = critic.predict_q_twin_logits(
                det_mem,
                a_noisy,
                valid_steps=q_valid_steps,
                v_logits=v_logits.detach(),
                target=False,
            )
            _, nq_obj, _ = _eval_q_pair(nq1_logits, nq2_logits, centers)
            g_a = torch.autograd.grad(
                nq_obj.sum(),
                a_noisy,
                create_graph=critic.training,
                retain_graph=critic.training,
            )[0].float()
        g_norm = torch.sqrt(g_a.square().sum(dim=(1, 2)) + 1.0e-12)
        grad_a_rms = float(g_norm.mean().item())
        excess = F.relu(g_norm - float(cfg.grad_penalty_max_norm))
        loss_gp = float(cfg.grad_penalty_weight) * excess.square().mean()

    total_loss = loss_q + loss_v + 0.5 * loss_dilated + float(cfg.ik_redirect_loss_weight) * loss_redirect + loss_gp

    # 6. Action-awareness & held-out semantic ranking diagnostics (no_grad)
    with torch.no_grad():
        q_min, _, twin_gap = _eval_q_pair(
            q1_logits.detach(), q2_logits.detach() if q2_logits is not None else None, centers
        )

        det_mem_eval = ObsMemory(obs_mem.tokens.detach(), obs_mem.pe, obs_mem.lengths, obs_mem.mask)
        if q_min.numel() > 1:
            oq1, oq2 = critic.predict_q_twin_logits(
                det_mem_eval,
                batch["norm_actions"].roll(1, dims=0),
                valid_steps=q_valid_steps.roll(1, dims=0) if q_valid_steps is not None else None,
                v_logits=v_logits.detach(),
                target=False,
            )
            q_other, _, _ = _eval_q_pair(oq1, oq2, centers)
            q_other_abs = float((q_min - q_other).abs().mean().item())
            q_above_other = float((q_min > q_other).float().mean().item())
        else:
            q_other_abs = 0.0
            q_above_other = 0.5

        rtg = batch["return_to_go"].float()
        fin = torch.isfinite(rtg)
        corr_rtg = 0.0
        mae_rtg = 0.0
        if int(fin.sum().item()) >= 3:
            qf, gf = q_min[fin], rtg[fin]
            mae_rtg = float((qf - gf).abs().mean().item())
            q_std = float(qf.std().item())
            g_std = float(gf.std().item())
            if q_std > 1e-6 and g_std > 1e-6:
                corr_rtg = float(((qf - qf.mean()) * (gf - gf.mean())).mean().item() / (q_std * g_std))

        w_flag = batch.get("wrong_subtask_mask")
        is_wrong = w_flag if w_flag is not None else torch.zeros_like(batch["annot_mistake"])
        p_flag = batch.get("ep_placed_mask")
        hf_flag = batch.get("ep_hard_fail_mask")

        q_on_succ = float(q_min[p_flag].mean().item()) if (p_flag is not None and bool(p_flag.any())) else float("nan")
        q_on_wrong = float(q_min[is_wrong].mean().item()) if bool(is_wrong.any()) else float("nan")
        q_on_hfail = float(q_min[hf_flag].mean().item()) if (hf_flag is not None and bool(hf_flag.any())) else float("nan")

        q_probs = F.softmax(q1_logits.detach().float(), dim=-1)
        q_entropy = float((-(q_probs * (q_probs.clamp_min(1e-12)).log()).sum(dim=-1)).mean().item())

        q_wrong_gap = (
            float((q_min[~is_wrong].mean() - q_min[is_wrong].mean()).item())
            if bool(is_wrong.any() and (~is_wrong).any())
            else float("nan")
        )
        m_flag = batch["annot_mistake"]
        q_flag = batch["annot_quality_high"]
        real_clean = (~m_flag) & (~is_wrong)
        real_mist = m_flag & (~is_wrong)
        q_clean_gap = (
            float((q_min[real_clean].mean() - q_min[real_mist].mean()).item())
            if bool(real_mist.any() and real_clean.any())
            else float("nan")
        )
        clean_q_high = real_clean & q_flag
        clean_q_std = real_clean & (~q_flag)
        q_qual_gap = (
            float((q_min[clean_q_high].mean() - q_min[clean_q_std].mean()).item())
            if bool(clean_q_high.any() and clean_q_std.any())
            else float("nan")
        )

    metrics: dict[str, float] = {
        "loss/total": float(total_loss.detach().item()),
        "loss/q": float(loss_q.detach().item()),
        "loss/v": float(loss_v.detach().item()),
        "loss/dilated": float(loss_dilated.detach().item()),
        "loss/ik_redirect": float(loss_redirect.detach().item()),
        "loss/grad_penalty": float(loss_gp.detach().item()),
        "critic/q_mean": float(q_min.mean().item()),
        "critic/v_mean": float(v_pred.detach().mean().item()),
        "critic/v_minus_q": float((v_pred.detach() - q_min).mean().item()),
        "critic/q_twin_gap": float(twin_gap.mean().item()),
        "critic/td_error": float((q_min - y_q).abs().mean().item()),
        "critic/mae_return_to_go": mae_rtg,
        "critic/corr_return_to_go": corr_rtg,
        "critic/q_other_abs_change": q_other_abs,
        "critic/q_data_above_other": q_above_other,
        "critic/grad_a_norm": grad_a_rms,
    }
    if dil is not None and dil["batch_slots"].numel() > 0:
        metrics["critic/q_true_minus_dilated"] = q_true_minus_dilated
        metrics["critic/q_true_above_dilated"] = q_true_above_dilated
    if has_redir_metrics:
        metrics["critic/redir_instate_gap"] = redir_instate_gap
        if cfg.ik_redirect_include_swapped_positive:
            metrics["critic/redir_swapped_gap"] = redir_swapped_gap
            metrics["critic/redir_ca_interaction"] = redir_ca_interaction
            metrics["critic/redir_quad_win"] = redir_quad_win
    if not math.isnan(q_clean_gap):
        metrics["heldout/q_clean_minus_mistake"] = q_clean_gap
    if not math.isnan(q_qual_gap):
        metrics["heldout/q_quality_high_minus_std"] = q_qual_gap
    if not math.isnan(q_wrong_gap):
        metrics["critic/q_real_minus_wrong_subtask"] = q_wrong_gap
    if not math.isnan(q_on_succ):
        metrics["critic/q_on_success"] = q_on_succ
    if not math.isnan(q_on_wrong):
        metrics["critic/q_on_wrong_subtask"] = q_on_wrong
    if not math.isnan(q_on_hfail):
        metrics["critic/q_on_hard_fail"] = q_on_hfail
    metrics["critic/q_entropy"] = q_entropy

    return total_loss, metrics


def _lr_multiplier(step: int, warmup_steps: int, cooldown_steps: int, total_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    cooldown_start = total_steps - cooldown_steps
    if cooldown_steps > 0 and step >= cooldown_start:
        rem = max(total_steps - step, 0)
        return float(rem) / float(max(cooldown_steps, 1))
    return 1.0


def build_critic_optimizer(critic: Flux3TwinCritic, cfg: Flux3CriticConfig) -> torch.optim.Optimizer:
    groups = critic.parameter_groups()
    cls = StochasticRoundingAdamW if cfg.optimizer_stochastic_rounding else torch.optim.AdamW
    kwargs: dict[str, Any] = {
        "betas": cfg.optimizer_betas,
        "weight_decay": cfg.optimizer_weight_decay,
        "eps": 1.0e-8,
    }
    if cls is StochasticRoundingAdamW:
        return cls(groups, seed=cfg.seed, **kwargs)
    return cls(groups, **kwargs)


def save_critic_checkpoint(
    out_dir: str | Path,
    step: int,
    critic: Flux3TwinCritic,
    cfg: Flux3CriticConfig,
    *,
    text_stem: Flux3TextStem | None = None,
) -> Path:
    ckpt_dir = Path(out_dir) / "checkpoints" / f"{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in critic.state_dict().items()}
    save_file(sd, str(ckpt_dir / "critic.safetensors"))
    if text_stem is not None:
        ts_sd = {k: v.detach().cpu().contiguous() for k, v in text_stem.state_dict().items()}
        save_file(ts_sd, str(ckpt_dir / "text_stem.safetensors"))
    (ckpt_dir / "critic_config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    last_link = Path(out_dir) / "checkpoints" / "last"
    if last_link.is_symlink() or last_link.exists():
        last_link.unlink()
    last_link.symlink_to(ckpt_dir.name)
    logger.info("[FlowDPGCritic] Saved checkpoint -> %s", ckpt_dir)
    return ckpt_dir


def load_critic_checkpoint(
    ckpt_dir_or_file: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype_override: str | None = None,
) -> tuple[Flux3TwinCritic, Flux3CriticConfig, Flux3TextStem | None]:
    p = Path(ckpt_dir_or_file)
    if p.is_file():
        weights_file = p
        ckpt_dir = p.parent
    else:
        weights_file = p / "critic.safetensors"
        ckpt_dir = p
    cfg_file = ckpt_dir / "critic_config.json"

    raw_cfg = json.loads(cfg_file.read_text())
    from lerobot.rl.flowdpg.config import DatasetSourceSpec, ProposalConfig

    raw_cfg["sources"] = [DatasetSourceSpec(**s) for s in raw_cfg.get("sources", ())]
    raw_cfg["proposal"] = ProposalConfig(**raw_cfg.get("proposal", {}))
    raw_cfg["canvas_hw"] = tuple(raw_cfg["canvas_hw"])
    raw_cfg["image_storage_size"] = tuple(raw_cfg["image_storage_size"])
    raw_cfg["optimizer_betas"] = tuple(raw_cfg["optimizer_betas"])
    if dtype_override is not None:
        raw_cfg["dtype"] = dtype_override
    known_fields = {f.name for f in dataclasses.fields(Flux3CriticConfig)}
    raw_cfg = {k: v for k, v in raw_cfg.items() if k in known_fields}
    cfg = Flux3CriticConfig(**raw_cfg)

    torch_dt = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    critic = Flux3TwinCritic(cfg).to(dtype=torch_dt)
    sd = load_file(str(weights_file), device="cpu")
    critic.load_state_dict({k: v.to(dtype=torch_dt) for k, v in sd.items()}, strict=True)
    critic.apply_permanent_freeze()
    critic.to(device)
    critic.eval()

    text_stem: Flux3TextStem | None = None
    ts_path = ckpt_dir / "text_stem.safetensors"
    if cfg.precompute_text_stem and ts_path.is_file():
        text_stem = Flux3TextStem(_resolve_dit_params(cfg)).to(dtype=torch_dt)
        ts_sd = load_file(str(ts_path), device="cpu")
        text_stem.load_state_dict({k: v.to(dtype=torch_dt) for k, v in ts_sd.items()}, strict=True)
        text_stem.eval()

    return critic, cfg, text_stem


def _get_or_build_real_val_spatial_cases(
    val_dataset: ChainedCriticDataset,
    cfg: Flux3CriticConfig,
    *,
    max_per_kind: int = 16,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Build and cache deterministic far (>=3.5 studs) and near (1..3.5 studs) 2x2 IK-redirect cases on ``val_dataset``."""
    cached = getattr(val_dataset, "_cached_spatial_val_cases", None)
    if cached is not None:
        return cached

    rng = np.random.default_rng(seed)
    h = int(cfg.chunk_size)
    d_act = int(cfg.action_dim)
    cases: dict[str, list[dict[str, Any]]] = {"far": [], "near": []}

    for r_idx, root in enumerate(val_dataset.roots):
        ridx = root.redirect_index
        if ridx is None or ridx.num_eligible_frames == 0:
            continue
        tr = root.transitions
        # Stratify evenly across calibrated placed units in this validation root
        for kind, attr in (("far", "far_candidates"), ("near", "near_candidates")):
            per_unit = max(1, (max_per_kind + max(len(ridx.units) - 1, 0)) // max(len(ridx.units), 1))
            for u in ridx.units:
                cands = getattr(u, attr)
                if not cands:
                    continue
                u_frames = [
                    int(f)
                    for f in range(u.move_lo, u.move_hi)
                    if tr.valid_anchor[f] and int(ridx.frame_to_unit_slot[f]) >= 0
                ]
                if not u_frames:
                    continue
                # Pick early/mid move frames where observation alone has not yet arrived over the target studs
                early_cut = max(1, int(round(0.75 * len(u_frames))))
                pool = u_frames[:early_cut]
                pick_idx = np.linspace(0, len(pool) - 1, min(per_unit, len(pool))).round().astype(int)
                for p_i in np.unique(pick_idx).tolist():
                    if len(cases[kind]) >= max_per_kind:
                        break
                    f = pool[int(p_i)]
                    cand = cands[int(rng.integers(0, len(cands)))]
                    cur_q = root.states_raw[f, :d_act].copy()
                    n_t = int(tr.chunk_valid_steps[f])
                    if n_t <= 0:
                        n_t = max(1, min(h, len(root.commands_raw) - f))
                    raw_sl = root.commands_raw[f : f + n_t]
                    demo_chunk = (
                        np.concatenate([raw_sl, np.repeat(raw_sl[-1:], h - n_t, axis=0)], axis=0)
                        if n_t < h
                        else raw_sl.copy()
                    )
                    rec_c, red_c, ok_ik = synthesize_ik_redirect_pair(
                        demo_chunk,
                        cur_q,
                        cand.delta_xy_m,
                        rem_move_frames=int(u.move_hi) - f,
                        proposal_cfg=cfg.proposal,
                        fps=cfg.fps,
                    )
                    if ok_ik:
                        cases[kind].append(
                            {
                                "pick": (r_idx, f),
                                "cur_pos": cur_q,
                                "recon_cmds": rec_c,
                                "redir_cmds": red_c,
                                "true_caption": u.true_caption,
                                "swap_caption": cand.caption,
                                "delta_xy_m": np.asarray(cand.delta_xy_m, dtype=np.float64),
                                "dist_studs": float(cand.dist_studs),
                            }
                        )

    setattr(val_dataset, "_cached_spatial_val_cases", cases)
    return cases


def evaluate_real_val_spatial_grounding(
    critic: Flux3TwinCritic,
    val_dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    cfg: Flux3CriticConfig,
    device: torch.device | str,
) -> dict[str, float]:
    """Evaluate 2x2 Caption x Action interaction, local 2-stud basin win rate, and dQ/da XY steering on real ``val``."""
    dev = torch.device(device)
    centers = value_bin_centers(cfg, dev)
    cases_by_kind = _get_or_build_real_val_spatial_cases(val_dataset, cfg)
    q01_dev = val_dataset.action_q01.to(dev)
    q99_dev = val_dataset.action_q99.to(dev)
    arm = _get_thread_arm()
    out: dict[str, float] = {}

    # Un-gated 3x trust proposal config to read pure dQ/da steering direction without legacy gate suppression
    pc = cfg.proposal
    steer_pcfg = dataclasses.replace(
        pc,
        arm_trust_rms_deg=float(pc.arm_trust_rms_deg) * 3.0,
        gripper_trust_rms_deg=float(pc.gripper_trust_rms_deg) * 3.0,
        arm_grad_gate_norm=0.0,
        gripper_grad_gate_norm=0.0,
        num_ascent_steps=1,
    )

    for kind in ("far", "near"):
        items = cases_by_kind.get(kind, [])
        if not items:
            continue
        k = len(items)
        picks = [it["pick"] for it in items]
        cur_t = torch.from_numpy(np.stack([it["cur_pos"] for it in items], axis=0)).to(dev)
        rec_t = torch.from_numpy(np.stack([it["recon_cmds"] for it in items], axis=0)).to(dev)
        red_t = torch.from_numpy(np.stack([it["redir_cmds"] for it in items], axis=0)).to(dev)
        rec_norm = commands_to_normalized_anchor_chunk(
            rec_t, cur_t, q01_dev, q99_dev, absolute_dims=cfg.delta_absolute_dims, clip=cfg.normalization_clip
        )
        red_norm = commands_to_normalized_anchor_chunk(
            red_t, cur_t, q01_dev, q99_dev, absolute_dims=cfg.delta_absolute_dims, clip=cfg.normalization_clip
        )
        act_2k = torch.cat([rec_norm, red_norm], dim=0)

        with torch.no_grad():
            _, obs_kw = val_dataset._gather_observation_dict(picks, dev, training=False, rng=None)
            tc_txt = caption_cache.encode_batch([it["true_caption"] for it in items], dev)
            sc_txt = caption_cache.encode_batch([it["swap_caption"] for it in items], dev)
            mem_tc = critic.observe({**tc_txt, **obs_kw})
            mem_sc = critic.observe({**sc_txt, **obs_kw})
            v_tc = critic.predict_v_logits(mem_tc, target=False)
            v_sc = critic.predict_v_logits(mem_sc, target=False)
            v_tc_2k = torch.cat([v_tc, v_tc], dim=0) if cfg.use_advantage_residual_logits else None
            v_sc_2k = torch.cat([v_sc, v_sc], dim=0) if cfg.use_advantage_residual_logits else None

            tc_q1, tc_q2 = critic.predict_q_twin_logits(
                _repeat_obs_memory_2x(mem_tc), act_2k, valid_steps=None, v_logits=v_tc_2k, target=False
            )
            sc_q1, sc_q2 = critic.predict_q_twin_logits(
                _repeat_obs_memory_2x(mem_sc), act_2k, valid_steps=None, v_logits=v_sc_2k, target=False
            )
            q_tc_all, _, _ = _eval_q_pair(tc_q1, tc_q2, centers)
            q_sc_all, _, _ = _eval_q_pair(sc_q1, sc_q2, centers)
            q_tc_rec, q_tc_red = q_tc_all[:k], q_tc_all[k:]
            q_sc_rec, q_sc_red = q_sc_all[:k], q_sc_all[k:]

            instate_gap = q_tc_rec - q_tc_red
            swapped_gap = q_sc_red - q_sc_rec
            ca_inter = 0.5 * (instate_gap + swapped_gap)
            out[f"val/instate_{kind}_gap"] = float(instate_gap.mean().item())
            out[f"val/instate_{kind}_win"] = float((q_tc_rec > q_tc_red).float().mean().item())
            out[f"val/ca_interaction_{kind}"] = float(ca_inter.mean().item())
            out[f"val/ca_quad_win_{kind}"] = float(((q_tc_rec > q_tc_red) & (q_sc_red > q_sc_rec)).float().mean().item())

        if kind == "far":
            mem_tc_det = ObsMemory(mem_tc.tokens.detach(), mem_tc.pe, mem_tc.lengths, mem_tc.mask)
            mem_sc_det = ObsMemory(mem_sc.tokens.detach(), mem_sc.pe, mem_sc.lengths, mem_sc.mask)
            pr_tc = propose_improved_actions(
                critic, mem_tc_det, rec_norm, cur_t, q01_dev, q99_dev,
                cfg=cfg, proposal_cfg=steer_pcfg, valid_steps=None,
            )
            pr_sc = propose_improved_actions(
                critic, mem_sc_det, rec_norm, cur_t, q01_dev, q99_dev,
                cfg=cfg, proposal_cfg=steer_pcfg, valid_steps=None,
            )
            cmds_tc = pr_tc.proposed_commands_deg.detach().cpu().numpy()
            cmds_sc = pr_sc.proposed_commands_deg.detach().cpu().numpy()
            cos_list: list[float] = []
            for idx_i, it in enumerate(items):
                tip_tc = arm.gripper.fk(cmds_tc[idx_i, -1])[0][:2]
                tip_sc = arm.gripper.fk(cmds_sc[idx_i, -1])[0][:2]
                d_steer = tip_sc - tip_tc
                d_tgt = it["delta_xy_m"]
                denom = float(np.linalg.norm(d_steer) * np.linalg.norm(d_tgt))
                cos_list.append(float(np.dot(d_steer, d_tgt) / denom) if denom > 1.0e-9 else 0.0)
            if cos_list:
                out["val/grad_steer_cos"] = float(np.mean(cos_list))
                out["val/grad_steer_pos_frac"] = float(np.mean([c > 0.0 for c in cos_list]))

    return out


def evaluate_validation_metrics(
    critic: Flux3TwinCritic,
    val_dataset: ChainedCriticDataset,
    caption_cache: CaptionContextCache,
    cfg: Flux3CriticConfig,
    device: torch.device | str,
    *,
    num_batches: int = 16,
    seed: int = 1234,
) -> dict[str, float]:
    """Run causal 60-step held-out validation + 2x2 coordinate x action spatial grounding & dQ/da steering."""
    was_training = critic.training
    critic.eval()
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    centers = value_bin_centers(cfg, dev)
    q_use_oracle = bool(cfg.use_oracle_valid_steps_in_q)

    all_q, all_rtg = [], []
    val_q_losses, td_errs, shuf_above, act_swap_gaps = [], [], [], []
    coord_swap_gaps, v_coord_swap_gaps, piece_swap_gaps = [], [], []
    img_swap_abs, depth_swap_abs, state_swap_abs = [], [], []

    move_subtasks: list[str] = []
    ag_subtasks: list[str] = []
    for r in val_dataset.roots:
        move_subtasks.extend(s for s in r.transitions.subtasks_list if s.startswith("move ") and " to (" in s)
        ag_subtasks.extend(
            s for s in r.transitions.subtasks_list if s.startswith("approach ") or s.startswith("grasp ")
        )

    try:
        with torch.no_grad():
            for _ in range(num_batches):
                batch = val_dataset.sample_batch(cfg.micro_batch_size, rng, dev, training=False)
                q_valid = batch["valid_steps"] if q_use_oracle else None
                y_raw = batch["chunk_return"].float() + batch["terminal_value"].float()
                if batch["next_obs"] is not None and batch["interior_slots"].numel() > 0:
                    ntxt = caption_cache.encode_batch(batch["next_captions"], dev)
                    nmem = critic.observe({**ntxt, **batch["next_obs"]})
                    nv = expected_value(critic.predict_v_logits(nmem, target=True), centers)
                    sl = batch["interior_slots"]
                    y_raw[sl] = batch["chunk_return"][sl].float() + batch["bootstrap"][sl].float() * nv
                y_q = y_raw.clamp(cfg.value_min, cfg.value_max)
                q_tgt_dist = hl_gauss_target(y_q, centers, cfg.hl_gauss_sigma_ratio)

                ctxt = caption_cache.encode_batch(batch["captions"], dev)
                omem = critic.observe({**ctxt, **batch["obs"]})
                vlog = critic.predict_v_logits(omem, target=False)
                v_cur = expected_value(vlog, centers)
                q1_l, q2_l = critic.predict_q_twin_logits(
                    omem, batch["norm_actions"], valid_steps=q_valid, v_logits=vlog, target=False
                )
                val_q_losses.append(float(F.cross_entropy(q1_l.float(), q_tgt_dist, reduction="mean").item()))
                q_min, _, _ = _eval_q_pair(q1_l, q2_l, centers)
                td_errs.append(float((q_min - y_q).abs().mean().item()))

                if q_min.numel() > 1:
                    oq1, oq2 = critic.predict_q_twin_logits(
                        omem,
                        batch["norm_actions"].roll(1, dims=0),
                        valid_steps=q_valid.roll(1, dims=0) if q_valid is not None else None,
                        v_logits=vlog,
                        target=False,
                    )
                    qo, _, _ = _eval_q_pair(oq1, oq2, centers)
                    shuf_above.append(float((q_min > qo).float().mean().item()))
                    act_swap_gaps.append(float((q_min - qo).mean().item()))

                    # Targeted modality input swaps (RGB, wrist depth, joint pos/torque) on stationary val pairs
                    obs_b = batch["obs"]
                    ck_key = f"x_{cfg.action_modality}_cond"
                    for mod_name, mod_key, sink in (
                        ("image", "x_video_cond", img_swap_abs),
                        ("depth", "x_depth_cond", depth_swap_abs),
                        ("state", ck_key, state_swap_abs),
                    ):
                        if mod_key in obs_b:
                            sw_obs = dict(obs_b)
                            sw_obs[mod_key] = obs_b[mod_key].roll(1, dims=0)
                            m_mem = critic.observe({**ctxt, **sw_obs})
                            m_vlog = critic.predict_v_logits(m_mem, target=False)
                            mq1, mq2 = critic.predict_q_twin_logits(
                                m_mem, batch["norm_actions"], valid_steps=q_valid, v_logits=m_vlog, target=False
                            )
                            mq_min, _, _ = _eval_q_pair(mq1, mq2, centers)
                            sink.append(float((q_min - mq_min).abs().mean().item()))

                fin = torch.isfinite(batch["return_to_go"])
                if fin.any():
                    all_q.append(q_min[fin].cpu())
                    all_rtg.append(batch["return_to_go"][fin].float().cpu())

                # Subtask coord swap (on `move` anchors) & piece swap (on `approach`/`grasp` anchors)
                swapped_caps = list(batch["captions"])
                move_slots: list[int] = []
                piece_slots: list[int] = []
                for idx_s, orig_cap in enumerate(swapped_caps):
                    if "The current step is " not in orig_cap:
                        continue
                    prefix, rest = orig_cap.split("The current step is ", 1)
                    cur_sub = rest[:-1] if rest.endswith(".") else rest
                    if cur_sub.startswith("move ") and len(move_subtasks) >= 2:
                        cur_coords = cur_sub.split(" to ", 1)[1] if " to " in cur_sub else cur_sub
                        alt = next((m for m in move_subtasks if cur_coords not in m), None)
                        if alt is not None:
                            swapped_caps[idx_s] = f"{prefix}The current step is {alt}."
                            move_slots.append(idx_s)
                    elif (cur_sub.startswith("approach ") or cur_sub.startswith("grasp ")) and len(ag_subtasks) >= 2:
                        vb = "approach " if cur_sub.startswith("approach ") else "grasp "
                        cur_body = cur_sub[len(vb) :].split(" north")[0].split(" south")[0].split(" east")[0].split(" west")[0].split(" along")[0].strip()
                        alt = next((s for s in ag_subtasks if s.startswith(vb) and cur_body not in s), None)
                        if alt is not None:
                            swapped_caps[idx_s] = f"{prefix}The current step is {alt}."
                            piece_slots.append(idx_s)

                if move_slots or piece_slots:
                    stxt = caption_cache.encode_batch(swapped_caps, dev)
                    smem = critic.observe({**stxt, **batch["obs"]})
                    svlog = critic.predict_v_logits(smem, target=False)
                    sv_cur = expected_value(svlog, centers)
                    sq1, sq2 = critic.predict_q_twin_logits(
                        smem, batch["norm_actions"], valid_steps=q_valid, v_logits=svlog, target=False
                    )
                    sq_min, _, _ = _eval_q_pair(sq1, sq2, centers)
                    if move_slots:
                        ms_t = torch.tensor(move_slots, dtype=torch.int64, device=dev)
                        coord_swap_gaps.append(float((q_min[ms_t] - sq_min[ms_t]).mean().item()))
                        v_coord_swap_gaps.append(float((v_cur[ms_t] - sv_cur[ms_t]).mean().item()))
                    if piece_slots:
                        ps_t = torch.tensor(piece_slots, dtype=torch.int64, device=dev)
                        piece_swap_gaps.append(float((q_min[ps_t] - sq_min[ps_t]).mean().item()))

        spatial_m = evaluate_real_val_spatial_grounding(critic, val_dataset, caption_cache, cfg, dev)
    finally:
        critic.train(was_training)

    corr_val, mae_val = 0.0, 0.0
    if all_q:
        qc = torch.cat(all_q)
        gc = torch.cat(all_rtg)
        mae_val = float((qc - gc).abs().mean().item())
        if qc.numel() >= 3 and float(qc.std()) > 1e-6 and float(gc.std()) > 1e-6:
            corr_val = float(((qc - qc.mean()) * (gc - gc.mean())).mean() / (qc.std() * gc.std()))

    out = {
        "val/loss_q": float(np.mean(val_q_losses)) if val_q_losses else 0.0,
        "val/td_error": float(np.mean(td_errs)) if td_errs else 0.0,
        "val/mae_return_to_go": mae_val,
        "val/corr_return_to_go": corr_val,
        "val/q_data_above_other": float(np.mean(shuf_above)) if shuf_above else 0.5,
    }
    if act_swap_gaps:
        out["val/swap_action_gap"] = float(np.mean(act_swap_gaps))
    if coord_swap_gaps:
        out["val/subtask_coord_swap_gap"] = float(np.mean(coord_swap_gaps))
    if v_coord_swap_gaps:
        out["val/v_only_coord_swap_gap"] = float(np.mean(v_coord_swap_gaps))
    if piece_swap_gaps:
        out["val/subtask_piece_swap_gap"] = float(np.mean(piece_swap_gaps))
    if img_swap_abs:
        out["val/swap_image"] = float(np.mean(img_swap_abs))
    if depth_swap_abs:
        out["val/swap_depth"] = float(np.mean(depth_swap_abs))
    if state_swap_abs:
        out["val/swap_state"] = float(np.mean(state_swap_abs))
    out.update(spatial_m)
    return out
