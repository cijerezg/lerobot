"""Proposal-C 3.21B FLUX 3 Critic IQL model (``Flux3TwinCritic`` / Single-Critic default) for FlowDPG Step 1.

Architecture summary (Proposal C default: ``3.21B`` online / ``3.71B`` w/ Step-1 EMA, ``5.76 GiB`` in Phase 2):
* ``Flux3TextStem`` (``txt_in`` + 5 ``txt_mode_blocks``, ``676M`` params) runs **once** per unique caption inside
  ``CaptionContextCache`` and stays off the GPU (0 GPU params, bit-identical 5-block text embeddings!).
* ``Flux3CriticTrunk`` (``2.72B`` params) runs FLUX 3's pretrained observation pathways:
  - all 5 ``video_cond`` ModeBlocks + all 5 ``action_cond`` (split pos/torque) ModeBlocks + 2-block 4D-RoPE ``depth_head``
  - 12 strided pretrained ``single_blocks`` ``[0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 23, 25]``
  at calibrated clean flow ``t = 0`` (via ``StreamMod`` triples) to output ``ObsMemory`` directly.
* ``ValueHead`` (``V_psi``, ``123M`` params, RoPE ``l = -5``): 1 cross-attention ``ReadBlock`` (``single_blocks[27]``)
  -> 111-bin interior-padded HL-Gauss logits ``[-1.05, +0.05]``.
* Single ``ActionCriticHead`` (``Q_phi``, ``370M`` params, RoPE ``l = -4``; optional twin ``q2_head`` when
  ``use_twin_critic=True``):
  - Replicate-pads invalid post-terminal steps ``k >= n_t`` with ``a[:, n_t - 1]`` before ``Conv1d(k=5)``.
  - Zero-initialized ``ResidualActionStem`` over pretrained ``W_pre(2a)`` + 1 pretrained ``action`` ModeBlock ``[0]``
    + 2 cross-attention ``ReadBlocks`` (``single_blocks[26, 27]``) + advantage-residual logits ``sg(z_V) + dz_Q``.
* Lightweight Polyak EMA target copies ``(target_v_head, target_q1_head)`` (``493M`` frozen params) avoid
  duplicating the ``2.72B`` trunk in GPU memory.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import NamedTuple

from einops import rearrange
from safetensors import safe_open
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.checkpoint import checkpoint

from lerobot.policies.flux3.f3.packing import batched_prc_txt, batched_prc_vid
from lerobot.policies.flux3.f3.positional import times_to_ids
from lerobot.policies.flux3.f3.transformer import (
    EmbedND,
    JointSingleSeqParams,
    MLPEmbedder,
    ModeBlock,
    Modulation,
    SingleStreamBlock,
    SplitCondEmbedder,
    apply_rope,
    timestep_embedding,
)
from lerobot.policies.flux3.wrist_depth import (
    ROPE_STEM_PATCH_DIM,
    build_wrist_depth_module,
    wrist_depth_feature_dim,
)
from lerobot.rl.flowdpg.config import Flux3CriticConfig

logger = logging.getLogger(__name__)


class ObsMemory(NamedTuple):
    """Contextualized 4-stream observation tokens after the joint FLUX 3 blocks."""

    tokens: Tensor  # (B, L_obs, D) ordered: [txt, video_cond, action_cond, depth_cond]
    pe: Tensor  # (B, 1, L_obs, D_head // 2, 2, 2)
    lengths: tuple[int, int, int, int]  # (L_txt, L_vid, L_state, L_depth)
    mask: Tensor | None = None  # (B, L_obs) bool validity mask when text padding varies


class StreamMod(nn.Module):
    """Learned (shift, scale, gate) AdaLN triple calibrated from FLUX 3's t=0, vector=0 modulation."""

    def __init__(self, dim: int):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(3, dim))
        with torch.no_grad():
            self.value[2].fill_(1.0)

    def forward(self, dtype: torch.dtype | None = None) -> tuple[Tensor, Tensor, Tensor]:
        v = self.value if dtype is None else self.value.to(dtype)
        return v[0].view(1, 1, -1), v[1].view(1, 1, -1), v[2].view(1, 1, -1)


def concat_stream_mods(
    mods: list[tuple[Tensor, Tensor, Tensor]],
    lengths: tuple[int, ...],
) -> tuple[Tensor, Tensor, Tensor]:
    """Concatenate per-stream ``(1, 1, D)`` triples along token axis ``1`` according to ``lengths``."""
    active_pairs = [(m, n) for m, n in zip(mods, lengths, strict=True) if n > 0]
    return tuple(
        torch.cat([m[i].expand(1, n, -1) for m, n in active_pairs], dim=1)
        for i in range(3)
    )  # type: ignore[return-value]


def cross_read_block(
    block: SingleStreamBlock,
    x: Tensor,
    pe_x: Tensor,
    mod_x: tuple[Tensor, Tensor, Tensor],
    memory: Tensor,
    pe_memory: Tensor,
    mod_memory: tuple[Tensor, Tensor, Tensor],
    *,
    x_valid: Tensor | None = None,
    memory_valid: Tensor | None = None,
) -> Tensor:
    """Run one ``SingleStreamBlock`` updating only ``x`` while attending over ``[memory, x]`` with exact masking."""
    dt = x.dtype
    shift_x, scale_x, gate_x = (t.to(dt) for t in mod_x)
    shift_m, scale_m, _ = (t.to(dt) for t in mod_memory)

    x_mod = (1.0 + scale_x) * block.pre_norm(x) + shift_x
    mem_mod = (1.0 + scale_m) * block.pre_norm(memory.to(dt)) + shift_m
    both = torch.cat((mem_mod, x_mod), dim=1)

    q = rearrange(block.q_proj(x_mod), "B L (H D) -> B H L D", H=block.num_heads)
    k = rearrange(block.k_proj(both), "B L (H D) -> B H L D", H=block.num_heads)
    v = rearrange(block.v_proj(both), "B L (H D) -> B H L D", H=block.num_heads)
    q, k = block.norm(q, k, v)
    pe_both = torch.cat((pe_memory, pe_x), dim=2)
    q = apply_rope(q, q, pe_x)[0]
    k = apply_rope(k, k, pe_both)[0]

    attn_mask: Tensor | None = None
    if x_valid is not None or memory_valid is not None:
        b = x.shape[0]
        m_mask = (
            memory_valid
            if memory_valid is not None
            else torch.ones((b, memory.shape[1]), dtype=torch.bool, device=x.device)
        )
        q_mask = (
            x_valid
            if x_valid is not None
            else torch.ones((b, x.shape[1]), dtype=torch.bool, device=x.device)
        )
        attn_mask = torch.cat((m_mask, q_mask), dim=1)[:, None, None, :]

    attn = block.attention(q, k, v, attn_mode=block.attn_mode, attn_mask=attn_mask)
    mlp_out = block.mlp_out(block.mlp_act(block.mlp_in(x_mod)))
    out = block.attn_out(attn) + mlp_out
    if block.gate_type is not None:
        out = out * F.silu(block.gate_proj(x_mod))
    return x + gate_x * out


# ---------------------------------------------------------------------------
# HL-Gauss & Smooth Expectile IQL Primitives
# ---------------------------------------------------------------------------


def value_bin_centers(cfg: Flux3CriticConfig, device: torch.device | str) -> Tensor:
    return torch.linspace(cfg.value_min, cfg.value_max, cfg.num_value_bins, device=device, dtype=torch.float32)


def expected_value(logits: Tensor, centers: Tensor) -> Tensor:
    """Differentiable fp32 expectation ``sum_b softmax(logits)_b * c_b``."""
    return (logits.float().softmax(dim=-1) * centers.float()).sum(dim=-1)


def hl_gauss_target(values: Tensor, centers: Tensor, sigma_ratio: float) -> Tensor:
    """Soft Histogram-Loss Gaussian target probabilities ``(B, num_bins)`` in fp32."""
    v = values.float().clamp(float(centers[0].item()), float(centers[-1].item()))
    bin_width = centers[1] - centers[0]
    sigma = float(sigma_ratio) * bin_width
    edges = 0.5 * (centers[:-1] + centers[1:])
    cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - v[:, None]) / (sigma * (2.0**0.5))))
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf, torch.ones_like(cdf[:, :1])], dim=1)
    return cdf.diff(dim=1)


def smooth_expectile_weights(
    q_target: Tensor,
    v_pred: Tensor,
    tau: float,
    delta: float,
) -> Tensor:
    """Smooth stop-gradient expectile weight ``(1 - tau) + (2*tau - 1) * sigmoid((q - sg(v)) / delta)``."""
    diff = (q_target.float() - v_pred.detach().float()) / max(float(delta), 1.0e-6)
    return (1.0 - float(tau)) + (2.0 * float(tau) - 1.0) * torch.sigmoid(diff)


def q_lcb(q1: Tensor, q2: Tensor, beta: float = 0.5, eps: float = 1.0e-3) -> Tensor:
    """Smooth pessimistic Lower Confidence Bound ``0.5*(Q1 + Q2) - beta * sqrt((Q1 - Q2)^2 + eps^2)``."""
    q1_f, q2_f = q1.float(), q2.float()
    return 0.5 * (q1_f + q2_f) - float(beta) * torch.sqrt((q1_f - q2_f).square() + float(eps) ** 2)


# ---------------------------------------------------------------------------
# Standalone Frozen 5-Block Text Stem (Pre-Folded into CPU Caption Cache)
# ---------------------------------------------------------------------------


def _resolve_dit_params(cfg: Flux3CriticConfig) -> JointSingleSeqParams:
    base = JointSingleSeqParams(**(cfg.dit_config or {}))
    depth_in = wrist_depth_feature_dim(mode=cfg.wrist_depth_mode) if cfg.use_wrist_depth else None
    base.depth_cond_in_dim = depth_in
    base.depth_cond_mode = cfg.wrist_depth_mode
    base.attn_mode = cfg.attn_mode
    return base


def _clamp_block_indices(indices: list[int], limit: int) -> list[int]:
    return [min(max(int(i), 0), max(limit - 1, 0)) for i in indices]


class Flux3TextStem(nn.Module):
    """Frozen FLUX 3 text pathway (``txt_in`` + ``txt_mode_blocks``) evaluated once per unique caption."""

    def __init__(self, params: JointSingleSeqParams):
        super().__init__()
        self.params = params
        d, h = params.hidden_size, params.num_heads
        self.pe_embedder = EmbedND(dim=d // h, theta=params.theta, axes_dim=params.axes_dim)
        self.txt_in = nn.Linear(params.context_in_dim, d, bias=False)
        self.txt_mode_blocks = nn.ModuleList(
            [
                ModeBlock(d, h, mlp_ratio=params.mlp_ratio, qkv_bias=params.qkv_bias, gate_type=params.gate_type)
                for _ in range(params.depth)
            ]
        )
        self.early_txt_mod = StreamMod(d)
        for mod in self.modules():
            if hasattr(mod, "attn_mode"):
                mod.attn_mode = params.attn_mode
        self.eval()
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, ctx: Tensor, ctx_ids: Tensor | None = None, ctx_mask: Tensor | None = None) -> Tensor:
        dt = self.txt_in.weight.dtype
        if ctx_ids is None:
            _, ctx_ids = batched_prc_txt(ctx)
            ctx_ids = ctx_ids.to(ctx.device)
        txt = self.txt_in(ctx.to(dt))
        pe_txt = self.pe_embedder(ctx_ids)
        attn_mask = None
        if ctx_mask is not None and not bool(ctx_mask.all()):
            attn_mask = ctx_mask[:, None, None, :]
        mod = self.early_txt_mod(dt)
        for blk in self.txt_mode_blocks:
            txt = blk(txt, pe_txt, mod, attn_mask=attn_mask)
        return txt

    def load_from_flux3_checkpoint(self, ckpt_path: str | Path) -> None:
        resolved = _resolve_safetensors_file(ckpt_path)
        d = self.params.hidden_size
        with safe_open(str(resolved), framework="pt", device="cpu") as f:
            raw_keys = list(f.keys())
            has_dit = any(k.startswith("dit.") for k in raw_keys)
            key_map = {(k.removeprefix("dit.") if has_dit else k): k for k in raw_keys}

            def _get(ck: str) -> Tensor:
                return f.get_tensor(key_map[ck])

            with torch.no_grad():
                self.txt_in.weight.copy_(_get("txt_in.weight").to(self.txt_in.weight.dtype))
                for idx in range(self.params.depth):
                    for name, param in self.txt_mode_blocks[idx].named_parameters():
                        param.copy_(_get(f"txt_mode_blocks.{idx}.{name}").to(param.dtype))

                time_in = MLPEmbedder(256, d, disable_bias=True)
                for name, param in time_in.named_parameters():
                    param.copy_(_get(f"time_in.{name}").float())
                vec0 = time_in.float()(timestep_embedding(torch.zeros(1), 256, out_dtype=torch.float32)).reshape(1, 1, d)
                if self.params.vec_in_dim is not None and "vector_in.in_layer.weight" in key_map:
                    vector_in = MLPEmbedder(int(self.params.vec_in_dim), d, disable_bias=True)
                    for name, param in vector_in.named_parameters():
                        param.copy_(_get(f"vector_in.{name}").float())
                    vec0 = vec0 + vector_in.float()(torch.zeros(1, int(self.params.vec_in_dim)))[:, None, :]

                mod = Modulation(d, double=False, disable_bias=True)
                for name, param in mod.named_parameters():
                    param.copy_(_get(f"early_stream_modulations.txt.{name}").float())
                triple, _ = mod.float()(vec0)
                self.early_txt_mod.value.copy_(torch.cat(triple, dim=0).squeeze(1).to(self.early_txt_mod.value.dtype))


# ---------------------------------------------------------------------------
# Pruned FLUX 3 Observation Trunk & Critic Heads
# ---------------------------------------------------------------------------


class Flux3CriticTrunk(nn.Module):
    """Pruned FLUX 3 observation trunk (``2.72B`` in Proposal C with pre-folded text stem)."""

    def __init__(self, cfg: Flux3CriticConfig, params: JointSingleSeqParams):
        super().__init__()
        self.cfg = cfg
        self.params = params
        d = params.hidden_size
        h = params.num_heads
        pe_dim = d // h
        self.gradient_checkpointing = bool(cfg.gradient_checkpointing)
        self.precompute_text_stem = bool(cfg.precompute_text_stem)

        self.pe_embedder = EmbedND(dim=pe_dim, theta=params.theta, axes_dim=params.axes_dim)

        if not self.precompute_text_stem:
            self.txt_in: nn.Linear | None = nn.Linear(params.context_in_dim, d, bias=False)
            self.txt_mode_blocks: nn.ModuleList | None = nn.ModuleList(
                [
                    ModeBlock(d, h, mlp_ratio=params.mlp_ratio, qkv_bias=params.qkv_bias, gate_type=params.gate_type)
                    for _ in range(params.depth)
                ]
            )
        else:
            self.txt_in = None
            self.txt_mode_blocks = None

        self.video_cond_in = nn.Linear(int(params.in_channels["video_cond"]), d, bias=False)
        if cfg.split_state_tokens:
            self.action_cond_in: nn.Module = SplitCondEmbedder(cfg.action_dim, d, cfg.split_state_groups)
        else:
            self.action_cond_in = nn.Linear(cfg.state_dim, d, bias=False)

        self.depth_head: nn.Module | None = None
        if cfg.use_wrist_depth:
            in_dim = (
                ROPE_STEM_PATCH_DIM
                if cfg.wrist_depth_mode == "rope_stem"
                else wrist_depth_feature_dim(mode="legacy")
            )
            self.depth_head = build_wrist_depth_module(
                in_dim,
                d,
                mode=cfg.wrist_depth_mode,
                num_heads=h,
                seed=1,
            )

        self.vid_block_indices = _clamp_block_indices(cfg.video_cond_block_indices, params.depth)
        self.act_cond_block_indices = _clamp_block_indices(cfg.action_cond_block_indices, params.depth)
        self.joint_block_indices = _clamp_block_indices(cfg.single_block_indices, params.depth_single_blocks)

        self.video_cond_mode_blocks = nn.ModuleList(
            [
                ModeBlock(d, h, mlp_ratio=params.mlp_ratio, qkv_bias=params.qkv_bias, gate_type=params.gate_type)
                for _ in self.vid_block_indices
            ]
        )
        self.action_cond_mode_blocks = nn.ModuleList(
            [
                ModeBlock(d, h, mlp_ratio=params.mlp_ratio, qkv_bias=params.qkv_bias, gate_type=params.gate_type)
                for _ in self.act_cond_block_indices
            ]
        )
        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(d, h, mlp_ratio=params.mlp_ratio, gate_type=params.gate_type)
                for _ in self.joint_block_indices
            ]
        )

        early_streams = ("video_cond", "action_cond") if self.precompute_text_stem else ("txt", "video_cond", "action_cond")
        self.early_mods = nn.ModuleDict({s: StreamMod(d) for s in early_streams})
        self.single_mods = nn.ModuleDict({s: StreamMod(d) for s in ("txt", "video_cond", "action_cond")})

        for mod in self.modules():
            if hasattr(mod, "attn_mode"):
                mod.attn_mode = params.attn_mode

    def _run_block(self, block: nn.Module, *args, **kwargs):
        if self.training and self.gradient_checkpointing:
            has_grad = any(isinstance(a, Tensor) and a.requires_grad for a in args) or any(
                p.requires_grad for p in block.parameters()
            )
            if has_grad:
                return checkpoint(block, *args, use_reentrant=False, **kwargs)
        return block(*args, **kwargs)

    def forward(
        self,
        *,
        ctx: Tensor,
        ctx_ids: Tensor,
        x_video_cond: Tensor,
        x_video_cond_ids: Tensor,
        x_action_cond: Tensor,
        x_action_cond_ids: Tensor,
        x_depth_cond: Tensor | None = None,
        x_depth_cond_ids: Tensor | None = None,
        ctx_mask: Tensor | None = None,
    ) -> ObsMemory:
        dt = self.video_cond_in.weight.dtype
        b = ctx.shape[0]

        pe_txt = self.pe_embedder(ctx_ids)
        pe_vid = self.pe_embedder(x_video_cond_ids)
        pe_act_c = self.pe_embedder(x_action_cond_ids)

        has_txt_pad = ctx_mask is not None and not bool(ctx_mask.all())
        if self.precompute_text_stem:
            if ctx.shape[-1] != self.params.hidden_size:
                raise ValueError(
                    f"precompute_text_stem=True expects pre-encoded (B, L, {self.params.hidden_size}) ctx, "
                    f"got {tuple(ctx.shape)}"
                )
            txt = ctx.to(dt)
        else:
            assert self.txt_in is not None and self.txt_mode_blocks is not None
            txt = self.txt_in(ctx.to(dt))
            txt_attn_mask = ctx_mask[:, None, None, :] if has_txt_pad else None
            e_txt = self.early_mods["txt"](dt)
            for blk in self.txt_mode_blocks:
                txt = self._run_block(blk, txt, pe_txt, e_txt, attn_mask=txt_attn_mask)

        vid = self.video_cond_in(x_video_cond.to(dt))
        act_c = self.action_cond_in(x_action_cond.to(dt))

        e_vid = self.early_mods["video_cond"](dt)
        e_act = self.early_mods["action_cond"](dt)
        for blk in self.video_cond_mode_blocks:
            vid = self._run_block(blk, vid, pe_vid, e_vid)
        for blk in self.action_cond_mode_blocks:
            act_c = self._run_block(blk, act_c, pe_act_c, e_act)

        content_parts = [vid, act_c]
        pe_parts = [pe_vid, pe_act_c]
        s_mods = [self.single_mods["video_cond"](dt), self.single_mods["action_cond"](dt)]
        n_depth = 0
        if x_depth_cond is not None and self.depth_head is not None:
            if x_depth_cond_ids is None:
                raise ValueError("x_depth_cond requires x_depth_cond_ids")
            pe_dep = self.pe_embedder(x_depth_cond_ids)
            if getattr(self.depth_head, "is_rope_stem", False):
                d_tok = self.depth_head(
                    x_depth_cond.to(dt),
                    x_depth_cond_ids,
                    self.pe_embedder,
                    pe_coarse=pe_dep,
                    run_block=self._run_block,
                )
            else:
                d_tok = self.depth_head(x_depth_cond.to(dt))
            n_depth = d_tok.shape[1]
            d_mod = tuple(self.depth_head.mod[i].view(1, 1, -1).to(dt) for i in range(3))
            content_parts.append(d_tok)
            pe_parts.append(pe_dep)
            s_mods.append(d_mod)  # type: ignore[arg-type]

        img = torch.cat(content_parts, dim=1)
        lengths_content = (vid.shape[1], act_c.shape[1], n_depth) if n_depth > 0 else (vid.shape[1], act_c.shape[1])
        content_mod = concat_stream_mods(s_mods, lengths_content)
        pe_all = torch.cat([pe_txt, *pe_parts], dim=2)
        s_txt_mod = self.single_mods["txt"](dt)

        obs_mask: Tensor | None = None
        joint_attn_mask: Tensor | None = None
        if has_txt_pad and ctx_mask is not None:
            c_valid = torch.ones((b, img.shape[1]), dtype=torch.bool, device=img.device)
            obs_mask = torch.cat((ctx_mask, c_valid), dim=1)
            joint_attn_mask = obs_mask[:, None, None, :]

        for blk in self.single_blocks:
            txt, img = self._run_block(blk, img, txt, pe_all, content_mod, s_txt_mod, 0.0, joint_attn_mask)

        lengths_all = (txt.shape[1], vid.shape[1], act_c.shape[1], n_depth)
        return ObsMemory(
            tokens=torch.cat((txt, img), dim=1),
            pe=pe_all,
            lengths=lengths_all,
            mask=obs_mask,
        )


class ResidualActionStem(nn.Module):
    """Pretrained ``W_pre(action_scale * a)`` anchor + zero-initialized scale-preserving MLP & DWConv1d(k=5)."""

    def __init__(
        self,
        action_dim: int,
        hidden_size: int,
        mlp_dim: int,
        conv_kernel: int,
        action_scale: float,
        seed: int,
    ):
        super().__init__()
        self.action_scale = float(action_scale)
        self.linear_pre = nn.Linear(action_dim, hidden_size, bias=False)

        gen = torch.Generator().manual_seed(int(seed))
        mlp_in = nn.Linear(action_dim, mlp_dim, bias=True)
        w_in = torch.empty((mlp_dim, action_dim), dtype=torch.float32)
        nn.init.xavier_uniform_(w_in, generator=gen)
        b_in = torch.empty((mlp_dim,), dtype=torch.float32).uniform_(-1.5, 1.5, generator=gen)
        with torch.no_grad():
            mlp_in.weight.copy_(w_in.to(device=mlp_in.weight.device, dtype=mlp_in.weight.dtype))
            mlp_in.bias.copy_(b_in.to(device=mlp_in.bias.device, dtype=mlp_in.bias.dtype))
        self.mlp_in = spectral_norm(mlp_in)
        self.mlp_act = nn.SiLU()
        self.mlp_out = nn.Linear(mlp_dim, hidden_size, bias=True)

        pad = conv_kernel // 2
        self.dw_conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=conv_kernel,
            padding=pad,
            groups=hidden_size,
            bias=True,
        )
        with torch.no_grad():
            w_pre = torch.empty((hidden_size, action_dim), dtype=torch.float32)
            nn.init.xavier_uniform_(w_pre, generator=gen)
            self.linear_pre.weight.copy_(w_pre.to(device=self.linear_pre.weight.device, dtype=self.linear_pre.weight.dtype))
            self.mlp_out.weight.zero_()
            self.mlp_out.bias.zero_()
            self.dw_conv.weight.zero_()
            self.dw_conv.bias.zero_()

    def forward(self, action: Tensor) -> Tensor:
        """``action (B, T, D_act)`` (already replicate-padded for ``k >= n_t``) -> ``(B, T, hidden_size)``."""
        dt = self.linear_pre.weight.dtype
        a = action.to(dt)
        base = self.linear_pre(a * self.action_scale)
        mlp_res = self.mlp_out(self.mlp_act(self.mlp_in(a)))
        conv_res = self.dw_conv(base.transpose(1, 2)).transpose(1, 2)
        return base + mlp_res + conv_res


class ValueHead(nn.Module):
    """Distributional ``V_psi(s)`` cross-attention readout head at RoPE ``[0, 0, 0, -5]``."""

    def __init__(self, cfg: Flux3CriticConfig, params: JointSingleSeqParams, num_read_blocks: int, seed: int):
        super().__init__()
        d, h = params.hidden_size, params.num_heads
        self.pe_embedder = EmbedND(dim=d // h, theta=params.theta, axes_dim=params.axes_dim)
        gen = torch.Generator().manual_seed(int(seed))
        v_tok = torch.randn((1, 1, d), generator=gen, dtype=torch.float32) * 0.02
        self.v_token = nn.Parameter(v_tok)

        self.read_blocks = nn.ModuleList(
            [SingleStreamBlock(d, h, mlp_ratio=params.mlp_ratio, gate_type=params.gate_type) for _ in range(num_read_blocks)]
        )
        self.mod_query = StreamMod(d)
        self.memory_mods = nn.ModuleDict({s: StreamMod(d) for s in ("txt", "video_cond", "action_cond", "depth_cond")})
        self.out_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1.0e-6)
        self.logits_out = nn.Linear(d, cfg.num_value_bins, bias=True)
        with torch.no_grad():
            w = torch.randn((cfg.num_value_bins, d), generator=gen, dtype=torch.float32) * 1.0e-3
            self.logits_out.weight.copy_(w.to(device=self.logits_out.weight.device, dtype=self.logits_out.weight.dtype))
            self.logits_out.bias.zero_()

        for mod in self.modules():
            if hasattr(mod, "attn_mode"):
                mod.attn_mode = params.attn_mode

    def forward(self, obs: ObsMemory) -> Tensor:
        b = obs.tokens.shape[0]
        dt = self.v_token.dtype
        x = self.v_token.expand(b, 1, -1)
        ids = torch.zeros((b, 1, 4), dtype=torch.int64, device=obs.tokens.device)
        ids[..., 3] = -5
        pe_x = self.pe_embedder(ids)

        mem_mod = concat_stream_mods(
            [self.memory_mods[s](dt) for s in ("txt", "video_cond", "action_cond", "depth_cond")],
            obs.lengths,
        )
        q_mod = self.mod_query(dt)
        for blk in self.read_blocks:
            x = cross_read_block(blk, x, pe_x, q_mod, obs.tokens, obs.pe, mem_mod, memory_valid=obs.mask)
        h = self.out_norm(x[:, 0])
        return self.logits_out(h)


class ActionCriticHead(nn.Module):
    """``Q_phi(s, a)`` head: ResidualActionStem + sliced pretrained ``action`` ModeBlock(s) + ReadBlocks."""

    def __init__(
        self,
        cfg: Flux3CriticConfig,
        params: JointSingleSeqParams,
        mode_block_indices: list[int],
        num_read_blocks: int,
        seed: int,
    ):
        super().__init__()
        self.cfg = cfg
        self.mode_block_indices = _clamp_block_indices(mode_block_indices, params.depth)
        d, h = params.hidden_size, params.num_heads
        self.pe_embedder = EmbedND(dim=d // h, theta=params.theta, axes_dim=params.axes_dim)
        self.stem = ResidualActionStem(
            cfg.action_dim,
            d,
            cfg.action_mlp_dim,
            cfg.action_conv_kernel,
            cfg.action_scale,
            seed=seed,
        )
        self.action_mode_blocks = nn.ModuleList(
            [
                ModeBlock(d, h, mlp_ratio=params.mlp_ratio, qkv_bias=params.qkv_bias, gate_type=params.gate_type)
                for _ in self.mode_block_indices
            ]
        )
        self.early_action_mod = StreamMod(d)

        gen = torch.Generator().manual_seed(int(seed) + 17)
        q_tok = torch.randn((1, 1, d), generator=gen, dtype=torch.float32) * 0.02
        self.q_token = nn.Parameter(q_tok)
        self.read_blocks = nn.ModuleList(
            [SingleStreamBlock(d, h, mlp_ratio=params.mlp_ratio, gate_type=params.gate_type) for _ in range(num_read_blocks)]
        )
        self.mod_query = StreamMod(d)
        self.memory_mods = nn.ModuleDict({s: StreamMod(d) for s in ("txt", "video_cond", "action_cond", "depth_cond")})
        self.out_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1.0e-6)
        self.logits_out = nn.Linear(d, cfg.num_value_bins, bias=True)
        with torch.no_grad():
            w = torch.randn((cfg.num_value_bins, d), generator=gen, dtype=torch.float32) * 1.0e-3
            self.logits_out.weight.copy_(w.to(device=self.logits_out.weight.device, dtype=self.logits_out.weight.dtype))
            self.logits_out.bias.zero_()

        for mod in self.modules():
            if hasattr(mod, "attn_mode"):
                mod.attn_mode = params.attn_mode

    @staticmethod
    def _replicate_pad_actions(action: Tensor, valid_steps: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """Replicate-pad ``action[:, n_t:] = action[:, n_t - 1]`` cleanly inside autograd so ``grad[:, n_t:] == 0``."""
        if valid_steps is None:
            return action, None
        b, t, _ = action.shape
        n_t = valid_steps.to(device=action.device, dtype=torch.int64).clamp(1, t)
        if bool((n_t == t).all()):
            return action, None
        step_idx = torch.arange(t, device=action.device, dtype=torch.int64)[None, :].expand(b, t)
        clamped_idx = torch.minimum(step_idx, (n_t - 1)[:, None])
        padded = torch.gather(action, dim=1, index=clamped_idx.unsqueeze(-1).expand(-1, -1, action.shape[-1]))
        act_valid = step_idx < n_t[:, None]  # (B, T) bool
        return padded, act_valid

    def forward(
        self,
        obs: ObsMemory,
        action: Tensor,
        *,
        valid_steps: Tensor | None = None,
        v_logits: Tensor | None = None,
    ) -> Tensor:
        b, t, _ = action.shape
        dev = action.device
        dt = self.q_token.dtype

        a_padded, act_valid = self._replicate_pad_actions(action, valid_steps)
        h_act = self.stem(a_padded)

        # History-mode FLUX 3 RoPE clock: step k in 0..T-1 sits at k / fps seconds (l = 0).
        act_ids = torch.zeros((b, t, 4), dtype=torch.int64, device=dev)
        act_ids[..., 0] = times_to_ids(torch.arange(t, device=dev, dtype=torch.float32) / float(self.cfg.fps))
        pe_act = self.pe_embedder(act_ids)

        mode_attn_mask = act_valid[:, None, None, :] if act_valid is not None else None
        e_mod = self.early_action_mod(dt)
        for blk in self.action_mode_blocks:
            h_act = blk(h_act, pe_act, e_mod, attn_mask=mode_attn_mask)

        # Append global q_token at RoPE [0, 0, 0, -4] (avoids l = -1 pos and l = -2 torque).
        q_tok = self.q_token.expand(b, 1, -1)
        q_ids = torch.zeros((b, 1, 4), dtype=torch.int64, device=dev)
        q_ids[..., 3] = -4
        pe_q = self.pe_embedder(q_ids)

        x = torch.cat((h_act, q_tok), dim=1)
        pe_x = torch.cat((pe_act, pe_q), dim=2)
        x_valid: Tensor | None = None
        if act_valid is not None:
            x_valid = torch.cat((act_valid, torch.ones((b, 1), dtype=torch.bool, device=dev)), dim=1)

        mem_mod = concat_stream_mods(
            [self.memory_mods[s](dt) for s in ("txt", "video_cond", "action_cond", "depth_cond")],
            obs.lengths,
        )
        r_mod = self.mod_query(dt)
        for blk in self.read_blocks:
            x = cross_read_block(
                blk,
                x,
                pe_x,
                r_mod,
                obs.tokens,
                obs.pe,
                mem_mod,
                x_valid=x_valid,
                memory_valid=obs.mask,
            )

        h_act_out = x[:, :t]
        h_q_out = x[:, t]
        if act_valid is not None:
            mask_f = act_valid.unsqueeze(-1).to(h_act_out.dtype)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            h_act_mean = (h_act_out * mask_f).sum(dim=1) / denom
        else:
            h_act_mean = h_act_out.mean(dim=1)

        pooled = self.out_norm(0.5 * (h_act_mean + h_q_out))
        raw_logits = self.logits_out(pooled)
        if self.cfg.use_advantage_residual_logits and v_logits is not None:
            return v_logits.detach().to(raw_logits.dtype) + raw_logits
        return raw_logits


# ---------------------------------------------------------------------------
# Full Critic Module (Single Critic Default; Optional Twin) + Loader & EMA
# ---------------------------------------------------------------------------


def _resolve_safetensors_file(path_or_dir: str | Path) -> Path:
    p = Path(path_or_dir)
    if p.is_file():
        return p
    for candidate in (p / "model.safetensors", p / "dit.safetensors", p / "pretrained_model" / "model.safetensors"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find model.safetensors or dit.safetensors under {p}")


class Flux3TwinCritic(nn.Module):
    """Standalone FLUX 3 Critic IQL model (single ``Q_phi + V_psi`` by default; optional twin ``q2_head``)."""

    def __init__(self, cfg: Flux3CriticConfig):
        super().__init__()
        self.cfg = cfg
        self.params = _resolve_dit_params(cfg)
        n_v_read = len(cfg.v_read_block_indices)
        n_q1_read = len(cfg.q1_read_block_indices)

        self.trunk = Flux3CriticTrunk(cfg, self.params)
        self.v_head = ValueHead(cfg, self.params, num_read_blocks=n_v_read, seed=101)
        self.q1_head = ActionCriticHead(
            cfg,
            self.params,
            mode_block_indices=cfg.q_action_mode_block_indices,
            num_read_blocks=n_q1_read,
            seed=202,
        )
        self.q2_head: ActionCriticHead | None = None
        if cfg.use_twin_critic:
            self.q2_head = ActionCriticHead(
                cfg,
                self.params,
                mode_block_indices=cfg.q_action_mode_block_indices,
                num_read_blocks=len(cfg.q2_read_block_indices),
                seed=303,
            )

        # Lightweight EMA target heads (no trunk duplication).
        self.target_v_head = copy.deepcopy(self.v_head).requires_grad_(False)
        self.target_q1_head = copy.deepcopy(self.q1_head).requires_grad_(False)
        self.target_q2_head: ActionCriticHead | None = (
            copy.deepcopy(self.q2_head).requires_grad_(False) if self.q2_head is not None else None
        )

        self._permanently_frozen: set[str] = set()
        self._trunk_frozen: bool = False

    def sync_target_heads(self) -> None:
        self.target_v_head.load_state_dict(self.v_head.state_dict())
        self.target_q1_head.load_state_dict(self.q1_head.state_dict())
        self.target_v_head.requires_grad_(False)
        self.target_q1_head.requires_grad_(False)
        if self.q2_head is not None and self.target_q2_head is not None:
            self.target_q2_head.load_state_dict(self.q2_head.state_dict())
            self.target_q2_head.requires_grad_(False)

    @torch.no_grad()
    def update_ema(self, tau: float | None = None, generator: torch.Generator | None = None) -> None:
        """Stochastic-rounded bf16-safe Polyak EMA update on target heads."""
        rate = float(self.cfg.ema_tau if tau is None else tau)
        pairs: list[tuple[nn.Module, nn.Module]] = [
            (self.v_head, self.target_v_head),
            (self.q1_head, self.target_q1_head),
        ]
        if self.q2_head is not None and self.target_q2_head is not None:
            pairs.append((self.q2_head, self.target_q2_head))

        for online, target in pairs:
            for p_on, p_tg in zip(online.parameters(), target.parameters(), strict=True):
                blended = torch.lerp(p_tg.data.float(), p_on.data.float(), rate)
                if p_tg.dtype == torch.bfloat16:
                    bits = blended.view(torch.int32)
                    noise = torch.randint(
                        0, 1 << 16, bits.shape, device=bits.device, dtype=torch.int32, generator=generator
                    )
                    rounded = ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
                    p_tg.data.copy_(rounded)
                else:
                    p_tg.data.copy_(blended.to(p_tg.dtype))

    def resolve_pretrained_path(self, ckpt_path: str | Path | None = None) -> Path:
        chosen = ckpt_path or self.cfg.init_checkpoint_path
        if chosen is not None:
            try:
                return _resolve_safetensors_file(chosen)
            except FileNotFoundError:
                if self.cfg.fallback_trunk_weights:
                    logger.warning(
                        "Primary init_checkpoint_path %s not found; falling back to %s",
                        chosen,
                        self.cfg.fallback_trunk_weights,
                    )
                    return _resolve_safetensors_file(self.cfg.fallback_trunk_weights)
                raise
        raise ValueError("No checkpoint path configured for load_pretrained_flux3")

    def load_pretrained_flux3(self, ckpt_path: str | Path | None = None) -> dict[str, int]:
        """Initialize sliced trunk, modulations, and V/Q heads from a Lego FLUX 3 finetune or base trunk."""
        resolved = self.resolve_pretrained_path(ckpt_path)
        logger.info("[Flux3Critic] Loading pretrained FLUX 3 pathways from %s", resolved)
        d = self.params.hidden_size
        n_single = self.params.depth_single_blocks

        with safe_open(str(resolved), framework="pt", device="cpu") as f:
            raw_keys = list(f.keys())
            has_dit_prefix = any(k.startswith("dit.") for k in raw_keys)
            key_map = {(k.removeprefix("dit.") if has_dit_prefix else k): k for k in raw_keys}

            def _get(clean_key: str) -> Tensor | None:
                orig = key_map.get(clean_key)
                return f.get_tensor(orig) if orig is not None else None

            act_mod = self.cfg.action_modality
            if f"content_mode_blocks.{act_mod}.0.q_proj.weight" not in key_map:
                if "content_mode_blocks.action_prediction.0.q_proj.weight" in key_map:
                    act_mod = "action_prediction"
                else:
                    raise KeyError(
                        f"Checkpoint {resolved} lacks content_mode_blocks for {act_mod!r} or 'action_prediction'"
                    )
            act_cond_mod = f"{act_mod}_cond"

            loaded_tensors = 0

            def _copy_param(dst: Tensor, src: Tensor | None, *, required: bool = True, label: str = "") -> None:
                nonlocal loaded_tensors
                if src is None:
                    if required:
                        raise KeyError(f"Missing required pretrained tensor {label!r} in {resolved}")
                    return
                if tuple(dst.shape) != tuple(src.shape):
                    if required:
                        raise ValueError(f"Shape mismatch on {label}: dst {tuple(dst.shape)} vs ckpt {tuple(src.shape)}")
                    return
                with torch.no_grad():
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                loaded_tensors += 1

            def _copy_submodule(module: nn.Module, prefix: str, *, required: bool = True) -> None:
                for name, param in module.named_parameters():
                    _copy_param(param, _get(f"{prefix}.{name}"), required=required, label=f"{prefix}.{name}")

            # 1. Input embeddings & depth head
            if not self.trunk.precompute_text_stem and self.trunk.txt_in is not None and self.trunk.txt_mode_blocks is not None:
                _copy_param(self.trunk.txt_in.weight, _get("txt_in.weight"), label="txt_in.weight")
                for idx in range(self.params.depth):
                    _copy_submodule(self.trunk.txt_mode_blocks[idx], f"txt_mode_blocks.{idx}")

            _copy_param(self.trunk.video_cond_in.weight, _get("emb_in.video_cond.weight"), label="emb_in.video_cond.weight")
            if self.cfg.split_state_tokens:
                if f"emb_in.{act_cond_mod}.projs.0.weight" in key_map:
                    _copy_submodule(self.trunk.action_cond_in, f"emb_in.{act_cond_mod}")
                else:
                    logger.info("[Flux3Critic] Base trunk has no split_state_tokens head; keeping Xavier init")
            else:
                _copy_param(
                    self.trunk.action_cond_in.weight,
                    _get(f"emb_in.{act_cond_mod}.weight"),
                    required=False,
                    label=f"emb_in.{act_cond_mod}.weight",
                )

            has_ckpt_depth = self.trunk.depth_head is not None and "depth_head.mod" in key_map
            if has_ckpt_depth and self.trunk.depth_head is not None:
                _copy_submodule(self.trunk.depth_head, "depth_head")

            # 2. Sliced own-stream ModeBlocks & sliced SingleStreamBlocks
            for dst_blk, src_idx in zip(self.trunk.video_cond_mode_blocks, self.trunk.vid_block_indices, strict=True):
                _copy_submodule(dst_blk, f"content_mode_blocks.video_cond.{src_idx}")
            for dst_blk, src_idx in zip(self.trunk.action_cond_mode_blocks, self.trunk.act_cond_block_indices, strict=True):
                _copy_submodule(dst_blk, f"content_mode_blocks.{act_cond_mod}.{src_idx}")
            for dst_blk, src_idx in zip(self.trunk.single_blocks, self.trunk.joint_block_indices, strict=True):
                _copy_submodule(dst_blk, f"single_blocks.{src_idx}")

            # 3. Calibrate t=0, vector=0 StreamMod triples
            time_in = MLPEmbedder(256, d, disable_bias=True)
            _copy_submodule(time_in, "time_in")
            vec0 = time_in.float()(timestep_embedding(torch.zeros(1), 256, out_dtype=torch.float32)).reshape(1, 1, d)
            if self.params.vec_in_dim is not None and "vector_in.in_layer.weight" in key_map:
                vector_in = MLPEmbedder(int(self.params.vec_in_dim), d, disable_bias=True)
                _copy_submodule(vector_in, "vector_in")
                vec0 = vec0 + vector_in.float()(torch.zeros(1, int(self.params.vec_in_dim)))[:, None, :]

            def _eval_mod(prefix: str) -> Tensor:
                mod = Modulation(d, double=False, disable_bias=True)
                _copy_submodule(mod, prefix)
                triple, _ = mod.float()(vec0)
                return torch.cat(triple, dim=0).squeeze(1)

            early_map = {"video_cond": "video_cond", "action_cond": act_cond_mod}
            if not self.trunk.precompute_text_stem:
                early_map["txt"] = "txt"
            for dst_k, src_k in early_map.items():
                _copy_param(self.trunk.early_mods[dst_k].value, _eval_mod(f"early_stream_modulations.{src_k}"), label=f"early_mod.{dst_k}")

            single_vals: dict[str, Tensor] = {}
            for dst_k, src_k in (("txt", "txt"), ("video_cond", "video_cond"), ("action_cond", act_cond_mod)):
                val = _eval_mod(f"single_stream_modulations.{src_k}")
                single_vals[dst_k] = val
                _copy_param(self.trunk.single_mods[dst_k].value, val, label=f"single_mod.{dst_k}")

            early_act_val = _eval_mod(f"early_stream_modulations.{act_mod}")
            single_act_val = _eval_mod(f"single_stream_modulations.{act_mod}")
            if self.trunk.depth_head is not None:
                if not has_ckpt_depth:
                    _copy_param(self.trunk.depth_head.mod, single_vals["video_cond"], label="depth_head.mod_calibrated")
                depth_mod_val = self.trunk.depth_head.mod.detach().float().cpu()
            else:
                depth_mod_val = single_vals["video_cond"]
            single_vals["depth_cond"] = depth_mod_val

            # 4. Initialize V and Q head(s)
            emb_act_w = _get(f"emb_in.{self.cfg.action_modality}.weight")
            q_heads = [self.q1_head] + ([self.q2_head] if self.q2_head is not None else [])
            for q_head in q_heads:
                if emb_act_w is not None and tuple(emb_act_w.shape) == tuple(q_head.stem.linear_pre.weight.shape):
                    _copy_param(q_head.stem.linear_pre.weight, emb_act_w, label="q_head.stem.linear_pre")
                _copy_param(q_head.early_action_mod.value, early_act_val, label="q_head.early_action_mod")
                _copy_param(q_head.mod_query.value, single_act_val, label="q_head.mod_query")
                for s_name, s_val in single_vals.items():
                    _copy_param(q_head.memory_mods[s_name].value, s_val, label=f"q_head.memory_mods.{s_name}")
                for dst_blk, src_idx in zip(q_head.action_mode_blocks, q_head.mode_block_indices, strict=True):
                    _copy_submodule(dst_blk, f"content_mode_blocks.{act_mod}.{src_idx}")

            _copy_param(self.v_head.mod_query.value, single_vals["action_cond"], label="v_head.mod_query")
            for s_name, s_val in single_vals.items():
                _copy_param(self.v_head.memory_mods[s_name].value, s_val, label=f"v_head.memory_mods.{s_name}")

            def _init_read_blocks(blocks: nn.ModuleList, indices: list[int]) -> None:
                for dst_blk, raw_idx in zip(blocks, indices, strict=True):
                    blk_idx = min(max(int(raw_idx), 0), n_single - 1)
                    _copy_submodule(dst_blk, f"single_blocks.{blk_idx}")

            _init_read_blocks(self.v_head.read_blocks, self.cfg.v_read_block_indices)
            _init_read_blocks(self.q1_head.read_blocks, self.cfg.q1_read_block_indices)
            if self.q2_head is not None:
                _init_read_blocks(self.q2_head.read_blocks, self.cfg.q2_read_block_indices)

        self.sync_target_heads()
        self.apply_permanent_freeze()
        return {"loaded_tensors": loaded_tensors, "has_ckpt_depth": int(has_ckpt_depth)}

    def apply_permanent_freeze(self) -> set[str]:
        frozen: set[str] = set()
        prefixes: list[str] = []
        if self.cfg.freeze_text_stem and not self.trunk.precompute_text_stem:
            prefixes.extend(("trunk.txt_in.", "trunk.txt_mode_blocks.", "trunk.early_mods.txt."))
        if self.cfg.freeze_video_emb:
            prefixes.append("trunk.video_cond_in.")
        if self.cfg.freeze_single_blocks > 0:
            prefixes.extend(f"trunk.single_blocks.{i}." for i in range(self.cfg.freeze_single_blocks))

        prefix_tuple = tuple(prefixes)
        for name, p in self.named_parameters():
            if name.startswith(("target_v_head.", "target_q1_head.", "target_q2_head.")):
                p.requires_grad_(False)
                p.grad = None
                frozen.add(name)
            elif prefix_tuple and name.startswith(prefix_tuple):
                p.requires_grad_(False)
                p.grad = None
                frozen.add(name)
        self._permanently_frozen = frozen
        return frozen

    def set_trunk_frozen(self, frozen: bool) -> None:
        for name, p in self.named_parameters():
            if name in self._permanently_frozen:
                p.requires_grad_(False)
                p.grad = None
            elif name.startswith("trunk."):
                p.requires_grad_(not frozen)
                if frozen:
                    p.grad = None
            else:
                p.requires_grad_(True)
        self._trunk_frozen = frozen

    def parameter_groups(self) -> list[dict]:
        trunk_params, head_params = [], []
        for name, p in self.named_parameters():
            if name in self._permanently_frozen or name.startswith(("target_v_head.", "target_q1_head.", "target_q2_head.")):
                continue
            if name.startswith("trunk."):
                trunk_params.append(p)
            else:
                head_params.append(p)
        groups = []
        if trunk_params:
            groups.append({"name": "trunk", "params": trunk_params, "lr": self.cfg.trunk_lr})
        if head_params:
            groups.append({"name": "heads", "params": head_params, "lr": self.cfg.heads_lr})
        return groups

    # ------------------------------------------------------------------ Forward helpers
    def observe(self, obs_inputs: dict[str, Tensor]) -> ObsMemory:
        return self.trunk(**obs_inputs)

    def predict_v_logits(self, obs: ObsMemory, *, target: bool = False) -> Tensor:
        head = self.target_v_head if target else self.v_head
        mem = ObsMemory(obs.tokens.detach(), obs.pe, obs.lengths, obs.mask) if (target or not self.cfg.v_trains_trunk) else obs
        return head(mem)

    def predict_q_twin_logits(
        self,
        obs: ObsMemory,
        action: Tensor,
        *,
        valid_steps: Tensor | None = None,
        v_logits: Tensor | None = None,
        target: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        mem = ObsMemory(obs.tokens.detach(), obs.pe, obs.lengths, obs.mask) if target else obs
        if v_logits is None and self.cfg.use_advantage_residual_logits:
            with torch.no_grad():
                v_logits = self.predict_v_logits(mem, target=target)
        q1 = (self.target_q1_head if target else self.q1_head)(mem, action, valid_steps=valid_steps, v_logits=v_logits)
        q2_mod = self.target_q2_head if target else self.q2_head
        q2 = q2_mod(mem, action, valid_steps=valid_steps, v_logits=v_logits) if q2_mod is not None else None
        return q1, q2

    def evaluate_actions(
        self,
        obs: ObsMemory,
        action: Tensor,
        *,
        valid_steps: Tensor | None = None,
        lcb_beta: float = 0.5,
        lcb_eps: float = 1.0e-3,
    ) -> dict[str, Tensor]:
        """Evaluate ``(Q1, [Q2], Q_min, Q_LCB, V)`` in fp32 on precomputed ``ObsMemory``."""
        centers = value_bin_centers(self.cfg, action.device)
        with torch.no_grad():
            v_logits = self.v_head(ObsMemory(obs.tokens.detach(), obs.pe, obs.lengths, obs.mask))
            v_val = expected_value(v_logits, centers)
        z1 = self.q1_head(obs, action, valid_steps=valid_steps, v_logits=v_logits)
        q1 = expected_value(z1, centers)
        if self.q2_head is None:
            return {
                "q1": q1,
                "q2": q1,
                "q_min": q1,
                "q_lcb": q1,
                "v": v_val,
            }
        z2 = self.q2_head(obs, action, valid_steps=valid_steps, v_logits=v_logits)
        q2 = expected_value(z2, centers)
        return {
            "q1": q1,
            "q2": q2,
            "q_min": torch.minimum(q1, q2),
            "q_lcb": q_lcb(q1, q2, beta=lcb_beta, eps=lcb_eps),
            "v": v_val,
        }


def pack_state_conditioning(
    state_window: Tensor,
    *,
    fps: float = 30.0,
    obs_offsets_frames: list[int],
    split_state_tokens: bool = True,
    split_state_groups: int = 2,
    action_scale: float = 2.0,
) -> dict[str, Tensor]:
    """Pack normalized ``(B, H_obs, D_state)`` state history into ``(x_action_cond, x_action_cond_ids)``."""
    b, h_obs, d_state = state_window.shape
    dev = state_window.device
    times_1d = torch.tensor(obs_offsets_frames, dtype=torch.float32, device=dev) / float(fps)
    scaled = state_window.float() * float(action_scale)
    if split_state_tokens:
        d_grp = d_state // split_state_groups
        cond = scaled.reshape(b, h_obs, split_state_groups, d_grp).reshape(b, h_obs * split_state_groups, d_grp)
        t_ids = times_to_ids(times_1d).to(torch.int64).repeat_interleave(split_state_groups)
        l_ids = (-torch.arange(1, split_state_groups + 1, dtype=torch.int64, device=dev)).repeat(h_obs)
        zeros = torch.zeros_like(t_ids)
        ids = torch.stack([t_ids, zeros, zeros, l_ids], dim=-1).unsqueeze(0).expand(b, -1, -1).contiguous()
    else:
        cond = scaled
        t_ids = times_to_ids(times_1d).to(torch.int64)
        zeros = torch.zeros_like(t_ids)
        l_ids = torch.full_like(t_ids, -1)
        ids = torch.stack([t_ids, zeros, zeros, l_ids], dim=-1).unsqueeze(0).expand(b, -1, -1).contiguous()
    return {"x_action_cond": cond, "x_action_cond_ids": ids}


def pack_cached_video_snapshots(
    latents: Tensor,
    *,
    fps: float = 30.0,
    image_offsets_frames: list[int],
) -> dict[str, Tensor]:
    """Pack pre-cached ``(B, T_snap, 96, H_lat, W_lat)`` VideoVAE snapshot latents into ``x_video_cond`` + 4D RoPE IDs."""
    b, t_snap, _, _, _ = latents.shape
    dev = latents.device
    tokens, ids = [], []
    for slot_idx, offset in enumerate(image_offsets_frames):
        if slot_idx >= t_snap:
            raise ValueError(f"Expected {len(image_offsets_frames)} snapshot slots, got {t_snap}")
        lat_1 = latents[:, slot_idx : slot_idx + 1].permute(0, 2, 1, 3, 4).contiguous()
        t_id = times_to_ids(torch.full((b, 1), float(offset) / float(fps), device=dev))
        tok, pos = batched_prc_vid(lat_1, t_id)
        tokens.append(tok)
        ids.append(pos)
    return {"x_video_cond": torch.cat(tokens, dim=1), "x_video_cond_ids": torch.cat(ids, dim=1)}


def pack_text_context(ctx: Tensor, ctx_mask: Tensor | None = None) -> dict[str, Tensor]:
    """Pack ``(B, L, D_ctx_or_hidden)`` text context + nonzero validity mask + 4D RoPE ``ctx_ids``."""
    _, ctx_ids = batched_prc_txt(ctx)
    if ctx_mask is None:
        ctx_mask = (ctx != 0).any(dim=-1)
        if ctx_mask.shape[1] > 0:
            ctx_mask = ctx_mask.clone()
            ctx_mask[:, 0] = True
    return {"ctx": ctx, "ctx_ids": ctx_ids.to(ctx.device), "ctx_mask": ctx_mask.to(ctx.device)}
