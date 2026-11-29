"""tinyFLUX: a shared observation trunk with an actor head and twin critic heads, built from FLUX 3 Action blocks.

    text, snapshots, state -> trunk (own-stream blocks, then joint blocks) -> observation tokens
    observation tokens + 30 learned queries          -> actor head   -> raw_mean, log_std (tanh-squashed chunk)
    observation tokens + action chunk + value token  -> critic heads -> Q1, Q2 logits

The trunk never sees an action. A head block is a FLUX joint block in which only the head's tokens are
updated: they read the observation tokens and each other. FLUX derives a (shift, scale, gate) per stream
from the denoising timestep; here every stream sits at one fixed timestep, so that triple is one learned
constant per stream (`StreamMod`), started from the value FLUX computes.
"""

from __future__ import annotations

import copy
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F  # noqa: N812
from einops import rearrange
from safetensors import safe_open
from torch import Tensor, nn

from ..flux3.f3.positional import times_to_ids
from ..flux3.f3.transformer import EmbedND, MLPEmbedder, ModeBlock, SingleStreamBlock, timestep_embedding
from .configuration_tinyflux import TinyFluxConfig


class Observation(NamedTuple):
    tokens: Tensor  # (B, L, D), ordered text, snapshots, state
    pe: Tensor
    lengths: tuple[int, int, int]
    mask: Tensor | None = None  # (B, L) bool when batch captions differ in length; None = all valid


class StreamMod(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(3, dim))

    def forward(self) -> tuple[Tensor, Tensor, Tensor]:
        return self.value[0], self.value[1], self.value[2]


def per_token(mods: list[tuple[Tensor, ...]], lengths: tuple[int, ...]) -> tuple[Tensor, ...]:
    """The (shift, scale, gate) of several streams laid out along their concatenated tokens, (1, L, D) each."""
    return tuple(
        torch.cat([m[i].expand(n, -1) for m, n in zip(mods, lengths, strict=True)])[None] for i in range(3)
    )


def rotate(x: Tensor, pe: Tensor) -> Tensor:
    x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)
    out = pe[..., 0] * x_[..., 0] + pe[..., 1] * x_[..., 1]
    return out.reshape(*x.shape).type_as(x)


def read_block(
    block: SingleStreamBlock,
    x: Tensor,
    pe_x: Tensor,
    mod_x: tuple[Tensor, ...],
    memory: Tensor,
    pe_memory: Tensor,
    mod_memory: tuple[Tensor, ...],
    memory_mask: Tensor | None = None,
) -> Tensor:
    """One joint block where only ``x`` is updated: its queries see ``memory`` and ``x``."""
    shift, scale, gate = mod_x
    x_mod = (1 + scale) * block.pre_norm(x) + shift
    memory_mod = (1 + mod_memory[1]) * block.pre_norm(memory) + mod_memory[0]
    both = torch.cat((memory_mod, x_mod), dim=1)

    q = rearrange(block.q_proj(x_mod), "B L (H D) -> B H L D", H=block.num_heads)
    k = rearrange(block.k_proj(both), "B L (H D) -> B H L D", H=block.num_heads)
    v = rearrange(block.v_proj(both), "B L (H D) -> B H L D", H=block.num_heads)
    q, k = block.norm(q, k, v)
    q = rotate(q, pe_x)
    k = rotate(k, torch.cat((pe_memory, pe_x), dim=2))
    attn_mask = None
    if memory_mask is not None:
        x_valid = torch.ones(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)
        attn_mask = torch.cat((memory_mask, x_valid), dim=1)[:, None, None, :]
    attn = rearrange(F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask), "B H L D -> B L (H D)")

    return x + gate * (block.attn_out(attn) + block.mlp_out(block.mlp_act(block.mlp_in(x_mod))))


def chunk_ids(batch: int, chunk: int, fps: float, device: torch.device) -> Tensor:
    """Action ``k`` sits at ``k / fps`` s after the observation, as in the FLUX 3 history layout."""
    ids = torch.zeros(batch, chunk, 4, dtype=torch.int64, device=device)
    ids[..., 0] = times_to_ids(torch.arange(chunk, device=device).float() / fps)
    return ids


class Trunk(nn.Module):
    def __init__(self, config: TinyFluxConfig):
        super().__init__()
        d, h, r = config.hidden_size, config.num_heads, config.mlp_ratio
        self.text_in = nn.Linear(config.text_dim, d, bias=False)
        self.image_in = nn.Linear(config.image_channels, d, bias=False)
        self.state_in = nn.Linear(config.state_dim, d, bias=False)
        self.text_blocks = nn.ModuleList([ModeBlock(d, h, r) for _ in config.text_blocks])
        self.image_blocks = nn.ModuleList([ModeBlock(d, h, r) for _ in config.image_blocks])
        self.joint_blocks = nn.ModuleList([SingleStreamBlock(d, h, r) for _ in config.joint_blocks])
        self.own_mod = nn.ModuleDict({s: StreamMod(d) for s in ("text", "image")})
        self.joint_mod = nn.ModuleDict({s: StreamMod(d) for s in ("text", "image", "state")})
        self.pe = EmbedND(d // h, config.theta, config.axes_dim)

    def forward(
        self,
        text: Tensor,
        image: Tensor,
        image_ids: Tensor,
        state: Tensor,
        state_ids: Tensor,
        text_mask: Tensor | None = None,
    ) -> Observation:
        """``text (B, Lt, text_dim)``, ``image (B, Li, 96)`` snapshot latents, ``state (B, Ls, state_dim)``."""
        if text_mask is None:
            text_mask = (text != 0).any(dim=-1)
            if text_mask.shape[1] > 0:
                text_mask = text_mask.clone()
                text_mask[:, 0] = True
        has_padding = not bool(text_mask.all())
        txt_attn_mask = text_mask[:, None, None, :] if has_padding else None

        text_ids = torch.zeros(*text.shape[:2], 4, dtype=torch.int64, device=text.device)
        text_ids[..., 3] = torch.arange(text.shape[1], device=text.device)
        pe_text, pe_image, pe_state = (self.pe(i.double()) for i in (text_ids, image_ids, state_ids))

        text, image, state = self.text_in(text), self.image_in(image), self.state_in(state)
        for block in self.text_blocks:
            text = block(text, pe_text, self.own_mod["text"](), attn_mask=txt_attn_mask)
        for block in self.image_blocks:
            image = block(image, pe_image, self.own_mod["image"]())

        content = torch.cat((image, state), dim=1)
        lengths = (text.shape[1], image.shape[1], state.shape[1])
        mod_content = per_token([self.joint_mod["image"](), self.joint_mod["state"]()], lengths[1:])
        pe = torch.cat((pe_text, pe_image, pe_state), dim=2)
        obs_mask = None
        joint_attn_mask = None
        if has_padding:
            content_valid = torch.ones(text.shape[0], content.shape[1], dtype=torch.bool, device=text.device)
            obs_mask = torch.cat((text_mask, content_valid), dim=1)
            joint_attn_mask = obs_mask[:, None, None, :]
        for block in self.joint_blocks:
            text, content = block(
                content, text, pe, mod_content, self.joint_mod["text"](), attn_mask=joint_attn_mask
            )
        return Observation(torch.cat((text, content), dim=1), pe, lengths, obs_mask)


class Head(nn.Module):
    def __init__(self, config: TinyFluxConfig, blocks: tuple[int, ...]):
        super().__init__()
        d, h = config.hidden_size, config.num_heads
        self.blocks = nn.ModuleList([SingleStreamBlock(d, h, config.mlp_ratio) for _ in blocks])
        self.mod = StreamMod(d)
        self.memory_mod = nn.ModuleDict({s: StreamMod(d) for s in ("text", "image", "state")})
        self.pe = EmbedND(d // h, config.theta, config.axes_dim)
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)

    def read(self, x: Tensor, ids: Tensor, obs: Observation) -> Tensor:
        pe_x = self.pe(ids.double())
        mod_memory = per_token([self.memory_mod[s]() for s in ("text", "image", "state")], obs.lengths)
        for block in self.blocks:
            x = read_block(block, x, pe_x, self.mod(), obs.tokens, obs.pe, mod_memory, obs.mask)
        return self.norm(x)


class Actor(Head):
    def __init__(self, config: TinyFluxConfig):
        super().__init__(config, config.actor_blocks)
        self.config = config
        self.queries = nn.Parameter(torch.randn(config.chunk_size, config.hidden_size) * 0.02)
        self.chunk_out = nn.Linear(config.hidden_size, config.action_dim, bias=False)
        self.spread_out = nn.Linear(config.hidden_size, config.spread_knots * config.action_dim)
        nn.init.zeros_(self.chunk_out.weight)
        nn.init.zeros_(self.spread_out.weight)
        span = max(config.log_std_max - config.log_std_min, 1e-6)
        ratio = max(-0.999, min(0.999, 2.0 * (config.log_std_init - config.log_std_min) / span - 1.0))
        nn.init.constant_(self.spread_out.bias, math.atanh(ratio))

    def squash(self, raw: Tensor) -> Tensor:
        """Smoothly bound unconstrained actions onto ``(-action_clip, action_clip)``."""
        bound = self.config.action_clip
        return bound * torch.tanh(raw / bound)

    def mean(self, raw_mean: Tensor) -> Tensor:
        """Deterministic squashed chunk ``B * tanh(raw_mean / B)``."""
        return self.squash(raw_mean)

    def knots(self, chunk_raw: Tensor) -> Tensor:
        """Extract ``(B, spread_knots, action_dim)`` along the chunk matching linear knot interpolation."""
        k = self.config.spread_knots
        h = chunk_raw.shape[1]
        if k == 1 or h == 1:
            return chunk_raw[:, :1].expand(-1, k, -1)
        pos = torch.linspace(0, h - 1, k, device=chunk_raw.device, dtype=chunk_raw.dtype)
        lo = pos.long().clamp(max=h - 2)
        frac = (pos - lo.to(chunk_raw.dtype))[None, :, None]
        return torch.lerp(chunk_raw[:, lo], chunk_raw[:, lo + 1], frac)

    def forward(self, obs: Observation) -> tuple[Tensor, Tensor]:
        """Unconstrained pre-squash ``raw_mean (B, chunk, action_dim)`` and smooth ``log_std (B, knots, action_dim)``."""
        c = self.config
        b = obs.tokens.shape[0]
        ids = chunk_ids(b, c.chunk_size, c.fps, obs.tokens.device)
        x = self.read(self.queries.expand(b, -1, -1), ids, obs)
        raw_mean = self.chunk_out(x).float()
        # 1/sqrt(D) muP scaling on the 3072-wide weight projection prevents Adam from jumping raw_spread by ~0.15/step
        pooled = x.mean(dim=1)
        raw_spread = (
            F.linear(pooled, self.spread_out.weight).float() / math.sqrt(c.hidden_size)
            + self.spread_out.bias.float()
        ).view(b, c.spread_knots, c.action_dim)
        log_std = c.log_std_min + 0.5 * (c.log_std_max - c.log_std_min) * (torch.tanh(raw_spread) + 1.0)
        return raw_mean, log_std

    def sample(self, raw_mean: Tensor, log_std: Tensor) -> tuple[Tensor, Tensor]:
        """Tanh-squashed chunk with linearly interpolated knot noise, and exact knot Jacobian log-density.

        ``u = raw_mean + interp(std * eps)``, ``a = B * tanh(u / B)``. At the knots, ``da / du = 1 - tanh^2(u / B)``,
        making ``log_prob`` depend directly on ``raw_mean`` so saturating means pay a smooth entropy barrier.
        """
        bound = self.config.action_clip
        std = log_std.exp()
        eps = torch.randn_like(std)
        noise = eps * std
        if raw_mean.shape[1] == 1:
            along = noise[:, :1]
        else:
            along = F.interpolate(noise.transpose(1, 2), size=raw_mean.shape[1], mode="linear", align_corners=True).transpose(1, 2)
        u = raw_mean + along
        chunk = self.squash(u)

        u_knots = self.knots(raw_mean) + noise
        z = u_knots / bound
        gaussian_log_prob = -0.5 * (eps.square() + math.log(2.0 * math.pi)) - log_std
        # Stable log(1 - tanh(z)^2) = 2 * (log(2) - z - softplus(-2z))
        log_det_jacobian = 2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))
        log_prob = (gaussian_log_prob - log_det_jacobian).sum(dim=(1, 2))
        return chunk, log_prob


class Critic(Head):
    def __init__(self, config: TinyFluxConfig):
        super().__init__(config, config.critic_blocks)
        self.config = config
        # Two-layer MLP with diverse thresholds encodes action magnitude into distinct feature directions
        # before LayerNorm in the attention blocks can normalize vector length away.
        self.action_in = nn.Sequential(
            nn.Linear(config.action_dim, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        nn.init.xavier_uniform_(self.action_in[0].weight)
        nn.init.uniform_(self.action_in[0].bias, -1.5, 1.5)
        nn.init.xavier_uniform_(self.action_in[2].weight)
        nn.init.normal_(self.action_in[2].bias, std=0.1)
        self.value_token = nn.Parameter(torch.randn(1, config.hidden_size) * 0.02)
        self.value_out = nn.Linear(config.hidden_size, config.num_value_bins, bias=False)
        nn.init.zeros_(self.value_out.weight)

    def forward(self, obs: Observation, action: Tensor) -> Tensor:
        """``action (B, chunk, action_dim)`` -> Q logits ``(B, num_value_bins)``."""
        c = self.config
        b = action.shape[0]
        ids = chunk_ids(b, c.chunk_size + 1, c.fps, action.device)
        # l = -2 stays disjoint from text (l >= 0), image/action (l = 0), and state (l = -1).
        ids[:, -1] = torch.tensor([0, 0, 0, -2], device=action.device)
        act_tokens = self.action_in(action.to(self.action_in[0].weight.dtype))
        x = torch.cat((act_tokens, self.value_token.expand(b, -1, -1)), dim=1)
        h = self.read(x, ids, obs)
        pooled = 0.5 * (h[:, :-1].mean(dim=1) + h[:, -1])
        return self.value_out(pooled).float()


class TinyFlux(nn.Module):
    def __init__(self, config: TinyFluxConfig):
        super().__init__()
        self.config = config
        self.trunk = Trunk(config)
        self.actor = Actor(config)
        self.critic = Critic(config)
        self.critic2 = Critic(config) if config.twin_critic else None
        for layer in (self.trunk.text_in, self.trunk.state_in):
            nn.init.xavier_uniform_(layer.weight)
        self.target_trunk = copy.deepcopy(self.trunk).requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.target_critic2 = copy.deepcopy(self.critic2).requires_grad_(False) if self.critic2 is not None else None

    def critic_modules(self, target: bool = False) -> tuple[Critic, ...]:
        if target:
            return (self.target_critic, self.target_critic2) if self.target_critic2 is not None else (self.target_critic,)
        return (self.critic, self.critic2) if self.critic2 is not None else (self.critic,)

    def critic_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for head in self.critic_modules(target=False):
            params.extend(head.parameters())
        return params

    def observe(self, text, image, image_ids, state, state_ids, target: bool = False) -> Observation:
        return (self.target_trunk if target else self.trunk)(text, image, image_ids, state, state_ids)

    def act(self, obs: Observation) -> tuple[Tensor, Tensor]:
        if not self.config.actor_trains_trunk:
            obs = obs._replace(tokens=obs.tokens.detach())
        return self.actor(obs)

    def q(self, obs: Observation, action: Tensor, target: bool = False) -> Tensor:
        return (self.target_critic if target else self.critic)(obs, action)

    def q_twin(self, obs: Observation, action: Tensor, target: bool = False) -> tuple[Tensor, Tensor]:
        heads = self.critic_modules(target=target)
        first = heads[0](obs, action)
        second = heads[1](obs, action) if len(heads) > 1 else first
        return first, second

    @torch.no_grad()
    def update_target(self, tau: float = 1.0, generator: torch.Generator | None = None) -> None:
        """Polyak target update; stochastically rounds bf16 blends when ``tau < 1`` so small ``tau`` is unbiased."""
        from lerobot.rl.stochastic_rounding_adamw import stochastic_round_bf16_bits_

        pairs = [(self.trunk, self.target_trunk), (self.critic, self.target_critic)]
        if self.critic2 is not None and self.target_critic2 is not None:
            pairs.append((self.critic2, self.target_critic2))
        for online, target in pairs:
            for p, tp in zip(online.parameters(), target.parameters(), strict=True):
                if tau >= 1.0:
                    tp.copy_(p)
                else:
                    blended = torch.lerp(tp.float(), p.float(), tau)
                    if tp.dtype == torch.bfloat16 and generator is not None:
                        stochastic_round_bf16_bits_(blended, generator)
                    tp.copy_(blended)

    def load_base(self, path: str | None = None) -> None:
        """Copy the configured FLUX 3 Action blocks and stream constants; input layers and readouts stay fresh."""
        c = self.config
        critic_heads = self.critic_modules(target=False)
        with safe_open(path or c.base_weights, framework="pt") as f:

            def load(blocks: nn.ModuleList, prefix: str, indices: tuple[int, ...]) -> None:
                for block, i in zip(blocks, indices, strict=True):
                    block.load_state_dict({k: f.get_tensor(f"{prefix}.{i}.{k}") for k in block.state_dict()})

            load(self.trunk.text_blocks, "txt_mode_blocks", c.text_blocks)
            load(self.trunk.image_blocks, "content_mode_blocks.video_cond", c.image_blocks)
            load(self.trunk.joint_blocks, "single_blocks", c.joint_blocks)
            load(self.actor.blocks, "single_blocks", c.actor_blocks)
            for head in critic_heads:
                load(head.blocks, "single_blocks", c.critic_blocks)
            self.trunk.image_in.weight.data.copy_(f.get_tensor("emb_in.video_cond.weight"))

            time_in = MLPEmbedder(256, c.hidden_size, disable_bias=True).float()
            time_in.load_state_dict({k: f.get_tensor(f"time_in.{k}").float() for k in time_in.state_dict()})

            def constant(mod: StreamMod, name: str, t: float) -> None:
                # what FLUX's Modulation gives this stream at timestep t (0 = clean, 1 = noise)
                vec = time_in(timestep_embedding(torch.tensor([t]), 256))
                mod.value.data.copy_(F.linear(F.silu(vec), f.get_tensor(f"{name}.lin.weight").float()).view(3, -1))

            streams = {"text": "txt", "image": "video_cond", "state": "action_prediction_cond"}
            for s in ("text", "image"):
                constant(self.trunk.own_mod[s], f"early_stream_modulations.{streams[s]}", 0.0)
            memory_mod_dicts = (self.trunk.joint_mod, self.actor.memory_mod, *(h.memory_mod for h in critic_heads))
            for s, name in streams.items():
                for mods in memory_mod_dicts:
                    constant(mods[s], f"single_stream_modulations.{name}", 0.0)
            constant(self.actor.mod, "single_stream_modulations.action_prediction", 1.0)
            for head in critic_heads:
                constant(head.mod, "single_stream_modulations.action_prediction", 0.0)
        self.update_target(tau=1.0)
