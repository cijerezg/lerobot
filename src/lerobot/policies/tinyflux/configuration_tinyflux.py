"""tinyFLUX: a shared observation trunk with an actor head and a critic head, built from FLUX 3 Action blocks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TinyFluxConfig:
    # FLUX 3 Action base checkpoint the blocks are copied from, and the block shape it fixes.
    # None = fresh blocks (CPU checks).
    base_weights: str | None = "outputs/models/flux-3-action-base/flux-3-action-base.safetensors"
    hidden_size: int = 3072
    num_heads: int = 24
    mlp_ratio: float = 3.0
    axes_dim: list[int] = field(default_factory=lambda: [32, 32, 32, 32])
    theta: int = 10000

    # Which base blocks each part starts from. text / image index the 5 own-stream blocks of the text and
    # snapshot streams; joint / actor / critic index the 28 joint blocks.
    text_blocks: tuple[int, ...] = (0, 1)
    image_blocks: tuple[int, ...] = (0, 1)
    joint_blocks: tuple[int, ...] = (0, 5, 10, 15, 20, 25)
    actor_blocks: tuple[int, ...] = (26, 27)
    critic_blocks: tuple[int, ...] = (26, 27)

    # Inputs: text features (Molmo word embeddings), snapshot latents of the video VAE, state tokens.
    text_dim: int = 2560
    image_channels: int = 96
    state_dim: int = 21

    # Actor: the whole chunk in one pass, plus a spread per joint at a few knots along the chunk.
    action_dim: int = 7
    chunk_size: int = 30
    fps: float = 30.0
    spread_knots: int = 3
    log_std_init: float = -2.5
    log_std_min: float = -4.5
    log_std_max: float = -1.8
    action_clip: float = 2.0  # smooth tanh bound B: actions live in (-B, B) with exact Jacobian log_prob

    # Critic: twin Q(s, chunk) heads as logits over value bins.
    num_value_bins: int = 281
    twin_critic: bool = True

    # False: the actor head reads the trunk features without sending its loss into the trunk.
    actor_trains_trunk: bool = False
