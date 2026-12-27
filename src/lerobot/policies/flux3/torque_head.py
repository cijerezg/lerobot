"""Lightweight parallel 4D-RoPE stem and velocity output head for future motor-torque denoising.

Option L1 parallel torque branch on ``JointSingleSeq``:
  Noisy future torque ``x_torque (B, chunk_size, action_dim)`` (scaled by ``action_scale``)
    -> ``Linear(action_dim, stem_dim)`` (``stem_dim = min(8, num_heads) * (hidden_size // num_heads)``, e.g. 1024)
    -> 2 dedicated 4D-RoPE ``ModeBlock``s modulated by ``vec_torque = time_in(t_act) + vector_in(vec)``
    -> ``RMSNorm(stem_dim)`` + ``Linear(stem_dim, hidden_size)`` (gain = 0.1)
    -> 28 joint ``SingleStreamBlock``s at 4D RoPE ``(t_{k+1}, 0, 0, l_torque)`` with ``single_mod(vec_torque)``
       (calibrated from ``single_stream_modulations[modality]`` when starting from an action trunk)
    -> zero-initialized ``LastLayer(hidden_size, action_dim)`` predicting rectified-flow velocity ``v_torque``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from .f3.positional import batched_prc_audio, times_to_ids
from .f3.transformer import LastLayer, ModeBlock, Modulation, RMSNorm, _bf16_if_required

if TYPE_CHECKING:
    from .configuration_flux3 import Flux3Config

# Batch dictionary key carrying future smoothed torque targets ``(B, chunk_size, action_dim)``:
# physical N*m before ``preprocessor(batch)``, quantile-normalized ``[-1, 1]`` (clipped) after.
FUTURE_TORQUE = "observation.future_torque"


def torque_lane_id(config: Flux3Config) -> int:
    """4D RoPE ``l`` coordinate for future torque tokens, matching past conditioning torque."""
    if config.split_state_tokens and config.split_state_groups >= 2:
        return -int(config.split_state_groups)
    return -2


def torque_times(config: Flux3Config, batch: int, device: torch.device | str = "cpu") -> Tensor:
    """Seconds of future torque frames ``t + 1 .. t + chunk_size`` (resulting from commands ``t .. t + chunk_size - 1``)."""
    seconds = (torch.arange(config.chunk_size, device=device, dtype=torch.float32) + 1.0) / float(config.fps)
    return seconds.unsqueeze(0).expand(batch, -1)


def pack_torque_samples(
    samples_d_by_t: Tensor,
    config: Flux3Config,
) -> tuple[Tensor, Tensor]:
    """Pack ``(B, action_dim, chunk_size)`` scaled torque or noise into ``(x_torque, x_torque_ids)``."""
    b = samples_d_by_t.shape[0]
    dev = samples_d_by_t.device
    t_ids = times_to_ids(torque_times(config, b, device=dev))
    l_coord = torch.full((b, 1), torque_lane_id(config), dtype=torch.long, device=dev)
    return batched_prc_audio(samples_d_by_t, t_ids, l_coord)


class TorqueRoPEStem(nn.Module):
    """2-block ``1024``-dim (8-head) 4D-RoPE parallel stem + joint-block modulation + ``LastLayer``."""

    def __init__(
        self,
        in_dim: int,
        hidden_size: int,
        *,
        num_heads: int = 24,
        num_blocks: int = 2,
        mlp_ratio: float = 3.0,
        seed: int = 0,
    ):
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"TorqueRoPEStem requires in_dim >= 1, got {in_dim}")
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}")
        pe_dim = hidden_size // num_heads
        stem_heads = min(8, num_heads)
        stem_dim = stem_heads * pe_dim

        self.in_dim = int(in_dim)
        self.hidden_size = int(hidden_size)
        self.pe_dim = pe_dim
        self.stem_heads = stem_heads
        self.stem_dim = stem_dim
        self.num_blocks = int(num_blocks)

        self.in_proj = nn.Linear(self.in_dim, stem_dim, bias=True)
        self.early_mod = nn.Linear(hidden_size, 3 * stem_dim, bias=False)
        self.blocks = nn.ModuleList(
            [
                ModeBlock(
                    stem_dim,
                    stem_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=False,
                )
                for _ in range(self.num_blocks)
            ]
        )
        self.out_norm = RMSNorm(stem_dim)
        self.out_proj = nn.Linear(stem_dim, hidden_size, bias=True)
        self.single_mod = Modulation(hidden_size, double=False, disable_bias=True)
        self.final_layer = LastLayer(hidden_size, self.in_dim)
        self.reset_parameters(seed=seed)

    def reset_parameters(self, seed: int = 0) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for name, module in self.named_modules():
                if name.startswith("final_layer"):
                    continue
                if isinstance(module, nn.Linear):
                    w = torch.empty_like(module.weight, device="cpu", dtype=torch.float32)
                    gain = 0.1 if name == "out_proj" else 1.0
                    nn.init.xavier_uniform_(w, gain=gain, generator=gen)
                    module.weight.copy_(w.to(device=module.weight.device, dtype=module.weight.dtype))
                    if module.bias is not None:
                        module.bias.zero_()
                elif isinstance(module, RMSNorm):
                    module.scale.fill_(1.0)
            for p in self.final_layer.parameters():
                p.zero_()

    def encode(
        self,
        x: Tensor,
        pe: Tensor,
        vec: Tensor,
        *,
        run_block=None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run the 2-block stem on ``x (B, K, in_dim)`` and return ``(tokens, single_stream_mods)``."""
        call_block = run_block if run_block is not None else (lambda blk, *a: blk(*a))
        h = self.in_proj(_bf16_if_required(self.in_proj, x))
        early_raw = self.early_mod(_bf16_if_required(self.early_mod, F.silu(vec)))
        if early_raw.ndim == 2:
            early_raw = early_raw[:, None, :]
        early_m = early_raw.chunk(3, dim=-1)
        for block in self.blocks:
            h = call_block(block, h, pe, early_m)
        tok = self.out_proj(_bf16_if_required(self.out_proj, self.out_norm(h)))
        single_m, _ = self.single_mod(vec)
        return tok, list(single_m)

    def decode(self, img_slice: Tensor, vec: Tensor) -> Tensor:
        """Project joint-block torque tokens ``(B, K, hidden_size)`` -> predicted velocity ``(B, K, in_dim)``."""
        return self.final_layer(img_slice, vec)


def build_torque_head(
    in_dim: int,
    hidden_size: int,
    *,
    num_heads: int = 24,
    num_blocks: int = 2,
    seed: int = 0,
) -> TorqueRoPEStem:
    return TorqueRoPEStem(in_dim, hidden_size, num_heads=num_heads, num_blocks=num_blocks, seed=seed)
