"""Critic scoring utilities for the lego_hold probe: batched Q over candidate chunks, and dQ/da proposals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lerobot.rl.flowdpg.config import Flux3CriticConfig, ProposalConfig
from lerobot.rl.flowdpg.modeling_critic import ObsMemory
from lerobot.rl.flowdpg.proposal import commands_to_normalized_anchor_chunk, propose_improved_actions
from lerobot.rl.flowdpg.trainer import CaptionContextCache


def expand_obs(om: ObsMemory, b: int) -> ObsMemory:
    def ex(t: Tensor | None) -> Tensor | None:
        if t is None:
            return None
        return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t

    return ObsMemory(ex(om.tokens), ex(om.pe), om.lengths, ex(om.mask))


@dataclass
class CriticProbe:
    critic: Any
    cfg: Flux3CriticConfig
    cc: CaptionContextCache
    device: torch.device

    @property
    def q01(self) -> Tensor:
        return torch.tensor(self.cfg.normalization_stats["action"]["q01"], dtype=torch.float32, device=self.device)

    @property
    def q99(self) -> Tensor:
        return torch.tensor(self.cfg.normalization_stats["action"]["q99"], dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def observe(self, obs_kw: dict[str, Tensor], caption: str) -> ObsMemory:
        self.cc.warm_and_offload({caption}, device=self.device)
        om = self.critic.observe({**self.cc.encode_batch([caption], self.device), **obs_kw})
        return ObsMemory(om.tokens.float(), om.pe, om.lengths, om.mask)

    def norm_chunks(self, chunks_deg: np.ndarray, cur_deg: np.ndarray) -> Tensor:
        c = torch.as_tensor(chunks_deg, dtype=torch.float32, device=self.device)
        cur = torch.as_tensor(cur_deg, dtype=torch.float32, device=self.device)[None].expand(c.shape[0], -1)
        return commands_to_normalized_anchor_chunk(
            c, cur, self.q01, self.q99, absolute_dims=self.cfg.delta_absolute_dims, clip=self.cfg.normalization_clip
        )

    @torch.no_grad()
    def q_values(self, om: ObsMemory, chunks_deg: np.ndarray, cur_deg: np.ndarray, batch: int = 128) -> tuple[np.ndarray, float]:
        """Q(s, c, a_i) for every chunk (valid_steps=None = causal 60-step horizon) and V(s, c)."""
        a = self.norm_chunks(chunks_deg, cur_deg)
        use_bf16 = self.device.type == "cuda"
        om_q = ObsMemory(om.tokens.to(torch.bfloat16), om.pe, om.lengths, om.mask) if use_bf16 else om
        a_q = a.to(torch.bfloat16) if use_bf16 else a
        qs, v = [], 0.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for st in range(0, a_q.shape[0], batch):
                ab = a_q[st : st + batch]
                ev = self.critic.evaluate_actions(expand_obs(om_q, ab.shape[0]), ab, valid_steps=None)
                qs.append(ev["q1"].float().cpu().numpy())
                v = float(ev["v"][0])
        return np.concatenate(qs), v

    def proposals(
        self,
        om: ObsMemory,
        chunks_deg: np.ndarray,
        cur_deg: np.ndarray,
        *,
        trust_mult: float = 3.0,
        gated: bool = False,
        batch: int = 32,
    ) -> dict[str, np.ndarray]:
        """One Sobolev trust-region ascent step from each chunk (a_0 -> a*), un-gated by default so the
        direction of grad_a Q is visible regardless of its magnitude. Returns proposed chunks + raw grads."""
        pc = self.cfg.proposal
        pcfg = replace(
            pc,
            arm_trust_rms_deg=float(pc.arm_trust_rms_deg) * trust_mult,
            gripper_trust_rms_deg=float(pc.gripper_trust_rms_deg) * trust_mult,
            arm_grad_gate_norm=float(pc.arm_grad_gate_norm) if gated else 0.0,
            gripper_grad_gate_norm=float(pc.gripper_grad_gate_norm) if gated else 0.0,
            num_ascent_steps=1,
        )
        a = self.norm_chunks(chunks_deg, cur_deg)
        cur = torch.as_tensor(cur_deg, dtype=torch.float32, device=self.device)
        out: dict[str, list[np.ndarray]] = {k: [] for k in ("proposed", "grad_phys", "q0", "q1", "arm_knorm")}
        for st in range(0, a.shape[0], batch):
            ab = a[st : st + batch]
            n = ab.shape[0]
            r = propose_improved_actions(
                self.critic, expand_obs(om, n), ab, cur[None].expand(n, -1), self.q01, self.q99,
                cfg=self.cfg, proposal_cfg=pcfg, valid_steps=None,
            )
            out["proposed"].append(r.proposed_commands_deg.cpu().numpy())
            out["grad_phys"].append(r.grad_phys_weighted.cpu().numpy())
            out["q0"].append(r.q_lcb_init.cpu().numpy())
            out["q1"].append(r.q_lcb_proposed.cpu().numpy())
            out["arm_knorm"].append(r.arm_k_norm.cpu().numpy() if r.arm_k_norm is not None else np.zeros(n))
        return {k: np.concatenate(v) for k, v in out.items()}
