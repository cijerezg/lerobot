"""Unit tests for tinyflux_rl numerical fixes, caption padding mask, twin critic, and online transition buffer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lerobot.policies.flux3.modeling_flux3 import FrozenComponents
from lerobot.policies.tinyflux import TinyFlux, TinyFluxConfig
from lerobot.rl.shared_config import MemoryConfig
from lerobot.rl.tinyflux import sac, transitions
from lerobot.rl.tinyflux.online_sim import OnlineTransitionBuffer, anti_windup_anchor
from lerobot.rl.tinyflux.rl_tinyflux import TinyFluxPolicy, TinyFluxRLConfig


class _FakeVae:
    def encode_task(self, video):
        return F.avg_pool2d(video[:, :, 0].float(), 32).repeat(1, 32, 1, 1)[:, :, None]


class _VarLenWords(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("table", torch.randn(32, dim, dtype=torch.float32), persistent=False)

    def forward(self, captions: list[str]) -> torch.Tensor:
        lengths = [max(1, len(c.split())) for c in captions]
        out = self.table.new_zeros(len(captions), max(lengths), self.table.shape[1])
        for i, n in enumerate(lengths):
            out[i, :n] = self.table[:n]
        return out.to(torch.bfloat16)


def _tiny_config(**overrides) -> TinyFluxConfig:
    defaults = dict(
        base_weights=None,
        hidden_size=48,
        num_heads=4,
        axes_dim=[4, 4, 2, 2],
        text_dim=16,
        num_value_bins=31,
        text_blocks=(0,),
        image_blocks=(0,),
        joint_blocks=(0, 1),
        actor_blocks=(0,),
        critic_blocks=(0,),
    )
    defaults.update(overrides)
    return TinyFluxConfig(**defaults)


def test_tanh_log_prob_depends_on_mean_and_has_smooth_gradients():
    torch.manual_seed(0)
    cfg = _tiny_config(action_clip=2.0)
    model = TinyFlux(cfg)
    raw_zero = torch.zeros(4, 30, 7, requires_grad=True)
    raw_large = torch.full((4, 30, 7), 3.5, requires_grad=True)
    log_std = torch.full((4, 3, 7), -2.0, requires_grad=True)

    torch.manual_seed(42)
    chunk_zero, lp_zero = model.actor.sample(raw_zero, log_std)
    torch.manual_seed(42)
    chunk_large, lp_large = model.actor.sample(raw_large, log_std)

    assert (chunk_zero.abs() < 2.0).all()
    assert (chunk_large.abs() < 2.0).all()
    # Saturating raw_mean compresses samples against +-2.0, increasing log_prob (lowering entropy):
    assert (lp_large > lp_zero + 5.0).all()

    (lp_large.sum() + chunk_large.sum()).backward()
    assert raw_large.grad is not None and torch.isfinite(raw_large.grad).all()
    assert (raw_large.grad.abs() > 0).any()
    assert log_std.grad is not None and torch.isfinite(log_std.grad).all()


def test_caption_zero_padding_is_masked_identically_to_batch_one():
    torch.manual_seed(1)
    model_cfg = _tiny_config()
    stats = {"state": {"q01": [-1.0] * 21, "q99": [1.0] * 21}, "action": {"q01": [-1.0] * 7, "q99": [1.0] * 7}}
    rl_cfg = TinyFluxRLConfig(
        model=model_cfg,
        device="cpu",
        canvas_hw=(64, 128),
        memory=MemoryConfig(history_keys=["observation.images.top", "observation.images.wrist"], history_offsets_seconds=[-2.0, -1.0]),
        normalization_stats=stats,
    )
    policy = TinyFluxPolicy(rl_cfg, frozen=FrozenComponents(_FakeVae(), _VarLenWords(model_cfg.text_dim))).eval()
    nn.init.normal_(policy.model.actor.chunk_out.weight, std=0.05)
    nn.init.normal_(policy.model.critic.value_out.weight, std=0.05)

    short_cap = "The task is to tidy desk."
    long_cap = "The task is to put every die in the cup and every plug in the box and every nut on the pin."
    latents = [torch.randn(1, 96, 1, 2, 4) for _ in range(3)]
    state = torch.randn(1, 3, 21)
    act = torch.randn(1, 30, 7) * 0.5

    # Single-sample pass (no padding) vs mixed-length batch pass (short caption gets 17 zero-padded tokens):
    obs_single = policy.model.observe(*policy.inputs([short_cap], latents, state))
    mean_single, _ = policy.model.act(obs_single)
    q_single = policy.model.q(obs_single, act)

    latents_b2 = [lat.expand(2, -1, -1, -1, -1) for lat in latents]
    obs_mixed = policy.model.observe(*policy.inputs([short_cap, long_cap], latents_b2, state.expand(2, -1, -1)))
    mean_mixed, _ = policy.model.act(obs_mixed)
    q_mixed = policy.model.q(obs_mixed, act.expand(2, -1, -1))

    assert torch.allclose(mean_single[0], mean_mixed[0], atol=2e-2)
    assert torch.allclose(q_single[0], q_mixed[0], atol=2e-2)


def test_polyak_stochastic_rounding_moves_bf16_targets():
    torch.manual_seed(2)
    cfg = _tiny_config()
    with torch.device("cpu"):
        model = sac.build(cfg)
    for p in model.trunk.parameters():
        p.data.add_(0.2)
    before = [tp.clone() for tp in model.target_trunk.parameters()]
    gen = torch.Generator(device="cpu").manual_seed(99)
    for _ in range(20):
        model.update_target(tau=0.005, generator=gen)
    moved = sum((tp != b).sum().item() for tp, b in zip(model.target_trunk.parameters(), before, strict=True))
    assert moved > 0, "stochastic-rounded bf16 Polyak update must move weights even at tau=0.005"


def test_online_transition_buffer_ring_wraparound_and_seam_safety():
    cams = ["observation.images.top", "observation.images.wrist"]
    buf = OnlineTransitionBuffer(
        capacity=120,
        camera_keys=cams,
        image_hw=(16, 16),
        obs_offsets=[-60, -30, 0],
        chunk_size=30,
        source_index=4,
        task_index=0,
    )

    def push_episode(ep_id: int, length: int, pixel_val: int):
        slots = []
        for step in range(length):
            frames = {k: torch.full((3, 16, 16), pixel_val, dtype=torch.uint8) for k in cams}
            slots.append(buf.append_frame(ep_id, step, frames))
        idx = np.arange(length)
        buf.commit_transitions(
            ep_id=ep_id,
            slots=slots,
            indices=idx,
            max_ep_step=length - 1,
            state_win=np.zeros((length, 3, 21), dtype=np.float32) + ep_id,
            next_state_win=np.zeros((length, 3, 21), dtype=np.float32) + ep_id,
            chunk=np.zeros((length, 30, 7), dtype=np.float32),
            chunk_return=np.ones(length, dtype=np.float32) * ep_id,
            bootstrap=np.full(length, 0.97, dtype=np.float32),
            valid=np.ones(length, dtype=bool),
            terms=np.zeros((length, 6), dtype=np.float32),
            to_go=np.ones(length, dtype=np.float32) * ep_id,
            expert=np.ones(length, dtype=bool),
        )

    push_episode(ep_id=1, length=80, pixel_val=11)
    assert buf.num_ready == 80
    # Episode 2 wraps around capacity=120 and overwrites part of episode 1; overwritten/seam slots must invalidate
    push_episode(ep_id=2, length=70, pixel_val=22)
    assert buf.num_ready >= 70
    sample = buf.sample(32, device="cpu", generator=torch.Generator().manual_seed(0))
    # Every sampled row must read consistent pixel values across current, history, and future (never cross-episode!)
    cur = sample["state"][cams[0]][:, 0, 0, 0]
    hist = sample["state"][f"history.{cams[0]}"][:, :, 0, 0, 0]
    fut = sample["complementary_info"][f"future.{cams[0]}"][:, :, 0, 0, 0]
    assert (hist == cur[:, None]).all(), "history frame crossed ring-buffer episode boundary!"
    assert (fut == cur[:, None]).all(), "future frame crossed ring-buffer episode boundary!"


def test_anti_windup_anchor():
    pos = np.array([0.0, 10.0, -20.0, 11.3, 0.0, 0.0, -50.0], dtype=np.float32)
    jammed_cmd = np.array([0.0, 10.0, -20.0, 90.0, -65.0, 0.0, -80.0], dtype=np.float32)
    anchored = anti_windup_anchor(jammed_cmd, pos, max_lag_deg=10.0)
    assert np.isclose(anchored[3], 21.3)
    assert np.isclose(anchored[4], -10.0)
    assert np.isclose(anchored[6], -80.0)


def test_hybrid_batch_concat_ignores_extra_offline_state_keys():
    from lerobot.rl.tinyflux.rl_tinyflux_trainer import _concat_raw_batches, _stratified_subsample

    cams = ["observation.images.top", "observation.images.wrist"]
    off = {
        "state": {
            **{k: torch.zeros(8, 3, 16, 16, dtype=torch.uint8) for k in cams},
            **{f"history.{k}": torch.zeros(8, 2, 3, 16, 16, dtype=torch.uint8) for k in cams},
            "observation.state": torch.zeros(8, 7),
        },
        "next_state": {},
        "action": torch.zeros(8, 7),
        "reward": torch.zeros(8),
        "done": torch.zeros(8),
        "truncated": torch.zeros(8),
        "complementary_info": {"source_index": torch.tensor([0, 0, 0, 0, 1, 1, 2, 3])},
    }
    on = {
        "state": {
            **{k: torch.ones(4, 3, 16, 16, dtype=torch.uint8) for k in cams},
            **{f"history.{k}": torch.ones(4, 2, 3, 16, 16, dtype=torch.uint8) for k in cams},
        },
        "next_state": {},
        "action": torch.zeros(4, 7),
        "reward": torch.zeros(4),
        "done": torch.zeros(4),
        "truncated": torch.zeros(4),
        "complementary_info": {"source_index": torch.tensor([4, 4, 4, 4])},
    }
    sub = _stratified_subsample(off, 4)
    # Stratified subsample across 4 sources keeps 1 row from each source (0, 1, 2, 3):
    assert sorted(sub["complementary_info"]["source_index"].tolist()) == [0, 1, 2, 3]
    merged = _concat_raw_batches(sub, on)
    assert merged["state"][cams[0]].shape == (8, 3, 16, 16)
    assert "observation.state" not in merged["state"]
    assert merged["complementary_info"]["source_index"].tolist().count(4) == 4
