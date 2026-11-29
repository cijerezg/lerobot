"""Check of the tinyFLUX SAC update on noise batches, through the trainer.

Default: a tiny model on the CPU, updates + numerical invariants. ``--full``: the real model, VAE and word table
on the GPU, one update at ``--batch``, with time and peak memory.
"""

import argparse
import itertools
import logging
import math
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lerobot.policies.flux3.modeling_flux3 import FrozenComponents
from lerobot.policies.tinyflux import TinyFluxConfig
from lerobot.rl.shared_config import MemoryConfig
from lerobot.rl.tinyflux import sac, transitions
from lerobot.rl.tinyflux.online_sim import (
    BOOTSTRAP,
    CHUNK,
    EXPERT,
    NEXT_STATE,
    RETURN,
    SIM,
    STATE,
    TERMS,
    TO_GO,
    VALID,
)
from lerobot.rl.tinyflux.rl_tinyflux import TinyFluxPolicy, TinyFluxRLConfig
from lerobot.rl.tinyflux.rl_tinyflux_trainer import TinyFluxTrainer
from lerobot.rl.utils import build_named_adamw_optimizers

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true")
parser.add_argument("--batch", type=int, default=8)
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
torch.manual_seed(0)
B, SIDE = (args.batch, 448) if args.full else (4, 64)
CAMERAS = ["observation.images.top", "observation.images.wrist"]


class Vae:
    """Stand-in for the video VAE: canvas (1, 3, 1, H, W) -> latent (1, 96, 1, H / 32, W / 32)."""

    def encode_task(self, video):
        return F.avg_pool2d(video[:, :, 0].float(), 32).repeat(1, 32, 1, 1)[:, :, None]


class Words(nn.Module):
    """Stand-in for the Molmo word table: variable caption lengths padded with zeros."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("table", torch.randn(8, dim, dtype=torch.bfloat16), persistent=False)

    def forward(self, captions):
        lengths = [min(8, max(2, len(c.split()))) for c in captions]
        out = self.table.new_zeros(len(captions), max(lengths), self.table.shape[1])
        for i, n in enumerate(lengths):
            out[i, :n] = self.table[:n]
        return out


model_config = TinyFluxConfig(
    base_weights=None, hidden_size=48, num_heads=4, axes_dim=[4, 4, 2, 2], text_dim=16, num_value_bins=21,
    text_blocks=(0,), image_blocks=(0,), joint_blocks=(0, 1), actor_blocks=(0,), critic_blocks=(0,),
)  # fmt: skip
stats = {"state": {"q01": [-1.0] * 21, "q99": [1.0] * 21}, "action": {"q01": [-2.0] * 7, "q99": [2.0] * 7}}
if args.full:
    config = TinyFluxRLConfig(
        device="cuda", normalization_stats=stats, task="tidy up the table", target_tau=1.0, target_update_period=2
    )
    model_config = config.model
    frozen = None
else:
    config = TinyFluxRLConfig(
        model=model_config,
        device="cpu",
        canvas_hw=(SIDE, 2 * SIDE),
        memory=MemoryConfig(history_keys=CAMERAS, history_offsets_seconds=[-2.0, -1.0]),
        normalization_stats=stats,
        task="tidy up the table",
        critic_lr=1e-3,
        actor_lr=1e-3,
        alpha_lr=1e-2,
        target_tau=1.0,
        target_update_period=2,
    )
    frozen = FrozenComponents(Vae(), Words(model_config.text_dim))
device = torch.device(config.device)
cfg = SimpleNamespace(policy=config, log_freq=1)
policy = TinyFluxPolicy(config, frozen=frozen).to(device)
model = policy.model
trainer = TinyFluxTrainer()
trainer.sources = {0: "noise"}
optimizers = build_named_adamw_optimizers(trainer.get_optimizer_groups(policy, cfg), config, seed=0)
print("observation offsets", config.obs_offsets, " future frames", trainer.future_offsets(config))
print("trained parameters %d, all bf16: %s" % (
    sum(p.numel() for p in model.parameters() if p.requires_grad), all(p.dtype == torch.bfloat16 for p in model.parameters())
))  # fmt: skip


def batches():
    def image(*lead):
        return torch.randint(0, 256, (B, *lead, 3, SIDE, SIDE), dtype=torch.uint8)

    while True:
        state = {key: image() for key in CAMERAS} | {f"history.{key}": image(2) for key in CAMERAS}
        info = {f"future.{key}": image(1) for key in CAMERAS} | {
            STATE: torch.randn(B, 3, 21),
            NEXT_STATE: torch.randn(B, 3, 21),
            CHUNK: torch.randn(B, 30, 7),
            RETURN: torch.randn(B) * 0.5,
            BOOTSTRAP: torch.tensor([0.97, 0.97, 0.0, 0.97] * (B // 4)),
            VALID: torch.tensor([True, True, True, False] * (B // 4)),
            TERMS: torch.randn(B, 6) * 0.1,
            TO_GO: torch.randn(B) * 0.5,
            SIM: torch.tensor([True, True, False, False] * (B // 4)),
            EXPERT: torch.tensor([True, False, True, True] * (B // 4)),
            "source_index": torch.zeros(B, dtype=torch.long),
        }
        yield {
            "state": state, "next_state": {}, "action": torch.zeros(B, 7), "reward": torch.zeros(B),
            "done": torch.zeros(B), "truncated": torch.zeros(B), "complementary_info": info,
        }  # fmt: skip


def snapshot():
    return {name: p.detach().clone() for name, p in policy.named_parameters()}


def changed(before) -> set[str]:
    names = {name for name, p in policy.named_parameters() if not torch.equal(p, before[name])}
    return {name.removeprefix("model.").split(".")[0] for name in names}


def target_is_copy() -> bool:
    pairs = itertools.chain(
        zip(model.trunk.parameters(), model.target_trunk.parameters(), strict=True),
        zip(model.critic.parameters(), model.target_critic.parameters(), strict=True),
        zip(model.critic2.parameters(), model.target_critic2.parameters(), strict=True),
    )
    return all(torch.equal(p, tp) for p, tp in pairs)


# -- 1. tanh-squashed knot distribution: bounded chunk & mean-dependent Jacobian log_prob -----------------
bound = model_config.action_clip
raw_mean_zero = torch.zeros(B, 30, 7, requires_grad=True)
log_std = torch.full((B, 3, 7), -1.0)
torch.manual_seed(123)
chunk0, lp0 = model.actor.sample(raw_mean_zero, log_std)
assert chunk0.shape == (B, 30, 7) and lp0.shape == (B,)
assert (chunk0.abs() < bound).all()
# Unsquashing recovers straight lines between the 3 knots:
u0 = bound * torch.atanh((chunk0 / bound).clamp(-0.999999, 0.999999))
knots = torch.stack([u0[:, 0], (29 * u0[:, 14] - u0[:, 0]) / 28, u0[:, 29]], dim=1)
position = torch.arange(30) / 14.5
line = torch.where(
    position[None, :, None] <= 1,
    torch.lerp(knots[:, :1], knots[:, 1:2], position[None, :, None]),
    torch.lerp(knots[:, 1:2], knots[:, 2:], position[None, :, None] - 1),
)
assert torch.allclose(u0, line, atol=1e-4)
expected_lp = (
    torch.distributions.Normal(0.0, log_std.exp()).log_prob(knots)
    - torch.log(1.0 - torch.tanh(knots / bound).square())
).sum(dim=(1, 2))
assert torch.allclose(lp0, expected_lp, atol=1e-4)

# Verify log_prob depends on raw_mean and penalizes saturating raw_mean:
raw_mean_sat = torch.full((B, 30, 7), 4.0, requires_grad=True)
torch.manual_seed(123)
_, lp_sat = model.actor.sample(raw_mean_sat, log_std)
assert (lp_sat > lp0 + 10.0).all(), "saturating raw_mean must raise log_prob (drop entropy)"
lp_sat.sum().backward()
assert (raw_mean_sat.grad[:, 0] > 0).all(), "d(log_prob)/d(raw_mean) must push positive saturating mean back toward 0"

# Critic MLP keeps action magnitude distinct before pre_norm:
act_tokens = lambda a: model.critic.blocks[0].pre_norm(model.critic.action_in(a.to(device).to(model.critic.action_in[0].weight))).float()  # noqa: E731
assert not torch.allclose(act_tokens(chunk0), act_tokens(3 * chunk0), atol=1e-2)
print("1. tanh knot distribution: bounded chunk, exact Jacobian log_prob, mean-dependent restoring gradient, scale-aware critic")

# -- 2. binned target -----------------------------------------------------------------------------------
centers = sac.bin_centers(config, "cpu")
value = torch.tensor([config.value_min, -1.2, 0.3, config.value_max])
probs = sac.hl_gauss(value, centers, config.hl_gauss_sigma_ratio)
assert torch.allclose(probs.sum(-1), torch.ones(4), atol=1e-5)
assert torch.allclose((probs * centers).sum(-1)[1:3], value[1:3], atol=1e-3)
print("2. binned target: rows sum to 1, mean of the bins = the value", (probs * centers).sum(-1).tolist())

# -- 3. chunk transitions: sim timeout vs real no-timeout + expert mask -----------------------------------
frames = pd.DataFrame({"episode_index": [0] * 50 + [1] * 40})
done = np.zeros(90, dtype=bool)
done[49] = True
g = 0.9
t = transitions.chunk_transitions(np.ones((90, 2)) / 2, done, frames, 30, g)
series = lambda n: (1 - g**n) / (1 - g)  # noqa: E731
assert np.allclose(t["return"][[0, 20, 30, 49, 50, 80]], [series(30), series(30), series(20), 1, series(30), series(10)])
assert np.allclose(t["bootstrap"][[0, 19, 20, 30, 49, 50, 80]], [g**30, g**30, 0, 0, 0, g**30, g**30])
assert t["valid"][:50].all() and t["valid"][50:60].all() and not t["valid"][60:].any()

placed, released, failed = np.zeros(90, dtype=bool), np.zeros(90, dtype=bool), np.zeros(90, dtype=bool)
placed[[9, 49]], released[19] = True, True
unit_done, failure, truncated = transitions.units(
    placed, released, failed, frames.episode_index.to_numpy(), 25, apply_timeout=True
)
assert np.flatnonzero(unit_done).tolist() == [9, 19, 44, 49, 74] and np.flatnonzero(failure).tolist() == [19, 44, 74]
# Real roots (apply_timeout=False) do not fail slow units before placement at 49:
real_done, real_fail, _ = transitions.units(
    placed, released, failed, frames.episode_index.to_numpy(), 25, apply_timeout=False
)
assert np.flatnonzero(real_done).tolist() == [9, 19, 49] and np.flatnonzero(real_fail).tolist() == [19]
expert_mask = transitions.unit_succeeded(real_done, real_fail < 0, frames, truncated_ok=True)
assert expert_mask[:10].all() and not expert_mask[10:20].any() and expert_mask[20:50].all() and expert_mask[50:].all()
print("3. chunk transitions: sim timeout, real no-timeout, and unit_succeeded expert mask verified")

# -- 4. updates through the trainer -----------------------------------------------------------------------
iterator = batches()
assert target_is_copy()
moved_by_critic, moved_by_actor = set(), set()
for update in range(1, 2 if args.full else 4):
    before = snapshot()
    start = time.perf_counter()
    info = trainer.update_critic(policy, optimizers, iterator, None, device, cfg, optimization_step=update)
    moved = changed(before)
    assert moved <= {"trunk", "critic", "critic2"}, moved
    moved_by_critic |= moved
    trainer.update_target_networks(policy)
    assert target_is_copy() == (update % config.target_update_period == 0)
    copied = target_is_copy()

    before = snapshot()
    alpha_before = policy.log_alpha.item()
    info |= trainer.update_actor(policy, optimizers, iterator, None, None, None, device, cfg, optimization_step=update)
    seconds = time.perf_counter() - start
    moved = changed(before)
    assert moved <= {"actor", "log_alpha"}, moved
    moved_by_actor |= moved
    assert all(p.requires_grad for p in model.critic_parameters())
    assert (policy.log_alpha.item() < alpha_before) == (info["actor/log_prob"] + config.target_entropy < 0)
    assert all(np.isfinite(v) for v in info.values())
    assert info["critic/valid"] == 0.75 and info["critic/done"] == 0.25 and info["batch/samples_noise"] == B
    info["Optimization step"] = update
    trainer.log_metrics(info, update, None, policy)
    print(f"   update {update}: {len(info)} metrics finite, target copied {copied}")
if args.full:
    print(f"batch {B}: critic + actor update {seconds:.2f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print("critic update moved", sorted(moved_by_critic), "; actor update moved", sorted(moved_by_actor))
    raise SystemExit
assert moved_by_critic == {"trunk", "critic", "critic2"} and moved_by_actor == {"actor", "log_alpha"}
assert int(policy.critic_updates) == 3
assert all(p.dtype == torch.bfloat16 for p in model.parameters())
print("4. critic update moved", sorted(moved_by_critic), "only; actor update moved", sorted(moved_by_actor), "only")

# -- 5. reset ---------------------------------------------------------------------------------------------
before = snapshot()
log_alpha = policy.log_alpha.item()
sac.reset(model, optimizers, config.reset_parts)
assert changed(before) == {"actor", "critic", "critic2", "target_trunk", "target_critic", "target_critic2"}, changed(before)
assert target_is_copy()
for weight in (model.critic.value_out.weight, model.critic2.value_out.weight, model.actor.chunk_out.weight, model.actor.spread_out.weight):
    assert not weight.any()
span = model_config.log_std_max - model_config.log_std_min
expected_bias = math.atanh(2.0 * (model_config.log_std_init - model_config.log_std_min) / span - 1.0)
assert torch.allclose(model.actor.spread_out.bias.float(), torch.tensor(expected_bias), atol=1e-2)
assert policy.log_alpha.item() == log_alpha
state = optimizers["critic"].state
assert all(p in state for p in model.trunk.parameters()) and not any(p in state for p in model.critic_parameters())
assert not any(p in optimizers["policy"].state for p in model.actor.parameters())
print("5. reset of", config.reset_parts, ": twin critics and actor reset cleanly, optimizer moments cleared")

# -- 6. checkpoint ----------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as folder:
    policy.save_pretrained(folder)
    loaded = TinyFluxPolicy.from_pretrained(folder, config=config, frozen=frozen)
saved = policy.state_dict()
assert saved.keys() == loaded.state_dict().keys()
assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in saved.items())
batch = {"task": ["tidy up the table"], "observation.state": torch.randn(1, 3, 21)}
batch |= {key: torch.rand(1, 3, 3, SIDE, SIDE) for key in CAMERAS}
assert loaded.predict_action_chunk(batch, noise=False).shape == (1, 30, 7)
assert loaded.predict_action_chunk(batch, noise=True).shape == (1, 30, 7)
print(f"6. checkpoint: {len(saved)} tensors saved and read back equal")
print("all checks passed")
