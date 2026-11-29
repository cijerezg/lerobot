"""Check of the tinyFLUX SAC update on noise batches, through the trainer.

Default: a tiny model on the CPU, three updates, every assertion. ``--full``: the real model, VAE and word table
on the GPU, one update at ``--batch``, with time and peak memory.
"""

import argparse
import itertools
import logging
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
from lerobot.rl.tinyflux.rl_tinyflux import TinyFluxPolicy, TinyFluxRLConfig
from lerobot.rl.tinyflux.rl_tinyflux_trainer import (
    BOOTSTRAP,
    CHUNK,
    NEXT_STATE,
    RETURN,
    SIM,
    STATE,
    TERMS,
    TO_GO,
    VALID,
    TinyFluxTrainer,
)
from lerobot.rl.utils import build_named_adamw_optimizers

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true")
parser.add_argument("--batch", type=int, default=8)
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)  # the trainer's console lines
torch.manual_seed(0)
B, SIDE = (args.batch, 448) if args.full else (4, 64)
CAMERAS = ["observation.images.top", "observation.images.wrist"]
PARTS = ("trunk", "critic", "actor", "target_trunk", "target_critic")


class Vae:
    """Stand-in for the video VAE: canvas (1, 3, 1, H, W) -> latent (1, 96, 1, H / 32, W / 32)."""

    def encode_task(self, video):
        return F.avg_pool2d(video[:, :, 0].float(), 32).repeat(1, 32, 1, 1)[:, :, None]


class Words(nn.Module):
    """Stand-in for the Molmo word table: 5 text tokens per caption."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("table", torch.randn(5, dim, dtype=torch.bfloat16), persistent=False)

    def forward(self, captions):
        return self.table.expand(len(captions), -1, -1)


model_config = TinyFluxConfig(
    base_weights=None, hidden_size=48, num_heads=4, axes_dim=[4, 4, 2, 2], text_dim=16, num_value_bins=21,
    text_blocks=(0,), image_blocks=(0,), joint_blocks=(0, 1), actor_blocks=(0,), critic_blocks=(0,),
)  # fmt: skip
stats = {"state": {"q01": [-1.0] * 21, "q99": [1.0] * 21}, "action": {"q01": [-2.0] * 7, "q99": [2.0] * 7}}
if args.full:
    config = TinyFluxRLConfig(device="cuda", normalization_stats=stats, task="tidy up the table", target_update_period=2)
    model_config = config.model
    frozen = None  # the real VAE and word table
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
            RETURN: torch.randn(B),
            BOOTSTRAP: torch.tensor([0.97, 0.97, 0.0, 0.97] * (B // 4)),
            VALID: torch.tensor([True, True, True, False] * (B // 4)),
            TERMS: torch.randn(B, 6),
            TO_GO: torch.randn(B),
            SIM: torch.tensor([True, True, False, False] * (B // 4)),
            "source_index": torch.zeros(B, dtype=torch.long),
        }
        yield {
            "state": state, "next_state": {}, "action": torch.zeros(B, 7), "reward": torch.zeros(B),
            "done": torch.zeros(B), "truncated": torch.zeros(B), "complementary_info": info,
        }  # fmt: skip


def snapshot():
    return {name: p.detach().clone() for name, p in policy.named_parameters()}


def changed(before) -> set[str]:
    """Which of trunk / critic / actor / targets / log_alpha hold a parameter that moved."""
    names = {name for name, p in policy.named_parameters() if not torch.equal(p, before[name])}
    return {name.removeprefix("model.").split(".")[0] for name in names}


def target_is_copy() -> bool:
    pairs = itertools.chain(
        zip(model.trunk.parameters(), model.target_trunk.parameters(), strict=True),
        zip(model.critic.parameters(), model.target_critic.parameters(), strict=True),
    )
    return all(torch.equal(p, tp) for p, tp in pairs)


# -- 1. knot noise: the chunk passes through the knot values, the log prob is the knots' ------------------
mean, log_std = torch.zeros(B, 30, 7), torch.full((B, 3, 7), -1.0)  # on the CPU in both modes
chunk, log_prob = model.actor.sample(mean, log_std)
# knots at steps 0, 14.5, 29; step 14 = knot 0 / 29 + knot 1 * 28 / 29
knots = torch.stack([chunk[:, 0], (29 * chunk[:, 14] - chunk[:, 0]) / 28, chunk[:, 29]], dim=1)
assert log_prob.shape == (B,)
assert torch.allclose(log_prob, torch.distributions.Normal(0.0, log_std.exp()).log_prob(knots).sum(dim=(1, 2)), atol=1e-4)
position = torch.arange(30) / 14.5
line = torch.where(
    position[None, :, None] <= 1,
    torch.lerp(knots[:, :1], knots[:, 1:2], position[None, :, None]),
    torch.lerp(knots[:, 1:2], knots[:, 2:], position[None, :, None] - 1),
)
assert torch.allclose(chunk, line, atol=1e-5)
# the critic's first norm keeps the size of the action (it did not before action_in had a bias)
normed = lambda a: model.critic.blocks[0].pre_norm(model.critic.action_in(a.to(model.critic.action_in.weight))).float()  # noqa: E731
assert not torch.allclose(normed(chunk), normed(3 * chunk), atol=1e-2)
print("1. knot noise: log prob (B,) over 3 x 7 knot values; chunk = straight lines through knots at steps 0 / 14.5 / 29")

# -- 2. binned target -----------------------------------------------------------------------------------
centers = sac.bin_centers(config, "cpu")
value = torch.tensor([config.value_min, 0.3, 4.21, config.value_max])
probs = sac.hl_gauss(value, centers, config.hl_gauss_sigma_ratio)
assert torch.allclose(probs.sum(-1), torch.ones(4), atol=1e-5)
assert torch.allclose((probs * centers).sum(-1)[1:3], value[1:3], atol=1e-3)
print("2. binned target: rows sum to 1, mean of the bins = the value", (probs * centers).sum(-1).tolist())

# -- 3. chunk transitions: episode 0 = 50 frames ending in done, episode 1 = 40 frames cut off --------------
frames = pd.DataFrame({"episode_index": [0] * 50 + [1] * 40})
done = np.zeros(90, dtype=bool)
done[49] = True
g = 0.9
t = transitions.chunk_transitions(np.ones((90, 2)) / 2, done, frames, 30, g)
series = lambda n: (1 - g**n) / (1 - g)  # noqa: E731
assert np.allclose(t["return"][[0, 20, 30, 49, 50, 80]], [series(30), series(30), series(20), 1, series(30), series(10)])
assert np.allclose(t["bootstrap"][[0, 19, 20, 30, 49, 50, 80]], [g**30, g**30, 0, 0, 0, g**30, g**30])
assert np.allclose(t["terms"].sum(axis=1), t["return"]) and np.allclose(t["terms"][:, 0], t["return"] / 2)
assert t["valid"][:50].all() and t["valid"][50:60].all() and not t["valid"][60:].any()
assert np.allclose(transitions.returns_to_go(np.ones(90), done, frames, g)[[0, 49, 50]], [series(50), 1, series(40)])
# units: a place at frame 9, a release without one at 19, the limit of 25 frames at 44, the episode end; then episode 1
placed, released, failed = np.zeros(90, dtype=bool), np.zeros(90, dtype=bool), np.zeros(90, dtype=bool)
placed[[9, 49]], released[19] = True, True
unit_done, failure, truncated = transitions.units(placed, released, failed, frames.episode_index.to_numpy(), 25)
assert np.flatnonzero(unit_done).tolist() == [9, 19, 44, 49, 74] and np.flatnonzero(failure).tolist() == [19, 44, 74]
assert np.flatnonzero(truncated).tolist() == [89]
# a sim run that stops with its object not placed: a failure at its last frame, and its last chunks are kept
failed[89] = True
unit_done, failure, truncated = transitions.units(placed, released, failed, frames.episode_index.to_numpy(), 25)
assert np.flatnonzero(unit_done).tolist() == [9, 19, 44, 49, 74, 89] and failure[89] == -1 and not truncated.any()
t = transitions.chunk_transitions(failure[:, None], unit_done, frames, 30, g)
assert t["valid"][75:].all() and (t["bootstrap"][75:] == 0).all() and np.allclose(t["return"][[75, 89]], [-(g**14), -1])
print("3. chunk transitions: return / bootstrap / valid as rl/tinyflux/transitions.py states")

# -- 4. updates through the trainer (the first one moves the readouts only: they start at zero) -------------
iterator = batches()
assert target_is_copy()
moved_by_critic, moved_by_actor = set(), set()
for update in range(1, 2 if args.full else 4):
    before = snapshot()
    start = time.perf_counter()
    info = trainer.update_critic(policy, optimizers, iterator, None, device, cfg)
    moved = changed(before)
    assert moved <= {"trunk", "critic"}, moved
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
    assert all(p.requires_grad for p in model.critic.parameters())
    # alpha falls while the entropy is above its target (log prob + target < 0), and rises below it
    assert (policy.log_alpha.item() < alpha_before) == (info["actor/log_prob"] + config.target_entropy < 0)
    assert all(np.isfinite(v) for v in info.values())
    assert info["critic/valid"] == 0.75 and info["critic/done"] == 0.25 and info["batch/samples_noise"] == B
    info["Optimization step"] = update
    trainer.log_metrics(info, update, None, policy)  # the console lines
    print(f"   update {update}: {len(info)} metrics finite, target copied {copied}")
if args.full:
    print(f"batch {B}: critic + actor update {seconds:.2f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print("critic update moved", sorted(moved_by_critic), "; actor update moved", sorted(moved_by_actor))
    raise SystemExit
assert moved_by_critic == {"trunk", "critic"} and moved_by_actor == {"actor", "log_alpha"}
assert int(policy.critic_updates) == 3
assert all(p.dtype == torch.bfloat16 for p in model.parameters())
print("4. critic update moved", sorted(moved_by_critic), "only; actor update moved", sorted(moved_by_actor), "only;")
print(f"   target = copy after updates 2 (every {config.target_update_period}), not after 1 and 3")

# -- 5. reset ---------------------------------------------------------------------------------------------
before = snapshot()
log_alpha = policy.log_alpha.item()
sac.reset(model, optimizers, config.reset_parts)
assert changed(before) == {"actor", "critic", "target_trunk", "target_critic"}, changed(before)
assert target_is_copy()
for weight in (model.critic.value_out.weight, model.actor.chunk_out.weight, model.actor.spread_out.weight):
    assert not weight.any()
assert torch.allclose(model.actor.spread_out.bias.float(), torch.tensor(model_config.log_std_init), atol=1e-2)
assert policy.log_alpha.item() == log_alpha
state = optimizers["critic"].state
assert all(p in state for p in model.trunk.parameters()) and not any(p in state for p in model.critic.parameters())
assert not any(p in optimizers["policy"].state for p in model.actor.parameters())
config.reset_period = int(policy.critic_updates)  # the trainer's own path: reset, then the update
trainer.update_critic(policy, optimizers, iterator, None, device, cfg)
trainer.update_actor(policy, optimizers, iterator, None, None, None, device, cfg, optimization_step=4)
config.reset_period = None
print("5. reset of", config.reset_parts, ": readouts back at zero, trunk and alpha kept, target = copy, their optimizer moments cleared")

# -- 6. checkpoint ----------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as folder:
    policy.save_pretrained(folder)
    loaded = TinyFluxPolicy.from_pretrained(folder, config=config, frozen=frozen)
saved = policy.state_dict()
assert saved.keys() == loaded.state_dict().keys()
assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in saved.items())
batch = {"task": ["tidy up the table"], "observation.state": torch.randn(1, 3, 21)}
batch |= {key: torch.rand(1, 3, 3, SIDE, SIDE) for key in CAMERAS}
assert loaded.predict_action_chunk(batch).shape == (1, 30, 7)
print(f"6. checkpoint: {len(saved)} tensors saved and read back equal (targets, log_alpha, critic_updates included)")
print("all checks passed")
