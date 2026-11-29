"""Build tinyFLUX from the FLUX 3 Action base, then time one decision and one SAC-shaped update on noise inputs."""

import argparse
import time

import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.policies.flux3.f3.positional import batched_prc_audio, batched_prc_vid, times_to_ids
from lerobot.policies.flux3.utils import default_dtype
from lerobot.policies.tinyflux import MolmoWords, TinyFlux, TinyFluxConfig

CAPTION = "The task is to tidy the desk. The current step is put the red plug in the plug box. The speed is normal."

parser = argparse.ArgumentParser()
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--latent-hw", type=int, nargs=2, default=(14, 28))  # 448 x 896 canvas
parser.add_argument("--molmo", default="outputs/models/MolmoAct2")
args = parser.parse_args()

config = TinyFluxConfig()
device = torch.device("cuda")
t0 = time.perf_counter()
with default_dtype(torch.bfloat16):
    model = TinyFlux(config)
model.load_base()
model.to(device)
words = MolmoWords(args.molmo).to(device)
print(f"build + load {time.perf_counter() - t0:.1f} s")

for name in ("trunk", "actor", "critic", "critic2", "target_trunk", "target_critic", "target_critic2"):
    if getattr(model, name, None) is not None:
        print(f"{name:14s}{sum(p.numel() for p in getattr(model, name).parameters()) / 1e6:9.1f} M")
print(f"{'trained':14s}{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e9:9.3f} B")
print(f"{'word table':14s}{words.table.numel() / 1e6:9.1f} M (frozen lookup)")


def inputs(batch: int) -> tuple:
    """3 snapshots and 3 states at -2 / -1 / 0 s, noise values."""
    times = torch.tensor([-2.0, -1.0, 0.0])
    h, w = args.latent_hw
    image, image_ids = zip(
        *(batched_prc_vid(torch.randn(batch, 96, 1, h, w), times_to_ids(t.expand(batch, 1))) for t in times),
        strict=True,
    )
    state, state_ids = batched_prc_audio(
        torch.randn(batch, config.state_dim, 3), times_to_ids(times.expand(batch, -1)), torch.full((batch, 1), -1)
    )
    tensors = (torch.cat(image, 1), torch.cat(image_ids, 1), state, state_ids)
    return (words([CAPTION] * batch), *(x.to(device) for x in tensors))


def cast(text, image, image_ids, state, state_ids) -> tuple:
    return text, image.to(torch.bfloat16), image_ids, state.to(torch.bfloat16), state_ids


# one decision: observation -> chunk
obs_inputs = cast(*inputs(1))
print("tokens: text %d, snapshots %d, state %d" % (obs_inputs[0].shape[1], obs_inputs[1].shape[1], obs_inputs[3].shape[1]))
with torch.no_grad():
    for i in range(6):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mean, log_std = model.act(model.observe(*obs_inputs))
        chunk, _ = model.actor.sample(mean, log_std)
        torch.cuda.synchronize()
        if i:
            print(f"decision {1000 * (time.perf_counter() - t0):.0f} ms")
print("chunk", tuple(chunk.shape), "log std", tuple(log_std.shape))

# one update, the passes SAC needs: Q(s, a), target Q(s', pi(s')), Q(s, pi(s)); placeholder losses
# the readouts start at zero, which stops every gradient below them; give them values for the gradient check
for layer in (model.critic.value_out, model.actor.chunk_out, model.actor.spread_out):
    torch.nn.init.normal_(layer.weight, std=0.02)
torch.cuda.reset_peak_memory_stats()
s, s_next = cast(*inputs(args.batch)), cast(*inputs(args.batch))
action = torch.randn(args.batch, config.chunk_size, config.action_dim, device=device)
for i in range(3):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    obs = model.observe(*s)
    with torch.no_grad():
        next_chunk, _ = model.actor.sample(*model.act(model.observe(*s_next)))
        target = model.q(model.observe(*s_next, target=True), next_chunk, target=True).softmax(-1)
    critic_loss = F.cross_entropy(model.q(obs, action), target)
    new_chunk, log_prob = model.actor.sample(*model.act(obs))
    centers = torch.linspace(0, 1, config.num_value_bins, device=device)
    actor_loss = (0.1 * log_prob - (model.q(obs._replace(tokens=obs.tokens.detach()), new_chunk).softmax(-1) * centers).sum(-1)).mean()
    model.zero_grad()
    critic_loss.backward()
    critic_grads = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    trunk_grads = [p.grad.clone() for p in model.trunk.parameters()]
    actor_loss.backward()
    actor_moves_trunk = any((p.grad != g).any().item() for p, g in zip(model.trunk.parameters(), trunk_grads, strict=True))
    torch.cuda.synchronize()
    print(f"update passes, batch {args.batch}: {time.perf_counter() - t0:.2f} s")
print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
print("critic loss reaches:", sorted({n.split(".")[0] for n in critic_grads}))
print("actor loss changes trunk grads:", actor_moves_trunk)
print("trunk grads finite:", all(torch.isfinite(p.grad).all().item() for p in model.trunk.parameters() if p.grad is not None))
