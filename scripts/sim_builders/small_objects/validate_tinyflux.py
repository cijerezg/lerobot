"""Validation of one tinyflux_rl checkpoint (docs/notes/tinyflux.md, "Validation"): the critic against the return that
followed, on dataset frames and in sim rollouts, and the rollouts as clips.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/validate_tinyflux.py <run>/checkpoints/<step>/pretrained_model [--out <folder>] [--frames 300] [--scenes 16] [--modes sampled mean] [--held-out <root> ...]

Writes into <run>/validation/step_<8 digits>/ (or --out):

    summary.json             every number below
    rollouts/<scene>/<mode>/ top.mp4, wrist.mp4, traj.npz, rewards.json, summary.json, sheet.png (run_plan.Recorder)
    clips/<scene>_<mode>.mp4 top | wrist with the reward terms burned in (show_trajectories.clips)

1. Dataset frames. Per root, --frames random frames whose unit ends inside the recorded episode: Q(s_t, stored chunk) next
   to the discounted return to go of the unit (transitions.returns_to_go), with the reward weights, the unit limit and the
   discount of the checkpoint. The inputs are built as the trainer builds them (rl_tinyflux_trainer.prepare_buffer /
   transition), except that the frames are decoded from the root's videos here, not read from the buffer cache.
   Roots: --held-out (default: the small objects val root of 2026-11-27, in no source of the run) and every source of the
   checkpoint's train_config.json; those are training frames and are named so.
2. Sim rollouts on the first --scenes of SCENES (round 0 scenes, the same list for every checkpoint), one per mode:
   ``sampled`` = the actor's chunk plus its noise (as collect_round.py), ``mean`` = the mean chunk. Both with seed 0.
   Per rollout: objects placed, units placed / failed / at the limit, return to go at the first tick of each unit, each
   reward term per second (weighted), seconds; and at every decision Q(s, executed chunk) next to the return to go from
   that tick. These frames come from this checkpoint's own rollouts: held out for sim.

Everything is in value units (reward weights applied). A real root needs outputs/sim_rl/real_rewards/<root name>.parquet
(make_real_rewards.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as F_vision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect_round as C  # noqa: E402
import show_trajectories as S  # noqa: E402

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata  # noqa: E402
from lerobot.datasets.video_utils import decode_video_frames  # noqa: E402
from lerobot.rl.flux3 import windows  # noqa: E402
from lerobot.rl.tinyflux import sac, transitions  # noqa: E402
from lerobot.rl.tinyflux.rl_tinyflux import render_caption  # noqa: E402
from lerobot.robots.rebot_b601_sim import rewards as RW  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402

HELD_OUT = ("outputs/data/rebot_val_2026-11-27-small-objects-v1-annotated-v1",)
SCENE_ROOT = Path("outputs/sim_rl/round0/rebot_b601_sim/scenes")
# One object of each kind, two of a kind, mixed kinds, then more objects; --scenes n takes the first n.
SCENES = ("ep_0001", "ep_0009", "ep_0011", "ep_0016", "ep_0000", "ep_0030", "ep_0014", "ep_0022",
          "ep_0003", "ep_0007", "ep_0012", "ep_0050", "ep_0006", "ep_0017", "ep_0042", "ep_0023")
BATCH = 8
DEVICE = C.DEVICE


def value(policy, logits1, logits2=None):
    """Conservative Q (min over twin heads) and probability on the two outer bins, per sample."""
    centers = sac.bin_centers(policy.config, logits1.device)
    q1 = sac.expected_value(logits1, centers)
    p1 = logits1.float().softmax(-1)
    edge = p1[:, 0] + p1[:, -1]
    if logits2 is not None:
        q2 = sac.expected_value(logits2, centers)
        p2 = logits2.float().softmax(-1)
        edge = 0.5 * (edge + p2[:, 0] + p2[:, -1])
        return torch.minimum(q1, q2), edge
    return q1, edge


def compare(q, edge, to_go, config):
    q, edge, to_go = np.asarray(q, dtype=np.float64), np.asarray(edge), np.asarray(to_go)
    return dict(frames=len(q), correlation=float(np.corrcoef(q, to_go)[0, 1]), mean_abs_error=float(np.abs(q - to_go).mean()), mean_q=float(q.mean()),
                mean_return=float(to_go.mean()), edge_bins=float(edge.mean()), return_outside=float(((to_go < config.value_min) | (to_go > config.value_max)).mean()))


@torch.no_grad()
def dataset_frames(policy, root, weights, n, rng):
    """Q and return to go of n random frames of one root."""
    config = policy.config
    chunk, offsets = config.model.chunk_size, np.asarray(config.obs_offsets)
    meta = LeRobotDatasetMetadata(Path(root).name, root=root)
    frames = windows.read_frames(root)
    states = windows.states(frames)
    commands = np.stack(frames[ACTION]).astype(np.float32)
    actions = windows.command_targets(commands, frames, config.delta_absolute_dims)
    first, last = windows.episode_bounds(frames)
    starts = np.unique(first)
    actions[starts, :6] = commands[starts, :6] - states[starts, :6]
    terms, done, _ = transitions.read_rewards(root, weights, round(config.unit_max_s * meta.fps))
    to_go = transitions.returns_to_go(terms.sum(axis=1), done, frames, config.discount)
    ends = np.zeros(len(done), dtype=bool)  # the frame's unit has its done inside the episode
    for t in reversed(range(len(done))):
        ends[t] = done[t] or (t < last[t] and ends[t + 1])
    picked = np.sort(rng.choice(np.flatnonzero(ends), size=min(n, int(ends.sum())), replace=False))
    files = sorted(Path(root).glob("data/*/*.parquet"))
    task_index = pd.concat(pd.read_parquet(f, columns=["index", "task_index"]) for f in files).sort_values("index").task_index.to_numpy()
    tasks = pd.read_parquet(Path(root) / "meta/tasks.parquet").sort_values("task_index").index
    state_windows = windows.windows(states, frames, offsets)
    chunks = windows.windows(actions, frames, range(chunk))
    q, edge = [], []
    for batch in np.array_split(picked, int(np.ceil(len(picked) / BATCH))):
        cameras = []
        for t in batch:
            episode = meta.episodes[int(frames.episode_index[t])]
            at = (np.clip(t + offsets, first[t], None) - first[t]) / meta.fps
            cameras.append(torch.stack([
                F_vision.resize(decode_video_frames(Path(root) / meta.get_video_file_path(int(frames.episode_index[t]), key), (episode[f"videos/{key}/from_timestamp"] + at).tolist(), 1e-4, "pyav", return_uint8=True),
                                list(config.image_storage_size))
                for key in config.camera_keys], dim=1))  # (observations, n_cams, 3, H, W)
        cameras = torch.stack(cameras).to(DEVICE).float() / 255
        latents = [policy.encode(cameras[:, i]) for i in range(len(offsets))]
        captions = [render_caption(tasks[task_index[t]]) for t in batch]
        observation = policy.model.observe(*policy.inputs(captions, latents, torch.as_tensor(state_windows[batch]).to(DEVICE)))
        q_batch, edge_batch = value(policy, *policy.model.q_twin(observation, policy.scale(torch.as_tensor(chunks[batch]).to(DEVICE), "action")))
        q += q_batch.tolist()
        edge += edge_batch.tolist()
    return q, edge, to_go[picked]


class Policy(C.Policy):
    noise = True
    q, edge = None, None  # per decision of the present rollout

    def act(self, observation):
        model = self.policy.model
        raw_mean, log_std = model.act(observation)
        action = model.actor.sample(raw_mean, log_std)[0] if self.noise else model.actor.mean(raw_mean)
        q, edge = value(self.policy, *model.q_twin(observation, action))
        self.q.append(q.item())
        self.edge.append(edge.item())
        return action


def rollout(policy, folder, out, mode):
    """One rollout of one scene and its numbers; weights, unit limit and discount of the checkpoint."""
    config = policy.config
    policy.noise, policy.q, policy.edge = mode == "sampled", [], []
    summary, ticks_per_s, decisions = C.rollout(policy, folder, out, config.unit_max_s)
    rows = json.loads((out / "rewards.json").read_text())
    placed, released = RW.unit_events(rows)
    done, failure, _ = transitions.units(placed, released, np.zeros(len(rows), dtype=bool), np.zeros(len(rows), dtype=int), round(config.unit_max_s * C.FPS))
    terms = np.stack([*(np.array([row[term] for row in rows]) for term in RW.TERMS), failure], axis=1) * np.array([config.reward_weights[term] for term in transitions.REWARD_TERMS])
    to_go = transitions.returns_to_go(terms.sum(axis=1), done, pd.DataFrame({"episode_index": np.zeros(len(rows), dtype=int)}), config.discount)
    starts = np.append(0, np.flatnonzero(done)[:-1] + 1)
    return dict(scene=folder.name, mode=mode, objects=len(rows[0]["objects"]), placed=len(summary["placed"]), ended=summary["ended"], seconds=summary["seconds"],
                units_placed=int((done & placed).sum()), units_failed=int((done & released).sum()), units_at_limit=int((done & ~placed & ~released).sum()),
                return_per_unit=float(to_go[starts].mean()), per_second={term: float(terms[:, i].sum() / summary["seconds"]) for i, term in enumerate(transitions.REWARD_TERMS)},
                q=policy.q, edge_bins=policy.edge, return_to_go=to_go[:: config.model.chunk_size].tolist(),
                ticks_per_s=round(ticks_per_s, 1), decision_ms=round(1e3 * float(np.median(decisions)), 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--scenes", type=int, default=len(SCENES))
    parser.add_argument("--modes", nargs="+", default=["sampled", "mean"])
    parser.add_argument("--held-out", nargs="*", default=list(HELD_OUT))
    args = parser.parse_args()
    step_dir = args.checkpoint.resolve().parent
    out = args.out
    if out is None:
        out = step_dir.parents[1] / "validation" / f"step_{int(step_dir.name):08d}"
    policy = Policy(args.checkpoint)
    config = policy.config
    summary = dict(checkpoint=str(args.checkpoint), reward_weights=config.reward_weights, unit_max_s=config.unit_max_s, discount=config.discount,
                   value_range=[config.value_min, config.value_max], critic={}, rollouts=[], seconds={})

    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    sources = json.loads((args.checkpoint / "train_config.json").read_text())["dataset"]["sources"]
    roots = [*((Path(root).name, root, None, "held out") for root in args.held_out),
             *((source["name"], source["root"], source["reward_weights"], "training frames") for source in sources)]
    for name, root, weights, kind in roots:
        if weights is None:
            weights = config.reward_weights
        q, edge, to_go = dataset_frames(policy.policy, root, weights, args.frames, rng)
        summary["critic"][name] = dict(root=root, frames_are=kind, **compare(q, edge, to_go, config))
    summary["seconds"]["dataset_frames"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    for mode in args.modes:
        torch.manual_seed(0)
        for scene in SCENES[: args.scenes]:
            summary["rollouts"].append(rollout(policy, SCENE_ROOT.resolve() / scene, out / "rollouts" / scene / mode, mode))
            print(json.dumps({k: v for k, v in summary["rollouts"][-1].items() if k not in ("q", "edge_bins", "return_to_go", "per_second")}), flush=True)
    summary["seconds"]["rollouts"] = round(time.perf_counter() - t0, 1)
    for mode in args.modes:
        runs = [r for r in summary["rollouts"] if r["mode"] == mode]
        q, edge, to_go = (np.concatenate([r[key] for r in runs]) for key in ("q", "edge_bins", "return_to_go"))
        summary["critic"][f"sim rollouts, {mode}"] = dict(root=str(out / "rollouts"), frames_are="held out (this checkpoint's rollouts)", **compare(q, edge, to_go, config))
        units = sum(r["units_placed"] + r["units_failed"] + r["units_at_limit"] for r in runs)
        summary[f"rollouts_{mode}"] = dict(
            scenes=len(runs), objects=sum(r["objects"] for r in runs), placed=sum(r["placed"] for r in runs), units_placed=sum(r["units_placed"] for r in runs),
            units_failed=sum(r["units_failed"] for r in runs), units_at_limit=sum(r["units_at_limit"] for r in runs),
            return_per_unit=sum(r["return_per_unit"] * (r["units_placed"] + r["units_failed"] + r["units_at_limit"]) for r in runs) / units,
            seconds=sum(r["seconds"] for r in runs),
            per_second={term: sum(r["per_second"][term] * r["seconds"] for r in runs) / sum(r["seconds"] for r in runs) for term in transitions.REWARD_TERMS})

    t0 = time.perf_counter()
    S.clips(out / "clips", [out / "rollouts" / r["scene"] / r["mode"] for r in summary["rollouts"]])
    for raw in (out / "clips").glob("_*_raw.mp4"):
        raw.unlink()
    summary["seconds"]["clips"] = round(time.perf_counter() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    print(f"\n{args.checkpoint}\ncritic: Q next to the return to go of the unit (value units)")
    print(f"{'frames':66s} {'n':>5s} {'corr':>6s} {'abs err':>8s} {'mean Q':>7s} {'mean ret':>8s} {'edge bins':>9s} {'ret outside':>11s}")
    for name, c in summary["critic"].items():
        print(f"{name + ' (' + c['frames_are'].split(' (')[0] + ')':66s} {c['frames']:5d} {c['correlation']:6.3f} {c['mean_abs_error']:8.3f} {c['mean_q']:7.3f} {c['mean_return']:8.3f} {c['edge_bins']:9.4f} {c['return_outside']:11.4f}")
    print("\nsim rollouts (units: placed / failed / at the limit; return and terms in value units, terms per second)")
    terms = transitions.REWARD_TERMS
    print(f"{'scene':8s} {'mode':8s} {'placed':>6s} {'units':>9s} {'ret/unit':>8s} {'s':>6s} " + " ".join(f"{term:>8s}" for term in terms))
    for r in [*summary["rollouts"], *(dict(scene="all", mode=mode, **summary[f"rollouts_{mode}"]) for mode in args.modes)]:
        print(f"{r['scene']:8s} {r['mode']:8s} {str(r['placed']) + '/' + str(r['objects']):>6s} {'%d/%d/%d' % (r['units_placed'], r['units_failed'], r['units_at_limit']):>9s} "
              f"{r['return_per_unit']:8.3f} {r['seconds']:6.1f} " + " ".join(f"{r['per_second'][term]:8.4f}" for term in terms))
    print(f"\nseconds: {summary['seconds']}\n{out / 'summary.json'}\n{out / 'clips'}")


if __name__ == "__main__":
    main()
