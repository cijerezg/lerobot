"""Collect one round of sim episodes with the tinyFLUX policy (policies/tinyflux), for the offline-rounds SAC: every episode is a
sampled small objects scene and one rollout, kept in the files of run_plan.py.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/collect_round.py <round out folder> <n episodes> --checkpoint <run>/checkpoints/<step>/pretrained_model [--scenes <scenes folder>] [--seed 2000] [--max-s 30]

Scene of episode i: a fresh draw of sample_episodes.py with seed + i (objects, counts, yaw, table, room, top camera; written to
<round out folder>/rebot_b601_sim/scenes/ep_<i> as make_rl_episodes.py does), or with --scenes the first n ep_* folders of an
existing scenes folder (outputs/sim_rl/round0/rebot_b601_sim/scenes). Give every round its own seed (round0 used 1000).
--checkpoint is a checkpoint of the tinyflux_rl trainer (rl/tinyflux): the weights and, in its config.json, the quantiles, the
cameras and the observation times. The model inputs are built by the policy's own code (TinyFluxPolicy.encode / inputs / scale).

The rollout goes to <round out folder>/trajectories/ep_<i>/try_0/: top.mp4, wrist.mp4, traj.npz, rewards.json, summary.json,
sheet.png (top | wrist at the decisions) as run_plan.Recorder writes them; no plan.json. An episode whose try_0 exists is skipped.

One decision per CHUNK ticks (1 s), from the observation of that tick, with no delay; the chunk is executed to its end.
- images: top and wrist at -2 / -1 / 0 s (before the episode: its first frame), each 448 x 448, side by side, one VAE
  snapshot each;
- state: position, smoothed velocity, smoothed torque at the same three times (rl/flux3/inference.state_window), scaled with
  the checkpoint's state quantiles;
- text: render_caption of the task string make_rl_dataset.py writes;
- action: the actor's chunk plus its noise (Actor.sample: Gaussian at 3 knots per joint, std = exp(log std), interpolated
  along the chunk), scaled back with the checkpoint's action quantiles, arm joints = change of the command per tick summed
  up from the last command (at the start: the measured position), gripper = the command itself.
The commands are kept inside the joint limits; the robot slews them (run_plan.SLEW: 50 deg/s, gripper 180).

The episode ends when the reward says done (every object placed, or one off the desk) or when one unit (one object: up to
a place or a drop, rewards.unit_events) has taken --max-s. ``done`` stays False in traj.npz and summary.json then; the reader
of the dataset makes that last tick a failed unit (rl/tinyflux/transitions.py). summary.json says which it was in ``ended``
("placed" / "off_desk" / "time_limit").
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as F_vision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_rl_dataset as D  # noqa: E402
import make_rl_episodes as M  # noqa: E402
import run_plan as R  # noqa: E402

from lerobot.rl.flux3.inference import state_window  # noqa: E402
from lerobot.rl.tinyflux.online_sim import anti_windup_anchor  # noqa: E402
from lerobot.rl.tinyflux.rl_tinyflux import TinyFluxPolicy, render_caption  # noqa: E402

FPS = R.FPS
MAX_S = 30.0
DEVICE = torch.device("cuda")


class Policy:
    def __init__(self, checkpoint):
        self.policy = TinyFluxPolicy.from_pretrained(checkpoint).to(DEVICE).eval()
        self.config = self.policy.config
        self.captions = [render_caption(D.TASK)]
        self.offsets = self.config.obs_offsets
        self.snapshots = deque(maxlen=len(self.offsets))

    def snapshot(self, obs):
        """The VAE latent of top | wrist, (1, 96, 1, 14, 28), from the frames at the size the trainer's cache stores."""
        cameras = torch.stack([F_vision.resize(torch.as_tensor(obs[key.split(".")[-1]]).permute(2, 0, 1), list(self.config.image_storage_size))
                               for key in self.config.camera_keys])
        return self.policy.encode(cameras[None].to(DEVICE).float() / 255)

    def act(self, observation):
        """The scaled chunk of one decision: the actor's mean plus its noise."""
        model = self.policy.model
        return model.actor.sample(*model.act(observation))[0]

    @torch.no_grad()
    def chunk(self, obs, positions, velocities, torques, last_command):
        """The next CHUNK commands (follower deg) from the present observation and the episode's readings so far (the last = now),
        and the seconds it took. An empty ``snapshots`` = the start of an episode."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        latent = self.snapshot(obs)
        for _ in range(1 if self.snapshots else len(self.offsets)):
            self.snapshots.append(latent)
        state = state_window(positions[np.clip(len(positions) - 1 + np.array(self.offsets), 0, None)], velocities, torques, self.offsets)
        observation = self.policy.model.observe(*self.policy.inputs(self.captions, list(self.snapshots), torch.as_tensor(state)[None].to(DEVICE)))
        action = self.policy.scale(self.act(observation)[0].double(), "action", inverse=True).cpu().numpy()
        anchor = anti_windup_anchor(last_command, positions[-1])
        commands = np.concatenate([anchor[:6] + action[:, :6].cumsum(0), action[:, 6:]], axis=1)
        torch.cuda.synchronize()
        return commands, time.perf_counter() - t0


def rollout(policy, folder, out, max_s):
    robot = R.make_robot(folder)
    robot.connect()
    rec = R.Recorder(robot, out)
    low, high = np.array(list(robot.config.joint_limits.values())).T
    n = policy.config.model.chunk_size
    policy.snapshots.clear()
    tiles, decisions = [], []
    t0 = time.perf_counter()
    start, seen, t = 0, set(), 0  # the unit's first tick, the objects placed so far
    while True:
        if t % n == 0:
            obs = robot.get_observation()  # the observation Recorder.tick reads again below
            pos, vel, torque = (np.array([obs[f"{name}.{key}"] for name in robot.motor_names]) for key in ("pos", "vel", "torque"))
            commands, took = policy.chunk(obs, np.array(rec.log["state"] + [pos]), rec.log["velocity"] + [vel], rec.log["effort"] + [torque],
                                          rec.log["action"][-1] if t else pos)
            commands = np.clip(commands, low, high)
            decisions.append(took)
            tiles.append((f"t {t // FPS} s", np.hstack([obs[k] for k in R.CAMERAS])))
        _, row = rec.tick(commands[t % n])
        t += 1
        placed = {name for name, o in row["objects"].items() if o["placed"]}
        if placed - seen or row["drop"] < 0:  # the unit ended (rewards.unit_events); the next one has max_s again
            start = t
        seen |= placed
        if row["done"] or t - start >= max_s * FPS:
            break
    wall = time.perf_counter() - t0
    summary = rec.save(folder.name, None, tiles, waypoints=[], ended="placed" if row["success"] else "off_desk" if row["done"] else "time_limit")
    robot.disconnect()
    return summary, len(rec.log["action"]) / wall, decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=Path)
    parser.add_argument("episodes", type=int)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scenes", type=Path)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--max-s", type=float, default=MAX_S)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if args.scenes is None:
        root = args.round.resolve() / "rebot_b601_sim" / "scenes"
        drawn = M.setup(root)
        folders = [root / f"ep_{i:04d}" for i in range(args.episodes)]
    else:
        folders = sorted(args.scenes.resolve().glob("ep_*"))[: args.episodes]
    policy = Policy(args.checkpoint)
    for i, folder in enumerate(folders):
        out = args.round / "trajectories" / folder.name / "try_0"
        if out.exists():
            continue
        if not folder.exists():
            M.episode(folder, np.random.default_rng(args.seed + i), drawn)
        summary, ticks_per_s, decisions = rollout(policy, folder, out, args.max_s)
        print(json.dumps(dict(episode=folder.name, objects=list(json.loads((folder / "episode.json").read_text())["objects"]), seconds=summary["seconds"], ended=summary["ended"],
                              placed=len(summary["placed"]), **{"return": summary["reward"]["return"]}, ticks_per_s=round(ticks_per_s, 1),
                              decision_ms=round(1e3 * float(np.median(decisions)), 1), first_decision_ms=round(1e3 * decisions[0], 1),
                              gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)


if __name__ == "__main__":
    main()
