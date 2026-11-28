"""run_plan.py trajectories of one round as a LeRobot dataset root for the off-policy trainer, in the layout of the real
small objects roots (outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v*).

    PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/make_rl_dataset.py <round folder> [<out root> = <round folder>/dataset]

One dataset episode per run with a summary.json (<round folder>/trajectories/ep_XXXX/try_k; failed tries too, crashed runs
have no summary). Only reads the trajectories; <out root> must not exist. Frame t = the observation before command t (the
videos' last frame, the observation after the last command, is left out), the command, and what the step gave:

    reward.<term>           the five terms of rewards.py; next.reward = their sum. time / torque / table are computed here from the
                            raw quantities with the weights rewards.py has now (the runs logged torque with another TORQUE_PER_S);
                            progress / drop are the logged ones (their weights sit inside the potential and the drop count)
    reward.potential / d_tip_m / table_n / contact_torque   the raw quantities as logged (d_tip_m 0 once every object is placed)
    reward.placed           an object counts as placed for the first time on this tick   } the ends of the critic's units
    reward.released         a unit ends without a place (drop charged, object off desk)  } (rewards.unit_events)
    next.done               the reward's done (every object placed, or one off the desk)
    next.truncated          last frame of a run that ended without it (end of the plan, IK failure)

The per object quantities stay in rewards.json. meta/sim_episodes.parquet has one row per dataset episode: source episode, try,
success, done, truncated, return. The cameras are encoded again by the dataset writer (the real roots' codec; the run's mp4
are h264 with one frame more than ticks).
"""
import json
import sys
from pathlib import Path

import imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.rebot_b601_sim import rewards as RW
from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import RebotB601SimRobotConfig
from lerobot.robots.rebot_b601_sim.tasks import task_for
from lerobot.utils.constants import ACTION, DONE, OBS_EFFORT, OBS_IMAGES, OBS_STATE, OBS_VELOCITY, REWARD, TRUNCATED

FPS = 30
TASK = task_for("die_cup_left_p1").task  # the small objects task string, as recorded
MOTORS = list(RebotB601SimRobotConfig(scene="").joint_limits)
CAMERAS = ("wrist", "top")
RAW = dict(potential=1, d_tip_m=1, table_n=1, contact_torque=6)


def features():
    vector = lambda suffix: dict(dtype="float32", shape=(len(MOTORS),), names=[f"{m}.{suffix}" for m in MOTORS])  # noqa: E731
    return {ACTION: vector("pos"), OBS_STATE: vector("pos"), OBS_VELOCITY: vector("vel"), OBS_EFFORT: vector("torque"),
            **{f"{OBS_IMAGES}.{k}": dict(dtype="video", shape=(480, 640, 3), names=["height", "width", "channels"]) for k in CAMERAS},
            REWARD: dict(dtype="float32", shape=(1,), names=None), DONE: dict(dtype="bool", shape=(1,), names=None), TRUNCATED: dict(dtype="bool", shape=(1,), names=None),
            **{f"reward.{k}": dict(dtype="float32", shape=(1,), names=None) for k in RW.TERMS},
            **{f"reward.{k}": dict(dtype="bool", shape=(1,), names=None) for k in ("placed", "released")},
            **{f"reward.{k}": dict(dtype="float32", shape=(n,), names=None) for k, n in RAW.items()}}


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src / "dataset"
    dataset = LeRobotDataset.create(repo_id=f"sim_rl/{src.name}", fps=FPS, features=features(), root=out, robot_type="rebot_b601_sim", streaming_encoding=True)
    episodes = []
    for folder in sorted(p.parent for p in src.glob("trajectories/ep_*/try_*/summary.json")):
        traj, rows, summary = np.load(folder / "traj.npz"), json.loads((folder / "rewards.json").read_text()), json.loads((folder / "summary.json").read_text())
        n = len(traj["action"])
        raw = {k: np.array([row[k] or 0.0 for row in rows], dtype=np.float64).reshape(n, -1) for k in RAW}
        terms = dict(zip(RW.TERMS, traj["terms"].astype(np.float64).T, strict=True))  # a run ends at done, so every tick is charged
        terms["time"] = np.full(n, -RW.TIME_PER_S / FPS)
        terms["torque"] = -RW.TORQUE_PER_S / FPS * np.clip((np.abs(raw["contact_torque"]) - RW.TORQUE_THRESHOLD) / RW.TORQUE_THRESHOLD, 0.0, RW.TORQUE_CLIP).sum(1)
        terms["table"] = -RW.TABLE_PER_S / FPS * np.minimum(raw["table_n"][:, 0] / RW.TABLE_FORCE_N, RW.TABLE_CLIP)
        reward = sum(terms.values())
        placed, released = RW.unit_events(rows)
        videos = [imageio.get_reader(folder / f"{k}.mp4") for k in CAMERAS]
        for t, *images in zip(range(n), *videos, strict=False):
            last = t == n - 1
            dataset.add_frame({
                "task": TASK, ACTION: traj["action"][t], OBS_STATE: traj["state"][t], OBS_VELOCITY: traj["velocity"][t], OBS_EFFORT: traj["effort"][t],
                **{f"{OBS_IMAGES}.{k}": image for k, image in zip(CAMERAS, images, strict=True)},
                REWARD: np.float32([reward[t]]), DONE: traj["done"][t : t + 1], TRUNCATED: np.array([last and not traj["done"][t]]),
                **{f"reward.{k}": np.float32([terms[k][t]]) for k in RW.TERMS},
                "reward.placed": placed[t : t + 1], "reward.released": released[t : t + 1],
                **{f"reward.{k}": raw[k][t].astype(np.float32) for k in RAW},
            })
        for video in videos:
            video.close()
        dataset.save_episode()
        episodes.append(dict(episode_index=len(episodes), source_episode=int(folder.parent.name[3:]), source_try=int(folder.name[4:]), length=n, success=summary["success"],
                             done=summary["done"], truncated=not summary["done"], **{"return": float(reward.sum()), "return_logged": summary["reward"]["return"]}, problem=summary["problem"]))
        print(len(episodes) - 1, folder.parent.name, folder.name, n, "solved" if summary["success"] else "failed", flush=True)
    dataset.finalize()
    pq.write_table(pa.Table.from_pylist(episodes), out / "meta" / "sim_episodes.parquet")
    print(out, len(episodes), "episodes", sum(e["length"] for e in episodes), "frames")


if __name__ == "__main__":
    main()
