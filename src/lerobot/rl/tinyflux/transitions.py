"""Chunk-level transitions of the SAC loop, per dataset frame, from the parquet files of one root.

Frame t holds the observation before command t and what that command earned (``reward.<term>``, ``reward.placed``,
``reward.released``). A root without these columns (a real one) gets them from the store of
scripts/sim_builders/small_objects/make_real_rewards.py (``rewards.reward_columns``).

The critic's unit is one object (approach, grasp, move, release), not the recorded episode (``units``):

    done_t      = reward.placed_t or reward.released_t     a place that counts, or a release / drop that does not
                  or failed_t                              sim: the run stopped with an object not placed (end of the
                                                           plan, IK failure: ``next.truncated`` of the root)
                  or (apply_timeout and t is frame number unit_frames of its unit; sim only — real human demos that
                     take > unit_max_s on careful insertions are not failed mid-manipulation)
    failure_t   = -1 on a done without a place, else 0     the term ``failure`` of the weights
    truncated_t = last frame of an episode without a done  (a real recording that stops, the frames after the last place)

With H = chunk size, the transition of frame t is (s_t, a_{t:t+H}, R_t, s_{t+H}, bootstrap_t):

    r_t         = sum over terms of weight[term] * reward.<term>_t
    R_t         = sum_{k < n} discount^k * r_{t+k}     n = steps up to the first done, the episode end, or H
    bootstrap_t = discount^H                           no done inside the chunk
                  0                                    a done inside the chunk
    valid_t     = False                                the episode ends inside the chunk without a done
                                                       (s_{t+H} was never recorded); left out of the critic loss

Run on dataset roots to print the range the value bins have to cover:

    uv run python -m lerobot.rl.tinyflux.transitions outputs/sim_rl/round0/dataset_units
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lerobot.rl.flux3 import windows
from lerobot.utils.constants import DONE, TRUNCATED

REWARD_TERMS = ("progress", "time", "torque", "table", "drop", "failure")  # robots/rebot_b601_sim/rewards.py; failure: units()
EVENTS = ("reward.placed", "reward.released", TRUNCATED, "episode_index")


def units(
    placed: np.ndarray,
    released: np.ndarray,
    failed: np.ndarray,
    episode: np.ndarray,
    unit_frames: int,
    *,
    apply_timeout: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[frames] done, failure and truncated of the module docstring."""
    n = len(placed)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
    done, failure = np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float64)
    start = 0
    for t in range(n):
        if t > 0 and episode[t] != episode[t - 1]:
            start = t
        timed_out = apply_timeout and unit_frames > 0 and (t - start + 1 == unit_frames)
        if placed[t] or released[t] or failed[t] or timed_out:
            done[t] = True
            failure[t] = 0.0 if placed[t] else -1.0
            start = t + 1
    last = np.append(episode[1:] != episode[:-1], True)
    return done, failure, last & ~done


def unit_succeeded(
    done: np.ndarray, failed_done: np.ndarray, frames: pd.DataFrame, *, truncated_ok: bool = True
) -> np.ndarray:
    """[frames] bool: True when frame t's unit ends in a placement (or an unfailed recording tail when ``truncated_ok``)."""
    n = len(done)
    if n == 0:
        return np.zeros(0, dtype=bool)
    _, last = windows.episode_bounds(frames)
    ok = np.zeros(n, dtype=bool)
    for t in reversed(range(n)):
        if done[t]:
            ok[t] = not bool(failed_done[t])
        elif t < last[t]:
            ok[t] = ok[t + 1]
        else:
            ok[t] = truncated_ok
    return ok


def has_reward_columns(root) -> bool:
    """True for a root whose parquet files hold the reward columns (a sim root)."""
    return DONE in pq.read_schema(sorted(Path(root).glob("data/*/*.parquet"))[0]).names


def read_rewards(root, weights: dict[str, float], unit_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[frames, terms] weight * reward term (order of ``REWARD_TERMS``), [frames] done and truncated, in frame order.

    The step reward r_t is the sum over the terms. Sim roots enforce ``unit_frames`` timeouts; real teleop roots only
    terminate units on annotated placement / release events so careful slow insertions are not marked as failures.
    """
    files = sorted(Path(root).glob("data/*/*.parquet"))
    columns = [*EVENTS, *(f"reward.{term}" for term in REWARD_TERMS if term != "failure")]
    is_sim = has_reward_columns(root)
    if is_sim:
        table = pd.concat(pd.read_parquet(f, columns=["index", *columns]) for f in files).sort_values("index")
        table = {key: np.stack(table[key]).reshape(-1) for key in columns}
    else:
        from lerobot.robots.rebot_b601_sim.rewards import reward_columns  # imports mujoco

        table = reward_columns(root)
        table[TRUNCATED] = np.zeros(len(table[TRUNCATED]), dtype=bool)  # a recording that stops is not the end of a unit
    done, table["reward.failure"], truncated = units(
        *(table[key] for key in EVENTS), unit_frames, apply_timeout=is_sim
    )
    terms = np.stack([weights[term] * table[f"reward.{term}"].astype(np.float64) for term in REWARD_TERMS], axis=1)
    return terms, done, truncated


def chunk_transitions(terms: np.ndarray, done: np.ndarray, frames: pd.DataFrame, chunk: int, discount: float) -> dict:
    """[frames] ``return``, ``bootstrap`` and ``valid`` of the module docstring, from ``terms`` [frames, terms].

    ``terms`` [frames, terms]: R_t of each reward term alone; ``return`` is their sum.
    """
    _, last = windows.episode_bounds(frames)
    t = np.arange(len(terms))
    ret = np.zeros(terms.shape)
    alive = np.ones(len(terms), dtype=bool)
    terminal = np.zeros(len(terms), dtype=bool)
    for k in range(chunk):
        j = np.minimum(t + k, last)
        alive &= t + k <= last
        ret += (alive * discount**k)[:, None] * terms[j]
        terminal |= alive & done[j]
        alive &= ~done[j]
    return {
        "return": ret.sum(axis=1).astype(np.float32),
        "terms": ret.astype(np.float32),
        "bootstrap": np.where(terminal, 0.0, discount**chunk).astype(np.float32),
        "valid": terminal | (t + chunk <= last),
    }


def returns_to_go(reward: np.ndarray, done: np.ndarray, frames: pd.DataFrame, discount: float) -> np.ndarray:
    """[frames] sum_{k >= 0} discount^k * r_{t+k} to the end of the unit (the first done, or the episode end)."""
    _, last = windows.episode_bounds(frames)
    out = np.zeros(len(reward))
    for t in reversed(range(len(reward))):
        out[t] = reward[t] + (discount * out[t + 1] if t < last[t] and not done[t] else 0.0)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--discount", type=float, default=0.97 ** (1 / 30))
    parser.add_argument("--chunk", type=int, default=30)
    parser.add_argument("--unit-frames", type=int, default=900)
    args = parser.parse_args()
    weights = dict.fromkeys(REWARD_TERMS, 0.1)
    print(f"discount {args.discount:.6f} per step, {args.discount**args.chunk:.4f} per chunk of {args.chunk}; weights {weights}")
    for root in args.roots:
        frames = windows.read_frames(root)
        terms, done, truncated = read_rewards(root, weights, args.unit_frames)
        reward = terms.sum(axis=1)
        columns = chunk_transitions(terms, done, frames, args.chunk, args.discount)
        to_go = returns_to_go(reward, done, frames, args.discount)
        print(f"{root}: {len(frames)} frames, {frames.episode_index.nunique()} episodes, {int(done.sum())} done, {int(truncated.sum())} truncated")
        print(f"  chunks with a done {(columns['bootstrap'] == 0).mean():.4f}, without s' {1 - columns['valid'].mean():.4f}")
        for name, values in (("step reward", reward), ("chunk return", columns["return"]), ("return to go", to_go)):
            q = np.quantile(values, [0, 0.01, 0.5, 0.99, 1])
            print(f"  {name:13s} min {q[0]:8.3f}  1% {q[1]:8.3f}  median {q[2]:8.3f}  99% {q[3]:8.3f}  max {q[4]:8.3f}")
