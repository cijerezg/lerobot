"""Low-dimensional inputs of FLUX 3 Action from one rebot root, computed in float32 from the parquet files.

The replay buffer keeps states and actions in bf16, so the state and command windows are built here and
installed as buffer columns (``Flux3Trainer.prepare_buffer``). Everything is per dataset frame, in frame order.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.rl.flux3.rl_flux3 import (
    MOTION_TO_INDEX,
    QUALITY_TO_INDEX,
    SPEED_LEVEL_ALIASES,
    SPEED_LEVELS,
)
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.gripper_torque import smooth_gripper_torque
from lerobot.utils.motor_velocity import smooth_velocity

OBS_VELOCITY = "observation.velocity"
OBS_EFFORT = "observation.effort"


def read_frames(root, *, include_velocity: bool = True) -> pd.DataFrame:
    files = sorted(Path(root).glob("data/*/*.parquet"))
    columns = ["index", "episode_index", ACTION, OBS_STATE, OBS_EFFORT]
    if include_velocity:
        columns.insert(4, OBS_VELOCITY)
    return pd.concat(pd.read_parquet(f, columns=columns) for f in files).sort_values("index").reset_index(drop=True)


def episode_bounds(frames: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """First and last frame of each frame's episode."""
    episode = frames.episode_index.to_numpy()
    starts = np.flatnonzero(np.diff(episode, prepend=episode[0] - 1))
    ends = np.append(starts[1:], len(episode)) - 1
    lengths = ends - starts + 1
    return np.repeat(starts, lengths), np.repeat(ends, lengths)


def states(frames: pd.DataFrame, *, include_velocity: bool = True) -> np.ndarray:
    """[frames, 21] ([pos, vel, torque]) or [frames, 14] ([pos, torque]) of the 7 motors."""
    first, _ = episode_bounds(frames)
    cuts = np.unique(first)[1:]
    torque = np.concatenate(
        [
            np.stack([smooth_gripper_torque(joint) for joint in part.T], axis=1)
            for part in np.split(np.stack(frames[OBS_EFFORT]).astype(np.float64), cuts)
        ]
    )
    if not include_velocity:
        return np.concatenate([np.stack(frames[OBS_STATE]), torque], axis=1).astype(np.float32)
    velocity = np.concatenate([smooth_velocity(part) for part in np.split(np.stack(frames[OBS_VELOCITY]), cuts)])
    return np.concatenate([np.stack(frames[OBS_STATE]), velocity, torque], axis=1).astype(np.float32)


def windows(values: np.ndarray, frames: pd.DataFrame, offsets) -> np.ndarray:
    """[frames, len(offsets), width]: ``values`` at each frame + offset, held at the ends of the episode."""
    first, last = episode_bounds(frames)
    index = np.arange(len(values))[:, None] + np.asarray(offsets)[None]
    return values[np.clip(index, first[:, None], last[:, None])]


def command_targets(commands: np.ndarray, frames: pd.DataFrame, absolute_dims) -> np.ndarray:
    """[frames, 7]: the command minus the one before it; ``absolute_dims`` keep the command itself."""
    targets = commands - windows(commands, frames, [-1])[:, 0]
    targets[:, absolute_dims] = commands[:, absolute_dims]
    return targets


def quantiles(values: np.ndarray) -> dict[str, list[float]]:
    return {"q01": np.quantile(values, 0.01, axis=0).tolist(), "q99": np.quantile(values, 0.99, axis=0).tolist()}


def anchor_chunks(
    commands: np.ndarray,
    states: np.ndarray,
    frames: pd.DataFrame,
    chunk_size: int,
    absolute_dims,
) -> np.ndarray:
    """[valid_windows, chunk_size, 7]: c_{t+k} - s_t at each step k=0..chunk_size-1; absolute_dims stay c_{t+k}."""
    first, last = episode_bounds(frames)
    n = len(commands)
    starts = np.flatnonzero((np.arange(n) + chunk_size - 1 <= last) & (first == first[np.minimum(np.arange(n) + chunk_size - 1, n - 1)]))
    idx = starts[:, None] + np.arange(chunk_size)[None, :]
    cmd_win = commands[idx]
    chunks = cmd_win - states[starts, None, : commands.shape[1]]
    if absolute_dims:
        chunks[:, :, absolute_dims] = cmd_win[:, :, absolute_dims]
    return chunks


def normalization_stats(
    roots,
    absolute_dims,
    *,
    action_representation: str = "delta",
    chunk_size: int | None = None,
    symmetric_deltas: bool = False,
    first_step_from_state: bool = False,
    include_velocity: bool = True,
) -> dict[str, dict[str, list[float]]]:
    """Pooled 1% / 99% quantiles of the 21-wide (or 14-wide) state and of the action targets."""
    tables = [read_frames(root, include_velocity=include_velocity) for root in roots]
    all_states = [states(t, include_velocity=include_velocity) for t in tables]
    if action_representation == "anchor":
        if chunk_size is None or chunk_size < 1:
            raise ValueError("anchor normalization_stats requires chunk_size >= 1")
        all_chunks = [
            anchor_chunks(np.stack(t[ACTION]).astype(np.float32), st, t, chunk_size, absolute_dims)
            for t, st in zip(tables, all_states, strict=True)
        ]
        pooled = np.concatenate(all_chunks, axis=0)
        act_q = {
            "q01": np.quantile(pooled, 0.01, axis=0).tolist(),
            "q99": np.quantile(pooled, 0.99, axis=0).tolist(),
        }
        return {
            "state": quantiles(np.concatenate(all_states)),
            "action": act_q,
        }
    all_actions = []
    for t, st in zip(tables, all_states, strict=True):
        commands = np.stack(t[ACTION]).astype(np.float32)
        acts = (
            commands
            if action_representation == "absolute"
            else command_targets(commands, t, absolute_dims)
        )
        if first_step_from_state and action_representation == "delta":
            starts = np.unique(episode_bounds(t)[0])
            action_dim = acts.shape[1]
            abs_set = {d % action_dim for d in absolute_dims}
            delta_dims = [d for d in range(action_dim) if d not in abs_set]
            acts[starts[:, None], delta_dims] = commands[starts[:, None], delta_dims] - st[starts[:, None], delta_dims]
        all_actions.append(acts)
    act_q = quantiles(np.concatenate(all_actions))
    if symmetric_deltas:
        action_dim = len(act_q["q01"])
        abs_set = {d % action_dim for d in absolute_dims}
        for d in range(action_dim):
            if d not in abs_set:
                bound = max(abs(act_q["q01"][d]), abs(act_q["q99"][d]))
                act_q["q01"][d] = -bound
                act_q["q99"][d] = bound
    return {
        "state": quantiles(np.concatenate(all_states)),
        "action": act_q,
    }


def mistakes(root, frames: int) -> np.ndarray:
    """[frames] bool from meta/mistakes.parquet (a mistake within the next second, annotation_rubric.md)."""
    flags = np.zeros(frames, dtype=bool)
    for row in pd.read_parquet(Path(root) / "meta/mistakes.parquet").itertuples():
        flags[row.from_index : row.to_index] = True
    return flags


def speed_levels(root, frames: int) -> np.ndarray:
    """[frames] index into SPEED_LEVELS ('low', 'neutral', 'fast') from meta/speed_level.parquet; -1 = no level."""
    levels = np.full(frames, -1)
    for row in pd.read_parquet(Path(root) / "meta/speed_level.parquet").itertuples():
        lvl = SPEED_LEVEL_ALIASES.get(str(row.level), str(row.level))
        levels[row.from_index : row.to_index] = SPEED_LEVELS.index(lvl)
    return levels


def quality_high(root, frames: int) -> np.ndarray:
    """[frames] bool from meta/quality_high.parquet (next 1 s is high quality, annotation_rubric.md section 5)."""
    flags = np.zeros(frames, dtype=bool)
    path = Path(root) / "meta/quality_high.parquet"
    if not path.exists():
        return flags
    for row in pd.read_parquet(path).itertuples():
        flags[row.from_index : row.to_index] = True
    return flags


def quality_levels(root, frames: int) -> np.ndarray:
    """[frames] index into QUALITY_LEVELS ('bad', 'neutral', 'high').

    Reads ``meta/quality_level.parquet`` when available; otherwise derives 3-way quality from
    ``meta/quality_high.parquet`` and ``meta/mistakes.parquet`` so older roots load seamlessly.
    """
    levels = np.full(frames, QUALITY_TO_INDEX["neutral"], dtype=np.int64)
    path = Path(root) / "meta/quality_level.parquet"
    if path.exists():
        for row in pd.read_parquet(path).itertuples():
            lvl = str(row.level)
            if lvl in QUALITY_TO_INDEX:
                levels[row.from_index : row.to_index] = QUALITY_TO_INDEX[lvl]
    else:
        high = quality_high(root, frames)
        levels[high] = QUALITY_TO_INDEX["high"]
    mistake_path = Path(root) / "meta/mistakes.parquet"
    if mistake_path.exists():
        levels[mistakes(root, frames)] = QUALITY_TO_INDEX["bad"]
    return levels


def motion_levels(root, frames: int) -> np.ndarray:
    """[frames] index into MOTION_LEVELS from meta/motion_level.parquet; -1 = no motion label."""
    levels = np.full(frames, -1, dtype=np.int64)
    path = Path(root) / "meta/motion_level.parquet"
    if not path.exists():
        return levels
    for row in pd.read_parquet(path).itertuples():
        levels[row.from_index : row.to_index] = MOTION_TO_INDEX[str(row.motion)]
    return levels
