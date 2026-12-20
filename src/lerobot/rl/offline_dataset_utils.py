from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from lerobot.datasets.embodiment import (
    UNKNOWN_EMBODIMENT_INDEX,
    canonical_embodiment,
    embodiment_index,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.rl.buffer import ReplayBuffer, concatenate_variable_dim_batch_transitions
from lerobot.utils.constants import ACTION, OBS_EFFORT, OBS_STATE, OBS_VELOCITY
from lerobot.utils.depth_gripper_events import load_depth_gripper_event_targets
from lerobot.utils.gripper_torque import (
    GRIPPER_TORQUE_KEY,
    GRIPPER_TORQUE_LEVEL_KEY,
    gripper_torque_levels,
    smooth_gripper_torque,
)
from lerobot.utils.motor_velocity import VELOCITY_KEY, smooth_velocity
from lerobot.utils.tip_target import TIP_TARGET_KEY, tip_target_rows


@dataclass(frozen=True)
class OfflineDatasetSource:
    """Resolved runtime description of one physical offline dataset."""

    name: str
    root: str | None
    repo_id: str
    weight: float
    normalization_source: bool = False
    sampling_group: str = "rebot"
    episodes: list[int] | None = None
    episode_groups: dict[str, list[int]] = field(default_factory=dict)
    # Optional override for the prompt's embodiment clause. Only needed when a root's
    # meta/info.json robot_type is missing or wrong; otherwise it is read from there.
    embodiment: str | None = None
    # Image stride of this root's replay cache; None = policy.image_stride.
    image_stride: int | None = None
    # tinyflux_rl: weight per reward term of this root; None = policy.reward_weights.
    reward_weights: dict[str, float] | None = None


def _source_field(source, name: str, default=None):
    if isinstance(source, dict):
        return source.get(name, default)
    return getattr(source, name, default)


def get_offline_dataset_sources(cfg) -> list[OfflineDatasetSource]:
    """Resolve explicit collection sources or the legacy primary + additional paths."""
    dataset_cfg = getattr(cfg, "dataset", None)
    if dataset_cfg is None:
        return []
    configured = list(getattr(dataset_cfg, "sources", None) or [])
    legacy_paths = list(getattr(dataset_cfg, "additional_offline_dataset_paths", None) or [])
    if configured and legacy_paths:
        raise ValueError("Use dataset.sources or additional_offline_dataset_paths, not both.")
    fallback_repo_id = str(getattr(dataset_cfg, "repo_id", None) or "local/dataset")
    if configured:
        marked = [
            i for i, source in enumerate(configured) if _source_field(source, "normalization_source", False)
        ]
        if len(marked) > 1:
            raise ValueError("Exactly one dataset source may set normalization_source=true.")
        primary_index = marked[0] if marked else 0
        ordered = [configured[primary_index], *(s for i, s in enumerate(configured) if i != primary_index)]
        resolved = []
        for i, source in enumerate(ordered):
            root = str(_source_field(source, "root"))
            repo_id = str(_source_field(source, "repo_id", None) or fallback_repo_id)
            name = _source_field(source, "name", None) or Path(root).name
            weight = float(_source_field(source, "weight", 1.0))
            if weight <= 0:
                raise ValueError(f"Dataset source {name!r} has non-positive weight {weight}.")
            resolved.append(
                OfflineDatasetSource(
                    name=str(name),
                    root=root,
                    repo_id=repo_id,
                    weight=weight,
                    normalization_source=i == 0,
                    sampling_group=str(_source_field(source, "sampling_group", "rebot")),
                    episodes=_source_field(source, "episodes", None),
                    episode_groups=_source_field(source, "episode_groups", None) or {},
                    embodiment=_source_field(source, "embodiment", None),
                    image_stride=_source_field(source, "image_stride", None),
                    reward_weights=_source_field(source, "reward_weights", None),
                )
            )
        return resolved
    root = getattr(dataset_cfg, "root", None)
    primary_name = Path(root).name if root else fallback_repo_id.split("/")[-1]
    sources = [
        OfflineDatasetSource(
            name=primary_name,
            root=str(root) if root is not None else None,
            repo_id=fallback_repo_id,
            weight=1.0,
            normalization_source=True,
            episodes=getattr(dataset_cfg, "episodes", None),
            embodiment=getattr(dataset_cfg, "embodiment", None),
        )
    ]
    sources.extend(
        OfflineDatasetSource(
            name=Path(path).name,
            root=str(path),
            repo_id=fallback_repo_id,
            weight=1.0,
        )
        for path in legacy_paths
    )
    return sources


def load_offline_dataset(cfg, source: OfflineDatasetSource) -> LeRobotDataset:
    """Load one collection source without concatenating it with its peers."""
    from lerobot.transforms import ImageTransforms

    dataset_cfg = cfg.dataset
    image_transforms = (
        ImageTransforms(dataset_cfg.image_transforms) if dataset_cfg.image_transforms.enable else None
    )
    episodes = source.episodes
    if episodes is None and source.normalization_source and dataset_cfg.max_episodes is not None:
        episodes = list(range(dataset_cfg.max_episodes))
    dataset = LeRobotDataset(
        source.repo_id,
        root=source.root,
        episodes=episodes,
        image_transforms=image_transforms,
        revision=dataset_cfg.revision,
        video_backend=dataset_cfg.video_backend,
        return_uint8=True,
        tolerance_s=cfg.tolerance_s,
    )
    dataset.delta_timestamps = None
    dataset.delta_indices = None
    return dataset


def get_offline_dataset_weights(cfg) -> list[float]:
    return [source.weight for source in get_offline_dataset_sources(cfg)]


def buffer_state_keys(cfg, dataset=None) -> list[str]:
    """State keys for the LeRobot buffers of this run.

    Normally the policy's own `input_features`. A role-shaped policy has them renamed
    onto canonical camera roles, while the ReBot caches on disk were fingerprinted (and
    their columns written) under ReBot's spelling -- so the lookup and the load ask under
    the old names, and `RoleAlignedBuffer` renames the columns afterwards.
    """
    from lerobot.datasets.diverse_actor_selection import on_canonical_roles

    keys = list(cfg.policy.input_features.keys())
    if dataset is not None:
        from lerobot.rl.data_sources.prepared_rebot import prepared_rebot_contract

        features = getattr(dataset.meta, "features", {})
        if prepared_rebot_contract(dataset.root) is not None or (
            on_canonical_roles(keys) and on_canonical_roles(features)
        ):
            # Reannotated roots can keep canonical camera names without a prepared
            # contract. Match their recorded columns; the adapter supplies absent views.
            return [key for key in features if key.startswith("observation.")]
        # Motor velocity / torque columns are cached with the root whether or not the policy
        # reads them, so the lookup names them too.
        motor_keys = [key for key in (OBS_VELOCITY, OBS_EFFORT) if key in features and key not in keys]
    else:
        motor_keys = []
    if not on_canonical_roles(keys):
        return keys + motor_keys
    from lerobot.rl.data_sources.rebot_role_adapter import rebot_state_keys

    return rebot_state_keys(keys) + motor_keys


def pool_lowdim_stats(cfg, dataset, is_main_process: bool = False) -> None:
    """Replace the normalization source's action/state stats with pooled ones.

    Only ``sources[0]`` supplies normalization stats, but normalized state and
    action are clamped to [-1, 1] downstream: quantiles from one dataset collapse
    whatever the other sources reach beyond them. Quantiles do not aggregate from
    per-dataset summaries, so recompute them exactly over the pooled low-dim
    columns — a few hundred thousand rows of two 7-vectors, cheap to read.
    Visual stats are untouched (VISUAL is IDENTITY-normalized).
    """
    import numpy as np
    import pyarrow.parquet as pq

    from lerobot.datasets.compute_stats import DEFAULT_QUANTILES

    roots = [source.root for source in get_offline_dataset_sources(cfg) if source.root is not None]
    stats = getattr(getattr(dataset, "meta", None), "stats", None)
    if len(roots) < 2 or not stats:
        return

    # Velocity is pooled over the roots that recorded it (2026-11-13 on), whichever root is first.
    for key in (ACTION, OBS_STATE, OBS_VELOCITY):
        if key not in stats and key != OBS_VELOCITY:
            continue
        columns = []
        for root in roots:
            files = sorted(Path(root).rglob("data/**/*.parquet"))
            if not files:
                raise FileNotFoundError(
                    f"Offline source {root} has no data/**/*.parquet. Pooling would silently "
                    "normalize without it, so refusing to continue."
                )
            columns.extend(
                pq.read_table(f, columns=[key]).to_pandas()[key] for f in files if key in pq.read_schema(f).names
            )
        if not columns:
            continue
        values = np.concatenate([np.stack(c.values) for c in columns]).astype(np.float32)
        pooled = {
            "min": values.min(axis=0),
            "max": values.max(axis=0),
            "mean": values.mean(axis=0),
            "std": values.std(axis=0),
            "count": np.array([len(values)]),
        }
        for q in DEFAULT_QUANTILES:
            pooled[f"q{int(q * 100):02d}"] = np.quantile(values, q, axis=0)
        if is_main_process:
            logging.info(
                "[OfflineCollection] Pooled %s stats over %d roots / %d frames: "
                "q01 %s -> %s",
                key,
                len(roots),
                len(values),
                np.round(stats[key]["q01"], 1) if key in stats else None,
                np.round(pooled["q01"], 1),
            )
        stats[key] = pooled


# Which speed table of a ReBot root the run trains on. Candidates live side by side and
# none is overwritten; this names the adopted one and must describe the same method as
# SPEED_ATOMS_VIEW (datasets/diverse_corpus.py), because both halves of the mixture feed
# one "The speed is N of 5." clause.
#   speed.parquet            v4, work-normalized duration — rejected 2026-09-09
#   speed_hybrid_v1.parquet  v7, 1 s smoothed arm motion against the ReBot training
#                            percentiles nudged <= 0.35 bucket toward the duration label,
#                            one median per segment — adopted 2026-09-09, rejected 2026-10-26
#                            (a brisk reach and a slow fumble in one segment read as one speed)
#   speed_hybrid_v1_runs.parquet  the same v7 trace per frame: rounded score, runs under 1 s
#                            absorbed (hybrid_motion_speed.frame_runs) — ADOPTED 2026-10-26
#                            (same method as the corpus' speed_runs_hybrid_v1.jsonl)
REBOT_SPEED_TABLE = "speed_hybrid_v1_runs.parquet"
# Per-subtask precision (1-5) and contact (CONTACT_VOCAB code 0-14) tables. Optional,
# unlike speed: a root without them renders today's prompt (no clause, column -1).
REBOT_PRECISION_TABLE = "precision.parquet"
REBOT_CONTACT_TABLE = "contact.parquet"
# Rubric v2 quality stretches (annotation/rubrics/archive/quality_mistake_rubric_v2.md 5.1, 10). When a root has
# them, the frame grade comes from the stretches, not from episode_metadata's per-segment quality.
REBOT_QUALITY_SPANS_TABLE = "quality_spans.parquet"
# Rubric v2 precision windows (same rubric, 6). When a root has them, the frame's precision is the
# window's level inside a window and 1 elsewhere, not precision.parquet's per-segment level.
REBOT_PRECISION_WINDOWS_TABLE = "precision_windows.parquet"


def load_metadata_rows(
    root,
) -> tuple[list[dict], list[dict], list[dict], list[dict] | None, list[dict] | None]:
    """Read meta/episode_metadata.parquet + meta/mistakes.parquet (written by
    the annotation pass, lerobot/annotation) + the adopted speed table (REBOT_SPEED_TABLE) into the inputs
    ReplayBuffer.materialize_metadata expects. Raises when any of those is missing:
    metadata_enabled requires fully annotated datasets. The precision and contact tables
    (REBOT_PRECISION_TABLE, REBOT_CONTACT_TABLE) are optional and come back None when absent.
    A root with REBOT_QUALITY_SPANS_TABLE gets its segment rows split where the frame grade
    changes (split_segments_by_quality_spans). A root with REBOT_PRECISION_WINDOWS_TABLE gets
    precision 1 on every segment and the window's level inside each window."""
    meta = Path(root) / "meta"
    for name, tool in (
        ("episode_metadata.parquet", "the annotation pass (lerobot.annotation.rebot.build_root)"),
        ("mistakes.parquet", "the annotation pass (lerobot.annotation.rebot.build_root)"),
        (REBOT_SPEED_TABLE, "the speed pass that writes " + REBOT_SPEED_TABLE),
    ):
        if not (meta / name).exists():
            raise FileNotFoundError(
                f"metadata_enabled but {meta / name} is missing — run {tool} on this dataset."
            )
    import pandas as pd

    episode_rows = pd.read_parquet(meta / "episode_metadata.parquet").to_dict("records")
    if (meta / REBOT_QUALITY_SPANS_TABLE).exists():
        episode_rows = split_segments_by_quality_spans(
            episode_rows, pd.read_parquet(meta / REBOT_QUALITY_SPANS_TABLE)
        )
    mistake_rows = pd.read_parquet(meta / "mistakes.parquet").to_dict("records")
    speed_rows = pd.read_parquet(meta / REBOT_SPEED_TABLE).to_dict("records")
    precision_rows, contact_rows = (
        pd.read_parquet(meta / name).to_dict("records") if (meta / name).exists() else None
        for name in (REBOT_PRECISION_TABLE, REBOT_CONTACT_TABLE)
    )
    if (meta / REBOT_PRECISION_WINDOWS_TABLE).exists():
        # Ascending level: materialize_metadata writes rows in order, so the higher level wins an overlap.
        windows = pd.read_parquet(meta / REBOT_PRECISION_WINDOWS_TABLE).sort_values("precision")
        precision_rows = [dict(row, precision=1) for row in episode_rows] + windows.to_dict("records")
    return episode_rows, mistake_rows, speed_rows, precision_rows, contact_rows


def split_segments_by_quality_spans(episode_rows: list[dict], spans) -> list[dict]:
    """Rubric v2 5.1 frame grade: 4 by default, 5 inside an exemplary stretch, the lowest
    critique grade (1-3) inside a critique stretch with its headroom (spans' from/to_index);
    critiques win over 5. Each segment row is split into pieces of constant grade; a piece
    keeps the segment's other fields, so subtask / segment_index lookups are unchanged."""
    import numpy as np

    out = []
    for row in episode_rows:
        a, b = int(row["from_index"]), int(row["to_index"])
        hits = spans[
            (spans.episode_index == row["episode_index"]) & (spans.from_index < b) & (spans.to_index > a)
        ]
        grade = np.full(b - a, 4)
        critique = np.full(b - a, 9)
        for s in hits.itertuples():
            lo, hi = max(int(s.from_index), a) - a, min(int(s.to_index), b) - a
            if s.quality == 5:
                grade[lo:hi] = 5
            else:
                critique[lo:hi] = np.minimum(critique[lo:hi], int(s.quality))
        grade = np.where(critique < 9, critique, grade)
        cuts = [0, *(np.flatnonzero(np.diff(grade)) + 1), b - a]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            out.append(dict(row, from_index=a + lo, to_index=a + hi, quality=int(grade[lo])))
    return out


def _idx_to_name(dataset, table_name: str, index_column: str, text_column: str) -> dict[int, str]:
    mapping: dict[int, str] = {}
    meta = getattr(dataset, "meta", None)
    table = getattr(meta, table_name, None) if meta is not None else None
    if not hasattr(table, "columns") or index_column not in table.columns:
        return mapping
    for idx, row in table.iterrows():
        name = idx if isinstance(idx, str) else row.get(text_column, str(idx))
        mapping[int(row[index_column])] = str(name)
    return mapping


def _idx_to_task_name(dataset) -> dict[int, str]:
    return _idx_to_name(dataset, "tasks", "task_index", "task")


def _idx_to_subtask_name(dataset) -> dict[int, str]:
    return _idx_to_name(dataset, "subtasks", "subtask_index", "subtask")


def _label_key(name: str) -> str:
    """Conservative matching only; raw LLM wording remains the stored vocabulary text."""
    return " ".join(name.strip().split()).casefold().rstrip(".")


def _remap_vocabulary(
    target_dataset,
    source_dataset,
    *,
    table_name: str,
    index_column: str,
    text_column: str,
    is_main_process: bool = False,
) -> dict[int, int]:
    target = _idx_to_name(target_dataset, table_name, index_column, text_column)
    source = _idx_to_name(source_dataset, table_name, index_column, text_column)
    if not source:
        return {}
    key_to_index = {_label_key(name): idx for idx, name in target.items()}
    next_index = max(target, default=-1) + 1
    remap: dict[int, int] = {}
    new_rows: list[tuple[str, int]] = []
    for old_index, name in source.items():
        key = _label_key(name)
        if key in key_to_index:
            remap[old_index] = key_to_index[key]
        else:
            remap[old_index] = next_index
            key_to_index[key] = next_index
            new_rows.append((name, next_index))
            next_index += 1
    if new_rows:
        import pandas as pd

        meta = target_dataset.meta
        table = getattr(meta, table_name, None)
        additions = pd.DataFrame(
            {index_column: [index for _, index in new_rows]},
            index=pd.Index([name for name, _ in new_rows], name=text_column),
        )
        setattr(meta, table_name, additions if table is None else pd.concat([table, additions]))
    if is_main_process:
        logging.info("[OfflineCollection] %s remap: %s", table_name, remap)
    return remap


def remap_tasks_for_dataset(target_dataset, source_dataset, is_main_process: bool = False) -> dict[int, int]:
    return _remap_vocabulary(
        target_dataset,
        source_dataset,
        table_name="tasks",
        index_column="task_index",
        text_column="task",
        is_main_process=is_main_process,
    )


def remap_subtasks_for_dataset(
    target_dataset, source_dataset, is_main_process: bool = False
) -> dict[int, int]:
    return _remap_vocabulary(
        target_dataset,
        source_dataset,
        table_name="subtasks",
        index_column="subtask_index",
        text_column="subtask",
        is_main_process=is_main_process,
    )


def _dataset_index_column(dataset, key: str) -> torch.Tensor | None:
    hf_dataset = dataset.hf_dataset
    if key not in hf_dataset.column_names:
        return None
    values = hf_dataset.data.column(key).to_numpy(zero_copy_only=False).copy()
    return torch.as_tensor(values, dtype=torch.long)


def _dataset_string_column(dataset, key: str) -> list[str | None] | None:
    """Read a per-row string column, tolerating the shape-[1] list encoding."""
    hf_dataset = dataset.hf_dataset
    if key not in hf_dataset.column_names:
        return None
    values = hf_dataset.data.column(key).to_pylist()
    flattened: list[str | None] = []
    for value in values:
        while isinstance(value, (list, tuple)):
            value = value[0] if value else None
        flattened.append(None if value is None else str(value))
    return flattened


def resolve_dataset_embodiment(dataset, override: str | None = None) -> str | None:
    """Dataset-level embodiment: explicit config override, else meta/info.json robot_type.

    Returns the canonical prompt name, or None when the robot is unknown to
    ``lerobot.datasets.embodiment`` — in which case the prompt's embodiment clause is
    omitted rather than guessed.
    """
    if override:
        name = canonical_embodiment(override)
        if name is None:
            raise ValueError(
                f"Dataset source embodiment {override!r} is not a known robot. "
                "Add it to EMBODIMENT_NAMES/EMBODIMENT_ALIASES in lerobot/datasets/embodiment.py."
            )
        return name
    return canonical_embodiment(getattr(getattr(dataset, "meta", None), "robot_type", None))


def _embodiment_indices_for_dataset(
    dataset, num_frames: int, override: str | None = None, is_main_process: bool = False
) -> tuple[torch.Tensor, str]:
    """Per-row embodiment vocabulary indices, most specific source first.

    Order: an already-canonical ``embodiment_index`` column, then a per-row
    ``source.robot_type`` string column (what the packed corpus components carry),
    then the dataset-level constant. A source that mixes embodiments — several
    corpus components merged into one root — is only handled correctly by the first
    two; the constant is right only while one root means one robot.
    """
    indices = _dataset_index_column(dataset, "embodiment_index")
    if indices is not None:
        return indices, "embodiment_index column"

    raw_rows = _dataset_string_column(dataset, "source.robot_type")
    if raw_rows is not None and len(raw_rows) == num_frames:
        # Datasets repeat one robot for thousands of rows; resolve each spelling once.
        cache: dict[str | None, int] = {}
        resolved = []
        for raw in raw_rows:
            if raw not in cache:
                cache[raw] = embodiment_index(raw)
            resolved.append(cache[raw])
        unknown = sorted({raw for raw in cache if cache[raw] == UNKNOWN_EMBODIMENT_INDEX and raw})
        if unknown and is_main_process:
            logging.warning(
                "[OfflineCollection] %s has unknown robot_type values %s; "
                "their embodiment clause will be omitted.",
                dataset.root,
                unknown,
            )
        return torch.tensor(resolved, dtype=torch.long), "source.robot_type column"

    name = resolve_dataset_embodiment(dataset, override)
    index = UNKNOWN_EMBODIMENT_INDEX if name is None else embodiment_index(name)
    source = "config override" if override else "meta/info.json robot_type"
    return torch.full((num_frames,), index, dtype=torch.long), source


def _subtask_indices_from_windows(dataset, num_frames: int) -> torch.Tensor | None:
    """Materialize reviewed subtask windows when no frame-level column exists.

    ``meta/subtask_windows.json`` stores global ``[from_index, to_index)`` frame
    ranges with subtask text. The text is resolved through
    ``meta/subtasks.parquet`` so the result uses the dataset-local vocabulary;
    collection remapping happens later in :func:`materialize_dataset_labels`.
    """
    root = getattr(dataset, "root", None)
    if root is None:
        return None
    path = Path(root) / "meta" / "subtask_windows.json"
    if not path.exists():
        return None

    with path.open() as f:
        payload = json.load(f)
    episodes = payload.get("episodes") if isinstance(payload, dict) else None
    if not isinstance(episodes, dict):
        raise ValueError(f"{path} must contain an 'episodes' object.")

    index_to_name = _idx_to_subtask_name(dataset)
    if not index_to_name:
        raise ValueError(f"{path} exists but {Path(root) / 'meta' / 'subtasks.parquet'} is missing or empty.")
    name_to_index: dict[str, int] = {}
    for index, name in index_to_name.items():
        key = _label_key(name)
        existing = name_to_index.get(key)
        if existing is not None and existing != index:
            raise ValueError(
                f"Duplicate normalized subtask label {name!r} in {Path(root) / 'meta' / 'subtasks.parquet'}."
            )
        name_to_index[key] = index

    result = torch.full((num_frames,), -1, dtype=torch.long)
    assigned = torch.zeros(num_frames, dtype=torch.bool)
    episode_indices = _dataset_index_column(dataset, "episode_index")
    for raw_episode_index, windows in episodes.items():
        try:
            episode_index = int(raw_episode_index)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} has a non-integer episode key {raw_episode_index!r}.") from exc
        if not isinstance(windows, list):
            raise ValueError(f"{path} episode {episode_index} must contain a list of windows.")
        for window_index, window in enumerate(windows):
            if not isinstance(window, dict):
                raise ValueError(f"{path} episode {episode_index} window {window_index} must be an object.")
            try:
                start = int(window["from_index"])
                stop = int(window["to_index"])
                subtask = str(window["subtask"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} must define "
                    "integer from_index/to_index and a subtask."
                ) from exc
            if not (0 <= start < stop <= num_frames):
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} has invalid "
                    f"frame range [{start}, {stop}) for a {num_frames}-frame dataset."
                )
            if assigned[start:stop].any():
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} overlaps an earlier "
                    f"window in frame range [{start}, {stop})."
                )
            if episode_indices is not None and not torch.all(episode_indices[start:stop] == episode_index):
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} range [{start}, {stop}) "
                    "contains frames from another episode."
                )
            subtask_index = name_to_index.get(_label_key(subtask))
            if subtask_index is None:
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} uses unknown "
                    f"subtask {subtask!r}; add it to meta/subtasks.parquet."
                )
            result[start:stop] = subtask_index
            assigned[start:stop] = True
    return result


# Verbs whose window the critic folds into its predecessor instead of treating it
# as a subtask of its own. Labels are NOT rewritten: subtask_index -- the policy's
# language conditioning -- still sees `release ...` as its own window. Only the
# critic's terminal placement changes. See "Subtask critic: release folds into
# move" in src/lerobot/rl/RL_NOTES.md for the rationale and the measurements.
CRITIC_CONTINUATION_VERBS = ("release",)


def _is_critic_continuation(subtask: str) -> bool:
    """True when this window continues its predecessor for critic-terminal purposes."""
    return subtask.strip().lower().startswith(CRITIC_CONTINUATION_VERBS)


def _subtask_terminals_from_windows(dataset, num_frames: int) -> torch.Tensor | None:
    """Materialize one terminal marker at every reviewed subtask boundary.

    The frame-level label alone cannot recover adjacent windows with the same
    text. Read the reviewed windows directly so the critic retains every
    semantic boundary.

    One boundary is deliberately dropped: a `release ...` window is the completion
    of the `move ...` that precedes it, not a horizon of its own (median 65-100
    frames against 210-425 for move/grasp, so nearly half of it sits inside the
    30-frame terminal window and reads V=0). The pair is folded into a single
    move-through-release segment whose terminal lands where the object is actually
    let go. Only an immediately adjacent window folds -- a gap means the two are
    not one continuous behaviour.
    """
    root = getattr(dataset, "root", None)
    if root is None:
        return None
    path = Path(root) / "meta" / "subtask_windows.json"
    if not path.exists():
        return None

    with path.open() as f:
        payload = json.load(f)
    episodes = payload.get("episodes") if isinstance(payload, dict) else None
    if not isinstance(episodes, dict):
        raise ValueError(f"{path} must contain an 'episodes' object.")

    terminals = torch.zeros(num_frames, dtype=torch.bool)
    episode_indices = _dataset_index_column(dataset, "episode_index")
    for raw_episode_index, windows in episodes.items():
        try:
            episode_index = int(raw_episode_index)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} has a non-integer episode key {raw_episode_index!r}.") from exc
        if not isinstance(windows, list):
            raise ValueError(f"{path} episode {episode_index} must contain a list of windows.")
        parsed: list[tuple[int, int, str]] = []
        for window_index, window in enumerate(windows):
            if not isinstance(window, dict):
                raise ValueError(f"{path} episode {episode_index} window {window_index} must be an object.")
            try:
                start = int(window["from_index"])
                stop = int(window["to_index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} must define integer from_index/to_index."
                ) from exc
            if not (0 <= start < stop <= num_frames):
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} has invalid "
                    f"frame range [{start}, {stop}) for a {num_frames}-frame dataset."
                )
            if episode_indices is not None and not torch.all(episode_indices[start:stop] == episode_index):
                raise ValueError(
                    f"{path} episode {episode_index} window {window_index} range [{start}, {stop}) "
                    "contains frames from another episode."
                )
            parsed.append((start, stop, str(window.get("subtask", ""))))

        parsed.sort(key=lambda item: item[0])
        for position, (_start, stop, _subtask) in enumerate(parsed):
            following = parsed[position + 1] if position + 1 < len(parsed) else None
            if following is not None and following[0] == stop and _is_critic_continuation(following[2]):
                continue
            terminals[stop - 1] = True
    return terminals


def _remap_indices(values: torch.Tensor, remap: dict[int, int]) -> torch.Tensor:
    result = torch.full_like(values, -1)
    for old_index, new_index in remap.items():
        result[values == old_index] = new_index
    return result


def _install_buffer_column(
    buffer: ReplayBuffer, key: str, values: torch.Tensor, fill_value: float = -1
) -> None:
    """Install a dataset-order label tensor in the replay buffer's physical slot order."""
    target = torch.full(
        (buffer.capacity, *values.shape[1:]),
        fill_value,
        dtype=values.dtype,
        device=buffer.storage_device,
    )
    start = max(0, len(values) - buffer.capacity)
    source = values[start:].to(buffer.storage_device)
    slots = torch.arange(start, len(values), device=buffer.storage_device) % buffer.capacity
    target[slots] = source
    buffer.complementary_info[key] = target
    if key not in buffer.complementary_info_keys:
        buffer.complementary_info_keys.append(key)
    buffer.has_complementary_info = True


def _gripper_torque_level_column(dataset, gripper_torque) -> torch.Tensor | None:
    """Per-frame prompt level of the gripper torque, smoothed within each episode.

    None when the root has no effort column (recorded before 2026-11-13).
    """
    hf_dataset = dataset.hf_dataset
    if OBS_EFFORT not in hf_dataset.column_names:
        return None
    gripper = dataset.meta.features[OBS_EFFORT]["names"].index(GRIPPER_TORQUE_KEY)
    effort = np.stack(hf_dataset.data.column(OBS_EFFORT).to_numpy(zero_copy_only=False))
    torque = effort[:, gripper].astype(np.float64)
    episodes = _dataset_index_column(dataset, "episode_index").numpy()
    starts = np.flatnonzero(np.diff(episodes, prepend=episodes[0] - 1))
    smoothed = np.concatenate([smooth_gripper_torque(part) for part in np.split(torque, starts[1:])])
    return torch.as_tensor(
        gripper_torque_levels(smoothed, gripper_torque.levels, gripper_torque.low, gripper_torque.high)
    )


def _velocity_column(dataset) -> torch.Tensor | None:
    """Per-frame motor velocities [frames, joints] in deg/s, smoothed within each episode.

    None when the root has no velocity column (recorded before 2026-11-13).
    """
    hf_dataset = dataset.hf_dataset
    if OBS_VELOCITY not in hf_dataset.column_names:
        return None
    raw = np.stack(hf_dataset.data.column(OBS_VELOCITY).to_numpy(zero_copy_only=False)).astype(np.float64)
    episodes = _dataset_index_column(dataset, "episode_index").numpy()
    starts = np.flatnonzero(np.diff(episodes, prepend=episodes[0] - 1))
    smoothed = np.concatenate([smooth_velocity(part) for part in np.split(raw, starts[1:])])
    return torch.as_tensor(smoothed, dtype=torch.float32)


def materialize_dataset_labels(
    buffer: ReplayBuffer,
    dataset,
    vocabulary_dataset,
    source_index: int,
    is_main_process: bool = False,
    require_depth_gripper_event_labels: bool = False,
    embodiment: str | None = None,
    gripper_torque=None,
    velocity: bool = False,
    tip_target: bool = False,
) -> None:
    """Overlay current labels on heavy cache data without decoding video."""
    buffer.vocabulary_dataset = vocabulary_dataset
    task_indices = _dataset_index_column(dataset, "task_index")
    if task_indices is None:
        raise ValueError(f"Offline dataset {dataset.root} has no task_index column.")
    task_remap = remap_tasks_for_dataset(vocabulary_dataset, dataset, is_main_process)
    _install_buffer_column(buffer, "task_index", _remap_indices(task_indices, task_remap))
    subtask_indices = _dataset_index_column(dataset, "subtask_index")
    if subtask_indices is None:
        subtask_indices = _subtask_indices_from_windows(dataset, len(task_indices))
        if subtask_indices is not None and is_main_process:
            logging.info(
                "[OfflineCollection] Materialized subtask_index from %s",
                Path(dataset.root) / "meta" / "subtask_windows.json",
            )
    if subtask_indices is not None:
        subtask_remap = remap_subtasks_for_dataset(vocabulary_dataset, dataset, is_main_process)
        _install_buffer_column(buffer, "subtask_index", _remap_indices(subtask_indices, subtask_remap))
        subtask_terminals = _subtask_terminals_from_windows(dataset, len(task_indices))
        if subtask_terminals is None:
            # Datasets carrying only a frame-level label get a conservative
            # boundary at label changes. Reviewed windows are preferred because
            # adjacent identical labels are otherwise indistinguishable.
            subtask_terminals = torch.zeros_like(subtask_indices, dtype=torch.bool)
            if len(subtask_indices) > 1:
                subtask_terminals[:-1] = subtask_indices[:-1] != subtask_indices[1:]
            subtask_terminals[-1] = True
        _install_buffer_column(buffer, "critic_subtask_terminal", subtask_terminals, fill_value=False)
    _install_buffer_column(
        buffer,
        "source_index",
        torch.full_like(task_indices, int(source_index)),
        fill_value=-1,
    )
    embodiment_indices, embodiment_origin = _embodiment_indices_for_dataset(
        dataset, len(task_indices), embodiment, is_main_process
    )
    _install_buffer_column(
        buffer, "embodiment_index", embodiment_indices, fill_value=UNKNOWN_EMBODIMENT_INDEX
    )
    if is_main_process:
        present = sorted({int(index) for index in embodiment_indices.unique().tolist()})
        logging.info(
            "[OfflineCollection] %s embodiment indices %s from %s",
            Path(dataset.root).name,
            present,
            embodiment_origin,
        )
    if gripper_torque is not None and gripper_torque.levels > 0:
        levels = _gripper_torque_level_column(dataset, gripper_torque)
        if levels is not None:
            _install_buffer_column(buffer, GRIPPER_TORQUE_LEVEL_KEY, levels, fill_value=0)
    if velocity:
        smoothed = _velocity_column(dataset)
        if smoothed is not None:
            _install_buffer_column(buffer, VELOCITY_KEY, smoothed, fill_value=float("nan"))
    if tip_target:
        # Every source carries the column; a root without targets carries NaN rows.
        rows = tip_target_rows(dataset.root)
        if rows is None:
            rows = np.full((len(task_indices), 6), np.nan, dtype=np.float32)
        _install_buffer_column(buffer, TIP_TARGET_KEY, torch.as_tensor(rows), fill_value=float("nan"))
    if require_depth_gripper_event_labels:
        from lerobot.rl.data_sources.prepared_rebot import prepared_rebot_contract
        from lerobot.utils.depth_gripper_events import DEPTH_GRIPPER_EVENT_TARGET_KEYS

        contract = prepared_rebot_contract(dataset.root)
        if contract is not None and contract['depth_key'] is None:
            targets = {key: torch.zeros(len(task_indices)) for key in DEPTH_GRIPPER_EVENT_TARGET_KEYS}
        else:
            targets = load_depth_gripper_event_targets(dataset)
        for key, values in targets.items():
            _install_buffer_column(buffer, key, values, fill_value=0)
        if is_main_process:
            logging.info(
                "[OfflineCollection] Materialized depth gripper-event labels from %s",
                Path(dataset.root) / "meta" / "depth_gripper_event_labels.parquet",
            )


def resolve_task_strings(raw_batch: dict, dataset, fallback_task: str, batch_size: int) -> list[str]:
    """Hydrate collection-global task indices into per-sample prompt strings."""
    complementary = raw_batch.get("complementary_info") or {}
    indices = complementary.get("task_index")
    mapping = _idx_to_task_name(dataset)
    if indices is None or not mapping:
        return [fallback_task] * batch_size
    flat = torch.as_tensor(indices).detach().cpu().reshape(-1).long().tolist()
    if len(flat) != batch_size:
        raise ValueError(f"Expected {batch_size} task indices, got {len(flat)}.")
    return [mapping.get(index, fallback_task) if index >= 0 else fallback_task for index in flat]


def load_additional_offline_buffers(
    cfg,
    main_dataset,
    device,
    storage_device,
    is_main_process: bool = True,
    history_offsets: dict[str, list[int]] | None = None,
    memory_cfg=None,
) -> list[ReplayBuffer]:
    """Load collection peers as independent cached buffers with fresh label overlays."""
    sources = get_offline_dataset_sources(cfg)[1:]
    if not sources:
        return []
    state_keys = buffer_state_keys(cfg)
    cache_dir = getattr(cfg, "buffer_cache_dir", None)
    cache_policy = getattr(cfg, "cache_policy", "fallback")
    image_storage_dtype = getattr(cfg.policy, "image_storage_dtype", "bfloat16")
    image_storage_size = getattr(cfg.policy, "image_storage_size", None)
    policy_image_stride = getattr(cfg.policy, "image_stride", 1)
    reward_normalization_constant = float(getattr(cfg.policy, "reward_normalization_constant", 1.0))
    terminal_failure_reward = float(getattr(cfg.policy, "terminal_failure_reward", -1.0))
    buffers: list[ReplayBuffer] = []
    for source_index, source in enumerate(sources, start=1):
        if is_main_process:
            logging.info(
                "[OfflineCollection] Loading %s from %s (weight=%s)",
                source.name,
                source.root,
                source.weight,
            )
        dataset = load_offline_dataset(cfg, source)
        state_keys = buffer_state_keys(cfg, dataset)
        image_stride = source.image_stride if source.image_stride is not None else policy_image_stride
        cached = None
        if cache_dir is not None:
            cached = ReplayBuffer.find_cache(
                dataset,
                cache_dir,
                state_keys=state_keys,
                image_storage_dtype=image_storage_dtype,
                image_storage_size=image_storage_size,
                image_stride=image_stride,
            )
        if cached is None and cache_policy == "require":
            raise FileNotFoundError(
                f"No matching replay cache for source {source.name!r} ({source.root}) under "
                f"{cache_dir!r}. Build it with lerobot_memmap_buffer_cache.py using the "
                "same image storage dtype, size, and stride."
            )
        if cached is not None:
            if is_main_process:
                logging.info("[OfflineCollection] Found memmap cache at %s", cached)
            buffer = ReplayBuffer.from_cache(
                cache_dir=cached,
                device=device,
                use_drq=False,
                reward_normalization_constant=reward_normalization_constant,
                terminal_failure_reward=terminal_failure_reward,
                history_offsets=history_offsets,
            )
        else:
            if is_main_process:
                logging.info(
                    "[OfflineCollection] No cache for %s; falling back to video decode",
                    source.name,
                )
            buffer = ReplayBuffer.from_lerobot_dataset(
                dataset,
                device=device,
                state_keys=state_keys,
                storage_device=storage_device,
                optimize_memory=True,
                reward_normalization_constant=reward_normalization_constant,
                terminal_failure_reward=terminal_failure_reward,
                image_storage_dtype=image_storage_dtype,
                image_storage_size=image_storage_size,
                image_stride=image_stride,
                history_offsets=history_offsets,
            )
        materialize_dataset_labels(
            buffer,
            dataset,
            main_dataset,
            source_index,
            is_main_process,
            require_depth_gripper_event_labels=bool(
                getattr(getattr(cfg.policy, "depth_gripper_event_loss", None), "enabled", False)
            ),
            embodiment=source.embodiment,
            gripper_torque=getattr(cfg.policy, "gripper_torque", None),
            velocity=getattr(cfg.policy, "velocity", False),
            tip_target=getattr(cfg.policy, "tip_target", False),
        )
        buffer.dataset = dataset
        buffer.offline_source = source
        if memory_cfg is not None and memory_cfg.metadata_enabled:
            buffer.materialize_metadata(*load_metadata_rows(dataset.root))
        buffers.append(buffer)
        if is_main_process:
            logging.info("[OfflineCollection] Loaded %s: %d transitions", source.name, buffer.size)
    return buffers


def _weighted_batch_sizes(batch_size: int, weights: list[float]) -> list[int]:
    if not weights or any(weight <= 0 for weight in weights):
        raise ValueError(f"Offline dataset weights must all be positive, got {weights}.")
    if batch_size < len(weights):
        raise ValueError(
            f"batch_size={batch_size} must be at least the number of dataset sources={len(weights)}."
        )
    remaining = batch_size - len(weights)
    total = sum(weights)
    quotas = [remaining * weight / total for weight in weights]
    extras = [int(quota) for quota in quotas]
    leftover = remaining - sum(extras)
    order = sorted(range(len(weights)), key=lambda i: quotas[i] - extras[i], reverse=True)
    for i in order[:leftover]:
        extras[i] += 1
    return [1 + extra for extra in extras]


def make_combined_offline_iterator(
    buffers: list[ReplayBuffer],
    batch_size: int,
    async_prefetch: bool = True,
    queue_size: int = 2,
    action_chunk_size: int = 50,
    weights: list[float] | None = None,
):
    """Yield fixed-size batches drawn from independent buffers by source weight."""
    if not buffers:
        raise ValueError("make_combined_offline_iterator needs at least one buffer.")
    if weights is None:
        weights = [1.0] * len(buffers)
    if len(weights) != len(buffers):
        raise ValueError(f"Expected {len(buffers)} weights, got {len(weights)}.")
    per_buffer = _weighted_batch_sizes(batch_size, weights)
    logging.info("[OfflineCollection] Batch allocation: %s (weights=%s)", per_buffer, weights)
    iterators = [
        buffer.get_iterator(
            batch_size=per_buffer[i],
            async_prefetch=async_prefetch,
            queue_size=queue_size,
            action_chunk_size=action_chunk_size,
        )
        for i, buffer in enumerate(buffers)
    ]
    while True:
        batch = next(iterators[0])
        for iterator in iterators[1:]:
            batch = concatenate_variable_dim_batch_transitions(batch, next(iterator))
        yield batch
