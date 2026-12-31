"""
Generic, policy-agnostic helpers for probe scripts.

Covers dataset frame reading, episode sampling, PCA/UMAP fitting, and matplotlib
/ Plotly style helpers used across probes. Anything that depends on a specific
policy lives in the per-policy adapter (``probes.adapters.<policy>``).
"""

from __future__ import annotations

import contextlib
import logging
import os
import textwrap
import warnings
from collections import Counter
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.action_metrics import (
    TRAJECTORY_ERROR_KEYS,
    TRAJECTORY_RELATIVE_KEYS,
    trajectory_error_components,
)
from lerobot.utils.depth_gripper_events import (
    DEPTH_GRIPPER_EVENT_TARGET_KEYS,
    load_depth_gripper_event_targets,
)
from lerobot.utils.gripper_torque import GRIPPER_TORQUE_LEVEL_KEY
from lerobot.utils.motor_velocity import VELOCITY_KEY
from lerobot.utils.tip_target import TIP_TARGET_KEY, tip_target_rows


# ──────────────────────────────────────────────────────────────────────────────
# Style constants
# ──────────────────────────────────────────────────────────────────────────────

EP_COLORS = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#469990", "#dcbeff",
    "#9a6324", "#800000", "#aaffc3", "#808000", "#000075",
    "#a9a9a9", "#ffd8b1", "#fabed4", "#fffac8", "#e0e0e0",
]

SEQ_CMAPS = ["Reds",   "Blues",   "Greens",  "Oranges", "Purples",
             "copper", "cool",    "spring",  "winter",  "autumn"]

DS_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
             "#42d4f4", "#f032e6", "#bfef45", "#469990"]


# The target embodiment: rebot B601, 7-DOF. Anything else falls back to indices.
REBOT_JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper",
]


def joint_names_for_dim(action_dim: int) -> list[str]:
    if action_dim == len(REBOT_JOINT_NAMES):
        return REBOT_JOINT_NAMES
    return [f"joint_{i}" for i in range(action_dim)]


def as_image(tensor) -> "np.ndarray":
    """A camera observation as an ``imshow``-able HWC uint8 array."""
    image = tensor.detach().float().cpu().squeeze()
    if image.ndim == 3 and image.shape[0] in (1, 3):
        image = image.permute(1, 2, 0)
    array = image.numpy()
    if array.max() <= 1.0:
        array = (array * 255).clip(0, 255).astype(np.uint8)
    return array


# ──────────────────────────────────────────────────────────────────────────────
# Filesystem
# ──────────────────────────────────────────────────────────────────────────────

def makedirs(*paths: str) -> None:
    """Create each path (and parents) if missing."""
    for p in paths:
        os.makedirs(p, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Deployment regime
# ──────────────────────────────────────────────────────────────────────────────

# The metadata clause a rollout asks for: the best behaviour the steering offers.
# Active dropout is zero; `metadata_steering` intentionally varies this deployment input.
DEPLOYMENT_METADATA = {"quality": 5, "mistake": False, "speed": 5}

# Rows a flux3 frame carries next to VELOCITY_KEY (`probe_complementary.*`): the motor torques of
# the state window, the commands before the frame, and the frame's motion-level index.
MOTOR_TORQUE_KEY = "motor_torque"
COMMAND_HISTORY_KEY = "command_history"
MOTION_INDEX_KEY = "motion_index"

_PACK_DROPOUT_FIELDS = (
    "subtask_dropout",
    "metadata_dropout",
    "history_dropout",
    "rgb_dropout",
)


@contextlib.contextmanager
def suppress_pack_dropout(preprocessor):
    """Zero the pack step's training-time dropouts for the duration of a probe forward.

    The MolmoAct2 pack step fires subtask/metadata/history/RGB dropout
    whenever the transition carries an ACTION (`build_action_labels`,
    processor_molmoact2.py), which every attention/Jacobian capture does because it
    drives the flow loss. If configured above zero, each probe frame can
    independently lose the wrist camera or the whole short-term block from an
    unseeded `random.random()` draw — the overlay videos flicker and the episode-wide
    p98 vmax they are normalized against is computed over a mixture.

    None of these dropouts zeroes a tensor; each builds a mask (history_on, the
    camera's <im_patch> attention span) or drops a prompt clause. Holding the
    *probability* at zero is therefore the right lever: `random.random() < 0.0` is
    never true, so the mask is never constructed. It also leaves the config
    (`pointmap_config.rgb_dropout_prob` etc.) authoritative and untouched. The
    model-side modality dropout in DepthPointmapEncoder is gated on `self.training`
    instead, so `policy.eval()` already covers it.

    THREADING: this mutates the shared pack step in place — probes are handed the
    same preprocessor instance the training loop packs with. That is safe only
    because validation runs synchronously in the training thread (async_prefetch
    backgrounds `ReplayBuffer.sample`, never the pack step), the same contract the
    trainer's own `step.prompt_mode` swap relies on. Do not open this context from a
    thread that can run alongside training batch packing.
    """
    saved: list[tuple[Any, str, float]] = []
    for step in getattr(preprocessor, "steps", []) or []:
        for name in _PACK_DROPOUT_FIELDS:
            value = getattr(step, name, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value:
                saved.append((step, name, value))
                setattr(step, name, 0.0)
    try:
        yield
    finally:
        for step, name, value in saved:
            setattr(step, name, value)


def probe_image_stride(cfg) -> int:
    """Frames between stored image/depth rows (`policy.image_stride`), floored at 1."""
    return max(int(getattr(cfg.policy, "image_stride", 1) or 1), 1)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset loading
# ──────────────────────────────────────────────────────────────────────────────

def load_probe_dataset(cfg) -> LeRobotDataset:
    """Load the dataset a standalone probe CLI should run on.

    ``make_dataset`` resolves ``cfg.dataset.repo_id`` + ``cfg.dataset.root``, but an
    offline-RL config declares its data under ``dataset.sources`` and leaves ``root``
    unset — so the plain call goes looking on the Hub for a repo_id that only names the
    collection. Fall back to the normalization source's root (the same one rl_offline
    trains against and hands the probes as their reference dataset).
    """
    from lerobot.datasets.factory import make_dataset

    if cfg.dataset.root is None:
        from lerobot.rl.offline_dataset_utils import get_offline_dataset_sources

        sources = get_offline_dataset_sources(cfg)
        if sources and sources[0].root is not None:
            cfg.dataset.root = sources[0].root
            logging.info(f"[probe] dataset.root unset; using sources[0]: {cfg.dataset.root}")

    if cfg.policy.type == "flux3_rl":
        # make_dataset would return the policy's 45-frame window per index; the probes read single frames
        return load_extra_dataset(cfg.dataset.repo_id, cfg.dataset.root)
    dataset = make_dataset(cfg)
    dataset.delta_timestamps = None
    dataset.delta_indices = None
    return dataset


# ──────────────────────────────────────────────────────────────────────────────
# Dataset frame reading (no policy involvement)
# ──────────────────────────────────────────────────────────────────────────────

def build_episode_index(dataset) -> dict[int, list[int]]:
    """Map episode_index → sorted list of global frame indices."""
    ep_to_indices: dict[int, list[int]] = {}
    hf = dataset.hf_dataset
    if hasattr(hf, "select_columns"):
        # Read one column in bulk instead of materializing every rich frame row.
        # This respects HF row selections and avoids decoding any observations.
        episode_ids = hf.select_columns(["episode_index"]).with_format(None)[:]["episode_index"]
    else:
        episode_ids = [hf[i]["episode_index"].item() for i in range(len(dataset))]
    for global_idx, ep_idx in enumerate(episode_ids):
        ep_to_indices.setdefault(int(ep_idx), []).append(global_idx)
    for ep_idx in ep_to_indices:
        ep_to_indices[ep_idx].sort()
    return ep_to_indices


def load_extra_dataset(repo_id: str, root: str) -> LeRobotDataset:
    """Load an additional LeRobot dataset from a local *root* directory."""
    ds = LeRobotDataset(repo_id=repo_id, root=root)
    ds.delta_timestamps = None
    ds.delta_indices = None
    return ds


def dataset_display_name(dataset, fallback_root: str | os.PathLike | None = None) -> str:
    """Return a stable short name for a dataset object or fallback root."""
    root = getattr(dataset, "root", None) or fallback_root
    if root is None:
        return "dataset"
    return os.path.basename(os.path.normpath(os.fspath(root)))


_SUBTASK_INDEX_CACHE: dict[str, "torch.Tensor | None"] = {}


def _dataset_subtask_indices(dataset):
    """Per-frame subtask indices for a dataset, or ``None``, cached by root.

    These datasets carry no frame-level ``subtask_index`` column: the reviewed
    labels live in ``meta/subtask_windows.json`` and the offline collection
    materializes them at load time (`offline_dataset_utils._subtask_indices_from_windows`).
    Probes read the dataset directly, so without this every probe prompt silently
    loses its subtask clause — which is most of what the clause-level diagnostics
    are trying to measure.
    """
    key = str(getattr(dataset, "root", id(dataset)))
    if key not in _SUBTASK_INDEX_CACHE:
        from lerobot.rl.offline_dataset_utils import _subtask_indices_from_windows

        try:
            _SUBTASK_INDEX_CACHE[key] = _subtask_indices_from_windows(dataset, len(dataset))
        except (ValueError, KeyError, OSError) as exc:
            logging.warning(f"[probe] could not read meta/subtask_windows.json for {key}: {exc}")
            _SUBTASK_INDEX_CACHE[key] = None
    return _SUBTASK_INDEX_CACHE[key]


def get_subtask_idx(dataset, global_idx: int) -> int:
    """Read the subtask index for a dataset frame; returns -1 if unavailable."""
    frame_row = dataset.hf_dataset[global_idx]
    for key in ("subtask_index", "complementary_info.subtask_index"):
        if key in frame_row:
            val = frame_row[key]
            return val.item() if isinstance(val, torch.Tensor) else int(val)

    indices = _dataset_subtask_indices(dataset)
    if indices is not None and 0 <= global_idx < len(indices):
        return int(indices[global_idx])
    return -1


def get_subtask_str(dataset, subtask_idx: int) -> str:
    """Look up a subtask description string by index; returns "" if unavailable."""
    if subtask_idx < 0:
        return ""
    meta = getattr(dataset, "meta", None)
    subtasks_df = getattr(meta, "subtasks", None) if meta is not None else None
    if subtasks_df is None:
        return ""
    try:
        if hasattr(subtasks_df, "columns") and "subtask_index" in subtasks_df.columns:
            rows = subtasks_df[subtasks_df["subtask_index"] == subtask_idx]
            if not rows.empty:
                return str(rows.iloc[0].name)
        if subtask_idx in subtasks_df.index:
            return str(subtasks_df.loc[subtask_idx, "subtask"])
    except Exception:
        return ""
    return ""


def subtask_group(subtask: str) -> str:
    """Collapse an object-specific subtask to its verb.

    "release the red shirt in the bin" → "release", so the by-subtask plots show a
    handful of phases instead of one colour per object.
    """
    return subtask.split()[0] if subtask else "?"


def frame_metadata_lookup(dataset) -> dict[int, dict]:
    """global frame index → ``{"quality": int, "mistake": bool, "speed": int}``, plus
    ``"precision": int`` and ``"contact": int`` (CONTACT_VOCAB code) where a row covers
    the frame.

    Same spans training uses (`ReplayBuffer.materialize_metadata`): quality, precision
    and contact broadcast over their rows, speed over its frame-level run, mistake over
    its 4 s window. Returns ``{}`` when the dataset has not been through the annotation and
    speed passes (`lerobot/annotation`).
    """
    from lerobot.rl.offline_dataset_utils import load_metadata_rows

    try:
        episode_rows, mistake_rows, speed_rows, precision_rows, contact_rows = load_metadata_rows(
            dataset.root
        )
    except FileNotFoundError:
        return {}

    size = len(dataset)
    mistakes: set[int] = set()
    for row in mistake_rows:
        if row["mistake"]:
            mistakes.update(range(int(row["from_index"]), min(int(row["to_index"]), size)))
    speeds: dict[int, int] = {}
    for row in speed_rows:
        for idx in range(int(row["from_index"]), min(int(row["to_index"]), size)):
            speeds[idx] = int(row["speed"])
    optional: dict[str, dict[int, int]] = {"precision": {}, "contact": {}}
    for key, rows in (("precision", precision_rows), ("contact", contact_rows)):
        for row in rows or ():
            for idx in range(int(row["from_index"]), min(int(row["to_index"]), size)):
                optional[key][idx] = int(row[key])

    lookup: dict[int, dict] = {}
    for row in episode_rows:
        for idx in range(int(row["from_index"]), min(int(row["to_index"]), size)):
            lookup[idx] = {"quality": int(row["quality"]), "mistake": idx in mistakes, "speed": speeds[idx]}
            for key, values in optional.items():
                if idx in values:
                    lookup[idx][key] = values[idx]
    return lookup


def get_frame_data(dataset, global_idx: int, chunk_size: int):
    """
    Pull a single frame + its GT action chunk from a LeRobot dataset.

    Returns:
        obs:         dict[str, Tensor] with batch dim 1, keys starting with "observation."
        gt_actions:  Tensor [chunk_size, action_dim] — raw (unnormalised), pad with last action
        state:       Tensor [state_dim] or None — current joint state if available
        gt_subtask:  str — subtask description from metadata ("" if absent)
        task_str:    str — high-level task
        episode_idx: int
        frame_idx:   int
    """
    frame = dataset[global_idx]
    episode_idx = frame["episode_index"].item()
    frame_idx = frame["frame_index"].item()
    task_str = frame.get("task", "")

    gt_actions = []
    for offset in range(chunk_size):
        candidate_idx = global_idx + offset
        if candidate_idx >= len(dataset):
            break
        f_item = dataset.hf_dataset[candidate_idx]
        if f_item["episode_index"].item() != episode_idx:
            break
        is_pad = f_item.get("action_is_pad", False)
        if isinstance(is_pad, torch.Tensor):
            is_pad = is_pad.item()
        if is_pad:
            break
        gt_actions.append(f_item["action"].detach().clone())

    if not gt_actions:
        gt_actions = [torch.zeros_like(frame["action"])]
    while len(gt_actions) < chunk_size:
        gt_actions.append(gt_actions[-1].clone())
    gt_actions = torch.stack(gt_actions[:chunk_size])

    obs = {
        k: v.unsqueeze(0)
        for k, v in frame.items()
        if k.startswith("observation.") and isinstance(v, torch.Tensor)
    }

    state = None
    if "observation.state" in frame:
        state = frame["observation.state"].float()

    subtask_idx = get_subtask_idx(dataset, global_idx)
    gt_subtask = get_subtask_str(dataset, subtask_idx)

    return obs, gt_actions, state, gt_subtask, task_str, episode_idx, frame_idx


def get_action_chunk_lowdim(dataset, global_idx: int, chunk_size: int):
    """GT action chunk + state for one frame, without decoding video.

    `get_frame_data` opens `dataset[global_idx]`, which decodes every camera for a
    frame whose images are then discarded — ten thousand frames' worth when the
    action probe fits its reference manifold. Actions, state and episode columns all
    live in the parquet, so a reference pass never needs the video decoder.

    Chunks stop at the episode boundary and repeat the last action to length, matching
    `get_frame_data`.

    Returns ``(gt_actions [chunk_size, action_dim] raw, state [state_dim] or None,
    episode_idx, frame_idx)``.
    """
    row = dataset.hf_dataset[global_idx]
    episode_idx = int(row["episode_index"].item())
    frame_idx = int(row["frame_index"].item())

    actions = []
    for offset in range(chunk_size):
        candidate_idx = global_idx + offset
        if candidate_idx >= len(dataset):
            break
        item = dataset.hf_dataset[candidate_idx]
        if int(item["episode_index"].item()) != episode_idx:
            break
        actions.append(item["action"].detach().clone().float())

    while len(actions) < chunk_size:
        actions.append(actions[-1].clone())
    gt_actions = torch.stack(actions[:chunk_size])

    state = row["observation.state"].float() if "observation.state" in row else None
    return gt_actions, state, episode_idx, frame_idx


def canonical_camera_obs(obs: dict, cfg) -> dict:
    """Rename a ReBot dataset's camera columns onto the run's canonical roles.

    ``RoleAlignedBuffer`` does this for the training buffers; probes read the dataset's
    own columns, so without it every canonical image key is missing downstream. A
    rig-shaped policy keeps the raw names, which is what its ``input_features`` say.
    """
    from lerobot.datasets.diverse_actor_selection import CAMERA_ROLE_MAP, on_canonical_roles

    if not on_canonical_roles(cfg.policy.input_features):
        return obs

    mapping = CAMERA_ROLE_MAP["rebot"]
    renamed = {}
    for key, value in obs.items():
        name = str(key)
        camera = name.rsplit(".", 1)[-1]
        if name.startswith("observation.images.") and camera in mapping:
            renamed[f"observation.images.{mapping[camera]}"] = value
        else:
            renamed[key] = value
    return renamed


_WARNED_MISSING_HISTORY_KEYS: set[str] = set()


def pad_to_action_width(tensor, width: int):
    """Right-pad a raw-width tensor to the policy's canonical action width.

    A rig narrower than the run's action layout (ReBot is 7-DoF against an 8-wide
    layout) must be padded before it meets the stats table, or normalization broadcasts
    a 7-wide tensor against 8-wide quantiles. Zeros, matching the unified-layout step.
    """
    import torch

    if tensor.shape[-1] >= width:
        return tensor[..., :width]
    padded = torch.zeros((*tensor.shape[:-1], width), dtype=tensor.dtype, device=tensor.device)
    padded[..., : tensor.shape[-1]] = tensor
    return padded


def register_config_choices() -> None:
    """Import the plugin modules that populate draccus' choice registries.

    ``rl_offline`` does this before parsing; a probe started as ``python -m`` has no
    such entry point, so ``policy.type``, ``env.robot`` and its cameras have no choice
    class registered. draccus then silently drops every ``--policy.*`` option -- the
    checkpoint flag comes back as "unrecognized arguments" -- or fails to decode the
    config outright. Import side effects only; nothing here is referenced by name.

    Call it from a probe's ``__main__`` block, never at import: ``rl.molmoact2``
    imports ``probes.objective``, so importing this from module scope would re-enter a
    half-initialised ``probes.utils``.
    """
    from lerobot.cameras import opencv, realsense  # noqa: F401 — registers camera configs
    from lerobot.robots import rebot_b601_follower, so_follower  # noqa: F401 — robot configs
    from lerobot.teleoperators import rebot_102_leader, so_leader  # noqa: F401 — teleop configs

    import lerobot.rl.flux3.rl_flux3  # noqa: F401 — registers Flux3RLConfig
    import lerobot.rl.molmoact2.rl_molmoact2  # noqa: F401 — registers MolmoAct2RLConfig
    import lerobot.rl.pi05.rl_pi05  # noqa: F401 — registers PI05RLConfig


def fill_absent_cameras(obs: dict, configured_keys) -> tuple[dict, dict]:
    """Zeros plus a presence flag for every configured camera this rig lacks.

    ReBot records no second external view. The pack step requires all image_keys to
    exist, and reads ``camera_is_present.{key}`` to drop an absent camera's patch span
    from the attention mask -- so the zeros are never attended to, exactly as
    ``RoleAlignedBuffer`` arranges for the training batches.

    Returns the observation to pack with, and the presence flags to put in the
    batch's complementary data.
    """
    missing = [key for key in configured_keys if key not in obs]
    if not missing:
        return obs, {}
    reference = next(
        (v for k, v in obs.items() if str(k).startswith("observation.images.")), None
    )
    if reference is None:
        return obs, {}
    history_reference = next(
        (
            v
            for k, v in obs.items()
            if str(k).startswith("history.observation.images.") and not str(k).endswith("_is_pad")
        ),
        None,
    )
    obs = dict(obs)
    flags = {}
    for key in missing:
        obs[key] = torch.zeros_like(reference)
        flags[f"camera_is_present.{key}"] = False
        # The video encoder wants one history slot per prompt camera, so an absent
        # camera needs a padded window rather than no window at all.
        if history_reference is not None:
            obs[f"history.{key}"] = torch.zeros_like(history_reference)
            obs[f"history.{key}_is_pad"] = torch.ones(
                history_reference.shape[:2], dtype=torch.bool, device=history_reference.device
            )
    return obs, flags


def dataset_identity_columns(dataset, cfg) -> dict:
    """Resolve a single-embodiment probe root using the training label loader.

    Call once per dataset, before collecting frames. Offline training takes the
    name from the dataset, independently of the policy.embodiment fallback.
    """
    from lerobot.rl.offline_dataset_utils import _embodiment_indices_for_dataset

    dataset_cfg = getattr(cfg, "dataset", None)
    sources = getattr(dataset_cfg, "sources", None) or []
    root = os.path.realpath(str(dataset.root))
    override = None
    for source in sources:
        if os.path.realpath(str(source.root)) == root:
            override = getattr(source, "embodiment", None)
            break
    if not sources and getattr(dataset_cfg, "root", None):
        if os.path.realpath(str(dataset_cfg.root)) == root:
            override = getattr(dataset_cfg, "embodiment", None)
    indices, _ = _embodiment_indices_for_dataset(dataset, len(dataset), override)
    unique = indices.unique().tolist()
    if len(unique) != 1:
        raise ValueError(f"Probe root {dataset.root} must have one embodiment; found {unique}.")
    return {"embodiment_index": int(unique[0])}


def identity_columns(cfg) -> dict:
    """Identity columns per-embodiment normalization needs on every batch.

    Probes read ReBot data, so the layout is fixed and known: the training path stamps
    the same column from ``diverse.rebot_layout`` in ``RoleAlignedBuffer``. A scalar is
    enough -- the normalizer and the clamp both expand a single row to the batch.
    Without it, per-row normalization has no row to gather and raises.
    """
    from lerobot.datasets.diverse_actor_selection import action_layout_by_name, on_canonical_roles

    if not on_canonical_roles(cfg.policy.input_features):
        return {}
    return {"action_layout_id": action_layout_by_name(cfg.diverse.rebot_layout).index}


def dataset_camera_key(dataset, canonical_key: str) -> str:
    """The column this dataset actually stores for a canonical image role."""
    from lerobot.datasets.diverse_actor_selection import CAMERA_ROLE_MAP

    name = str(canonical_key)
    if not name.startswith("observation.images."):
        return name
    role = name.rsplit(".", 1)[-1]
    columns = getattr(dataset, "features", None) or {}
    for camera, mapped in CAMERA_ROLE_MAP["rebot"].items():
        if mapped == role:
            candidate = f"observation.images.{camera}"
            if candidate in columns:
                return candidate
    return name


def depth_sidecar_key(root, depth_role: str) -> str:
    """The sidecar directory name on disk for this run's canonical depth role.

    The rename onto canonical roles (wrist -> wrist_0) happens after loading, so a
    ReBot dataset's sidecar still carries the camera's own name -- the same asymmetry
    ``probe_rebot_caches`` documents for the memmap caches. Ask under the name the
    data was written with, or a healthy dataset looks broken.
    """
    from pathlib import Path

    if (Path(root) / "depth" / f"{depth_role}.depth").is_dir():
        return depth_role
    from lerobot.datasets.diverse_actor_selection import CAMERA_ROLE_MAP

    for camera, role in CAMERA_ROLE_MAP["rebot"].items():
        if role == depth_role and (Path(root) / "depth" / f"{camera}.depth").is_dir():
            return camera
    return depth_role


_PROMPT_COLUMNS: dict[str, dict] = {}


def prompt_columns(dataset, cfg) -> dict:
    """The per-frame prompt columns the buffer installs for training, read once per root:
    smoothed velocity, gripper torque level and tip target, each only when the policy has
    it on and the root carries it."""
    velocity = getattr(cfg.policy, "velocity", False)
    torque = getattr(cfg.policy, "gripper_torque", None)
    tip_target = getattr(cfg.policy, "tip_target", False)
    if not (velocity or tip_target or (torque is not None and torque.levels > 0)):
        return {}
    root = str(dataset.root)
    if root not in _PROMPT_COLUMNS:
        from lerobot.rl.offline_dataset_utils import _gripper_torque_level_column, _velocity_column

        columns = {}
        if velocity:
            columns[VELOCITY_KEY] = _velocity_column(dataset)
        if torque is not None and torque.levels > 0:
            columns[GRIPPER_TORQUE_LEVEL_KEY] = _gripper_torque_level_column(dataset, torque)
        if tip_target:
            rows = tip_target_rows(dataset.root)
            columns[TIP_TARGET_KEY] = None if rows is None else torch.from_numpy(rows)
        _PROMPT_COLUMNS[root] = {key: column for key, column in columns.items() if column is not None}
    return _PROMPT_COLUMNS[root]


def probe_frame_inputs(
    dataset,
    cfg,
    global_idx: int,
    chunk_size: int,
    *,
    with_depth: bool = True,
    with_history: bool = True,
    metadata: dict | None = DEPLOYMENT_METADATA,
    with_gripper_event_targets: bool = True,
) -> dict:
    """One frame in the deployment regime: observation + wrist depth + short-term
    history + the subtask and metadata clauses the action prompt carries at rollout,
    and the velocity / gripper torque / tip target clauses when the policy has them
    (``prompt_columns``, as ``probe_complementary.*`` rows).
    ``with_gripper_event_targets`` adds the depth gripper-event loss targets when that
    loss is on; a probe that only reads the forward never needs them.

    This is the prompt every probe should measure against. `get_frame_data` alone
    yields a prompt with no subtask, no metadata and no history — a regime that
    covers ~1.35% of training samples.

    ``global_idx`` must sit on the image/depth stride grid whenever ``with_depth``
    is set; `sample_episodes_evenly` and the action-inspector sampler snap for you.

    Returns a dict with ``obs``, ``gt_actions``, ``state``, ``subtask``, ``task``,
    ``metadata``, ``episode_idx``, ``frame_idx``, ``global_idx``.
    """
    from lerobot.scripts.lerobot_memmap_buffer_cache import load_depth_png

    obs, gt_actions, state, gt_subtask, task_str, episode_idx, frame_idx = get_frame_data(
        dataset, global_idx, chunk_size
    )

    from lerobot.rl.data_sources.prepared_rebot import prepared_episode_depth, prepared_rebot_contract
    depth_entry = prepared_episode_depth(getattr(dataset, "root", None), episode_idx)
    depth_present = depth_entry is None or depth_entry["present"]
    pointmap_cfg = getattr(cfg.policy, "pointmap_config", None)
    if with_depth and pointmap_cfg is not None and depth_present:
        # Disk name, which may be the camera's own; the obs key stays canonical.
        sidecar = depth_sidecar_key(dataset.root, pointmap_cfg.depth_key)
        depth = load_depth_png(dataset.root, f"{sidecar}.depth", episode_idx, frame_idx)
        obs[f"observation.depth.{pointmap_cfg.depth_key}"] = torch.from_numpy(
            depth.astype(np.float32)
        ).reshape(1, 1, *depth.shape)

    if pointmap_cfg is not None and depth_entry is not None:
        role = pointmap_cfg.depth_key
        if with_depth and not depth_present:
            obs[f"observation.depth.{role}"] = torch.zeros(1, 1, *pointmap_cfg.image_size)
        obs[f"probe_complementary.depth.{role}.depth_is_present"] = torch.tensor([bool(with_depth and depth_present)])
        if depth_entry.get("intrinsics"):
            intrinsics = depth_entry["intrinsics"]
        else:
            intrinsics = dict(zip(("fx", "fy", "cx", "cy"), pointmap_cfg.intrinsics))
        obs[f"probe_complementary.depth.{role}.intrinsics"] = torch.tensor([[intrinsics[k] for k in ("fx", "fy", "cx", "cy")]], dtype=torch.float32)

    memory_cfg = getattr(cfg.policy, "memory", None)
    if with_history and memory_cfg is not None and memory_cfg.history_keys and memory_cfg.history_num_samples > 0:
        keys = [str(k) for k in memory_cfg.history_keys]
        if not (with_depth and pointmap_cfg is not None and depth_present):
            keys = [k for k in keys if not k.startswith("depth.")]
        obs.update(assemble_frame_history(dataset, global_idx, memory_cfg, cfg.env.fps, keys))

    obs = canonical_camera_obs(obs, cfg)
    contract = prepared_rebot_contract(getattr(dataset, "root", None))
    if contract is not None:
        # Prepared multi-source roots store union-camera videos, including blank
        # placeholders. Training masks by the episode contract, not column existence.
        episode_contract = contract.get("episode_contracts", {}).get(str(episode_idx), contract)
        roles = set(episode_contract["camera_roles"])
        for key in list(obs):
            if key.startswith("observation.images."):
                present = key.rsplit(".", 1)[-1] in roles
                obs[f"probe_complementary.camera_is_present.{key}"] = torch.tensor([present])
                if not present:
                    del obs[key]  # also keep absent-camera placeholders out of snapshots
            elif key.startswith("history.observation.images."):
                role = key.rsplit(".", 1)[-1].removesuffix("_is_pad")
                if role not in roles:
                    del obs[key]

    for key, column in prompt_columns(dataset, cfg).items():
        obs[f"probe_complementary.{key}"] = column[global_idx][None]

    if cfg.policy.type == "flux3_rl":
        # The state tokens: position (+ optional velocity) + torque at each observation time, and the
        # commands before the frame (the anchor of the delta actions).
        from lerobot.probes.adapters.flux3 import MOTION_INDEX_KEY, frame_windows

        state_window, commands = frame_windows(dataset, cfg.policy, global_idx)
        n_joints = commands.shape[-1]
        obs["history.observation.state"] = state_window[None, :-1, :n_joints]
        if cfg.policy.include_velocity:
            obs[f"probe_complementary.{VELOCITY_KEY}"] = state_window[None, :, n_joints : 2 * n_joints]
            obs[f"probe_complementary.{MOTOR_TORQUE_KEY}"] = state_window[None, :, 2 * n_joints :]
        else:
            obs[f"probe_complementary.{MOTOR_TORQUE_KEY}"] = state_window[None, :, n_joints : 2 * n_joints]
        obs[f"probe_complementary.{COMMAND_HISTORY_KEY}"] = commands[None]
        if getattr(cfg.policy, "caption_include_motion", False) and getattr(dataset, "root", None) is not None:
            from lerobot.rl.flux3 import windows as flux3_windows

            mot_cache_key = ("motion_levels", str(dataset.root))
            if not hasattr(probe_frame_inputs, "_motion_cache"):
                probe_frame_inputs._motion_cache = {}
            if mot_cache_key not in probe_frame_inputs._motion_cache:
                probe_frame_inputs._motion_cache[mot_cache_key] = flux3_windows.motion_levels(dataset.root, len(dataset))
            mot_idx = int(probe_frame_inputs._motion_cache[mot_cache_key][global_idx])
            obs[f"probe_complementary.{MOTION_INDEX_KEY}"] = torch.tensor([[mot_idx]], dtype=torch.long)
        if with_depth and getattr(cfg.policy, "use_wrist_depth", False) and depth_present:
            from lerobot.policies.flux3.wrist_depth import wrist_depth_observation_key
            from lerobot.rl.flux3.wrist_depth_data import (
                load_causal_wrist_depth_png,
                load_causal_wrist_depth_window,
                wrist_depth_role,
            )

            role = wrist_depth_role(cfg.policy)
            if cfg.policy.n_wrist_depth_steps > 1:
                depth = load_causal_wrist_depth_window(
                    dataset.root, episode_idx, frame_idx, cfg.policy.wrist_depth_offsets, depth_role=role
                )
                obs[wrist_depth_observation_key(cfg.policy)] = torch.from_numpy(
                    depth.astype(np.float32)
                ).unsqueeze(0)
            else:
                depth = load_causal_wrist_depth_png(
                    dataset.root, episode_idx, frame_idx, depth_role=role
                )
                obs[wrist_depth_observation_key(cfg.policy)] = torch.from_numpy(
                    depth.astype(np.float32)
                ).reshape(1, 1, *depth.shape)

    result = {
        "obs": obs,
        "gt_actions": gt_actions,
        "state": state,
        "subtask": gt_subtask,
        "task": task_str,
        "metadata": None if metadata is None else dict(metadata),
        "episode_idx": episode_idx,
        "frame_idx": frame_idx,
        "global_idx": global_idx,
    }
    if cfg.policy.type == "flux3_rl" and getattr(dataset, "root", None) is not None:
        result["dataset_root"] = str(dataset.root)
    depth_event_config = getattr(cfg.policy, "depth_gripper_event_loss", None)
    if with_gripper_event_targets and getattr(depth_event_config, "enabled", False):
        # An RGB-only prepared source carries no event labels: zero targets, as in training,
        # where the loss is masked by the encoder's depth-valid flag anyway.
        if contract is not None and contract["depth_key"] is None:
            result.update({key: torch.zeros(()) for key in DEPTH_GRIPPER_EVENT_TARGET_KEYS})
        else:
            targets = load_depth_gripper_event_targets(dataset)
            result.update({key: values[global_idx] for key, values in targets.items()})
    return result


def history_offsets(memory_cfg, fps: float) -> list[int]:
    """Lookback distances in frames, oldest → newest — the same slots the buffer
    gathers (`MemoryConfig.history_offsets_frames`, already sorted descending)."""
    return memory_cfg.history_offsets_frames(fps)


def assemble_frame_history(
    dataset, global_idx: int, memory_cfg, fps: float, keys: list[str], *, depth_root=None
) -> dict:
    """Gather the short-term lookback window for one dataset frame, matching the
    ReplayBuffer's oldest→newest slots (buffer.py `_gather_history` /
    `_normalize_history_offsets`): offsets sorted descending, and invalid slots that
    reach before the episode start repeat the episode's first frame (the π0.7
    repeat-pad rule).

    Depth keys (``depth.<cam>.depth``) live in the PNG16 sidecar rather than in the
    dataset columns, so they are read with ``load_depth_png`` against ``depth_root``
    (defaults to ``dataset.root``). Their slots must land on the sidecar's stride
    grid; callers sample stride-snapped anchors and the offsets are multiples of the
    stride, so only the episode-start clamp can move a slot, and frame 0 is on-grid.

    Returns ``{f"history.{key}": tensor (1, T_h, ...)}`` for each requested key,
    ready to drop into the obs dict — ``batch_to_transition`` routes ``history.*``
    to COMPLEMENTARY_DATA, where the MolmoAct2 pack step and the point-map encoder
    read it. Requesting a key that resolves to nothing is a warning, not a silent
    drop: that is how depth history went missing from every probe.
    """
    from lerobot.scripts.lerobot_memmap_buffer_cache import load_depth_png

    offsets = history_offsets(memory_cfg, fps)
    frame = dataset[global_idx]
    frame_idx = int(frame["frame_index"].item())
    episode_idx = int(frame["episode_index"].item())
    ep_start = global_idx - frame_idx  # first global index of this episode

    depth_keys = [key for key in keys if str(key).startswith("depth.")]
    frame_keys = [key for key in keys if not str(key).startswith("depth.")]

    out: dict[str, torch.Tensor] = {}

    if frame_keys:
        per_key_offsets = {
            key: (
                memory_cfg.history_offsets_frames_for_key(key, fps)
                if hasattr(memory_cfg, "history_offsets_frames_for_key")
                else offsets
            )
            for key in frame_keys
        }
        unique_offsets = sorted({o for offs in per_key_offsets.values() for o in offs}, reverse=True)
        frames_by_offset = {o: dataset[max(global_idx - o, ep_start)] for o in unique_offsets}
        for key in frame_keys:
            key_offs = per_key_offsets[key]
            if not key_offs:
                continue
            # history_keys are canonical roles; the columns carry the camera's own name.
            column = dataset_camera_key(dataset, key)
            first_frame = frames_by_offset[key_offs[0]]
            if column not in first_frame:
                # Once per key, not once per frame: a rig that simply lacks one of the
                # run's cameras (ReBot has no external_1) would otherwise emit this for
                # every sampled frame and bury the failure you are actually reading for.
                # The adapter fills the gap with zeros, a padded window and
                # camera_is_present=False.
                if key not in _WARNED_MISSING_HISTORY_KEYS:
                    _WARNED_MISSING_HISTORY_KEYS.add(key)
                    logging.warning(
                        f"[probe] history key {key!r} is not a dataset column — window omitted."
                    )
                continue
            out[f"history.{key}"] = torch.stack([frames_by_offset[o][column] for o in key_offs]).unsqueeze(0)

    root = depth_root if depth_root is not None else dataset.root
    for key in depth_keys:
        # "depth.wrist_0.depth" -> role "wrist_0" -> whatever this dataset calls it.
        role = str(key)[len("depth."):].removesuffix(".depth")
        sidecar = f"{depth_sidecar_key(root, role)}.depth"
        slots = [
            torch.from_numpy(
                load_depth_png(
                    root,
                    sidecar,
                    episode_idx,
                    max(frame_idx - o, 0),
                ).astype(np.float32)
            )
            for o in offsets
        ]
        out[f"history.{key}"] = torch.stack(slots).unsqueeze(0)

    return out


# ──────────────────────────────────────────────────────────────────────────────
# Episode / frame sampling
# ──────────────────────────────────────────────────────────────────────────────

def _snap_position(dataset, indices: list[int], pos: int, stride: int) -> tuple[int, int, int]:
    """Move a within-episode position back onto the stride grid.

    Returns ``(pos, frame_idx, global_idx)``. Image and depth rows are only stored
    every ``stride``-th frame (buffer.py `_gather_history`, and the depth sidecar
    has no PNG in between), so an off-grid anchor evaluates a frame the model was
    never trained on and cannot be given depth at all.
    """
    global_idx = indices[pos]
    fr_idx = int(dataset.hf_dataset[global_idx]["frame_index"].item())
    back = fr_idx % stride
    if back:
        pos = max(pos - back, 0)
        global_idx = indices[pos]
        fr_idx = int(dataset.hf_dataset[global_idx]["frame_index"].item())
    return pos, fr_idx, global_idx


def sample_episodes_evenly(
    dataset,
    n_per_episode: int,
    max_episodes: Optional[int],
    seed: int,
    stride: int = 1,
) -> list[tuple[int, int, int]]:
    """
    Sample *n_per_episode* evenly-spaced frames from each episode.

    If *max_episodes* is set, draw a reproducible random subset of episodes.
    ``stride`` snaps every anchor onto the image/depth grid (`policy.image_stride`);
    frames that collide after snapping are dropped, so a request finer than the
    grid returns fewer samples rather than duplicates.

    Returns list of (episode_idx, frame_idx_in_episode, global_idx).
    """
    ep_to_indices = build_episode_index(dataset)
    episodes = sorted(ep_to_indices.keys())
    if max_episodes is not None:
        rng = np.random.RandomState(seed)
        episodes = sorted(
            rng.choice(episodes, size=min(max_episodes, len(episodes)), replace=False).tolist()
        )

    samples: list[tuple[int, int, int]] = []
    for ep_idx in episodes:
        indices = ep_to_indices[ep_idx]
        n = min(n_per_episode, len(indices))
        seen: set[int] = set()
        for pos in np.linspace(0, len(indices) - 1, n, dtype=int):
            _, fr_idx, global_idx = _snap_position(dataset, indices, int(pos), stride)
            if global_idx in seen:
                continue
            seen.add(global_idx)
            samples.append((ep_idx, fr_idx, global_idx))

    return samples


def _subtask_phase_buckets(
    dataset,
    ep_to_indices: dict[int, list[int]],
    subtasks: torch.Tensor | np.ndarray | None,
    *,
    min_tail_frames: int = 0,
    stride: int = 1,
) -> tuple[dict[tuple[int, int], list[tuple[int, int]]], dict[tuple[int, int], tuple[str, str]]]:
    """Partition valid episode positions into ``(subtask_id, phase_id)`` buckets with mid-air vs near-target split.

    Contiguous ``approach`` and ``move`` windows of >=45 frames are split into:
      - ``phase_id = 0`` (early / mid-air travel, 5%..38% of window)
      - ``phase_id = 1`` (late / pre-contact or arrival, 55%..88% of window)
    Other windows keep interior positions (5%..80%) so the upcoming chunk captures the grasp/release outcome.
    Falls back cleanly when ``dataset`` is a synthetic test stub without subtask names.
    """
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    labels: dict[tuple[int, int], tuple[str, str]] = {}
    if subtasks is None:
        return buckets, labels

    subtask_names: dict[int, str] = {}
    try:
        from lerobot.rl.offline_dataset_utils import _idx_to_subtask_name

        if hasattr(dataset, "meta"):
            subtask_names = _idx_to_subtask_name(dataset) or {}
    except Exception:
        subtask_names = {}

    for ep_idx, indices in ep_to_indices.items():
        n_ep = len(indices)
        limit = n_ep - min_tail_frames if n_ep > min_tail_frames + stride else n_ep
        if limit <= 0:
            continue
        # Walk contiguous runs of identical subtask index across the full episode so window progress u in [0, 1) is exact
        ep_subs = [int(subtasks[g]) for g in indices]
        seg_start = 0
        while seg_start < n_ep:
            sub = ep_subs[seg_start]
            seg_end = seg_start + 1
            while seg_end < n_ep and ep_subs[seg_end] == sub:
                seg_end += 1
            if sub >= 0:
                seg_len = seg_end - seg_start
                name = subtask_names.get(sub, f"sub_{sub}").strip().lower()
                verb = name.split(" ", 1)[0] if name else f"sub_{sub}"
                valid_positions = [p for p in range(seg_start, min(seg_end, limit))]
                if valid_positions:
                    if verb in ("approach", "pick", "move", "return") and seg_len >= 45:
                        early = [
                            p for p in valid_positions if 0.05 <= (p - seg_start) / seg_len <= 0.38
                        ]
                        late = [
                            p for p in valid_positions if 0.55 <= (p - seg_start) / seg_len <= 0.88
                        ]
                        if early:
                            buckets.setdefault((sub, 0), []).extend((ep_idx, p) for p in early)
                            labels[(sub, 0)] = (f"{verb}_midair", name)
                        if late:
                            buckets.setdefault((sub, 1), []).extend((ep_idx, p) for p in late)
                            labels[(sub, 1)] = (f"{verb}_near", name)
                        if not early and not late:
                            buckets.setdefault((sub, 0), []).extend((ep_idx, p) for p in valid_positions)
                            labels[(sub, 0)] = (f"{verb}_near", name)
                    else:
                        interior = (
                            [p for p in valid_positions if 0.05 <= (p - seg_start) / seg_len <= 0.82]
                            if seg_len >= 15
                            else valid_positions
                        )
                        chosen_pos = interior or valid_positions
                        phase_lbl = f"{verb}_near" if verb in ("approach", "pick", "move", "return") else verb
                        buckets.setdefault((sub, 0), []).extend((ep_idx, p) for p in chosen_pos)
                        labels[(sub, 0)] = (phase_lbl, name)
            seg_start = seg_end
    return buckets, labels


def sample_frames_across_subtasks(
    dataset,
    n_frames: int,
    seed: int,
    stride: int = 1,
    *,
    min_tail_frames: int = 0,
) -> list[tuple[int, int, int]]:
    """*n_frames* anchors drawn round-robin across ``(subtask, mid-air/near phase)`` buckets.

    Returns list of (episode_idx, frame_idx_in_episode, global_idx), snapped to the stride grid.
    """
    ep_to_indices = build_episode_index(dataset)
    subtasks = _dataset_subtask_indices(dataset)
    by_subtask, _ = _subtask_phase_buckets(
        dataset, ep_to_indices, subtasks, min_tail_frames=min_tail_frames, stride=stride
    )
    if not by_subtask:
        for ep_idx, indices in ep_to_indices.items():
            limit = len(indices) - min_tail_frames if len(indices) > min_tail_frames + stride else len(indices)
            for pos in range(limit):
                by_subtask.setdefault((0, 0), []).append((ep_idx, pos))

    rng = np.random.RandomState(seed)
    bucket_keys = list(sorted(by_subtask))
    bucket_keys = [bucket_keys[i] for i in rng.permutation(len(bucket_keys))]
    pools = [[by_subtask[k][i] for i in rng.permutation(len(by_subtask[k]))] for k in bucket_keys]
    samples: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    while len(samples) < n_frames and any(pools):
        for pool in pools:
            if pool and len(samples) < n_frames:
                ep_idx, pos = pool.pop()
                indices = ep_to_indices[ep_idx]
                limit = len(indices) - min_tail_frames if len(indices) > min_tail_frames + stride else len(indices)
                _, fr_idx, global_idx = _snap_position(dataset, indices[:limit], pos, stride)
                if global_idx not in seen:
                    seen.add(global_idx)
                    samples.append((ep_idx, fr_idx, global_idx))
    return samples


def sample_multi_source_anchors(
    datasets: list[tuple[str, object]],
    n_total: int,
    seed: int,
    stride: int = 1,
    *,
    min_tail_frames: int = 0,
    explicit: str | None = None,
) -> list[tuple[str, object, int, int, int]]:
    """Sample ``(source_name, dataset, episode_idx, frame_idx, global_idx)`` evenly across sources and subtasks.

    ``explicit`` accepts comma-separated ``source:ep:frame``, ``ep:frame`` (against ``datasets[0]``),
    or plain global indices ``idx`` (against ``datasets[0]``).
    """
    if not datasets:
        return []
    stride = max(int(stride), 1)
    by_name = {name: (idx, ds) for idx, (name, ds) in enumerate(datasets)}
    for idx, (name, ds) in enumerate(datasets):
        short = os.path.basename(os.path.normpath(str(getattr(ds, "root", name))))
        by_name.setdefault(short, (idx, ds))

    ep_maps = [build_episode_index(ds) for _, ds in datasets]

    if explicit and explicit.strip():
        picked: list[tuple[str, object, int, int, int]] = []
        for raw in explicit.split(","):
            token = raw.strip()
            if not token:
                continue
            parts = [p.strip() for p in token.split(":")]
            if len(parts) == 3:
                src_key, ep_s, fr_s = parts
                if src_key not in by_name:
                    raise KeyError(f"Unknown dataset source '{src_key}' in explicit frame spec '{token}'.")
                src_idx, ds = by_name[src_key]
                src_name = datasets[src_idx][0]
                ep_idx, frame = int(ep_s), int(fr_s)
                indices = ep_maps[src_idx][ep_idx]
                _, fr_idx, global_idx = _snap_position(ds, indices, min(frame, len(indices) - 1), stride)
                picked.append((src_name, ds, ep_idx, fr_idx, global_idx))
            elif len(parts) == 2:
                src_name, ds = datasets[0]
                ep_idx, frame = int(parts[0]), int(parts[1])
                indices = ep_maps[0][ep_idx]
                _, fr_idx, global_idx = _snap_position(ds, indices, min(frame, len(indices) - 1), stride)
                picked.append((src_name, ds, ep_idx, fr_idx, global_idx))
            else:
                src_name, ds = datasets[0]
                target_global = min(max(int(parts[0]), 0), len(ds) - 1)
                found_ep, found_pos = 0, 0
                for ep_idx, indices in ep_maps[0].items():
                    if indices and indices[0] <= target_global <= indices[-1]:
                        found_ep = ep_idx
                        found_pos = int(np.searchsorted(indices, target_global))
                        break
                indices = ep_maps[0][found_ep]
                _, fr_idx, global_idx = _snap_position(ds, indices, min(found_pos, len(indices) - 1), stride)
                picked.append((src_name, ds, found_ep, fr_idx, global_idx))
        return picked

    rng = np.random.RandomState(int(seed))
    # Build phase-split buckets per source: (subtask_id, phase_id) -> shuffled [(ep_idx, pos), ...]
    src_pools: list[list[tuple[tuple[str, str], list[tuple[int, int]]]]] = []
    for src_idx, (_, ds) in enumerate(datasets):
        ep_to_indices = ep_maps[src_idx]
        subtasks = _dataset_subtask_indices(ds)
        b_map, lbl_map = _subtask_phase_buckets(
            ds, ep_to_indices, subtasks, min_tail_frames=min_tail_frames, stride=stride
        )
        if not b_map:
            for ep_idx, indices in ep_to_indices.items():
                limit = len(indices) - min_tail_frames if len(indices) > min_tail_frames + stride else len(indices)
                for pos in range(limit):
                    b_map.setdefault((0, 0), []).append((ep_idx, pos))
                    lbl_map[(0, 0)] = ("any", "any")
        keys = list(sorted(b_map))
        keys = [keys[i] for i in rng.permutation(len(keys))]
        entries: list[tuple[tuple[str, str], list[tuple[int, int]]]] = []
        for k in keys:
            pts = [b_map[k][i] for i in rng.permutation(len(b_map[k]))]
            entries.append((lbl_map[k], pts))
        src_pools.append(entries)

    # Round-robin across sources while greedily preferring unseen (phase_verb, subtask_name) and unseen phase_verb
    # so the chosen anchors maximize object x mid-air/contact variety across the whole split.
    used_exact: Counter[tuple[str, str]] = Counter()
    used_phase: Counter[str] = Counter()
    chosen: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    n_target = max(int(n_total), 1)
    while len(chosen) < n_target and any(any(pts for _, pts in entries) for entries in src_pools):
        progressed = False
        for src_idx in range(len(datasets)):
            if len(chosen) >= n_target:
                break
            avail = [(idx, tag, pts) for idx, (tag, pts) in enumerate(src_pools[src_idx]) if pts]
            if not avail:
                continue
            # Prefer least-sampled exact (phase, subtask_name), breaking ties by least-sampled phase_verb
            avail.sort(key=lambda item: (used_exact[item[1]], used_phase[item[1][0]]))
            picked_here = False
            for _, tag, pts in avail:
                while pts:
                    ep_idx, pos = pts.pop()
                    ds = datasets[src_idx][1]
                    indices = ep_maps[src_idx][ep_idx]
                    limit = len(indices) - min_tail_frames if len(indices) > min_tail_frames + stride else len(indices)
                    _, fr_idx, global_idx = _snap_position(ds, indices[:limit], pos, stride)
                    if (src_idx, global_idx) not in seen:
                        seen.add((src_idx, global_idx))
                        chosen.append((src_idx, ep_idx, fr_idx, global_idx))
                        used_exact[tag] += 1
                        used_phase[tag[0]] += 1
                        picked_here = True
                        progressed = True
                        break
                if picked_here:
                    break
        if not progressed:
            break
    chosen.sort()
    return [(datasets[src_idx][0], datasets[src_idx][1], ep_idx, fr_idx, global_idx) for src_idx, ep_idx, fr_idx, global_idx in chosen]


def sample_mistake_windows(
    dataset,
    gt_metadata: dict[int, dict],
    per_window: int,
    episodes: list[int],
    stride: int,
    taken: set[int],
) -> list[tuple[int, int, int]]:
    """
    Sample *per_window* evenly-spaced frames inside every flagged mistake window.

    ``gt_metadata`` is `frame_metadata_lookup`; a window is a contiguous run of frames
    with ``mistake`` true. Only frames on the image/depth stride grid inside the window
    are candidates (see `_snap_position`); one already in ``taken`` is dropped.

    Returns list of (episode_idx, frame_idx_in_episode, global_idx).
    """
    ep_to_indices = build_episode_index(dataset)
    taken = set(taken)
    samples: list[tuple[int, int, int]] = []
    for ep_idx in episodes:
        indices = ep_to_indices[ep_idx]
        flags = [gt_metadata.get(idx, {}).get("mistake", False) for idx in indices] + [False]
        start = None
        for pos, flag in enumerate(flags):
            if flag and start is None:
                start = pos
            elif not flag and start is not None:
                frame_index = {
                    global_idx: int(dataset.hf_dataset[global_idx]["frame_index"].item())
                    for global_idx in indices[start:pos]
                }
                on_grid = [idx for idx, fr_idx in frame_index.items() if fr_idx % stride == 0]
                for k in np.linspace(0, len(on_grid) - 1, min(per_window, len(on_grid)), dtype=int):
                    global_idx = on_grid[k]
                    if global_idx in taken:
                        continue
                    taken.add(global_idx)
                    samples.append((ep_idx, frame_index[global_idx], global_idx))
                start = None

    return samples


def action_inspector_sample_seed(base_seed: int, global_idx: int, sample_idx: int = 0) -> int:
    """Stable independent noise seed; sample 0 is the Action Inspector's scored draw."""
    return int(base_seed) + int(global_idx) + int(sample_idx) * 1_000_003


def sample_action_inspector_frames(
    dataset,
    probe_cfg,
    stride: int = 1,
    *,
    min_tail_frames: int = 0,
) -> list[tuple[int, int, int]]:
    """Anchor frames for the Action Inspector.

    Fixed time stride, optional episode allow-list, per-episode cap, returned in the
    common ``(episode_idx, frame_idx, global_idx)`` shape the other probes use.

    Every frame is snapped to the stored image/depth grid. ``trace_anchor_stride_s``
    is converted through the dataset FPS rather than the environment FPS because
    these are dataset coordinates.
    """
    ep_to_indices = build_episode_index(dataset)
    wanted = {
        int(episode)
        for episode in (getattr(probe_cfg, "trace_episodes", None) or "").split(",")
        if episode.strip()
    }
    stride = max(int(stride), 1)
    frame_stride = max(
        int(round(float(probe_cfg.trace_anchor_stride_s) * float(dataset.fps))),
        1,
    )
    frame_stride -= frame_stride % stride
    frame_stride = max(frame_stride, stride)

    samples: list[tuple[int, int, int]] = []
    explicit = getattr(probe_cfg, "trace_frames", None)
    if explicit:
        for pair in explicit.split(","):
            episode_idx, frame = (int(value) for value in pair.strip().split(":"))
            indices = ep_to_indices[episode_idx]
            _, frame_idx, global_idx = _snap_position(dataset, indices, min(frame, len(indices) - 1), stride)
            samples.append((episode_idx, frame_idx, global_idx))
        return samples
    n_frames = getattr(probe_cfg, "n_frames_across_subtasks", None)
    if n_frames:
        return sorted(
            sample_frames_across_subtasks(
                dataset,
                int(n_frames),
                int(probe_cfg.random_seed),
                stride,
                min_tail_frames=min_tail_frames,
            )
        )
    for episode_idx in sorted(ep_to_indices):
        if wanted and episode_idx not in wanted:
            continue
        indices = ep_to_indices[episode_idx]
        limit = len(indices) - min_tail_frames if len(indices) > min_tail_frames + stride else len(indices)
        for episode_samples, position in enumerate(
            range(0, max(limit, 1), frame_stride), start=1
        ):
            _, frame_idx, global_idx = _snap_position(dataset, indices, position, stride)
            samples.append((episode_idx, frame_idx, global_idx))
            if episode_samples >= int(probe_cfg.trace_max_anchors_per_episode):
                break
    return samples


# ──────────────────────────────────────────────────────────────────────────────
# Preprocessor introspection
# ──────────────────────────────────────────────────────────────────────────────

def find_normalizer_step(preprocessor):
    """
    Return the NormalizerProcessorStep from a preprocessor pipeline.

    Duck-typed (``norm_map`` + ``_tensor_stats``) so the same lookup works for
    pi05's ``NormalizerProcessorStep`` and molmoact2's
    ``MolmoAct2MaskedNormalizerProcessorStep`` (both subclass the base
    NormalizerProcessorStep).
    """
    for step in preprocessor.steps:
        if hasattr(step, "norm_map") and hasattr(step, "_tensor_stats"):
            return step
    raise RuntimeError(
        f"No normalizer step found in preprocessor pipeline. "
        f"Steps: {[type(s).__name__ for s in preprocessor.steps]}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Dimensionality reduction
# ──────────────────────────────────────────────────────────────────────────────

def run_pca(X: torch.Tensor, n_components: int, label: str, pca_dir: str):
    """
    Fit PCA on *X* (N, D). Saves a two-panel scree plot.

    Returns (X_pca tensor float32, fitted sklearn PCA).
    """
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    n_components = min(n_components, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_components, random_state=0)
    with threadpool_limits(limits=1, user_api="blas"):
        X_pca = pca.fit_transform(X.numpy())

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    comp90 = int(np.searchsorted(cumvar, 0.90)) + 1
    comp95 = int(np.searchsorted(cumvar, 0.95)) + 1

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(range(1, n_components + 1), pca.explained_variance_ratio_,
                color="steelblue", alpha=0.8)
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].set_title(f"{label} — per-component variance")

    axes[1].plot(range(1, n_components + 1), cumvar, color="steelblue", linewidth=1.5)
    axes[1].axhline(0.90, color="#888", linestyle="--", linewidth=0.9, label=f"90% @ {comp90}")
    axes[1].axhline(0.95, color="orange", linestyle="--", linewidth=0.9, label=f"95% @ {comp95}")
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative variance")
    axes[1].set_title(f"{label} — cumulative variance")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0, 1.02)

    fig.suptitle(
        f"PCA scree — {label}  ({X.shape[0]} samples, {X.shape[1]} dims → top {n_components})",
        fontsize=10,
    )
    plt.tight_layout()
    out_path = os.path.join(pca_dir, f"{label}_pca_scree.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return torch.from_numpy(X_pca.astype(np.float32)), pca


def run_umap(X_pca: torch.Tensor, n_components: int, n_neighbors: int,
             min_dist: float, seed: int) -> np.ndarray:
    """
    In-sample UMAP fit_transform. Returns (N, n_components) array.

    For out-of-sample projection (action probe), use umap.UMAP().fit() then
    reducer.transform() directly.
    """
    import umap as umap_lib

    reducer = umap_lib.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="n_jobs value.*overridden", category=UserWarning)
        return reducer.fit_transform(X_pca.numpy())


# ──────────────────────────────────────────────────────────────────────────────
# 2D matplotlib helpers
# ──────────────────────────────────────────────────────────────────────────────

def panel_caption(ax, lines: list[str], y: float = -0.185) -> None:
    """The computation behind the panel, printed under the panel.

    Pre-wrapped rather than filled, because the lines carry mathtext spans that a
    wrapper would break mid-formula.
    """
    ax.text(0.0, y, "\n".join(lines), transform=ax.transAxes, fontsize=7.4,
            va="top", ha="left", color="#333333", linespacing=1.55)


def ax_style(ax, title: str, width: int = 60) -> None:
    """Consistent axis styling for 2D UMAP scatter / trajectory plots."""
    ax.set_title(textwrap.fill(title, width=width), fontsize=9)
    ax.set_xlabel("UMAP-1", fontsize=8)
    ax.set_ylabel("UMAP-2", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal", adjustable="datalim")


# ──────────────────────────────────────────────────────────────────────────────
# Plotly 3D helpers
# ──────────────────────────────────────────────────────────────────────────────

def plotly_3d_layout(title: str) -> dict:
    """Layout dict for a clean Plotly 3D scatter."""
    return dict(
        title=dict(text=title, font=dict(size=13)),
        scene=dict(
            xaxis=dict(title="UMAP-1", showgrid=True, gridcolor="#e0e0e0", gridwidth=1),
            yaxis=dict(title="UMAP-2", showgrid=True, gridcolor="#e0e0e0", gridwidth=1),
            zaxis=dict(title="UMAP-3", showgrid=True, gridcolor="#e0e0e0", gridwidth=1),
            bgcolor="white",
            aspectmode="auto",
        ),
        paper_bgcolor="white",
        legend=dict(font=dict(size=12), itemsizing="constant",
                    bgcolor="rgba(255,255,255,0.85)", bordercolor="#cccccc", borderwidth=1),
        margin=dict(l=0, r=0, b=0, t=55),
        height=720,
    )


def frame_colors_rgba(frames, cmap_name: str, alpha: float = 0.85) -> list[str]:
    """
    Map frame indices to rgba color strings via a sequential colormap.
    Convention: dark = early frame, pale = late frame.
    """
    frames = np.asarray(frames, dtype=float)
    fmin, fmax = frames.min(), frames.max()
    norm = 0.9 - (frames - fmin) / max(fmax - fmin, 1.0) * 0.6
    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    rgba = cmap(norm)
    return [f"rgba({int(r*255)},{int(g*255)},{int(b*255)},{alpha})" for r, g, b, _ in rgba]


def split_probe_complementary(obs):
    """Separate per-frame calibration/presence from camera and state observations."""
    prefix = "probe_complementary."
    complementary = {key[len(prefix):]: value for key, value in obs.items() if key.startswith(prefix)}
    return {key: value for key, value in obs.items() if not key.startswith(prefix)}, complementary
