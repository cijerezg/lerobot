#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.transforms import ImageTransformsConfig
from lerobot.utils.import_utils import get_safe_default_video_backend


@dataclass
class OfflineDatasetSourceConfig:
    """One physical LeRobot dataset in an offline training collection."""

    root: str
    repo_id: str | None = None
    name: str | None = None
    weight: float = 1.0
    normalization_source: bool = False
    sampling_group: str = "rebot"
    episodes: list[int] | None = None
    # Sampling-only partition of the complete root. Each episode belongs to one group.
    episode_groups: dict[str, list[int]] = field(default_factory=dict)
    # Overrides the root's meta/info.json robot_type for the prompt's embodiment clause.
    # Leave unset unless that field is missing or wrong; see lerobot/datasets/embodiment.py.
    embodiment: str | None = None
    # Image stride of this root's replay cache when it differs from policy.image_stride. A corrections root
    # (30-frame episodes that repeat one image) is cached at 30: one image row per episode.
    image_stride: int | None = None
    # tinyflux_rl: weight per reward term of this root; None = policy.reward_weights.
    reward_weights: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if not self.root:
            raise ValueError("Offline dataset source root must not be empty.")
        if self.weight <= 0:
            raise ValueError(f"Offline dataset source weight must be positive, got {self.weight}.")
        if self.episode_groups:
            if self.episodes is not None:
                raise ValueError("Use episode_groups with the complete dataset, not episodes.")
            assigned = [ep for episodes in self.episode_groups.values() for ep in episodes]
            if any(not name or not episodes for name, episodes in self.episode_groups.items()):
                raise ValueError("Episode groups need nonempty names and episode lists.")
            if any(ep < 0 for ep in assigned) or len(assigned) != len(set(assigned)):
                raise ValueError("Episode groups must contain distinct nonnegative episode indices.")
        if self.episodes is not None:
            if any(ep < 0 for ep in self.episodes):
                raise ValueError(
                    f"Episode indices must be non-negative, got: {[ep for ep in self.episodes if ep < 0]}"
                )
            if len(self.episodes) != len(set(self.episodes)):
                duplicates = sorted({ep for ep in self.episodes if self.episodes.count(ep) > 1})
                raise ValueError(f"Episode indices contain duplicates: {duplicates}")


@dataclass
class DatasetConfig:
    # Standard training uses one repo_id. Offline RL may declare separate physical sources below.
    repo_id: str
    # Root directory for a concrete local dataset tree (e.g. 'dataset/path'). If None, local datasets are
    # looked up under $HF_LEROBOT_HOME/repo_id and Hub downloads use a revision-safe cache under $HF_LEROBOT_HOME/hub.
    root: str | None = None
    episodes: list[int] | None = None
    max_episodes: int | None = None
    image_transforms: ImageTransformsConfig = field(default_factory=ImageTransformsConfig)
    revision: str | None = None
    use_imagenet_stats: bool = True
    video_backend: str = field(default_factory=get_safe_default_video_backend)
    # When True, video frames are returned as uint8 tensors (0-255) instead of float32 (0.0-1.0).
    # This reduces memory and speeds up DataLoader IPC. The training pipeline handles the conversion.
    return_uint8: bool = False
    streaming: bool = False
    # Preferred offline-RL collection format. Sources stay as independent datasets and buffers.
    # Exactly one source may provide normalization stats; the first is used when none is marked.
    sources: list[OfflineDatasetSourceConfig] = field(default_factory=list)
    # Embodiment override for the legacy single-root path; per-source overrides live on
    # OfflineDatasetSourceConfig. Unset means read the root's meta/info.json robot_type.
    embodiment: str | None = None
    # Paths to additional offline datasets to merge with the primary dataset
    # (legacy shorthand; use ``sources`` for weights and source-specific repo IDs).
    additional_offline_dataset_paths: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.episodes is not None:
            if any(ep < 0 for ep in self.episodes):
                raise ValueError(
                    f"Episode indices must be non-negative, got: {[ep for ep in self.episodes if ep < 0]}"
                )
            if len(self.episodes) != len(set(self.episodes)):
                duplicates = sorted({ep for ep in self.episodes if self.episodes.count(ep) > 1})
                raise ValueError(f"Episode indices contain duplicates: {duplicates}")


@dataclass
class AimConfig:
    enable: bool = False
    # Parent directory of the shared .aim repository, or an aim:// remote URL.
    repo: str = "./aim"
    experiment: str = "lerobot"
    offline_experiment: str | None = None
    notes: str | None = None
    run_hash: str | None = None
    add_tags: bool = True
    histogram_bins: int = 64

    def __post_init__(self) -> None:
        if not 1 <= self.histogram_bins <= 512:
            raise ValueError("aim.histogram_bins must be between 1 and 512.")


@dataclass
class EvalConfig:
    n_episodes: int = 50
    # `batch_size` specifies the number of environments to use in a gym.vector.VectorEnv.
    # Set to 0 for auto-tuning based on available CPU cores and n_episodes.
    batch_size: int = 0
    # `use_async_envs` specifies whether to use asynchronous environments (multiprocessing).
    # Defaults to True; automatically downgraded to SyncVectorEnv when batch_size=1.
    use_async_envs: bool = True

    def __post_init__(self) -> None:
        if self.batch_size == 0:
            self.batch_size = self._auto_batch_size()
        if self.batch_size > self.n_episodes:
            self.batch_size = self.n_episodes

    def _auto_batch_size(self) -> int:
        """Pick batch_size based on CPU cores, capped by n_episodes."""
        import math
        import os

        cpu_cores = os.cpu_count() or 4
        # Each async env worker needs ~1 core; leave headroom for main process + inference.
        by_cpu = max(1, math.floor(cpu_cores * 0.7))
        return min(by_cpu, self.n_episodes, 64)


@dataclass
class PeftConfig:
    # PEFT offers many fine-tuning methods, layer adapters being the most common and currently also the most
    # effective methods so we'll focus on those in this high-level config interface.

    # Either a string (module name suffix or 'all-linear'), a list of module name suffixes or a regular expression
    # describing module names to target with the configured PEFT method. Some policies have a default value for this
    # so that you don't *have* to choose which layers to adapt but it might still be worthwhile depending on your case.
    target_modules: list[str] | str | None = None

    # Names/suffixes of modules to fully fine-tune and store alongside adapter weights. Useful for layers that are
    # not part of a pre-trained model (e.g., action state projections). Depending on the policy this defaults to layers
    # that are newly created in pre-trained policies. If you're fine-tuning an already trained policy you might want
    # to set this to `[]`. Corresponds to PEFT's `modules_to_save`.
    full_training_modules: list[str] | None = None

    # The PEFT (adapter) method to apply to the policy. Needs to be a valid PEFT type.
    method_type: str = "LORA"

    # Adapter initialization method. Look at the specific PEFT adapter documentation for defaults.
    init_type: str | None = None

    # We expect that all PEFT adapters are in some way doing rank-decomposition therefore this parameter specifies
    # the rank used for the adapter. In general a higher rank means more trainable parameters and closer to full
    # fine-tuning.
    r: int = 16

    # Alpha parameter for LoRA scaling (scaling = lora_alpha / r).
    # In general, a higher alpha means stronger adaptation signal.
    # If None, the PEFT library defaults to alpha=8, which may dampen high-rank adapters.
    # Common values are r (alpha == rank) or 2*r.
    lora_alpha: int | None = None
