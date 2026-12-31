#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import functools
import hashlib
import json
import logging
import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision.transforms.functional as F_vision
from tqdm import tqdm

from lerobot.datasets import LeRobotDataset
from lerobot.utils.constants import ACTION, DONE, OBS_IMAGE, OBS_STATE, REWARD
from lerobot.utils.motor_velocity import VELOCITY_KEY
from lerobot.utils.transition import Transition

logger = logging.getLogger(__name__)

IMAGE_STORAGE_DTYPE_BFLOAT16 = "bfloat16"
IMAGE_STORAGE_DTYPE_UINT8 = "uint8"
CACHE_SCHEMA_VERSION = 2


class BatchTransition(TypedDict):
    state: dict[str, torch.Tensor]
    action: torch.Tensor
    reward: torch.Tensor
    next_state: dict[str, torch.Tensor]
    done: torch.Tensor
    truncated: torch.Tensor
    complementary_info: dict[str, torch.Tensor | float | int] | None = None


def random_crop_vectorized(images: torch.Tensor, output_size: tuple) -> torch.Tensor:
    """
    Perform a per-image random crop over a batch of images in a vectorized way.
    (Same as shown previously.)
    """
    B, C, H, W = images.shape  # noqa: N806
    crop_h, crop_w = output_size

    if crop_h > H or crop_w > W:
        raise ValueError(
            f"Requested crop size ({crop_h}, {crop_w}) is bigger than the image size ({H}, {W})."
        )

    tops = torch.randint(0, H - crop_h + 1, (B,), device=images.device)
    lefts = torch.randint(0, W - crop_w + 1, (B,), device=images.device)

    rows = torch.arange(crop_h, device=images.device).unsqueeze(0) + tops.unsqueeze(1)
    cols = torch.arange(crop_w, device=images.device).unsqueeze(0) + lefts.unsqueeze(1)

    rows = rows.unsqueeze(2).expand(-1, -1, crop_w)  # (B, crop_h, crop_w)
    cols = cols.unsqueeze(1).expand(-1, crop_h, -1)  # (B, crop_h, crop_w)

    images_hwcn = images.permute(0, 2, 3, 1)  # (B, H, W, C)

    # Gather pixels
    cropped_hwcn = images_hwcn[torch.arange(B, device=images.device).view(B, 1, 1), rows, cols, :]
    # cropped_hwcn => (B, crop_h, crop_w, C)

    cropped = cropped_hwcn.permute(0, 3, 1, 2)  # (B, C, crop_h, crop_w)
    return cropped


def random_shift(images: torch.Tensor, pad: int = 4):
    """Vectorized random shift, imgs: (B,C,H,W), pad: #pixels"""
    _, _, h, w = images.shape
    images = F.pad(input=images, pad=(pad, pad, pad, pad), mode="replicate")
    return random_crop_vectorized(images=images, output_size=(h, w))


def shift_with_offsets(images: torch.Tensor, offsets: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Apply the same DrQ crop to every temporal slice of each sample."""
    shape = images.shape
    batch, channels, height, width = shape[0], *shape[-3:]
    slices = images.numel() // (batch * channels * height * width)
    flat = images.reshape(batch * slices, channels, height, width)
    if not flat.is_floating_point():
        flat = flat.float() / 255.0
    flat = F.pad(flat, (pad, pad, pad, pad), mode="replicate").permute(0, 2, 3, 1)
    offsets = offsets.repeat_interleave(slices, dim=0)
    rows = torch.arange(height, device=images.device)[None, :, None] + offsets[:, 0, None, None]
    cols = torch.arange(width, device=images.device)[None, None, :] + offsets[:, 1, None, None]
    indices = torch.arange(batch * slices, device=images.device)[:, None, None]
    return flat[indices, rows, cols].permute(0, 3, 1, 2).reshape(shape)


def assemble_history_windows(
    entries: Sequence[dict[str, torch.Tensor]],
    history_offsets: dict[str, list[int]],
    current_state: dict[str, torch.Tensor],
    action_dim: int,
) -> dict[str, torch.Tensor]:
    """Actor-side mirror of ReplayBuffer._gather_history.

    entries are the completed (state, action) steps of the current episode,
    oldest → newest, each value shaped (1, ...); the frame at lookback distance
    k is entries[-k]. Slots reaching past the oldest entry repeat it and are
    flagged True in the pad mask — same clamp + mask semantics as the
    learner-side gather. With no entries at all, state slots repeat the current
    state and action slots are zeros (padded either way).

    Returns {"history.{key}": (1, T_h, ...), "history.{key}_is_pad": (1, T_h) bool}.
    """
    reach = len(entries)
    windows = {}
    for key, offsets in history_offsets.items():
        slots = []
        for k in offsets:  # oldest → newest (offsets normalized descending)
            distance = min(k, reach)
            if distance > 0:
                value = entries[-distance][key]
            elif key == ACTION:
                value = torch.zeros(1, action_dim)
            else:
                value = current_state[key]
            slots.append(value)
        windows[f"history.{key}"] = torch.stack(slots, dim=1)
        windows[f"history.{key}_is_pad"] = torch.tensor([[k > reach for k in offsets]])
    return windows


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        device: str = "cuda:0",
        state_keys: Sequence[str] | None = None,
        image_augmentation_function: Callable | None = None,
        use_drq: bool = True,
        storage_device: str = "cpu",
        optimize_memory: bool = True,
        reward_normalization_constant: float = 1.0,
        terminal_failure_reward: float = -1.0,
        image_storage_dtype: str = IMAGE_STORAGE_DTYPE_BFLOAT16,
        image_storage_size: tuple[int, int] | None = None,
        history_offsets: dict[str, list[int]] | None = None,
    ):
        """
        Replay buffer for storing transitions.
        It will allocate tensors on the specified device, when the first transition is added.
        NOTE: If you encounter memory issues, you can try to use the `optimize_memory` flag to save memory or
        and use the `storage_device` flag to store the buffer on a different device.
        Args:
            capacity (int): Maximum number of transitions to store in the buffer.
            device (str): The device where the tensors will be moved when sampling ("cuda:0" or "cpu").
            state_keys (list[str]): The list of keys that appear in `state` and `next_state`.
            image_augmentation_function (Callable | None): A function that takes a batch of images
                and returns a batch of augmented images. If None, a default augmentation function is used.
            use_drq (bool): Whether to use the default DRQ image augmentation style, when sampling in the buffer.
            storage_device: The device (e.g. "cpu" or "cuda:0") where the data will be stored.
                Using "cpu" can help save GPU memory.
            optimize_memory (bool): If True, optimizes memory by not storing duplicate next_states when
                they can be derived from states. This is useful for large datasets where next_state[i] = state[i+1].
            image_storage_dtype: Dtype used for image observations in storage. "uint8" stores raw
                camera-like bytes and converts float [0, 1] inputs to [0, 255]; "bfloat16" preserves the
                previous normalized-float storage behavior.
            image_storage_size: Optional (height, width) resize applied before image storage. None keeps
                the input resolution.
            history_offsets: Optional map of state key → lookback distances in buffer steps
                (e.g. {"observation.state": [30, 60, 90, 120]}). When set, sample() emits
                "history.{key}" windows (oldest → newest) plus "history.{key}_is_pad" masks.
        """
        if capacity <= 0:
            raise ValueError("Capacity must be greater than 0.")

        self.capacity = capacity
        self.device = device
        self.storage_device = storage_device
        self.position = 0
        self.size = 0
        self.initialized = False
        self.optimize_memory = optimize_memory
        self.reward_normalization_constant = reward_normalization_constant
        self.terminal_failure_reward = terminal_failure_reward
        # ``episode`` preserves the legacy reward transform. ``subtask`` is a
        # critic-only view of the same replay: semantic subtask boundaries are
        # terminals, while physical episode boundaries still govern history.
        self.critic_reward_mode = "episode"
        self.critic_mistake_penalty = 0.0
        self.critic_bootstrap_subtasks = False
        self._warned_missing_subtask_critic_labels = False
        self.image_storage_dtype = self._normalize_image_storage_dtype(image_storage_dtype)
        self.image_storage_size = self._normalize_image_storage_size(image_storage_size)
        # Image/depth rows kept every N-th frame (memmap caches only; see from_cache).
        # Low-dim arrays stay dense, so action chunks / dones / history are unaffected.
        self.image_stride = 1
        self.history_offsets = self._normalize_history_offsets(history_offsets)
        self.future_image_offset = 0
        self.future_image_keys: tuple[str, ...] = ()
        self.require_valid_future_images = False
        self.include_next_state = True
        self.sample_mask: torch.Tensor | None = None
        self._lock = threading.Lock()

        # Track episode boundaries for memory optimization
        self.episode_ends = torch.zeros(capacity, dtype=torch.bool, device=storage_device)

        # If no state_keys provided, default to an empty list
        self.state_keys = state_keys if state_keys is not None else []

        self.image_augmentation_function = image_augmentation_function
        self._custom_image_augmentation = image_augmentation_function is not None

        if image_augmentation_function is None:
            base_function = functools.partial(random_shift, pad=4)
            self.image_augmentation_function = torch.compile(base_function)
        self.use_drq = use_drq

    def configure_critic_rewards(
        self, mode: str = "episode", mistake_penalty: float = 0.0, *, bootstrap_subtasks: bool = False
    ) -> None:
        """Select rewards, optionally continuing through subtask boundaries for AWR."""
        if mode not in {"episode", "subtask"}:
            raise ValueError(f"Unsupported critic_reward_mode {mode!r}; expected 'episode' or 'subtask'.")
        if mistake_penalty < 0:
            raise ValueError("critic_mistake_penalty must be a non-negative magnitude.")
        if bootstrap_subtasks and mode != "subtask":
            raise ValueError("Bootstrapping subtasks requires subtask rewards.")
        self.critic_reward_mode = mode
        self.critic_mistake_penalty = float(mistake_penalty)
        self.critic_bootstrap_subtasks = bool(bootstrap_subtasks)

    @staticmethod
    def _normalize_image_storage_dtype(dtype: str) -> str:
        normalized = str(dtype).lower()
        if normalized in {"bf16", "torch.bfloat16"}:
            normalized = IMAGE_STORAGE_DTYPE_BFLOAT16
        if normalized not in {IMAGE_STORAGE_DTYPE_BFLOAT16, IMAGE_STORAGE_DTYPE_UINT8}:
            raise ValueError(
                f"Unsupported image_storage_dtype={dtype!r}. "
                f"Expected '{IMAGE_STORAGE_DTYPE_UINT8}' or '{IMAGE_STORAGE_DTYPE_BFLOAT16}'."
            )
        return normalized

    @staticmethod
    def _normalize_image_storage_size(size: tuple[int, int] | Sequence[int] | None) -> tuple[int, int] | None:
        if size is None:
            return None
        if len(size) != 2:
            raise ValueError(f"image_storage_size must be (height, width) or None, got {size!r}")
        height, width = int(size[0]), int(size[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"image_storage_size values must be positive, got {size!r}")
        return height, width

    @staticmethod
    def _normalize_history_offsets(
        history_offsets: dict[str, list[int]] | None,
    ) -> dict[str, list[int]] | None:
        if not history_offsets:
            return None
        normalized = {}
        for key, offsets in history_offsets.items():
            offsets = sorted({int(o) for o in offsets}, reverse=True)  # oldest → newest
            if not offsets or offsets[-1] <= 0:
                raise ValueError(f"history_offsets[{key!r}] must be positive lookback distances, got {offsets}")
            normalized[key] = offsets
        return normalized

    @staticmethod
    def _is_image_key(key: str) -> bool:
        return key.startswith(OBS_IMAGE) or "images" in key

    @classmethod
    def _validate_history_stride(
        cls, history_offsets: dict[str, list[int]] | None, image_stride: int
    ) -> None:
        """Image/depth history lookback must land on stored rows: with image_stride > 1
        the cache holds image rows only for frames 0, stride, 2*stride, ..., so every
        offset on an image/depth key must be a multiple of the stride."""
        if image_stride <= 1 or not history_offsets:
            return
        for key, offsets in history_offsets.items():
            if not (cls._is_image_key(key) or key.startswith("depth.")):
                continue
            misaligned = [o for o in offsets if o % image_stride != 0]
            if misaligned:
                raise ValueError(
                    f"history offsets {misaligned} on {key!r} are not multiples of "
                    f"image_stride={image_stride}: those rows are not stored. Adjust "
                    f"memory.history_offsets_seconds (or history_window_seconds / "
                    f"history_num_samples) so every offset lands on the stride grid."
                )

    def _prepare_image_for_storage(self, tensor: torch.Tensor) -> torch.Tensor:
        # Check [0, 1] vs [0, 255] float scale BEFORE F_vision.resize: bilinear resize on [0, 1]
        # float32 overshoots 1.0 by 1-2 ULPs (e.g. 1.00000024) on saturated white pixels, which
        # previously skipped `* 255.0` and collapsed bright frames to {0, 1} black uint8s.
        is_unit_float = (
            tensor.is_floating_point()
            and (not tensor.numel() or float(tensor.detach().max().item()) <= 1.0 + 1e-3)
        )
        if self.image_storage_size is not None and tensor.shape[-2:] != self.image_storage_size:
            tensor = F_vision.resize(tensor, self.image_storage_size)

        if self.image_storage_dtype == IMAGE_STORAGE_DTYPE_UINT8:
            if tensor.dtype == torch.uint8:
                return tensor.to(device=self.storage_device)
            if tensor.is_floating_point():
                # LeRobot images are normally normalized to [0, 1]. Actor paths can occasionally
                # hand us byte-scale floats, so preserve those instead of multiplying twice.
                if is_unit_float:
                    tensor = tensor * 255.0
                return tensor.round().clamp(0, 255).to(dtype=torch.uint8, device=self.storage_device)
            return tensor.clamp(0, 255).to(dtype=torch.uint8, device=self.storage_device)

        if tensor.dtype == torch.uint8:
            tensor = tensor.to(torch.float32) / 255.0
        elif tensor.is_floating_point() and not is_unit_float:
            tensor = tensor / 255.0
        return tensor.clamp(0.0, 1.0).to(dtype=torch.bfloat16, device=self.storage_device)

    def _prepare_tensor_for_storage(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        if self._is_image_key(key):
            return self._prepare_image_for_storage(tensor)
        return tensor.to(dtype=torch.bfloat16, device=self.storage_device)

    def _prepare_state_for_storage(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: self._prepare_tensor_for_storage(key, value) for key, value in state.items()}

    def _prepare_action_for_storage(self, action: torch.Tensor) -> torch.Tensor:
        return action.to(dtype=torch.bfloat16, device=self.storage_device)

    def _prepare_complementary_info_for_storage(
        self, complementary_info: dict[str, torch.Tensor] | None
    ) -> dict[str, torch.Tensor | float | int] | None:
        if complementary_info is None:
            return None
        prepared = {}
        for key, value in complementary_info.items():
            if isinstance(value, torch.Tensor):
                # Depth rides through complementary_info but must stay lossless: bf16 has only
                # 8 mantissa bits and mangles raw uint16 depth. Keep its native dtype, mirroring
                # the offline memmap cache (which keeps depth raw uint16, no bf16 view).
                dtype = value.dtype if key.startswith("depth.") else torch.bfloat16
                prepared[key] = value.to(dtype=dtype, device=self.storage_device)
            else:
                prepared[key] = value
        return prepared

    def _initialize_storage(
        self,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        complementary_info: dict[str, torch.Tensor] | None = None,
    ):
        """Initialize the storage tensors based on the first transition."""
        # Determine shapes from the first transition
        state_shapes = {key: val.squeeze(0).shape for key, val in state.items()}
        action_shape = action.squeeze(0).shape

        # Pre-allocate tensors for storage
        self.states = {
            key: torch.empty(
                (self.capacity, *shape), dtype=state[key].dtype, device=self.storage_device)
            for key, shape in state_shapes.items()
        }
        self.actions = torch.empty((self.capacity, *action_shape), dtype=torch.bfloat16, device=self.storage_device)
        self.rewards = torch.empty((self.capacity,), dtype=torch.bfloat16, device=self.storage_device)

        if not self.optimize_memory:
            # Standard approach: store states and next_states separately
            self.next_states = {
                key: torch.empty((self.capacity, *shape), dtype=state[key].dtype, device=self.storage_device)
                for key, shape in state_shapes.items()
            }
        else:
            # Memory-optimized approach: don't allocate next_states buffer
            # Just create a reference to states for consistent API
            self.next_states = self.states  # Just a reference for API consistency

        self.dones = torch.empty((self.capacity,), dtype=torch.bool, device=self.storage_device)
        self.truncateds = torch.empty((self.capacity,), dtype=torch.bool, device=self.storage_device)

        # Initialize storage for complementary_info
        self.has_complementary_info = complementary_info is not None
        self.complementary_info_keys = []
        self.complementary_info = {}

        if self.has_complementary_info:
            self.complementary_info_keys = list(complementary_info.keys())
            # Pre-allocate tensors for each key in complementary_info
            for key, value in complementary_info.items():
                if isinstance(value, torch.Tensor):
                    value_shape = value.squeeze(0).shape
                    # Depth keeps its native (uint16) dtype — lossless, see
                    # _prepare_complementary_info_for_storage. Everything else stays bf16.
                    dtype = value.dtype if key.startswith("depth.") else torch.bfloat16
                    self.complementary_info[key] = torch.empty(
                        (self.capacity, *value_shape), dtype=dtype, device=self.storage_device
                    )
                elif isinstance(value, (int | float)):
                    # Handle scalar values similar to reward
                    self.complementary_info[key] = torch.empty((self.capacity,), dtype=torch.bfloat16, device=self.storage_device)
                else:
                    raise ValueError(f"Unsupported type {type(value)} for complementary_info[{key}]")

        self.initialized = True

    def __len__(self):
        return self.size

    def reset(self) -> None:
        """Clear the buffer without deallocating pre-allocated tensors."""
        with self._lock:
            self.position = 0
            self.size = 0

    def add(
        self,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        reward: float,
        next_state: dict[str, torch.Tensor] | None,
        done: bool,
        truncated: bool,
        complementary_info: dict[str, torch.Tensor] | None = None,
    ):
        """Saves a transition, ensuring tensors are stored on the designated storage device."""
        with self._lock:
            state = self._prepare_state_for_storage(state)
            action = self._prepare_action_for_storage(action)
            complementary_info = self._prepare_complementary_info_for_storage(complementary_info)
            if not self.optimize_memory:
                if next_state is None:
                    raise ValueError("next_state must be provided when optimize_memory=False")
                next_state = self._prepare_state_for_storage(next_state)

            # Initialize storage if this is the first transition
            if not self.initialized:
                self._initialize_storage(state=state, action=action, complementary_info=complementary_info)

            # Store the transition in pre-allocated tensors
            for key in self.states:
                self.states[key][self.position].copy_(state[key].squeeze(dim=0))

                if not self.optimize_memory:
                    # Only store next_states if not optimizing memory
                    self.next_states[key][self.position].copy_(next_state[key].squeeze(dim=0))

            self.actions[self.position].copy_(action.squeeze(0))
            self.rewards[self.position] = reward
            self.dones[self.position] = done
            self.truncateds[self.position] = truncated

            # Handle complementary_info if provided and storage is initialized
            if complementary_info is not None and self.has_complementary_info:
                for key in self.complementary_info_keys:
                    if key in complementary_info:
                        value = complementary_info[key]
                        if isinstance(value, torch.Tensor):
                            self.complementary_info[key][self.position].copy_(value.squeeze(dim=0))
                        elif isinstance(value, (int | float)):
                            self.complementary_info[key][self.position] = value

            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def materialize_metadata(
        self,
        episode_rows: list[dict],
        mistake_rows: list[dict],
        speed_rows: list[dict],
        precision_rows: list[dict] | None = None,
        contact_rows: list[dict] | None = None,
    ) -> None:
        """π0.7-style metadata columns from meta/episode_metadata.parquet +
        meta/mistakes.parquet + the speed table (REBOT_SPEED_TABLE; offline buffers;
        written by the annotation pass, lerobot/annotation; loaded via load_metadata_rows),
        plus the optional meta/precision.parquet and meta/contact.parquet.

        quality (1-5), precision (1-5) and contact (CONTACT_VOCAB code 0-14) broadcast
        per row (subtask segment, quality piece or precision window), speed (1-5) per
        frame-level speed run, mistake (boolean) per subtask window;
        row from_index/to_index are global dataset frame ranges (== buffer
        positions, as with summaries). -1 is the "no row covers this frame"
        sentinel for quality, speed, precision and contact; the prompt omits that
        clause rather than rendering it. precision and contact columns exist even
        without rows (all -1).
        """
        quality = torch.full((self.capacity,), -1.0, dtype=torch.bfloat16, device=self.storage_device)
        mistake = torch.zeros(self.capacity, dtype=torch.bfloat16, device=self.storage_device)
        speed = torch.full((self.capacity,), -1.0, dtype=torch.bfloat16, device=self.storage_device)
        precision = torch.full((self.capacity,), -1.0, dtype=torch.bfloat16, device=self.storage_device)
        contact = torch.full((self.capacity,), -1.0, dtype=torch.bfloat16, device=self.storage_device)
        for row in episode_rows:
            quality[row["from_index"] : min(int(row["to_index"]), self.size)] = float(row["quality"])
        for row in mistake_rows:
            if row["mistake"]:
                mistake[row["from_index"] : min(int(row["to_index"]), self.size)] = 1.0
        for row in speed_rows:
            speed[row["from_index"] : min(int(row["to_index"]), self.size)] = float(row["speed"])
        for row in precision_rows or ():
            precision[row["from_index"] : min(int(row["to_index"]), self.size)] = float(row["precision"])
        for row in contact_rows or ():
            contact[row["from_index"] : min(int(row["to_index"]), self.size)] = float(row["contact"])
        # Reward a mistake event once at its entry, not every annotated recovery
        # frame; its cost must not depend on the span's annotated duration.
        mistake_onset = torch.zeros_like(mistake)
        if self.size > 0:
            mistake_onset[0] = mistake[0]
        if self.size > 1:
            mistake_onset[1 : self.size] = mistake[1 : self.size] * (1.0 - mistake[: self.size - 1])
        self.complementary_info["metadata_quality"] = quality
        self.complementary_info["metadata_mistake"] = mistake
        self.complementary_info["metadata_speed"] = speed
        self.complementary_info["metadata_precision"] = precision
        self.complementary_info["metadata_contact"] = contact
        self.complementary_info["critic_mistake_onset"] = mistake_onset
        for key in (
            "metadata_quality",
            "metadata_mistake",
            "metadata_speed",
            "metadata_precision",
            "metadata_contact",
            "critic_mistake_onset",
        ):
            if key not in self.complementary_info_keys:
                self.complementary_info_keys.append(key)
        self.has_complementary_info = True

    def _gather_history(self, idx: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Assemble lookback windows for the sampled indices.

        Mirror of the next_state index math in sample(): history at distance k is
        states[idx - k]. A slot is invalid when the lookback crosses an episode
        boundary (done/truncated between idx-k and idx-1) or reaches past the
        oldest stored frame (index 0 while filling; the write head once the
        circular buffer is full). Invalid slots repeat the earliest valid frame
        of the current episode and are flagged True in the pad mask.

        The key "action" gathers from self.actions: every fill path stores one
        executed action per frame, so actions[idx - k] is what the robot did k
        steps ago. Keys starting with "depth." gather from complementary_info,
        where per-frame raw depth lives (uint16, preserved).

        Returns ({key: (B, T_h, ...)}, {key: (B, T_h) bool}), windows oldest → newest.
        """
        device = idx.device
        max_back = max(offsets[0] for offsets in self.history_offsets.values())
        back = torch.arange(1, max_back + 1, device=device)  # (M,)
        back_idx = (idx.unsqueeze(1) - back) % self.capacity  # (B, M)
        boundary = self.dones[back_idx] | self.truncateds[back_idx]
        crossed = torch.cummax(boundary.int(), dim=1).values.bool()  # (B, M)

        # Oldest stored frame: index 0 while filling, the write head once the circular buffer is full.
        oldest_distance = idx if self.size < self.capacity else (idx - self.position) % self.capacity
        invalid = crossed | (back.unsqueeze(0) > oldest_distance.unsqueeze(1))  # (B, M)
        reach = (~invalid).int().cumprod(dim=1).sum(dim=1)  # (B,) farthest usable lookback

        history = {}
        pad = {}
        stride = self.image_stride
        for key, offsets in self.history_offsets.items():
            offs = torch.tensor(offsets, device=device)  # (T_h,) oldest → newest
            dist = torch.minimum(offs.unsqueeze(0), reach.unsqueeze(1))  # (B, T_h)
            strided = stride > 1 and (self._is_image_key(key) or key.startswith("depth."))
            if strided:
                # Image/depth rows exist only every stride-th frame. Offsets are
                # validated multiples of the stride and sampled idx is stride-aligned,
                # so only clamped slots (dist == reach) can land off-grid: snap them
                # down to the nearest stored frame, still inside the episode.
                dist = dist - dist % stride
            gather_idx = (idx.unsqueeze(1) - dist) % self.capacity
            if key == ACTION:
                source = self.actions
            elif key.startswith("depth."):
                source = self.complementary_info[key]
            else:
                source = self.states[key]
            history[key] = source[gather_idx // stride if strided else gather_idx]
            pad[key] = offs.unsqueeze(0) > reach.unsqueeze(1)
        return history, pad

    def configure_future_images(
        self, offset: int | Sequence[int], keys: list[str], *, require_valid: bool = False
    ) -> None:
        """Enable future RGB sampling without changing the cache.

        One offset gives ``future.{key}`` as ``(B, C, H, W)``; a list of offsets gives ``(B, T, C, H, W)``, in the
        order of the list. When ``require_valid=True``, ``sample()`` rejects candidate indices whose future window
        crosses an episode boundary or reaches past buffered frames so every sampled row is valid.
        """
        offsets = [offset] if isinstance(offset, int) else list(offset)
        if not offsets or any(o < 1 or o % self.image_stride for o in offsets):
            raise ValueError("Future image offset must be positive and aligned to image_stride.")
        missing = [key for key in keys if key not in self.states]
        if missing or not keys:
            raise ValueError(f"Future image keys must name stored cameras; missing={missing}.")
        if self.use_drq and self._custom_image_augmentation:
            raise ValueError("Future visual loss supports default DrQ or use_drq=False, not custom augmentation.")
        self.future_image_offset = int(offset) if isinstance(offset, int) else offsets
        self.future_image_keys = tuple(keys)
        self.require_valid_future_images = bool(require_valid)

    def _future_images_valid(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        single = isinstance(self.future_image_offset, int)
        offsets = torch.tensor([self.future_image_offset] if single else self.future_image_offset, device=idx.device)
        offset = int(offsets.max())
        steps = torch.arange(offset, device=idx.device)
        path = (idx[:, None] + steps[None]) % self.capacity
        valid = ~(self.dones[path] | self.truncateds[path]).any(dim=1)
        remaining = (
            self.size - 1 - idx if self.size < self.capacity
            else (self.position - 1 - idx) % self.capacity
        )
        valid &= offset <= remaining
        return valid, offsets, single

    def set_sample_mask(self, mask: torch.Tensor | np.ndarray | Sequence[bool] | None) -> None:
        """Restrict randomly sampled anchor indices while keeping all frames stored for history/future windows."""
        with self._lock:
            if mask is None:
                self.sample_mask = None
                return
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.storage_device).reshape(-1)
            if len(mask_t) > self.capacity:
                raise ValueError(
                    f"sample_mask length ({len(mask_t)}) exceeds ReplayBuffer capacity ({self.capacity})."
                )
            full_mask = torch.zeros(self.capacity, dtype=torch.bool, device=self.storage_device)
            full_mask[: len(mask_t)] = mask_t
            self.sample_mask = full_mask

    def count_valid_anchors(self, action_chunk_size: int = 50) -> int:
        """Count stride-aligned anchor indices currently eligible to be drawn by ``sample()``."""
        if not self.initialized or self.size == 0:
            return 0
        with self._lock:
            high = max(0, self.size - 1) if self.optimize_memory and self.size < self.capacity else self.size
            if high <= 0:
                return 0
            stride = self.image_stride
            idx = torch.arange(0, high, stride, device=self.storage_device, dtype=torch.long)
            if len(idx) == 0:
                return 0
            if len(self.actions.shape) == 2 and action_chunk_size > 1:
                chunk_indices = (
                    idx.unsqueeze(1) + torch.arange(action_chunk_size - 1, device=self.storage_device)
                ) % self.capacity
                idx = idx[~self.dones[chunk_indices].any(dim=1)]
            if len(idx) > 0 and self.require_valid_future_images and self.future_image_offset:
                fut_valid, _, _ = self._future_images_valid(idx)
                idx = idx[fut_valid]
            if len(idx) > 0 and self.sample_mask is not None:
                idx = idx[self.sample_mask[idx]]
            return int(len(idx))

    def _gather_future_images(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        """Mask physical episode boundaries and the circular buffer's newest row."""
        valid, offsets, single = self._future_images_valid(idx)
        # Invalid targets carry the anchor, never a frame from another episode.
        endpoint = torch.where(valid[:, None], (idx[:, None] + offsets[None]) % self.capacity, idx[:, None])
        if single:
            endpoint = endpoint[:, 0]
        result = {"future_visual_valid": valid.to(self.device)}
        for key in self.future_image_keys:
            result[f"future.{key}"] = self.states[key][endpoint // self.image_stride].to(self.device)
            presence_key = f"camera_is_present.{key}"
            if presence_key in self.complementary_info:
                result[f"future.{presence_key}"] = self.complementary_info[presence_key][endpoint].to(self.device)
        return result

    def sample(self, batch_size: int, action_chunk_size: int = 50, *, indices=None) -> BatchTransition:
        """Sample random transitions, or collate explicit valid starts for calibration."""
        if not self.initialized:
            raise RuntimeError("Cannot sample from an empty buffer. Add transitions first.")

        with self._lock:
            batch_size = min(batch_size, self.size) if indices is None else batch_size
            high = max(0, self.size - 1) if self.optimize_memory and self.size < self.capacity else self.size

            stride = self.image_stride
            if stride > 1 and action_chunk_size % stride != 0:
                raise ValueError(
                    f"action_chunk_size={action_chunk_size} must be a multiple of "
                    f"image_stride={stride} so idx + chunk lands on a stored image row."
                )

            if indices is not None:
                idx = torch.as_tensor(indices, device=self.storage_device)
                if idx.ndim != 1 or len(idx) != batch_size or batch_size < 1:
                    raise ValueError("Explicit replay indices must match a positive batch size.")
                if idx.dtype not in (torch.int32, torch.int64):
                    raise ValueError("Explicit replay indices must be integers.")
                idx = idx.long()
                if bool(((idx < 0) | (idx >= high) | (idx % stride != 0)).any()):
                    raise ValueError("Explicit replay indices must be in range and image-stride aligned.")
                if self.actions.ndim == 2 and action_chunk_size > 1:
                    check = (idx[:, None] + torch.arange(action_chunk_size - 1, device=self.storage_device)) % self.capacity
                    if bool(self.dones[check].any()):
                        raise ValueError("Explicit replay action chunks cross a physical episode boundary.")
            else:
                valid_indices = []
                collected_count = 0
                max_retries = 200  # Safety hatch to prevent infinite loops
                attempts = 0

                # This while loop is to ensure frames are valid
                while collected_count < batch_size:
                    if attempts >= max_retries:
                        raise RuntimeError(
                            "Failed to sample enough valid chunks. Is action_chunk_size larger than your episodes?"
                        )
                    attempts += 1

                    # Only sample enough to fill the remaining needed batch size (times a safety factor)
                    remaining = batch_size - collected_count
                    if stride > 1:
                        # Images/depth exist only every stride-th frame: draw image-aligned
                        # starts so observations are exact (image row = idx // stride).
                        idx = stride * torch.randint(
                            low=0, high=(high + stride - 1) // stride, size=(4 * remaining,), device=self.storage_device
                        )
                    else:
                        idx = torch.randint(low=0, high=high, size=(4 * remaining,), device=self.storage_device)

                    if len(self.actions.shape) == 2 and action_chunk_size > 1:
                        # Use action_chunk_size - 1 if you don't want to check the final step's done flag
                        check_length = action_chunk_size - 1
                        chunk_indices = (
                            idx.unsqueeze(1) + torch.arange(check_length, device=self.storage_device)
                        ) % self.capacity

                        chunk_dones = self.dones[chunk_indices]
                        invalid_mask = chunk_dones.any(dim=1)
                        idx = idx[~invalid_mask]

                    if len(idx) > 0 and self.require_valid_future_images and self.future_image_offset:
                        fut_valid, _, _ = self._future_images_valid(idx)
                        idx = idx[fut_valid]

                    if len(idx) > 0 and self.sample_mask is not None:
                        idx = idx[self.sample_mask[idx]]

                    if len(idx) > 0:
                        valid_indices.append(idx)
                        collected_count += len(idx)

                # Concatenate all collected indices and slice exactly to batch_size
                idx = torch.cat(valid_indices)[:batch_size]

            # Identify image keys that need augmentation
            image_keys = [k for k in self.states if k.startswith(OBS_IMAGE)] if self.use_drq else []

            # Create batched state and next_state
            batch_state = {}
            batch_next_state = {}
            next_idx = (idx + action_chunk_size) % self.capacity
            if self.critic_bootstrap_subtasks:
                bootstrap_window = (idx[:, None] + torch.arange(
                    action_chunk_size, device=self.storage_device
                )) % self.capacity
                bootstrap_done = (self.dones[bootstrap_window] | self.truncateds[bootstrap_window]).any(dim=1)
                if self.optimize_memory:
                    remaining = (self.size - 1 - idx if self.size < self.capacity
                                 else (self.position - 1 - idx) % self.capacity)
                    bootstrap_done |= action_chunk_size > remaining
                    # Terminals use an ignored stand-in, never another episode or unfilled storage.
                    next_idx = torch.where(bootstrap_done, idx, next_idx)

            # First pass: load all state tensors to target device.
            # Image tensors hold one row per stride-th frame, so their row index is
            # idx // stride (exact: sampled idx and idx + chunk are stride-aligned).
            for key in self.states:
                row = idx // stride if self._is_image_key(key) else idx
                state_arr = self.states[key][row]
                batch_state[key] = state_arr.to(self.device)

                if self.include_next_state:
                    if not self.optimize_memory:
                        # Standard approach - load next_states directly
                        batch_next_state[key] = self.next_states[key][row].to(self.device)
                    else:
                        # Memory-optimized approach - get next_state from the next index
                        next_row = next_idx // stride if self._is_image_key(key) else next_idx
                        batch_next_state[key] = self.states[key][next_row].to(self.device)

            # Short-term memory: lookback windows for the configured keys
            if self.history_offsets is not None:
                history, pad = self._gather_history(idx)
                for key in history:
                    batch_state[f"history.{key}"] = history[key].to(self.device)
                    batch_state[f"history.{key}_is_pad"] = pad[key].to(self.device)

                if self.include_next_state:
                    # The critic target V(s') must see the same observation regime as
                    # V(s). The frozen target is a Polyak copy of a critic that is only
                    # ever *trained* on history-full inputs, so evaluating it on a
                    # history-free next_state puts it off-distribution and biases every
                    # non-terminal TD target (r + gamma * V_target(s')).
                    # next_state is the frame at idx + action_chunk_size -- the same
                    # index math the per-key loop above uses, and stride-aligned because
                    # action_chunk_size is a multiple of image_stride -- so its lookback
                    # is _gather_history at that index. Same reasoning as the
                    # next_depth.{key} columns emitted for complementary_info below.
                    next_hist_idx = next_idx
                    next_history, next_pad = self._gather_history(next_hist_idx)
                    for key in next_history:
                        batch_next_state[f"history.{key}"] = next_history[key].to(self.device)
                        batch_next_state[f"history.{key}_is_pad"] = next_pad[key].to(self.device)

            # Sample actions - handle both pre-chunked and single actions
            # Check if actions are already chunked (offline buffer: shape (N, chunk_size, action_dim))
            # or single actions that need chunking (online buffer: shape (N, action_dim))
            if len(self.actions.shape) == 3:
                batch_actions = self.actions[idx].to(self.device)
            elif action_chunk_size == 1:
                batch_actions = self.actions[idx].to(self.device)
            else:  # len(self.actions.shape) == 2 and action_chunk_size > 1
                chunk_indices = (
                    idx.unsqueeze(1) + torch.arange(action_chunk_size, device=self.storage_device)
                ) % self.capacity
                batch_actions = self.actions[chunk_indices].to(self.device)

            # Handle rewards and dones with lookahead awareness
            if len(self.actions.shape) == 2 and action_chunk_size > 1:
                lookahead_window = (
                    idx.unsqueeze(1) + torch.arange(action_chunk_size, device=self.storage_device)
                ) % self.capacity
                lookahead_window = lookahead_window + action_chunk_size
                lookahead_window = torch.clamp(lookahead_window, max=self.size - 1)

                batch_rewards = self.rewards[lookahead_window].max(dim=1)[0].to(self.device)
                batch_dones = self.dones[lookahead_window].any(dim=1).float().to(self.device)
            else:
                batch_rewards = self.rewards[idx].to(self.device)
                batch_dones = self.dones[idx].to(self.device).float()

            batch_truncateds = self.truncateds[idx].to(self.device).float()

            # Sample complementary_info if available
            batch_complementary_info = None
            if self.has_complementary_info:
                batch_complementary_info = {}
                # Depth for the critic target V(s'): next_state is derived at sample time
                # (optimize_memory), so its depth is the same column at the same next_idx.
                # Emitted as next_depth.{key} so online/offline batches concatenate symmetrically.
                depth_next_idx = (next_idx if self.optimize_memory else None) if self.include_next_state else None
                for key in self.complementary_info_keys:
                    row = idx // stride if key.startswith("depth.") else idx
                    batch_complementary_info[key] = self.complementary_info[key][row].to(self.device)
                    if depth_next_idx is not None and key.startswith("depth."):
                        batch_complementary_info[f"next_{key}"] = self.complementary_info[key][
                            depth_next_idx // stride
                        ].to(self.device)

            if self.future_image_offset:
                if batch_complementary_info is None:
                    batch_complementary_info = {}
                batch_complementary_info.update(self._gather_future_images(idx))

        # Image augmentation operates only on local batch_state/batch_next_state
        # tensors -- safe to do outside the lock.
        if self.use_drq and image_keys and self.future_image_offset:
            for key in image_keys:
                offsets = torch.randint(9, (batch_size, 2), device=batch_state[key].device)
                for container, field in (
                    (batch_state, key), (batch_next_state, key),
                    (batch_state, f"history.{key}"), (batch_next_state, f"history.{key}"),
                    (batch_complementary_info, f"future.{key}"),
                ):
                    if container is not None and field in container:
                        container[field] = shift_with_offsets(container[field], offsets)
        elif self.use_drq and image_keys:
            all_images = []
            for key in image_keys:
                all_images.append(batch_state[key])
                if self.include_next_state:
                    all_images.append(batch_next_state[key])

            all_images_tensor = torch.cat(all_images, dim=0)
            if not all_images_tensor.is_floating_point():
                all_images_tensor = all_images_tensor.to(torch.float32) / 255.0
            augmented_images = self.image_augmentation_function(all_images_tensor)

            step_mult = 2 if self.include_next_state else 1
            for i, key in enumerate(image_keys):
                batch_state[key] = augmented_images[i * step_mult * batch_size : (i * step_mult + 1) * batch_size]
                if self.include_next_state:
                    batch_next_state[key] = augmented_images[(i * 2 + 1) * batch_size : (i + 1) * 2 * batch_size]

        # Apply reward transformation outside the lock (works on local batch tensors).
        # Legacy critic training terminates at semantic boundaries. AWR can instead
        # continue to the chunk successor, terminating only at physical episode ends
        # or the end of available replay. Stored episode markers are never changed.
        subtask_terminal = None
        if self.critic_reward_mode == "subtask":
            subtask_terminal = self.complementary_info.get("critic_subtask_terminal")

        if subtask_terminal is not None or self.critic_bootstrap_subtasks:
            if self.critic_bootstrap_subtasks:
                critic_window = bootstrap_window
                batch_dones = bootstrap_done.to(self.device).float()
            else:
                critic_window = idx.unsqueeze(1) + torch.arange(action_chunk_size, device=self.storage_device)
                critic_window = torch.clamp(critic_window, max=self.size - 1)
                boundary_mask = subtask_terminal[critic_window].bool().any(dim=1).to(self.device)
                episode_mask = self.dones[critic_window].any(dim=1).to(self.device)
                batch_dones = (boundary_mask | episode_mask).float()

            # Keep reward arithmetic in float32: bf16 rounds -1/12 below the
            # unpenalized baseline and falsely flags ordinary steps as mistakes.
            reward_dtype = torch.float32 if self.critic_bootstrap_subtasks else batch_rewards.dtype
            new_rewards = torch.full_like(batch_rewards, -1.0, dtype=reward_dtype)
            new_rewards[batch_dones > 0.5] = 0.0
            mistake_onset = self.complementary_info.get("critic_mistake_onset")
            if mistake_onset is not None and self.critic_mistake_penalty > 0:
                mistake_mask = mistake_onset[critic_window].bool().any(dim=1).to(self.device)
                new_rewards[mistake_mask] -= self.critic_mistake_penalty
            batch_rewards = new_rewards / self.reward_normalization_constant
        else:
            if self.critic_reward_mode == "subtask" and not self._warned_missing_subtask_critic_labels:
                logger.warning(
                    "Subtask critic requested but this replay buffer has no subtask terminals; "
                    "falling back to episode rewards."
                )
                self._warned_missing_subtask_critic_labels = True
            new_rewards = torch.full_like(batch_rewards, -1.0)
            # Success case: Done and Reward=1 -> 0
            success_mask = (batch_dones > 0.5) & (batch_rewards > 0.5)
            new_rewards[success_mask] = 0.0
            # Failure case: Done and Reward=0 -> terminal_failure_reward
            failure_mask = (batch_dones > 0.5) & (batch_rewards < 0.5)
            new_rewards[failure_mask] = self.terminal_failure_reward
            batch_rewards = new_rewards / self.reward_normalization_constant

        return BatchTransition(
            state=batch_state,
            action=batch_actions,
            reward=batch_rewards,
            next_state=batch_next_state,
            done=batch_dones,
            truncated=batch_truncateds,
            complementary_info=batch_complementary_info,
        )

    def get_iterator(
        self,
        batch_size: int,
        async_prefetch: bool = True,
        queue_size: int = 2,
        action_chunk_size: int = 50,
    ):
        """
        Creates an infinite iterator that yields batches of transitions.
        Will automatically restart when internal iterator is exhausted.

        Args:
            batch_size (int): Size of batches to sample
            async_prefetch (bool): Whether to use asynchronous prefetching with threads (default: True)
            queue_size (int): Number of batches to prefetch (default: 2)
            action_chunk_size (int): Number of future actions to sample (default: 50)

        Yields:
            BatchTransition: Batched transitions
        """
        while True:  # Create an infinite loop
            if async_prefetch:
                # Get the standard iterator
                iterator = self._get_async_iterator(queue_size=queue_size, batch_size=batch_size, action_chunk_size=action_chunk_size)
            else:
                iterator = self._get_naive_iterator(batch_size=batch_size, queue_size=queue_size, action_chunk_size=action_chunk_size)

            # Yield all items from the iterator
            with suppress(StopIteration):
                yield from iterator

    def _get_async_iterator(self, batch_size: int, queue_size: int = 2, action_chunk_size: int = 50):
        """
        Create an iterator that continuously yields prefetched batches in a
        background thread. The design is intentionally simple and avoids busy
        waiting / complex state management.

        Args:
            batch_size (int): Size of batches to sample.
            queue_size (int): Maximum number of prefetched batches to keep in
                memory.
            action_chunk_size (int): Number of future actions to sample.

        Yields:
            BatchTransition: A batch sampled from the replay buffer.
        """
        import queue
        import threading

        data_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        shutdown_event = threading.Event()
        producer_errors: list[Exception] = []

        def producer() -> None:
            """Continuously put sampled batches into the queue until shutdown."""
            try:
                while not shutdown_event.is_set():
                    batch = self.sample(batch_size, action_chunk_size=action_chunk_size)
                    # Keep the sampled batch while the queue is full. Resampling on
                    # every timeout wastes CPU and pounds memmaps whenever training is
                    # slower than the producer (or another source has failed).
                    while not shutdown_event.is_set():
                        try:
                            data_queue.put(batch, block=True, timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:
                # A producer exception must reach the consumer. Previously it was
                # discarded, leaving next(iterator) blocked forever on an empty queue.
                producer_errors.append(exc)
                shutdown_event.set()

        producer_thread = threading.Thread(target=producer, daemon=True, name="replay-prefetch")
        producer_thread.start()

        try:
            while True:
                if producer_errors:
                    raise RuntimeError("Replay-buffer prefetch failed.") from producer_errors[0]
                try:
                    yield data_queue.get(block=True, timeout=0.5)
                except queue.Empty:
                    if producer_errors:
                        raise RuntimeError("Replay-buffer prefetch failed.") from producer_errors[0]
                    if not producer_thread.is_alive():
                        raise RuntimeError("Replay-buffer prefetch thread stopped unexpectedly.")
        finally:
            shutdown_event.set()
            # Drain the queue quickly to help the thread exit if it's blocked on `put`.
            while not data_queue.empty():
                _ = data_queue.get_nowait()
            # Give the producer thread a bit of time to finish.
            producer_thread.join(timeout=1.0)

    def _get_naive_iterator(self, batch_size: int, queue_size: int = 2, action_chunk_size: int = 50):
        """
        Creates a simple non-threaded iterator that yields batches.

        Args:
            batch_size (int): Size of batches to sample
            queue_size (int): Number of initial batches to prefetch
            action_chunk_size (int): Number of future actions to sample

        Yields:
            BatchTransition: Batch transitions
        """
        import collections

        queue = collections.deque()

        def enqueue(n):
            for _ in range(n):
                data = self.sample(batch_size, action_chunk_size=action_chunk_size)
                queue.append(data)

        enqueue(queue_size)
        while queue:
            yield queue.popleft()
            enqueue(1)

    @classmethod
    def from_cache(
        cls,
        cache_dir: str | Path,
        device: str = "cuda:0",
        image_augmentation_function: Callable | None = None,
        use_drq: bool = True,
        reward_normalization_constant: float = 1.0,
        terminal_failure_reward: float = -1.0,
        inject_complementary_info: dict | None = None,
        history_offsets: dict[str, list[int]] | None = None,
    ) -> "ReplayBuffer":
        """
        Load a ReplayBuffer from pre-decoded memmap cache files.

        Image data stays memory-mapped (OS pages in on demand), while
        non-image data is loaded into RAM (small enough to fit easily).
        """
        cache_dir = Path(cache_dir)
        meta_path = cache_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No metadata.json in {cache_dir}")

        with open(meta_path) as f:
            meta = json.load(f)

        num_transitions = meta["num_transitions"]
        state_keys = meta["state_keys"]
        image_keys = meta["image_keys"]
        non_image_state_keys = meta["non_image_state_keys"]
        image_storage_dtype = meta.get("image_storage_dtype", IMAGE_STORAGE_DTYPE_BFLOAT16)
        image_storage_size = meta.get("image_storage_size", meta.get("image_size", [224, 224]))
        image_stride = int(meta.get("image_stride", 1))
        # Builder writes image/depth rows for frames 0, stride, 2*stride, ...
        image_rows = (num_transitions + image_stride - 1) // image_stride

        cls._validate_history_stride(history_offsets, image_stride)

        logger.info(
            f"Loading buffer cache from {cache_dir} ({num_transitions} transitions, image_stride={image_stride})"
        )

        replay_buffer = cls(
            capacity=num_transitions,
            device=device,
            state_keys=state_keys,
            image_augmentation_function=image_augmentation_function,
            use_drq=use_drq,
            storage_device="cpu",
            optimize_memory=True,
            reward_normalization_constant=reward_normalization_constant,
            terminal_failure_reward=terminal_failure_reward,
            image_storage_dtype=image_storage_dtype,
            image_storage_size=image_storage_size,
            history_offsets=history_offsets,
        )

        def _sanitize(key: str) -> str:
            return key.replace("/", "_")

        def _load_memmap(
            key: str, shape: tuple, as_torch_dtype: torch.dtype | None = None, rows: int | None = None
        ) -> torch.Tensor:
            safe_key = _sanitize(key)
            bin_path = cache_dir / f"{safe_key}.bin"
            dtype_str = meta["dtypes"][safe_key]
            np_dtype = np.dtype(dtype_str)
            count = num_transitions if rows is None else rows
            full_shape = tuple([count] + meta["shapes"][safe_key]) if meta["shapes"][safe_key] else (count,)
            mm = np.memmap(str(bin_path), dtype=np_dtype, mode="c", shape=full_shape)
            t = torch.from_numpy(mm)
            if as_torch_dtype is not None and np_dtype == np.uint16:
                t = t.view(as_torch_dtype)
            return t

        def _load_small(key: str, clone: bool = True, as_torch_dtype: torch.dtype | None = None) -> torch.Tensor:
            t = _load_memmap(key, (), as_torch_dtype=as_torch_dtype)
            return t.clone() if clone else t

        def _bf16_view_if_uint16(key: str) -> torch.dtype | None:
            return torch.bfloat16 if np.dtype(meta["dtypes"][_sanitize(key)]) == np.uint16 else None

        # Image keys: keep as memmap-backed tensors. uint8 caches load as uint8; old bf16
        # caches are stored as uint16 and viewed back as torch.bfloat16.
        replay_buffer.states = {}
        for key in image_keys:
            replay_buffer.states[key] = _load_memmap(
                key, (), as_torch_dtype=_bf16_view_if_uint16(key), rows=image_rows
            )
            logger.info(f"  {key}: memmap {replay_buffer.states[key].shape} {replay_buffer.states[key].dtype}")

        # Row patches: a cache re-keyed from another by hardlinks cannot change bytes on
        # disk without changing the source too, so corrected rows live in small side
        # files (or are zero) and are copied into the copy-on-write mapping here. Every
        # patched row becomes a private page of this process: rows * row_bytes of RSS.
        for key, patches in (meta.get("row_patches") or {}).items():
            safe_key = _sanitize(key)
            np_dtype = np.dtype(meta["dtypes"][safe_key])
            target = replay_buffer.states[key]
            view = target.view(torch.uint16) if target.dtype == torch.bfloat16 else target
            rows_np = view.numpy()
            for patch in patches:
                start, rows = int(patch["start_row"]), int(patch["rows"])
                if patch.get("zero"):
                    rows_np[start : start + rows] = 0
                    logger.info(f"  {key}: rows [{start}, {start + rows}) zeroed")
                    continue
                source = np.memmap(
                    str(cache_dir / patch["file"]),
                    dtype=np_dtype,
                    mode="r",
                    shape=(rows, *meta["shapes"][safe_key]),
                )
                rows_np[start : start + rows] = source
                logger.info(f"  {key}: rows [{start}, {start + rows}) patched from {patch['file']}")

        # Non-image state: small, clone into RAM
        for key in non_image_state_keys:
            replay_buffer.states[key] = _load_small(key, clone=True, as_torch_dtype=torch.bfloat16)
            logger.info(f"  {key}: RAM {replay_buffer.states[key].shape}")

        # optimize_memory=True: next_states is just a reference
        replay_buffer.next_states = replay_buffer.states

        # Actions, rewards, dones -- small, load into RAM
        replay_buffer.actions = _load_small("actions", clone=True, as_torch_dtype=torch.bfloat16)
        replay_buffer.rewards = _load_small("rewards", clone=True, as_torch_dtype=torch.bfloat16)
        replay_buffer.dones = _load_small("dones", clone=True).to(torch.bool)
        replay_buffer.truncateds = _load_small("truncateds", clone=True).to(torch.bool)
        replay_buffer.episode_ends = _load_small("episode_ends", clone=True).to(torch.bool)

        # Complementary info
        comp_keys = meta.get("complementary_info_keys", [])
        all_comp_keys = []
        for k in comp_keys:
            safe = _sanitize(f"complementary_info.{k}")
            if (cache_dir / f"{safe}.bin").exists():
                all_comp_keys.append(k)

        replay_buffer.has_complementary_info = len(all_comp_keys) > 0
        replay_buffer.complementary_info_keys = list(all_comp_keys)
        replay_buffer.complementary_info = {}

        for k in all_comp_keys:
            full_key = f"complementary_info.{k}"
            replay_buffer.complementary_info[k] = _load_small(
                full_key, clone=True, as_torch_dtype=torch.bfloat16
            )
            logger.info(f"  complementary_info.{k}: {replay_buffer.complementary_info[k].shape}")

        # Depth sidecar: surfaced through complementary_info but kept RAW uint16 (no bf16 view) and
        # memmap-backed (large, like images). The point-map builder consumes raw metric depth downstream.
        for k in meta.get("depth_keys", []):
            full_key = f"depth.{k}"
            if not (cache_dir / f"{_sanitize(full_key)}.bin").exists():
                continue
            replay_buffer.complementary_info[full_key] = _load_memmap(
                full_key, (), as_torch_dtype=None, rows=image_rows
            )
            replay_buffer.complementary_info_keys.append(full_key)
            replay_buffer.has_complementary_info = True
            logger.info(
                f"  depth {full_key}: memmap {replay_buffer.complementary_info[full_key].shape} "
                f"{replay_buffer.complementary_info[full_key].dtype}"
            )

        replay_buffer.image_stride = image_stride
        # Where this payload came from. A later startup probe (ReBot cache reuse) needs
        # the directory, and rediscovering it by fingerprint would re-derive what is
        # already known here.
        replay_buffer.cache_dir = cache_dir
        replay_buffer.size = num_transitions
        replay_buffer.position = num_transitions % replay_buffer.capacity
        replay_buffer.initialized = True

        logger.info(f"Buffer loaded from cache: {num_transitions} transitions, memmap images, RAM non-image data")
        return replay_buffer

    @staticmethod
    def _dataset_fingerprint(
        dataset: LeRobotDataset,
        state_keys: Sequence[str] | None = None,
        image_storage_dtype: str = IMAGE_STORAGE_DTYPE_BFLOAT16,
        image_storage_size: tuple[int, int] | Sequence[int] | None = (224, 224),
        image_stride: int = 1,
    ) -> str:
        """Hash dataset identity plus replay-cache storage semantics."""
        storage_size = ReplayBuffer._normalize_image_storage_size(image_storage_size)
        key_payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "dataset_root": str(dataset.root),
            "total_frames": int(dataset.meta.total_frames),
            "total_episodes": int(dataset.meta.total_episodes),
            "state_keys": sorted(str(k) for k in state_keys) if state_keys is not None else None,
            "image_storage_dtype": ReplayBuffer._normalize_image_storage_dtype(image_storage_dtype),
            "image_storage_size": list(storage_size) if storage_size is not None else None,
        }
        # Only fingerprinted when != 1 so dense caches built before this field keep their hash.
        if image_stride != 1:
            key_payload["image_stride"] = int(image_stride)
        key = json.dumps(key_payload, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    @staticmethod
    def _legacy_dataset_fingerprint(dataset: LeRobotDataset) -> str:
        key = f"{dataset.root}|{dataset.meta.total_frames}|{dataset.meta.total_episodes}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    @classmethod
    def find_cache(
        cls,
        dataset: LeRobotDataset,
        cache_dir: str | Path,
        state_keys: Sequence[str] | None = None,
        image_storage_dtype: str = IMAGE_STORAGE_DTYPE_BFLOAT16,
        image_storage_size: tuple[int, int] | Sequence[int] | None = (224, 224),
        image_stride: int = 1,
    ) -> Path | None:
        """Check if a valid cache exists for this dataset and image storage spec."""
        cache_dir = Path(cache_dir)
        fingerprint = cls._dataset_fingerprint(
            dataset,
            state_keys=state_keys,
            image_storage_dtype=image_storage_dtype,
            image_storage_size=image_storage_size,
            image_stride=image_stride,
        )
        candidates = [cache_dir / fingerprint]

        # Backward-compatible lookup for old 224/bf16 caches produced before storage settings
        # were part of the fingerprint.
        storage_size = cls._normalize_image_storage_size(image_storage_size)
        if (
            cls._normalize_image_storage_dtype(image_storage_dtype) == IMAGE_STORAGE_DTYPE_BFLOAT16
            and storage_size == (224, 224)
        ):
            candidates.append(cache_dir / cls._legacy_dataset_fingerprint(dataset))

        for candidate in candidates:
            meta_path = candidate / "metadata.json"
            if not meta_path.exists():
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            if meta.get("fingerprint") not in {fingerprint, cls._legacy_dataset_fingerprint(dataset)}:
                continue
            if meta.get("num_transitions", 0) == 0:
                continue
            meta_dtype = meta.get("image_storage_dtype", IMAGE_STORAGE_DTYPE_BFLOAT16)
            meta_size = meta.get("image_storage_size", meta.get("image_size", [224, 224]))
            if cls._normalize_image_storage_dtype(meta_dtype) != cls._normalize_image_storage_dtype(image_storage_dtype):
                continue
            if cls._normalize_image_storage_size(meta_size) != storage_size:
                continue
            if int(meta.get("image_stride", 1)) != int(image_stride):
                continue
            return candidate
        return None

    @classmethod
    def from_lerobot_dataset(
        cls,
        lerobot_dataset: LeRobotDataset,
        device: str = "cuda:0",
        state_keys: Sequence[str] | None = None,
        capacity: int | None = None,
        image_augmentation_function: Callable | None = None,
        use_drq: bool = True,
        storage_device: str = "cpu",
        optimize_memory: bool = False,
        reward_normalization_constant: float = 1.0,
        terminal_failure_reward: float = -1.0,
        inject_complementary_info: dict | None = None,
        cache_dir: str | Path | None = None,
        image_storage_dtype: str = IMAGE_STORAGE_DTYPE_BFLOAT16,
        image_storage_size: tuple[int, int] | None = (224, 224),
        image_stride: int = 1,
        history_offsets: dict[str, list[int]] | None = None,
        chunked_actions: str = "reject",
        num_workers: int | None = None,
    ) -> "ReplayBuffer":
        """
        Convert a LeRobotDataset into a ReplayBuffer.

        Args:
            lerobot_dataset (LeRobotDataset): The dataset to convert.
            device (str): The device for sampling tensors. Defaults to "cuda:0".
            state_keys (Sequence[str] | None): The list of keys that appear in `state` and `next_state`.
            capacity (int | None): Buffer capacity. If None, uses dataset length.
            action_mask (Sequence[int] | None): Indices of action dimensions to keep.
            image_augmentation_function (Callable | None): Function for image augmentation.
                If None, uses default random shift with pad=4.
            use_drq (bool): Whether to use DrQ image augmentation when sampling.
            storage_device (str): Device for storing tensor data. Using "cpu" saves GPU memory.
            optimize_memory (bool): If True, reduces memory usage by not duplicating state data.
            chunked_actions: "reject" (default) refuses a pre-chunked action column rather
                than silently keeping only its first timestep; "first" restores the old
                truncating behaviour.

        Returns:
            ReplayBuffer: The replay buffer with dataset transitions.
        """
        # Check for memmap cache before doing the expensive video decode
        if cache_dir is not None:
            cached = cls.find_cache(
                lerobot_dataset,
                cache_dir,
                state_keys=state_keys,
                image_storage_dtype=image_storage_dtype,
                image_storage_size=image_storage_size,
                image_stride=image_stride,
            )
            if cached is not None:
                logger.info(f"Found memmap cache at {cached}, loading from disk...")
                return cls.from_cache(
                    cache_dir=cached,
                    device=device,
                    image_augmentation_function=image_augmentation_function,
                    use_drq=use_drq,
                    reward_normalization_constant=reward_normalization_constant,
                    terminal_failure_reward=terminal_failure_reward,
                    inject_complementary_info=inject_complementary_info,
                    history_offsets=history_offsets,
                )
            else:
                logger.info(f"No valid cache found in {cache_dir}, falling back to video decode")

        if image_stride != 1:
            # The in-RAM decode path below stores every frame; at the dataset sizes that
            # motivate a stride, silently falling back would OOM. Fail loudly instead.
            raise RuntimeError(
                f"image_stride={image_stride} requires a memmap cache and none matched under "
                f"{cache_dir!r}. Build one: lerobot_memmap_buffer_cache.py --image-stride {image_stride}"
            )

        if capacity is None:
            capacity = len(lerobot_dataset)

        if capacity < len(lerobot_dataset):
            raise ValueError(
                "The capacity of the ReplayBuffer must be greater than or equal to the length of the LeRobotDataset."
            )

        # Create replay buffer with image augmentation and DrQ settings
        replay_buffer = cls(
            capacity=capacity,
            device=device,
            state_keys=state_keys,
            image_augmentation_function=image_augmentation_function,
            use_drq=use_drq,
            storage_device=storage_device,
            optimize_memory=optimize_memory,
            reward_normalization_constant=reward_normalization_constant,
            terminal_failure_reward=terminal_failure_reward,
            image_storage_dtype=image_storage_dtype,
            image_storage_size=image_storage_size,
            history_offsets=history_offsets,
        )

        # Process dataset transitions one at a time to save memory
        transition_generator = cls._lerobotdataset_to_transitions_generator(
            dataset=lerobot_dataset,
            state_keys=state_keys,
            inject_complementary_info=inject_complementary_info,
            chunked_actions=chunked_actions,
            num_workers=num_workers,
        )

        # Get first transition for initialization
        first_transition = next(transition_generator, None)

        if first_transition is not None:
            replay_buffer.add(
                state=first_transition["state"],
                action=first_transition[ACTION],
                reward=first_transition["reward"],
                next_state=first_transition["next_state"],
                done=first_transition["done"],
                truncated=False,
                complementary_info=first_transition.get("complementary_info", None),
            )

        # Process remaining transitions one at a time. Storage dtype/resize policy is centralized
        # in ReplayBuffer.add(), so online and offline data use the same conversion path.
        for _i, data in enumerate(transition_generator):
            replay_buffer.add(
                state=data["state"],
                action=data[ACTION],
                reward=data["reward"],
                next_state=data["next_state"],
                done=data["done"],
                truncated=False,  # NOTE: Truncation are not supported yet in lerobot dataset
                complementary_info=data.get("complementary_info", None),
            )

        return replay_buffer

    def to_lerobot_dataset(
        self,
        repo_id: str,
        fps=1,
        root=None,
        task_name="from_replay_buffer",
    ) -> LeRobotDataset:
        """
        Converts all transitions in this ReplayBuffer into a single LeRobotDataset object.
        """
        if self.size == 0:
            raise ValueError("The replay buffer is empty. Cannot convert to a dataset.")

        # Create features dictionary for the dataset
        features = {
            "index": {"dtype": "int64", "shape": [1]},  # global index across episodes
            "episode_index": {"dtype": "int64", "shape": [1]},  # which episode
            "frame_index": {"dtype": "int64", "shape": [1]},  # index inside an episode
            "timestamp": {"dtype": "float32", "shape": [1]},  # for now we store dummy
            "task_index": {"dtype": "int64", "shape": [1]},
        }

        # Add "action"
        sample_action = self.actions[0]
        act_info = infer_feature_info(t=sample_action, name=ACTION)
        features[ACTION] = act_info

        # Add "reward" and "done"
        features[REWARD] = {"dtype": "float32", "shape": (1,)}
        features[DONE] = {"dtype": "bool", "shape": (1,)}

        # Add state keys
        for key in self.states:
            sample_val = self.states[key][0]
            f_info = infer_feature_info(t=sample_val, name=key)
            features[key] = f_info

        # Add complementary_info keys if available
        if self.has_complementary_info:
            for key in self.complementary_info_keys:
                sample_val = self.complementary_info[key][0]
                if isinstance(sample_val, torch.Tensor) and sample_val.ndim == 0:
                    sample_val = sample_val.unsqueeze(0)
                f_info = infer_feature_info(t=sample_val, name=f"complementary_info.{key}")
                features[f"complementary_info.{key}"] = f_info

        # Create an empty LeRobotDataset
        lerobot_dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            root=root,
            robot_type=None,
            features=features,
            use_videos=True,
        )

        # Start writing images if needed
        lerobot_dataset.writer.start_image_writer(num_processes=0, num_threads=3)

        # Convert transitions into episodes and frames

        for idx in range(self.size):
            actual_idx = (self.position - self.size + idx) % self.capacity

            frame_dict = {}

            # Fill the data for state keys
            for key in self.states:
                frame_dict[key] = self.states[key][actual_idx].cpu()

            # Fill action, reward, done
            frame_dict[ACTION] = self.actions[actual_idx].cpu()
            frame_dict[REWARD] = torch.tensor([self.rewards[actual_idx]], dtype=torch.float32).cpu()
            frame_dict[DONE] = torch.tensor([self.dones[actual_idx]], dtype=torch.bool).cpu()
            frame_dict["task"] = task_name

            # Add complementary_info if available
            if self.has_complementary_info:
                for key in self.complementary_info_keys:
                    val = self.complementary_info[key][actual_idx]
                    # Convert tensors to CPU
                    if isinstance(val, torch.Tensor):
                        if val.ndim == 0:
                            val = val.unsqueeze(0)
                        frame_dict[f"complementary_info.{key}"] = val.cpu()
                    # Non-tensor values can be used directly
                    else:
                        frame_dict[f"complementary_info.{key}"] = val

            # Add to the dataset's buffer
            lerobot_dataset.add_frame(frame_dict)

            # If we reached an episode boundary, call save_episode, reset counters
            if self.dones[actual_idx] or self.truncateds[actual_idx]:
                lerobot_dataset.save_episode()

        # Save any remaining frames in the buffer
        if lerobot_dataset.has_pending_frames():
            lerobot_dataset.save_episode()

        lerobot_dataset.writer.stop_image_writer()
        lerobot_dataset.finalize()

        return lerobot_dataset

    @staticmethod
    def _lerobotdataset_to_transitions_generator(
        dataset: LeRobotDataset,
        state_keys: Sequence[str] | None = None,
        inject_complementary_info: dict | None = None,
        chunked_actions: str = "reject",
        num_workers: int | None = None,
    ):
        """
        Generator version that yields RL transitions one at a time to save memory.

        Args:
            dataset (LeRobotDataset): The dataset to convert.
            state_keys (Sequence[str] | None): The dataset keys to include in 'state' and 'next_state'.
            chunked_actions: what to do with a pre-chunked action column. "reject" (default)
                raises; "first" keeps action[0] and discards the rest, the historical
                behaviour, which must now be opted into.

        Yields:
            Transition: One transition at a time.
        """
        if state_keys is None:
            raise ValueError("State keys must be provided when converting LeRobotDataset to Transitions.")
        if chunked_actions not in {"reject", "first"}:
            raise ValueError(f"chunked_actions must be 'reject' or 'first', got {chunked_actions!r}.")

        num_frames = len(dataset)
        if num_frames == 0:
            return

        # Check if the dataset has "next.done" key
        sample = dataset[0]
        has_done_key = DONE in sample

        # Check for complementary_info keys
        complementary_info_keys = [key for key in sample if key.startswith("complementary_info.")]
        if "subtask_index" in sample:
            complementary_info_keys.append("subtask_index")

        if inject_complementary_info:
            for k in inject_complementary_info:
                if k not in complementary_info_keys:
                    complementary_info_keys.append(k)

        has_complementary_info = len(complementary_info_keys) > 0

        # If not, we need to infer it from episode boundaries
        if not has_done_key:
            print("'next.done' key not found in dataset. Inferring from episode boundaries...")

        import multiprocessing

        from torch.utils.data import DataLoader

        resolved_workers = (
            min(4, multiprocessing.cpu_count() or 1) if num_workers is None else max(0, int(num_workers))
        )
        loader = DataLoader(
            dataset,
            batch_size=None,
            num_workers=resolved_workers,
            prefetch_factor=2 if resolved_workers > 0 else None,
        )

        def process_sample(current_sample, next_sample, is_last):
            # ----- 1) Current state -----
            current_state: dict[str, torch.Tensor] = {}
            for key in state_keys:
                val = current_sample[key]
                current_state[key] = val.unsqueeze(0)  # Add batch dimension

            # ----- 2) Action -----
            action = current_sample[ACTION]

            # Pre-chunked actions from a dataset loaded with delta_indices arrive as
            # [chunk_size, action_dim]. This buffer stores one action per frame and
            # rebuilds a chunk at sample time, so the only way to store such a row is
            # to keep its first timestep and drop the rest -- silently discarding
            # (chunk_size - 1)/chunk_size of every target. That has to be asked for.
            if action.ndim == 2:  # Shape is [chunk_size, action_dim]
                if chunked_actions != "first":
                    raise ValueError(
                        f"Dataset action is pre-chunked {tuple(action.shape)}. Storing it here "
                        f"keeps only action[0] and drops the other {int(action.shape[0]) - 1} "
                        "points of every chunk. Clear the dataset's delta_timestamps/"
                        "delta_indices so the buffer chunks at sample time, use a corpus "
                        "adapter that preserves whole chunks (DiverseActorBuffer), or pass "
                        'chunked_actions="first" to accept the truncation deliberately.'
                    )
                action = action[0]  # Extract first timestep only  → shape [action_dim]

            action = action.unsqueeze(0)  # Add batch dimension → shape [1, action_dim]

            # ----- 3) Determine done flag -----
            if has_done_key:
                done = bool(current_sample[DONE].item())
            else:
                # If this is the last frame or if next frame is in a different episode, mark as done
                done = False
                if is_last or next_sample["episode_index"] != current_sample["episode_index"]:
                    done = True

            # Reward is inferred from done if not present
            if REWARD in current_sample:
                reward = current_sample[REWARD].item()
            else:
                reward = 1.0 if done else 0.0

            # TODO: (azouitine) Handle truncation (using the same value as done for now)
            truncated = done

            # ----- 4) Next state -----
            # If not done and the next sample is in the same episode, we pull the next sample's state.
            # Otherwise (done=True or next sample crosses to a new episode), next_state = current_state.
            next_state = current_state  # default
            if not done and not is_last:
                if next_sample["episode_index"] == current_sample["episode_index"]:
                    # Build next_state from the same keys
                    next_state_data: dict[str, torch.Tensor] = {}
                    for key in state_keys:
                        val = next_sample[key]
                        next_state_data[key] = val.unsqueeze(0)  # Add batch dimension
                    next_state = next_state_data

            # ----- 5) Complementary info (if available) -----

            complementary_info = None
            if has_complementary_info:
                complementary_info = {}
                for key in complementary_info_keys:
                    # Strip the "complementary_info." prefix to get the actual key
                    if key.startswith("complementary_info."):
                        clean_key = key[len("complementary_info."):]
                    else:
                        clean_key = key

                    if inject_complementary_info is not None and clean_key in inject_complementary_info:
                        val = inject_complementary_info[clean_key]
                        if isinstance(val, bool):
                            val = torch.tensor(val, dtype=torch.bool)
                        elif isinstance(val, float):
                            val = torch.tensor(val, dtype=torch.float32)
                        elif hasattr(val, "dtype"): # Already a tensor
                            pass
                        else:
                            val = torch.tensor(val)
                    else:
                        val = current_sample[key]

                    # Handle tensor and non-tensor values differently
                    if isinstance(val, torch.Tensor):
                        complementary_info[clean_key] = val.unsqueeze(0)  # Add batch dimension
                    else:
                        # For non-tensor values, use directly
                        complementary_info[clean_key] = val

            # ----- Construct and yield the Transition -----
            return Transition(
                state=current_state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                truncated=truncated,
                complementary_info=complementary_info,
            )

        iterator = iter(loader)
        try:
            prev_sample = next(iterator)
        except StopIteration:
            return

        for current_sample in tqdm(iterator, total=num_frames - 1):
            yield process_sample(prev_sample, current_sample, is_last=False)
            prev_sample = current_sample

        yield process_sample(prev_sample, None, is_last=True)


# Utility function to guess shapes/dtypes from a tensor
def infer_feature_info(t, name: str):
    """
    Return a dictionary with the 'dtype' and 'shape' for a given tensor or scalar value.
    If it looks like a 3D (C,H,W) shape, we might consider it an 'image'.
    Otherwise default to appropriate dtype for numeric.
    """

    shape = tuple(t.shape)
    # Basic guess: if we have exactly 3 dims and shape[0] in {1, 3}, guess 'image'
    if len(shape) == 3 and shape[0] in [1, 3]:
        return {
            "dtype": "image",
            "shape": shape,
        }
    else:
        # Otherwise treat as numeric
        return {
            "dtype": "float32",
            "shape": shape,
        }


def concatenate_batch_transitions(
    left_batch_transitions: BatchTransition,
    right_batch_transition: BatchTransition,
    action_dim: int = 6,
) -> BatchTransition:
    """
    Concatenates two BatchTransition objects into one.

    This function merges the right BatchTransition into the left one by concatenating
    all corresponding tensors along dimension 0. The operation modifies the left_batch_transitions
    in place and also returns it.

    Args:
        left_batch_transitions (BatchTransition): The first batch to concatenate and the one
            that will be modified in place.
        right_batch_transition (BatchTransition): The second batch to append to the first one.
        action_dim (int): Active (unpadded) action dimension. The left batch's action
            tensor is sliced to this width before concatenation so it matches the right
            batch, which is assumed to already be at action_dim.

    Returns:
        BatchTransition: The concatenated batch (same object as left_batch_transitions).

    Warning:
        This function modifies the left_batch_transitions object in place.
    """
    # Concatenate state fields
    left_batch_transitions["state"] = {
        key: torch.cat(
            [left_batch_transitions["state"][key], right_batch_transition["state"][key]],
            dim=0,
        )
        for key in left_batch_transitions["state"]
    }

    left_batch_transitions[ACTION] = torch.cat(
        [left_batch_transitions[ACTION][..., :action_dim], right_batch_transition[ACTION]],
        dim=0,
    )
    left_batch_transitions["reward"] = torch.cat(
        [left_batch_transitions["reward"], right_batch_transition["reward"]], dim=0
    )

    # Concatenate next_state fields
    left_batch_transitions["next_state"] = {
        key: torch.cat(
            [left_batch_transitions["next_state"][key], right_batch_transition["next_state"][key]],
            dim=0,
        )
        for key in left_batch_transitions["next_state"]
    }

    # Concatenate done and truncated fields
    left_batch_transitions["done"] = torch.cat(
        [left_batch_transitions["done"], right_batch_transition["done"]], dim=0
    )
    left_batch_transitions["truncated"] = torch.cat(
        [left_batch_transitions["truncated"], right_batch_transition["truncated"]],
        dim=0,
    )

    # Handle complementary_info
    left_info = left_batch_transitions.get("complementary_info")
    right_info = right_batch_transition.get("complementary_info")

    # If both are None, nothing to do
    if left_info is None and right_info is None:
        return left_batch_transitions

    # Ensure left_batch_transitions has a complementary_info dict
    if left_info is None:
        left_info = {}
        left_batch_transitions["complementary_info"] = left_info

    # If right_info is None, treat as empty dict for key iteration
    if right_info is None:
        right_info = {}

    # Calculate batch sizes to determine padding size
    # We use the 'reward' field as reference for batch size of each part
    # Note: left_batch_transitions['reward'] is ALREADY concatenated, so we need to derive sizes differently.
    # The 'state' concatenation loop assumes keys match, but 'action' concatenation line 932
    # uses slicing on left and right.
    # We can infer the size of 'right' from right_batch_transition['reward'].shape[0]
    # And total size from left_batch_transitions['reward'].shape[0]
    total_len = left_batch_transitions["reward"].shape[0]
    right_len = right_batch_transition["reward"].shape[0]
    left_len = total_len - right_len

    # Get union of all keys
    all_keys = set(left_info.keys()) | set(right_info.keys())

    for key in all_keys:
        left_val = left_info.get(key)
        right_val = right_info.get(key)

        # 1. Present in both
        if left_val is not None and right_val is not None:
             left_info[key] = torch.cat([left_val, right_val], dim=0)

        # 2. Present only in Right (Missing in Left) -> Pad Left
        elif left_val is None:
             # Create padding for left
             # right_val shape: (right_len, ...)
             # padding shape: (left_len, ...) + right_val.shape[1:]
             shape = (left_len,) + right_val.shape[1:]
             fill_value = -1 if key.endswith("_index") else float("nan") if key == VELOCITY_KEY else 0
             padding = torch.full(shape, fill_value, dtype=right_val.dtype, device=right_val.device)
             left_info[key] = torch.cat([padding, right_val], dim=0)

        # 3. Present only in Left (Missing in Right) -> Pad Right
        elif right_val is None:
             # Create padding for right
             # left_val represents the ORIGINAL left value (before any concatenation)
             # Wait! 'left_info' is a mutable reference to the dictionary in 'left_batch_transitions'.
             # Since we haven't modified 'left_info[key]' yet in this loop, 'left_val' IS the original tensor from the left batch.
             shape = (right_len,) + left_val.shape[1:]
             fill_value = -1 if key.endswith("_index") else float("nan") if key == VELOCITY_KEY else 0
             padding = torch.full(shape, fill_value, dtype=left_val.dtype, device=left_val.device)
             left_info[key] = torch.cat([left_val, padding], dim=0)

    return left_batch_transitions


def _promote_shared_dtypes(left_batch: BatchTransition, right_batch: BatchTransition) -> None:
    """Cast keys present in both batches to their common dtype, in place.

    Two sources can store the same quantity at different precision -- a cached ReBot
    buffer keeps low-dimensional columns in bfloat16, while the source-native diverse
    buffer keeps float32 so a 30-point anchor delta is not rounded to 8 mantissa bits.
    torch.cat refuses mixed dtypes outright, so promote to the wider one (never the
    narrower: that would silently round the accurate side down to the other's storage).
    """
    for section in ("state", "next_state", "complementary_info"):
        left = left_batch.get(section) or {}
        right = right_batch.get(section) or {}
        for key in set(left) & set(right):
            left_value, right_value = left[key], right[key]
            if not (torch.is_tensor(left_value) and torch.is_tensor(right_value)):
                continue
            if left_value.dtype == right_value.dtype:
                continue
            common = torch.promote_types(left_value.dtype, right_value.dtype)
            left[key] = left_value.to(common)
            right[key] = right_value.to(common)

    left_action, right_action = left_batch.get(ACTION), right_batch.get(ACTION)
    if torch.is_tensor(left_action) and torch.is_tensor(right_action):
        common = torch.promote_types(left_action.dtype, right_action.dtype)
        left_batch[ACTION] = left_action.to(common)
        right_batch[ACTION] = right_action.to(common)


def concatenate_variable_dim_batch_transitions(
    left_batch: BatchTransition,
    right_batch: BatchTransition,
) -> BatchTransition:
    """Concatenate batches while preserving each sample's state/action DoF.

    Low-dimensional vectors are right-padded to the largest width in this pair.
    ``*_dim_is_pad`` is captured before padding, independently for state and action,
    and later consumed by MolmoAct2's width-unifying layout step and action loss.
    Values keep their source order throughout; only the width is made uniform.
    """

    def pad_last(tensor: torch.Tensor, width: int, value: float | bool = 0) -> torch.Tensor:
        amount = width - int(tensor.shape[-1])
        return tensor if amount == 0 else F.pad(tensor, (0, amount), value=value)

    def info(batch: BatchTransition) -> dict:
        existing = batch.get("complementary_info")
        if existing is None:
            existing = {}
            batch["complementary_info"] = existing
        return existing

    def preserve_mask(batch: BatchTransition, key: str, width: int, native_width: int) -> None:
        complementary = info(batch)
        mask = complementary.get(key)
        batch_size = int(batch["reward"].shape[0])
        if mask is None:
            mask = torch.zeros(
                (batch_size, native_width), dtype=torch.bool, device=batch[ACTION].device
            )
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            if mask.shape[0] == 1 and batch_size > 1:
                mask = mask.expand(batch_size, -1)
            if tuple(mask.shape) != (batch_size, native_width):
                raise ValueError(
                    f"{key} shape {tuple(mask.shape)} does not match batch/native width "
                    f"{(batch_size, native_width)}."
                )
        complementary[key] = pad_last(mask, width, value=True)

    _promote_shared_dtypes(left_batch, right_batch)

    left_action_width = int(left_batch[ACTION].shape[-1])
    right_action_width = int(right_batch[ACTION].shape[-1])
    action_width = max(left_action_width, right_action_width)
    preserve_mask(left_batch, "action_dim_is_pad", action_width, left_action_width)
    preserve_mask(right_batch, "action_dim_is_pad", action_width, right_action_width)
    left_batch[ACTION] = pad_last(left_batch[ACTION], action_width)
    right_batch[ACTION] = pad_last(right_batch[ACTION], action_width)

    if OBS_STATE in left_batch["state"] and OBS_STATE in right_batch["state"]:
        left_state_width = int(left_batch["state"][OBS_STATE].shape[-1])
        right_state_width = int(right_batch["state"][OBS_STATE].shape[-1])
        state_width = max(left_state_width, right_state_width)
        preserve_mask(left_batch, "state_dim_is_pad", state_width, left_state_width)
        preserve_mask(right_batch, "state_dim_is_pad", state_width, right_state_width)
        history_key = f"history.{OBS_STATE}"
        for batch in (left_batch, right_batch):
            batch["state"][OBS_STATE] = pad_last(batch["state"][OBS_STATE], state_width)
            if OBS_STATE in batch["next_state"]:
                batch["next_state"][OBS_STATE] = pad_last(batch["next_state"][OBS_STATE], state_width)
            # The state-history window is as wide as the state, so it needs the same
            # padding -- and it can arrive in any of three places. ReplayBuffer.sample()
            # puts it in "state" (and mirrors it into next_state); an actor-side batch
            # puts it in complementary_info. Padding only one of them leaves a 7-wide
            # history beside an 8-wide state and torch.cat fails on the concatenation.
            for section in ("state", "next_state"):
                container = batch.get(section) or {}
                if history_key in container:
                    container[history_key] = pad_last(container[history_key], state_width)
            complementary = info(batch)
            if history_key in complementary:
                complementary[history_key] = pad_last(complementary[history_key], state_width)

    return concatenate_batch_transitions(left_batch, right_batch, action_dim=action_width)
