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

"""Action queue management for Real-Time Chunking (RTC).

This module provides ActionQueue, a thread-safe queue for managing action chunks
in real-time control scenarios. It supports both RTC-enabled and non-RTC modes,
handling action merging and leftover tracking.
"""

import logging
from threading import Lock

import torch
from torch import Tensor

from .configuration_rtc import RTCConfig

logger = logging.getLogger(__name__)


class ActionQueue:
    """Thread-safe queue for managing action chunks in real-time control.

    This queue handles two types of action sequences:
    - Original actions: Used for RTC to compute leftovers from previous chunks
    - Processed actions: Post-processed actions ready for robot execution

    The queue operates in two modes:
    1. RTC-enabled: Replaces the entire queue with new actions, accounting for inference delay
    2. RTC-disabled: Appends new actions to the queue, maintaining continuity

    Args:
        cfg (RTCConfig): Configuration for Real-Time Chunking behavior.

    Attributes:
        queue (Tensor | None): Processed actions for robot rollout (time_steps, action_dim).
        original_queue (Tensor | None): Original actions for RTC computation (time_steps, action_dim).
        last_index (int): Current consumption index in the queue.
    """

    def __init__(self, cfg: RTCConfig):
        """Initialize the action queue.

        Args:
            cfg: RTC configuration controlling queue behavior.
        """
        self.queue = None  # Processed actions for robot rollout
        self.original_queue = None  # Original actions for RTC
        self.lock = Lock()
        self.last_index = 0
        self.cfg = cfg
        self.anchor_state = None  # Anchor state (s_0) for the current chunk
        self.handover_ref_state: Tensor | None = None  # Robot state corresponding to queue[last_index] during intervention

    def get(self) -> Tensor | None:
        """Get the next action from the queue.

        Returns:
            Tensor | None: The next action (action_dim,) or None if queue is empty.
                          Returns a clone to prevent external modifications.
        """
        with self.lock:
            if self.queue is None or self.last_index >= len(self.queue):
                return None

            action = self.queue[self.last_index]
            self.last_index += 1
            return action.clone()

    def clear(self) -> None:
        """Clear queued actions and reset consumption index."""
        with self.lock:
            self.queue = None
            self.original_queue = None
            self.last_index = 0
            self.handover_ref_state = None

    def set_handover_ref_state(self, state: Tensor | None) -> None:
        """Record the robot state at which policy execution paused for intervention."""
        with self.lock:
            self.handover_ref_state = state.clone() if state is not None else None

    def handover_blend(
        self,
        from_action: Tensor,
        current_state: Tensor | None = None,
        blend_steps: int = 9,
        *,
        abs_dims: tuple[int, ...] = (),
        clamp_fn=None,
    ) -> bool:
        """Re-anchor remaining queued actions to ``current_state`` and cosine-blend from ``from_action``.

        Returns False when the queue is empty so the caller can defer blending until the
        in-flight chunk lands.
        """
        with self.lock:
            if self.queue is None or self.last_index >= len(self.queue):
                return False

            rem = self.queue[self.last_index :].clone()
            orig_rem = (
                self.original_queue[self.last_index :].clone()
                if self.original_queue is not None
                else None
            )
            self.last_index = 0
            d = rem.shape[-1]

            if current_state is not None and self.handover_ref_state is not None:
                abs_set = {idx % d for idx in abs_dims}
                rel_dims = [j for j in range(d) if j not in abs_set]
                if rel_dims:
                    ref = self.handover_ref_state.reshape(-1)
                    cur = current_state.reshape(-1)
                    width = min(d, ref.shape[0], cur.shape[0])
                    rel_valid = [j for j in rel_dims if j < width]
                    if rel_valid:
                        delta = (cur[:width] - ref[:width]).to(dtype=rem.dtype, device=rem.device)
                        rem[:, rel_valid] = rem[:, rel_valid] + delta[None, rel_valid]
                        if self.anchor_state is not None:
                            anc = self.anchor_state.clone()
                            anc_flat = anc.reshape(-1)
                            anc_valid = [j for j in rel_valid if j < anc_flat.shape[0]]
                            if anc_valid:
                                anc_flat[anc_valid] = anc_flat[anc_valid] + delta[anc_valid].to(anc_flat)
                            self.anchor_state = anc

            self.handover_ref_state = None

            n = min(max(0, int(blend_steps)), rem.shape[0])
            if n > 0:
                a0 = from_action.reshape(-1)
                if a0.shape[0] < d:
                    a0 = torch.nn.functional.pad(a0, (0, d - a0.shape[0]))
                a0 = a0[:d].to(dtype=rem.dtype, device=rem.device)
                t = torch.arange(1, n + 1, dtype=rem.dtype, device=rem.device) / float(n)
                weights = 0.5 * (1.0 - torch.cos(torch.pi * t))[:, None]
                rem[:n] = (1.0 - weights) * a0[None, :] + weights * rem[:n]

            if clamp_fn is not None:
                rem = clamp_fn(rem)

            self.queue = rem
            self.original_queue = orig_rem
            return True

    def qsize(self) -> int:
        """Get the number of remaining actions in the queue.

        Returns:
            int: Number of unconsumed actions.
        """
        with self.lock:
            if self.queue is None:
                return 0
            return len(self.queue) - self.last_index

    def empty(self) -> bool:
        """Check if the queue is empty.

        Returns:
            bool: True if no actions remain, False otherwise.
        """
        with self.lock:
            if self.queue is None:
                return True
            return len(self.queue) - self.last_index <= 0

    def get_action_index(self) -> int:
        """Get the current action consumption index.

        Returns:
            int: Index of the next action to be consumed.
        """
        with self.lock:
            return self.last_index

    def get_left_over(self) -> Tensor | None:
        """Get leftover original actions for RTC prev_chunk_left_over.

        These are the unconsumed actions from the current chunk, which will be
        used by RTC to compute corrections for the next chunk.

        Returns:
            Tensor | None: Remaining original actions (remaining_steps, action_dim),
                          or None if no original queue exists.
        """
        with self.lock:
            if self.original_queue is None:
                return None
            return self.original_queue[self.last_index :].clone()

    def get_processed_left_over(self) -> Tensor | None:
        """Get leftover processed actions (the actions currently executed by the robot).

        Returns:
            Tensor | None: Remaining processed actions (remaining_steps, action_dim),
                or None if no processed queue exists.
        """
        with self.lock:
            if self.queue is None:
                return None
            return self.queue[self.last_index :].clone()

    def snapshot(self) -> tuple[int, Tensor | None, Tensor | None, Tensor | None]:
        """Atomically read ``(last_index, orig_left_over, proc_left_over, anchor_state)``."""
        with self.lock:
            orig = self.original_queue[self.last_index :].clone() if self.original_queue is not None else None
            proc = self.queue[self.last_index :].clone() if self.queue is not None else None
            anc = self.anchor_state.clone() if self.anchor_state is not None else None
            return self.last_index, orig, proc, anc

    def merge(
        self,
        original_actions: Tensor,
        processed_actions: Tensor,
        real_delay: int,
        action_index_before_inference: int | None = None,
        anchor_state: Tensor | None = None,
        *,
        handover_ref_state: Tensor | None = None,
        keep_handover_ref: bool = False,
    ):
        """Merge new actions into the queue.

        This method operates differently based on RTC mode:
        - RTC enabled: Replaces the queue, accounting for inference delay
        - RTC disabled: Appends to the queue, maintaining continuity

        Args:
            original_actions: Unprocessed actions from policy (time_steps, action_dim).
            processed_actions: Post-processed actions for robot (time_steps, action_dim).
            real_delay: Number of time steps of inference delay.
            action_index_before_inference: Index before inference started, for validation.
            anchor_state: State used as s_0 for this chunk (RTC only). Stored on the
                queue so callers can read it back later via ``self.anchor_state``.
            handover_ref_state: Reference robot state for a warm chunk inferred during
                intervention (replaces any prior handover reference).
            keep_handover_ref: Preserve the existing ``handover_ref_state`` when an
                in-flight pre-intervention chunk lands right after intervention begins.
        """
        with self.lock:
            delay = self._check_and_resolve_delays(real_delay, action_index_before_inference)

            if handover_ref_state is not None:
                self.handover_ref_state = handover_ref_state.clone()
            elif not keep_handover_ref:
                self.handover_ref_state = None

            if self.cfg.enabled:
                self._replace_actions_queue(original_actions, processed_actions, delay, anchor_state)
                return

            self._append_actions_queue(original_actions, processed_actions)

    def _replace_actions_queue(
        self,
        original_actions: Tensor,
        processed_actions: Tensor,
        real_delay: int,
        anchor_state: Tensor | None = None,
    ):
        """Replace the queue with new actions (RTC mode).

        Discards the first `real_delay` actions since they correspond to the time
        spent during inference, when the robot was executing previous actions.

        Args:
            original_actions: Unprocessed actions from policy.
            processed_actions: Post-processed actions for robot.
            real_delay: Number of time steps to skip due to inference delay.
            anchor_state: The new anchor state (s_0) for this chunk.
        """
        clamped_delay = max(0, min(real_delay, len(original_actions), len(processed_actions)))
        self.original_queue = original_actions[clamped_delay:].clone()
        self.queue = processed_actions[clamped_delay:].clone()
        self.anchor_state = anchor_state.clone() if anchor_state is not None else None

        logger.debug(f"original_actions shape: {self.original_queue.shape}")
        logger.debug(f"processed_actions shape: {self.queue.shape}")
        logger.debug(f"real_delay: {real_delay}, clamped_delay: {clamped_delay}")

        self.last_index = 0

    def _append_actions_queue(self, original_actions: Tensor, processed_actions: Tensor):
        """Append new actions to the queue (non-RTC mode).

        Removes already-consumed actions and appends new ones, maintaining
        queue continuity without replacement.

        Args:
            original_actions: Unprocessed actions from policy.
            processed_actions: Post-processed actions for robot.
        """
        if self.queue is None:
            self.original_queue = original_actions.clone()
            self.queue = processed_actions.clone()
            return

        self.original_queue = torch.cat([self.original_queue, original_actions.clone()])
        self.original_queue = self.original_queue[self.last_index :]

        self.queue = torch.cat([self.queue, processed_actions.clone()])
        self.queue = self.queue[self.last_index :]

        self.last_index = 0

    def _check_and_resolve_delays(
        self, real_delay: int, action_index_before_inference: int | None = None
    ) -> int:
        """Validate that computed delays match expectations.

        Compares the delay computed from inference latency with the actual
        number of actions consumed during inference.

        Args:
            real_delay: Delay computed from inference latency.
            action_index_before_inference: Action index when inference started.

        Returns:
            int: Delay to use.
        """
        effective_delay = max(0, real_delay)

        if action_index_before_inference is not None:
            indexes_diff = max(0, self.last_index - action_index_before_inference)
            if indexes_diff != real_delay:
                logger.warning(
                    "Indexes diff is not equal to real delay. indexes_diff=%d, real_delay=%d",
                    indexes_diff,
                    real_delay,
                )
                return real_delay

        return effective_delay
