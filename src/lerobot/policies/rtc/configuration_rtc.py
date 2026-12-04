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

"""
Real Time Chunking (RTC) and Bidirectional Decoding (BID) configuration classes.

Based on:
- Real Time Chunking: https://www.physicalintelligence.company/research/real_time_chunking
"""

from dataclasses import dataclass

from lerobot.configs import RTCAttentionSchedule


@dataclass
class RTCConfig:
    """Configuration for Real Time Chunking (RTC) inference.

    RTC improves real-time inference by treating chunk generation as an inpainting problem,
    strategically handling overlapping timesteps between action chunks using prefix attention.
    """

    # Infrastructure
    enabled: bool = True

    # Core RTC settings
    prefix_attention_schedule: RTCAttentionSchedule = RTCAttentionSchedule.LINEAR
    guidance_mode: str = "exact_x0"  # "exact_x0" (covariance-invariant 1/t) or "legacy_pi"
    max_guidance_weight: float = 10.0
    execution_horizon: int = 10
    blend_horizon: int | None = None  # post-delay prefix blend width R; None = execution_horizon
    replan_steps: int | None = None  # target steps between chunk merges; None = drain to execution_horizon + delay

    # Debug settings
    debug: bool = False
    debug_maxlen: int = 100

    def __post_init__(self):
        """Validate RTC configuration parameters."""
        if self.guidance_mode not in ("exact_x0", "legacy_pi"):
            raise ValueError(f"guidance_mode must be 'exact_x0' or 'legacy_pi', got {self.guidance_mode!r}")
        if self.max_guidance_weight <= 0:
            raise ValueError(f"max_guidance_weight must be positive, got {self.max_guidance_weight}")
        if self.blend_horizon is not None and self.blend_horizon < 0:
            raise ValueError(f"blend_horizon must be non-negative, got {self.blend_horizon}")
        if self.replan_steps is not None and self.replan_steps <= 0:
            raise ValueError(f"replan_steps must be positive, got {self.replan_steps}")
        if self.debug_maxlen <= 0:
            raise ValueError(f"debug_maxlen must be positive, got {self.debug_maxlen}")
