# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""Opt-in configuration for round-based online collection + flow-loss training on top of ``rl_offline``."""

from __future__ import annotations

from dataclasses import dataclass

ONLINE_SAMPLE_FILTERS = ("clean_and_interventions", "interventions_only", "all")
TERMINATED_EPISODE_POLICIES = ("interventions_only", "skip", "all")
ANNOTATION_MODES = ("auto", "pause", "command", "agy_llm")


@dataclass
class OnlineRoundsConfig:
    """Alternating rollout/correction rounds and mixed-buffer gradient bursts inside ``rl_offline``.

    Disabled by default so existing offline training configs and checkpoints behave identically.
    """

    enabled: bool = False
    max_rounds: int = 20

    # Collection phase per round. Collection never interrupts an active episode: once the arm parks
    # between episodes, the round transitions to training if recorded duration >= collect_seconds,
    # completed episodes >= episodes_per_round, or the operator presses ``train_now_key`` ('t').
    collect_seconds: float = 240.0
    episodes_per_round: int | None = None
    train_now_key: str = "t"
    discard_last_episode_key: str = "k"
    stop_session_key: str = "m"

    # Training phase per round. When train_seconds > 0, runs gradient updates for that wall-clock
    # budget (optionally capped by max_steps_per_round); otherwise runs exact steps_per_round steps.
    train_seconds: float | None = 480.0
    steps_per_round: int = 60
    max_steps_per_round: int | None = None

    # Smaller effective batch size during online rounds so more optimizer steps land per pause.
    # None inherits cfg.batch_size / cfg.policy.gradient_accumulation_steps.
    online_batch_size: int | None = 16
    online_gradient_accumulation_steps: int | None = 1
    online_lr_scale: float = 0.4
    disable_lr_cooldown: bool = True

    # Dual-buffer sampling (Main offline buffer + New online round buffers).
    online_ratio: float = 0.5
    max_online_rounds_in_memory: int | None = 16
    recency_decay: float = 1.0  # 1.0 = proportional to valid anchors; < 1.0 boosts newer rounds

    # Operator subtask cycling: pressing 'n' on the last eval_subtasks step wraps back to step 1
    # (while 'r' always triggers eval_home_subtask).
    cycle_subtasks: bool = True

    # Online trajectory filtering & auto-annotation into standard ReBot roots on disk.
    sample_filter: str = "clean_and_interventions"
    terminated_episode_policy: str = "interventions_only"
    mistake_lead_s: float = 1.5
    post_intervention_s: float = 1.0
    trim_idle_ends: bool = True
    idle_speed_cm_s: float = 0.8
    idle_pad_s: float = 0.4
    snap_gripper_boundaries: bool = True
    snap_max_s: float = 3.5
    # Verify console subtask segments against actual physical signals (gripper torque hold, failed_close,
    # mid-carry slip, and empty-handed 'move' segments) and write <round_dir>/review/{segments_sheet.jpg,review.md}.
    physical_double_check: bool = True
    write_review_sheet: bool = True

    # "auto": build annotated_dataset right after collection (~1 s) and start training immediately.
    # "pause": build auto annotated_dataset, then wait for Enter or <round_dir>/READY so labels can be inspected/edited.
    # "command": run annotation_command (formatted with {raw_root}, {annotated_root}, {round_dir}) before ingestion.
    # "agy_llm": run window_prepare -> agy multimodal LLM pass (WINDOW_BRIEF.md + validate_window_labels) -> window_assemble,
    #            then optionally pause & print review.md for Enter confirmation (and optional 'c a-b' frame cutouts).
    annotation_mode: str = "auto"
    annotation_command: str | None = None
    llm_cli_bin: str = "/home/user/.local/bin/agy"
    llm_model: str = "Gemini Neon (Medium)"
    llm_max_retries: int = 2
    llm_timeout_s: float = 600.0
    llm_pause_for_review: bool = True
    llm_render_review_video: bool = True
    llm_speed_reference_table: str | None = "outputs/annotation/passes/lego6_2026-12-30/table.json"

    # Persistence & hardware fault handling across rounds.
    close_hardware_between_rounds: bool = True
    interactive_hardware_retry: bool = True
    save_after_each_round: bool = True
    save_every_n_rounds: int = 1
    save_optimizer_state: bool = True
    keep_only_latest_optimizer_state: bool = True
    resume_from_last: bool = False
    merge_session_dataset: bool = True

    def validate(self) -> None:
        if not self.enabled:
            return
        if self.max_rounds < 1:
            raise ValueError(f"online_rounds.max_rounds must be >= 1, got {self.max_rounds}.")
        if self.collect_seconds < 0:
            raise ValueError(f"online_rounds.collect_seconds must be >= 0, got {self.collect_seconds}.")
        if self.episodes_per_round is not None and self.episodes_per_round < 1:
            raise ValueError(
                f"online_rounds.episodes_per_round must be >= 1 or None, got {self.episodes_per_round}."
            )
        if (self.train_seconds is None or self.train_seconds <= 0) and self.steps_per_round < 1:
            raise ValueError(
                "online_rounds requires either train_seconds > 0 or steps_per_round >= 1."
            )
        if self.online_batch_size is not None and self.online_batch_size < 2:
            raise ValueError(
                f"online_rounds.online_batch_size must be >= 2 when mixing two buffers, got {self.online_batch_size}."
            )
        if (
            self.online_gradient_accumulation_steps is not None
            and self.online_gradient_accumulation_steps < 1
        ):
            raise ValueError(
                "online_rounds.online_gradient_accumulation_steps must be >= 1, "
                f"got {self.online_gradient_accumulation_steps}."
            )
        if self.online_lr_scale <= 0:
            raise ValueError(f"online_rounds.online_lr_scale must be > 0, got {self.online_lr_scale}.")
        if not 0.0 < self.online_ratio < 1.0:
            raise ValueError(
                f"online_rounds.online_ratio must be strictly in (0, 1) for dual-buffer mixing, got {self.online_ratio}."
            )
        if not 0.0 < self.recency_decay <= 1.0:
            raise ValueError(
                f"online_rounds.recency_decay must be in (0, 1], got {self.recency_decay}."
            )
        if self.sample_filter not in ONLINE_SAMPLE_FILTERS:
            raise ValueError(
                f"online_rounds.sample_filter must be one of {ONLINE_SAMPLE_FILTERS}, got {self.sample_filter!r}."
            )
        if self.terminated_episode_policy not in TERMINATED_EPISODE_POLICIES:
            raise ValueError(
                f"online_rounds.terminated_episode_policy must be one of {TERMINATED_EPISODE_POLICIES}, "
                f"got {self.terminated_episode_policy!r}."
            )
        if self.annotation_mode not in ANNOTATION_MODES:
            raise ValueError(
                f"online_rounds.annotation_mode must be one of {ANNOTATION_MODES}, got {self.annotation_mode!r}."
            )
        if self.annotation_mode == "command" and not self.annotation_command:
            raise ValueError(
                "online_rounds.annotation_command is required when annotation_mode='command'."
            )
        if self.save_every_n_rounds < 1:
            raise ValueError(
                f"online_rounds.save_every_n_rounds must be >= 1, got {self.save_every_n_rounds}."
            )
