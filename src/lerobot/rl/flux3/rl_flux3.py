"""FLUX 3 Action in the fork's offline loop: ``Flux3Config`` plus the fields ``rl_offline`` reads (``flux3_rl``)."""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.annotation.rebot.motion_labels import motion_phrase
from lerobot.configs import PreTrainedConfig
from lerobot.policies.flux3 import Flux3Config
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.rl.shared_config import MemoryConfig

SPEED_LEVELS = ("low", "neutral", "fast")
SPEED_LEVEL_ALIASES: dict[str, str] = {
    "low": "low",
    "slow": "low",
    "neutral": "neutral",
    "normal": "neutral",
    "fast": "fast",
}
QUALITY_LEVELS = ("bad", "neutral", "high")
QUALITY_TO_INDEX: dict[str, int] = {q: idx for idx, q in enumerate(QUALITY_LEVELS)}
MOTION_LEVELS: tuple[str, ...] = tuple(
    motion_phrase((fb, lr, ud)) for fb in (-1, 0, 1) for lr in (-1, 0, 1) for ud in (-1, 0, 1)
)
MOTION_TO_INDEX: dict[str, int] = {phrase: idx for idx, phrase in enumerate(MOTION_LEVELS)}


@PreTrainedConfig.register_subclass("flux3_rl")
@dataclass
class Flux3RLConfig(Flux3Config):
    task: str = ""
    caption_dropout: float = 0.0
    wrist_depth_dropout: float = 0.0
    push_to_hub: bool = False
    offline_steps: int = 10000
    gradient_accumulation_steps: int = 1
    # The buffer's lookback supplies the older image snapshots: history_keys = the cameras,
    # history_offsets_seconds = the observation times before now.
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    storage_device: str = "cpu"
    offline_buffer_capacity: int = 1_000_000
    image_storage_dtype: str = "uint8"
    image_storage_size: tuple[int, int] = (448, 448)
    image_stride: int = 1
    reward_normalization_constant: float = 1.0
    terminal_failure_reward: float = -1.0
    async_prefetch: bool = True
    scheduler_groups: list[str] = field(default_factory=lambda: ["policy"])
    # The trunk weights are bf16: a plain AdamW write rounds most updates away.
    optimizer_stochastic_rounding: bool = True
    # -- run time (rl/rtc_actor_runtime.py) --
    rtc_config: RTCConfig = field(default_factory=RTCConfig)
    # ReBot B601 7-DOF safety envelope (measured across tidy + small1 + small2 with headroom, plus follower joint_limits).
    action_lag_limits: list[float] | None = field(
        default_factory=lambda: [20.0, 25.0, 25.0, 20.0, 15.0, 35.0, 120.0]
    )
    action_delta_limits: list[float] | None = field(
        default_factory=lambda: [65.0, 75.0, 85.0, 65.0, 40.0, 100.0, 270.0]
    )
    action_clamp_limits: list[list[float]] | None = field(
        default_factory=lambda: [
            [-145.0, 145.0],
            [-170.0, 1.0],
            [-200.0, 1.0],
            [-80.0, 90.0],
            [-90.0, 90.0],
            [-90.0, 90.0],
            [-270.0, 0.0],
        ]
    )
    action_step_limits: list[float] | None = field(
        default_factory=lambda: [5.0, 6.0, 8.0, 5.0, 4.0, 9.0, 50.0]
    )
    # The caption's speed, quality, and motion clauses, from SPEED_LEVELS / QUALITY_LEVELS / MOTION_LEVELS.
    eval_speed: str = "neutral"
    eval_quality: str = "high"
    eval_motion: str = "neutral"
    # Optional caption toggles (defaults match existing checkpoints & roots without quality_high / motion_level).
    caption_include_speed: bool = True
    caption_include_quality: bool = False
    caption_include_motion: bool = False
    # The rollout's steps in order, as the subtask console and the sim scorer walk them. The caption
    # uses the text (plus optional motion); precision and contact are accepted because the sim tasks pass them.
    eval_subtasks: list[str] = field(default_factory=list)
    eval_home_subtask: str = "return to home"
    eval_subtask_precisions: list[int] | None = None
    eval_subtask_contacts: list[str] | None = None
    eval_subtask_motions: list[str] | None = None
    eval_home_precision: int = 1
    eval_home_contact: str = "na"
    eval_home_motion: str = "neutral"


def render_caption(
    task: str,
    subtask: str,
    mistake: bool,
    speed: str,
    *,
    quality: str | None = None,
    quality_high: bool | None = None,
    include_speed: bool = True,
    motion: str | None = None,
) -> str:
    mistakes = "Mistakes are made." if mistake else "No mistakes are made."
    parts = [f"The task is to {task}.", f"The current step is {subtask}.", mistakes]
    if quality is not None:
        parts.append(f"The quality is {quality}.")
    elif quality_high is not None:
        parts.append("The quality is high." if quality_high else "The quality is neutral.")
    if include_speed:
        parts.append(f"The speed is {speed}.")
    if motion is not None:
        parts.append(f"The motion is {motion}.")
    return " ".join(parts)
