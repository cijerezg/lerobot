"""tinyFLUX in the fork's RL loop (``tinyflux_rl``): SAC settings, online MuJoCo knobs, and the policy.

The policy holds the model (``policies/tinyflux``), the temperature, and what turns raw frames into the model's
inputs: the frozen video VAE, the Molmo word table and the state / action quantiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from lerobot.configs import PreTrainedConfig
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.flux3.f3 import packing
from lerobot.policies.flux3.f3.positional import batched_prc_audio, batched_prc_vid, times_to_ids
from lerobot.policies.flux3.f3.video_vae import load_video_vae
from lerobot.policies.flux3.modeling_flux3 import FrozenComponents
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.tinyflux import MolmoWords, TinyFluxConfig
from lerobot.rl.shared_config import MemoryConfig
from lerobot.rl.tinyflux import sac
from lerobot.rl.tinyflux.transitions import REWARD_TERMS
from lerobot.utils.constants import OBS_STATE


@PreTrainedConfig.register_subclass("tinyflux_rl")
@dataclass
class TinyFluxRLConfig(PreTrainedConfig):
    model: TinyFluxConfig = field(default_factory=TinyFluxConfig)
    task: str = ""
    push_to_hub: bool = False

    # -- inputs --
    molmo_dir: str = "outputs/models/MolmoAct2"
    video_vae_id: str = "outputs/models/flux-3-action-base/video_vae.safetensors"
    camera_keys: list[str] = field(default_factory=lambda: ["observation.images.top", "observation.images.wrist"])
    camera_layout: str = "side_by_side"
    canvas_hw: tuple[int, int] = (448, 896)
    # The buffer's lookback supplies the older snapshots: history_keys = the cameras, history_offsets_seconds =
    # the observation times before now. The state windows come from the parquet files (trainer columns).
    memory: MemoryConfig = field(
        default_factory=lambda: MemoryConfig(
            history_keys=["observation.images.top", "observation.images.wrist"], history_offsets_seconds=[-2.0, -1.0]
        )
    )
    # Actions as flux3_rl: per step, the command minus the one before it; these dims keep the command itself.
    delta_absolute_dims: list[int] = field(default_factory=lambda: [-1])  # gripper
    # 1% / 99% quantiles of the 21-wide state and of the actions (symmetric around 0 on delta dims).
    normalization_stats: dict[str, dict[str, list[float]]] | None = None
    normalization_clip: float = 6.0

    # -- SAC + BC anchor (docs/notes/tinyflux.md) --
    discount: float = 0.97 ** (1 / 30)  # per step
    reward_weights: dict[str, float] = field(default_factory=lambda: dict.fromkeys(REWARD_TERMS, 0.1))
    unit_max_s: float = 30.0  # time limit of one sim unit (one object); reaching it is a failure
    value_min: float = -3.5
    value_max: float = 3.5
    hl_gauss_sigma_ratio: float = 0.75
    target_tau: float = 0.005  # < 1.0: stochastic-rounded Polyak EMA; 1.0: hard copy every target_update_period
    target_update_period: int = 1
    backup_entropy: bool = False  # RLPD-style clean Bellman backup (if True, zero-centered around target_entropy)
    rl_warmup_steps: int = 0  # steps where actor trains pure BC while critic warms up before Q-maximization
    bc_weight: float = 0.1  # MSE behavior-cloning anchor on mean over expert / successful chunks during RL
    reset_period: int | None = None  # critic updates between two primacy resets; None = off
    reset_parts: list[str] = field(default_factory=lambda: ["actor", "critic"])  # of trunk / actor / critic
    alpha_init: float = 0.002
    target_entropy_per_dim: float = -1.0  # times knots x joints
    critic_lr: float = 5e-5  # trunk
    critic_head_lr_multiplier: float = 2.0  # fresh critic heads
    actor_lr: float = 5e-5
    alpha_lr: float = 5e-3
    utd_ratio: int = 1
    critic_warmup_steps: int = 0
    policy_update_freq: int = 1

    # -- in-process online MuJoCo sim --
    online_sim_enabled: bool = False
    online_sim_start_step: int = 300  # start stepping online MuJoCo after warmup
    online_sim_every: int = 2  # run online_sim_chunks_per_trigger sim chunks every N optimization steps
    online_sim_chunks_per_trigger: int = 1  # 1 chunk = 30 physics ticks = 1.0 s
    online_sim_batch_fraction: float = 0.5  # share of batch drawn from live online sim once min_frames reached
    online_sim_min_frames: int = 120
    online_sim_buffer_capacity: int = 25_000
    online_sim_scenes_dir: str | None = "outputs/sim_rl/round0/rebot_b601_sim/scenes"
    online_sim_save_every_episodes: int = 10

    # -- the training loop --
    offline_steps: int = 10000
    gradient_accumulation_steps: int = 1
    optimizer_betas: tuple[float, float] = (0.9, 0.99)
    optimizer_grad_clip_norm: float = 1.0
    # The weights are bf16: a plain AdamW write rounds most updates away.
    optimizer_stochastic_rounding: bool = True
    scheduler_warmup_steps: int = 100
    scheduler_groups: list[str] = field(default_factory=list)
    # The buffer draws single frames; the 30-step chunk is the trainer's own column.
    n_action_steps: int = 1
    storage_device: str = "cpu"
    offline_buffer_capacity: int = 1_000_000
    image_storage_dtype: str = "uint8"
    image_storage_size: tuple[int, int] = (448, 448)
    image_stride: int = 1
    reward_normalization_constant: float = 1.0
    terminal_failure_reward: float = -1.0
    async_prefetch: bool = True

    @property
    def obs_times(self) -> list[float]:
        """Seconds of the observations, oldest first, now last."""
        return [-t for t in self.memory.history_times_seconds()] + [0.0]

    @property
    def obs_offsets(self) -> list[int]:
        return [round(t * self.model.fps) for t in self.obs_times]

    @property
    def target_entropy(self) -> float:
        return self.target_entropy_per_dim * self.model.spread_knots * self.model.action_dim

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.critic_lr, betas=self.optimizer_betas, grad_clip_norm=self.optimizer_grad_clip_norm)

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig | None:
        if self.scheduler_warmup_steps <= 0:
            return None
        # peak_lr == decay_lr == 1.0 gives linear warmup over scheduler_warmup_steps then constant LR = 1.0x.
        return CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=max(self.offline_steps * max(1, self.utd_ratio), self.scheduler_warmup_steps + 1),
            peak_lr=1.0,
            decay_lr=1.0,
        )

    def validate_features(self) -> None:
        pass

    @property
    def observation_delta_indices(self) -> list[int]:
        return self.obs_offsets

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.model.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None


def render_caption(task: str) -> str:
    return f"The task is to {task}."


class TinyFluxPolicy(PreTrainedPolicy):
    config_class = TinyFluxRLConfig
    name = "tinyflux"

    def __init__(self, config: TinyFluxRLConfig, dataset_stats=None, *, frozen=None, load_base: bool = True):
        super().__init__(config)
        model_config = config.model if load_base else TinyFluxConfig(**{**vars(config.model), "base_weights": None})
        self.model = sac.build(model_config)
        self.model.config = config.model
        self.log_alpha = nn.Parameter(torch.tensor(math.log(config.alpha_init)))
        self.register_buffer("critic_updates", torch.zeros((), dtype=torch.long))
        self._target_rng: torch.Generator | None = None
        # the video VAE and the word table: never trained, never saved
        if frozen is None:
            frozen = FrozenComponents(load_video_vae(config.video_vae_id), MolmoWords(config.molmo_dir))
        self.frozen = frozen

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, **kwargs):
        kwargs.setdefault("strict", True)
        return super().from_pretrained(pretrained_name_or_path, load_base=False, **kwargs)

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.frozen._apply(fn)
        self._target_rng = None
        return self

    def target_generator(self, seed: int = 17) -> torch.Generator:
        device = next(self.model.parameters()).device
        if self._target_rng is None or self._target_rng.device != device:
            self._target_rng = torch.Generator(device=device)
            self._target_rng.manual_seed(seed)
        return self._target_rng

    # -- raw frames -> the model's inputs ---------------------------------------------------------------
    def scale(self, value: Tensor, stream: str, inverse: bool = False) -> Tensor:
        """``2 * (value - q01) / (q99 - q01) - 1``, clamped; ``stream`` is ``state`` or ``action``."""
        q = self.config.normalization_stats[stream]
        lo, hi = torch.tensor(q["q01"]).to(value), torch.tensor(q["q99"]).to(value)
        span = torch.where(hi - lo > 1e-6, hi - lo, torch.ones_like(lo))
        if inverse:
            return (value + 1) * span / 2 + lo
        return (2 * (value - lo) / span - 1).clamp(-self.config.normalization_clip, self.config.normalization_clip)

    def encode(self, cameras: Tensor) -> Tensor:
        """``(B, n_cams, 3, H, W)`` in [0, 1], one instant -> the snapshot latent ``(B, 96, 1, h, w)``."""
        c = self.config
        h, w = packing.latent_hw(c.canvas_hw)
        device = cameras.device
        canvases = [
            packing.materialize_video(cams[:, None], None, device, layout=c.camera_layout, canvas_hw=c.canvas_hw)
            for cams in cameras
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            vae = self.frozen.video_vae
            latent = torch.cat([vae.encode_task(v[None].to(torch.bfloat16)).clone() for v in canvases])
        return latent[..., :h, :w]

    def inputs(self, captions: list[str], latents: list[Tensor], state: Tensor) -> tuple:
        """The five inputs of ``TinyFlux.observe``.

        ``latents`` (one per observation) and the rows of ``state (B, T, 21)``, raw, sit at ``config.obs_times``.
        """
        b = state.shape[0]
        times = torch.tensor(self.config.obs_times, device=state.device)
        image, image_ids = zip(
            *(batched_prc_vid(lat, times_to_ids(t.expand(b, 1))) for lat, t in zip(latents, times, strict=True)),
            strict=True,
        )
        state, state_ids = batched_prc_audio(
            self.scale(state.float(), "state").transpose(1, 2),
            times_to_ids(times.expand(b, -1)),
            torch.full((b, 1), -1, device=state.device),
        )
        text = self.frozen.text_encoder(captions)
        return text, torch.cat(image, 1).to(torch.bfloat16), torch.cat(image_ids, 1), state.to(torch.bfloat16), state_ids

    # -- lerobot contract -------------------------------------------------------------------------------
    @torch.no_grad()
    def predict_action_chunk(self, batch: dict, noise: bool = True) -> Tensor:
        """Actions ``(B, chunk, 7)`` in degrees (``config.delta_absolute_dims``: command steps, gripper command).

        ``batch``: ``task`` (one string per sample), each camera ``(B, T, 3, H, W)`` in [0, 1] and ``observation.state``
        ``(B, T, 21)`` raw, both at ``config.obs_times``. ``noise = False`` gives the deterministic squashed mean chunk.
        """
        cameras = torch.stack([batch[key] for key in self.config.camera_keys], dim=1)
        latents = [self.encode(cameras[:, :, i]) for i in range(cameras.shape[2])]
        captions = [render_caption(task) for task in batch["task"]]
        raw_mean, log_std = self.model.act(self.model.observe(*self.inputs(captions, latents, batch[OBS_STATE])))
        chunk = self.model.actor.sample(raw_mean, log_std)[0] if noise else self.model.actor.mean(raw_mean)
        return self.scale(chunk, "action", inverse=True)

    def select_action(self, batch: dict) -> Tensor:
        raise NotImplementedError("tinyFLUX hands out whole chunks: predict_action_chunk")

    def forward(self, batch: dict) -> tuple[Tensor, dict]:
        raise NotImplementedError("the losses are in rl/tinyflux/sac.py")

    def get_optim_params(self):
        return self.parameters()

    def reset(self) -> None:
        pass
