"""Configuration dataclasses for FlowDPG Step 1: Standalone FLUX 3 Single-Critic IQL (Proposal C, 3.21B online / 3.71B w/ EMA)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lerobot.policies.flux3.wrist_depth import (
    DEFAULT_CAM_TO_TOOL_R,
    DEFAULT_CAM_TO_TOOL_T,
    DEFAULT_D405_INTRINSICS,
    DEFAULT_LOG_SCALE_M,
)


@dataclass
class DatasetSourceSpec:
    name: str
    root: str
    weight: float = 1.0
    normalization_source: bool = False
    media_root: str | None = None
    train_v: bool = True


@dataclass
class ProposalConfig:
    """Metric-consistent physical-space Sobolev trust-region proposal settings."""

    # Used only if use_twin_critic=True; for single critic Q_LCB == Q directly.
    lcb_beta: float = 0.5
    lcb_eps: float = 1.0e-3
    # Physical joint step weights (deg/frame reference scale for arm joints 0..5, and gripper 6).
    joint_step_scales_deg: list[float] = field(
        default_factory=lambda: [5.0, 6.0, 8.0, 5.0, 4.0, 9.0, 50.0]
    )
    # Zero-pinned Sobolev smoothing lengths (in frames @ 30 Hz) for velocity (D1) and acceleration (D2).
    sobolev_vel_frames: float = 6.0
    sobolev_acc_frames: float = 10.0
    # Trust-region RMS shift per step in physical degrees (decoupled arm 0..5 vs gripper 6).
    # Note: zero-pinned Sobolev smoothing concentrates shift toward the end of the 2.0 s chunk,
    # so 1.5 deg chunk-wide arm RMS yields ~3-6 cm terminal fingertip displacement when unsuppressed.
    arm_trust_rms_deg: float = 1.5
    gripper_trust_rms_deg: float = 8.0
    # Soft gradient norm gate g_0: scales step by tanh(||g||_K / grad_gate_norm) so exact-zero
    # gradients stay still without choking real HL-Gauss critic gradients (||g||_K ~ 8e-5..2e-3).
    arm_grad_gate_norm: float = 1.2e-4
    gripper_grad_gate_norm: float = 1.2e-4
    # Multi-step trust-region ascent iterations (1 = FlowDPG single-step shift; >1 = multi-step scrutiny).
    num_ascent_steps: int = 1
    # Physical ReBot B601 safety envelopes (deg and deg/frame).
    action_clamp_limits_deg: list[list[float]] = field(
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
    action_step_limits_deg: list[float] = field(
        default_factory=lambda: [5.0, 6.0, 8.0, 5.0, 4.0, 9.0, 50.0]
    )


@dataclass
class Flux3CriticConfig:
    """Configuration for the Proposal-C 3.21B FLUX 3 Single-Critic IQL model and training loop."""

    # --- Pretrained weights & frozen encoders ---
    init_checkpoint_path: str | None = "outputs/runs/rebot-flux3-lego-20261219/checkpoints/last/pretrained_model"
    fallback_trunk_weights: str | None = "outputs/models/flux-3-action-base/flux-3-action-base.safetensors"
    video_vae_id: str = "outputs/models/flux-3-action-base/video_vae.safetensors"
    text_encoder_id: str = "outputs/models/flux-3-action-base/text_encoder"
    dit_config: dict[str, Any] | None = None  # Tiny override for fast CPU unit tests
    dtype: str = "bfloat16"
    attn_mode: str = "torch"
    gradient_checkpointing: bool = True

    # --- Observation & action layout (matches ReBot Lego FLUX 3) ---
    task: str = "build on the green board"
    fps: float = 30.0
    chunk_size: int = 60
    action_dim: int = 7
    action_modality: str = "action"
    action_scale: float = 2.0
    action_representation: str = "anchor"
    delta_absolute_dims: list[int] = field(default_factory=lambda: [-1])
    normalization_clip: float = 6.0
    normalization_stats: dict[str, dict[str, Any]] | None = None

    include_velocity: bool = False
    split_state_tokens: bool = True
    obs_offsets_frames: list[int] = field(default_factory=lambda: [-60, -30, -15, 0])
    camera_keys: list[str] = field(
        default_factory=lambda: ["observation.images.top", "observation.images.wrist"]
    )
    camera_layout: str = "side_by_side"
    canvas_hw: tuple[int, int] = (416, 832)
    image_offsets_frames: list[int] = field(default_factory=lambda: [-60, -30, 0])
    image_storage_size: tuple[int, int] = (448, 448)
    image_storage_dtype: str = "uint8"
    image_stride: int = 1
    text_fixed_length: int = 96

    # --- Wrist 3D depth ---
    use_wrist_depth: bool = True
    wrist_depth_mode: str = "rope_stem"
    wrist_depth_camera: str = "observation.images.wrist"
    wrist_depth_offsets_frames: list[int] = field(default_factory=lambda: [-60, -30, 0])
    wrist_depth_z_min_m: float = 0.04
    wrist_depth_z_max_m: float = 0.25
    wrist_depth_log_scale_m: float = DEFAULT_LOG_SCALE_M
    wrist_depth_dropout: float = 0.05
    wrist_depth_intrinsics: list[float] = field(default_factory=lambda: list(DEFAULT_D405_INTRINSICS))
    wrist_depth_cam_to_tool_r: list[list[float]] = field(
        default_factory=lambda: [list(r) for r in DEFAULT_CAM_TO_TOOL_R]
    )
    wrist_depth_cam_to_tool_t: list[float] = field(default_factory=lambda: list(DEFAULT_CAM_TO_TOOL_T))

    # --- Causal caption rules (strictly omit quality, mistakes, speed, motion) ---
    include_speed: bool = False
    include_motion: bool = False
    location_suffix_dropout: float = 0.15

    # --- Proposal C (3.21B online / 3.71B w/ EMA) block-slicing & single-critic settings ---
    # Pre-fold frozen 5-block txt stem (txt_in + txt_mode_blocks[0..4]) into CPU caption cache (-0.68B GPU params, exact!).
    precompute_text_stem: bool = True
    use_twin_critic: bool = False
    video_cond_block_indices: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    action_cond_block_indices: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    single_block_indices: list[int] = field(
        default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 23, 25]
    )

    action_mlp_dim: int = 512
    action_conv_kernel: int = 5
    q_action_mode_block_indices: list[int] = field(default_factory=lambda: [0])
    v_read_block_indices: list[int] = field(default_factory=lambda: [27])
    q1_read_block_indices: list[int] = field(default_factory=lambda: [26, 27])
    q2_read_block_indices: list[int] = field(default_factory=lambda: [25, 27])
    use_advantage_residual_logits: bool = False
    use_oracle_valid_steps_in_q: bool = False

    # Interior-padded 211-bin HL-Gauss support [-2.05, +0.05] (0.01 spacing; -2.00, -1.50, -1.00, 0.00 exact centers)
    num_value_bins: int = 211
    value_min: float = -2.05
    value_max: float = 0.05
    hl_gauss_sigma_ratio: float = 0.75
    expectile_tau: float = 0.70
    expectile_smooth_delta: float = 0.0075
    ema_tau: float = 0.005

    # --- MDP & Reward ---
    discount_per_sec: float = 0.96
    v_fail: float = -2.00
    v_wrong: float = -1.50
    reward_mode: str = "stage_graded"
    max_retry_gap_frames: int = 90

    # --- In-state spatial IK-redirect supervision & off-manifold gradient regularizers ---
    ik_redirect_prob: float = 0.75
    ik_redirect_loss_weight: float = 1.0
    ik_redirect_near_prob: float = 0.35
    ik_redirect_full_penalty_studs: float = 2.0
    ik_redirect_include_swapped_positive: bool = True
    time_dilation_prob: float = 0.25
    grad_penalty_weight: float = 1.0e-3
    grad_penalty_max_norm: float = 2.0
    grad_penalty_noise_std: float = 0.08
    v_trains_trunk: bool = False  # Detach M(s_t) into L_V so TD loss L_Q cleanly drives trunk features

    # --- Live sim lego_hold validation probe ---
    sim_hold_val_enable: bool = True
    sim_hold_captures_dir: str = "outputs/analysis/critic_lego_hold/captures"

    # --- Freezing & optimization ---
    freeze_text_stem: bool = True
    freeze_video_emb: bool = True
    freeze_single_blocks: int = 0
    offload_text_encoder: bool = True

    trunk_lr: float = 2.0e-5
    heads_lr: float = 2.0e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.99)
    optimizer_weight_decay: float = 1.0e-4
    optimizer_grad_clip_norm: float = 1.0
    optimizer_stochastic_rounding: bool = True

    freeze_trunk_warmup_steps: int = 150
    warmup_steps: int = 50
    cooldown_steps: int = 200
    total_steps: int = 2000
    micro_batch_size: int = 16
    gradient_accumulation_steps: int = 8

    # --- Datasets, caches & logging ---
    sources: list[DatasetSourceSpec] = field(default_factory=list)
    val_dataset_path: str | None = None
    buffer_cache_dir: str = "outputs/cache/buffer_cache-rebot-flux3-20261126"
    wrist_depth_cache_dir: str = "outputs/cache/flux3_wrist_depth_v1"
    vae_latent_cache_dir: str = "outputs/cache/flux3_vae_snapshots_v1"
    output_dir: str = "outputs/runs/flowdpg-critic-lego-v1"
    seed: int = 42
    log_freq: int = 25
    val_freq: int = 100
    save_freq: int = 200
    val_eval_batches: int = 16
    aim_enable: bool = True
    aim_repo: str = "./aim"
    aim_experiment: str = "flowdpg_critic_lego_v1"
    proposal: ProposalConfig = field(default_factory=ProposalConfig)

    @property
    def split_state_groups(self) -> int:
        return 3 if self.include_velocity else 2

    @property
    def state_dim(self) -> int:
        return self.action_dim * self.split_state_groups

    @property
    def latent_hw(self) -> tuple[int, int]:
        return (-(-self.canvas_hw[0] // 32), -(-self.canvas_hw[1] // 32))

    @property
    def wrist_coarse_hw(self) -> tuple[int, int, int]:
        lat_h, lat_w = self.latent_hw
        if self.camera_layout == "single":
            return lat_h, lat_w, 0
        n_cams = len(self.camera_keys)
        cam_idx = self.camera_keys.index(self.wrist_depth_camera)
        w_cam = lat_w // n_cams
        return lat_h, w_cam, cam_idx * w_cam
