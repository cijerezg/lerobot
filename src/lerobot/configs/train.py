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
import builtins
import datetime as dt
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import draccus
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from lerobot import envs
from lerobot.optim import LRSchedulerConfig, OptimizerConfig
from lerobot.utils.hub import HubMixin
from lerobot.utils.sample_weighting import SampleWeightingConfig

from . import parser
from .default import AimConfig, DatasetConfig, EvalConfig, PeftConfig
from .diverse import DiverseCollectionConfig
from .online_rounds import OnlineRoundsConfig
from .policies import PreTrainedConfig
from .rewards import RewardModelConfig

TRAIN_CONFIG_NAME = "train_config.json"


def _migrate_legacy_wandb_config(config: dict[str, Any]) -> dict[str, Any] | None:
    """Translate saved W&B logger settings so pre-migration checkpoints still load."""
    if "wandb" not in config:
        return None

    migrated_config = dict(config)
    legacy = migrated_config.pop("wandb") or {}
    if "aim" not in migrated_config:
        aim_config: dict[str, Any] = {
            "enable": bool(legacy.get("enable", False)),
            "experiment": legacy.get("project") or "lerobot",
            "notes": legacy.get("notes"),
            "add_tags": bool(legacy.get("add_tags", True)),
        }
        if legacy.get("offline_project"):
            aim_config["offline_experiment"] = legacy["offline_project"]
        migrated_config["aim"] = aim_config
    return migrated_config


def _migrate_legacy_rabc_fields(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return migrated payload for legacy RA-BC fields, or None when no migration is needed."""
    legacy_fields = (
        "use_rabc",
        "rabc_progress_path",
        "rabc_kappa",
        "rabc_epsilon",
        "rabc_head_mode",
    )
    if not any(key in config for key in legacy_fields):
        return None

    migrated_config = dict(config)
    use_rabc = bool(migrated_config.pop("use_rabc", False))
    rabc_progress_path = migrated_config.pop("rabc_progress_path", None)
    rabc_kappa = migrated_config.pop("rabc_kappa", None)
    rabc_epsilon = migrated_config.pop("rabc_epsilon", None)
    rabc_head_mode = migrated_config.pop("rabc_head_mode", None)

    # New configs may already define sample_weighting explicitly. In that case,
    # legacy fields are ignored after being stripped from the payload.
    if migrated_config.get("sample_weighting") is None and use_rabc:
        sample_weighting: dict[str, Any] = {"type": "rabc"}
        if rabc_progress_path is not None:
            sample_weighting["progress_path"] = rabc_progress_path
        if rabc_kappa is not None:
            sample_weighting["kappa"] = rabc_kappa
        if rabc_epsilon is not None:
            sample_weighting["epsilon"] = rabc_epsilon
        if rabc_head_mode is not None:
            sample_weighting["head_mode"] = rabc_head_mode
        migrated_config["sample_weighting"] = sample_weighting

    return migrated_config


@dataclass
class TrainPipelineConfig(HubMixin):
    dataset: DatasetConfig
    env: envs.EnvConfig | None = None
    policy: PreTrainedConfig | None = None
    reward_model: RewardModelConfig | None = None
    # Set `dir` to where you would like to save all of the run outputs. If you run another training session
    # with the same value for `dir` its contents will be overwritten unless you set `resume` to true.
    output_dir: Path | None = None
    job_name: str | None = None
    # Set `resume` to true to resume a previous run. In order for this to work, you will need to make sure
    # `dir` is the directory of an existing run with at least one checkpoint in it.
    # Note that when resuming a run, the default behavior is to use the configuration from the checkpoint,
    # regardless of what's provided with the training command at the time of resumption.
    resume: bool = False
    # `seed` is used for training (eg: model initialization, dataset shuffling)
    # AND for the evaluation environments.
    seed: int | None = 1000
    # Set to True to use deterministic cuDNN algorithms for reproducibility.
    # This disables cudnn.benchmark and may reduce training speed by ~10-20 percent.
    cudnn_deterministic: bool = False
    # Number of workers for the dataloader.
    num_workers: int = 4
    batch_size: int = 8
    prefetch_factor: int = 4
    persistent_workers: bool = True
    steps: int = 100_000
    eval_freq: int = 20_000
    log_freq: int = 200
    tolerance_s: float = 1e-4
    save_checkpoint: bool = True
    # Checkpoint is saved every `save_freq` training iterations and after the last training step.
    save_freq: int = 20_000
    use_policy_training_preset: bool = True
    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | None = None
    eval: EvalConfig = field(default_factory=EvalConfig)
    aim: AimConfig = field(default_factory=AimConfig)
    peft: PeftConfig | None = None

    # Sample weighting configuration (e.g., for RA-BC training)
    sample_weighting: SampleWeightingConfig | None = None

    # Rename map for the observation to override the image and state keys
    rename_map: dict[str, str] = field(default_factory=dict)
    checkpoint_path: Path | None = field(init=False, default=None)

    @property
    def is_reward_model_training(self) -> bool:
        """True when the config targets a reward model rather than a policy."""
        return self.reward_model is not None

    @property
    def trainable_config(self) -> PreTrainedConfig | RewardModelConfig:
        """Return whichever config (policy or reward_model) is active."""
        if self.is_reward_model_training:
            return self.reward_model  # type: ignore[return-value]
        return self.policy  # type: ignore[return-value]

    def validate(self) -> None:
        # HACK: We parse again the cli args here to get the pretrained paths if there was some.
        policy_path = parser.get_path_arg("policy")
        reward_model_path = parser.get_path_arg("reward_model")

        if reward_model_path:
            cli_overrides = parser.get_cli_overrides("reward_model")
            self.reward_model = RewardModelConfig.from_pretrained(
                reward_model_path, cli_overrides=cli_overrides
            )
            self.reward_model.pretrained_path = str(Path(reward_model_path))
        elif policy_path:
            yaml_overrides = parser.get_yaml_overrides("policy")
            cli_overrides = parser.get_cli_overrides("policy") or []
            self.policy = PreTrainedConfig.from_pretrained(
                policy_path, cli_overrides=yaml_overrides + cli_overrides
            )
            self.policy.pretrained_path = Path(policy_path)
        elif self.resume:
            config_path = parser.parse_arg("config_path")
            if not config_path:
                raise ValueError(
                    f"A config_path is expected when resuming a run. Please specify path to {TRAIN_CONFIG_NAME}"
                )

            if not Path(config_path).resolve().exists():
                raise NotADirectoryError(
                    f"{config_path=} is expected to be a local path. "
                    "Resuming from the hub is not supported for now."
                )

            policy_dir = Path(config_path).parent
            if self.policy is not None:
                self.policy.pretrained_path = policy_dir
            if self.reward_model is not None:
                self.reward_model.pretrained_path = str(policy_dir)
            self.checkpoint_path = policy_dir.parent

        if self.policy is None and self.reward_model is None:
            raise ValueError(
                "Neither policy nor reward_model is configured. "
                "Please specify one with `--policy.path` or `--reward_model.path`."
            )

        active_cfg = self.trainable_config
        if not self.job_name:
            if self.env is None:
                self.job_name = f"{active_cfg.type}"
            else:
                self.job_name = f"{self.env.type}_{active_cfg.type}"

        if not self.resume and isinstance(self.output_dir, Path) and self.output_dir.is_dir():
            raise FileExistsError(
                f"Output directory {self.output_dir} already exists and resume is {self.resume}. "
                f"Please change your output directory so that {self.output_dir} is not overwritten."
            )
        elif not self.output_dir:
            now = dt.datetime.now()
            train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path("outputs/train") / train_dir

        if isinstance(self.dataset.repo_id, list):
            raise NotImplementedError("LeRobotMultiDataset is not currently implemented.")

        if not self.use_policy_training_preset and (self.optimizer is None or self.scheduler is None):
            raise ValueError("Optimizer and Scheduler must be set when the policy presets are not used.")
        elif self.use_policy_training_preset and not self.resume:
            self.optimizer = active_cfg.get_optimizer_preset()
            self.scheduler = active_cfg.get_scheduler_preset()

        if hasattr(active_cfg, "push_to_hub") and active_cfg.push_to_hub and not active_cfg.repo_id:
            raise ValueError("'repo_id' argument missing. Please specify it to push the model to the hub.")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """Keys for draccus pretrained-path loading."""
        return ["policy", "reward_model"]

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)  # type: ignore[no-any-return]  # because of the third-party library draccus uses Any as the return type

    def _save_pretrained(self, save_directory: Path) -> None:
        with open(save_directory / TRAIN_CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: builtins.type["TrainPipelineConfig"],
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict[Any, Any] | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **kwargs: Any,
    ) -> "TrainPipelineConfig":
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if TRAIN_CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, TRAIN_CONFIG_NAME)
            else:
                print(f"{TRAIN_CONFIG_NAME} not found in {Path(model_id).resolve()}")
        elif Path(model_id).is_file():
            config_file = model_id
        else:
            try:
                config_file = hf_hub_download(
                    repo_id=model_id,
                    filename=TRAIN_CONFIG_NAME,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                )
            except HfHubHTTPError as e:
                raise FileNotFoundError(
                    f"{TRAIN_CONFIG_NAME} not found on the HuggingFace Hub in {model_id}"
                ) from e

        cli_args = kwargs.pop("cli_args", [])
        # Legacy RA-BC migration only applies to framework-saved checkpoints (always JSON).
        # Hand-written YAML/TOML configs are expected to use the current sample_weighting schema.
        if config_file is not None and config_file.endswith(".json"):
            with open(config_file) as f:
                config = json.load(f)
            migrated_config = _migrate_legacy_wandb_config(config) or config
            migrated_rabc_config = _migrate_legacy_rabc_fields(migrated_config)
            if migrated_rabc_config is not None:
                migrated_config = migrated_rabc_config
            if migrated_config != config:
                with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".json") as f:
                    json.dump(migrated_config, f)
                    config_file = f.name

        with draccus.config_type("json"):
            return draccus.parse(cls, config_file, args=cli_args)


@dataclass
class ProbeConfig:
    """Parameters for the diagnostic probes under ``lerobot.probes``.

    Every probe that runs a model forward does so in the deployment regime — the
    subtask and metadata clauses, short-term history, and wrist depth a rollout
    carries (``probes.utils.probe_frame_inputs``) — and every sampler snaps its
    anchors onto the ``policy.image_stride`` grid, because that is where stored
    image rows and depth sidecar PNGs exist.
    """

    # Enable / disable individual probes
    enable_actions: bool = True
    enable_representations: bool = False  # temporal native capture; opt in for supported adapters
    enable_set_representations: bool = False  # val, external and diverse frames in one cosine matrix (probes/set_representations.py)
    enable_attention: bool = True
    enable_spatial_memorization: bool = True
    enable_action_drift_jacobian: bool = False  # subtask-conditioned action-output/token Jacobians
    enable_spatial_memorization_jacobian: bool = False  # aggregated causal spatial stats (needs backward)
    enable_critic_values_distribution: bool = (
        False  # critic V/TD-error distributions + gradient magnitudes (needs backward)
    )
    enable_mem_history_influence: bool = (
        False  # MEM: how much history (full/image/state) shifts the action chunk
    )
    enable_mem_history_regime: bool = False  # MEM: helped/hurt split, against a wrong-window null
    enable_mem_temporal_attention: bool = False  # MEM: temporal-read distributions + spatial examples
    enable_future_visual_cases: bool = False  # fixed mistake/clean cases: future features and temporal read
    future_visual_case_episode: int = 3  # recorded episode ID, zero-based
    enable_action_trace: bool = (
        False  # interactive action inspector: 3D, wrist/gripper, safety, multimodality
    )
    enable_action_trace_sim: bool = False  # legacy: action_trace's samples played on the MuJoCo reBot (superseded by enable_future_video)
    enable_future_video: bool = False  # flux3_rl: predicted future video + MuJoCo sim arm + 7-DOF joint curves on val & train anchors
    enable_metadata_steering: bool = False  # quality/mistake clause: steering range + usefulness
    enable_depth_modality: bool = False  # matched foreign/stale depth + null sensor-loss stress
    enable_depth_event: bool = False  # depth read at pre-grasp frames against far-from-event controls
    enable_attention_budget: bool = False  # how the action tokens' attention budget shifts over frames
    enable_subtask_sweep: bool = False  # does the subtask clause move the action chunk (memory chain hop 2)
    enable_subtask_scene_sweep: bool = False  # same, on empty-handed frames with scene-plausible labels + absent control
    enable_precision_contact_sweep: bool = False  # precision ramp + plausible contact codes on pre-commit frames, truthful prompt as reference
    enable_task_sweep: bool = False  # does the high-level task string steer actions beyond flow noise
    enable_objective: bool = False  # flow + FAST loss on val against a matched training sample
    enable_hand_terms: bool = False  # EE mixture loss terms per frame, hand-vs-joint gap exemplars, histograms by robot (probes/hand_terms.py)
    enable_tip_target: bool = False  # tip adapter alone on val + train: vector error against floor / ceiling, timelines, heatmaps (probes/tip_target.py)
    enable_input_swap: bool = False  # inject another frame's state / images / subtask text: 2^3 cube per anchor
    enable_domain_representations: bool = False  # ReBot vs diverse hidden states per layer and token group (probes/domain_representations.py)
    enable_conditions_matrix: bool = False  # object x phase similarity matrix per robot, compared across robots (probes/conditions_matrix.py)
    enable_subspace_spans: bool = False  # native representation ranks, cross-robot spans, and principal angles
    enable_embodiment_swap: bool = False  # "The robot is a ..." swapped: other names on ReBot frames, the ReBot name on diverse holdout frames (probes/embodiment_swap.py)

    # Common
    output_dir: str = "outputs/analysis/probe"
    mode: str = "all"  # "collect" | "plot" | "all"
    max_episodes: int | None = 5
    n_frames_per_episode: int = 128
    # When set, input swap, attention budget and action trace take this many random frames in
    # total, drawn from each subtask in turn, instead of their per-episode samplers.
    n_frames_across_subtasks: int | None = None
    random_seed: int = 42
    timestep: float = 0.5  # single diffusion timestep used by all probes
    # Every per-probe frame / episode / seed / label knob below defaults to None, meaning
    # "inherit the common value above". Set one to a number only to hold a single probe
    # down, and say why: the common knob is what a run is supposed to be tuned with, and a
    # probe pinned to its own number silently stops tracking it.
    n_seeds: int = 3  # flow draws behind every intervention probe's noise floor
    max_labels: int = 16  # vocabulary ceiling for the subtask / task sweeps
    # Action sensitivity: sample real frames within every episode/subtask and
    # estimate each grouped full-horizon Jacobian norm with this many VJPs.
    action_sensitivity_frames_per_subtask: int = 6
    action_sensitivity_projections: int = 4

    # Actions / representations
    ref_max_episodes: int = 40
    ref_n_frames_per_episode: int = 256
    action_pca_dims: int = 50  # action-manifold PCA — the space every action metric is measured in
    # Reference frames nearest in state space that a prediction is allowed to match
    # against ("is this motion performed *from here*"). Too wide and it degenerates to
    # the global nearest neighbour; too narrow and the neighbourhood is noise.
    action_nn_state_k: int = 256
    # Where the fitted reference manifold is cached. None = action_manifold.pt one level
    # above the probe's output, i.e. shared by every validation step of a run. Point
    # several runs at one path to hold the coordinate system fixed across checkpoints; a
    # refit is logged loudly because it invalidates comparison with earlier runs.
    action_manifold_cache: str | None = None
    repr_pca_dims: int = 100  # legacy; temporal representations always project to 3-D
    # Temporal representations: selected native token groups at the first flow step.
    # Common max_episodes is per robot and counts training episodes only; held-out
    # episodes (val root, diverse holdout ledger) have their own per-robot cap below and go
    # first. One frame every repr_stride_s seconds of every episode; whole episodes are
    # kept in balanced order while they fit repr_max_frames, never thinned below the
    # stride (the aligned grid needs a frame near every offset).
    repr_view: str = "attention_input"
    repr_layers: str = "14,28,32"
    repr_groups: str = "action,img_external_0,img_wrist_0,state"
    repr_constant_text: bool = True
    repr_n_frames_per_episode: int | None = None  # legacy; sampling is by repr_stride_s
    repr_stride_s: float = 2.0  # seconds between sampled frames within an episode
    repr_max_frames: int = 1600  # physical frames; constant-text control doubles forwards
    repr_holdout_episodes: int | None = None  # per robot; None = every held-out episode
    # Episodes with fewer frames than this at the stride are left out of the sample.
    repr_min_frames_per_episode: int = 5
    repr_local_window_s: float = 2.0  # radius in seconds, self excluded
    # Store every frame against every frame (uint16, per panel) for the report's anchored
    # cross-episode grid; a few MB per panel at 1600 frames.
    repr_cross_matrices: bool = True
    # Set representations: episodes of the val root, the external ReBot source and chosen
    # diverse corpus episodes (source:embodiment pairs) through one forward each, read out
    # as frame-by-frame and set-by-set cosine matrices. Independent of the repr_* probe.
    setrep_view: str = "attention_input"
    setrep_layers: str = "8,14,20,28,32"
    setrep_groups: str = "img_external_0,img_wrist_0,state,subtask,action_output,action"
    setrep_rebot_episodes: int = 3
    setrep_rebot_frames: int = 40
    setrep_external_episodes: int = 2
    setrep_external_frames: int = 20
    # source:embodiment[:n | :ep=id|id]: n random episodes (default 1) or the listed episode ids.
    setrep_diverse_sources: str = "droid_success:Franka,robochallenge:ARX5"
    setrep_diverse_holdout: str = ""  # same syntax, episodes of the corpus holdout (rows tagged split=holdout)
    setrep_diverse_frames: int = 20
    # Explicit own-robot episodes, "root:ep,ep;root:ep" (empty = setrep_rebot_episodes random
    # picks from the val root). Named clips, "label=root:ep:t0-t1@stride_s;..." (set "named",
    # every frame of the window at stride_s; a raw inference_dataset reads its subtask from
    # meta/online_labels.parquet). Balance = per episode, frames split evenly over the
    # subtask verbs present instead of evenly over time.
    setrep_rebot_sets: str = ""
    setrep_external_sets: str = ""  # same syntax, for the external ReBot set
    setrep_named: str = ""
    setrep_balance_phases: bool = False
    # Domain representations. Frames per ReBot episode (None inherits n_frames_per_episode);
    # the diverse side draws the same total, split evenly over its sources. k is the
    # cosine neighbourhood of the purity readout.
    domain_repr_n_frames_per_episode: int | None = None
    domain_repr_knn_k: int = 10
    # Conditions matrix. Frames per (episode, cell) and episodes per cell on every robot;
    # the ReBot roots carrying meta/subtask_windows.json, comma-separated (None = the
    # config's dataset sources). Episodes are the independent unit every similarity here
    # is built from — same-episode pairs are dropped, and the ceiling splits episodes —
    # so the budget buys episodes first. One interior frame per episode/class/phase, each
    # robot's cells filled round-robin up to conditions_frames_per_robot (a robot with
    # fewer takes all it has; sampling_plan.json records the ceiling per cell); the global
    # cap includes held-out frames. Each frame needs two captures.
    conditions_frames_per_episode_cell: int = 1
    conditions_frames_per_robot: int = 250
    conditions_max_frames: int = 1000
    conditions_headline_layer: int = 28
    conditions_rebot_roots: str | None = None
    conditions_layers: str = "14,28,32"  # matrices_L<n>.png besides the fixed headline layer; every layer is analysed regardless
    # Subspace spans reuse the conditions-matrix capture and sampling budget above.
    # All layers are analyzed; detailed layers also get spectra, angles, and pivots.
    subspace_view: str = "attention_input"  # native attention_input, expert_key, expert_value, or legacy block_output
    subspace_text: str = "real"
    subspace_tolerances: str = "0.3,0.1,0.05"
    subspace_layers: str = "14,15,16,28,32"
    subspace_n_null: int = 100
    subspace_n_pivots: int = 12
    subspace_pivot_group: str = "img_external_0"
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_seed: int = 42
    ep_3d_a: int = 0
    ep_3d_b: int = 1

    # Attention / spatial / Jacobian
    attn_eval_episodes: str | None = None
    attn_eval_subsample: int = 2
    spatial_layers: str = "0,9,17"
    spatial_n_frames: int = 32  # total frames (1 per unique episode)

    # Depth counterfactual: deployment, matched foreign, same-episode stale, and the
    # legacy RGB/depth sensor-loss stress cells, plus FD sensitivity.
    depth_modality_n_frames: int | None = None
    depth_stale_seconds: float = 2.0

    # Depth at gripper events: frames chosen by the commanded gripper through the auxiliary
    # head's own label sidecars; every readout is the gripper command only. Leads are seconds
    # before a commanded close/open at which a frame is placed (the chunk is 1 s, so leads under
    # 1 s put the event inside the chunk); shifts are how far back in the same episode the depth
    # window is taken while RGB stays put; the z offset pushes every valid pixel farther by that
    # many millimetres (the headline condition). Controls get two frames per event per episode.
    depth_event_leads_s: str = "0.5,1,2,3"
    depth_event_shift_s: str = "1.0"
    depth_event_z_offset_mm: float = 30.0

    # Attention budget. Reuses spatial_layers, and n_frames_per_episode unless
    # budget_n_frames_per_episode overrides it (one capture per frame covers every
    # layer). The frame axis is a plotted series, so its length is a legibility choice
    # as much as a cost one: past ~50 frames the compositional-shift panel is a hairball
    # and the per-frame estimates it draws are not what the summary statistics rest on.
    # budget_fd_sensitivity adds a causal series at two extra forwards per frame —
    # mass says "read", FD says "load-bearing".
    budget_n_frames_per_episode: int | None = None
    budget_fd_sensitivity: bool = False

    # Objective. One forward per frame per split, so the cost is
    # n_frames_per_episode x episodes x 2 — the cheapest probe per frame, and the one whose
    # val SEM decides whether a generalisation gap is readable, so it is the last to cut.
    # objective_max_episodes is split across the training sources, so it is the total
    # train-side episode budget, not per source; on the val side it is the episode cap.
    # objective_n_frames (when set) targets at least this many total frames per split,
    # dividing evenly across the split's selected episodes (overrides objective_n_frames_per_episode).
    objective_n_frames: int | None = None
    objective_n_frames_per_episode: int | None = None
    objective_max_episodes: int | None = None
    # Multi-step diffusion sampling per frame (offset/shape/collapse); off by default because
    # 8-sample rollouts dominate runtime unless objective_sample_fit_frames subsamples each split.
    objective_sample_fit: bool = False
    objective_sample_fit_frames: int | None = None

    # Input swap. Anchors are n_frames_per_episode evenly spaced per episode unless
    # overridden; every anchor gets three donors (same_episode / matched / random) and
    # 2^k cells each (k switches), in one stacked forward per donor, so the cost is
    # anchors x 3 forwards of batch 2^k.
    input_swap_n_frames_per_episode: int | None = None
    # The switches, comma-separated in bit order, from state / image / subtask /
    # state_history / image_history / depth / velocity / tip_target / torque (flux3). A history switch needs
    # memory on; a history with no switch of its own travels with the stream it remembers;
    # depth, velocity and tip target without their own switch stay the anchor's
    # (probes/input_swap.py).
    input_swap_factors: str = "state,image,subtask"
    # Optional curated anchor:donor pairs (comma-separated "anchor:donor" or "group=anchor:donor").
    # Grouped pairs ("torque=8561:8363,velocity=...") run the full population figures stratified by group.
    input_swap_pairs: str | None = None
    # Deterministic generated-vs-GT 3-D action traces at each of p5 / p50 / p95.
    objective_exemplars_per_band: int = 3

    # Hand terms. Same per-frame sampling as the objective probe on the val and ReBot
    # training sources, plus hand_terms_n_diverse_frames anchors from the diverse corpus
    # cache split evenly over its sources, so the histograms have every robot. Frames
    # rendered per gap percentile band (p5 smallest, p50, p95 largest).
    hand_terms_n_diverse_frames: int = 200
    hand_terms_exemplars_per_band: int = 4

    # Tip target: one adapter forward per frame (vision tower only, no prompt forward).
    tip_target_n_frames_per_episode: int = 200  # val; dense enough for the timeline
    tip_target_n_train_frames_per_episode: int = 30
    tip_target_n_heatmaps_per_episode: int = 8

    # Subtask sweep: n_frames x (max_labels + n_seeds) forwards — ~20 per frame, the most
    # expensive per frame of any probe, so this is the first place a common-knob rise bites.
    subtask_sweep_n_frames: int | None = None
    subtask_sweep_max_labels: int | None = None
    subtask_sweep_n_seeds: int | None = None
    # Explicit vocabulary for the sweep, overriding max_labels. The fallback truncates
    # meta/subtasks.parquet to the first max_labels entries, and that index is sorted, so
    # a cap slices by verb: on rebot-annot-v3 the first 8 of 19 are six ``grasp`` and two
    # ``move`` — no ``release``, no ``return to home``. The contrast then varies only the
    # OBJECT, which the chunk has little reason to react to, and the separation statistic
    # reads low for a reason that has nothing to do with the model. Name the labels here
    # to span the verbs instead. Added 2026-08-22.
    subtask_sweep_labels: list[str] | None = None
    # Side figure only: a fan grid of this many joints x this many of the swept frames.
    subtask_sweep_fan_grid: int = 4
    # Scene sweep: the hand-reviewed frame list (per-frame present / absent classes and GT
    # label, built by scripts/probes/subtask_scene_sweep_frames.py and checked on its contact
    # sheets). Required when the probe is enabled; n_seeds falls back to the sweep's.
    subtask_scene_sweep_frames: str | None = None
    subtask_scene_sweep_n_seeds: int | None = None
    # Precision / contact sweep: the hand-reviewed pre-commit frame list (true precision and
    # contact, plausible and control contact codes per frame), built by
    # scripts/probes/precision_contact_sweep_frames.py. Required when the probe is enabled.
    precision_contact_sweep_frames: str | None = None
    precision_contact_sweep_n_seeds: int | None = None

    # Task sweep: same intervention/noise-floor test over meta/tasks.parquet.
    task_sweep_n_frames: int | None = None
    task_sweep_max_labels: int | None = None
    task_sweep_n_seeds: int | None = None

    # Metadata steering: frames x (12 clauses + gt + n_seeds - 1) forwards. n_frames is
    # per episode (evenly spaced) and falls back to n_frames_per_episode; on top of those,
    # mistake_frames_per_window frames from every flagged mistake window feed the
    # mistake-split panel only (0 = none).
    metadata_steering_n_frames: int | None = None
    metadata_steering_n_seeds: int | None = None
    metadata_steering_mistake_frames_per_window: int = 4

    # Embodiment swap: nine names at the home mode plus two mode interventions,
    # paired under three seeds. Global frame cap: 96 x 11 x 3 decoded chunks.
    embodiment_swap_n_frames: int | None = 6
    embodiment_swap_n_seeds: int | None = 3
    embodiment_swap_max_frames: int = 96

    # MEM temporal attention: one forward per frame for the real read, plus one each for
    # the two positional controls when this is on. Mass on an age says the slot was read;
    # it cannot say the slot was read *for its content*, because mass piled on the two ends
    # of a sequence is also what an attention sink looks like, and the age profile alone
    # cannot tell those apart. The controls can. `constant` copies the newest history frame
    # into every slot, so the content is identical across ages by construction and whatever
    # age structure survives is positional. `shuffled` deranges the same frames across slots
    # with the age embedding left in place, asking whether the preference follows the frame
    # or the slot — and it does so with in-distribution input, which `constant` (five
    # identical frames, a thing training never showed the model) is not. Off = the real read
    # only, at a third of the cost and with no null underneath the age profile.
    mem_temporal_positional_control: bool = True

    # Critic values distribution
    critic_adv_frames: int = 1000  # frames sampled for V(s) / TD-error distribution
    critic_grad_frames: int = 200  # full encoded-input gradients in critic_sensitivity; 0 disables
    critic_grad_frames_per_subtask: int = 32  # exact-text groups; separate gradient per frame
    critic_subtask_swap: bool = False  # next + unrelated text, fit/progress versus training count
    critic_text_counts_path: str | None = None  # scripts/probes/critic_text_counts.py output
    critic_diverse_frames: int = 96  # fixed holdout anchors for true-text fit; 0 disables
    # Legacy probe-only fields retained for old configs. Actor/probe AWR now follows
    # policy.advantage_normalization and its frozen training calibration artifact.
    critic_adv_subtask_prior: float = 10.0  # pseudo-frames shrinking each subtask's variance toward the pooled within-subtask one; 0 = raw
    critic_adv_std_floor: float = 0.25  # subtask std floor as a fraction of the pooled within-subtask std
    critic_trace_stride_frames: int = 30  # frames between V(s) evaluations in the per-episode traces
    critic_trace_video: bool = False  # render the V(s) overlay video per episode (every frame_stride-th frame, half size)
    critic_trace_video_frame_stride: int = 5  # decode every k-th frame for the video (5 -> 6 fps at 30 fps source, ~1 min/episode)

    # Action trace (URDF forward kinematics; open-loop pre-flight)
    trace_episodes: str | None = None  # comma-separated episode indices; None = all
    trace_frames: str | None = None  # explicit "ep:frame,ep:frame" val anchors (snapped to the image stride); overrides the stride sampler
    trace_train_frames: str | None = None  # optional explicit "[source:]ep:frame,..." train anchors; None = auto-sample across training sources/subtasks
    trace_include_train: bool = True  # also score and render an interactive inspector over matched training anchors when train_dataset is provided
    trace_anchor_stride_s: float = 2.0  # seconds between anchor frames
    trace_max_anchors_per_episode: int = 30
    trace_n_samples: int = 4  # independent flow draws per anchor — the fan
    trace_table_z: float = 0.0  # table plane height (m). 0 = the arm's own mounting plane.
    trace_clearance_warn_m: float = 0.01  # samples dipping below this are drawn red
    trace_sim_args: str = ""  # extra action_trace_sim flags for enable_action_trace_sim, e.g. "--time-scale 2 --execute"

    # Future video + MuJoCo sim arm (flux3_rl: predicted wrist/camera video + posed/executed sim arm + joint strip)
    future_video_n_frames: int = 24  # anchors per split when explicit frames are unset, drawn across object x mid-air/contact phases
    future_video_frames: str | None = None  # optional explicit "ep:frame,..." (or global frame indices) for val
    future_video_train_frames: str | None = None  # optional explicit "[source:]ep:frame,..." for train
    future_video_n_seeds: int = 3  # independent flow draws rendered & scored per anchor
    future_video_include_train: bool = True  # render & score training anchors alongside val anchors
    future_video_include_mistake: bool = False  # also render counterfactual "Mistakes are made." clips (_mistake.mp4)
    future_video_execute: bool = False  # step chunks through MuJoCo position actuators instead of kinematic posing
    future_video_substeps: int = 17  # MuJoCo physics substeps per action tick when future_video_execute is True
    future_video_time_scale: float = 2.0  # playback slow-motion factor (2.0 = half speed)


@dataclass(kw_only=True)
class TrainRLServerPipelineConfig(TrainPipelineConfig):
    # NOTE: In RL, we don't need an offline dataset
    # TODO: Make `TrainPipelineConfig.dataset` optional
    dataset: DatasetConfig | None = None  # type: ignore[assignment] # because the parent class has made it's type non-optional
    offline_output_dir: str | None = None
    offline_save_freq: int | None = None
    buffer_cache_dir: str | None = None
    # "fallback" decodes video when a source cache is missing; "require"
    # fails before training so a collection cannot accidentally decode one
    # uncached dataset for hours.
    cache_policy: str = "fallback"
    use_rerun: bool = True
    # Standalone inference: True writes the rerun session to {output_dir}/rerun.rrd (no viewer spawned, works headless,
    # replay with `rerun <file>`); False spawns the live viewer as before.
    rerun_save: bool = False
    # Standalone inference: False skips the OnlineEpisodeRecorder ({output_dir}/inference_dataset: videos, parquet, depth PNGs).
    record_inference_dataset: bool = True
    # Standalone inference: True writes {output_dir}/videos/ep<N>_<view>.mp4 per episode at env fps for every view below
    # (rl/inference_video.py); a "<cam>.depth" view is colorized. The sim eval shows them through compare_probes.
    record_inference_videos: bool = False
    inference_video_views: list[str] = field(default_factory=lambda: ["top", "wrist", "wrist.depth"])
    video_logging_cameras: list[str] | None = (
        None  # derived from policy.image_features in validate() when unset
    )
    episode_logging_freq: int = 4
    episode_save_freq: int = 10
    # Standalone inference safety switch. False keeps reading observations from
    # the configured robot, suppresses Robot.send_action(), and routes requested
    # actions through the existing teleoperator feedback/shadow path.
    inference_send_actions_to_robot: bool = True
    # Duration (seconds) of the cosine blend from the final human intervention command
    # into the warm policy action queue on teleop release (0.30s = 9 steps at 30 Hz).
    inference_handover_blend_s: float = 0.30
    # Standalone inference refuses to create a policy unless this path (or the
    # policy's standard pretrained_path) names a complete saved checkpoint.
    inference_checkpoint_path: Path | None = None
    # Standalone inference: a second complete checkpoint resident beside the first (same policy
    # config, its own processor stats). Console keys o/p select model 0/1 while frozen (f); default 0.
    inference_alt_checkpoint_path: Path | None = None
    probe_parameters: ProbeConfig = field(default_factory=ProbeConfig)

    # Validation
    val_dataset_path: str | None = None
    val_split: float = 0.0
    val_freq: int = 1000
    val_on_start: bool = False
    val_step_on_start: int = 0  # Checkpoint step label for standalone validation.
    # Held-out flow + FAST CE / VAL_SWAP logged every val_loss_freq (falls back to log_freq when None).
    # Frames are packed once at startup, so the per-call cost is ceil(n / batch_size)
    # forwards (+ VAL_SWAP rollouts when configured). 0 disables.
    val_loss_frames: int = 0
    val_loss_freq: int | None = 100
    skip_critic: bool = False  # skip all critic training (forward+backward)
    # Source-native diverse corpus, mixed against the LeRobot (ReBot) sources.
    # Disabled by default, so an existing config behaves exactly as before.
    diverse: DiverseCollectionConfig = field(default_factory=DiverseCollectionConfig)
    # Opt-in round-based online rollout/intervention collection + mixed-buffer flow training.
    # Disabled by default, so normal rl_offline runs are completely unaffected.
    online_rounds: OnlineRoundsConfig = field(default_factory=OnlineRoundsConfig)
    # Opt-in optimizer/scheduler state persistence & resume for standalone rl_offline bursts
    # (e.g. 100 steps -> collect & annotate -> resume to 150 -> 200 ... with intact AdamW moments).
    save_optimizer_state: bool = False
    keep_only_latest_optimizer_state: bool = True
    resume_from_last: bool = False
    resume_from_checkpoint: str | None = None

    def validate(self) -> None:
        allow_existing_dir = bool(self.resume_from_last or self.resume_from_checkpoint)
        saved_resume = self.resume
        if allow_existing_dir and not self.resume and isinstance(self.output_dir, Path) and self.output_dir.is_dir():
            # Prevent TrainPipelineConfig.validate() from rejecting an existing output_dir without
            # triggering TrainPipelineConfig's train_config.json path rewrite.
            saved_out = self.output_dir
            self.output_dir = None
            try:
                super().validate()
            finally:
                self.output_dir = saved_out
                self.resume = saved_resume
        else:
            super().validate()
        if self.cache_policy not in {"fallback", "require"}:
            raise ValueError(f"cache_policy must be 'fallback' or 'require', got {self.cache_policy!r}.")
        if self.val_loss_freq is not None and int(self.val_loss_freq) <= 0:
            raise ValueError(
                f"val_loss_freq must be > 0 when set (got {self.val_loss_freq!r}); "
                "use val_loss_frames=0 to disable held-out val_loss, or val_loss_freq=None to match log_freq."
            )
        if self.diverse.enabled:
            self.diverse.validate()
        if self.online_rounds.enabled:
            self.online_rounds.validate()
        if self.video_logging_cameras is None and self.policy is not None:
            self.video_logging_cameras = [k.split(".")[-1] for k in self.policy.image_features]
