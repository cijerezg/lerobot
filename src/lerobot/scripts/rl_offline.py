#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team.
# All rights reserved.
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
Generic offline pretraining loop for any RL policy registered with Trainer.

Replaces the PI05-specific offline_learner_pi05.py for new model families.
All model-specific behaviour is delegated to the Trainer subclass selected by
cfg.policy.type via Trainer.for_config(cfg).

Usage:
    python -m lerobot.rl.rl_offline --config config.yaml [overrides]

Config fields required beyond the standard TrainRLServerPipelineConfig:
    policy.offline_steps    int     number of gradient steps
    skip_critic             bool    True → actor-only; no critic updates (default False)

Compared to offline_learner_pi05.py this script:
  - Is model-agnostic (works for pi05_rl, molmoact2_rl, ...)
  - Supports one process directly and DDP via `accelerate launch`
  - Defers all model-specific logic to Trainer
"""

import contextlib
import dataclasses
import gc
import logging
import os
import sys
import tempfile
import time
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import warnings
from datetime import timedelta
from pathlib import Path
from pprint import pformat

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

warnings.filterwarnings(
    "ignore",
    message=r".*video decoding and encoding capabilities of torchvision are deprecated.*",
    category=UserWarning,
)

import torch
from termcolor import colored
from torch import nn

from lerobot.cameras import opencv, realsense  # noqa: F401
from lerobot.common.aim_utils import AimLogger
from lerobot.common.train_utils import (
    get_step_checkpoint_dir,
    get_step_identifier,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.configs import parser
from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.rl.buffer import ReplayBuffer
from lerobot.datasets.diverse_actor_selection import on_canonical_roles
from lerobot.rl.offline_dataset_utils import (
    buffer_state_keys,
    get_offline_dataset_sources,
    get_offline_dataset_weights,
    load_additional_offline_buffers,
    load_metadata_rows,
    load_offline_dataset,
    make_combined_offline_iterator,
    materialize_dataset_labels,
    pool_lowdim_stats,
)
from lerobot.rl.pretrained_merge import apply_pretrained_merges, build_pretrained_merges
from lerobot.rl.rl_trainer import Trainer
from lerobot.rl.training_runtime import TrainingRuntime
from lerobot.rl.utils import (
    build_named_adamw_optimizers,
    build_named_schedulers,
    cast_to_bf16,
    step_named_schedulers,
)
from lerobot.utils.constants import CHECKPOINTS_DIR, TRAINING_STATE_DIR
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.process import ProcessSignalHandler
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import format_big_number, init_logging


def _save_checkpoint(
    cfg: TrainRLServerPipelineConfig,
    step: int,
    total_steps: int,
    policy: nn.Module,
    preprocessor,
    postprocessor,
) -> None:
    output_dir = Path(cfg.output_dir)
    checkpoint_dir = get_step_checkpoint_dir(output_dir, total_steps, step)

    save_checkpoint(
        checkpoint_dir=checkpoint_dir,
        step=step,
        cfg=cfg,
        policy=policy,
        optimizer=None,
        scheduler=None,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )
    if (getattr(cfg.policy, "advantage_weighting", False)
            and getattr(cfg.policy, "advantage_normalization", "batch") == "subtask"):
        import shutil
        from lerobot.rl.awr_calibration import resolve_calibration_path

        shutil.copy2(resolve_calibration_path(cfg), checkpoint_dir / "pretrained_model" / "awr_calibration.json")


    training_state_dir = checkpoint_dir / TRAINING_STATE_DIR
    training_state_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "interaction_step": 0}, training_state_dir / "training_state.pt")

    update_last_checkpoint(checkpoint_dir)
    logging.info(f"[RL_OFFLINE] Checkpoint saved → {checkpoint_dir}")


def _save_pretrained_merge_checkpoint(
    cfg: TrainRLServerPipelineConfig,
    step: int,
    total_steps: int,
    policy: nn.Module,
    preprocessor,
    postprocessor,
    suffix: str,
) -> None:
    output_dir = Path(cfg.output_dir)
    step_id = get_step_identifier(step, total_steps)
    checkpoint_dir = output_dir / CHECKPOINTS_DIR / f"{step_id}_{suffix}"

    save_checkpoint(
        checkpoint_dir=checkpoint_dir,
        step=step,
        cfg=cfg,
        policy=policy,
        optimizer=None,
        scheduler=None,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )
    if (getattr(cfg.policy, "advantage_weighting", False)
            and getattr(cfg.policy, "advantage_normalization", "batch") == "subtask"):
        import shutil
        from lerobot.rl.awr_calibration import resolve_calibration_path

        shutil.copy2(resolve_calibration_path(cfg), checkpoint_dir / "pretrained_model" / "awr_calibration.json")


    training_state_dir = checkpoint_dir / TRAINING_STATE_DIR
    training_state_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "interaction_step": 0}, training_state_dir / "training_state.pt")
    logging.info(f"[RL_OFFLINE] Pretrained-merge checkpoint ({suffix}) saved → {checkpoint_dir}")


# ── Validation probes ─────────────────────────────────────────────────────────


def _build_validation_adapter(policy, preprocessor, postprocessor, device, cfg):
    """Wrap the already-loaded training policy in a ProbablePolicy adapter
    without re-loading weights.

    Mirrors :meth:`ProbablePolicy.for_config` but reuses the existing policy.
    """
    from lerobot.probes.base import _adapter_for_type

    adapter_cls = _adapter_for_type(getattr(cfg.policy, "type", None))
    return adapter_cls(policy, preprocessor, postprocessor, device, cfg)


@dataclasses.dataclass(frozen=True)
class _ValidationProbeSpec:
    flag: str
    module_path: str
    output_subdir: str
    run_attr: str = "run"


class _ProbeConsoleFilter(logging.Filter):
    """Keep routine probe progress out of the training console."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING


@contextlib.contextmanager
def _quiet_probe_logging(probe_output_dir: str):
    """Save detailed probe logs locally while keeping the console succinct."""
    output_dir = Path(probe_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "probe.log"

    root_logger = logging.getLogger()
    existing_handlers = tuple(root_logger.handlers)
    console_handlers = [
        handler
        for handler in existing_handlers
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
    ]
    detail_handler = logging.FileHandler(log_path, mode="w")
    formatter = next(
        (handler.formatter for handler in existing_handlers if handler.formatter is not None),
        logging.Formatter("%(levelname)s %(asctime)s %(name)s:%(lineno)d %(message)s"),
    )
    detail_handler.setFormatter(formatter)
    detail_handler.setLevel(logging.DEBUG)
    root_logger.addHandler(detail_handler)

    console_filter = _ProbeConsoleFilter()
    for handler in console_handlers:
        handler.addFilter(console_filter)

    try:
        yield log_path
    except Exception:
        detail_handler.stream.write("\n" + traceback.format_exc())
        detail_handler.flush()
        raise
    finally:
        root_logger.removeHandler(detail_handler)
        detail_handler.close()
        for handler in console_handlers:
            handler.removeFilter(console_filter)


_VALIDATION_PROBES = (
    _ValidationProbeSpec("enable_objective", "lerobot.probes.objective", "objective"),
    _ValidationProbeSpec("enable_hand_terms", "lerobot.probes.hand_terms", "hand_terms"),
    _ValidationProbeSpec("enable_tip_target", "lerobot.probes.tip_target", "tip_target"),
    _ValidationProbeSpec("enable_actions", "lerobot.probes.actions", "actions"),
    _ValidationProbeSpec("enable_action_trace", "lerobot.probes.action_trace_probe", "action_trace"),
    # Legacy: plays action_trace's action_trace_records.npz (superseded by enable_future_video).
    _ValidationProbeSpec("enable_action_trace_sim", "lerobot.probes.action_trace_sim_probe", "action_trace_sim"),
    _ValidationProbeSpec("enable_future_video", "lerobot.probes.future_video_probe", "future_video"),
    _ValidationProbeSpec("enable_attention", "lerobot.probes.attention", "attention"),
    _ValidationProbeSpec("enable_critic_values_distribution", "lerobot.probes.critic", "critic"),
    _ValidationProbeSpec("enable_representations", "lerobot.probes.representations", "representations"),
    _ValidationProbeSpec("enable_set_representations", "lerobot.probes.set_representations", "set_representations"),
    _ValidationProbeSpec(
        "enable_spatial_memorization",
        "lerobot.probes.spatial_memorization_attention",
        "spatial_memorization_attention",
    ),
    _ValidationProbeSpec(
        "enable_action_drift_jacobian", "lerobot.probes.action_drift_jacobian", "action_drift_jacobian"
    ),
    _ValidationProbeSpec(
        "enable_spatial_memorization_jacobian",
        "lerobot.probes.spatial_memorization_action_jacobian",
        "spatial_memorization_action_jacobian",
    ),
    _ValidationProbeSpec(
        "enable_mem_history_influence", "lerobot.probes.mem_history_influence", "mem_history_influence"
    ),
    _ValidationProbeSpec(
        "enable_mem_history_regime", "lerobot.probes.mem_history_regime", "mem_history_regime"
    ),
    _ValidationProbeSpec(
        "enable_mem_temporal_attention", "lerobot.probes.mem_temporal_attention", "mem_temporal_attention"
    ),
    _ValidationProbeSpec("enable_future_visual_cases", "lerobot.probes.future_visual_cases", "future_visual_cases"),
    _ValidationProbeSpec("enable_metadata_steering", "lerobot.probes.metadata_steering", "metadata_steering"),
    _ValidationProbeSpec("enable_depth_modality", "lerobot.probes.depth_modality_probe", "depth_modality"),
    _ValidationProbeSpec("enable_depth_event", "lerobot.probes.depth_event_probe", "depth_event"),
    _ValidationProbeSpec("enable_attention_budget", "lerobot.probes.attention_budget", "attention_budget"),
    _ValidationProbeSpec("enable_subtask_sweep", "lerobot.probes.subtask_sweep", "subtask_sweep"),
    _ValidationProbeSpec("enable_subtask_scene_sweep", "lerobot.probes.subtask_scene_sweep", "subtask_scene_sweep"),
    _ValidationProbeSpec("enable_precision_contact_sweep", "lerobot.probes.precision_contact_sweep", "precision_contact_sweep"),
    _ValidationProbeSpec("enable_task_sweep", "lerobot.probes.task_sweep", "task_sweep"),
    _ValidationProbeSpec("enable_input_swap", "lerobot.probes.input_swap", "input_swap"),
    _ValidationProbeSpec(
        "enable_domain_representations", "lerobot.probes.domain_representations", "domain_representations"
    ),
    _ValidationProbeSpec("enable_conditions_matrix", "lerobot.probes.conditions_matrix", "conditions_matrix"),
    # Must follow conditions_matrix so both probes share one capture.
    _ValidationProbeSpec("enable_subspace_spans", "lerobot.probes.subspace_spans", "subspace_spans"),
    _ValidationProbeSpec("enable_embodiment_swap", "lerobot.probes.embodiment_swap", "embodiment_swap"),
)


def _enabled_validation_flags(probe_cfg) -> set[str]:
    return {
        field.name
        for field in dataclasses.fields(probe_cfg)
        if field.name.startswith("enable_") and bool(getattr(probe_cfg, field.name))
    }


def _validate_probe_registry(probe_cfg) -> None:
    registered = {spec.flag for spec in _VALIDATION_PROBES}
    unregistered = sorted(_enabled_validation_flags(probe_cfg) - registered)
    if unregistered:
        raise ValueError(
            "Enabled validation probe flag(s) have no generic rl_offline handler: " + ", ".join(unregistered)
        )


def _run_validation_probes(
    policy: nn.Module,
    preprocessor,
    postprocessor,
    val_dataset,
    reference_dataset,
    device,
    cfg: TrainRLServerPipelineConfig,
    step: int,
    aim_logger=None,
) -> None:
    """Dispatch every probe whose ``cfg.probe_parameters.enable_*`` flag is set.

    Each probe is wrapped in try/except so one failure doesn't kill training.
    The policy is put into eval mode for the duration and restored at the end.

    The objective probe's headline scalars are pushed to Aim under the training run's
    own step key, so held-out loss lands on the same axes as the curve it should be
    read against. It is the only probe that produces a number belonging on that chart.
    """
    p = cfg.probe_parameters
    output_root = os.path.join(cfg.output_dir, "validation", f"step_{step:08d}")
    was_training = policy.training
    policy.eval()
    # Added 2026-08-17. Grads left over from the last actor update are a full
    # trainable-param copy, and on multi-GPU rank 0 also carries DDP's flat gradient
    # buckets — so the grad-driven probes (attention_budget, mem_*, action_trace) have
    # materially less headroom here than in a single-GPU run and OOM into the per-probe
    # except below, where the failure only surfaces as a warning. The next
    # ``update_actor`` zero_grad()s anyway, and the caller clears probe-created grads on
    # the way out, so dropping them here is free.
    for parameter in policy.parameters():
        parameter.grad = None
    try:
        adapter = _build_validation_adapter(policy, preprocessor, postprocessor, device, cfg)

        _validate_probe_registry(p)

        import importlib

        for spec in _VALIDATION_PROBES:
            if not bool(getattr(p, spec.flag, False)):
                continue
            logging.info(f"[VAL step={step}] probe '{spec.output_subdir}' started")
            try:
                probe_output_dir = os.path.join(output_root, spec.output_subdir)
                with _quiet_probe_logging(probe_output_dir):
                    module = importlib.import_module(spec.module_path)
                    run_probe = getattr(module, spec.run_attr)
                    if spec.output_subdir == "actions":
                        run_probe(
                            adapter,
                            reference_dataset if reference_dataset is not None else val_dataset,
                            cfg,
                            probe_output_dir,
                            eval_dataset=val_dataset,
                        )
                    elif spec.output_subdir in {"objective", "hand_terms", "tip_target"}:
                        summary = run_probe(
                            adapter,
                            val_dataset,
                            cfg,
                            probe_output_dir,
                            train_dataset=reference_dataset,
                        )
                        if summary is not None and aim_logger is not None:
                            scalars = module.aim_scalars(summary)
                            scalars["Optimization step"] = step
                            aim_logger.log_dict(d=scalars, mode="train", custom_step_key="Optimization step")
                    elif spec.output_subdir in {"action_trace", "future_video"}:
                        run_probe(
                            adapter,
                            val_dataset,
                            cfg,
                            probe_output_dir,
                            train_dataset=reference_dataset,
                        )
                    else:
                        run_probe(adapter, val_dataset, cfg, probe_output_dir)
            except Exception as exc:
                logging.warning(f"[VAL step={step}] probe '{spec.output_subdir}' failed: {exc}")
            else:
                logging.info(f"[VAL step={step}] probe '{spec.output_subdir}' finished successfully")

        # Drop the adapter; the policy lives on in the training scope.
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        if was_training:
            policy.train()


def _load_val_dataset(cfg: TrainRLServerPipelineConfig, fallback_dataset):
    """Return the validation dataset.

    If ``cfg.val_dataset_path`` is set, load it separately (mirrors the pi05
    val pipeline). Otherwise fall back to the training offline dataset.
    """
    val_path = getattr(cfg, "val_dataset_path", None)
    if not val_path:
        return fallback_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    logging.info(f"[VAL] Loading validation dataset from {val_path}")
    ds = LeRobotDataset(
        repo_id=cfg.dataset.repo_id,
        root=val_path,
        video_backend=cfg.dataset.video_backend,
    )
    ds.delta_timestamps = None
    ds.delta_indices = None
    return ds


# ── Entry point ───────────────────────────────────────────────────────────────


def _preprocess_config_yaml(config_path: str) -> str:
    """
    Strip policy fields not valid for the active policy.type.

    Enables a single unified config YAML with both PI05 and MolmoAct2 sections:
    only the fields valid for the selected policy type survive into the
    draccus-parsed config.  Draccus rejects unknown fields, so without this
    step a shared YAML would always error when one model's fields are present
    while parsing the other model's config class.

    Returns the original path unchanged if no stripping is needed, otherwise
    returns the path to a NamedTemporaryFile with the cleaned YAML.
    """
    import yaml

    from lerobot.configs import PreTrainedConfig

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    policy_dict = raw.get("policy")
    if not isinstance(policy_dict, dict):
        return config_path

    policy_type = policy_dict.get("type")
    if not policy_type:
        return config_path

    try:
        policy_cls = PreTrainedConfig.get_choice_class(policy_type)
        valid_fields = {f.name for f in dataclasses.fields(policy_cls)} | {"type"}
        stripped = {k: v for k, v in policy_dict.items() if k in valid_fields}
        if len(stripped) == len(policy_dict):
            return config_path  # nothing to strip
        raw["policy"] = stripped
    except Exception:
        return config_path  # fall back on any error

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, prefix="rl_offline_cfg_")
    yaml.dump(raw, tmp, allow_unicode=True)
    tmp.close()
    return tmp.name


def _extract_config_path_args(args: list[str]) -> tuple[str | None, list[str]]:
    """Accept both LeRobot's --config_path and the common --config spelling."""
    config_path = None
    filtered: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("--config_path="):
            config_path = arg.split("=", 1)[1]
        elif arg.startswith("--config="):
            config_path = arg.split("=", 1)[1]
        elif arg in {"--config_path", "--config"}:
            if i + 1 >= len(args):
                raise ValueError(f"{arg} expects a path argument.")
            config_path = args[i + 1]
            i += 1
        else:
            filtered.append(arg)
        i += 1
    return config_path, filtered


@parser.wrap()
def offline_train_cli(cfg: TrainRLServerPipelineConfig):
    """CLI entry point — called after model registration and YAML pre-processing."""
    offline_train(cfg, job_name=cfg.job_name)
    logging.info("[RL_OFFLINE] Done.")


def main() -> None:
    """
    Real entry point.

    1. Register all model-specific configs so draccus can find their classes.
    2. Pre-process the YAML to strip fields that belong to the inactive model.
    3. Delegate to offline_train_cli (parser.wrap handles config parsing).
    """
    # Register before parsing so draccus can resolve policy.type.
    import lerobot.rl.flux3.rl_flux3  # noqa: F401 — registers Flux3RLConfig
    import lerobot.rl.gym_manipulator  # noqa: F401 — registers robot/sim/camera/teleop choices
    import lerobot.rl.molmoact2.rl_molmoact2  # noqa: F401 — registers MolmoAct2RLConfig
    import lerobot.rl.pi05.rl_pi05  # noqa: F401 — registers PI05RLConfig
    import lerobot.rl.tinyflux.rl_tinyflux  # noqa: F401 — registers TinyFluxRLConfig
    from lerobot.robots import rebot_b601_follower, so_follower  # noqa: F401 — registers robot configs
    from lerobot.teleoperators import rebot_102_leader, so_leader  # noqa: F401 — registers teleop configs

    cli_args = sys.argv[1:]
    config_path, remaining_args = _extract_config_path_args(cli_args)
    if config_path:
        processed = _preprocess_config_yaml(config_path)
        # Swap in normalized form so parser.wrap picks it up regardless of
        # whether the user passed --config, --config_path, or a space-separated value.
        sys.argv = [sys.argv[0], *remaining_args, f"--config_path={processed}"]

    offline_train_cli()  # type: ignore[call-arg]  # @parser.wrap rewrites signature


def _build_on_each_process_main_first(runtime: TrainingRuntime, factory):
    """Run cache/download-prone construction on rank 0 before the other ranks."""
    result = factory() if runtime.is_main_process else None
    runtime.wait_for_everyone()
    if not runtime.is_main_process:
        result = factory()
    runtime.wait_for_everyone()
    return result


def _validate_distributed_config(
    cfg: TrainRLServerPipelineConfig,
    runtime: TrainingRuntime,
) -> None:
    accumulation = int(getattr(cfg.policy, "gradient_accumulation_steps", 1))
    effective_batch = int(cfg.batch_size) * accumulation * runtime.num_processes
    logging.info(
        "[RL_OFFLINE] ranks=%d  batch/rank=%d  accumulation=%d  effective_batch=%d",
        runtime.num_processes,
        cfg.batch_size,
        accumulation,
        effective_batch,
    )
    if runtime.num_processes == 1:
        return

    errors = []
    if cfg.policy.type != "molmoact2_rl":
        errors.append("policy.type must be 'molmoact2_rl'")
    if not bool(getattr(cfg, "skip_critic", False)):
        errors.append("skip_critic must be true")
    if float(getattr(cfg.policy, "subtask_loss_weight", 0.0)) != 0.0:
        errors.append("policy.subtask_loss_weight must be 0.0")
    if torch.device(cfg.policy.storage_device).type == "cuda":
        errors.append("policy.storage_device must be CPU-backed")
    if errors:
        raise ValueError("Unsupported multi-process rl_offline configuration:\n  - " + "\n  - ".join(errors))
    if effective_batch != 128:
        logging.warning(
            "[RL_OFFLINE] Effective global batch is %d, not the current baseline 128. "
            "Set accumulation explicitly if this is not intentional.",
            effective_batch,
        )


def offline_train(
    cfg: TrainRLServerPipelineConfig,
    job_name: str | None = None,
    accelerator=None,
) -> None:
    from lerobot.utils.import_utils import require_package

    require_package("accelerate", extra="training")
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs

    cfg.validate()
    cfg.env.task = cfg.policy.task
    future_cfg = getattr(cfg.policy, "future_visual_loss", None)
    if future_cfg is not None and future_cfg.enabled:
        if getattr(getattr(cfg, "diverse", None), "enabled", False):
            raise ValueError(
                "future_visual_loss currently supports LeRobot replay datasets; "
                "the source-native diverse actor cache does not supply future RGB targets."
            )
        if not getattr(getattr(cfg.policy, "memory", None), "metadata_enabled", False):
            raise ValueError("future_visual_loss requires memory.metadata_enabled for mistake weights.")

    if accelerator is None:
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        # Added 2026-08-17. Non-main ranks idle inside a barrier while rank 0 runs the
        # probe suite, ValLoss and checkpoint saves. NCCL's default collective timeout
        # is 600s (accelerate forwards no override), and the full probe suite on a 5B
        # policy runs far longer than that — the watchdog then tears down every idle
        # rank while training itself looks healthy. Revert this handler if the process
        # group needs the stock timeout back.
        pg_kwargs = InitProcessGroupKwargs(
            timeout=timedelta(seconds=int(os.environ.get("RL_OFFLINE_PG_TIMEOUT_S", 4 * 3600)))
        )
        requested_device = getattr(cfg.policy, "learner_device", None) or cfg.policy.device
        accelerator = Accelerator(
            step_scheduler_with_optimizer=False,
            mixed_precision="no",
            kwargs_handlers=[ddp_kwargs, pg_kwargs],
            cpu=str(requested_device).startswith("cpu"),
        )
    runtime = TrainingRuntime(accelerator)

    if job_name is None:
        job_name = cfg.job_name
    if job_name is None:
        raise ValueError("job_name must be set in config or passed explicitly.")

    output_dir = (
        getattr(cfg, "offline_output_dir", None) or getattr(cfg, "output_dir_offline", None) or cfg.output_dir
    )
    if output_dir is None:
        raise ValueError("offline_output_dir or output_dir must be set.")
    cfg.output_dir = str(output_dir)

    log_dir = os.path.join(cfg.output_dir, "logs")
    if runtime.is_main_process:
        os.makedirs(log_dir, exist_ok=True)
    runtime.wait_for_everyone()
    log_file = os.path.join(log_dir, f"rl_offline_{job_name}.log")
    init_logging(
        log_file=log_file if runtime.is_main_process else None,
        display_pid=False,
        accelerator=accelerator,
    )
    if runtime.is_main_process:
        logging.info(f"[RL_OFFLINE] Logging → {log_file}")
        logging.info(pformat(cfg.to_dict()))

    if cfg.dataset is None:
        raise ValueError("cfg.dataset is required for offline training.")
    _validate_distributed_config(cfg, runtime)

    if cfg.aim.enable and getattr(cfg.aim, "offline_experiment", None):
        cfg.aim.experiment = cfg.aim.offline_experiment
    aim_logger = AimLogger(cfg) if runtime.is_main_process and cfg.aim.enable and cfg.aim.experiment else None
    if aim_logger is None and runtime.is_main_process:
        logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    # All ranks use the same seed until DDP has synchronized model parameters.
    if cfg.seed is not None:
        set_seed(seed=cfg.seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True

    shutdown_event = ProcessSignalHandler(use_threads=True, display_pid=False).shutdown_event
    run_offline_training(
        cfg=cfg,
        aim_logger=aim_logger,
        shutdown_event=shutdown_event,
        training_runtime=runtime,
    )


# ── Core loop ─────────────────────────────────────────────────────────────────


def run_offline_training(
    cfg: TrainRLServerPipelineConfig,
    aim_logger: AimLogger | None,
    shutdown_event,
    training_runtime: TrainingRuntime | None = None,
) -> None:
    """
    Model-agnostic offline training loop.

    Data flow:
        offline dataset → ReplayBuffer → iterator
            → trainer.update_critic(online_iter=iterator, offline_iter=None)
            → trainer.update_target_networks(policy)          [if not skip_critic]
            → trainer.update_actor(online_iter=iterator, ...)
            → trainer.log_metrics(...)
    """
    # ── Config unpacking ──────────────────────────────────────────────────────
    if training_runtime is None:
        requested_device = getattr(cfg.policy, "learner_device", None) or cfg.policy.device
        local_device = get_safe_torch_device(try_device=requested_device, log=True)
        training_runtime = TrainingRuntime(device=local_device)
    runtime = training_runtime
    device = runtime.device
    storage_device = get_safe_torch_device(try_device=cfg.policy.storage_device)
    _validate_distributed_config(cfg, runtime)

    offline_steps = cfg.policy.offline_steps
    utd_ratio = getattr(cfg.policy, "utd_ratio", 1)
    critic_warmup_steps = getattr(cfg.policy, "critic_warmup_steps", 0)
    policy_update_freq = getattr(cfg.policy, "policy_update_freq", 1)
    skip_critic = getattr(cfg, "skip_critic", False)
    from lerobot.rl.data_sources.frame_exclusions import validate_exclusion_training_mode
    validate_exclusion_training_mode(cfg)
    gradient_accumulation_steps = getattr(cfg.policy, "gradient_accumulation_steps", 1)
    clip_grad_norm_value = getattr(cfg.policy, "optimizer_grad_clip_norm", 1.0)
    async_prefetch = getattr(cfg.policy, "async_prefetch", False)
    log_freq = cfg.log_freq
    save_freq = getattr(cfg, "offline_save_freq", None) or cfg.save_freq
    saving_checkpoint = cfg.save_checkpoint
    fps = cfg.env.fps
    future_cfg = getattr(cfg.policy, "future_visual_loss", None)

    cast_to_bf16_fn = cast_to_bf16 if getattr(cfg.policy, "dtype", None) == "bfloat16" else None

    if (getattr(cfg.policy, "advantage_weighting", False)
            and getattr(cfg.policy, "advantage_normalization", "batch") == "subtask"
            and not skip_critic):
        raise ValueError("Subtask AWR uses a frozen critic; set skip_critic: true and critic_pretrained_path.")

    logging.info(f"[RL_OFFLINE] offline_steps={offline_steps}  skip_critic={skip_critic}")

    online_rounds_cfg = getattr(cfg, "online_rounds", None)
    online_rounds_enabled = bool(online_rounds_cfg is not None and online_rounds_cfg.enabled)
    should_save_opt_state = bool(getattr(cfg, "save_optimizer_state", False)) or (
        online_rounds_enabled and bool(getattr(online_rounds_cfg, "save_optimizer_state", True))
    )
    keep_only_latest_opt_state = (
        bool(getattr(online_rounds_cfg, "keep_only_latest_optimizer_state", True))
        if online_rounds_enabled
        else bool(getattr(cfg, "keep_only_latest_optimizer_state", True))
    )
    explicit_resume_ckpt = getattr(cfg, "resume_from_checkpoint", None)
    want_resume_last = bool(getattr(cfg, "resume_from_last", False)) or (
        online_rounds_enabled and bool(getattr(online_rounds_cfg, "resume_from_last", False))
    )
    resume_ckpt_dir: Path | None = None
    if explicit_resume_ckpt:
        cand = Path(explicit_resume_ckpt).expanduser()
        if cand.name == "pretrained_model":
            cand = cand.parent
        if not (cand / "pretrained_model").is_dir():
            raise FileNotFoundError(
                f"resume_from_checkpoint={explicit_resume_ckpt!r} does not contain pretrained_model/."
            )
        resume_ckpt_dir = cand.resolve()
        cfg.policy.pretrained_path = resume_ckpt_dir / "pretrained_model"
        logging.info(f"[RL_OFFLINE] Resuming policy & optimizer state from {resume_ckpt_dir}")
    elif want_resume_last:
        last_link = Path(cfg.output_dir) / CHECKPOINTS_DIR / "last"
        if not (last_link / "pretrained_model").is_dir():
            raise FileNotFoundError(
                f"resume_from_last=True, but no saved checkpoint found at {last_link}."
            )
        resume_ckpt_dir = last_link.resolve()
        cfg.policy.pretrained_path = resume_ckpt_dir / "pretrained_model"
        logging.info(f"[RL_OFFLINE] Resuming policy weights from {cfg.policy.pretrained_path}")

    # ── Build policy via Trainer ──────────────────────────────────────────────
    trainer = Trainer.for_config(cfg)

    # Accelerator owns rank-local placement (including CUDA_VISIBLE_DEVICES remapping).
    cfg.policy.device = str(device)
    policy = _build_on_each_process_main_first(
        runtime,
        lambda: trainer.make_policy(cfg),
    )

    assert isinstance(policy, nn.Module)
    policy.train()

    # ── Critic initialisation (before freeze so freeze_model can see it) ──────
    # A checkpoint that carries critic.* tensors already built and loaded its critic
    # in _load_as_safetensor; re-running init_critic here would replace those weights
    # with a fresh random head (probe passes and resumes read the trained critic).
    # A critic-training run (skip_critic: false) gets a target; an actor run that only
    # scores its batch with a loaded critic (critic_pretrained_path) gets none.
    critic_pretrained_path = getattr(cfg.policy, "critic_pretrained_path", None)
    if (not skip_critic or critic_pretrained_path is not None) and not hasattr(policy, "critic"):
        _init_critic = getattr(policy, "init_critic", None)
        if callable(_init_critic):
            _init_critic(with_target=not skip_critic)
    # Critic from another checkpoint (e.g. a critic-only run) on top of whatever actor
    # was just built; explicit, so it also wins over a critic that came with pretrained_path.
    if critic_pretrained_path is not None:
        policy.load_critic(str(critic_pretrained_path))
        logging.info(f"[RL_OFFLINE] critic loaded from {critic_pretrained_path} (target: {not skip_critic})")

    # ── Freeze layers ─────────────────────────────────────────────────────────
    trainer.freeze_model(policy, cfg)

    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    logging.info(f"[RL_OFFLINE] Trainable params: {len(trainable)}")

    # ── Offline dataset & replay buffer ───────────────────────────────────────
    sources = get_offline_dataset_sources(cfg)
    if not sources:
        raise ValueError("Offline training requires at least one dataset source.")
    normalization_source = sources[0]
    logging.info(
        "[RL_OFFLINE] Loading normalization source %s from %s",
        normalization_source.name,
        normalization_source.root,
    )
    offline_dataset = _build_on_each_process_main_first(
        runtime,
        lambda: load_offline_dataset(cfg, normalization_source),
    )
    pool_lowdim_stats(cfg, offline_dataset, is_main_process=runtime.is_main_process)

    # ── Preprocessors ─────────────────────────────────────────────────────────
    preprocessor, postprocessor = _build_on_each_process_main_first(
        runtime,
        lambda: trainer.make_processors(
            cfg, dataset=offline_dataset, is_main_process=runtime.is_main_process
        ),
    )
    policy.preprocessor = preprocessor
    policy.postprocessor = postprocessor

    # ── Optimizers ────────────────────────────────────────────────────────────
    raw_optimizers = build_named_adamw_optimizers(
        trainer.get_optimizer_groups(policy, cfg),
        cfg.policy,
        seed=int(cfg.seed or 0),
    )
    pretrained_merges = build_pretrained_merges(
        optimizers=raw_optimizers,
        alpha=float(getattr(cfg.policy, "pretrained_merge_alpha", 0.0)),
        every_n_steps=int(getattr(cfg.policy, "pretrained_merge_every_n_steps", 0)),
        targets=list(getattr(cfg.policy, "pretrained_merge_targets", [])),
    )
    runtime.wait_for_everyone()
    policy, optimizers = runtime.prepare_model_and_optimizers(policy, raw_optimizers)
    raw_policy = runtime.unwrap_model(policy)
    policy.train()

    # ── LR schedulers ─────────────────────────────────────────────────────────
    # Step counts are per optimizer group, not global: the critic steps utd_ratio
    # times per loop iteration, while the actor is idle until critic_warmup_steps
    # and then only fires every policy_update_freq. Accelerate was created with
    # step_scheduler_with_optimizer=False, so each scheduler advances exactly where
    # this loop steps its optimizer.
    online_rounds_cfg = getattr(cfg, "online_rounds", None)
    online_rounds_enabled = bool(online_rounds_cfg is not None and online_rounds_cfg.enabled)

    actor_steps = (
        offline_steps
        if skip_critic
        else max(0, offline_steps - critic_warmup_steps) // max(1, policy_update_freq)
    )
    saved_cooldown = getattr(cfg.policy, "scheduler_cooldown_steps", None)
    if online_rounds_enabled:
        est_steps_per_round = max(
            int(online_rounds_cfg.steps_per_round),
            int((online_rounds_cfg.train_seconds or 0) * 2) or 200,
        )
        actor_steps += int(online_rounds_cfg.max_rounds) * est_steps_per_round
        if online_rounds_cfg.disable_lr_cooldown and saved_cooldown is not None:
            cfg.policy.scheduler_cooldown_steps = 0
    try:
        schedulers = build_named_schedulers(
            optimizers,
            cfg.policy,
            num_training_steps={
                "policy": actor_steps,
                "depth": actor_steps,
                "critic": 0 if skip_critic else offline_steps * max(1, utd_ratio),
            },
        )
    finally:
        if online_rounds_enabled and online_rounds_cfg.disable_lr_cooldown and saved_cooldown is not None:
            cfg.policy.scheduler_cooldown_steps = saved_cooldown

    resumed_step = 0
    resumed_online_lr_scaled = False
    if resume_ckpt_dir is not None:
        from lerobot.rl.online_rounds import load_online_optimizer_state

        resumed_step, resumed_online_lr_scaled = load_online_optimizer_state(
            resume_ckpt_dir,
            optimizers=optimizers,
            schedulers=schedulers,
            respect_current_schedule=not online_rounds_enabled,
        )

    # Model creation was identically seeded and DDP has now synchronized weights.
    # From here onward, replay draws and dropout must differ between ranks.
    if cfg.seed is not None:
        set_seed(int(cfg.seed) + runtime.process_index)
    elif runtime.num_processes > 1:
        set_seed(runtime.process_index)

    # ── Zero-step validation fast-path (flux3_rl on Spark without replay memmap cache) ──
    if offline_steps == 0 and cfg.policy.type == "flux3_rl" and not online_rounds_enabled:
        val_dataset = (
            _load_val_dataset(cfg, fallback_dataset=offline_dataset)
            if runtime.is_main_process
            else offline_dataset
        )
        runtime.wait_for_everyone()
        if bool(getattr(cfg, "val_on_start", False)):
            if runtime.is_main_process:
                _run_validation_probes(
                    policy=raw_policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    val_dataset=val_dataset,
                    reference_dataset=offline_dataset,
                    device=device,
                    cfg=cfg,
                    step=cfg.val_step_on_start,
                    aim_logger=aim_logger,
                )
                for parameter in raw_policy.parameters():
                    parameter.grad = None
            runtime.wait_for_everyone()
        if runtime.is_main_process:
            logging.info("[RL_OFFLINE] Validation-only pass complete (offline_steps=0).")
        return

    # ── Replay buffer ─────────────────────────────────────────────────────────
    memory_cfg = getattr(cfg.policy, "memory", None)
    history_offsets = memory_cfg.history_offsets(fps) if memory_cfg is not None else None
    if history_offsets is not None:
        window = ", ".join(f"-{t:g}s" for t in memory_cfg.history_times_seconds())
        logging.info(
            f"[RL_OFFLINE] History lookback {window} (steps @ {fps} fps): {history_offsets}"
        )

    if getattr(cfg, "cache_policy", "fallback") == "require":
        cache_dir = getattr(cfg, "buffer_cache_dir", None)
        cached = (
            None
            if cache_dir is None
            else ReplayBuffer.find_cache(
                offline_dataset,
                cache_dir,
                state_keys=buffer_state_keys(cfg, offline_dataset),
                image_storage_dtype=getattr(cfg.policy, "image_storage_dtype", "bfloat16"),
                image_storage_size=getattr(cfg.policy, "image_storage_size", (224, 224)),
                image_stride=getattr(cfg.policy, "image_stride", 1),
            )
        )
        if cached is None:
            raise FileNotFoundError(
                f"No matching replay cache for normalization source {normalization_source.name!r} "
                f"({normalization_source.root}) under {cache_dir!r}."
            )

    offline_replay_buffer = _build_on_each_process_main_first(
        runtime,
        lambda: ReplayBuffer.from_lerobot_dataset(
            offline_dataset,
            device=device,
            state_keys=buffer_state_keys(cfg, offline_dataset),
            storage_device=storage_device,
            optimize_memory=True,
            capacity=cfg.policy.offline_buffer_capacity,
            reward_normalization_constant=cfg.policy.reward_normalization_constant,
            terminal_failure_reward=cfg.policy.terminal_failure_reward,
            cache_dir=getattr(cfg, "buffer_cache_dir", None),
            image_storage_dtype=getattr(cfg.policy, "image_storage_dtype", "bfloat16"),
            image_storage_size=getattr(cfg.policy, "image_storage_size", (224, 224)),
            image_stride=getattr(cfg.policy, "image_stride", 1),
            history_offsets=history_offsets,
        ),
    )
    offline_replay_buffer.dataset = offline_dataset
    offline_replay_buffer.offline_source = normalization_source
    materialize_dataset_labels(
        offline_replay_buffer,
        offline_dataset,
        offline_dataset,
        source_index=0,
        is_main_process=runtime.is_main_process,
        require_depth_gripper_event_labels=bool(
            getattr(getattr(cfg.policy, "depth_gripper_event_loss", None), "enabled", False)
        ),
        embodiment=normalization_source.embodiment,
        gripper_torque=getattr(cfg.policy, "gripper_torque", None),
        velocity=getattr(cfg.policy, "velocity", False),
        tip_target=getattr(cfg.policy, "tip_target", False),
    )
    if memory_cfg is not None and memory_cfg.metadata_enabled:
        offline_replay_buffer.materialize_metadata(*load_metadata_rows(offline_dataset.root))
    additional_buffers = _build_on_each_process_main_first(
        runtime,
        lambda: load_additional_offline_buffers(
            cfg=cfg,
            main_dataset=offline_dataset,
            device=device,
            storage_device=storage_device,
            is_main_process=runtime.is_main_process,
            history_offsets=history_offsets,
            memory_cfg=memory_cfg,
        ),
    )
    # Additional datasets may have extended the subtask vocabulary via the remap.
    trainer.sync_subtask_vocabulary(preprocessor, offline_dataset, is_main_process=runtime.is_main_process)

    offline_buffers = [offline_replay_buffer, *additional_buffers]
    critic_reward_mode = str(getattr(cfg.policy, "critic_reward_mode", "episode"))
    critic_mistake_penalty = float(getattr(cfg.policy, "critic_mistake_penalty", 0.0))
    for buffer in offline_buffers:
        buffer.configure_critic_rewards(
            critic_reward_mode, critic_mistake_penalty,
            bootstrap_subtasks=bool(getattr(cfg.policy, "advantage_bootstrap_subtasks", False)),
        )
        if future_cfg is not None and future_cfg.enabled:
            source_fps = float(getattr(buffer.dataset, "fps", fps))
            offset_float = future_cfg.horizon_seconds * source_fps
            offset = round(offset_float)
            if abs(offset_float - offset) > 1e-6:
                raise ValueError("future_visual_loss horizon must land on an exact dataset frame.")
            buffer.configure_future_images(
                offset, [key for key in buffer.states if key.startswith("observation.images.")]
            )
        trainer.prepare_buffer(buffer, cfg)
    if critic_reward_mode == "subtask":
        logging.info(
            "[RL_OFFLINE] Critic reward mode: subtask "
            f"(normalizer={cfg.policy.reward_normalization_constant}, "
            f"mistake-entry penalty={critic_mistake_penalty}, "
            f"bootstrap subtasks={getattr(cfg.policy, 'advantage_bootstrap_subtasks', False)})"
        )
    logging.info(
        f"[RL_OFFLINE] Buffer: {sum(len(b) for b in offline_buffers)} samples "
        f"({len(offline_buffers)} sources)"
    )

    # ── Training info ─────────────────────────────────────────────────────────
    n_trainable = sum(p.numel() for p in raw_policy.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in raw_policy.parameters())
    logging.info(colored("=" * 70, "yellow", attrs=["bold"]))
    logging.info(colored("RL_OFFLINE — generic offline training", "yellow", attrs=["bold"]))
    logging.info(colored("=" * 70, "yellow", attrs=["bold"]))
    logging.info(f"  policy type : {cfg.policy.type}")
    logging.info(f"  task        : {cfg.env.task}")
    logging.info(f"  steps       : {offline_steps}")
    logging.info(f"  skip_critic : {skip_critic}")
    # precision=0 rounds 4.59B and 5.45B to the same "5B", which reads as "nothing is
    # frozen" when the freeze schedule is in fact working. Show the percentage too.
    logging.info(
        f"  trainable   : {format_big_number(n_trainable, precision=2)} / "
        f"{format_big_number(n_total, precision=2)} "
        f"({100 * n_trainable / max(n_total, 1):.1f}%)"
    )
    logging.info(colored("=" * 70, "yellow", attrs=["bold"]))

    # ── Iterator ─────────────────────────────────────────────────────────────
    diverse_buffer = None
    calibration_groups = None
    diverse_cfg = getattr(cfg, "diverse", None)
    if diverse_cfg is not None and diverse_cfg.enabled:
        from lerobot.rl.data_sources.diverse_integration import (
            align_rebot_buffers,
            build_diverse_buffer,
            build_mixture_groups,
            probe_rebot_caches,
            sample_spec_from_config,
        )
        from lerobot.rl.data_sources.diverse_mixture import (
            MixtureTelemetry,
            make_hierarchical_offline_iterator,
            observed,
        )

        spec = sample_spec_from_config(cfg)
        if diverse_cfg.probe_rebot_caches:
            # Reuse or rebuild is decided here, before anything expensive: a ReBot cache
            # whose stride cannot address the -6 s lookback would otherwise train on
            # silently wrong history rows.
            cache_dirs = [
                buffer.cache_dir
                for buffer in offline_buffers
                if getattr(buffer, "cache_dir", None) is not None
            ]
            if cache_dirs:
                probe_rebot_caches(
                    cache_dirs,
                    history_offsets_frames=(
                        memory_cfg.history_offsets_frames(fps) if memory_cfg is not None else []
                    ),
                    depth_role=spec.depth_role,
                )
        diverse_buffer = _build_on_each_process_main_first(
            runtime,
            lambda: build_diverse_buffer(
                cfg,
                diverse_cfg,
                main_dataset=offline_dataset,
                device=device,
                seed=int(cfg.seed or 0),
                rank=runtime.process_index,
                world_size=runtime.num_processes,
                is_main_process=runtime.is_main_process,
            ),
        )
        # The diverse strings joined the master vocabulary; re-pin the prompt's copy.
        trainer.sync_subtask_vocabulary(
            preprocessor, offline_dataset, is_main_process=runtime.is_main_process
        )
        groups = build_mixture_groups(
            diverse_cfg,
            align_rebot_buffers(
                offline_buffers, diverse_cfg, spec, is_main_process=runtime.is_main_process
            ),
            diverse_buffer,
            rebot_weights=get_offline_dataset_weights(cfg),
            action_chunk_size=cfg.policy.n_action_steps,
        )
        calibration_groups = groups
        mixture_telemetry = MixtureTelemetry()
        buf_iter = observed(
            make_hierarchical_offline_iterator(
                groups,
                batch_size=cfg.batch_size,
                async_prefetch=False,  # the diverse half reads memmaps on this thread
                queue_size=2,
                action_chunk_size=cfg.policy.n_action_steps,
                proportional=bool(diverse_cfg.rebot_group_weights),
                seed=int(cfg.seed or 0) + runtime.process_index,
            ),
            mixture_telemetry,
            depth_key=f"depth.{spec.depth_role}.depth",
        )
        logging.info(
            "[RL_OFFLINE] Mixed collection: %d ReBot buffers + %d diverse anchors "
            "(outer weights rebot=%.2f diverse=%.2f, inner=%s)",
            len(offline_buffers),
            len(diverse_buffer),
            diverse_cfg.rebot_weight,
            diverse_cfg.weight,
            diverse_cfg.group_weight,
        )
    else:
        mixture_telemetry = None
        # The ReBot cache spells its views top/wrist and carries no action_layout_id. A
        # role-shaped policy (per-layout stats, absent external_1) needs the same
        # alignment the mixture applies to its ReBot half; a rig-shaped policy
        # (top/wrist keys) keeps the raw buffers.
        if on_canonical_roles(cfg.policy.input_features):
            from lerobot.rl.data_sources.diverse_integration import (
                align_rebot_buffers,
                sample_spec_from_config,
            )

            offline_buffers = align_rebot_buffers(
                offline_buffers,
                diverse_cfg,
                sample_spec_from_config(cfg),
                is_main_process=runtime.is_main_process,
            )
        buf_iter = make_combined_offline_iterator(
            buffers=offline_buffers,
            batch_size=cfg.batch_size,
            async_prefetch=async_prefetch,
            queue_size=2,
            action_chunk_size=cfg.policy.n_action_steps,
            weights=get_offline_dataset_weights(cfg),
        )

    # Frozen AWR statistics come only from training draws, after the complete
    # collection vocabulary and the real successor-state sampler are installed.
    if (getattr(cfg.policy, "advantage_weighting", False)
            and getattr(cfg.policy, "advantage_normalization", "batch") == "subtask"):
        from lerobot.rl.awr_calibration import expected_training_groups, prepare_calibration

        expected = expected_training_groups(offline_buffers, diverse_buffer, trainer, preprocessor, cfg)
        from lerobot.rl.awr_coverage import TrainingCoverageSampler
        if calibration_groups is None:
            from lerobot.rl.data_sources.diverse_mixture import MixtureGroup
            from lerobot.rl.offline_dataset_utils import _weighted_batch_sizes
            # Legacy non-diverse replay uses fixed quotas rather than multinomial draws.
            quotas = _weighted_batch_sizes(cfg.batch_size, get_offline_dataset_weights(cfg))
            calibration_groups = [MixtureGroup("rebot", offline_buffers, inner_weights=quotas)]
        coverage_sampler = TrainingCoverageSampler(calibration_groups, trainer, preprocessor, cfg)
        prepare_calibration(trainer, raw_policy, buf_iter, preprocessor, cfg, runtime, expected,
                            coverage_sampler=coverage_sampler)
        if cfg.policy.advantage_calibration_only:
            logging.info("[AWR] Calibration complete; no actor or critic optimizer steps were taken.")
            return

    # ── Validation dataset (used by probes) ───────────────────────────────────
    # Deliberately ReBot-only. This run trains on every accepted diverse episode, so
    # there is no held-out diverse split to load; corpus and unit diagnostics cover it
    # instead. A split-shaped object sitting here is how that decision gets reversed.
    val_dataset = (
        _load_val_dataset(cfg, fallback_dataset=offline_dataset)
        if runtime.is_main_process
        else offline_dataset
    )
    runtime.wait_for_everyone()
    val_freq = int(getattr(cfg, "val_freq", 0) or 0)
    val_on_start = bool(getattr(cfg, "val_on_start", False))

    # Held-out validation loss at val_loss_freq (defaults to log_freq when None). Only rank 0 owns its packed CPU cache.
    val_loss_frames = int(getattr(cfg, "val_loss_frames", 0) or 0)
    raw_val_loss_freq = getattr(cfg, "val_loss_freq", None)
    val_loss_freq = int(raw_val_loss_freq) if raw_val_loss_freq is not None else max(1, int(log_freq))
    if hasattr(trainer, "warm_training_policy"):
        trainer.warm_training_policy(
            raw_policy,
            offline_dataset,
            device,
            cfg,
            offload_now=not (runtime.is_main_process and val_loss_frames > 0),
        )
    val_loss = None
    if runtime.is_main_process and val_loss_frames > 0:
        if cfg.policy.type == "molmoact2_rl":
            from lerobot.rl.molmoact2.val_loss import ValLoss

            val_loss = ValLoss(val_dataset, preprocessor, cfg, device, n_frames=val_loss_frames, batch_size=8)
        elif cfg.policy.type == "flux3_rl":
            from lerobot.rl.flux3.val_loss import ValLoss as Flux3ValLoss

            val_loss = Flux3ValLoss(
                val_dataset, raw_policy, preprocessor, cfg, device, n_frames=val_loss_frames
            )
    if getattr(cfg.policy, "offload_text_encoder", False) and hasattr(raw_policy, "offload_text_encoder"):
        raw_policy.offload_text_encoder()
    runtime.wait_for_everyone()

    if val_on_start:
        runtime.wait_for_everyone()
        if runtime.is_main_process:
            _run_validation_probes(
                policy=raw_policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                val_dataset=val_dataset,
                reference_dataset=offline_dataset,
                device=device,
                cfg=cfg,
                step=cfg.val_step_on_start,
                aim_logger=aim_logger,
            )
            for parameter in raw_policy.parameters():
                parameter.grad = None
            raw_policy.train()
        runtime.wait_for_everyone()

    # ── Main loop ─────────────────────────────────────────────────────────────
    optimization_step = resumed_step
    last_offline_saved_step = resumed_step

    while optimization_step < offline_steps:
        local_shutdown = shutdown_event is not None and shutdown_event.is_set()
        if runtime.any_process(local_shutdown):
            if runtime.is_main_process:
                logging.info("[RL_OFFLINE] Shutdown signal — saving progress and exiting all ranks.")
                if saving_checkpoint and optimization_step > last_offline_saved_step:
                    _save_checkpoint(
                        cfg=cfg,
                        step=optimization_step,
                        total_steps=offline_steps,
                        policy=raw_policy,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                    )
                    ckpt_dir = get_step_checkpoint_dir(Path(cfg.output_dir), offline_steps, optimization_step)
                    trainer.save_training_state(ckpt_dir / TRAINING_STATE_DIR)
                    if should_save_opt_state:
                        from lerobot.rl.online_rounds import save_online_optimizer_state

                        save_online_optimizer_state(
                            ckpt_dir,
                            step=optimization_step,
                            optimizers=optimizers,
                            schedulers=schedulers,
                            online_lr_scaled=resumed_online_lr_scaled,
                            keep_only_latest=keep_only_latest_opt_state,
                        )
                    last_offline_saved_step = optimization_step
            runtime.wait_for_everyone()
            break

        t0 = time.time()

        if runtime.is_main_process and optimization_step % 10 == 0:
            print(f"[RL_OFFLINE] step {optimization_step}/{offline_steps}")

        # ── Critic updates (UTD - 1 extra rounds before the last combined step) ──
        if not skip_critic:
            for _ in range(utd_ratio - 1):
                trainer.update_critic(
                    policy=policy,
                    optimizers=optimizers,
                    online_iter=buf_iter,
                    offline_iter=None,
                    device=device,
                    cfg=cfg,
                    preprocessor=preprocessor,
                    dataset_repo_id=None,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    clip_grad_norm_value=clip_grad_norm_value,
                    cast_to_bf16_fn=cast_to_bf16_fn,
                    optimization_step=optimization_step,
                    training_runtime=runtime,
                )
                step_named_schedulers(schedulers, "critic")
                trainer.update_target_networks(policy)

        # ── Critic update (last / only round) + optional actor update ─────────
        training_infos: dict = {}

        if skip_critic:
            # Actor-only mode — no critic forward/backward in the offline loop.
            training_infos = trainer.update_actor(
                policy=policy,
                optimizers=optimizers,
                online_iter=buf_iter,
                offline_iter=None,
                preprocessor=preprocessor,
                dataset=offline_dataset,
                device=device,
                cfg=cfg,
                dataset_repo_id=None,
                gradient_accumulation_steps=gradient_accumulation_steps,
                clip_grad_norm_value=clip_grad_norm_value,
                cast_to_bf16_fn=cast_to_bf16_fn,
                optimization_step=optimization_step,
                training_runtime=runtime,
            )
            step_named_schedulers(schedulers, "policy", "depth")
        else:
            # Full RL: critic then actor (respecting critic_warmup_steps)
            critic_infos = trainer.update_critic(
                policy=policy,
                optimizers=optimizers,
                online_iter=buf_iter,
                offline_iter=None,
                device=device,
                cfg=cfg,
                preprocessor=preprocessor,
                dataset_repo_id=None,
                gradient_accumulation_steps=gradient_accumulation_steps,
                clip_grad_norm_value=clip_grad_norm_value,
                cast_to_bf16_fn=cast_to_bf16_fn,
                optimization_step=optimization_step,
                training_runtime=runtime,
            )
            step_named_schedulers(schedulers, "critic")
            trainer.update_target_networks(policy)
            training_infos.update(critic_infos)

            if optimization_step >= critic_warmup_steps and optimization_step % policy_update_freq == 0:
                actor_infos = trainer.update_actor(
                    policy=policy,
                    optimizers=optimizers,
                    online_iter=buf_iter,
                    offline_iter=None,
                    preprocessor=preprocessor,
                    dataset=offline_dataset,
                    device=device,
                    cfg=cfg,
                    dataset_repo_id=None,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    clip_grad_norm_value=clip_grad_norm_value,
                    cast_to_bf16_fn=cast_to_bf16_fn,
                    optimization_step=optimization_step,
                    training_runtime=runtime,
                )
                step_named_schedulers(schedulers, "policy", "depth")
                training_infos.update(actor_infos)

        merge_fires = any(merge.should_merge(optimization_step) for merge in pretrained_merges.values())
        if merge_fires:
            runtime.wait_for_everyone()
            if runtime.is_main_process:
                _save_pretrained_merge_checkpoint(
                    cfg,
                    optimization_step,
                    offline_steps,
                    raw_policy,
                    preprocessor,
                    postprocessor,
                    "pre_merge",
                )
            runtime.wait_for_everyone()

        apply_pretrained_merges(pretrained_merges, raw_optimizers, optimization_step)
        if merge_fires:
            runtime.wait_for_everyone()
            if runtime.is_main_process:
                _save_pretrained_merge_checkpoint(
                    cfg,
                    optimization_step,
                    offline_steps,
                    raw_policy,
                    preprocessor,
                    postprocessor,
                    "post_merge",
                )
            runtime.wait_for_everyone()

        step_time = runtime.reduce_scalar(time.time() - t0, reduction="max")
        step_hz = 1.0 / (step_time + 1e-9)

        # ── Logging ───────────────────────────────────────────────────────────
        should_eval_val_loss = val_loss_frames > 0 and (optimization_step % val_loss_freq == 0)
        if (optimization_step % log_freq == 0) or should_eval_val_loss:
            training_infos["offline_buffer_size"] = sum(len(b) for b in offline_buffers)
            if mixture_telemetry is not None and mixture_telemetry.samples:
                # What the sampler actually produced, not what it was asked for.
                for name, counter in (
                    ("source", mixture_telemetry.source),
                    ("layout", mixture_telemetry.layout),
                    ("cameras", mixture_telemetry.camera_count),
                ):
                    for key, share in mixture_telemetry.proportions(counter).items():
                        training_infos[f"mixture/{name}_{key}"] = share
                depth_share = mixture_telemetry.proportions(mixture_telemetry.depth)
                training_infos["mixture/depth_present"] = depth_share.get(True, 0.0)
                training_infos["mixture/episodes_seen"] = len(mixture_telemetry.episode)
            for group_name, scheduler in schedulers.items():
                training_infos[f"lr/{group_name}"] = scheduler.get_last_lr()[0]
            training_infos["Optimization step"] = optimization_step
            training_infos = runtime.reduce_metrics(training_infos)
            runtime.wait_for_everyone()
            if should_eval_val_loss and runtime.is_main_process and val_loss is not None:
                training_infos.update(val_loss(raw_policy))
            runtime.wait_for_everyone()
            if runtime.is_main_process:
                trainer.log_metrics(
                    training_infos=training_infos,
                    step=optimization_step,
                    aim_logger=aim_logger,
                    _policy=raw_policy,
                )

        if runtime.is_main_process and aim_logger is not None:
            aim_logger.log_dict(
                {"Optimization frequency loop [Hz]": step_hz, "Optimization step": optimization_step},
                mode="train",
                custom_step_key="Optimization step",
            )
        runtime.wait_for_everyone()

        optimization_step += 1

        if runtime.is_main_process and optimization_step % log_freq == 0:
            logging.info(f"[RL_OFFLINE] step {optimization_step}/{offline_steps}  {step_hz:.2f} Hz")

        # ── Checkpoint ────────────────────────────────────────────────────────
        if saving_checkpoint and (optimization_step % save_freq == 0 or optimization_step == offline_steps):
            runtime.wait_for_everyone()
            if runtime.is_main_process:
                _save_checkpoint(
                    cfg=cfg,
                    step=optimization_step,
                    total_steps=offline_steps,
                    policy=raw_policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                ckpt_dir = get_step_checkpoint_dir(Path(cfg.output_dir), offline_steps, optimization_step)
                trainer.save_training_state(ckpt_dir / TRAINING_STATE_DIR)
                if should_save_opt_state:
                    from lerobot.rl.online_rounds import save_online_optimizer_state

                    save_online_optimizer_state(
                        ckpt_dir,
                        step=optimization_step,
                        optimizers=optimizers,
                        schedulers=schedulers,
                        online_lr_scaled=resumed_online_lr_scaled,
                        keep_only_latest=keep_only_latest_opt_state,
                    )
                last_offline_saved_step = optimization_step
                gc.collect()
                torch.cuda.empty_cache()
            runtime.wait_for_everyone()

        # ── Validation probes ─────────────────────────────────────────────────
        if val_freq > 0 and optimization_step % val_freq == 0:
            runtime.wait_for_everyone()
            if runtime.is_main_process:
                _run_validation_probes(
                    policy=raw_policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    val_dataset=val_dataset,
                    reference_dataset=offline_dataset,
                    device=device,
                    cfg=cfg,
                    step=optimization_step,
                    aim_logger=aim_logger,
                )
                for parameter in raw_policy.parameters():
                    parameter.grad = None
                raw_policy.train()
            runtime.wait_for_everyone()

    runtime.wait_for_everyone()
    if runtime.is_main_process:
        logging.info(f"[RL_OFFLINE] Training complete after {optimization_step} steps.")

    if online_rounds_enabled and not (shutdown_event is not None and shutdown_event.is_set()):
        from lerobot.rl.online_rounds import run_online_rounds

        optimization_step = run_online_rounds(
            cfg=cfg,
            trainer=trainer,
            policy=policy,
            raw_policy=raw_policy,
            optimizers=optimizers,
            schedulers=schedulers,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            offline_buffers=offline_buffers,
            offline_dataset=offline_dataset,
            val_loss=val_loss,
            aim_logger=aim_logger,
            shutdown_event=shutdown_event,
            runtime=runtime,
            optimization_step=optimization_step,
            save_checkpoint_fn=_save_checkpoint,
            online_lr_already_scaled=resumed_online_lr_scaled,
        )
        logging.info(f"[RL_OFFLINE] Online rounds complete at optimization_step={optimization_step}.")


if __name__ == "__main__":
    main()
