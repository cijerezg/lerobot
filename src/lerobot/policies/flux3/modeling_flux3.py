# Copyright 2026 Black Forest Labs. All rights reserved.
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
"""FLUX 3 Action (``flux3``) policy: joint video + action denoising on the FLUX 3 trunk.

Frame conditioning uses the current camera canvas and state. History conditioning uses independently
encoded snapshots and a sequence of states, optionally concatenated with past actions. Both condition a
DiT on the task caption and jointly denoise future video and action tokens. Video is never decoded here.

Training (``forward``) encodes the observed and target video, packs action targets, samples noise levels,
and computes the configured flow-matching loss. The conditioning layout, action representation and loss
pooling are explicit config choices rather than robot-name modes.

Inference (``predict_action_chunk``) starts the unknown future streams from noise and denoises them jointly.
``select_action`` queues the configured execution horizon. Saved processors own normalization, observation
history and reconstruction of absolute commands when consecutive command deltas are used.

"""

from __future__ import annotations

import copy
import logging
import os
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from lerobot.policies.checkpoint import SafetensorsCheckpoint
from lerobot.policies.flux3.configuration_flux3 import Flux3Config
from lerobot.policies.flux3.f3 import (
    REQUIRED_CONTENT_STREAMS,
    VEC_DIM,
    JointSingleSeq,
    JointSingleSeqParams,
    action_dit_params,
    batched_prc_audio,
    batched_prc_vid,
    build_action_dit,
    calibrate_depth_head_modulation,
    calibrate_torque_head_modulation,
    fresh_depth_head_state_dict,
    fresh_head_state_dict,
    fresh_module_names,
    fresh_torque_head_state_dict,
    load_text_encoder,
    load_video_vae,
    packing,
    restrict_content_streams,
    sampling,
    stream_of_key,
    text_context,
    times_to_ids,
    unused_content_key,
)
from lerobot.policies.flux3.processor_flux3 import PAST_ACTIONS
from lerobot.policies.flux3.torque_head import FUTURE_TORQUE, pack_torque_samples
from lerobot.policies.flux3.wrist_depth import (
    WRIST_DEPTH_FRAMES,
    WRIST_DEPTH_GRID,
    fine_tool_grid,
    fold_wrist_depth_tokens,
    wrist_camera_grid,
    wrist_depth_ids,
    wrist_depth_observation_key,
    wrist_depth_pointmap_tokens,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

from .utils import resolve_weights

logger = logging.getLogger(__name__)

TRUNK_WEIGHTS_FILENAME = "dit.safetensors"


@dataclass
class FrozenComponents:
    """Video VAE and text encoder: eval-only, never saved, never trained.

    Deliberately not an ``nn.Module``: assigning an instance to the policy registers nothing, so both
    components stay out of ``state_dict()`` / ``parameters()`` (never written to ``model.safetensors``,
    never handed to the optimizer) and ``policy.train()`` cannot undo the ``eval()`` applied here. The
    policy's ``_apply`` forwards device / dtype moves so they follow the trunk.
    """

    video_vae: Any
    text_encoder: nn.Module
    text_encoder_offloaded: bool = False

    def __post_init__(self) -> None:
        for module in self.modules():
            module.eval()
            module.requires_grad_(False)

    def modules(self) -> Iterator[nn.Module]:
        """The torch modules held here (the VAE may be a thin wrapper around its ``module``)."""
        for m in (getattr(self.video_vae, "module", self.video_vae), self.text_encoder):
            if isinstance(m, nn.Module):
                yield m

    def _apply(self, fn) -> None:
        vae_mod = getattr(self.video_vae, "module", self.video_vae)
        if isinstance(vae_mod, nn.Module):
            vae_mod._apply(fn)
        if not self.text_encoder_offloaded and isinstance(self.text_encoder, nn.Module):
            self.text_encoder._apply(fn)


class Flux3Policy(PreTrainedPolicy):
    """FLUX 3 Action policy (see the module docstring)."""

    config_class = Flux3Config
    name = "flux3"

    def __init__(
        self,
        config: Flux3Config,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
        *,
        _load_trunk_weights: bool = True,
        **kwargs: Any,
    ):
        super().__init__(config, dataset_stats)
        config.validate_features()
        # Configs can be parsed before export statistics are computed. Saved policies
        # restore their quantiles from processor state, not from the model config.
        if (
            _load_trunk_weights
            and not config.pretrained_path
            and config.conditioning == "history"
            and config.normalization_stats is None
        ):
            raise ValueError(
                "FLUX3 history conditioning requires a saved base (--policy.path) or explicit "
                "action/state quantiles in normalization_stats before building the model. "
                "Use examples/flux3/export_base.py to prepare a base; raw dataset stats cannot "
                "initialize command-delta normalization."
            )
        self.config = config
        self.dataset_stats = dataset_stats
        self.modality = config.action_modality
        self.dtype_ = cast(torch.dtype, config.dtype)
        self.packer = packing.build_packer(config)
        self.dit_params = self._dit_params(config)
        # A full policy (including a deferred distributed restore) already owns its trunk.
        init_config = config
        if not _load_trunk_weights or config.pretrained_path:
            init_config = replace(config, trunk_weights=None)
        self.dit: JointSingleSeq = self._build_dit(init_config)
        self.dit.gradient_checkpointing = config.gradient_checkpointing
        self.frozen = FrozenComponents(self._build_video_vae(config), self._build_text_encoder(config))
        self._ctx_cache: dict[str, tuple[Tensor, Tensor]] = {}
        self._compiled_dit: Callable[..., dict[str, Tensor]] | None = None
        self._backbone_frozen: bool = False
        self._permanently_frozen_dit_params: set[str] = set()
        self._prestem_ctx_cache: bool = False
        self._text_stem_offloaded: bool = False
        self._training_compiled: bool = False
        self.last_predicted_torque_norm: Tensor | None = None
        self.apply_freeze()
        self.reset()

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, **kwargs):
        """Restore a complete policy without reopening its original initialization trunk."""
        kwargs.setdefault("strict", True)
        policy = super().from_pretrained(pretrained_name_or_path, _load_trunk_weights=False, **kwargs)
        # PEFT must reference the complete policy that supplies its frozen base weights.
        if policy.config.use_peft:
            # Preserve the adapter's processor path; fresh PEFT wrapping must still update the caller's config.
            policy.config = copy.copy(policy.config)
        policy.config.pretrained_path = str(pretrained_name_or_path)
        return policy

    # ------------------------------------------------------------------ construction hooks
    # Construct on CPU; the factory/from_pretrained device move places the DiT and frozen encoders
    # together via _apply. These loaders are never called from forward.
    def _dit_params(self, config: Flux3Config) -> JointSingleSeqParams:
        base = JointSingleSeqParams(**(config.dit_config or {}))
        base = restrict_content_streams(base, REQUIRED_CONTENT_STREAMS)
        return action_dit_params(
            base,
            config.action_modality,
            config.action_dim,
            attn_mode=config.attn_mode,
            conditioning_channels=self.packer.conditioning_channels(config),
            depth_cond_in_dim=config.wrist_depth_in_dim,
            depth_cond_mode=config.wrist_depth_mode,
            torque_in_dim=config.torque_in_dim,
            split_cond_groups=config.split_state_groups,
        )

    def _build_dit(self, config: Flux3Config) -> JointSingleSeq:
        """The trainable core. ``trunk_weights`` (path or Hub id) starts a finetune from the action-pretrained trunk."""
        ckpt = resolve_weights(config.trunk_weights, TRUNK_WEIGHTS_FILENAME) if config.trunk_weights else None
        return build_action_dit(
            self.dit_params,
            ckpt,
            modality=self.modality,
            device="cpu",
            dtype=self.dtype_,
            strict_heads=False,
            head_seed=config.head_init_seed,
        )

    def _build_video_vae(self, config: Flux3Config):
        """Frozen Video VAE (needs NATTEN). Tests replace this hook with a shape-compatible fake."""
        return load_video_vae(config.video_vae_id, device="cpu", compile_model=config.compile_model)

    def _build_text_encoder(self, config: Flux3Config) -> nn.Module:
        """Load the frozen Qwen3-VL text encoder."""
        return load_text_encoder(
            config.text_encoder_id,
            device="cpu",
            compile_model=config.compile_model,
        )

    def _apply(self, fn, *args, **kwargs):
        """``.to()`` / ``.cuda()`` / accelerate moves reach the unregistered frozen components here too."""
        super()._apply(fn, *args, **kwargs)
        self.frozen._apply(fn)
        self._ctx_cache.clear()
        self._compiled_dit = None  # a moved model is compiled afresh on its next prediction
        self._prestem_ctx_cache = False
        self._text_stem_offloaded = False
        self._training_compiled = False
        self.dit.clear_compiled_blocks()
        return self

    def enable_training_compile(self) -> None:
        """Compile VideoVAE encoder (static shapes, no decoder) and per-block DiT forwards for CUDA training."""
        if not self.config.compile_training or self._training_compiled:
            return
        if "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ:
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "4"
            try:
                import torch._inductor.config as inductor_cfg

                inductor_cfg.compile_threads = min(int(inductor_cfg.compile_threads), 4)
            except Exception:
                pass
        vae_mod = getattr(self.frozen.video_vae, "module", None)
        if vae_mod is not None and hasattr(vae_mod, "apply_compile") and not self.config.compile_model:
            vae_mod.params.use_compile = True
            vae_mod.params.compile_decoder = False
            vae_mod.params.compile_config = {"dynamic_compile": False}
            vae_mod.apply_compile()
        self.dit.compile_blocks()
        self._training_compiled = True

    def _inference_dit(self) -> Callable[..., dict[str, Tensor]]:
        """The DiT forward used by sampling: ``torch.compile``d once, lazily, when ``compile_model`` is set.

        Only inference uses it. Training keeps the eager forward until compilation under caption-length
        batching and gradient checkpointing has been measured.
        """
        if not self.config.compile_model:
            return self.dit
        if self._compiled_dit is None:
            self._compiled_dit = torch.compile(self.dit.forward)
        return self._compiled_dit

    # ------------------------------------------------------------------ lerobot contract
    def _head_names(self) -> list[str]:
        return fresh_module_names(
            self.modality,
            has_depth_head=bool(self.config.use_wrist_depth),
            has_torque_head=bool(self.config.predict_torque),
        )

    def get_optim_params(self) -> list[dict[str, Any]]:
        """Two groups: the trunk (and LoRA adapters), and the fresh embodiment heads at their own rate."""
        head_prefixes = tuple(f"{n}." for n in self._head_names())
        trunk: list[nn.Parameter] = []
        heads: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (heads if any(prefix in name for prefix in head_prefixes) else trunk).append(p)
        groups: list[dict[str, Any]] = [{"params": trunk}]
        if heads:
            groups.append(
                {"params": heads, "lr": self.config.optimizer_lr * self.config.optimizer_lr_heads_multiplier}
            )
        return groups

    def _frozen_dit_prefixes(self) -> tuple[str, ...]:
        cfg = self.config
        m = self.modality
        prefixes: list[str] = []
        if cfg.freeze_text_stem:
            prefixes.extend(("txt_in.", "txt_mode_blocks.", "early_stream_modulations.txt."))
        if cfg.freeze_video_emb or cfg.freeze_video_stem:
            prefixes.extend(("emb_in.video.", "emb_in.video_cond."))
        if cfg.freeze_video_stem:
            prefixes.extend(
                (
                    "content_mode_blocks.video.",
                    "content_mode_blocks.video_cond.",
                    "early_stream_modulations.video.",
                    "early_stream_modulations.video_cond.",
                )
            )
        if cfg.freeze_action_stem:
            prefixes.extend(
                (
                    f"content_mode_blocks.{m}.",
                    f"content_mode_blocks.{m}_cond.",
                    f"early_stream_modulations.{m}.",
                    f"early_stream_modulations.{m}_cond.",
                )
            )
        if cfg.freeze_conditioning_heads:
            prefixes.extend(
                (
                    "time_in.",
                    "vector_in.",
                    "final_layer.video_cond.",
                    f"final_layer.{m}_cond.",
                )
            )
        if cfg.freeze_single_blocks > 0:
            prefixes.extend(f"single_blocks.{i}." for i in range(cfg.freeze_single_blocks))
        return tuple(prefixes)

    def apply_freeze(self) -> set[str]:
        """Freeze configured DiT stems/heads permanently across both calibration and joint training."""
        prefixes = self._frozen_dit_prefixes()
        frozen_names: set[str] = set()
        for name, p in self.dit.named_parameters():
            if prefixes and name.startswith(prefixes):
                p.requires_grad_(False)
                p.grad = None
                frozen_names.add(name)
        self._permanently_frozen_dit_params = frozen_names
        return frozen_names

    def _text_blocks_have_hooks(self) -> bool:
        return any(b._forward_hooks or b._forward_pre_hooks for b in self.dit.txt_mode_blocks)

    def _can_prestem_text(self) -> bool:
        cfg = self.config
        if not (cfg.offload_text_encoder and cfg.freeze_text_stem and cfg.freeze_conditioning_heads):
            return False
        if self.dit.hidden_size == self.dit.params.context_in_dim or self._text_blocks_have_hooks():
            return False
        stem_mods = (
            self.dit.txt_in,
            self.dit.txt_mode_blocks,
            self.dit.early_stream_modulations["txt"],
            self.dit.time_in,
            self.dit.vector_in,
        )
        return not any(p.requires_grad for mod in stem_mods for p in mod.parameters())

    def warm_text_contexts(
        self,
        captions: Iterable[str],
        device: torch.device | str,
        *,
        batch_size: int = 32,
    ) -> None:
        """Warm ``_ctx_cache`` on ``device``, running the frozen 3,072-wide text stem in batches when eligible."""
        target_dev = torch.device(device)
        ordered = list(captions)
        if not self._can_prestem_text():
            for cap in ordered:
                self._context(cap, target_dev)
            return
        self._prestem_ctx_cache = True
        # Upgrade any 20,480-wide entries cached before warm_text_contexts was called.
        raw_by_len: dict[int, list[tuple[str, Tensor, Tensor]]] = defaultdict(list)
        for cap, (cached_ctx, cached_ids) in list(self._ctx_cache.items()):
            if cached_ctx.shape[-1] == self.dit.params.context_in_dim:
                raw_by_len[int(cached_ctx.shape[1])].append((cap, cached_ctx, cached_ids))
        for cap in ordered:
            hit = self._ctx_cache.get(cap)
            if hit is not None and hit[0].shape[-1] == self.dit.hidden_size:
                continue
            if hit is None:
                ctx = text_context(
                    self.frozen.text_encoder, cap, "cpu", fixed_length=self.config.text_fixed_length
                )
                c_ids = packing.pack_text(ctx, VEC_DIM)["ctx_ids"]
                raw_by_len[int(ctx.shape[1])].append((cap, ctx.to(self.dtype_), c_ids))
        with torch.no_grad():
            for items in raw_by_len.values():
                for s in range(0, len(items), max(1, int(batch_size))):
                    chunk = items[s : s + max(1, int(batch_size))]
                    batch_ctx = torch.cat([it[1] for it in chunk], dim=0).to(target_dev)
                    batch_ids = torch.cat([it[2] for it in chunk], dim=0).to(target_dev)
                    stemmed = self.dit.encode_text_stem(batch_ctx, batch_ids).to(self.dtype_).cpu()
                    for row_i, (cap, _, c_ids) in enumerate(chunk):
                        if len(self._ctx_cache) >= 16384 and cap not in self._ctx_cache:
                            self._ctx_cache.pop(next(iter(self._ctx_cache)))
                        self._ctx_cache[cap] = (stemmed[row_i : row_i + 1].clone(), c_ids.cpu())

    def offload_text_encoder(self) -> None:
        """Move the frozen Qwen3-VL text encoder (and frozen DiT text stem when pre-stemmed) to CPU."""
        moved = False
        if not self.frozen.text_encoder_offloaded:
            self.frozen.text_encoder.to("cpu")
            self.frozen.text_encoder_offloaded = True
            moved = True
        if self._prestem_ctx_cache and not self._text_stem_offloaded:
            self.dit.txt_in.to("cpu")
            self.dit.txt_mode_blocks.to("cpu")
            self.dit.early_stream_modulations["txt"].to("cpu")
            self._text_stem_offloaded = True
            moved = True
        if moved and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Toggle requires_grad on pretrained trunk params during head calibration so Adam moments stay clean."""
        head_prefixes = tuple(f"{n}." for n in self._head_names())
        for name, p in self.dit.named_parameters():
            if name in self._permanently_frozen_dit_params:
                p.requires_grad_(False)
                p.grad = None
            elif any(name.startswith(prefix) for prefix in head_prefixes):
                p.requires_grad_(True)
            else:
                p.requires_grad_(not frozen)
                if frozen:
                    p.grad = None
        self._backbone_frozen = frozen

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)

    def _get_default_peft_targets(self) -> dict[str, Any]:
        """LoRA on every attention / MLP projection of the DiT; the fresh heads train in full."""
        target_modules = r".*\.(q_proj|k_proj|v_proj|attn_out|mlp_in|mlp_out)"
        return {
            "target_modules": target_modules,
            "modules_to_save": [f"dit.{n}" for n in self._head_names()],
        }

    def _validate_peft_config(self, peft_config) -> None:
        if not self.config.pretrained_path:
            raise ValueError(
                "LoRA finetuning needs a saved pretrained flux3 policy as its reloadable base. "
                "For trunk_weights initialization, first save_pretrained a base policy, then reload it "
                "with from_pretrained (or --policy.path) before enabling PEFT."
            )

    @classmethod
    def _load_as_safetensor(cls, model: Flux3Policy, model_file: str, map_location: str, strict: bool) -> Flux3Policy:
        # The fork's PreTrainedPolicy.from_pretrained calls this hook; upstream's calls _load_checkpoint.
        return cls._load_checkpoint(model, SafetensorsCheckpoint([Path(model_file)]), map_location, strict)

    @classmethod
    def _load_checkpoint(
        cls, model: Flux3Policy, checkpoint: SafetensorsCheckpoint, map_location: str, strict: bool
    ) -> Flux3Policy:
        """Strict restore after stream filtering; ``strict=False`` permits fresh embodiment heads only."""
        expected = model.state_dict()
        has_depth = model.dit.depth_head is not None
        has_torque = model.dit.torque_head is not None
        head_prefixes = tuple(f"dit.{n}." for n in model._head_names())
        built = set(model.dit.in_channels)
        state: dict[str, Tensor] = {}
        mismatched: list[str] = []
        foreign: list[str] = []
        # Stage checkpoints on CPU to avoid a second full copy in accelerator memory during restore.
        for key, tensor in checkpoint.tensors(device="cpu"):
            if (
                unused_content_key(key, built)
                or (not has_depth and key.startswith("dit.depth_head."))
                or (not has_torque and key.startswith("dit.torque_head."))
            ):
                foreign.append(key)
                continue
            if key in expected and tuple(expected[key].shape) != tuple(tensor.shape):
                mismatch = f"{key}: checkpoint {tuple(tensor.shape)} vs model {tuple(expected[key].shape)}"
                if strict or not key.startswith(head_prefixes):
                    raise RuntimeError("shape mismatch in " + mismatch)
                mismatched.append(mismatch)
                continue
            state[key] = tensor
        if mismatched:
            logger.warning(
                "flux3: %d tensors skipped for shape mismatch (fresh heads for this action dim): %s",
                len(mismatched),
                mismatched[:4],
            )
        # Weights of content streams the policy is built without (a full generative trunk, or an older full
        # policy file opened as a lean policy) carry nothing for action prediction: drop them.
        if foreign:
            logger.info(
                "flux3: ignoring %d tensors of content streams this policy is built without: %s",
                len(foreign),
                sorted(filter(None, {stream_of_key(k) for k in foreign})),
            )
        missing = [k for k in expected.keys() - state.keys() if (strict or not k.startswith(head_prefixes))]
        if missing:
            raise RuntimeError(f"flux3 checkpoint missing {len(missing)} keys, e.g. {sorted(missing)[:6]}")
        unexpected = state.keys() - expected.keys()
        if unexpected:
            raise RuntimeError(
                f"flux3 checkpoint has {len(unexpected)} unexpected keys, e.g. {sorted(unexpected)[:6]}"
            )
        fresh_missing = expected.keys() - state.keys()
        depth_mod_was_fresh = "dit.depth_head.mod" in fresh_missing
        torque_mod_was_fresh = "dit.torque_head.single_mod.lin.weight" in fresh_missing
        if fresh_missing:
            emb = model.dit.emb_in[model.modality].weight
            emb_cond_mod = model.dit.emb_in[f"{model.modality}_cond"]
            cond_in = int(getattr(emb_cond_mod, "in_features", None) or emb_cond_mod.weight.shape[1])
            cond_groups = int(getattr(emb_cond_mod, "num_groups", 1))
            fresh = fresh_head_state_dict(
                emb.shape[0],
                model.modality,
                emb.shape[1],
                model.config.head_init_seed,
                cond_in,
                split_cond_groups=cond_groups,
            )
            if has_depth and model.dit.depth_head is not None:
                fresh.update(
                    fresh_depth_head_state_dict(
                        model.dit.depth_head.in_dim,
                        emb.shape[0],
                        mode=model.dit.params.depth_cond_mode,
                        num_heads=model.dit.params.num_heads,
                        seed=model.config.head_init_seed + 1,
                    )
                )
            if has_torque and model.dit.torque_head is not None:
                fresh.update(
                    fresh_torque_head_state_dict(
                        model.dit.torque_head.in_dim,
                        emb.shape[0],
                        num_heads=model.dit.params.num_heads,
                        seed=model.config.head_init_seed + 2,
                    )
                )
            state.update({k: fresh[k.removeprefix("dit.")] for k in fresh_missing})
        model.load_state_dict(state, strict=True)
        if depth_mod_was_fresh:
            calibrate_depth_head_modulation(model.dit)
        if torque_mod_was_fresh:
            calibrate_torque_head_modulation(model.dit, model.modality)
        return model.to(map_location)

    # ------------------------------------------------------------------ batch helpers
    def _flip(self, x: Tensor) -> Tensor:
        """``x -> 1 - x`` on the configured gripper dims (last axis). Self-inverse."""
        dims = list(self.config.gripper_flip_dims)
        if not dims:
            return x
        x = x.clone()
        x[..., dims] = 1.0 - x[..., dims]
        return x

    def _camera_views(self, batch: dict[str, Any], *, pop: bool = False) -> list[Tensor]:
        """Extract configured camera tensors as a list of ``(B, T, 3, H, W)`` without an extra stack copy."""
        cams = []
        for key in self.config.camera_order:
            if key not in batch:
                have = sorted(k for k in batch if isinstance(k, str) and k.startswith("observation.image"))
                raise KeyError(f"batch lacks camera {key!r}; image keys present: {have}")
            img = batch.pop(key) if pop else batch[key]
            if img.ndim == 4:
                img = img[:, None]
            if img.ndim != 5:
                raise ValueError(f"{key}: expected (B, C, H, W) or (B, T, C, H, W), got {tuple(img.shape)}")
            cams.append(img)
        if len({tuple(c.shape[1:]) for c in cams}) != 1:
            raise ValueError(
                f"cameras must share (T, C, H, W), got {[tuple(c.shape) for c in cams]}; "
                "apply the saved preprocessor before calling the policy"
            )
        return cams

    def _cameras(self, batch: dict[str, Any]) -> Tensor:
        """Stack the configured cameras: ``(B, n_cams, T, 3, H, W)`` (``T = 1`` for single frames)."""
        return torch.stack(self._camera_views(batch, pop=False), dim=1)

    def _conditioning_inputs(self, batch: dict[str, Any]) -> tuple[Tensor, Tensor | None]:
        """Validate the processor contract and return state/past-action tensors as (B, H, D)."""
        cfg = self.config
        state = batch[OBS_STATE].float()
        if cfg.conditioning == "frame":
            if state.ndim == 3:
                state = state[:, 0]
            return self._flip(state)[:, None], None
        if state.shape[1:] != (cfg.n_obs_steps, cfg.state_dim):
            raise ValueError("History conditioning requires the complete state history")
        past = None
        if cfg.condition_on_past_actions:
            if PAST_ACTIONS not in batch:
                raise ValueError("Apply the saved history preprocessor before calling the policy")
            past = batch[PAST_ACTIONS].float()
            if past.shape != (*state.shape[:2], cfg.action_dim):
                raise ValueError("Past actions must be (B, H, action_dim), one per state")
        return state, past

    @staticmethod
    def _captions(batch: dict[str, Any], batch_size: int, training: bool = False) -> list[str]:
        """Task strings for the batch, one paraphrase each (``packing.select_caption``)."""
        task = batch.get("task")
        if task is None:
            return [""] * batch_size
        if isinstance(task, str):
            task = [task] * batch_size
        task = list(task)
        if len(task) == 1 and batch_size > 1:
            task = task * batch_size
        if len(task) != batch_size:
            raise ValueError(f"got {len(task)} task strings for a batch of {batch_size}")
        return [packing.select_caption("" if t is None else str(t), training) for t in task]

    @staticmethod
    def _valid_windows(batch: dict[str, Any], batch_size: int, device: torch.device) -> Tensor:
        """Windows that reach past the episode end carry ``*_is_pad`` flags; those samples are excluded."""
        keep = torch.ones(batch_size, dtype=torch.bool, device=device)
        for key, value in batch.items():
            if (
                isinstance(key, str)
                and key.endswith("_is_pad")
                and isinstance(value, Tensor)
                and value.dtype == torch.bool
                and value.ndim >= 1
                and value.shape[0] == batch_size
            ):
                keep &= ~value.reshape(batch_size, -1).any(-1).to(device)
        return keep

    def _context(self, caption: str, device: torch.device) -> tuple[Tensor, Tensor]:
        """Text context ``(1, L, ctx_dim)`` in the DiT dtype plus its position ids, cached per caption.

        The cache lives in CPU RAM and each call copies the entry to ``device`` (a raw context is 96 x 20480 bf16 =
        3.9 MB, or 96 x 3072 bf16 = 0.59 MB when pre-stemmed through the frozen DiT text stem).
        """
        hooks_active = self._text_blocks_have_hooks()
        if hooks_active:
            # Probe hooks on txt_mode_blocks require a raw 20,480-wide context and on-device stem modules.
            if self._text_stem_offloaded:
                self.dit.txt_in.to(device)
                self.dit.txt_mode_blocks.to(device)
                self.dit.early_stream_modulations["txt"].to(device)
                self._text_stem_offloaded = False
            ctx = text_context(
                self.frozen.text_encoder, caption, "cpu", fixed_length=self.config.text_fixed_length
            )
            c_ids = packing.pack_text(ctx, VEC_DIM)["ctx_ids"]
            return ctx.to(device=device, dtype=self.dtype_, non_blocking=True), c_ids.to(device, non_blocking=True)

        hit = self._ctx_cache.get(caption)
        if hit is not None and self._prestem_ctx_cache and hit[0].shape[-1] != self.dit.hidden_size:
            hit = None
        if hit is None:
            if len(self._ctx_cache) >= 16384:
                self._ctx_cache.pop(next(iter(self._ctx_cache)))
            ctx = text_context(
                self.frozen.text_encoder, caption, "cpu", fixed_length=self.config.text_fixed_length
            )
            c_ids = packing.pack_text(ctx, VEC_DIM)["ctx_ids"]
            ctx_typed = ctx.to(self.dtype_)
            if self._prestem_ctx_cache:
                ctx_typed = self.dit.encode_text_stem(ctx_typed, c_ids).to(self.dtype_).cpu()
            hit = (ctx_typed, c_ids.cpu())
            self._ctx_cache[caption] = hit
        return hit[0].to(device, non_blocking=True), hit[1].to(device, non_blocking=True)

    def _depth_conditioning(
        self,
        batch: dict[str, Any],
        idxs: list[int],
        device: torch.device,
        *,
        apply_dropout: bool = True,
    ) -> dict[str, Tensor]:
        """Pack wrist depth snapshots into ``(len(idxs), N_depth, D_depth)`` tokens + 4D RoPE ids."""
        cfg = self.config
        if not cfg.use_wrist_depth:
            return {}
        ch, cw, _ = wrist_camera_grid(cfg)
        coarse_hw = (ch, cw)
        if cfg.wrist_depth_mode == "rope_stem":
            orig_hw_raw = batch.get("observation.wrist_depth_orig_hw")
            orig_hw: tuple[int, int] | None = None
            if orig_hw_raw is not None:
                vals = orig_hw_raw[0] if isinstance(orig_hw_raw, Tensor) and orig_hw_raw.ndim == 2 else orig_hw_raw
                orig_hw = (int(vals[0]), int(vals[1]))
            if WRIST_DEPTH_FRAMES in batch:
                raw_frames = torch.as_tensor(batch[WRIST_DEPTH_FRAMES])[idxs].to(device=device)
            else:
                obs_key = wrist_depth_observation_key(cfg)
                if obs_key not in batch:
                    have = sorted(k for k in batch if isinstance(k, str) and "depth" in k)
                    raise KeyError(
                        f"use_wrist_depth=True requires {WRIST_DEPTH_FRAMES!r} or {obs_key!r} in batch; depth keys: {have}"
                    )
                cur = torch.as_tensor(batch[obs_key])[idxs].to(device=device)
                if cur.ndim == 2:
                    cur = cur.unsqueeze(0)
                role = cfg.wrist_depth_camera.rsplit(".", 1)[-1]
                hist_key = f"history.depth.{role}.depth"
                if hist_key in batch and (cur.ndim == 3 or (cur.ndim == 4 and cur.shape[1] == 1)):
                    cur_3d = cur.squeeze(1) if cur.ndim == 4 else cur
                    hist = torch.as_tensor(batch[hist_key])[idxs].to(device=device)
                    if hist.ndim == 5 and hist.shape[2] == 1:
                        hist = hist.squeeze(2)
                    raw_frames = torch.cat([hist, cur_3d[:, None]], dim=1)
                else:
                    raw_frames = cur
            tokens = wrist_depth_pointmap_tokens(
                raw_frames,
                coarse_hw=coarse_hw,
                n_depth_steps=cfg.n_wrist_depth_steps,
                z_min_m=cfg.wrist_depth_z_min_m,
                z_max_m=cfg.wrist_depth_z_max_m,
                log_scale_m=cfg.wrist_depth_log_scale_m,
                intrinsics=cfg.wrist_depth_intrinsics,
                cam_to_tool_r=cfg.wrist_depth_cam_to_tool_r,
                cam_to_tool_t=cfg.wrist_depth_cam_to_tool_t,
                orig_hw=orig_hw,
            )
        else:
            if WRIST_DEPTH_GRID in batch:
                grid = batch[WRIST_DEPTH_GRID][idxs].to(device=device)
            else:
                obs_key = wrist_depth_observation_key(cfg)
                if obs_key not in batch:
                    have = sorted(k for k in batch if isinstance(k, str) and "depth" in k)
                    raise KeyError(
                        f"use_wrist_depth=True requires {WRIST_DEPTH_GRID!r} or {obs_key!r} in batch; depth keys: {have}"
                    )
                raw = torch.as_tensor(batch[obs_key])[idxs].to(device=device)
                grid = fine_tool_grid(
                    raw,
                    coarse_hw=coarse_hw,
                    subgrid=cfg.wrist_depth_subgrid,
                    z_min_m=cfg.wrist_depth_z_min_m,
                    z_max_m=cfg.wrist_depth_z_max_m,
                    intrinsics=cfg.wrist_depth_intrinsics,
                    cam_to_tool_r=cfg.wrist_depth_cam_to_tool_r,
                    cam_to_tool_t=cfg.wrist_depth_cam_to_tool_t,
                )
            tokens = fold_wrist_depth_tokens(grid, coarse_hw=coarse_hw, subgrid=cfg.wrist_depth_subgrid)
        if apply_dropout and self.training and cfg.wrist_depth_dropout > 0.0:
            keep = (torch.rand((len(idxs), 1, 1), device=device) >= cfg.wrist_depth_dropout).to(tokens.dtype)
            tokens = tokens * keep
        return {
            "x_depth_cond": tokens,
            "x_depth_cond_ids": wrist_depth_ids(cfg, len(idxs), device),
        }

    def _cast_inputs(self, kwargs: dict[str, Tensor]) -> dict[str, Tensor]:
        """Streams, context and vector in the DiT dtype; timesteps stay fp32 (bf16 collapses t near 1); ids stay int."""
        out = {}
        for k, v in kwargs.items():
            if v.is_floating_point() and not (k.endswith(("_timesteps", "_ids")) or k == "timesteps_ctx"):
                v = v.to(self.dtype_)
            out[k] = v
        return out

    # ------------------------------------------------------------------ training
    def forward(self, batch: dict[str, Any], *, release_cameras: bool = False) -> tuple[Tensor, dict[str, Any]]:
        cfg = self.config
        cam_views = self._camera_views(batch, pop=release_cameras)  # n_cams x (B, T, 3, H, W)
        b, t = cam_views[0].shape[:2]
        # fork: the caller may pass only the frames that are used (image observations + every future_video_stride-th future frame)
        used_frames = cfg.n_image_obs_steps + len(range(0, cfg.chunk_size, cfg.future_video_stride))
        if t not in (cfg.window_frames, used_frames):
            raise ValueError(
                f"training needs {cfg.window_frames} frames per camera (from observation_delta_indices) "
                f"or the {used_frames} used ones, got {t}"
            )
        device = cam_views[0].device
        if self.training and cfg.compile_training and device.type == "cuda" and not self._training_compiled:
            self.enable_training_compile()
        state, past_actions = self._conditioning_inputs(batch)
        state = state.to(device)
        if past_actions is not None:
            past_actions = past_actions.to(device)
        actions = self._flip(batch[ACTION].float()).to(device)  # (B, chunk, D)
        if actions.shape[1:] != (cfg.chunk_size, cfg.action_dim):
            raise ValueError(
                f"actions must be (B, {cfg.chunk_size}, {cfg.action_dim}), got {tuple(actions.shape)}"
            )
        torques: Tensor | None = None
        if cfg.predict_torque:
            if FUTURE_TORQUE not in batch:
                raise KeyError(f"predict_torque=True requires {FUTURE_TORQUE!r} in training batch")
            torques = batch[FUTURE_TORQUE].float().to(device)
            if torques.shape[1:] != (cfg.chunk_size, cfg.action_dim):
                raise ValueError(
                    f"future torques must be (B, {cfg.chunk_size}, {cfg.action_dim}), got {tuple(torques.shape)}"
                )
        keep = self._valid_windows(batch, b, device)
        captions = self._captions(batch, b, training=self.training)
        if self.training and cfg.caption_dropout > 0:
            drop = (torch.rand(b) < cfg.caption_dropout).tolist()
            captions = ["" if d else c for c, d in zip(captions, drop, strict=True)]
        # Caption grouping needs Python indices; transfer the combined flags once for the whole batch.
        idx_keep = [i for i, valid in enumerate(keep.tolist()) if valid]
        if not idx_keep:
            del cam_views
            zero = next(p for p in self.parameters() if p.requires_grad).sum() * 0.0
            empty_metrics: dict[str, Any] = {"video_mse": 0.0, "action_mse": 0.0, "n_valid_windows": 0}
            if cfg.predict_torque:
                empty_metrics["torque_mse"] = 0.0
            return zero, empty_metrics
        ctxs = {i: self._context(captions[i], device)[0] for i in idx_keep}
        groups: dict[int, list[int]] = defaultdict(
            list
        )  # the model has no attention mask: batch equal lengths
        for i in idx_keep:
            groups[ctxs[i].shape[1]].append(i)

        total = len(idx_keep)
        loss: Tensor | float = 0.0
        mse = torch.zeros(3 if cfg.predict_torque else 2, device=device)
        augment = self.training and cfg.augment
        camera_hw = tuple(cam_views[0].shape[-2:])
        group_list = list(groups.values())
        full_order = list(range(b))
        for group_idx, idxs in enumerate(group_list):
            nb = len(idxs)
            group_views = cam_views if idxs == full_order else [v[idxs] for v in cam_views]
            if group_idx == len(group_list) - 1:
                del cam_views
            augs = [packing.sample_augmentation(camera_hw=camera_hw) for _ in range(nb)] if augment else None
            videos = packing.materialize_videos(
                group_views,
                augs,
                device,
                layout=cfg.camera_layout,
                canvas_hw=cfg.canvas_hw,
            )  # (nb, 3, T, Hc, Wc)
            del group_views
            video = self.packer.pack_video(cfg, self.frozen.video_vae, videos, targets=True)
            del videos
            action = self.packer.pack_actions(
                cfg, state[idxs], past_actions[idxs] if past_actions is not None else None, actions[idxs]
            )
            torque_packed = packing.pack_torque_targets(cfg, torques[idxs]) if torques is not None else None
            text = packing.pack_text(torch.cat([ctxs[i] for i in idxs]), VEC_DIM)
            timesteps = packing.sample_timesteps(
                nb, width=cfg.train_timestep_width, shift=cfg.train_timestep_shift
            )
            action_timesteps = timesteps
            if cfg.separate_timesteps:
                timesteps = torch.sigmoid(torch.randn(nb) * cfg.video_logit_std + cfg.video_logit_mean)
            kwargs, targets = packing.build_forward_kwargs(
                video,
                action,
                text,
                timesteps,
                self.modality,
                action_timesteps=action_timesteps,
                conditioning_noise_max=cfg.conditioning_noise_max if self.training else 0.0,
                torque=torque_packed,
            )
            kwargs.update(self._depth_conditioning(batch, idxs, device, apply_dropout=True))
            pred = self.dit(**self._cast_inputs(kwargs))
            losses = packing.flow_loss(
                pred,
                targets,
                self.modality,
                cfg.action_loss_weight,
                cfg.video_loss_weight,
                reduction=cfg.loss_reduction,
                channel_weights=cfg.action_channel_weights,
                torque_weight=cfg.torque_loss_weight,
                torque_channel_weights=cfg.torque_channel_weights,
            )
            w = nb / total
            loss = loss + losses["loss"] * w
            if cfg.predict_torque:
                mse += torch.stack((losses["video_mse"], losses["action_mse"], losses["torque_mse"])).detach() * w
            else:
                mse += torch.stack((losses["video_mse"], losses["action_mse"])).detach() * w
        if cfg.predict_torque:
            video_mse, action_mse, torque_mse = mse.tolist()
            return loss, {
                "video_mse": video_mse,
                "action_mse": action_mse,
                "torque_mse": torque_mse,
                "n_valid_windows": total,
            }
        video_mse, action_mse = mse.tolist()
        return loss, {"video_mse": video_mse, "action_mse": action_mse, "n_valid_windows": total}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def _sample(
        self,
        cond: dict[str, Tensor],
        caption: str,
        seed: int,
        *,
        action_noise: Tensor | None = None,
        video_noise: Tensor | None = None,
        torque_noise: Tensor | None = None,
    ) -> Tensor:
        """Joint video + action (+ optional torque) denoising from pure noise -> ``(chunk, D)``."""
        cfg, m, mdt = self.config, self.modality, self.dtype_
        ak, ck = f"x_{m}", f"x_{m}_cond"
        device = cond["x_video_cond"].device
        n_pred = self.packer.predicted_latent_frames(cfg)
        rng = torch.Generator().manual_seed(seed)
        # Draw samples in canonical order so passing any subset leaves the remaining draws unchanged.
        drawn_video = torch.randn(1, packing.LATENT_CHANNELS, n_pred, *cfg.future_latent_hw, generator=rng)
        drawn_action = torch.randn(1, cfg.action_dim, cfg.chunk_size, generator=rng)
        drawn_torque = (
            torch.randn(1, cfg.action_dim, cfg.chunk_size, generator=rng) if cfg.predict_torque else None
        )
        if video_noise is None:
            video_noise = drawn_video
        else:
            video_noise = video_noise.to(device=device, dtype=torch.float32)
        x_video, x_video_ids = batched_prc_vid(
            video_noise,
            self.packer.predicted_video_times(cfg, 1),
        )
        x_video_ids = packing.future_grid_ids(cfg, x_video_ids)
        times = self.packer.action_times(cfg, 1)
        if action_noise is None:
            action_noise = drawn_action
        else:
            action_noise = action_noise.to(device=device, dtype=torch.float32)
        x_action, x_action_ids = batched_prc_audio(action_noise, times_to_ids(times))
        # The solver state stays fp32 (scaled joint targets would lose ~0.01 rad per bf16 round trip);
        # inputs are cast at the model boundary.
        flow = {"x_video": x_video.to(device), ak: x_action.to(device)}
        fixed = {
            "x_video_ids": x_video_ids.to(device),
            f"{ak}_ids": x_action_ids.to(device),
            "x_video_cond": cond["x_video_cond"].to(device, mdt),
            "x_video_cond_ids": cond["x_video_cond_ids"].to(device),
            "x_video_cond_timesteps": torch.zeros(1, cond["x_video_cond"].shape[1], device=device),
            ck: cond[ck].to(device, mdt),
            f"{ck}_ids": cond[f"{ck}_ids"].to(device),
            f"{ck}_timesteps": torch.zeros(1, cond[ck].shape[1], device=device),
            "vector": torch.zeros(1, VEC_DIM, device=device, dtype=mdt),
        }
        if "x_depth_cond" in cond:
            fixed["x_depth_cond"] = cond["x_depth_cond"].to(device, mdt)
            fixed["x_depth_cond_ids"] = cond["x_depth_cond_ids"].to(device)
        act_guidance = cfg.guidance_scale if cfg.guidance_scale_action is None else cfg.guidance_scale_action
        guidance = {
            "x_video": cfg.guidance_scale,
            ak: act_guidance,
        }
        if cfg.predict_torque:
            t_noise = (
                drawn_torque.to(device=device, dtype=torch.float32)
                if torque_noise is None and drawn_torque is not None
                else torque_noise.to(device=device, dtype=torch.float32)
            )
            x_torque, x_torque_ids = pack_torque_samples(t_noise, cfg)
            flow["x_torque"] = x_torque.to(device)
            fixed["x_torque_ids"] = x_torque_ids.to(device)
            guidance["x_torque"] = act_guidance
        ctx_c = self._context(caption, device)
        ctx_uc = self._context("", device) if any(g != 1.0 for g in guidance.values()) else None
        dit = self._inference_dit()

        def _tick_to_float(val) -> float:
            return float(val) / 1000.0 if isinstance(val, Tensor) and not val.is_floating_point() else float(val)

        def predict(samples: dict[str, Tensor], t) -> dict[str, Tensor]:
            if isinstance(t, dict):
                t_vid = _tick_to_float(t["x_video"])
                t_act = _tick_to_float(t[ak])
            else:
                t_vid = t_act = _tick_to_float(t)
            timesteps = {
                "x_video_timesteps": torch.full((1, samples["x_video"].shape[1]), t_vid, device=device),
                f"{ak}_timesteps": torch.full((1, cfg.chunk_size), t_act, device=device),
            }
            if "x_torque" in samples:
                t_trq = _tick_to_float(t["x_torque"]) if isinstance(t, dict) else t_act
                timesteps["x_torque_timesteps"] = torch.full((1, cfg.chunk_size), t_trq, device=device)
            model_in = {k: v.to(mdt) for k, v in samples.items()}
            if ctx_uc is None:  # guidance 1.0 on every stream: a single conditional pass
                ctx, ctx_ids = ctx_c
                pred = dit(
                    **model_in,
                    **fixed,
                    **timesteps,
                    ctx=ctx,
                    ctx_ids=ctx_ids,
                    timesteps_ctx=torch.zeros(ctx.shape[:2], device=device),
                )
                pred = {k: pred[k] for k in model_in}
            else:
                pred = sampling.cfg_two_pass(dit, model_in, fixed, timesteps, ctx_uc, ctx_c, guidance)
            return {k: v.float() for k, v in pred.items()}

        shift_act = cfg.sampler_shift if cfg.sampler_shift_action is None else cfg.sampler_shift_action
        if shift_act == cfg.sampler_shift:
            shift_arg: float | dict[str, float] = cfg.sampler_shift
        else:
            shift_arg = {"x_video": cfg.sampler_shift, ak: shift_act}
            if "x_torque" in flow:
                shift_arg["x_torque"] = shift_act
        if cfg.sampler == "cosmos_unipc":
            out = sampling.cosmos_unipc_order2(
                flow, predict, n_steps=cfg.num_inference_steps, shift=shift_arg
            )
        else:
            out = sampling.euler(flow, predict, n_steps=cfg.num_inference_steps, alpha=shift_arg)
        if "x_torque" in out:
            self._last_sample_torque_norm = out["x_torque"][0].float() / cfg.action_scale
        return out[ak][0].float() / cfg.action_scale

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Any],
        *,
        noise: Tensor | None = None,
        video_noise: Tensor | None = None,
        torque_noise: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Observation batch -> ``(B, chunk_size, action_dim)`` in the (normalized) action space of the dataset.

        ``noise`` is the starting action sample ``(B, action_dim, chunk_size)`` and ``video_noise`` the
        starting video latent ``(B, 96, n_pred, *latent_hw)``, where ``n_pred`` is the number of predicted
        latent frames. When None, each is drawn from a CPU generator seeded with ``inference_seed``.
        """
        if kwargs:
            raise NotImplementedError("flux3 does not implement RTC inference arguments yet")
        self.eval()
        cfg = self.config
        cams = self._cameras(batch)
        if cfg.conditioning == "frame":
            cams = cams[:, :, :1]  # frame checkpoints consume the current observation only
        elif cams.shape[2] != cfg.n_image_obs_steps:
            raise ValueError("History prediction needs exactly n_image_obs_steps image observations")
        states, past = self._conditioning_inputs(batch)
        captions = self._captions(batch, states.shape[0])
        chunks = []
        torque_chunks = []
        for i, caption in enumerate(captions):
            canvas = packing.materialize_video(
                cams[i], None, states.device, layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw
            )
            cond = self.packer.pack_video(cfg, self.frozen.video_vae, canvas[None], targets=False)
            action = self.packer.pack_actions(
                cfg,
                states[i : i + 1],
                past[i : i + 1] if past is not None else None,
                targets=False,
            )
            cond.update(action)
            cond.update(self._depth_conditioning(batch, [i], states.device, apply_dropout=False))
            self._last_sample_torque_norm = None
            chunks.append(
                self._sample(
                    cond,
                    caption,
                    cfg.inference_seed,
                    action_noise=noise[i : i + 1] if noise is not None else None,
                    video_noise=video_noise[i : i + 1] if video_noise is not None else None,
                    torque_noise=torque_noise[i : i + 1] if torque_noise is not None else None,
                )
            )
            if self._last_sample_torque_norm is not None:
                torque_chunks.append(self._last_sample_torque_norm)
        self.last_predicted_torque_norm = torch.stack(torque_chunks) if torque_chunks else None
        return self._flip(torch.stack(chunks)).float()

    @torch.no_grad()
    def select_action(
        self,
        batch: dict[str, Any],
        *,
        noise: Tensor | None = None,
        video_noise: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        if self.config.use_relative_actions:
            raise NotImplementedError(
                "flux3 relative-action execution requires RTC, which is not implemented yet. "
                "predict_action_chunk is available for offline evaluation; training remains supported."
            )
        if kwargs:
            raise NotImplementedError("flux3 does not implement RTC inference arguments yet")
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch, noise=noise, video_noise=video_noise)[
                :, : self.config.n_action_steps
            ]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()
