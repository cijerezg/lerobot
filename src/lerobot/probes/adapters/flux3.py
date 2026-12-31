"""
FLUX 3 Action adapter for :class:`lerobot.probes.base.ProbablePolicy` (policy type ``flux3_rl``).

The probes hand over frames of ``probes.utils.probe_frame_inputs``; the adapter builds the batch of
``Flux3Trainer.build_inference_batch`` from them and calls the policy's own sampler.

Where each capture reads the model:

* The DiT has ``depth`` own-stream blocks per stream, then the joint blocks (``single_blocks``) over one
  sequence: the text, then the future video, the image snapshots (oldest first), the action tokens and the
  state tokens (oldest first). Representation layers count all of them (own-stream 0 .. depth - 1, joint
  after); attention layers are joint block indices.
* A capture reads one conditional DiT pass of one sampling step and stops the sampler after it.
  Representations use the first step (pure noise). Attention maps ``timestep`` in [0, 1] onto the sampling
  steps: 0 = first, 1 = last.
* The start noise of a sample is the action noise and the future video noise. ``flow_noise_like`` returns
  both in one row (action first), drawn as the policy draws them from a seed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as F_vision
from torch import Tensor

from lerobot.datasets.diverse_actor_selection import CAMERA_ROLE_MAP
from lerobot.policies.flux3 import make_flux3_pre_post_processors
from lerobot.policies.flux3.f3 import VEC_DIM, packing
from lerobot.policies.flux3.processor_flux3 import ObservationHistoryNormalizerProcessorStep
from lerobot.policies.flux3.torque_head import FUTURE_TORQUE
from lerobot.policies.flux3.wrist_depth import wrist_depth_observation_key
from lerobot.probes.base import AttentionCaptureResult, ProbablePolicy
from lerobot.probes.utils import COMMAND_HISTORY_KEY, MOTION_INDEX_KEY, MOTOR_TORQUE_KEY, split_probe_complementary
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.inference import COMMAND_HISTORY, Flux3RuntimePolicy
from lerobot.rl.flux3.rl_flux3 import MOTION_LEVELS, SPEED_LEVEL_ALIASES, render_caption
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.motor_velocity import VELOCITY_KEY

_WINDOWS: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_FUTURE_TORQUES: dict[tuple, np.ndarray] = {}


def frame_windows(dataset, policy_cfg, global_idx: int) -> tuple[Tensor, Tensor]:
    """One frame's state window [n_obs_steps, 14 or 21] and the commands before it [n_obs_steps, 7].

    The columns the trainer installs in the buffer (``Flux3Trainer.prepare_buffer``), read once per root.
    """
    inc_vel = bool(getattr(policy_cfg, "include_velocity", True))
    cache_key = (str(dataset.root), tuple(policy_cfg.obs_offsets), int(policy_cfg.n_obs_steps), inc_vel)
    if cache_key not in _WINDOWS:
        frames = windows.read_frames(dataset.root, include_velocity=inc_vel)
        commands = np.stack(frames[ACTION]).astype(np.float32)
        _WINDOWS[cache_key] = (
            windows.windows(windows.states(frames, include_velocity=inc_vel), frames, policy_cfg.obs_offsets),
            windows.windows(commands, frames, range(-policy_cfg.n_obs_steps, 0)),
        )
    states, commands = _WINDOWS[cache_key]
    return torch.as_tensor(states[global_idx]), torch.as_tensor(commands[global_idx])


class _PassDone(Exception):
    """Raised after the DiT pass a capture reads: the rest of the sampling is not needed."""


class Flux3Adapter(ProbablePolicy):
    def __init__(self, policy, preprocessor, postprocessor, device: torch.device, cfg):
        super().__init__(policy, preprocessor, postprocessor, device, cfg)
        self._future_datasets: dict[str, object] = {}

    @classmethod
    def load(cls, cfg, device: torch.device, dataset) -> "Flux3Adapter":
        policy_cfg = cfg.policy
        policy_cfg.device = device.type
        policy_cfg.compile_model = False  # the captures hook the DiT's blocks
        assert policy_cfg.camera_layout == "side_by_side" and (
            policy_cfg.camera_snapshot_offsets_frames is not None
            or 1 <= policy_cfg.history_snapshots <= policy_cfg.n_obs_steps
        )
        if policy_cfg.pretrained_path:
            # the quantiles of the training roots, saved with the checkpoint's config
            saved = json.loads((Path(policy_cfg.pretrained_path) / "config.json").read_text())
            policy_cfg.normalization_stats = saved["normalization_stats"]
            preprocessor, postprocessor = make_flux3_pre_post_processors(policy_cfg)
            policy = Flux3RuntimePolicy.from_pretrained(policy_cfg.pretrained_path, config=policy_cfg).to(device).eval()
        else:
            from lerobot.rl.offline_dataset_utils import get_offline_dataset_sources

            roots = [source.root for source in get_offline_dataset_sources(cfg)]
            policy_cfg.normalization_stats = windows.normalization_stats(
                roots,
                policy_cfg.delta_absolute_dims,
                action_representation=policy_cfg.action_representation,
                chunk_size=policy_cfg.chunk_size,
                include_velocity=policy_cfg.include_velocity,
            )
            preprocessor, postprocessor = make_flux3_pre_post_processors(policy_cfg)
            policy = Flux3RuntimePolicy(policy_cfg).to(device).eval()
        return cls(policy, preprocessor, postprocessor, device, cfg)

    @property
    def chunk_size(self) -> int:
        return int(self._cfg.policy.chunk_size)

    @property
    def action_dim(self) -> int:
        return int(self._cfg.policy.action_dim)

    # ── Inputs ───────────────────────────────────────────────────────────────

    def _inputs(self, observations: list[dict], task_str: str, subtasks: list) -> dict:
        """``Flux3Trainer.build_inference_batch`` before the preprocessor, one row per probe frame."""
        cfg = self._cfg.policy
        obs = {key: torch.cat([o[key] for o in observations]) for key in observations[0]}
        obs, extra = split_probe_complementary(obs)
        positions = torch.cat([obs[f"history.{OBS_STATE}"], obs[OBS_STATE][:, None]], dim=1).float()
        inc_qual = bool(getattr(cfg, "caption_include_quality", False))
        inc_spd = bool(getattr(cfg, "caption_include_speed", True))
        inc_mot = bool(getattr(cfg, "caption_include_motion", False))
        if inc_mot:
            if MOTION_INDEX_KEY in extra:
                mot_idxs = extra[MOTION_INDEX_KEY].reshape(-1).tolist()
                motions = [
                    MOTION_LEVELS[int(m)] if 0 <= int(m) < len(MOTION_LEVELS) else str(getattr(cfg, "eval_motion", "neutral"))
                    for m in mot_idxs
                ]
            else:
                motions = [str(getattr(cfg, "eval_motion", "neutral"))] * len(subtasks)
        else:
            motions = [None] * len(subtasks)
        if cfg.include_velocity:
            state_tensor = torch.cat([positions, extra[VELOCITY_KEY], extra[MOTOR_TORQUE_KEY]], dim=2)
        else:
            state_tensor = torch.cat([positions, extra[MOTOR_TORQUE_KEY]], dim=2)
        eval_spd = SPEED_LEVEL_ALIASES.get(
            str(getattr(cfg, "eval_speed", "neutral")),
            str(getattr(cfg, "eval_speed", "neutral")),
        )
        eval_qual = str(getattr(cfg, "eval_quality", "high")) if inc_qual else None
        inputs = {
            "task": [
                render_caption(
                    task_str,
                    subtask,
                    False,
                    eval_spd,
                    quality=eval_qual,
                    include_speed=inc_spd,
                    motion=mo,
                )
                for subtask, mo in zip(subtasks, motions, strict=True)
            ],
            OBS_STATE: state_tensor,
            COMMAND_HISTORY: extra[COMMAND_HISTORY_KEY],
        }
        for camera in cfg.camera_order:
            video = torch.cat([obs[f"history.{camera}"], obs[camera][:, None]], dim=1).float()
            resized = F_vision.resize(video.flatten(0, 1), list(cfg.image_storage_size))
            inputs[camera] = resized.unflatten(0, video.shape[:2])
        if getattr(cfg, "use_wrist_depth", False):
            depth_key = wrist_depth_observation_key(cfg)
            if depth_key in obs:
                inputs[depth_key] = obs[depth_key].float()
        return inputs

    def _noise_shapes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        cfg = self._cfg.policy
        n_pred = self._policy.packer.predicted_latent_frames(cfg)
        return (cfg.action_dim, cfg.chunk_size), (packing.LATENT_CHANNELS, n_pred, *cfg.future_latent_hw)

    def _torque_noise_shape(self) -> tuple[int, ...] | None:
        cfg = self._cfg.policy
        return (cfg.action_dim, cfg.chunk_size) if getattr(cfg, "predict_torque", False) else None

    def flow_noise_like(self, n: int, seed: int, device: torch.device | None = None) -> Tensor:
        """The start noise the policy draws from ``seed``, as one row [action, future video (, torque)], on ``n`` rows."""
        action_shape, video_shape = self._noise_shapes()
        torque_shape = self._torque_noise_shape()
        rng = torch.Generator().manual_seed(int(seed))
        video = torch.randn(1, *video_shape, generator=rng)  # the policy's order: video, action (, torque)
        action = torch.randn(1, *action_shape, generator=rng)
        parts = [action.flatten(1), video.flatten(1)]
        if torque_shape is not None:
            torque = torch.randn(1, *torque_shape, generator=rng)
            parts.append(torque.flatten(1))
        return torch.cat(parts, dim=1).expand(n, -1).contiguous()

    def _split_noise(self, noise: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
        action_noise, video_noise, _ = self._split_noise_all(noise)
        return action_noise, video_noise

    def _split_noise_all(
        self, noise: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        if noise is None:
            return None, None, None  # the policy draws from its inference_seed
        action_shape, video_shape = self._noise_shapes()
        torque_shape = self._torque_noise_shape()
        n_action = int(np.prod(action_shape))
        n_video = int(np.prod(video_shape))
        act = noise[:, :n_action].reshape(-1, *action_shape)
        vid = noise[:, n_action : n_action + n_video].reshape(-1, *video_shape)
        trq = None
        if torque_shape is not None and noise.shape[1] >= n_action + n_video + int(np.prod(torque_shape)):
            trq = noise[:, n_action + n_video : n_action + n_video + int(np.prod(torque_shape))].reshape(
                -1, *torque_shape
            )
        return act, vid, trq

    # ── Action prediction ────────────────────────────────────────────────────

    def _predict(self, observations: list[dict], task_str: str, subtasks: list, noise: Tensor | None):
        if noise is None:
            noise = self.flow_noise_like(len(observations), self._cfg.policy.inference_seed)
        batch = self._preprocessor(self._inputs(observations, task_str, subtasks))
        action_noise, video_noise, torque_noise = self._split_noise_all(noise)
        with torch.no_grad():
            norm = self._policy.predict_action_chunk(
                batch, noise=action_noise, video_noise=video_noise, torque_noise=torque_noise
            )
        unnorm = self._postprocessor(norm)
        return unnorm.float().cpu(), norm.float().cpu()

    def predict_action_chunk(
        self, obs, task_str, state=None, advantage=1.0, subtask=None, metadata=None, generator=None
    ):
        noise = None
        if generator is not None:
            action_shape, video_shape = self._noise_shapes()
            torque_shape = self._torque_noise_shape()
            size = int(np.prod(action_shape) + np.prod(video_shape))
            if torque_shape is not None:
                size += int(np.prod(torque_shape))
            noise = torch.randn(1, size, generator=generator, device=generator.device)
        unnorm, norm = self._predict([obs], task_str, [subtask], noise)
        return unnorm[0], norm[0], None

    def predict_action_chunk_batch(
        self, obs, task_str, subtasks, *, metadatas=None, noise=None, generator=None, inference_action_mode=None
    ):
        """One frame under several subtask texts."""
        return self._predict([obs] * len(subtasks), task_str, subtasks, noise)

    def predict_action_chunk_stacked(
        self, observations, task_str, *, subtask=None, metadata=None, noise=None, inference_action_mode=None
    ):
        subtasks = subtask if isinstance(subtask, list) else [subtask] * len(observations)
        return self._predict(observations, task_str, subtasks, noise)

    def normalize_gt_actions(self, gt_actions: Tensor, state: Tensor | None) -> Tensor:
        """The demonstration's commands as the model's targets."""
        step = next(s for s in self._preprocessor.steps if isinstance(s, ObservationHistoryNormalizerProcessorStep))
        if step.action_representation == "anchor":
            targets = gt_actions.float() - state[None, : gt_actions.shape[-1]].float().to(gt_actions.device)
            if step.absolute_dims:
                targets[..., step.absolute_dims] = gt_actions.float()[..., step.absolute_dims]
            return step.scale(targets[None], "action")[0].cpu()
        commands = torch.cat([state[None, : gt_actions.shape[-1]], gt_actions]).float()
        return step._normalized_commands(commands[None])[0].cpu()

    # ── Training objective ───────────────────────────────────────────────────

    def _future_frames(self, root: str, global_idx: int) -> dict[str, Tensor]:
        cfg = self._cfg.policy
        if root not in self._future_datasets:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            fps = float(self._cfg.env.fps)
            times = [(1 + k) / fps for k in range(0, cfg.chunk_size, cfg.future_video_stride)]
            self._future_datasets[root] = LeRobotDataset(
                Path(root).name,
                root=root,
                delta_timestamps={cam: times for cam in cfg.camera_order},
                video_backend=self._cfg.dataset.video_backend,
            )
        item = self._future_datasets[root][int(global_idx)]
        return {
            cam: F_vision.resize(item[cam].float(), list(cfg.image_storage_size))[None]
            for cam in cfg.camera_order
        }

    def _future_torque(self, root: str, global_idx: int) -> Tensor:
        cfg = self._cfg.policy
        cache_key = (str(root), int(cfg.chunk_size), int(cfg.action_dim))
        if cache_key not in _FUTURE_TORQUES:
            frames = windows.read_frames(root, include_velocity=False)
            state_arr = windows.states(frames, include_velocity=False)
            _FUTURE_TORQUES[cache_key] = windows.windows(
                state_arr[:, -cfg.action_dim :],
                frames,
                range(1, cfg.chunk_size + 1),
            )
        return torch.as_tensor(_FUTURE_TORQUES[cache_key][int(global_idx)])[None]

    @torch.no_grad()
    def training_losses(
        self,
        frame: dict,
        *,
        flow_timesteps: Tensor | None = None,
        flow_noise_seed: int | None = None,
        dropout: bool = False,
    ) -> dict:
        """Evaluate FLUX 3's joint action + future-video flow-matching objective across ``flow_timesteps``."""
        cfg = self._cfg.policy
        modality = self._policy.modality
        ak = f"x_{modality}"

        inputs = self._inputs([frame["obs"]], frame["task"], [frame["subtask"]])
        if dropout and cfg.caption_dropout > 0:
            rng_drop = (
                None if flow_noise_seed is None else torch.Generator().manual_seed(int(flow_noise_seed) + 17)
            )
            if bool((torch.rand(1, generator=rng_drop) < cfg.caption_dropout).item()):
                inputs["task"] = [""]

        gt_actions = torch.as_tensor(frame["gt_actions"]).float()
        if gt_actions.ndim == 3:
            gt_actions = gt_actions[0]
        gt_actions = gt_actions[: self.chunk_size, : self.action_dim]
        inputs[ACTION] = torch.cat([inputs[COMMAND_HISTORY].float(), gt_actions[None]], dim=1)

        n_future = len(range(0, cfg.chunk_size, cfg.future_video_stride))
        root = frame.get("dataset_root")
        future_cams = self._future_frames(root, int(frame["global_idx"])) if root else None
        for camera in cfg.camera_order:
            fut = (
                future_cams[camera]
                if future_cams is not None
                else inputs[camera][:, -1:].expand(-1, n_future, -1, -1, -1)
            )
            inputs[camera] = torch.cat([inputs[camera], fut], dim=1)
        if getattr(cfg, "predict_torque", False):
            if root:
                inputs[FUTURE_TORQUE] = self._future_torque(str(root), int(frame["global_idx"]))
            else:
                cur_trq = inputs[OBS_STATE][:, -1:, -self.action_dim :]
                inputs[FUTURE_TORQUE] = cur_trq.expand(-1, self.chunk_size, -1).contiguous()

        batch = self._preprocessor(inputs)
        cams = self._policy._cameras(batch)
        canvas = packing.materialize_video(
            cams[0], None, self._device, layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw
        )
        video_1 = self._policy.packer.pack_video(cfg, self._policy.frozen.video_vae, canvas[None], targets=True)
        state, past_actions = self._policy._conditioning_inputs(batch)
        actions_1 = self._policy._flip(batch[ACTION].float()).to(self._device)
        action_1 = self._policy.packer.pack_actions(
            cfg,
            state.to(self._device),
            past_actions.to(self._device) if past_actions is not None else None,
            actions_1,
        )
        torque_1 = (
            packing.pack_torque_targets(cfg, batch[FUTURE_TORQUE].float().to(self._device))
            if getattr(cfg, "predict_torque", False)
            else None
        )
        caption = self._policy._captions(batch, 1, training=False)[0]
        ctx_1 = self._policy._context(caption, self._device)[0]

        rng = None if flow_noise_seed is None else torch.Generator().manual_seed(int(flow_noise_seed))
        if flow_timesteps is not None:
            action_t = flow_timesteps.detach().float().cpu().reshape(-1)
        else:
            action_t = packing.sample_timesteps(
                1, rng, width=cfg.train_timestep_width, shift=cfg.train_timestep_shift
            )
        k = int(action_t.numel())

        if cfg.separate_timesteps:
            if flow_timesteps is not None and k > 1:
                from scipy.stats import norm as norm_dist

                q = (np.arange(k) + 0.5) / k
                video_q = torch.sigmoid(
                    torch.from_numpy(norm_dist.ppf(q)).float() * cfg.video_logit_std + cfg.video_logit_mean
                )
                perm = torch.arange(k) if rng is None else torch.randperm(k, generator=rng)
                video_t = video_q[perm]
            else:
                video_t = torch.sigmoid(torch.randn(k, generator=rng) * cfg.video_logit_std + cfg.video_logit_mean)
        else:
            video_t = action_t

        video_k = {key: val.expand(k, *val.shape[1:]).contiguous() for key, val in video_1.items()}
        action_k = {key: val.expand(k, *val.shape[1:]).contiguous() for key, val in action_1.items()}
        torque_k = (
            {key: val.expand(k, *val.shape[1:]).contiguous() for key, val in torque_1.items()}
            if torque_1 is not None
            else None
        )
        text_k = packing.pack_text(ctx_1.expand(k, *ctx_1.shape[1:]).contiguous(), VEC_DIM)

        kwargs, targets = packing.build_forward_kwargs(
            video_k,
            action_k,
            text_k,
            video_t,
            modality,
            rng,
            action_timesteps=action_t,
            conditioning_noise_max=cfg.conditioning_noise_max if dropout else 0.0,
            torque=torque_k,
        )
        if getattr(cfg, "use_wrist_depth", False):
            depth_1 = self._policy._depth_conditioning(batch, [0], self._device, apply_dropout=dropout)
            kwargs.update({key: val.expand(k, *val.shape[1:]).contiguous() for key, val in depth_1.items()})
        pred = self._policy.dit(**self._policy._cast_inputs(kwargs))

        sq_err = (pred[ak].float() - targets[ak].float()).square()  # [K, chunk_size, action_dim]
        vid_sq = (pred["x_video"].float() - targets["x_video"].float()).square()  # [K, t_lat * h * w, C]
        t_lat = int(self._policy.packer.predicted_latent_frames(cfg))
        vid_sq_3d = vid_sq.reshape(k, t_lat, -1)
        vid_order = torch.argsort(video_t)
        losses = packing.flow_loss(
            pred,
            targets,
            modality,
            cfg.action_loss_weight,
            cfg.video_loss_weight,
            reduction=cfg.loss_reduction,
            channel_weights=cfg.action_channel_weights,
            torque_weight=getattr(cfg, "torque_loss_weight", 0.0),
            torque_channel_weights=getattr(cfg, "torque_channel_weights", None),
        )
        loss_total = float(losses["loss"].item())
        action_mse = float(sq_err.mean().item())
        video_mse = float(losses["video_mse"].item())
        torque_mse = float(losses["torque_mse"].item()) if "torque_mse" in losses else None

        return {
            "loss_total": loss_total,
            "loss_flow": loss_total,
            "loss_flow_joint": action_mse,
            "loss_video_flow": video_mse,
            "loss_torque_flow": torque_mse,
            "loss_hand_joint": None,
            "loss_hand_pose": None,
            "loss_hand_fk": None,
            "loss_discrete_ce": None,
            "loss_discrete_z": None,
            "loss_flow_by_timestep": sq_err.mean(dim=(1, 2)).cpu().numpy(),
            "loss_flow_by_action_step": sq_err.mean(dim=(0, 2)).cpu().numpy(),
            "loss_flow_by_dim": sq_err.mean(dim=(0, 1)).cpu().numpy(),
            "loss_video_by_timestep": vid_sq_3d[vid_order].mean(dim=(1, 2)).cpu().numpy(),
            "loss_video_by_latent_frame": vid_sq_3d.mean(dim=(0, 2)).cpu().numpy(),
            "video_timesteps": video_t[vid_order].cpu().numpy(),
            "flow_timesteps": action_t.numpy(),
            "valid_dims": [True] * self.action_dim,
        }

    # ── One DiT pass ─────────────────────────────────────────────────────────

    def _layout(self, kwargs: dict) -> dict[str, tuple[int, int]]:
        """Token spans of the joint sequence: the text, then each stream in the DiT's order."""
        start = kwargs["ctx"].shape[1]
        layout = {"text": (0, start)}
        lengths = {}
        for key, stream in self._policy.dit.sequence.items():
            if key in kwargs:
                lengths[stream] = lengths.get(stream, 0) + kwargs[key].shape[1]
        for stream, length in lengths.items():
            layout[stream] = (start, start + length)
            start += length
        if "x_depth_cond" in kwargs:
            n_d = kwargs["x_depth_cond"].shape[1]
            layout["depth_cond"] = (start, start + n_d)
            start += n_d
        if "x_torque" in kwargs:
            n_t = kwargs["x_torque"].shape[1]
            layout["torque"] = (start, start + n_t)
            start += n_t
        return layout

    def _run_pass(self, batch: dict, step: int, noise: Tensor, attach) -> None:
        """Sample one frame up to the conditional DiT pass of sampling step ``step``.

        ``attach(layout)`` registers the block hooks for that pass and returns them.
        """
        cfg = self._cfg.policy
        dit = self._policy.dit
        action_guidance = cfg.guidance_scale if cfg.guidance_scale_action is None else cfg.guidance_scale_action
        # with guidance, a sampling step is an unconditional pass, then the conditional one
        passes = 1 if cfg.guidance_scale == 1.0 and action_guidance == 1.0 else 2
        target = step * passes + passes - 1
        calls = 0
        hooks = []

        def before(module, args, kwargs):
            nonlocal calls
            if calls == target:
                hooks.extend(attach(self._layout(kwargs)))
            calls += 1

        def after(module, args, kwargs, output):
            if calls == target + 1:
                raise _PassDone

        hooks.append(dit.register_forward_pre_hook(before, with_kwargs=True))
        hooks.append(dit.register_forward_hook(after, with_kwargs=True))
        action_noise, video_noise, torque_noise = self._split_noise_all(noise)
        try:
            with torch.no_grad():
                self._policy.predict_action_chunk(
                    batch, noise=action_noise, video_noise=video_noise, torque_noise=torque_noise
                )
        except _PassDone:
            pass
        finally:
            for hook in hooks:
                hook.remove()

    def _camera_patches(self, snapshot: int, camera: int) -> Tensor:
        """Tokens of one camera in one snapshot, counted from the start of the snapshot stream.

        A snapshot is the side by side canvas, tokens in row order: the camera owns a band of columns.
        """
        cfg = self._cfg.policy
        h, w = cfg.latent_hw
        width = w // len(cfg.camera_order)
        grid = torch.arange(h * w).reshape(h, w)[:, camera * width : (camera + 1) * width]
        return snapshot * h * w + grid.reshape(-1)

    # ── Representations ──────────────────────────────────────────────────────

    def _groups(self) -> dict[str, tuple[str, Tensor | slice]]:
        """Token group -> (stream, tokens inside the stream), under the names the representation probes use.

        ``state`` and the two image groups are the current observation; ``subtask`` is the whole caption.
        """
        cfg = self._cfg.policy
        modality = self._policy.modality
        now = cfg.n_obs_steps - 1
        g = cfg.split_state_groups
        state_slice = slice(g * now, g * (now + 1)) if g > 1 else slice(now, now + 1)
        groups = {
            "action": (modality, slice(None)),
            "state": (f"{modality}_cond", state_slice),
            "subtask": ("text", slice(None)),
        }
        segments = packing.snapshot_segment_slices(cfg)
        for c, camera in enumerate(cfg.camera_order):
            role = CAMERA_ROLE_MAP["rebot"][camera.rsplit(".", 1)[-1]]
            current_seg = [grid for cam, _, offset, grid in segments if cam == camera and offset == 0]
            groups[f"img_{role}"] = (
                ("video_cond", current_seg[-1])
                if current_seg
                else ("video_cond", self._camera_patches(cfg.n_image_obs_steps - 1, c))
            )
        return groups

    def capture_layer_representations(
        self,
        obs,
        task_str,
        subtask=None,
        metadata=None,
        extra_complementary=None,
        noise_seed: int = 0,
        output_dtype: torch.dtype = torch.float16,
        capture_native_views: bool = False,
    ) -> dict:
        """Mean token of each group at every block's output, first sampling step: [depth + joint blocks, hidden]."""
        dit = self._policy.dit
        groups = self._groups()
        pooled = {group: {} for group in groups}
        n_tokens = {}

        def attach(layout):
            def keep(layer, stream, tokens):
                for group, (group_stream, index) in groups.items():
                    if group_stream == stream:
                        picked = tokens[index]
                        pooled[group][layer] = picked.float().mean(0)
                        n_tokens[group] = picked.shape[0]

            def own(layer, stream):
                return lambda module, inputs, output: keep(layer, stream, output[0])

            def joint(layer):
                def hook(module, inputs, output):
                    sequence = torch.cat(output, dim=1)[0]  # (text, content)
                    for stream, (start, end) in layout.items():
                        keep(layer, stream, sequence[start:end])

                return hook

            hooks = []
            for stream, blocks in dit.content_mode_blocks.items():
                hooks += [block.register_forward_hook(own(d, stream)) for d, block in enumerate(blocks)]
            hooks += [block.register_forward_hook(own(d, "text")) for d, block in enumerate(dit.txt_mode_blocks)]
            hooks += [
                block.register_forward_hook(joint(dit.depth + i)) for i, block in enumerate(dit.single_blocks)
            ]
            return hooks

        batch = self._preprocessor(self._inputs([obs], task_str, [subtask]))
        self._run_pass(batch, 0, self.flow_noise_like(1, noise_seed), attach)
        layers = {
            group: torch.stack([by_layer[layer] for layer in sorted(by_layer)]).to(output_dtype)
            for group, by_layer in pooled.items()
        }
        return {
            "encoder": {group: value for group, value in layers.items() if group != "action"},
            "action_expert": {"action": layers["action"]},
            "n_tokens": n_tokens,
        }

    def capture_representations(
        self, obs, task_str, state=None, timestep=1.0, gt_actions=None, gt_subtask=None, metadata=None
    ) -> dict[str, Tensor]:
        """Each group's mean token after the last joint block, first sampling step."""
        reps = self.capture_layer_representations(obs, task_str, subtask=gt_subtask, output_dtype=torch.float32)
        return {group: value[-1].cpu() for group, value in {**reps["encoder"], **reps["action_expert"]}.items()}

    # ── Attention ────────────────────────────────────────────────────────────

    def capture_attention(
        self,
        obs,
        task_str,
        state=None,
        timestep: float = 0.5,
        layers=None,
        requires_grad: bool = False,
        gt_actions=None,
        subtask=None,
        metadata=None,
    ) -> AttentionCaptureResult:
        """Attention of the action tokens over the whole joint sequence, per joint block.

        ``cross_attn_by_layer[i]`` is [1, heads, chunk, sequence] and sums to 1 over the sequence (the
        action tokens' own columns included; ``self_attn_by_layer`` is that part alone).
        """
        if requires_grad:
            raise NotImplementedError("flux3 attention capture runs without gradients")
        cfg = self._cfg.policy
        modality = self._policy.modality
        blocks = self._policy.dit.single_blocks
        layers = range(len(blocks)) if layers is None else layers
        step = round(float(timestep) * (cfg.num_inference_steps - 1))
        attention = {}
        spans = {}

        def attach(layout):
            spans.update(layout)
            first, last = layout[modality]

            def read(layer):
                def hook(module, args):
                    q, k = args[0].float(), args[1].float()  # [1, heads, sequence, head dim], after the rotation
                    assert k.shape[2] == max(end for _, end in layout.values())
                    scores = q[:, :, first:last] @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
                    attention[layer] = scores.softmax(-1).cpu()

                return hook

            return [blocks[layer].attention.register_forward_pre_hook(read(layer)) for layer in layers]

        inputs = self._inputs([obs], task_str, [subtask])
        images = {camera: inputs[camera][0] for camera in cfg.camera_order}  # [n_obs_steps, 3, H, W] in [0, 1]
        self._run_pass(self._preprocessor(inputs), step, self.flow_noise_like(1, cfg.inference_seed), attach)

        fps = float(self._cfg.env.fps)
        state_ages = [f"{offset / fps:+g}s" for offset in cfg.obs_offsets]
        first, last = spans[modality]
        columns = {
            "text": list(range(*spans["text"])),
            "future_video": list(range(*spans["video"])),
            "action": list(range(first, last)),
        }
        if "torque" in spans:
            columns["future_torque"] = list(range(*spans["torque"]))
        cond_base = spans[f"{modality}_cond"][0]
        if getattr(cfg, "split_state_tokens", False):
            g = cfg.split_state_groups
            for s, age in enumerate(state_ages):
                columns[f"pos_{age}"] = [cond_base + g * s]
                if g == 3:
                    columns[f"vel_{age}"] = [cond_base + 3 * s + 1]
                    columns[f"torque_{age}"] = [cond_base + 3 * s + 2]
                else:
                    columns[f"torque_{age}"] = [cond_base + 2 * s + 1]
        else:
            for s, age in enumerate(state_ages):
                columns[f"state_{age}"] = [cond_base + s]
        patch_indices, image_tensors = {}, {}
        wrist_img_by_offset: dict[int, Tensor] = {}
        for camera, slot_idx, offset, grid in packing.snapshot_segment_slices(cfg):
            age = f"{offset / fps:+g}s"
            name = f"img_{camera.rsplit('.', 1)[-1]}_{age}"
            patch_indices[name] = (spans["video_cond"][0] + grid).tolist()
            image_tensors[name] = images[camera][slot_idx][None] * 2 - 1
            if camera == cfg.wrist_depth_camera:
                wrist_img_by_offset[int(offset)] = image_tensors[name]
        if "depth_cond" in spans:
            d_start, d_end = spans["depth_cond"]
            d_offs = cfg.wrist_depth_offsets
            per_snap = (d_end - d_start) // len(d_offs)
            fallback_wrist = images[cfg.wrist_depth_camera][-1][None] * 2 - 1
            for d_i, d_off in enumerate(d_offs):
                d_age = f"{d_off / fps:+g}s"
                seg_name = f"depth_{d_age}"
                seg_idxs = list(range(d_start + d_i * per_snap, d_start + (d_i + 1) * per_snap))
                columns[seg_name] = seg_idxs
                patch_indices[seg_name] = seg_idxs
                image_tensors[seg_name] = wrist_img_by_offset.get(int(d_off), fallback_wrist)
        names = {
            "video": "future_video",
            "video_cond": "snapshots",
            f"{modality}_cond": "state",
            "depth_cond": "depth",
            "torque": "future_torque",
        }
        return AttentionCaptureResult(
            cross_attn_by_layer=attention,
            self_attn_by_layer={layer: value[..., first:last] for layer, value in attention.items()},
            encoder_segments=[(names.get(stream, stream), start, end) for stream, (start, end) in spans.items()],
            encoder_pad_masks=None,
            image_tensors=[],
            patches_per_cam=len(next(iter(patch_indices.values()))),
            task_tokens=None,
            subtask_tokens=None,
            tokenizer=None,
            extras={
                "image_overlay_segments": list(patch_indices),
                "image_patch_indices_by_segment": patch_indices,
                "image_tensors_by_segment": image_tensors,
                "column_segments": columns,
                "sampling_step": step,
            },
        )

    # ── No critic ────────────────────────────────────────────────────────────

    def predict_value(self, *args, **kwargs):
        raise NotImplementedError("flux3_rl has no critic")

    def predict_value_and_probs(self, *args, **kwargs):
        raise NotImplementedError("flux3_rl has no critic")
