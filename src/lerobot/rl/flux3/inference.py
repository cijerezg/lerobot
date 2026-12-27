"""flux3_rl in the RTC runtime (rl/rtc_actor_runtime.py): the policy, the state window and the chunk decode."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch import Tensor

from lerobot.policies.flux3 import Flux3Policy
from lerobot.policies.flux3.f3 import VEC_DIM, batched_prc_audio, batched_prc_vid, packing, sampling, times_to_ids
from lerobot.policies.flux3.torque_head import pack_torque_samples
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.utils.gripper_torque import smooth_gripper_torque
from lerobot.utils.motor_velocity import smooth_velocity

# Absolute commands before now, [B, n_obs_steps, 7]; the processor integrates the chunk's deltas from the last one.
COMMAND_HISTORY = "observation.command_history"


def _draw_randn(shape: tuple[int, ...], batch: int, generator, device: torch.device) -> Tensor:
    """Draw float32 standard normal noise for ``batch`` items from None, one Generator, or a per-row list."""
    if isinstance(generator, list | tuple):
        rows = [
            torch.randn(1, *shape, generator=g, device=g.device, dtype=torch.float32).to(device)
            for g in generator
        ]
        return torch.cat(rows, dim=0)
    if isinstance(generator, torch.Generator):
        return torch.randn(batch, *shape, generator=generator, device=generator.device, dtype=torch.float32).to(device)
    return torch.randn(batch, *shape, device=device, dtype=torch.float32)


class Flux3RuntimePolicy(Flux3Policy):
    """Runtime policy with batched DiT sampling, advancing RNG, and Real-Time Chunking (RTC) prefix guidance."""

    def reset(self) -> None:
        super().reset()
        if not hasattr(self, "_runtime_rng"):
            self._runtime_rng = torch.Generator().manual_seed(int(self.config.inference_seed))
        rtc_cfg = getattr(self.config, "rtc_config", None)
        self._rtc_processor = RTCProcessor(rtc_cfg) if rtc_cfg is not None and rtc_cfg.enabled else None

    @torch.no_grad()
    def _sample_batch(
        self,
        cond: dict[str, Tensor],
        captions: list[str],
        *,
        generator=None,
        action_noise: Tensor | None = None,
        video_noise: Tensor | None = None,
        torque_noise: Tensor | None = None,
        inference_delay: int | None = None,
        prev_chunk_left_over: Tensor | None = None,
        execution_horizon: int | None = None,
    ) -> Tensor:
        cfg, m, mdt = self.config, self.modality, self.dtype_
        ak, ck = f"x_{m}", f"x_{m}_cond"
        device = cond["x_video_cond"].device
        b = len(captions)
        n_pred = self.packer.predicted_latent_frames(cfg)
        gen = self._runtime_rng if generator is None else generator
        if video_noise is None:
            video_noise = _draw_randn((packing.LATENT_CHANNELS, n_pred, *cfg.future_latent_hw), b, gen, device)
        else:
            video_noise = video_noise.to(device=device, dtype=torch.float32)
        if action_noise is None:
            action_noise = _draw_randn((cfg.action_dim, cfg.chunk_size), b, gen, device)
        else:
            action_noise = action_noise.to(device=device, dtype=torch.float32)
        if cfg.predict_torque:
            if torque_noise is None:
                torque_noise = _draw_randn((cfg.action_dim, cfg.chunk_size), b, gen, device)
            else:
                torque_noise = torque_noise.to(device=device, dtype=torch.float32)

        x_video, x_video_ids = batched_prc_vid(video_noise, self.packer.predicted_video_times(cfg, b))
        x_video_ids = packing.future_grid_ids(cfg, x_video_ids)
        x_action, x_action_ids = batched_prc_audio(action_noise, times_to_ids(self.packer.action_times(cfg, b)))

        flow = {"x_video": x_video.to(device), ak: x_action.to(device)}
        fixed = {
            "x_video_ids": x_video_ids.to(device),
            f"{ak}_ids": x_action_ids.to(device),
            "x_video_cond": cond["x_video_cond"].to(device, mdt),
            "x_video_cond_ids": cond["x_video_cond_ids"].to(device),
            "x_video_cond_timesteps": torch.zeros(b, cond["x_video_cond"].shape[1], device=device),
            ck: cond[ck].to(device, mdt),
            f"{ck}_ids": cond[f"{ck}_ids"].to(device),
            f"{ck}_timesteps": torch.zeros(b, cond[ck].shape[1], device=device),
            "vector": torch.zeros(b, VEC_DIM, device=device, dtype=mdt),
        }
        if "x_depth_cond" in cond:
            fixed["x_depth_cond"] = cond["x_depth_cond"].to(device, mdt)
            fixed["x_depth_cond_ids"] = cond["x_depth_cond_ids"].to(device)
        act_guidance = cfg.guidance_scale if cfg.guidance_scale_action is None else cfg.guidance_scale_action
        guidance = {
            "x_video": cfg.guidance_scale,
            ak: act_guidance,
        }
        if cfg.predict_torque and torque_noise is not None:
            x_torque, x_torque_ids = pack_torque_samples(torque_noise, cfg)
            flow["x_torque"] = x_torque.to(device)
            fixed["x_torque_ids"] = x_torque_ids.to(device)
            guidance["x_torque"] = act_guidance
        use_cfg = any(g != 1.0 for g in guidance.values())
        ctxs = [self._context(c, device) for c in captions]
        ctx = torch.cat([c[0] for c in ctxs], dim=0)
        ctx_ids = torch.cat([c[1] for c in ctxs], dim=0).to(device)
        ctx_c = (ctx, ctx_ids)
        if use_cfg:
            uc0, uc_ids0 = self._context("", device)
            ctx_uc = (uc0.expand(b, -1, -1).contiguous(), uc_ids0.expand(b, -1, -1).contiguous().to(device))
        else:
            ctx_uc = None

        rtc = getattr(self, "_rtc_processor", None)
        if rtc is None and getattr(cfg, "rtc_config", None) is not None and cfg.rtc_config.enabled:
            rtc = self._rtc_processor = RTCProcessor(cfg.rtc_config)
        prev_scaled = None
        if rtc is not None and prev_chunk_left_over is not None:
            prev = prev_chunk_left_over.to(device=device, dtype=torch.float32)
            if prev.ndim == 2:
                prev = prev.unsqueeze(0)
            prev_scaled = self._flip(prev[..., : cfg.action_dim]) * cfg.action_scale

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
                "x_video_timesteps": torch.full((b, samples["x_video"].shape[1]), t_vid, device=device),
                f"{ak}_timesteps": torch.full((b, cfg.chunk_size), t_act, device=device),
            }
            if "x_torque" in samples:
                t_trq = _tick_to_float(t["x_torque"]) if isinstance(t, dict) else t_act
                timesteps["x_torque_timesteps"] = torch.full((b, cfg.chunk_size), t_trq, device=device)
            model_in = {k: v.to(mdt) for k, v in samples.items()}
            if ctx_uc is None:
                pred = dit(
                    **model_in,
                    **fixed,
                    **timesteps,
                    ctx=ctx_c[0],
                    ctx_ids=ctx_c[1],
                    timesteps_ctx=torch.zeros(ctx_c[0].shape[:2], device=device),
                )
                pred = {k: pred[k] for k in model_in}
            else:
                pred = sampling.cfg_two_pass(dit, model_in, fixed, timesteps, ctx_uc, ctx_c, guidance)
            out = {k: v.float() for k, v in pred.items()}
            if prev_scaled is not None and rtc is not None:
                out[ak] = rtc.denoise_step(
                    x_t=samples[ak].float(),
                    prev_chunk_left_over=prev_scaled,
                    inference_delay=int(inference_delay or 0),
                    time=t_act,
                    original_denoise_step_partial=lambda _x: out[ak],
                    execution_horizon=execution_horizon,
                )
            return out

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
        self._last_batch_torque_norm = (
            out["x_torque"].float() / cfg.action_scale if "x_torque" in out else None
        )
        return out[ak].float() / cfg.action_scale

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch,
        inference_delay: int | None = None,
        prev_chunk_left_over: Tensor | None = None,
        execution_horizon: int | None = None,
        generator=None,
        *,
        noise: Tensor | None = None,
        video_noise: Tensor | None = None,
        torque_noise: Tensor | None = None,
    ):
        if not isinstance(batch, dict):
            return super().predict_action_chunk(batch)
        self.eval()
        cfg = self.config
        cams = self._cameras(batch)
        if cfg.conditioning == "frame":
            cams = cams[:, :, :1]
        elif cams.shape[2] != cfg.n_image_obs_steps:
            raise ValueError("History prediction needs exactly n_image_obs_steps image observations")
        states, past = self._conditioning_inputs(batch)
        b = states.shape[0]
        captions = self._captions(batch, b)
        lengths = [self._context(c, states.device)[0].shape[1] for c in captions]
        groups: dict[int, list[int]] = defaultdict(list)
        for i, length in enumerate(lengths):
            groups[length].append(i)

        out = torch.empty(b, cfg.chunk_size, cfg.action_dim, device=states.device, dtype=torch.float32)
        trq_out = (
            torch.empty(b, cfg.chunk_size, cfg.action_dim, device=states.device, dtype=torch.float32)
            if cfg.predict_torque
            else None
        )
        for idxs in groups.values():
            if len(idxs) > 1:
                unique_cam_idxs: list[int] = []
                cam_inv: list[int] = []
                for i in idxs:
                    matched_u = next(
                        (u_pos for u_pos, u_i in enumerate(unique_cam_idxs) if torch.equal(cams[i], cams[u_i])),
                        None,
                    )
                    if matched_u is None:
                        matched_u = len(unique_cam_idxs)
                        unique_cam_idxs.append(i)
                    cam_inv.append(matched_u)
                uniq_videos = torch.stack(
                    [
                        packing.materialize_video(
                            cams[u_i], None, states.device, layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw
                        )
                        for u_i in unique_cam_idxs
                    ]
                )
                uniq_vid_cond = self.packer.pack_video(cfg, self.frozen.video_vae, uniq_videos, targets=False)
                inv_t = torch.tensor(cam_inv, device=states.device, dtype=torch.long)
                cond = {k: v[inv_t] for k, v in uniq_vid_cond.items()}
            else:
                videos = torch.stack(
                    [
                        packing.materialize_video(
                            cams[i], None, states.device, layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw
                        )
                        for i in idxs
                    ]
                )
                cond = self.packer.pack_video(cfg, self.frozen.video_vae, videos, targets=False)
            cond.update(
                self.packer.pack_actions(
                    cfg,
                    states[idxs],
                    past[idxs] if past is not None else None,
                    targets=False,
                )
            )
            if len(idxs) > 1 and getattr(cfg, "use_wrist_depth", False):
                from lerobot.policies.flux3.wrist_depth import WRIST_DEPTH_FRAMES, WRIST_DEPTH_GRID, wrist_depth_observation_key

                d_key = (
                    WRIST_DEPTH_FRAMES
                    if WRIST_DEPTH_FRAMES in batch
                    else (WRIST_DEPTH_GRID if WRIST_DEPTH_GRID in batch else wrist_depth_observation_key(cfg))
                )
                if d_key in batch:
                    d_src = torch.as_tensor(batch[d_key])
                    uniq_d_idxs: list[int] = []
                    d_inv: list[int] = []
                    for i in idxs:
                        matched_d = next(
                            (u_pos for u_pos, u_i in enumerate(uniq_d_idxs) if torch.equal(d_src[i], d_src[u_i])),
                            None,
                        )
                        if matched_d is None:
                            matched_d = len(uniq_d_idxs)
                            uniq_d_idxs.append(i)
                        d_inv.append(matched_d)
                    uniq_depth_cond = self._depth_conditioning(batch, uniq_d_idxs, states.device, apply_dropout=False)
                    d_inv_t = torch.tensor(d_inv, device=states.device, dtype=torch.long)
                    depth_cond = {k: v[d_inv_t] for k, v in uniq_depth_cond.items()}
                else:
                    depth_cond = self._depth_conditioning(batch, idxs, states.device, apply_dropout=False)
            else:
                depth_cond = self._depth_conditioning(batch, idxs, states.device, apply_dropout=False)
            cond.update(depth_cond)
            sub_gen = [generator[i] for i in idxs] if isinstance(generator, list | tuple) else generator
            sub_prev = prev_chunk_left_over
            if sub_prev is not None and sub_prev.ndim == 3 and sub_prev.shape[0] == b:
                sub_prev = sub_prev[idxs]
            sub_action_noise = noise[idxs] if noise is not None else None
            sub_video_noise = video_noise[idxs] if video_noise is not None else None
            sub_torque_noise = torque_noise[idxs] if torque_noise is not None else None
            max_dit_batch = 32
            if (
                len(idxs) > max_dit_batch
                and sub_action_noise is not None
                and sub_video_noise is not None
                and (not cfg.predict_torque or sub_torque_noise is not None)
                and not isinstance(sub_gen, list | tuple)
            ):
                chunk_parts = []
                trq_parts = []
                for s in range(0, len(idxs), max_dit_batch):
                    e = min(s + max_dit_batch, len(idxs))
                    sub_cond = {k: v[s:e] for k, v in cond.items()}
                    part_prev = (
                        sub_prev[s:e]
                        if (sub_prev is not None and sub_prev.ndim == 3 and sub_prev.shape[0] == len(idxs))
                        else sub_prev
                    )
                    chunk_parts.append(
                        self._sample_batch(
                            sub_cond,
                            [captions[i] for i in idxs[s:e]],
                            generator=sub_gen,
                            action_noise=sub_action_noise[s:e],
                            video_noise=sub_video_noise[s:e],
                            torque_noise=sub_torque_noise[s:e] if sub_torque_noise is not None else None,
                            inference_delay=inference_delay,
                            prev_chunk_left_over=part_prev,
                            execution_horizon=execution_horizon,
                        )
                    )
                    if trq_out is not None and self._last_batch_torque_norm is not None:
                        trq_parts.append(self._last_batch_torque_norm)
                chunks = torch.cat(chunk_parts, dim=0)
                if trq_out is not None and trq_parts:
                    trq_out[idxs] = torch.cat(trq_parts, dim=0)
            else:
                chunks = self._sample_batch(
                    cond,
                    [captions[i] for i in idxs],
                    generator=sub_gen,
                    action_noise=sub_action_noise,
                    video_noise=sub_video_noise,
                    torque_noise=sub_torque_noise,
                    inference_delay=inference_delay,
                    prev_chunk_left_over=sub_prev,
                    execution_horizon=execution_horizon,
                )
                if trq_out is not None and self._last_batch_torque_norm is not None:
                    trq_out[idxs] = self._last_batch_torque_norm
            out[idxs] = self._flip(chunks).float()
        self.last_predicted_torque_norm = trq_out
        return out


def state_window(
    positions: np.ndarray,
    velocities,
    torques,
    offsets,
    *,
    include_velocity: bool = True,
) -> np.ndarray:
    """[len(offsets), 21 or 14]: position (+ optional smoothed velocity) + smoothed torque at now + offsets.

    ``positions`` is the window itself. ``velocities`` and ``torques`` are the raw readings of the
    episode's last control steps, oldest first, the last one now; they are smoothed as in
    ``windows.states`` and held at the episode's first reading as in ``windows.windows``.
    """
    torque = np.stack([smooth_gripper_torque(joint) for joint in np.array(torques, dtype=np.float64).T], axis=1)
    index = np.clip(len(torque) - 1 + np.asarray(offsets), 0, None)
    if not include_velocity:
        return np.concatenate([positions, torque[index]], axis=1).astype(np.float32)
    velocity = smooth_velocity(np.array(velocities))
    vel_index = np.clip(len(velocity) - 1 + np.asarray(offsets), 0, None)
    return np.concatenate([positions, velocity[vel_index], torque[index]], axis=1).astype(np.float32)


def chunk_postprocessor(postprocessor):
    """The runtime decodes one chunk [T, 7]; the flux3 postprocessor reads 2 dimensions as one step per row."""

    def _decode(chunk):
        return postprocessor(chunk[None])[0]

    _decode.steps = getattr(postprocessor, "steps", [])
    return _decode
