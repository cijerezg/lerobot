"""Chained-episode multi-source dataset & stratified sampler for FlowDPG Twin-Critic IQL.

Replaces ``ReplayBuffer.sample()`` (which drops terminal 60-frame chunks and lacks ``next_`` complementary
columns at ``t + 60``) with a fast, zero-copy sampler over:
* Precomputed ``RootTransitions`` (chained brick attempts, negative stage-progress ``R_t``, terminal anchors,
  exact ``G_t``, and half-speed time-dilation targets ``s_{t+30}``).
* Pre-cached ``VideoVAE`` 1-frame ``bfloat16`` snapshot latents (``latent_cache.py``).
* Pre-cached 16-bit D405 wrist depth ``uint16`` memmaps (``wrist_depth_data.py``).
* Exact fp32 state windows ``[-60, -30, -15, 0]`` and normalized ``(60, 7)`` anchor-delta action chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lerobot.policies.flux3.wrist_depth import wrist_depth_ids, wrist_depth_pointmap_tokens
from lerobot.rl.flowdpg.config import DatasetSourceSpec, Flux3CriticConfig
from lerobot.rl.flowdpg.episodes import (
    RootTransitions,
    compute_root_transitions,
    render_critic_caption,
)
from lerobot.rl.flowdpg.ik_redirects import (
    RootMoveRedirectIndex,
    build_root_move_redirect_index,
    synthesize_ik_redirect_pair,
)
from lerobot.rl.flowdpg.latent_cache import gather_snapshot_latents, load_or_build_root_vae_latents
from lerobot.rl.flowdpg.modeling_critic import (
    pack_cached_video_snapshots,
    pack_state_conditioning,
)
from lerobot.rl.flowdpg.proposal import (
    commands_to_normalized_anchor_chunk,
    normalize_With_quantiles,
)
from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.wrist_depth_data import (
    depth_window_rows,
    load_or_build_root_depth_frames_cache,
)
from lerobot.utils.constants import ACTION

logger = logging.getLogger(__name__)


@dataclass
class PreparedRootData:
    name: str
    weight: float
    transitions: RootTransitions
    states_raw: np.ndarray  # (N, D_state) float32 [pos, (vel,) torque]
    commands_raw: np.ndarray  # (N, D_act) float32 absolute commands (deg)
    state_windows_norm: np.ndarray  # (N, H_obs, D_state) float32 normalized state windows
    image_snap_indices: np.ndarray  # (N, T_snap) int32 clipped to physical recording episode
    depth_win_rows: np.ndarray | None  # (N, T_depth) int32 into depth_mmap
    depth_mmap: np.memmap | None  # (N_pngs, px_h, px_w) uint16
    depth_orig_hw: tuple[int, int] | None
    vae_mmap: np.memmap  # (N, 96, H_lat, W_lat) uint16 (bf16 bits)
    valid_indices: np.ndarray  # (N_valid,) int32 valid TD anchors
    train_v: bool = True
    redirect_index: RootMoveRedirectIndex | None = None


def _resolve_media_root(root_path: Path, explicit_media_root: str | None) -> Path:
    if explicit_media_root:
        return Path(explicit_media_root)
    cf_manifest = root_path / "meta" / "counterfactual_manifest.json"
    if cf_manifest.is_file():
        try:
            parent = json.loads(cf_manifest.read_text()).get("parent_root")
            if parent and Path(parent).is_dir():
                return Path(parent)
        except Exception:
            pass
    return root_path


class _DepthCfgShim:
    """Thin adapter exposing the fields ``load_or_build_root_depth_frames_cache`` reads."""

    def __init__(self, cfg: Flux3CriticConfig):
        self.wrist_depth_mode = cfg.wrist_depth_mode
        self.wrist_depth_camera = cfg.wrist_depth_camera
        self.camera_order = list(cfg.camera_keys)
        self.camera_layout = cfg.camera_layout
        self.latent_hw = cfg.latent_hw
        self.wrist_depth_subgrid = 4
        self.wrist_depth_z_min_m = cfg.wrist_depth_z_min_m
        self.wrist_depth_z_max_m = cfg.wrist_depth_z_max_m
        self.wrist_depth_intrinsics = cfg.wrist_depth_intrinsics
        self.wrist_depth_cam_to_tool_r = cfg.wrist_depth_cam_to_tool_r
        self.wrist_depth_cam_to_tool_t = cfg.wrist_depth_cam_to_tool_t


class _DepthIdsCfgShim:
    def __init__(self, cfg: Flux3CriticConfig):
        self.camera_order = list(cfg.camera_keys)
        self.wrist_depth_camera = cfg.wrist_depth_camera
        self.camera_layout = cfg.camera_layout
        self.latent_hw = cfg.latent_hw
        self.wrist_depth_offsets = list(cfg.wrist_depth_offsets_frames)
        self.fps = cfg.fps


class ChainedCriticDataset:
    """Multi-source dataset & vectorized batch builder for ``Flux3TwinCritic``."""

    def __init__(
        self,
        roots: list[PreparedRootData],
        cfg: Flux3CriticConfig,
        normalization_stats: dict[str, dict[str, Any]],
    ):
        if not roots:
            raise ValueError("ChainedCriticDataset requires at least one PreparedRootData")
        self.roots = roots
        self.cfg = cfg
        self.normalization_stats = normalization_stats

        self.state_q01 = torch.tensor(normalization_stats["state"]["q01"], dtype=torch.float32)
        self.state_q99 = torch.tensor(normalization_stats["state"]["q99"], dtype=torch.float32)
        self.action_q01 = torch.tensor(normalization_stats["action"]["q01"], dtype=torch.float32)
        self.action_q99 = torch.tensor(normalization_stats["action"]["q99"], dtype=torch.float32)

        weights = np.array([max(float(r.weight), 0.0) for r in roots], dtype=np.float64)
        if weights.sum() <= 0:
            weights = np.ones(len(roots), dtype=np.float64)
        self.source_probs = weights / weights.sum()
        self._depth_ids_shim = _DepthIdsCfgShim(cfg)

    @classmethod
    def from_config(
        cls,
        cfg: Flux3CriticConfig,
        sources: list[DatasetSourceSpec],
        *,
        normalization_stats: dict[str, dict[str, Any]] | None = None,
        vae: Any | None = None,
        device: str | torch.device = "cuda",
        require_existing_vae_cache: bool = False,
        vae_Override_map: dict[str, np.memmap] | None = None,
    ) -> "ChainedCriticDataset":
        if normalization_stats is None:
            if cfg.normalization_stats is not None:
                normalization_stats = cfg.normalization_stats
            else:
                norm_roots = [s.root for s in sources if s.normalization_source] or [s.root for s in sources]
                normalization_stats = windows.normalization_stats(
                    norm_roots,
                    cfg.delta_absolute_dims,
                    action_representation=cfg.action_representation,
                    chunk_size=cfg.chunk_size,
                    include_velocity=cfg.include_velocity,
                )
        cfg.normalization_stats = normalization_stats

        st_q01 = np.asarray(normalization_stats["state"]["q01"], dtype=np.float32)
        st_q99 = np.asarray(normalization_stats["state"]["q99"], dtype=np.float32)
        st_span = np.maximum(st_q99 - st_q01, 1.0e-6)

        prepared: list[PreparedRootData] = []
        depth_shim = _DepthCfgShim(cfg)
        shared_media_cache: dict[
            str,
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                np.memmap | None,
                tuple[int, int] | None,
                np.memmap,
            ],
        ] = {}

        for spec in sources:
            root_path = Path(spec.root)
            media_path = _resolve_media_root(root_path, spec.media_root)
            media_key = str(media_path.resolve())
            tr = compute_root_transitions(
                root_path,
                chunk_size=cfg.chunk_size,
                fps=cfg.fps,
                discount_per_sec=cfg.discount_per_sec,
                v_fail=cfg.v_fail,
                v_wrong=cfg.v_wrong,
                reward_mode=cfg.reward_mode,  # type: ignore[arg-type]
                max_retry_gap_frames=cfg.max_retry_gap_frames,
            )

            cached_media = shared_media_cache.get(media_key)
            if cached_media is not None and cached_media[0].shape[0] == tr.num_frames:
                st_raw, cmd_raw, st_win_norm, img_snaps, depth_rows, depth_mmap, depth_orig_hw, vae_mmap = cached_media
            else:
                frames_df = windows.read_frames(media_path, include_velocity=cfg.include_velocity)
                st_raw = windows.states(frames_df, include_velocity=cfg.include_velocity)  # (N, 14 or 21)
                cmd_raw = np.stack(frames_df[ACTION]).astype(np.float32)  # (N, 7)

                st_win = windows.windows(st_raw, frames_df, cfg.obs_offsets_frames)  # (N, H_obs, D_state)
                st_win_norm = np.clip(
                    2.0 * (st_win - st_q01[None, None, :]) / st_span[None, None, :] - 1.0,
                    -float(cfg.normalization_clip),
                    float(cfg.normalization_clip),
                ).astype(np.float32)

                idx_all = np.arange(tr.num_frames, dtype=np.int32)[:, None]
                img_offs = np.asarray(cfg.image_offsets_frames, dtype=np.int32)[None, :]
                img_snaps = np.clip(
                    idx_all + img_offs,
                    tr.recording_ep_start[:, None],
                    tr.recording_ep_end[:, None],
                ).astype(np.int32)

                depth_mmap, depth_rows, depth_orig_hw = None, None, None
                if cfg.use_wrist_depth:
                    depth_mmap, frame_to_row, depth_orig_hw = load_or_build_root_depth_frames_cache(
                        media_path,
                        depth_shim,
                        cache_dir=cfg.wrist_depth_cache_dir,
                    )
                    depth_rows = depth_window_rows(
                        frame_to_row,
                        tr.recording_episode.astype(np.int64),
                        cfg.wrist_depth_offsets_frames,
                    )

                if vae_Override_map is not None and str(root_path) in vae_Override_map:
                    vae_mmap = vae_Override_map[str(root_path)]
                elif vae_Override_map is not None and str(media_path) in vae_Override_map:
                    vae_mmap = vae_Override_map[str(media_path)]
                else:
                    vae_mmap, _ = load_or_build_root_vae_latents(
                        media_path,
                        tr.num_frames,
                        cfg,
                        vae=vae,
                        device=device,
                        require_existing=require_existing_vae_cache,
                    )
                shared_media_cache[media_key] = (
                    st_raw,
                    cmd_raw,
                    st_win_norm,
                    img_snaps,
                    depth_rows,
                    depth_mmap,
                    depth_orig_hw,
                    vae_mmap,
                )

            valid_indices = np.flatnonzero(tr.valid_anchor).astype(np.int32)
            if len(valid_indices) == 0:
                raise ValueError(f"Root {root_path} has zero valid chained-episode anchors")

            redir_idx = build_root_move_redirect_index(
                tr,
                st_raw,
                default_task=cfg.task,
                seed=cfg.seed,
            )

            logger.info(
                "[ChainedCriticDataset] %s (train_v=%s): %d/%d valid anchors (%d ik_redirect move frames across %d units; %d episodes: %s)",
                spec.name,
                spec.train_v,
                len(valid_indices),
                tr.num_frames,
                redir_idx.num_eligible_frames,
                redir_idx.num_calibrated_units,
                len(tr.episodes),
                {
                    cat: sum(1 for e in tr.episodes if e.category == cat)
                    for cat in (
                        "clean_success",
                        "recovery_success",
                        "wrong_subtask_failure",
                        "give_up_failure",
                        "truncated",
                    )
                },
            )
            prepared.append(
                PreparedRootData(
                    name=spec.name,
                    weight=spec.weight,
                    transitions=tr,
                    states_raw=st_raw,
                    commands_raw=cmd_raw,
                    state_windows_norm=st_win_norm,
                    image_snap_indices=img_snaps,
                    depth_win_rows=depth_rows,
                    depth_mmap=depth_mmap,
                    depth_orig_hw=depth_orig_hw,
                    vae_mmap=vae_mmap,
                    valid_indices=valid_indices,
                    train_v=bool(spec.train_v),
                    redirect_index=redir_idx,
                )
            )
        return cls(prepared, cfg, normalization_stats)

    def all_realized_captions(self, *, include_redirect_swaps: bool = True) -> set[str]:
        """All causal captions (with and without location-suffix dropout, plus optional IK-redirect swap targets)."""
        caps: set[str] = set()
        for r in self.roots:
            tr = r.transitions
            tasks = [t if t else self.cfg.task for t in tr.tasks_list] or [self.cfg.task]
            for t_txt in tasks:
                for s_txt in tr.subtasks_list:
                    if not s_txt:
                        continue
                    caps.add(render_critic_caption(t_txt, s_txt, drop_location_suffix=False))
                    caps.add(render_critic_caption(t_txt, s_txt, drop_location_suffix=True))
            if include_redirect_swaps and r.redirect_index is not None:
                caps.update(r.redirect_index.all_swapped_captions())
        return caps

    def _gather_observation_dict(
        self,
        picks: list[tuple[int, int]],
        device: torch.device,
        *,
        training: bool,
        rng: np.random.Generator | None = None,
    ) -> tuple[list[str], dict[str, Tensor]]:
        """Assemble ``(captions, non_text_obs_tensors)`` for arbitrary ``[(root_idx, frame_idx), ...]``."""
        cfg = self.cfg
        b = len(picks)
        st_wins = np.empty((b, len(cfg.obs_offsets_frames), cfg.state_dim), dtype=np.float32)
        lat_h, lat_w = cfg.latent_hw
        t_snap = len(cfg.image_offsets_frames)
        vae_snaps = torch.empty((b, t_snap, 96, lat_h, lat_w), dtype=torch.bfloat16)
        captions: list[str] = []

        ch, cw, _ = cfg.wrist_coarse_hw
        t_dep = len(cfg.wrist_depth_offsets_frames)
        depth_u16_list: list[np.ndarray] = []
        orig_hw: tuple[int, int] | None = None

        for i, (r_idx, f_idx) in enumerate(picks):
            root = self.roots[r_idx]
            tr = root.transitions
            st_wins[i] = root.state_windows_norm[f_idx]
            snap_frames = root.image_snap_indices[f_idx]  # (T_snap,)
            vae_snaps[i] = gather_snapshot_latents(root.vae_mmap, snap_frames, device="cpu")

            t_id = int(tr.task_index[f_idx])
            task_str = tr.tasks_list[t_id] if (0 <= t_id < len(tr.tasks_list) and tr.tasks_list[t_id]) else cfg.task
            sub_str = tr.subtasks_list[int(tr.subtask_index[f_idx])]
            drop_suf = bool(
                training
                and cfg.location_suffix_dropout > 0.0
                and rng is not None
                and rng.random() < cfg.location_suffix_dropout
            )
            captions.append(render_critic_caption(task_str, sub_str, drop_location_suffix=drop_suf))

            if cfg.use_wrist_depth and root.depth_mmap is not None and root.depth_win_rows is not None:
                d_rows = root.depth_win_rows[f_idx]  # (T_depth,)
                depth_u16_list.append(np.asarray(root.depth_mmap[d_rows], dtype=np.uint16).copy())
                if orig_hw is None:
                    orig_hw = root.depth_orig_hw

        state_cond = pack_state_conditioning(
            torch.from_numpy(st_wins).to(device=device),
            fps=cfg.fps,
            obs_offsets_frames=cfg.obs_offsets_frames,
            split_state_tokens=cfg.split_state_tokens,
            split_state_groups=cfg.split_state_groups,
            action_scale=cfg.action_scale,
        )
        video_cond = pack_cached_video_snapshots(
            vae_snaps.to(device=device, non_blocking=True),
            fps=cfg.fps,
            image_offsets_frames=cfg.image_offsets_frames,
        )
        obs_kw: dict[str, Tensor] = {**video_cond, **state_cond}

        if cfg.use_wrist_depth and depth_u16_list:
            raw_depth = torch.from_numpy(np.stack(depth_u16_list, axis=0).astype(np.int32)).to(device=device)
            d_tokens = wrist_depth_pointmap_tokens(
                raw_depth,
                coarse_hw=(ch, cw),
                n_depth_steps=t_dep,
                z_min_m=cfg.wrist_depth_z_min_m,
                z_max_m=cfg.wrist_depth_z_max_m,
                log_scale_m=cfg.wrist_depth_log_scale_m,
                intrinsics=tuple(cfg.wrist_depth_intrinsics),  # type: ignore[arg-type]
                cam_to_tool_r=tuple(tuple(row) for row in cfg.wrist_depth_cam_to_tool_r),  # type: ignore[arg-type]
                cam_to_tool_t=tuple(cfg.wrist_depth_cam_to_tool_t),  # type: ignore[arg-type]
                orig_hw=orig_hw,
            )
            if training and cfg.wrist_depth_dropout > 0.0:
                keep = (torch.rand((b, 1, 1), device=device) >= float(cfg.wrist_depth_dropout)).to(d_tokens.dtype)
                d_tokens = d_tokens * keep
            obs_kw["x_depth_cond"] = d_tokens
            obs_kw["x_depth_cond_ids"] = wrist_depth_ids(self._depth_ids_shim, b, device)  # type: ignore[arg-type]

        return captions, obs_kw

    def build_batch_from_picks(
        self,
        picks: list[tuple[int, int]],
        device: torch.device | str,
        *,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Materialize one critic training/eval batch for ``[(root_idx, frame_idx), ...]``."""
        dev = torch.device(device)
        cfg = self.cfg
        b = len(picks)
        h = cfg.chunk_size
        d_act = cfg.action_dim

        captions_cur, obs_cur = self._gather_observation_dict(picks, dev, training=training, rng=rng)

        cmds_chunk = np.empty((b, h, d_act), dtype=np.float32)
        cur_pos = np.empty((b, d_act), dtype=np.float32)
        valid_steps = np.empty(b, dtype=np.int64)
        chunk_ret = np.empty(b, dtype=np.float32)
        bootstrap = np.empty(b, dtype=np.float32)
        term_val = np.empty(b, dtype=np.float32)
        rtg = np.empty(b, dtype=np.float32)
        annot_mistake = np.zeros(b, dtype=bool)
        annot_qual = np.zeros(b, dtype=bool)
        train_v_mask = np.ones(b, dtype=bool)
        wrong_subtask_mask = np.zeros(b, dtype=bool)
        ep_placed_mask = np.zeros(b, dtype=bool)
        ep_hard_fail_mask = np.zeros(b, dtype=bool)

        interior_batch_slots: list[int] = []
        next_picks: list[tuple[int, int]] = []

        dilated_slots: list[int] = []
        dilated_next_picks: list[tuple[int, int]] = []
        dilated_cmds: list[np.ndarray] = []
        dilated_returns: list[float] = []

        redir_slots: list[int] = []
        redir_recon_cmds: list[np.ndarray] = []
        redir_shift_cmds: list[np.ndarray] = []
        redir_swap_captions: list[str] = []
        redir_wrong_rtg: list[float] = []
        redir_alpha: list[float] = []
        redir_is_near: list[bool] = []

        half_h = h // 2
        interp_t = np.linspace(0.0, float(half_h - 1), h, dtype=np.float32)
        interp_lo = np.floor(interp_t).astype(np.int32)
        interp_hi = np.minimum(interp_lo + 1, half_h - 1)
        interp_w = (interp_t - interp_lo)[:, None]

        for i, (r_idx, f_idx) in enumerate(picks):
            root = self.roots[r_idx]
            tr = root.transitions
            cur_pos[i] = root.states_raw[f_idx, :d_act]
            n_t = int(tr.chunk_valid_steps[f_idx])
            if n_t <= 0:
                ep_rem = int(tr.recording_ep_end[f_idx]) - int(f_idx) + 1
                n_t = max(1, min(h, ep_rem, len(root.commands_raw) - int(f_idx)))
            valid_steps[i] = n_t

            # Gather valid [f_idx, f_idx + n_t) commands and replicate-hold final valid command across k >= n_t.
            raw_slice = root.commands_raw[f_idx : f_idx + n_t]
            if n_t < h:
                pad = np.repeat(raw_slice[-1:], h - n_t, axis=0)
                cmds_chunk[i] = np.concatenate([raw_slice, pad], axis=0)
            else:
                cmds_chunk[i] = raw_slice

            chunk_ret[i] = tr.chunk_return[f_idx]
            bootstrap[i] = tr.bootstrap[f_idx]
            term_val[i] = tr.terminal_value[f_idx]
            rtg[i] = tr.return_to_go[f_idx]
            annot_mistake[i] = bool(tr.annot_mistake[f_idx])
            annot_qual[i] = bool(tr.annot_quality_high[f_idx])
            train_v_mask[i] = bool(root.train_v)
            ep_idx_f = int(tr.episode_id[f_idx])
            if 0 <= ep_idx_f < len(tr.episodes):
                ep_obj = tr.episodes[ep_idx_f]
                wrong_subtask_mask[i] = bool(ep_obj.wrong_subtask)
                ep_placed_mask[i] = bool(ep_obj.placed)
                ep_hard_fail_mask[i] = bool((not ep_obj.placed) and (not ep_obj.wrong_subtask) and (not ep_obj.truncated))

            if tr.bootstrap[f_idx] > 0.0:
                interior_batch_slots.append(i)
                next_picks.append((r_idx, int(tr.next_index[f_idx])))

                # Optional 25% in-state half-speed time-dilation counterfactual on moving chunks:
                if (
                    training
                    and cfg.time_dilation_prob > 0.0
                    and tr.half_speed_valid[f_idx]
                    and rng is not None
                    and rng.random() < cfg.time_dilation_prob
                ):
                    first_half = cmds_chunk[i, :half_h]  # (30, 7)
                    arm_disp = float(np.max(np.abs(first_half[-1, :6] - cur_pos[i, :6])))
                    if arm_disp >= 1.5:  # Only dilate chunks with >= 1.5 deg real motion
                        stretched = (1.0 - interp_w) * first_half[interp_lo] + interp_w * first_half[interp_hi]
                        dilated_slots.append(i)
                        dilated_next_picks.append((r_idx, int(tr.half_next_index[f_idx])))
                        dilated_cmds.append(stretched.astype(np.float32))
                        dilated_returns.append(float(tr.half_chunk_return[f_idx]))

            # Optional in-state 2x2 spatial IK-redirect supervision on calibrated placed `move` frames:
            if (
                training
                and cfg.ik_redirect_prob > 0.0
                and cfg.ik_redirect_loss_weight > 0.0
                and root.redirect_index is not None
                and rng is not None
            ):
                u_slot = int(root.redirect_index.frame_to_unit_slot[f_idx])
                if u_slot >= 0 and rng.random() < cfg.ik_redirect_prob:
                    u_cal = root.redirect_index.units[u_slot]
                    use_near = bool(u_cal.near_candidates) and (
                        (not u_cal.far_candidates) or (rng.random() < float(cfg.ik_redirect_near_prob))
                    )
                    cand_pool = u_cal.near_candidates if use_near else u_cal.far_candidates
                    if cand_pool:
                        cand = cand_pool[int(rng.integers(0, len(cand_pool)))]
                        rec_c, red_c, ok_ik = synthesize_ik_redirect_pair(
                            cmds_chunk[i],
                            cur_pos[i],
                            cand.delta_xy_m,
                            rem_move_frames=int(u_cal.move_hi) - int(f_idx),
                            proposal_cfg=cfg.proposal,
                            fps=cfg.fps,
                        )
                        if ok_ik:
                            full_s = max(float(cfg.ik_redirect_full_penalty_studs), 1.0e-3)
                            alpha_p = min(float(cand.dist_studs) / full_s, 1.0)
                            redir_slots.append(i)
                            redir_recon_cmds.append(rec_c)
                            redir_shift_cmds.append(red_c)
                            redir_swap_captions.append(cand.caption)
                            redir_wrong_rtg.append(float(root.redirect_index.wrong_target_rtg[f_idx]))
                            redir_alpha.append(float(alpha_p))
                            redir_is_near.append(bool(cand.is_near))

        cur_pos_t = torch.from_numpy(cur_pos).to(dev)
        cmds_t = torch.from_numpy(cmds_chunk).to(dev)
        q01_dev = self.action_q01.to(dev)
        q99_dev = self.action_q99.to(dev)
        norm_actions = commands_to_normalized_anchor_chunk(
            cmds_t,
            cur_pos_t,
            q01_dev,
            q99_dev,
            absolute_dims=cfg.delta_absolute_dims,
            clip=cfg.normalization_clip,
        )

        # Gather s_{t+60} ONLY for interior rows (saves trunk compute on terminal rows!).
        captions_next: list[str] = []
        obs_next: dict[str, Tensor] | None = None
        if next_picks:
            captions_next, obs_next = self._gather_observation_dict(next_picks, dev, training=False, rng=None)

        # Gather s_{t+30} and normalized half-speed action chunks for selected time-dilation rows.
        dilated_payload: dict[str, Any] | None = None
        if dilated_slots:
            cap_dil_next, obs_dil_next = self._gather_observation_dict(
                dilated_next_picks, dev, training=False, rng=None
            )
            dil_slots_t = torch.tensor(dilated_slots, dtype=torch.int64, device=dev)
            dil_cmds_t = torch.from_numpy(np.stack(dilated_cmds, axis=0)).to(dev)
            dil_norm_act = commands_to_normalized_anchor_chunk(
                dil_cmds_t,
                cur_pos_t[dil_slots_t],
                q01_dev,
                q99_dev,
                absolute_dims=cfg.delta_absolute_dims,
                clip=cfg.normalization_clip,
            )
            dilated_payload = {
                "batch_slots": dil_slots_t,
                "norm_actions": dil_norm_act,
                "chunk_return": torch.tensor(dilated_returns, dtype=torch.float32, device=dev),
                "bootstrap": float(cfg.discount_per_sec ** (cfg.chunk_size / cfg.fps)),
                "next_captions": cap_dil_next,
                "next_obs": obs_dil_next,
            }

        redirect_payload: dict[str, Any] | None = None
        if redir_slots:
            r_slots_t = torch.tensor(redir_slots, dtype=torch.int64, device=dev)
            rec_cmds_t = torch.from_numpy(np.stack(redir_recon_cmds, axis=0)).to(dev)
            red_cmds_t = torch.from_numpy(np.stack(redir_shift_cmds, axis=0)).to(dev)
            cur_sub = cur_pos_t[r_slots_t]
            rec_norm = commands_to_normalized_anchor_chunk(
                rec_cmds_t,
                cur_sub,
                q01_dev,
                q99_dev,
                absolute_dims=cfg.delta_absolute_dims,
                clip=cfg.normalization_clip,
            )
            red_norm = commands_to_normalized_anchor_chunk(
                red_cmds_t,
                cur_sub,
                q01_dev,
                q99_dev,
                absolute_dims=cfg.delta_absolute_dims,
                clip=cfg.normalization_clip,
            )
            redirect_payload = {
                "batch_slots": r_slots_t,
                "recon_norm_actions": rec_norm,
                "redirect_norm_actions": red_norm,
                "swap_captions": redir_swap_captions,
                "wrong_target_rtg": torch.tensor(redir_wrong_rtg, dtype=torch.float32, device=dev),
                "penalty_alpha": torch.tensor(redir_alpha, dtype=torch.float32, device=dev),
                "is_near": torch.tensor(redir_is_near, dtype=torch.bool, device=dev),
            }

        return {
            "picks": picks,
            "captions": captions_cur,
            "obs": obs_cur,
            "norm_actions": norm_actions,
            "commands_deg": cmds_t,
            "current_pos_deg": cur_pos_t,
            "valid_steps": torch.from_numpy(valid_steps).to(dev),
            "chunk_return": torch.from_numpy(chunk_ret).to(dev),
            "bootstrap": torch.from_numpy(bootstrap).to(dev),
            "terminal_value": torch.from_numpy(term_val).to(dev),
            "return_to_go": torch.from_numpy(rtg).to(dev),
            "annot_mistake": torch.from_numpy(annot_mistake).to(dev),
            "annot_quality_high": torch.from_numpy(annot_qual).to(dev),
            "train_v_mask": torch.from_numpy(train_v_mask).to(dev),
            "wrong_subtask_mask": torch.from_numpy(wrong_subtask_mask).to(dev),
            "ep_placed_mask": torch.from_numpy(ep_placed_mask).to(dev),
            "ep_hard_fail_mask": torch.from_numpy(ep_hard_fail_mask).to(dev),
            "interior_slots": torch.tensor(interior_batch_slots, dtype=torch.int64, device=dev),
            "next_captions": captions_next,
            "next_obs": obs_next,
            "dilated": dilated_payload,
            "ik_redirect": redirect_payload,
        }

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device | str,
        *,
        training: bool = True,
    ) -> dict[str, Any]:
        """Stratified draw across sources proportional to ``source.weight``."""
        if len(self.roots) == 1:
            counts = [batch_size]
        else:
            raw = self.source_probs * batch_size
            counts = np.floor(raw).astype(int).tolist()
            rem = batch_size - sum(counts)
            if rem > 0:
                frac_order = np.argsort(-(raw - np.floor(raw)))
                for k in range(rem):
                    counts[int(frac_order[k % len(counts)])] += 1

        picks: list[tuple[int, int]] = []
        for r_idx, c in enumerate(counts):
            if c <= 0:
                continue
            pool = self.roots[r_idx].valid_indices
            chosen = rng.choice(pool, size=c, replace=(len(pool) < c))
            picks.extend((r_idx, int(f)) for f in chosen.tolist())

        rng.shuffle(picks)
        return self.build_batch_from_picks(picks, device=device, training=training, rng=rng)
