"""Calibrated in-state spatial IK-redirect action & caption generator for FlowDPG Critic training.

For real placed ``move`` frames ``s_t`` heading toward true stud box ``b_true``, constructs a calibrated
2x2 action x caption contrast at the exact same physical state ``s_t``:

* ``a_recon``: demo chunk passed through the same 13-knot IK + physical clamping operator with zero offset
  (prevents ``q1_head`` from shortcutting smooth IK vs raw human jitter).
* ``a_redirect(b')``: demo chunk smoothly bent via IK in robot-base XY to land on a physically unoccupied
  (or clean-stackable) board slot ``b'``, with matching rubric-valid caption ``c' = "move <piece> to b'..."``.

Board calibration uses per-unit local ``SO(2)`` consensus across placed neighbors whose physical FK chord
matches ``8.0 mm/stud``, anchored at unit ``u``'s own FK release pose so ``b_true`` has zero translation
error even when the unglued baseplate was bumped earlier in a recording episode or the brick was grasped
off-center.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
import pandas as pd

from lerobot.annotation.corrections.arm import Arm
from lerobot.annotation.rebot.build_counterfactual_roots import (
    BoardOccupancy,
    _box_center,
    _center_dist,
    _deterministic_rng,
    _parse_box,
)
from lerobot.rl.flowdpg.config import ProposalConfig
from lerobot.rl.flowdpg.episodes import (
    RootTransitions,
    _normalize_piece_name,
    render_critic_caption,
    subtask_verb,
)

LEGO_STUD_PITCH_M = 0.0080
_THREAD_LOCAL = threading.local()


def _get_thread_arm() -> Arm:
    arm = getattr(_THREAD_LOCAL, "arm", None)
    if arm is None:
        arm = Arm()
        _THREAD_LOCAL.arm = arm
    return arm


@dataclass(frozen=True)
class RedirectSlotCandidate:
    """One physically valid unoccupied (or clean-stackable) alternative board slot for a placed unit."""

    box: tuple[int, int, int, int]
    move_subtask: str
    caption: str
    dist_studs: float
    delta_xy_m: tuple[float, float]  # World-frame (dx, dy) from p_true to p'
    is_near: bool  # True for 1..3.5 stud local basin misses, False for >= 3.5 stud far swaps


@dataclass(frozen=True)
class CalibratedMoveUnit:
    """Calibrated placed ``move`` segment supporting in-state 2x2 IK-redirect generation."""

    chained_index: int
    recording_episode: int
    piece: str
    task_str: str
    true_move_subtask: str
    true_caption: str
    true_box: tuple[int, int, int, int]
    move_lo: int
    move_hi: int
    release_tip_m: tuple[float, float, float]
    board_theta_rad: float
    near_candidates: tuple[RedirectSlotCandidate, ...]
    far_candidates: tuple[RedirectSlotCandidate, ...]


@dataclass
class RootMoveRedirectIndex:
    """Fast O(1) frame lookup table mapping valid ``move`` frames -> ``CalibratedMoveUnit`` + wrong-target RTG."""

    units: list[CalibratedMoveUnit]
    frame_to_unit_slot: np.ndarray  # (N_frames,) int32, -1 if frame is not an eligible calibrated move anchor
    wrong_target_rtg: np.ndarray  # (N_frames,) float32 discounted return to move_hi terminating in v_wrong
    eligible_frames: np.ndarray  # (M,) int32 sorted valid calibrated move frame indices

    @property
    def num_calibrated_units(self) -> int:
        return len(self.units)

    @property
    def num_eligible_frames(self) -> int:
        return int(len(self.eligible_frames))

    def all_swapped_captions(self) -> set[str]:
        caps: set[str] = set()
        for u in self.units:
            for c in u.near_candidates:
                caps.add(c.caption)
            for c in u.far_candidates:
                caps.add(c.caption)
        return caps


def _stud_xy_m(box: tuple[int, int, int, int]) -> np.ndarray:
    cx, cy = _box_center(box)
    return np.array([cx * LEGO_STUD_PITCH_M, cy * LEGO_STUD_PITCH_M], dtype=np.float64)


def _so2_matrix(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, s], [-s, c]], dtype=np.float64)


def _select_diverse_candidates(
    raw_cands: list[tuple[int, tuple[int, int, int, int], str, str]],
    true_box: tuple[int, int, int, int],
    rot_2d: np.ndarray,
    task_str: str,
    rng: np.random.Generator,
    *,
    lo_studs: float,
    hi_studs: float,
    max_keep: int,
    min_sep_studs: float,
) -> tuple[RedirectSlotCandidate, ...]:
    s_true = _stud_xy_m(true_box)
    filtered: list[tuple[int, tuple[int, int, int, int], str, float]] = []
    for tier, box, move_txt, _ in raw_cands:
        d = _center_dist(box, true_box)
        if lo_studs <= d < hi_studs:
            filtered.append((tier, box, move_txt, d))
    if not filtered:
        return ()

    # Shuffle deterministically within tier (preferring Tier 0 same-orientation open baseplate)
    by_tier: dict[int, list[tuple[int, tuple[int, int, int, int], str, float]]] = {}
    for item in filtered:
        by_tier.setdefault(item[0], []).append(item)
    ordered: list[tuple[int, tuple[int, int, int, int], str, float]] = []
    for tid in sorted(by_tier):
        t_items = by_tier[tid]
        perm = rng.permutation(len(t_items)).tolist()
        ordered.extend(t_items[i] for i in perm)

    chosen: list[tuple[int, tuple[int, int, int, int], str, float]] = []
    for sep in (min_sep_studs, 0.5 * min_sep_studs, 0.0):
        for item in ordered:
            if len(chosen) >= max_keep:
                break
            if any(item[1] == c[1] for c in chosen):
                continue
            if all(_center_dist(item[1], c[1]) >= sep for c in chosen):
                chosen.append(item)
        if len(chosen) >= max_keep:
            break

    out: list[RedirectSlotCandidate] = []
    for _, box, move_txt, d_studs in chosen:
        dxy = (_stud_xy_m(box) - s_true) @ rot_2d
        out.append(
            RedirectSlotCandidate(
                box=box,
                move_subtask=move_txt,
                caption=render_critic_caption(task_str, move_txt, drop_location_suffix=False),
                dist_studs=float(d_studs),
                delta_xy_m=(float(dxy[0]), float(dxy[1])),
                is_near=bool(d_studs < 3.5),
            )
        )
    return tuple(out)


def build_root_move_redirect_index(
    transitions: RootTransitions,
    states_raw: np.ndarray,
    *,
    default_task: str = "build on the green board",
    seed: int = 42,
    max_near_per_unit: int = 6,
    max_far_per_unit: int = 10,
) -> RootMoveRedirectIndex:
    """Build per-unit local ``SO(2)`` board calibrations and pre-select diverse near/far target slots."""
    n_frames = transitions.num_frames
    frame_to_unit = np.full(n_frames, -1, dtype=np.int32)
    wrong_rtg = np.full(n_frames, float(transitions.v_wrong), dtype=np.float32)

    # Never synthesize IK redirects on counterfactual roots whose captions are already swapped
    if any(ep.wrong_subtask for ep in transitions.episodes):
        return RootMoveRedirectIndex(
            units=[],
            frame_to_unit_slot=frame_to_unit,
            wrong_target_rtg=wrong_rtg,
            eligible_frames=np.zeros(0, dtype=np.int32),
        )

    ep_meta_path = transitions.root / "meta" / "episode_metadata.parquet"
    if ep_meta_path.is_file():
        ep_meta = pd.read_parquet(ep_meta_path).sort_values(["episode_index", "from_index"]).reset_index(drop=True)
    else:
        rows = []
        for rec_ep in np.unique(transitions.recording_episode).tolist():
            idxs = np.flatnonzero(transitions.recording_episode == rec_ep)
            if len(idxs) == 0:
                continue
            s_cur = int(transitions.subtask_index[idxs[0]])
            f_start = int(idxs[0])
            for idx in idxs[1:]:
                s_i = int(transitions.subtask_index[idx])
                if s_i != s_cur:
                    rows.append(
                        {
                            "episode_index": int(rec_ep),
                            "from_index": f_start,
                            "to_index": int(idx),
                            "subtask": transitions.subtasks_list[s_cur],
                        }
                    )
                    s_cur = s_i
                    f_start = int(idx)
            rows.append(
                {
                    "episode_index": int(rec_ep),
                    "from_index": f_start,
                    "to_index": int(idxs[-1]) + 1,
                    "subtask": transitions.subtasks_list[s_cur],
                }
            )
        ep_meta = pd.DataFrame(rows)

    arm = _get_thread_arm()
    pos_deg = states_raw[:, :7]
    gamma = float(transitions.gamma_frame)

    by_rec_ep: dict[int, list[Any]] = {}
    for cep in transitions.episodes:
        by_rec_ep.setdefault(int(cep.recording_episode_index), []).append(cep)

    calibrated_units: list[CalibratedMoveUnit] = []

    for rec_ep, ceps in sorted(by_rec_ep.items()):
        ep_segs = ep_meta[ep_meta["episode_index"] == rec_ep]
        board = BoardOccupancy()

        # Pass 1: collect placed units, their final move spans, release FK poses, and pre-placement board snapshot
        placed_records: list[dict[str, Any]] = []
        for cep in ceps:
            ov = ep_segs[(ep_segs["to_index"] > cep.from_index) & (ep_segs["from_index"] < cep.to_index)]
            movs = [
                (int(r["from_index"]), int(r["to_index"]), str(r["subtask"]).strip())
                for _, r in ov.iterrows()
                if subtask_verb(str(r["subtask"])) == "move"
            ]
            rels = [
                (int(r["from_index"]), int(r["to_index"]), str(r["subtask"]).strip())
                for _, r in ov.iterrows()
                if subtask_verb(str(r["subtask"])) == "release"
            ]
            m_span = (movs[-1][0], movs[-1][1]) if movs else None
            m_sub = movs[-1][2] if movs else None
            t_box = _parse_box(cep.target_coords) or (_parse_box(m_sub) if m_sub else None)

            if cep.placed and (not cep.truncated) and m_span is not None and m_sub is not None and t_box is not None:
                rel_frame = rels[-1][0] if rels else (m_span[1] - 1)
                rel_frame = int(np.clip(rel_frame, 0, len(pos_deg) - 1))
                r_tip = arm.gripper.fk(pos_deg[rel_frame])[0]

                # Snapshot board occupancy BEFORE placing this unit
                board_snap = BoardOccupancy()
                board_snap.height[:] = board.height
                board_snap.top_uid[:] = board.top_uid
                board_snap.top_piece = [list(col) for col in board.top_piece]

                t_id = int(transitions.task_index[m_span[0]])
                task_str = (
                    transitions.tasks_list[t_id]
                    if (0 <= t_id < len(transitions.tasks_list) and transitions.tasks_list[t_id])
                    else default_task
                )
                placed_records.append(
                    {
                        "cep": cep,
                        "move_lo": int(m_span[0]),
                        "move_hi": int(m_span[1]),
                        "move_sub": m_sub,
                        "task_str": task_str,
                        "true_box": t_box,
                        "release_tip": r_tip.astype(np.float64),
                        "board_before": board_snap,
                    }
                )

            if cep.placed and t_box is not None:
                board.mark_placed(cep.chained_index, cep.piece, t_box)

        if len(placed_records) < 2:
            continue

        # Pass 2: local SO(2) consensus orientation theta_u per placed unit
        for idx_i, rec_i in enumerate(placed_records):
            si = _stud_xy_m(rec_i["true_box"])
            wi = rec_i["release_tip"][:2]
            angles: list[float] = []
            weights: list[float] = []

            for idx_j, rec_j in enumerate(placed_records):
                if idx_i == idx_j:
                    continue
                sj = _stud_xy_m(rec_j["true_box"])
                wj = rec_j["release_tip"][:2]
                ds = float(np.linalg.norm(sj - si))
                dw = float(np.linalg.norm(wj - wi))
                tol = 0.016 if len(placed_records) == 2 else 0.020
                if ds < 0.016 or abs(dw - ds) > tol:
                    continue
                dx, dy = float(sj[0] - si[0]), float(sj[1] - si[1])
                wx, wy = float(wj[0] - wi[0]), float(wj[1] - wi[1])
                th = math.atan2(dx * wy - dy * wx, dx * wx + dy * wy)
                w = ds / (1.0 + 0.30 * abs(idx_i - idx_j))
                angles.append(th)
                weights.append(w)

            min_needed = 1 if len(placed_records) == 2 else 2
            if len(angles) < min_needed:
                continue

            ang_arr = np.asarray(angles, dtype=np.float64)
            wt_arr = np.asarray(weights, dtype=np.float64)
            th0 = math.atan2(float(np.sum(wt_arr * np.sin(ang_arr))), float(np.sum(wt_arr * np.cos(ang_arr))))
            adiff = np.abs((ang_arr - th0 + math.pi) % (2.0 * math.pi) - math.pi)
            inl = adiff <= math.radians(20.0)
            if int(inl.sum()) < min_needed:
                continue

            th_fin = math.atan2(
                float(np.sum(wt_arr[inl] * np.sin(ang_arr[inl]))),
                float(np.sum(wt_arr[inl] * np.cos(ang_arr[inl]))),
            )
            rot_2d = _so2_matrix(th_fin)
            cep = rec_i["cep"]
            rng_u = _deterministic_rng(seed, "ik_redirect", transitions.root.name, rec_ep, cep.chained_index)

            all_swaps = rec_i["board_before"].enumerate_valid_swaps(
                cep.piece, rec_i["true_box"], min_dist_from_actual=1.0
            )
            near_cands = _select_diverse_candidates(
                all_swaps,
                rec_i["true_box"],
                rot_2d,
                rec_i["task_str"],
                rng_u,
                lo_studs=1.0,
                hi_studs=3.5,
                max_keep=max_near_per_unit,
                min_sep_studs=1.4,
            )
            far_cands = _select_diverse_candidates(
                all_swaps,
                rec_i["true_box"],
                rot_2d,
                rec_i["task_str"],
                rng_u,
                lo_studs=3.5,
                hi_studs=99.0,
                max_keep=max_far_per_unit,
                min_sep_studs=3.0,
            )
            if not near_cands and not far_cands:
                continue

            unit_slot = len(calibrated_units)
            m_lo, m_hi = rec_i["move_lo"], rec_i["move_hi"]
            calibrated_units.append(
                CalibratedMoveUnit(
                    chained_index=int(cep.chained_index),
                    recording_episode=int(rec_ep),
                    piece=_normalize_piece_name(cep.piece),
                    task_str=rec_i["task_str"],
                    true_move_subtask=rec_i["move_sub"],
                    true_caption=render_critic_caption(rec_i["task_str"], rec_i["move_sub"], drop_location_suffix=False),
                    true_box=rec_i["true_box"],
                    move_lo=m_lo,
                    move_hi=m_hi,
                    release_tip_m=(
                        float(rec_i["release_tip"][0]),
                        float(rec_i["release_tip"][1]),
                        float(rec_i["release_tip"][2]),
                    ),
                    board_theta_rad=float(th_fin),
                    near_candidates=near_cands,
                    far_candidates=far_cands,
                )
            )

            # Precompute exact discounted wrong-target return-to-go for every valid frame in [m_lo, m_hi)
            g_wrong = float(transitions.v_wrong)
            for f in range(m_hi - 1, m_lo - 1, -1):
                g_wrong = float(transitions.frame_reward[f]) + gamma * g_wrong
                wrong_rtg[f] = g_wrong
                if transitions.valid_anchor[f]:
                    frame_to_unit[f] = unit_slot

    eligible = np.flatnonzero(frame_to_unit >= 0).astype(np.int32)
    return RootMoveRedirectIndex(
        units=calibrated_units,
        frame_to_unit_slot=frame_to_unit,
        wrong_target_rtg=wrong_rtg,
        eligible_frames=eligible,
    )


def _clamp_trajectory_np(
    cmds_deg: np.ndarray,
    cur_pos_deg: np.ndarray,
    proposal_cfg: ProposalConfig,
    *,
    enforce_step_slew: bool = True,
) -> np.ndarray:
    """NumPy mirror of ``proposal.clamp_physical_trajectory`` for single ``(T, 7)`` trajectory clamping."""
    out = cmds_deg.astype(np.float64, copy=True)
    lim = np.asarray(proposal_cfg.action_clamp_limits_deg, dtype=np.float64)
    lo, hi = lim[:, 0], lim[:, 1]
    out = np.clip(out, lo[None, :], hi[None, :])
    if not enforce_step_slew:
        return out.astype(np.float32)

    slew = np.asarray(proposal_cfg.action_step_limits_deg, dtype=np.float64)
    prev = np.clip(cur_pos_deg.astype(np.float64), lo, hi)
    for k in range(out.shape[0]):
        step = np.clip(out[k] - prev, -slew, slew)
        prev = np.clip(prev + step, lo, hi)
        out[k] = prev
    return out.astype(np.float32)


def synthesize_ik_redirect_pair(
    demo_cmds_deg: np.ndarray,
    cur_pos_deg: np.ndarray,
    delta_xy_m: tuple[float, float] | np.ndarray,
    *,
    rem_move_frames: int,
    proposal_cfg: ProposalConfig,
    fps: float = 30.0,
    num_knots: int = 13,
    ik_iters: int = 8,
    max_lateral_speed_m_s: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Synthesize matched ``(a_recon_deg, a_redirect_deg, ok)`` ``(T, 7)`` physical degree chunks.

    Both ``a_recon`` (zero offset) and ``a_redirect`` (smooth XY offset ``delta_xy_m`` + gentle mid-flight Z arc)
    pass through the exact same sparse-knot damped-least-squares IK + physical joint/slew clamping operator so
    high-frequency human micro-dynamics are preserved and no kinematic smoothness artifact separates them.
    """
    arm = _get_thread_arm()
    t_len = int(demo_cmds_deg.shape[0])
    cmds = demo_cmds_deg.astype(np.float64, copy=False)
    cur = cur_pos_deg.astype(np.float64, copy=False)
    dx, dy = float(delta_xy_m[0]), float(delta_xy_m[1])
    dist_m = math.hypot(dx, dy)

    min_ramp = max(18, int(math.ceil(dist_m / max(max_lateral_speed_m_s / float(fps), 1.0e-4))))
    ramp_len = int(np.clip(max(int(rem_move_frames), min_ramp), min(18, t_len), t_len))

    u_prog = np.minimum(np.arange(1, t_len + 1, dtype=np.float64) / float(max(ramp_len, 1)), 1.0)
    ramp = (3.0 * u_prog * u_prog - 2.0 * u_prog * u_prog * u_prog)  # C1 smoothstep in [0, 1]
    # Gentle mid-transit clearance dome (up to +12 mm at u=0.5, 0 at start & destination) so lateral redirects clear studs
    z_lift = min(0.012, 0.25 * dist_m) * (4.0 * u_prog * (1.0 - u_prog))

    knots = np.unique(np.linspace(0, t_len - 1, min(max(num_knots, 4), t_len)).round().astype(np.int32))
    t_all = np.arange(t_len, dtype=np.float64)
    knots_f = knots.astype(np.float64)

    dq_rec_k = np.zeros((len(knots), 6), dtype=np.float64)
    dq_red_k = np.zeros((len(knots), 6), dtype=np.float64)

    for idx_k, k in enumerate(knots.tolist()):
        tip0, app0, jaw0 = arm.gripper.fk(cmds[k])
        ws_rec = cmds[k, :6] + (dq_rec_k[idx_k - 1] if idx_k > 0 else 0.0)
        q_rec = arm.gripper.ik(ws_rec, tip0, app0, jaw0, iters=ik_iters)
        dq_rec_k[idx_k] = q_rec - cmds[k, :6]

        off_k = np.array([ramp[k] * dx, ramp[k] * dy, z_lift[k]], dtype=np.float64)
        ws_red = cmds[k, :6] + (dq_red_k[idx_k - 1] if idx_k > 0 else 0.0)
        q_red = arm.gripper.ik(ws_red, tip0 + off_k, app0, jaw0, iters=ik_iters)
        dq_red_k[idx_k] = q_red - cmds[k, :6]

    dq_rec = np.stack([np.interp(t_all, knots_f, dq_rec_k[:, j]) for j in range(6)], axis=-1)
    dq_red = np.stack([np.interp(t_all, knots_f, dq_red_k[:, j]) for j in range(6)], axis=-1)

    raw_rec = cmds.copy()
    raw_rec[:, :6] += dq_rec

    raw_red = cmds.copy()
    raw_red[:, :6] += dq_red
    # If the demo opened the gripper for `release` before our redirected transit finishes, keep jaw pinched until arrival
    if int(rem_move_frames) < ramp_len:
        pinch_deg = float(min(cmds[0, 6], cur[6]))
        raw_red[:ramp_len, 6] = np.minimum(raw_red[:ramp_len, 6], pinch_deg)

    # Note: raw human commands occasionally exceed ProposalConfig's proposal step-slew slightly during fast snaps,
    # so only clamp joint range on both (and enforce step slew on the additive redirect delta so both match!).
    lim = np.asarray(proposal_cfg.action_clamp_limits_deg, dtype=np.float64)
    lo, hi = lim[:, 0], lim[:, 1]
    a_recon = np.clip(raw_rec, lo[None, :], hi[None, :]).astype(np.float32)

    # Bound per-step velocity of the additive joint offset dq_red itself so redirects are physically smooth
    max_dq_step = np.array([2.2, 2.2, 2.6, 2.6, 3.2, 4.0], dtype=np.float64)
    dq_smooth = np.zeros_like(dq_red)
    prev_dq = np.zeros(6, dtype=np.float64)
    for k in range(t_len):
        step_dq = np.clip(dq_red[k] - prev_dq, -max_dq_step, max_dq_step)
        prev_dq = prev_dq + step_dq
        dq_smooth[k] = prev_dq
    raw_red_smooth = cmds.copy()
    raw_red_smooth[:, :6] += dq_smooth
    if int(rem_move_frames) < ramp_len:
        pinch_deg = float(min(cmds[0, 6], cur[6]))
        raw_red_smooth[:ramp_len, 6] = np.minimum(raw_red_smooth[:ramp_len, 6], pinch_deg)
    a_redirect = np.clip(raw_red_smooth, lo[None, :], hi[None, :]).astype(np.float32)

    # Verify kinematics actually achieved the intended XY redirect at arrival frame k_check = ramp_len - 1
    k_chk = ramp_len - 1
    tip_rec_end, _, _ = arm.gripper.fk(a_recon[k_chk])
    tip_red_end, _, _ = arm.gripper.fk(a_redirect[k_chk])
    achieved_dxy = tip_red_end[:2] - tip_rec_end[:2]
    target_dxy = np.array([ramp[k_chk] * dx, ramp[k_chk] * dy], dtype=np.float64)
    err_m = float(np.linalg.norm(achieved_dxy - target_dxy))
    tol_m = max(0.010, 0.25 * float(np.linalg.norm(target_dxy)))
    return a_recon, a_redirect, bool(err_m <= tol_m)
