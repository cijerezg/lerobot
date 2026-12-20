"""Deterministic frame-level 3D fingertip motion direction labels (FB, LR, UD) from forward kinematics.

Robot base frame (Arm().gripper.fk, converted to cm):
- X (FB): +1 = forward,  0 = neutral, -1 = backward
- Y (LR): +1 = left,     0 = neutral, -1 = right
- Z (UD): +1 = up,       0 = neutral, -1 = down
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

FPS = 30
AXIS_NAMES: tuple[dict[int, str], dict[int, str], dict[int, str]] = (
    {-1: "backward", 0: "neutral", 1: "forward"},
    {-1: "right", 0: "neutral", 1: "left"},
    {-1: "down", 0: "neutral", 1: "up"},
)


def find_turnarounds(x: np.ndarray, prom: float = 0.8) -> np.ndarray:
    """Monotonic leg turnaround frame indices on a 1D coordinate trace (prominence in cm)."""
    turns = [0]
    d = 0
    min_i = max_i = ext_i = 0
    min_v = max_v = ext_v = float(x[0])

    for i in range(1, len(x)):
        v = float(x[i])
        if d == 0:
            if v < min_v:
                min_v, min_i = v, i
            if v > max_v:
                max_v, max_i = v, i
            if v - min_v >= prom:
                if min_i > 0:
                    turns.append(min_i)
                d, ext_v, ext_i = 1, v, i
            elif max_v - v >= prom:
                if max_i > 0:
                    turns.append(max_i)
                d, ext_v, ext_i = -1, v, i
        elif (v - ext_v) * d > 0:
            ext_v, ext_i = v, i
        elif (ext_v - v) * d >= prom:
            turns.append(ext_i)
            d = -d
            ext_v, ext_i = v, i

    turns.append(len(x) - 1)
    return np.array(sorted(set(turns)), dtype=np.int32)


def debounce_1d(labels: np.ndarray, min_frames: int = 8) -> np.ndarray:
    """Absorb runs shorter than min_frames into neighboring runs."""
    out = labels.copy()
    if min_frames <= 1 or len(out) == 0:
        return out
    while True:
        edges = np.r_[0, np.flatnonzero(np.diff(out) != 0) + 1, len(out)]
        lengths = np.diff(edges)
        short = np.flatnonzero(lengths < min_frames)
        if len(short) == 0:
            break
        k = short[np.argmin(lengths[short])]
        a, b = edges[k], edges[k + 1]
        if a > 0 and b < len(out) and out[a - 1] == out[b]:
            out[a:b] = out[a - 1]
        elif a > 0:
            out[a:b] = out[a - 1]
        elif b < len(out):
            out[a:b] = out[b]
        else:
            break
    return out


def debounce_tuples(signs: np.ndarray, min_frames: int = 8) -> np.ndarray:
    """Absorb joint (FB, LR, UD) 3-tuple slivers shorter than min_frames."""
    codes = (signs[:, 0] + 1) * 9 + (signs[:, 1] + 1) * 3 + (signs[:, 2] + 1)
    codes = debounce_1d(codes, min_frames=min_frames)
    s0 = (codes // 9) - 1
    s1 = ((codes % 9) // 3) - 1
    s2 = (codes % 3) - 1
    return np.stack([s0, s1, s2], axis=1)


def compute_motion_labels(
    pos_cm: np.ndarray,
    *,
    smooth_win: int = 5,
    prom_cm: float = 0.8,
    min_leg_cm: float = 1.8,
    horizon_frames: int = 60,
    half_life_s: float = 0.35,
    eps_abs_cm: float = 0.42,
    min_share: float = 0.30,
    pause_gate_frames: int = 10,
    pause_gate_cm: float = 0.15,
    min_dwell_frames: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (smoothed_pos_cm[N,3], d_eff_cm[N,3], leg_span_cm[N,3], signs[N,3] in {-1,0,1})."""
    pos_cm = np.asarray(pos_cm, dtype=np.float64)
    n = len(pos_cm)
    if n == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return empty, empty, empty, np.zeros((0, 3), dtype=np.int32)
    if n == 1:
        z = np.zeros((1, 3), dtype=np.float64)
        return pos_cm.copy(), z, z, np.zeros((1, 3), dtype=np.int32)

    p = uniform_filter1d(pos_cm, smooth_win, axis=0, mode="nearest")
    gamma = 0.5 ** (1.0 / (FPS * half_life_s))
    weights = gamma ** np.arange(horizon_frames, dtype=np.float64)

    turns = [find_turnarounds(p[:, ax], prom=prom_cm) for ax in range(3)]
    d_eff = np.zeros((n, 3), dtype=np.float64)
    leg_span = np.zeros((n, 3), dtype=np.float64)

    steps = np.diff(p, axis=0)
    for ax in range(3):
        t_ax = turns[ax]
        idx = np.searchsorted(t_ax, np.arange(n), side="right")
        next_idx = np.minimum(idx, len(t_ax) - 1)
        prev_idx = np.maximum(next_idx - 1, 0)
        next_turn, prev_turn = t_ax[next_idx], t_ax[prev_idx]
        leg_span[:, ax] = np.abs(p[next_turn, ax] - p[prev_turn, ax])
        end_f = np.minimum(np.minimum(np.arange(n) + horizon_frames, next_turn), n - 1)
        for t in range(n):
            L = end_f[t] - t
            if L > 0:
                d_eff[t, ax] = float(np.dot(weights[:L], steps[t : t + L, ax]))

    norms = np.linalg.norm(d_eff, axis=1, keepdims=True)
    shares = np.abs(d_eff) / np.maximum(norms, 1e-6)
    active = (np.abs(d_eff) >= eps_abs_cm) & (shares >= min_share) & (leg_span >= min_leg_cm)
    signs = np.where(active, np.sign(d_eff).astype(np.int32), 0)

    if pause_gate_frames > 0 and pause_gate_cm > 0:
        imm_dp = p[np.minimum(np.arange(n) + pause_gate_frames, n - 1)] - p
        signs = np.where((imm_dp * signs) >= pause_gate_cm, signs, 0)

    if min_dwell_frames > 1:
        for ax in range(3):
            signs[:, ax] = debounce_1d(signs[:, ax], min_frames=min_dwell_frames)
        signs = debounce_tuples(signs, min_frames=min_dwell_frames)

    return p, d_eff, leg_span, signs


def motion_phrase(signs_row) -> str:
    """Human-readable motion string, e.g. 'forward + left + up' or 'neutral'."""
    words = [AXIS_NAMES[i][int(signs_row[i])] for i in range(3) if int(signs_row[i]) != 0]
    return " + ".join(words) if words else "neutral"
