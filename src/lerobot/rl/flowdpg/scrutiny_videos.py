"""Video & deep-diagnostic renderers for FlowDPG Step-1 Critic Validation.

Generates three primary artifacts that make critic behavior immediately legible:
1. ``scene_critic_video.mp4``: Real held-out scene video (``Top | Wrist`` native 640x480 views) with
   projected demonstrated chunk ``a_0`` vs resurfaced critic proposal ``a*``, target 3D landmark,
   live HUD (``V``, causal ``Q_60``, ``A = Q - V``, ``G_t``, ``dQ``, ``dtip``), and a synchronized
   progressing episode value chart.
2. ``counterfactual_coord_swap.mp4``: Side-by-side ``ORIGINAL TARGET`` vs ``SWITCHED TARGET COORDINATE``
   video showing how ``V``, ``Q``, verb-controlled ``Q_move(x_true) - Q_move(x_swap)``, and resurfaced
   action proposals ``a*(c_orig)`` vs ``a*(c_swap)`` evolve continuously across ``move -> adjust ->
   release -> push in`` after switching the target board coordinate.
3. ``diagnostics.png``: Quantitative decomposition of why critic action proposals were suppressed
   (testing ``cos(a_0, grad_a Q)``, ``sg(v_logits)`` HL-Gauss variance clamping vs raw ``q1_head``
   logit sensitivity, legacy ``0.015`` vs calibrated ``1.2e-4`` gate, multi-scale trust-region response,
   stage-verb vs coordinate vs in-state action sensitivity, oracle ``valid_steps < 60`` mask shortcut,
   and per-joint signed gradient bias).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lerobot.annotation.corrections.arm import (
    Arm,
    H as CAM_H,
    W as CAM_W,
    project as project_top,
)
from lerobot.policies.flux3.wrist_depth import DEFAULT_D405_INTRINSICS
from lerobot.rl.inference_video import VideoWriter

JOINT_NAMES_SHORT: tuple[str, ...] = ("sh_pan", "sh_lift", "elbow", "wr_flex", "wr_yaw", "wr_roll", "gripper")
LEGO_STUD_PITCH_M = 0.0080
LEGO_BRICK_HEIGHT_M = 0.0096


def fit_board_box_to_world_fn(
    landmarks: list[Any],
) -> Callable[[tuple[int, int, int, int] | None, int], np.ndarray | None]:
    """Fit a rigid 2D board-stud -> robot-base-XY transform (8.0 mm stud pitch) from placed episode FK poses.

    Allows mapping *any* unoccupied counterfactual coordinate box ``(bx1, by1)-(bx2, by2)`` on the ``16x8``
    baseplate into 3D robot base metres so switched target coordinates can be drawn on wrist & top cameras.
    """
    stud_xy: list[np.ndarray] = []
    world_xy: list[np.ndarray] = []
    z_l1: list[float] = []

    for u in landmarks:
        if u.placed and u.target_box is not None and u.release_tip_m is not None:
            bx1, by1, bx2, by2 = u.target_box
            s_m = np.array([0.5 * (bx1 + bx2), 0.5 * (by1 + by2)], dtype=np.float64) * LEGO_STUD_PITCH_M
            stud_xy.append(s_m)
            world_xy.append(np.asarray(u.release_tip_m[:2], dtype=np.float64))
            layer = 2 if getattr(u, "layer_clause", "") else 1
            z_l1.append(float(u.release_tip_m[2]) - LEGO_BRICK_HEIGHT_M * (layer - 1))

    if len(stud_xy) < 2:
        return lambda box, layer=1: None

    s_mat = np.stack(stud_xy, axis=0)  # (M, 2)
    w_mat = np.stack(world_xy, axis=0)  # (M, 2)
    s_mean = s_mat.mean(axis=0)
    w_mean = w_mat.mean(axis=0)
    s_c = s_mat - s_mean
    w_c = w_mat - w_mean
    if float(np.sum(s_c * s_c)) < 1.0e-8:
        return lambda box, layer=1: None

    # Proper SO(2) 2D rigid Procrustes (enforces det=+1 so 2-brick episodes never reflect across their chord)
    u_svd, _, vt_svd = np.linalg.svd(s_c.T @ w_c)
    if np.linalg.det(u_svd @ vt_svd) < 0.0:
        u_svd = u_svd.copy()
        u_svd[:, -1] *= -1.0
    rot_2d = u_svd @ vt_svd  # maps row s -> s @ rot_2d
    trans_2d = w_mean - s_mean @ rot_2d
    base_z = float(np.median(z_l1)) if z_l1 else 0.025

    def _mapper(box: tuple[int, int, int, int] | None, layer: int = 1) -> np.ndarray | None:
        if box is None:
            return None
        bx1, by1, bx2, by2 = box
        s_pt = np.array([0.5 * (bx1 + bx2), 0.5 * (by1 + by2)], dtype=np.float64) * LEGO_STUD_PITCH_M
        xy = s_pt @ rot_2d + trans_2d
        z = base_z + LEGO_BRICK_HEIGHT_M * max(int(layer) - 1, 0)
        return np.array([float(xy[0]), float(xy[1]), float(z)], dtype=np.float64)

    return _mapper


def _project_wrist_uv(
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    pts_world: np.ndarray,
    intrinsics: tuple[float, float, float, float] = DEFAULT_D405_INTRINSICS,
) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = intrinsics
    local = (pts_world - cam_pos[None, :]) @ cam_mat
    z = local[:, 2]
    valid = z > 0.015
    z_safe = np.where(valid, z, 1.0)
    u = cx + fx * (local[:, 0] / z_safe)
    v = cy + fy * (local[:, 1] / z_safe)
    ok = valid & (u >= -15) & (u < CAM_W + 15) & (v >= -15) & (v < CAM_H + 15)
    return np.stack([u, v], axis=-1), ok


def _project_top_uv(arm: Arm, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uv = np.array([project_top(arm.top, p) for p in pts_world], dtype=np.float64)
    ok = np.isfinite(uv).all(axis=-1) & (uv[:, 0] >= -15) & (uv[:, 0] < CAM_W + 15) & (uv[:, 1] >= -15) & (uv[:, 1] < CAM_H + 15)
    return uv, ok


def _draw_polyline_rgb(
    canvas: np.ndarray,
    uv: np.ndarray,
    ok: np.ndarray,
    color_rgb: tuple[int, int, int],
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    thickness: int = 2,
    dashed: bool = False,
    end_marker: str = "circle",
) -> None:
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return
    pts = np.stack([uv[idx, 0] * scale_x, uv[idx, 1] * scale_y], axis=-1).round().astype(np.int32)
    if len(pts) >= 2:
        if dashed:
            for k in range(0, len(pts) - 1, 2):
                cv2.line(canvas, tuple(pts[k]), tuple(pts[k + 1]), (0, 0, 0), thickness + 1, cv2.LINE_AA)
                cv2.line(canvas, tuple(pts[k]), tuple(pts[k + 1]), color_rgb, thickness, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [pts], False, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.polylines(canvas, [pts], False, color_rgb, thickness, cv2.LINE_AA)
    end_pt = (int(pts[-1, 0]), int(pts[-1, 1]))
    if end_marker == "circle":
        cv2.circle(canvas, end_pt, 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, end_pt, 3, color_rgb, -1, cv2.LINE_AA)
    elif end_marker == "diamond":
        r = 5
        d_pts = np.array(
            [[end_pt[0], end_pt[1] - r], [end_pt[0] + r, end_pt[1]], [end_pt[0], end_pt[1] + r], [end_pt[0] - r, end_pt[1]]],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, d_pts, color_rgb, cv2.LINE_AA)
        cv2.polylines(canvas, [d_pts], True, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_landmark_rgb(
    canvas: np.ndarray,
    uv_1: np.ndarray,
    ok_1: bool,
    color_rgb: tuple[int, int, int],
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    kind: str = "crosshair",
    label: str = "",
) -> None:
    if not ok_1:
        return
    x = int(round(float(uv_1[0]) * scale_x))
    y = int(round(float(uv_1[1]) * scale_y))
    h, w = canvas.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return
    if kind == "crosshair":
        cv2.circle(canvas, (x, y), 8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 8, color_rgb, 2, cv2.LINE_AA)
        cv2.line(canvas, (x - 11, y), (x + 11, y), color_rgb, 1, cv2.LINE_AA)
        cv2.line(canvas, (x, y - 11), (x, y + 11), color_rgb, 1, cv2.LINE_AA)
    else:
        r = 8
        pts = np.array([[x, y - r], [x + r, y], [x, y + r], [x - r, y]], dtype=np.int32)
        cv2.polylines(canvas, [pts], True, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, color_rgb, 2, cv2.LINE_AA)
    if label:
        cv2.putText(canvas, label, (x + 10, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (x + 10, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color_rgb, 1, cv2.LINE_AA)


def _put_text_rgb(
    img: np.ndarray,
    text: str,
    xy: tuple[int, int],
    color_rgb: tuple[int, int, int],
    *,
    scale: float = 0.50,
    thickness: int = 1,
) -> None:
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color_rgb, thickness, cv2.LINE_AA)


def _fig_to_rgb_and_x_mapper(
    fig: plt.Figure,
    ax: plt.Axes,
    time_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Rasterize a Matplotlib figure to RGB uint8 and map each ``time_s[j]`` to exact canvas pixel ``x``."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = rgba[:, :, :3].copy()
    h_px = rgb.shape[0]
    pts_data = np.column_stack([time_s, np.zeros_like(time_s)])
    pts_disp = ax.transData.transform(pts_data)
    xs_px = np.clip(np.round(pts_disp[:, 0]).astype(np.int32), 0, rgb.shape[1] - 1)
    bbox = ax.get_window_extent()
    y_top = int(np.clip(round(h_px - bbox.y1), 0, h_px - 1))
    y_bot = int(np.clip(round(h_px - bbox.y0), 0, h_px - 1))
    return rgb, xs_px, (y_top, y_bot)


def _data_y_to_canvas_px(fig_h: int, ax: plt.Axes, values: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    out = np.full(len(values), -1, dtype=np.int32)
    fin = np.isfinite(values)
    if not np.any(fin):
        return out
    pts = np.column_stack([time_s[fin], values[fin]])
    disp = ax.transData.transform(pts)
    out[fin] = np.clip(np.round(fig_h - disp[:, 1]).astype(np.int32), 0, fig_h - 1)
    return out


# ── Video 1: Basic Scene + Critic Value & Resurfaced Action Video ─────────────


def render_scene_critic_video(
    stream: dict[str, Any],
    rgb_by_frame: dict[int, dict[str, np.ndarray]],
    landmarks: list[Any],
    arm: Arm,
    out_mp4: Path,
    *,
    video_fps: int = 10,
    v_wrong: float = -1.50,
    value_min: float = -2.05,
) -> bool:
    """Write ``scene_critic_video.mp4`` (1280x800 H.264): Top | Wrist scene + live V/Q/A/G_t HUD & chart."""
    frames = stream["frames"]
    n_steps = len(frames)
    if n_steps == 0:
        return False

    width = 1280
    hud_h = 88
    cam_h = 480
    chart_h = 232  # 88 + 480 + 232 = 800
    total_h = hud_h + cam_h + chart_h
    dpi = 100

    t_s = stream["time_s"]
    rtg = stream["rtg_orig"]
    v_arr = stream["v_orig"]
    q_arr = stream["q_orig"]
    q_or = stream["q_oracle"]
    adv_arr = stream["adv_orig"]

    def _build_scene_chart(alpha_main: float, lw_scale: float) -> tuple[np.ndarray, np.ndarray, tuple[int, int], dict[str, np.ndarray]]:
        fig = plt.figure(figsize=(width / dpi, chart_h / dpi), dpi=dpi, facecolor="#0f172a")
        ax = fig.add_axes([0.055, 0.20, 0.925, 0.67], facecolor="#111827")
        for idx_u, u in enumerate(landmarks):
            u0, u1 = u.from_index / 30.0, u.to_index / 30.0
            if idx_u % 2 == 0:
                ax.axvspan(u0, u1, color="#1e293b", alpha=0.55)
            ax.text(
                0.5 * (u0 + u1),
                0.04,
                f"u{u.chained_index}: {u.piece}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#cbd5e1",
            )

        ax.axhline(0.0, color="#64748b", lw=0.8)
        ax.axhline(float(v_wrong), color="#ef4444", lw=0.8, ls=":", alpha=0.55)
        ax.plot(t_s, rtg, "--", lw=1.5 * lw_scale, color="#f8fafc", alpha=0.85 * alpha_main, label="Empirical $G_t$")
        ax.plot(t_s, v_arr, "-", lw=1.6 * lw_scale, color="#38bdf8", alpha=0.95 * alpha_main, label="$V_\\psi(s_t)$")
        ax.plot(t_s, q_arr, "-", lw=2.2 * lw_scale, color="#22c55e", alpha=alpha_main, label="Causal $Q_{60}(s_t, a_t)$")
        ax.plot(t_s, q_or, ":", lw=1.1 * lw_scale, color="#ef4444", alpha=0.70 * alpha_main, label="Oracle-mask $Q_{n_t}$")
        ax.plot(t_s, adv_arr, "-", lw=1.2 * lw_scale, color="#eab308", alpha=0.85 * alpha_main, label="Adv $A_t = Q_{60} - V$")

        ax.set_xlim(float(t_s[0]), max(float(t_s[-1]), float(t_s[0]) + 1.0))
        y_lo = min(float(value_min) - 0.03, -1.06)
        ax.set_ylim(y_lo, 0.16)
        ax.set_xlabel("Episode time (s)", color="#cbd5e1", fontsize=8.5, labelpad=2)
        ax.set_ylabel("Value", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#94a3b8", labelsize=7.8)
        for sp_side in ax.spines.values():
            sp_side.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.35, lw=0.6)
        ax.legend(
            loc="lower left",
            ncol=5,
            fontsize=7.6,
            facecolor="#0f172a",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
        )
        rgb_img, xs, y_bounds = _fig_to_rgb_and_x_mapper(fig, ax, t_s)
        y_dots = {
            "q": _data_y_to_canvas_px(chart_h, ax, q_arr, t_s),
            "v": _data_y_to_canvas_px(chart_h, ax, v_arr, t_s),
            "g": _data_y_to_canvas_px(chart_h, ax, rtg, t_s),
        }
        plt.close(fig)
        return rgb_img, xs, y_bounds, y_dots

    chart_bg, xs_px, (cy0, cy1), _ = _build_scene_chart(alpha_main=0.26, lw_scale=0.85)
    chart_fg, _, _, y_dots = _build_scene_chart(alpha_main=1.00, lw_scale=1.05)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = VideoWriter(out_mp4, max(int(video_fps), 1), width, total_h)
    try:
        for j, f_idx in enumerate(frames.tolist()):
            views = rgb_by_frame.get(int(f_idx), {})
            top_img = views.get("top", np.full((CAM_H, CAM_W, 3), 220, dtype=np.uint8)).copy()
            wrist_img = views.get("wrist", np.full((CAM_H, CAM_W, 3), 220, dtype=np.uint8)).copy()

            q_deg = stream["cur_pos_deg"][j]
            tips_i = stream["tips_init_m"][j]
            tips_p = stream["tips_prop_orig_m"][j]
            p_true = stream["target_true_m"][j]

            w_pos, w_mat = arm.gripper.wrist(q_deg)
            if p_true is not None:
                uv_wt, ok_wt = _project_wrist_uv(w_pos, w_mat, p_true[None, :])
                _draw_landmark_rgb(wrist_img, uv_wt[0], bool(ok_wt[0]), (34, 197, 94), kind="crosshair", label="target")
                uv_tt, ok_tt = _project_top_uv(arm, p_true[None, :])
                _draw_landmark_rgb(top_img, uv_tt[0], bool(ok_tt[0]), (34, 197, 94), kind="crosshair", label="target")

            uv_wi, ok_wi = _project_wrist_uv(w_pos, w_mat, tips_i)
            uv_wp, ok_wp = _project_wrist_uv(w_pos, w_mat, tips_p)
            _draw_polyline_rgb(wrist_img, uv_wi, ok_wi, (56, 189, 248), thickness=2, end_marker="circle")
            _draw_polyline_rgb(wrist_img, uv_wp, ok_wp, (249, 115, 22), thickness=3, end_marker="diamond")

            uv_ti, ok_ti = _project_top_uv(arm, tips_i)
            uv_tp, ok_tp = _project_top_uv(arm, tips_p)
            _draw_polyline_rgb(top_img, uv_ti, ok_ti, (56, 189, 248), thickness=2, end_marker="circle")
            _draw_polyline_rgb(top_img, uv_tp, ok_tp, (249, 115, 22), thickness=3, end_marker="diamond")

            _put_text_rgb(top_img, "TOP CAMERA  (cyan=demo a_0, orange=critic a*)", (10, 22), (241, 245, 249), scale=0.48)
            _put_text_rgb(wrist_img, "WRIST D405 CAMERA  (metric projection)", (10, 22), (241, 245, 249), scale=0.48)

            hud = np.full((hud_h, width, 3), (15, 23, 42), dtype=np.uint8)
            u_lbl = stream["unit_labels"][j]
            sub_txt = stream["subtasks_orig"][j]
            _put_text_rgb(
                hud,
                f"t = {float(t_s[j]):5.1f} s (f{int(f_idx):04d})   [{u_lbl}]   step: {sub_txt}",
                (14, 28),
                (125, 211, 252),
                scale=0.56,
            )

            qv = float(q_arr[j])
            vv = float(v_arr[j])
            av_v = float(adv_arr[j])
            gv = float(rtg[j])
            dq_v = float(stream["delta_q_orig"][j])
            sh_mm = float(stream["tip_shift_orig_mm"][j])
            g_str = f"{gv:+.3f}" if np.isfinite(gv) else "  n/a "
            q_str = f"{qv:+.3f}" if np.isfinite(qv) else "  n/a "
            v_str = f"{vv:+.3f}" if np.isfinite(vv) else "  n/a "
            a_str = f"{av_v:+.3f}" if np.isfinite(av_v) else "  n/a "

            _put_text_rgb(hud, f"G_t: {g_str}", (14, 66), (248, 250, 252), scale=0.54)
            _put_text_rgb(hud, f"V(s): {v_str}", (175, 66), (56, 189, 248), scale=0.54)
            _put_text_rgb(hud, f"Q_60(s,a): {q_str}", (345, 66), (34, 197, 94), scale=0.56)
            _put_text_rgb(hud, f"Adv (Q-V): {a_str}", (565, 66), (250, 204, 21), scale=0.54)
            _put_text_rgb(
                hud,
                f"Critic Proposal a*: dQ={dq_v:+.4f}   max tip shift={sh_mm:4.1f} mm",
                (785, 66),
                (251, 146, 60),
                scale=0.52,
            )

            px = int(xs_px[j])
            chart = chart_bg.copy()
            chart[:, : px + 1] = chart_fg[:, : px + 1]
            cv2.line(chart, (px, cy0), (px, cy1), (255, 255, 255), 1, cv2.LINE_AA)
            for key_d, col_d in (("g", (248, 250, 252)), ("v", (56, 189, 248)), ("q", (34, 197, 94))):
                py = int(y_dots[key_d][j])
                if py >= 0:
                    cv2.circle(chart, (px, py), 4, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(chart, (px, py), 3, col_d, -1, cv2.LINE_AA)

            cams_row = np.concatenate([top_img, wrist_img], axis=1)
            composed = np.concatenate([hud, cams_row, chart], axis=0)
            writer.write(composed)
    finally:
        writer.close()
    return True


# ── Video 2: Side-by-Side Original vs Switched Target-Coordinate Video ────────


def render_counterfactual_coord_video(
    stream: dict[str, Any],
    rgb_by_frame: dict[int, dict[str, np.ndarray]],
    landmarks: list[Any],
    arm: Arm,
    out_mp4: Path,
    *,
    video_fps: int = 10,
    v_wrong: float = -1.50,
    value_min: float = -2.05,
) -> bool:
    """Write ``counterfactual_coord_swap.mp4`` (1440x780 H.264): Original vs Switched Target Coordinate over time."""
    frames = stream["frames"]
    n_steps = len(frames)
    if n_steps == 0:
        return False

    width = 1440
    half_w = width // 2  # 720
    tile_w = half_w // 2  # 360
    tile_h = 270
    hud_h = 96
    chart_h = 414  # 96 + 270 + 414 = 780
    total_h = hud_h + tile_h + chart_h
    dpi = 100
    sx = tile_w / float(CAM_W)
    sy = tile_h / float(CAM_H)

    t_s = stream["time_s"]
    rtg_orig = stream["rtg_orig"]
    rtg_cf = stream["rtg_coord_cf"]
    q_orig = stream["q_orig"]
    q_pin = stream["q_coord_pinned_orig"]
    q_swap = stream["q_coord_cf"]
    v_orig = stream["v_orig"]
    v_swap = stream["v_coord_cf"]

    dq_coord = q_pin - q_swap  # exact verb-controlled coordinate sensitivity
    dq_oper = q_orig - q_swap  # operational original vs switched-target gap
    steer_mm = stream["swap_vs_orig_tip_mm"]
    switch_times = [u.move_span[0] / 30.0 for u in landmarks if u.placed and u.move_span is not None and u.cf_coord_move]

    def _build_cf_chart(alpha_main: float, lw_scale: float) -> tuple[np.ndarray, np.ndarray, tuple[int, int], dict[str, np.ndarray]]:
        fig = plt.figure(figsize=(width / dpi, chart_h / dpi), dpi=dpi, facecolor="#0f172a")
        ax1 = fig.add_axes([0.052, 0.54, 0.895, 0.39], facecolor="#111827")
        ax2 = fig.add_axes([0.052, 0.11, 0.895, 0.34], facecolor="#111827")
        ax2_r = ax2.twinx()

        for idx_u, u in enumerate(landmarks):
            u0, u1 = u.from_index / 30.0, u.to_index / 30.0
            if idx_u % 2 == 0:
                ax1.axvspan(u0, u1, color="#1e293b", alpha=0.50)
                ax2.axvspan(u0, u1, color="#1e293b", alpha=0.50)
            ax1.text(0.5 * (u0 + u1), 0.04, f"u{u.chained_index}: {u.piece}", ha="center", va="bottom", fontsize=7.6, color="#cbd5e1")

        for k_sw, sw_t in enumerate(switch_times):
            lbl = "Target coord switch" if k_sw == 0 else None
            ax1.axvline(sw_t, color="#facc15", ls="--", lw=1.1, alpha=0.80, label=lbl)
            ax2.axvline(sw_t, color="#facc15", ls="--", lw=1.1, alpha=0.80)

        ax1.axhline(0.0, color="#64748b", lw=0.7)
        ax1.axhline(float(v_wrong), color="#f43f5e", lw=0.8, ls=":", alpha=0.6)
        ax1.plot(t_s, rtg_orig, "--", lw=1.3 * lw_scale, color="#f8fafc", alpha=0.75 * alpha_main, label="$G_t$ (orig $\\to 0$)")
        ax1.plot(t_s, rtg_cf, "--", lw=1.3 * lw_scale, color="#fb7185", alpha=0.70 * alpha_main, label=f"$G_t$ (switched $\\to {v_wrong:.2f}$)")
        ax1.plot(t_s, q_orig, "-", lw=2.0 * lw_scale, color="#22c55e", alpha=alpha_main, label="$Q$ (original prompt)")
        ax1.plot(t_s, q_pin, "-", lw=1.6 * lw_scale, color="#2dd4bf", alpha=0.90 * alpha_main, label="$Q$ (orig `move` coord pinned)")
        ax1.plot(t_s, q_swap, "-", lw=2.2 * lw_scale, color="#e879f9", alpha=alpha_main, label="$Q$ (switched target coord)")
        ax1.set_xlim(float(t_s[0]), max(float(t_s[-1]), float(t_s[0]) + 1.0))
        y_lo = min(float(value_min) - 0.03, -1.06)
        ax1.set_ylim(y_lo, 0.16)
        ax1.set_ylabel("Value $Q$", color="#cbd5e1", fontsize=8.3)
        ax1.tick_params(colors="#94a3b8", labelsize=7.5, labelbottom=False)
        ax1.grid(True, color="#334155", alpha=0.35, lw=0.6)
        ax1.legend(loc="lower left", ncol=6, fontsize=7.3, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

        ax2.axhline(0.0, color="#64748b", lw=0.8)
        ax2.plot(
            t_s,
            dq_coord,
            "-",
            lw=2.1 * lw_scale,
            color="#e879f9",
            alpha=alpha_main,
            label="Pure Coord Gap $Q(\\mathrm{move}\\;x_{\\mathrm{true}}) - Q(\\mathrm{move}\\;x_{\\mathrm{swap}})$",
        )
        ax2.plot(
            t_s,
            dq_oper,
            "-",
            lw=1.4 * lw_scale,
            color="#22c55e",
            alpha=0.85 * alpha_main,
            label="Operational Gap $Q_{\\mathrm{orig}} - Q_{\\mathrm{swap}}$ (incl. stage verb)",
        )
        dq_vals = np.concatenate([dq_coord[np.isfinite(dq_coord)], dq_oper[np.isfinite(dq_oper)]])
        dq_lim = max(0.25, float(np.max(np.abs(dq_vals))) * 1.18) if len(dq_vals) else 0.30
        ax2.set_xlim(float(t_s[0]), max(float(t_s[-1]), float(t_s[0]) + 1.0))
        ax2.set_ylim(-0.55 * dq_lim, dq_lim)
        ax2.set_xlabel("Episode time (s) — yellow dashed lines mark target-coordinate switch onset", color="#cbd5e1", fontsize=8.2, labelpad=2)
        ax2.set_ylabel("$\\Delta Q$ (orig - swap)", color="#e879f9", fontsize=8.2)
        ax2.tick_params(colors="#94a3b8", labelsize=7.5)
        ax2.grid(True, color="#334155", alpha=0.35, lw=0.6)

        max_st = max(25.0, float(np.nanmax(steer_mm)) * 1.18) if np.any(np.isfinite(steer_mm)) else 40.0
        ax2_r.plot(
            t_s,
            steer_mm,
            "-",
            lw=1.6 * lw_scale,
            color="#fb923c",
            alpha=0.90 * alpha_main,
            label="$\\|a^*(c_{\\mathrm{swap}}) - a^*(c_{\\mathrm{orig}})\\|$ (mm)",
        )
        ax2_r.set_ylim(0.0, max_st)
        ax2_r.set_ylabel("Steer diff (mm)", color="#fb923c", fontsize=8.0)
        ax2_r.tick_params(colors="#fb923c", labelsize=7.4)

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=7.3, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

        for a_cur in (ax1, ax2, ax2_r):
            for sp_side in a_cur.spines.values():
                sp_side.set_color("#334155")

        rgb_img, xs, (y1_top, _) = _fig_to_rgb_and_x_mapper(fig, ax1, t_s)
        _, _, (_, y2_bot) = _fig_to_rgb_and_x_mapper(fig, ax2, t_s)
        dots = {
            "q_orig": _data_y_to_canvas_px(chart_h, ax1, q_orig, t_s),
            "q_swap": _data_y_to_canvas_px(chart_h, ax1, q_swap, t_s),
            "dq_coord": _data_y_to_canvas_px(chart_h, ax2, dq_coord, t_s),
        }
        plt.close(fig)
        return rgb_img, xs, (y1_top, y2_bot), dots

    chart_bg, xs_px, (cy0, cy1), _ = _build_cf_chart(alpha_main=0.25, lw_scale=0.85)
    chart_fg, _, _, y_dots = _build_cf_chart(alpha_main=1.00, lw_scale=1.05)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = VideoWriter(out_mp4, max(int(video_fps), 1), width, total_h)
    try:
        for j, f_idx in enumerate(frames.tolist()):
            views = rgb_by_frame.get(int(f_idx), {})
            raw_top = views.get("top", np.full((CAM_H, CAM_W, 3), 220, dtype=np.uint8))
            raw_wrist = views.get("wrist", np.full((CAM_H, CAM_W, 3), 220, dtype=np.uint8))

            orig_top = cv2.resize(raw_top, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            orig_wrist = cv2.resize(raw_wrist, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            swap_top = orig_top.copy()
            swap_wrist = orig_wrist.copy()

            q_deg = stream["cur_pos_deg"][j]
            tips_i = stream["tips_init_m"][j]
            tips_po = stream["tips_prop_orig_m"][j]
            tips_ps = stream["tips_prop_swap_m"][j]
            p_true = stream["target_true_m"][j]
            p_swap = stream["target_swap_m"][j]
            switched = bool(stream["is_coord_switched"][j])

            w_pos, w_mat = arm.gripper.wrist(q_deg)
            uv_wi, ok_wi = _project_wrist_uv(w_pos, w_mat, tips_i)
            uv_wpo, ok_wpo = _project_wrist_uv(w_pos, w_mat, tips_po)
            uv_wps, ok_wps = _project_wrist_uv(w_pos, w_mat, tips_ps)

            uv_ti, ok_ti = _project_top_uv(arm, tips_i)
            uv_tpo, ok_tpo = _project_top_uv(arm, tips_po)
            uv_tps, ok_tps = _project_top_uv(arm, tips_ps)

            # Left tiles: Original target & proposal
            if p_true is not None:
                u1, o1 = _project_wrist_uv(w_pos, w_mat, p_true[None, :])
                _draw_landmark_rgb(orig_wrist, u1[0], bool(o1[0]), (34, 197, 94), scale_x=sx, scale_y=sy, kind="crosshair", label="orig")
                u2, o2 = _project_top_uv(arm, p_true[None, :])
                _draw_landmark_rgb(orig_top, u2[0], bool(o2[0]), (34, 197, 94), scale_x=sx, scale_y=sy, kind="crosshair", label="orig")

            _draw_polyline_rgb(orig_wrist, uv_wi, ok_wi, (56, 189, 248), scale_x=sx, scale_y=sy, thickness=2)
            _draw_polyline_rgb(orig_wrist, uv_wpo, ok_wpo, (249, 115, 22), scale_x=sx, scale_y=sy, thickness=2, end_marker="diamond")
            _draw_polyline_rgb(orig_top, uv_ti, ok_ti, (56, 189, 248), scale_x=sx, scale_y=sy, thickness=2)
            _draw_polyline_rgb(orig_top, uv_tpo, ok_tpo, (249, 115, 22), scale_x=sx, scale_y=sy, thickness=2, end_marker="diamond")
            _put_text_rgb(orig_top, "ORIG TOP", (8, 18), (134, 239, 172), scale=0.44)
            _put_text_rgb(orig_wrist, "ORIG WRIST (orange = a*_orig)", (8, 18), (134, 239, 172), scale=0.44)

            # Right tiles: Switched target coordinate & counterfactual proposal
            if p_true is not None:
                u1, o1 = _project_wrist_uv(w_pos, w_mat, p_true[None, :])
                _draw_landmark_rgb(swap_wrist, u1[0], bool(o1[0]), (34, 197, 94), scale_x=sx, scale_y=sy, kind="crosshair")
                u2, o2 = _project_top_uv(arm, p_true[None, :])
                _draw_landmark_rgb(swap_top, u2[0], bool(o2[0]), (34, 197, 94), scale_x=sx, scale_y=sy, kind="crosshair")
            if switched and p_swap is not None:
                s1, so1 = _project_wrist_uv(w_pos, w_mat, p_swap[None, :])
                _draw_landmark_rgb(swap_wrist, s1[0], bool(so1[0]), (232, 121, 249), scale_x=sx, scale_y=sy, kind="diamond", label="switched")
                s2, so2 = _project_top_uv(arm, p_swap[None, :])
                _draw_landmark_rgb(swap_top, s2[0], bool(so2[0]), (232, 121, 249), scale_x=sx, scale_y=sy, kind="diamond", label="switched")

            _draw_polyline_rgb(swap_wrist, uv_wi, ok_wi, (56, 189, 248), scale_x=sx, scale_y=sy, thickness=2)
            _draw_polyline_rgb(swap_wrist, uv_wpo, ok_wpo, (249, 115, 22), scale_x=sx, scale_y=sy, thickness=1, dashed=True, end_marker="none")
            _draw_polyline_rgb(swap_wrist, uv_wps, ok_wps, (232, 121, 249), scale_x=sx, scale_y=sy, thickness=3, end_marker="diamond")

            _draw_polyline_rgb(swap_top, uv_ti, ok_ti, (56, 189, 248), scale_x=sx, scale_y=sy, thickness=2)
            _draw_polyline_rgb(swap_top, uv_tpo, ok_tpo, (249, 115, 22), scale_x=sx, scale_y=sy, thickness=1, dashed=True, end_marker="none")
            _draw_polyline_rgb(swap_top, uv_tps, ok_tps, (232, 121, 249), scale_x=sx, scale_y=sy, thickness=3, end_marker="diamond")
            _put_text_rgb(swap_top, "COUNTERFACTUAL TOP", (8, 18), (240, 171, 252), scale=0.44)
            _put_text_rgb(swap_wrist, "CF WRIST (magenta = a*_swap)", (8, 18), (240, 171, 252), scale=0.44)

            # Top split HUD banner
            hud = np.full((hud_h, width, 3), (15, 23, 42), dtype=np.uint8)
            hud[:, half_w - 2 : half_w + 2] = (71, 85, 105)
            cv2.rectangle(hud, (2, 2), (half_w - 4, hud_h - 3), (22, 163, 74), 1)
            right_border = (217, 70, 239) if switched else (71, 85, 105)
            cv2.rectangle(hud, (half_w + 3, 2), (width - 3, hud_h - 3), right_border, 2 if switched else 1)

            u_lbl = stream["unit_labels"][j]
            sub_o = stream["subtasks_orig"][j]
            sub_cf = stream["subtasks_coord_cf"][j]

            _put_text_rgb(hud, f"ORIGINAL [{u_lbl}]  t={float(t_s[j]):5.1f}s", (12, 24), (74, 222, 128), scale=0.50)
            _put_text_rgb(hud, sub_o[:68], (12, 50), (241, 245, 249), scale=0.46)
            qo_s = f"{float(q_orig[j]):+.3f}" if np.isfinite(q_orig[j]) else " n/a "
            qp_s = f"{float(q_pin[j]):+.3f}" if np.isfinite(q_pin[j]) else " n/a "
            vo_s = f"{float(v_orig[j]):+.3f}" if np.isfinite(v_orig[j]) else " n/a "
            _put_text_rgb(
                hud,
                f"V={vo_s}   Q_orig={qo_s}   Q(move x_true)={qp_s}",
                (12, 80),
                (167, 243, 208),
                scale=0.47,
            )

            badge = "SWITCHED TARGET COORDINATE (ACTIVE)" if switched else "PRE-SWITCH (shared pickup phase)"
            badge_col = (240, 171, 252) if switched else (148, 163, 184)
            _put_text_rgb(hud, badge, (half_w + 12, 24), badge_col, scale=0.50)
            _put_text_rgb(hud, sub_cf[:68], (half_w + 12, 50), (250, 232, 255) if switched else (203, 213, 225), scale=0.46)
            qs_s = f"{float(q_swap[j]):+.3f}" if np.isfinite(q_swap[j]) else " n/a "
            vs_s = f"{float(v_swap[j]):+.3f}" if np.isfinite(v_swap[j]) else " n/a "
            dqc_v = float(dq_coord[j])
            dqc_s = f"{dqc_v:+.3f}" if np.isfinite(dqc_v) else " n/a "
            st_v = float(steer_mm[j])
            _put_text_rgb(
                hud,
                f"V_cf={vs_s}   Q_cf={qs_s}   dQ_coord={dqc_s}   steer={st_v:4.1f}mm",
                (half_w + 12, 80),
                (245, 208, 254) if switched else (148, 163, 184),
                scale=0.47,
            )

            cams_row = np.concatenate([orig_top, orig_wrist, swap_top, swap_wrist], axis=1)
            cams_row[:, half_w - 2 : half_w + 2] = right_border

            px = int(xs_px[j])
            chart = chart_bg.copy()
            chart[:, : px + 1] = chart_fg[:, : px + 1]
            cv2.line(chart, (px, cy0), (px, cy1), (255, 255, 255), 1, cv2.LINE_AA)
            for key_d, col_d in (("q_orig", (34, 197, 94)), ("q_swap", (232, 121, 249)), ("dq_coord", (232, 121, 249))):
                py = int(y_dots[key_d][j])
                if py >= 0:
                    cv2.circle(chart, (px, py), 4, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(chart, (px, py), 3, col_d, -1, cv2.LINE_AA)

            composed = np.concatenate([hud, cams_row, chart], axis=0)
            writer.write(composed)
    finally:
        writer.close()
    return True


# ── Deep-Dive Suppression & Sensitivity Figure (`diagnostics.png`) ────────────


def render_diagnostics_figure(
    diag: dict[str, Any],
    timeline_metrics: dict[str, Any],
    out_png: Path,
) -> None:
    """Write ``diagnostics.png``: 5-panel explanation of proposal suppression & critic sensitivity."""
    fig = plt.figure(figsize=(18.5, 10.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05])

    # Panel 1: Hypothesis Test cos(a_0, grad_a Q) (Rules out a = grad_a Q)
    ax1 = fig.add_subplot(gs[0, 0])
    cos_norm = np.asarray(diag["cos_a0_grad_norm_list"], dtype=np.float32)
    cos_phys = np.asarray(diag["cos_anchor_delta_list"], dtype=np.float32)
    bins = np.linspace(-1.0, 1.0, 21)
    if len(cos_norm):
        ax1.hist(cos_norm, bins=bins, alpha=0.75, color="#2563eb", label=f"Norm space $\\cos(\\hat{{a}}_0, \\nabla_{{\\hat{{a}}}} Q)$ (mean {np.mean(cos_norm):+.2f})")
    if len(cos_phys):
        ax1.hist(cos_phys, bins=bins, alpha=0.62, color="#f97316", label=f"Phys space $\\cos(c_0 - s_t, \\Delta c^*)$ (mean {np.mean(cos_phys):+.2f})")
    ax1.axvline(0.0, color="#111827", ls="--", lw=1.2)
    ax1.axvline(1.0, color="#dc2626", ls=":", lw=1.4, label="$a_0 \\propto \\nabla_a Q$ ($+1.0$)")
    ax1.set_xlabel("Cosine alignment between $a_0$ and critic update")
    ax1.set_ylabel("Chunk count")
    ax1.set_title(
        f"1. Test of $a_0 = \\nabla_a Q(s, a_0)$: Ruled Out ($\\approx 0$)\n"
        f"Suppression was $\\|\\Delta\\| \\to 0$ (gate {diag['legacy_arm_gate_med']:.3f} $\\to$ resurfaced {diag['resurfaced_arm_gate_med']:.2f})"
    )
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=7.8, loc="upper left")

    # Panel 2: Architectural Residual-Logit Variance Bottleneck (`sg(v_logits) + dz_Q`)
    ax2 = fig.add_subplot(gs[0, 1])
    bar_labels = [
        "Raw $\\Delta z^Q$ logit\n$|\\Delta z(a) - \\Delta z(a_{\\mathrm{shuf}})|$",
        "10x Standalone $q_1$\n$10\\cdot|\\mathbb{E}[\\sigma(\\Delta z)](a - a_{\\mathrm{shuf}})|$",
        "10x Residual $Q$\n$10\\cdot|Q(a) - Q(a_{\\mathrm{shuf}})|$",
        "10x $V_\\psi$ bin SD\n$10\\cdot\\sigma_V(s)$",
    ]
    bar_vals = [
        float(diag["dz_q_action_shuffle_l1"]),
        10.0 * float(diag["raw_qhead_action_shuffle_abs"]),
        10.0 * float(diag["residual_q_action_shuffle_abs"]),
        10.0 * float(diag["v_dist_std_mean"]),
    ]
    bar_cols = ["#7c3aed", "#0891b2", "#dc2626", "#2563eb"]
    bars = ax2.bar(np.arange(len(bar_vals)), bar_vals, color=bar_cols, alpha=0.86, width=0.58)
    for b_rect, raw_txt in zip(
        bars,
        [
            f"{diag['dz_q_action_shuffle_l1']:.2f} logits",
            f"dQ_raw={diag['raw_qhead_action_shuffle_abs']:.4f}",
            f"dQ_res={diag['residual_q_action_shuffle_abs']:.4f}",
            f"SD_V={diag['v_dist_std_mean']:.3f}",
        ],
        strict=True,
    ):
        ax2.text(
            b_rect.get_x() + 0.5 * b_rect.get_width(),
            b_rect.get_height() + 0.015 * max(max(bar_vals), 0.1),
            raw_txt,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax2.set_xticks(np.arange(len(bar_labels)))
    ax2.set_xticklabels(bar_labels, fontsize=7.8)
    ax2.set_ylim(0.0, max(max(bar_vals) * 1.22, 0.25))
    ax2.set_ylabel("Magnitude (note 10x scale on value bars)")
    ax2.set_title(
        f"2. Why $\\|\\nabla_a Q\\|$ Is Small: `sg(v_logits)` Bottleneck\n"
        f"$z_V$ span={diag['v_logit_range_mean']:.1f} logits ($\\sigma_V={diag['v_dist_std_mean']:.3f}$) "
        f"damps `q1_head` by {diag['residual_attenuation_ratio']:.1f}x"
    )
    ax2.grid(True, axis="y", alpha=0.28)

    # Panel 3: Multi-Scale Trust-Region Response Curve (Legacy Gated vs Resurfaced vs Alpha Sweep)
    ax3 = fig.add_subplot(gs[0, 2])
    alphas = np.asarray(diag["trust_sweep_deg"], dtype=np.float32)
    sweep_mm = np.asarray(diag["trust_sweep_shift_mm"], dtype=np.float32)
    sweep_dq = np.asarray(diag["trust_sweep_delta_q"], dtype=np.float32) * 1000.0  # milli-Q for readability
    ax3_r = ax3.twinx()

    ax3.plot(alphas, sweep_mm, "-o", lw=2.2, color="#f97316", label="Max fingertip shift (mm)")
    ax3.scatter(
        [diag["legacy_effective_rms_deg"]],
        [diag["legacy_tip_shift_med_mm"]],
        s=90,
        marker="X",
        color="#dc2626",
        zorder=6,
        label=f"Old gate=0.015 ({diag['legacy_tip_shift_med_mm']:.1f} mm)",
    )
    ax3.scatter(
        [diag["resurfaced_effective_rms_deg"]],
        [diag["resurfaced_tip_shift_med_mm"]],
        s=95,
        marker="*",
        color="#16a34a",
        zorder=6,
        label=f"Resurfaced ({diag['resurfaced_tip_shift_med_mm']:.1f} mm)",
    )
    ax3_r.plot(alphas, sweep_dq, "--s", lw=1.9, color="#2563eb", label="Mean $\\Delta Q \\times 10^3$")
    ax3.set_xlabel("Un-gated arm trust-region RMS step (deg)")
    ax3.set_ylabel("Median max 3D fingertip shift (mm)", color="#ea580c")
    ax3_r.set_ylabel("Predicted $\\Delta Q \\times 10^3$", color="#2563eb")
    ax3.set_title("3. Trust-Region Resurfacing Curve ($a^* = a_0 + \\Delta(\\alpha)$)")
    ax3.grid(True, alpha=0.28)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left")

    # Panel 4: What Does the Critic Actually Respond To? (Prompt Verb vs Coord vs In-State Action vs Mask Bug)
    ax4 = fig.add_subplot(gs[1, :2])
    sens_items = [
        ("Stage Verb Lift\n$Q(\\mathrm{rel/push}) - Q(\\mathrm{move}\\;x_{\\mathrm{true}})$", float(timeline_metrics["val_verb_lift_gap"]), "#0891b2"),
        ("Pure Coord Swap\n$Q(\\mathrm{move}\\;x_{\\mathrm{true}}) - Q(\\mathrm{move}\\;x_{\\mathrm{swap}})$", float(timeline_metrics["val_cf_coord_pinned_gap"]), "#9333ea"),
        ("Operational Coord CF\n$Q_{\\mathrm{orig}} - Q(\\mathrm{move}\\;x_{\\mathrm{swap}})$", float(timeline_metrics["val_cf_coord_operational_gap"]), "#16a34a"),
        ("Piece Swap (Pickup)\n$Q(p_{\\mathrm{true}}) - Q(p_{\\mathrm{swap}})$", float(timeline_metrics["val_cf_piece_gap"]), "#c026d3"),
        ("Half-Speed Dilation\n$Q(a_{\\mathrm{true}}) - Q(a_{0.5\\times})$", float(diag["instate_half_speed_q_gap"]), "#2563eb"),
        ("In-State $\\pm 1.6$cm IK\n$Q(a_{\\mathrm{true}}) - Q(a_{\\pm\\mathrm{IK}})$", float(diag["instate_ik_q_gap"]), "#f59e0b"),
        ("In-State Shuffled $a$\n$Q(a_{\\mathrm{true}}) - Q(a_{\\mathrm{shuf}})$", float(diag["instate_shuffle_q_gap"]), "#6366f1"),
        ("Oracle $n_t < 60$ Bug\n$Q_{60} - Q_{n_t}$ (end of unit)", float(timeline_metrics["oracle_mask_terminal_drop"]), "#dc2626"),
    ]
    x_pos = np.arange(len(sens_items))
    s_vals = [it[1] for it in sens_items]
    s_cols = [it[2] for it in sens_items]
    rects = ax4.bar(x_pos, s_vals, color=s_cols, alpha=0.86, width=0.62)
    ax4.axhline(0.0, color="#111827", lw=0.9)
    ax4.axhline(0.20, color="#16a34a", ls=":", lw=1.1, alpha=0.7, label="+0.20 target counterfactual gap")
    span_y = max(max(abs(v) for v in s_vals), 0.08)
    for rect, val in zip(rects, s_vals, strict=True):
        y_txt = val + (0.03 * span_y if val >= 0 else -0.07 * span_y)
        ax4.text(rect.get_x() + 0.5 * rect.get_width(), y_txt, f"{val:+.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([it[0] for it in sens_items], fontsize=7.6)
    ax4.set_ylim(min(min(s_vals) * 1.25, -0.05), max(max(s_vals) * 1.25, 0.24))
    ax4.set_ylabel("Signed Value Difference $\\Delta Q$")
    ax4.set_title(
        "4. Causal Sensitivity Decomposition: Stage Verb vs Target Coordinates vs Fixed-(s, c) Actions vs Oracle Mask Shortcut"
    )
    ax4.grid(True, axis="y", alpha=0.28)
    ax4.legend(fontsize=8.0, loc="upper right")

    # Panel 5: Dataset-Wide Mean Signed Physical Action Gradient (60 x 7) -> Exposes Directional Stage Shortcuts
    ax5 = fig.add_subplot(gs[1, 2])
    mean_signed = np.asarray(diag["mean_signed_grad_phys"], dtype=np.float32)  # (60, 7)
    energy_share = np.asarray(diag["joint_grad_energy_share"], dtype=np.float32)  # (7,)
    vmax = max(float(np.quantile(np.abs(mean_signed), 0.98)), 1.0e-6)
    im = ax5.imshow(mean_signed.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax5.set_yticks(np.arange(7))
    ax5.set_yticklabels([f"{nm} ({sh*100:4.1f}%)" for nm, sh in zip(JOINT_NAMES_SHORT, energy_share, strict=True)], fontsize=8.0)
    ax5.set_xlabel("Chunk step $k \\in [0, 59]$")
    ax5.set_title(
        f"5. Mean Signed $\\mathbb{{E}}[\\partial Q / \\partial c_{{k,d}}]$ & Energy %\n"
        f"(Non-zero mean = constant directional bias, e.g. $\\Delta z={diag['mean_tip_dz_mm']:+.1f}$ mm)"
    )
    fig.colorbar(im, ax=ax5, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=145)
    plt.close(fig)
