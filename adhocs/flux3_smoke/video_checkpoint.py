"""A flux3_rl checkpoint on frames of an annotated root: predicted future video + MuJoCo sim arm actions.

    uv run python lerobot/adhocs/flux3_smoke/video_checkpoint.py \
        --checkpoint outputs/runs/rebot-flux3-tidy-20261130/checkpoints/last/pretrained_model \
        --data outputs/data/rebot_val_2026-11-27-small-objects-v1-annotated-v1 --frames 2190 2426 --seeds 0 1 2

Run from the workspace root (the checkpoint's config names the video VAE and the text encoder by relative path).
The inputs are the training inputs of the frame (rl/flux3/windows.py): 3 snapshots and 3 states at 0 / -1 / -2 s,
the command before now, and the caption with the frame's annotated step and speed and "No mistakes are made."
(``--mistake``: "Mistakes are made.").

By default, each output mp4 runs across the full 30 Hz action chunk (e.g. 60 ticks = 2.0 s) and stacks:
  - Row 0: recorded future video (top | wrist) + MuJoCo sim arm posed on the ground-truth command chunk (grey)
  - Row 1..K: per-seed predicted future video (top | wrist) + MuJoCo sim arm posed on that seed's decoded &
    low-pass-filtered action chunk (colored EE ribbon, with the GT grey ribbon kept for spatial reference)
  - Bottom: 7-DOF joint + gripper curves (GT vs. seeds) with a live vertical time cursor.

Pass ``--execute`` to step the chunks through MuJoCo position actuators instead of kinematic posing, or
``--no-actions`` for the legacy video-only stack.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms.functional as F_vision  # noqa: E402
from einops import rearrange  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.flux3 import Flux3Policy, make_flux3_pre_post_processors  # noqa: E402
from lerobot.policies.flux3.f3 import packing, sampling  # noqa: E402
from lerobot.policies.flux3.wrist_depth import wrist_depth_observation_key  # noqa: E402
from lerobot.probes.action_trace_probe import SAMPLE_COLORS  # noqa: E402
from lerobot.probes.action_trace_sim import (  # noqa: E402
    DEMO_COLOR,
    MEASURED_COLOR,
    PLOT_H,
    Arm,
    anchor_camera,
    execute,
    from_qpos,
    hex_rgb,
    joint_strip,
    load_model,
    plain_lighting,
    render_panel,
    rgb255,
    to_qpos,
)
from lerobot.probes.utils import joint_names_for_dim, sample_frames_across_subtasks  # noqa: E402
from lerobot.rl.flux3 import windows  # noqa: E402
from lerobot.rl.flux3.inference import COMMAND_HISTORY  # noqa: E402
from lerobot.rl.flux3.rl_flux3 import QUALITY_LEVELS, SPEED_LEVELS, render_caption  # noqa: E402
from lerobot.rl.flux3.wrist_depth_data import load_causal_wrist_depth_png, wrist_depth_role  # noqa: E402
from lerobot.rl.inference_video import VideoWriter  # noqa: E402
from lerobot.utils.action_smoothing import apply_butterworth_filter  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

TITLE_H = 40
FONT = ImageFont.load_default(size=13)
FONT_SM = ImageFont.load_default(size=12)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    fg: tuple[int, int, int] = (255, 255, 255),
    bg: tuple[int, int, int, int] = (17, 24, 39, 190),
    font=FONT_SM,
) -> None:
    bbox = draw.textbbox(xy, text, font=font)
    pad_x, pad_y = 5, 2
    draw.rounded_rectangle(
        (bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y),
        radius=4,
        fill=bg,
    )
    draw.text(xy, text, fill=fg, font=font)


def _to_uint8_video(tensor_cthw: torch.Tensor) -> np.ndarray:
    """Convert a (3, T, H, W) tensor in [-1, 1] to uint8 (T, H, W, 3)."""
    return ((tensor_cthw.clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 3, 0).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path, help="<run>/checkpoints/<step>/pretrained_model")
    ap.add_argument("--data", required=True, type=Path, help="an annotated root (training or validation)")
    ap.add_argument("--frames", type=int, nargs="+", default=None, help="dataset frame indices; default auto-samples --n-frames across subtasks")
    ap.add_argument("--n-frames", type=int, default=12, help="number of frames to auto-sample when --frames is omitted")
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis/flux3_video_2026-11-26"))
    ap.add_argument("--subtask", default=None, help="step in the caption; default = the frame's annotated step")
    ap.add_argument("--speed", default=None, choices=SPEED_LEVELS, help="default = the frame's annotated speed")
    ap.add_argument("--mistake", action="store_true", help='caption says "Mistakes are made."')
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default = the checkpoint's inference_seed")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-actions", action="store_true", help="write legacy future-video-only mp4 without sim arm")
    ap.add_argument("--execute", action="store_true", help="step chunks through MuJoCo physics instead of posing")
    ap.add_argument("--substeps", type=int, default=17, help="MuJoCo physics substeps per action tick (--execute)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="slow-motion factor (2.0 plays at half speed)")
    ap.add_argument("--table-z", type=float, default=0.0, help="table/floor Z height in metres for MuJoCo arm")
    args = ap.parse_args()

    policy = Flux3Policy.from_pretrained(args.checkpoint).to("cuda").eval()
    config = policy.config
    pre, post = make_flux3_pre_post_processors(config)
    vae = policy.frozen.video_vae
    cameras = config.camera_order
    fut_cams = config.future_camera_order
    fut_layout = "single" if len(fut_cams) == 1 else config.camera_layout
    fps = float(config.fps)
    horizon = int(config.chunk_size)
    stride = int(config.future_video_stride)
    canvas_hw = tuple(
        config.future_canvas_hw
        or (
            (config.canvas_hw[0], config.canvas_hw[1] // len(cameras))
            if len(fut_cams) == 1 and len(cameras) > 1
            else config.canvas_hw
        )
    )
    exclude_dims = tuple(getattr(config, "delta_absolute_dims", ()))

    # Image observation times, then every frame of the chunk (t+1 .. t+chunk_size).
    times = [offset / fps for offset in config.image_obs_offsets] + [k / fps for k in range(1, horizon + 1)]
    dataset = LeRobotDataset(args.data.name, root=args.data, delta_timestamps={key: times for key in cameras})
    table = windows.read_frames(args.data)
    all_states = windows.states(table)
    states = windows.windows(all_states, table, config.obs_offsets)
    raw_actions = np.stack(table[ACTION]).astype(np.float32)
    commands = windows.windows(raw_actions, table, range(-config.n_obs_steps, 0))
    gt_chunks = windows.windows(raw_actions, table, range(0, horizon))
    measured_chunks = windows.windows(all_states[:, : config.action_dim], table, range(1, horizon + 1))
    speeds = windows.speed_levels(args.data, len(table))
    has_quality = (args.data / "meta/quality_level.parquet").exists() or (args.data / "meta/quality_high.parquet").exists()
    qualities = windows.quality_levels(args.data, len(table)) if has_quality else None
    subtask_file = args.data / "meta/subtask_windows.json"
    steps = (
        [
            window
            for episode in json.loads(subtask_file.read_text())["episodes"].values()
            for window in episode
        ]
        if subtask_file.exists()
        else []
    )

    # predict_action_chunk returns the actions only; keep the denoised video tokens of the same call.
    denoised: dict[str, torch.Tensor] = {}
    solver = sampling.cosmos_unipc_order2

    def keep_video(*a, **kw):
        out = solver(*a, **kw)
        denoised["x_video"] = out["x_video"]
        return out

    sampling.cosmos_unipc_order2 = keep_video

    sim_model = None
    sim_data = None
    arm = None
    renderer = None
    if not args.no_actions:
        vid_h, vid_w = canvas_hw
        arm_w = vid_h
        sim_model = load_model(args.table_z, gravcomp=True)
        sim_model.opt.timestep = 1.0 / fps / args.substeps
        sim_data = mujoco.MjData(sim_model)
        arm = Arm(sim_model)
        plain_lighting(sim_model)
        renderer = mujoco.Renderer(sim_model, vid_h, arm_w, max_geom=2000)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0

    seeds = list(args.seeds) if args.seeds is not None else [int(config.inference_seed)]
    joint_names = joint_names_for_dim(config.action_dim)
    demo_rgb = hex_rgb(DEMO_COLOR)
    measured_rgb = hex_rgb(MEASURED_COLOR)
    sample_colors = [hex_rgb(SAMPLE_COLORS[k % len(SAMPLE_COLORS)]) for k in range(len(seeds))]

    frame_indices = (
        [min(max(int(i), 0), len(dataset) - 1) for i in args.frames]
        if args.frames
        else [
            g_idx
            for _, _, g_idx in sorted(
                sample_frames_across_subtasks(
                    dataset,
                    args.n_frames,
                    seed=42,
                    stride=int(getattr(config, "image_stride", 1)),
                    min_tail_frames=horizon,
                )
            )
        ]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        for index in frame_indices:
            item = dataset[index]
            ep_idx = int(table.episode_index.iloc[index])
            subtask = args.subtask or next(
                (w["subtask"] for w in steps if w["from_index"] <= index < w["to_index"]), ""
            )
            inc_qual = bool(getattr(config, "caption_include_quality", False))
            inc_spd = bool(getattr(config, "caption_include_speed", True))
            qual_val = (
                (
                    "bad"
                    if args.mistake
                    else (
                        QUALITY_LEVELS[int(qualities[index])]
                        if qualities is not None
                        else str(getattr(config, "eval_quality", "high"))
                    )
                )
                if inc_qual
                else None
            )
            caption = render_caption(
                item["task"],
                subtask,
                args.mistake,
                args.speed or SPEED_LEVELS[speeds[index]],
                quality=qual_val,
                include_speed=inc_spd,
            )
            views = {key: F_vision.resize(item[key], list(config.image_storage_size)) for key in cameras}
            batch = {key: views[key][None, : config.n_image_obs_steps] for key in cameras}
            batch[OBS_STATE] = torch.as_tensor(states[index])[None]
            batch[COMMAND_HISTORY] = torch.as_tensor(commands[index])[None]
            batch["task"] = [caption]
            if config.use_wrist_depth:
                fr_idx = int(item["frame_index"])
                raw_d = load_causal_wrist_depth_png(args.data, ep_idx, fr_idx, depth_role=wrist_depth_role(config))
                batch[wrist_depth_observation_key(config)] = torch.from_numpy(raw_d.astype(np.float32))[None]

            t0 = time.perf_counter()
            with torch.no_grad():
                h, w = config.future_latent_hw
                predicted: list[torch.Tensor] = []
                pred_chunks: list[np.ndarray] = []
                for seed in seeds:
                    config.inference_seed = int(seed)
                    norm_actions = policy.predict_action_chunk(pre(dict(batch)))
                    unnorm = post(norm_actions)[0].float().cpu().numpy()
                    pred_chunks.append(
                        np.asarray(apply_butterworth_filter(unnorm, exclude_dims=exclude_dims), dtype=np.float64)
                    )
                    latent = rearrange(denoised["x_video"], "b (t h w) c -> b c t h w", h=h, w=w)
                    t_lat = latent.shape[2]
                    if 1 < t_lat < 5:
                        latent = torch.cat([latent, latent[:, :, -1:].expand(-1, -1, 5 - t_lat, -1, -1)], dim=2)
                    decoded = vae.decode(latent.to("cuda", torch.bfloat16))[0].float()
                    if 1 < t_lat < 5:
                        decoded = decoded[:, : 1 + 4 * (t_lat - 1)]
                    predicted.append(decoded)

                n_img_obs = config.n_image_obs_steps
                if args.no_actions:
                    recorded = packing.materialize_video(
                        torch.stack([views[key][n_img_obs :: stride] for key in fut_cams]),
                        None,
                        "cuda",
                        layout=fut_layout,
                        canvas_hw=canvas_hw,
                    )
                else:
                    recorded_full = packing.materialize_video(
                        torch.stack([views[key][n_img_obs : n_img_obs + horizon] for key in fut_cams]),
                        None,
                        "cuda",
                        layout=fut_layout,
                        canvas_hw=canvas_hw,
                    )

            path = args.out / f"{args.data.name}_frame{index}{args.tag}.mp4"
            if args.no_actions:
                n = min(predicted[0].shape[1], recorded.shape[1])
                both = torch.cat([recorded[:, :n]] + [video[:, :n] for video in predicted], dim=2)
                frames = _to_uint8_video(both)
                imageio.mimwrite(path, frames, fps=fps / stride / args.time_scale, macro_block_size=None)
                print(f"{path}  '{caption}'  {n} frames (video-only)  {time.perf_counter() - t0:.1f} s")
                continue

            assert arm is not None and renderer is not None and sim_model is not None and sim_data is not None
            vid_h, vid_w = canvas_hw
            arm_w = vid_h
            n_rows = 1 + len(seeds)
            width = vid_w + arm_w
            height = TITLE_H + n_rows * vid_h + PLOT_H
            width += width % 2
            height += height % 2

            rec_frames = _to_uint8_video(recorded_full)  # (horizon, vid_h, vid_w, 3)
            pred_frames = [_to_uint8_video(video) for video in predicted]  # each (n_vid, vid_h, vid_w, 3)
            n_vid = pred_frames[0].shape[0]
            vae_end_s = (1 + (n_vid - 1) * stride) / fps

            gt_chunk = np.asarray(gt_chunks[index], dtype=np.float64)
            measured = np.asarray(measured_chunks[index], dtype=np.float64)
            state_now = np.asarray(states[index, -1, : config.action_dim], dtype=np.float64)

            gt_path = arm.ee_path(gt_chunk)
            measured_path = arm.ee_path(measured)
            pred_paths = [arm.ee_path(chunk) for chunk in pred_chunks]
            runs = (
                [execute(sim_model, sim_data, state_now, chunk, args.substeps) for chunk in pred_chunks]
                if args.execute
                else None
            )

            drawn_pts = [gt_path, *pred_paths]
            if args.execute and runs is not None:
                drawn_pts.append(measured_path)
                drawn_pts.extend(ee for _, ee, _ in runs)
            all_pts = np.concatenate(drawn_pts)
            camera = anchor_camera(all_pts, args.table_z)
            centre = (all_pts.min(axis=0) + all_pts.max(axis=0)) / 2.0
            span = float(np.linalg.norm(all_pts - centre, axis=1).max())
            camera.lookat[:] = (0.88 * centre[0], 0.88 * centre[1], max(centre[2], args.table_z + 0.02) + 0.06)
            camera.distance = float(np.clip(2.3 * span + 0.48, 0.50, 0.85))
            camera.elevation = -25.0

            final_spread_mm = (
                max(
                    (
                        float(np.linalg.norm(pred_paths[i][-1] - pred_paths[j][-1]) * 1000.0)
                        for i in range(len(seeds))
                        for j in range(i + 1, len(seeds))
                    ),
                    default=0.0,
                )
                if len(seeds) > 1
                else 0.0
            )
            gt_path_mm = float(np.linalg.norm(np.diff(gt_path, axis=0), axis=1).sum() * 1000.0)
            seed_badges: list[tuple[str, str]] = []
            for k, p_path in enumerate(pred_paths):
                path_mm = float(np.linalg.norm(np.diff(p_path, axis=0), axis=1).sum() * 1000.0)
                end_pose = runs[k][1][-1] if (args.execute and runs is not None) else p_path[-1]
                end_vs_gt_mm = float(np.linalg.norm(end_pose - gt_path[-1]) * 1000.0)
                line1 = f"seed {seeds[k]} action | path {path_mm:.0f}mm | vs GT {end_vs_gt_mm:.0f}mm"
                if args.execute and runs is not None:
                    _, ee_ach, touched = runs[k]
                    max_lag_mm = float(np.linalg.norm(ee_ach - p_path, axis=1).max() * 1000.0)
                    line2 = f"contact {int(touched.sum())}t | max lag {max_lag_mm:.0f}mm"
                else:
                    line2 = ""
                seed_badges.append((line1, line2))

            achieved = (
                [np.stack([from_qpos(q) for q in qpos]) for qpos, _, _ in runs]
                if (args.execute and runs is not None)
                else None
            )
            strip, geometry = joint_strip(
                width,
                joint_names,
                fps,
                gt_chunk,
                pred_chunks,
                sample_colors,
                measured if args.execute else None,
                achieved,
            )
            # Mark the causal video VAE horizon on the joint plots if shorter than the full action chunk.
            if n_vid * stride < horizon:
                for x0, x_per_s, y_top, y_bottom in geometry:
                    x_vae = int(round(x0 + x_per_s * vae_end_s))
                    if 0 <= x_vae < strip.shape[1]:
                        strip[y_top:y_bottom:4, x_vae : x_vae + 1] = (150, 150, 150)

            video_fps = max(1, int(round(fps / args.time_scale)))
            writer = VideoWriter(path, video_fps, width, height)
            plot_y = TITLE_H + n_rows * vid_h

            for step in range(horizon):
                canvas = np.full((height, width, 3), 248, dtype=np.uint8)

                # Row 0: Recorded video + GT MuJoCo arm
                y0 = TITLE_H
                rec_step = min(step, len(rec_frames) - 1)
                canvas[y0 : y0 + vid_h, :vid_w] = rec_frames[rec_step]

                gt_paths_draw = [(gt_path, demo_rgb, 0.0025)]
                if args.execute:
                    gt_paths_draw.append((measured_path, measured_rgb, 0.0025))
                    qpos_gt = to_qpos(measured[step])
                    gt_markers = [
                        (gt_path[step], demo_rgb, 0.005),
                        (measured_path[step], measured_rgb, 0.0075),
                    ]
                else:
                    qpos_gt = to_qpos(gt_chunk[step])
                    gt_markers = [(gt_path[step], demo_rgb, 0.0075)]
                arm.tint(demo_rgb)
                canvas[y0 : y0 + vid_h, vid_w : vid_w + arm_w] = render_panel(
                    renderer, arm, camera, qpos_gt, gt_paths_draw, gt_markers
                )
                canvas[y0 : y0 + 4, vid_w : vid_w + arm_w] = rgb255(demo_rgb)

                # Rows 1..K: Seed k predicted video + Seed k MuJoCo arm
                v_idx = min(step // stride, n_vid - 1)
                for k in range(len(seeds)):
                    yk = TITLE_H + (k + 1) * vid_h
                    canvas[yk : yk + vid_h, :vid_w] = pred_frames[k][v_idx]

                    col = sample_colors[k]
                    paths_k = [(gt_path, demo_rgb, 0.0025), (pred_paths[k], col, 0.0038)]
                    if args.execute and runs is not None:
                        qpos_run, ee_ach, _ = runs[k]
                        qpos_k = qpos_run[step]
                        paths_k.append((ee_ach[: step + 1], col, 0.0042))
                        markers_k = [(pred_paths[k][step], col, 0.0065)]
                    else:
                        qpos_k = to_qpos(pred_chunks[k][step])
                        markers_k = [(pred_paths[k][step], col, 0.0085)]
                    arm.tint(col)
                    canvas[yk : yk + vid_h, vid_w : vid_w + arm_w] = render_panel(
                        renderer, arm, camera, qpos_k, paths_k, markers_k
                    )
                    canvas[yk : yk + 4, vid_w : vid_w + arm_w] = rgb255(col)
                    # Subtle row divider
                    canvas[yk : yk + 1, :vid_w] = (220, 220, 220)

                # Bottom 7-DOF joint strip + live cursor
                canvas[plot_y : plot_y + strip.shape[0], : strip.shape[1]] = strip
                for x0, x_per_s, y_top, y_bottom in geometry:
                    cursor = int(round(x0 + x_per_s * (step / fps)))
                    canvas[plot_y + y_top : plot_y + y_bottom, max(0, cursor - 1) : cursor + 1] = (25, 25, 25)

                # Text overlays
                img = Image.fromarray(canvas)
                draw = ImageDraw.Draw(img, "RGBA")
                t_s = (step + 1) / fps
                spread_str = f"   |   EE spread: {final_spread_mm:.0f} mm" if len(seeds) > 1 else ""
                header_1 = (
                    f"ep {ep_idx}  frame {index}   |   t = +{t_s:.2f}s  (step {step + 1}/{horizon}){spread_str}"
                )
                draw.text((10, 4), header_1, fill=(20, 20, 20), font=FONT)
                draw.text((10, 21), caption, fill=(85, 85, 85), font=FONT_SM)

                _draw_pill(draw, (10, TITLE_H + 8), "recorded (top | wrist)")
                gt_label = (
                    f"GT follower + cmd | path {gt_path_mm:.0f}mm"
                    if args.execute
                    else f"GT action | path {gt_path_mm:.0f}mm"
                )
                _draw_pill(draw, (vid_w + 10, TITLE_H + 10), gt_label)

                held = step >= n_vid * stride
                for k, seed in enumerate(seeds):
                    yk = TITLE_H + (k + 1) * vid_h
                    vid_badge = (
                        f"seed {seed} video (held @ +{vae_end_s:.2f}s VAE end)"
                        if held
                        else f"seed {seed} video (vae {v_idx + 1}/{n_vid})"
                    )
                    _draw_pill(draw, (10, yk + 8), vid_badge)
                    line1, line2 = seed_badges[k]
                    _draw_pill(draw, (vid_w + 10, yk + 10), line1)
                    if line2:
                        _draw_pill(draw, (vid_w + 10, yk + 30), line2)

                writer.write(np.asarray(img))
            writer.close()
            print(
                f"{path}  '{caption}'  {horizon} ticks ({n_vid} vae frames)  "
                f"spread={final_spread_mm:.0f}mm  {time.perf_counter() - t0:.1f} s"
            )
    finally:
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    main()
