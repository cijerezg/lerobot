"""Per-episode camera videos of a standalone inference run.

``record_inference_videos: true`` writes ``{output_dir}/videos/ep<N>_<view>.mp4`` for every view in
``inference_video_views`` (``top``, ``wrist``, ``wrist.depth`` -> ``ep0_top.mp4``, ``ep0_wrist.mp4``,
``ep0_wrist_depth.mp4``), one file per episode at the env fps, from the raw robot observation the
env worker steps from. A ``<cam>.depth`` view (uint16, 0.1 mm per level, 0 = invalid) is colorized
with TURBO over the valid pixels' 2-98 percentile (render_review_videos). H.264 yuv420p through PyAV,
so the files play in a browser ``<video>``: the sim eval's ``sim/index.json`` lists them and
``compare_probes`` plays them side by side. Encoding runs on a daemon thread fed by a bounded queue,
the way the rerun worker does, so the control loop never waits on libx264; a full queue drops the
frame and the count is logged at the episode end.
"""

import logging
import queue
from pathlib import Path
from threading import Thread

import av
import cv2
import numpy as np

logger = logging.getLogger(__name__)

_END_EPISODE = "end_episode"
_STAGE_TERMS = ("reach", "contact", "lift", "move", "place")
_TORQUE_THRESHOLD = np.array((1.5, 3.5, 2.5, 0.5, 0.5, 0.5), dtype=np.float64)
_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
_WHITE, _GREY, _GREEN, _RED, _YELLOW, _CYAN = (
    (255, 255, 255),
    (170, 170, 170),
    (80, 230, 80),
    (255, 80, 80),
    (255, 220, 80),
    (80, 220, 255),
)


def _put_text(img: np.ndarray, text: str, y: int, color: tuple[int, int, int], scale: float = 0.50) -> None:
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _resize_h(img: np.ndarray, h: int) -> np.ndarray:
    return cv2.resize(img, (int(round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def _decode_rgb(path: Path):
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def write_reward_video(
    rows: list[dict],
    top_path: Path,
    wrist_path: Path,
    out_path: Path,
    fps: int,
    title: str = "",
    tile_h: int = 360,
    curve_h: int = 120,
) -> bool:
    """Compose ``top | wrist`` with the live staged RL reward HUD, timeline strip, and scrolling curves."""
    top_path, wrist_path, out_path = Path(top_path), Path(wrist_path), Path(out_path)
    if not rows or not top_path.is_file() or not wrist_path.is_file():
        return False
    from lerobot.robots.rebot_b601_sim.rewards import TIME_PER_S, rescore_rows

    if (
        "reach" not in rows[0]
        or "place" not in rows[0]
        or (TIME_PER_S == 0.0 and any(float(r.get("time", 0.0)) != 0.0 for r in rows))
    ):
        rows = rescore_rows(rows, dt=1.0 / max(fps, 1))
    n_rows = len(rows)
    sums = {k: np.cumsum([float(r.get(k, 0.0)) for r in rows]) for k in (*_STAGE_TERMS, "reward")}
    sums["bonus"] = sums["contact"] + sums["lift"] + sums["move"] + sums["place"]
    potentials = np.array([float(r["potential"]) for r in rows], dtype=np.float64)
    peak_pot = np.maximum.accumulate(potentials)

    writer: VideoWriter | None = None
    timeline_base: np.ndarray | None = None
    curves_base: np.ndarray | None = None
    w = 0
    text_h = 118
    tl_h = 16

    try:
        for k, (top_rgb, wrist_rgb) in enumerate(zip(_decode_rgb(top_path), _decode_rgb(wrist_path))):
            body_raw = np.concatenate([_resize_h(top_rgb, tile_h), _resize_h(wrist_rgb, tile_h)], axis=1)
            if writer is None:
                w = body_raw.shape[1] + body_raw.shape[1] % 2
                total_h = text_h + tl_h + tile_h + curve_h
                total_h += total_h % 2
                timeline_base = np.zeros((tl_h, w, 3), dtype=np.uint8)
                timeline_base[2:14, :] = (40, 40, 40)
                for i, r in enumerate(rows):
                    d_tip_i = r.get("d_tip_m")
                    c = (
                        (255, 215, 60)
                        if r.get("place", 0.0) > 0
                        else (60, 220, 90)
                        if r.get("lift", 0.0) > 0
                        else (230, 200, 50)
                        if r.get("contact", 0.0) > 0
                        else (60, 175, 220)
                        if (d_tip_i is not None and float(d_tip_i) <= 0.05)
                        else None
                    )
                    if c is not None:
                        x0 = int(i / n_rows * (w - 1))
                        x1 = max(int((i + 1) / n_rows * (w - 1)), x0 + 1)
                        timeline_base[2:14, x0:x1] = c

                curves_base = np.full((curve_h, w, 3), 20, dtype=np.uint8)
                series = ((sums["reward"], _WHITE), (sums["reach"], _CYAN), (sums["bonus"], _GREEN))
                lo = min(float(s.min()) for s, _ in series)
                hi = max(float(s.max()) for s, _ in series)
                span = max(hi - lo, 1e-3)
                lo, hi = lo - 0.06 * span, hi + 0.06 * span
                y_of = lambda v: int(np.clip(round((curve_h - 1) * (1.0 - (v - lo) / (hi - lo))), 0, curve_h - 1))  # noqa: E731
                curves_base[y_of(0.0), :] = (70, 70, 70)
                xs = np.arange(n_rows) * (w - 1) / max(n_rows - 1, 1)
                for s, color in series:
                    pts = np.stack([xs, [y_of(float(v)) for v in s]], axis=1).astype(np.int32)
                    cv2.polylines(curves_base, [pts], False, color, 2, cv2.LINE_AA)
                _put_text(
                    curves_base,
                    f"{hi:+.2f}   white = RL return, cyan = reach (-d), green = stage bonus",
                    15,
                    _GREY,
                    0.42,
                )
                _put_text(curves_base, f"{lo:+.2f}", curve_h - 6, _GREY, 0.42)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                writer = VideoWriter(out_path, fps, w, total_h)

            idx = min(k, n_rows - 1)
            r = rows[idx]
            objects = r.get("objects") or {}
            placed = sum(bool(o["placed"]) for o in objects.values())
            ratio_arr = np.abs(np.asarray(r["contact_torque"], dtype=np.float64)) / _TORQUE_THRESHOLD
            worst_j = int(ratio_arr.argmax())
            ratio, joint = float(ratio_arr[worst_j]), _JOINTS[worst_j]
            lookback = max(fps, 1)
            last_s = float(sums["reward"][idx] - (sums["reward"][idx - lookback] if idx >= lookback else 0.0))
            bonus_now = float(r.get("bonus", 0.0)) > 0.0
            subtask_str = f"   [{r['subtask']}]" if r.get("subtask") else ""
            status_str = "   PLACED" if r.get("success") else ("   OFF DESK" if r.get("done") else "")
            if objects:
                obj_name, o = min(objects.items(), key=lambda kv: (bool(kv[1]["placed"]), float(kv[1]["d_tip_m"])))
                off_tbl_str = f"   off_tbl {bool(o['off_table'])}" if "off_table" in o else ""
                obj_line = (
                    f"{obj_name}: tip {o['d_tip_m'] * 100:.1f} cm   fingers {o['fingers']}/2{off_tbl_str}   "
                    f"lift {o['lift_m'] * 100:+.1f} cm   to place {o['d_goal_m'] * 100:.1f} cm   "
                    f"placed {placed}/{len(objects)}"
                )
            else:
                obj_line = "objects: -"

            lines = [
                ((title or out_path.stem) + subtask_str, _CYAN),
                (
                    f"t {r['t']:5.2f} s   return {sums['reward'][idx]:+.3f}   last 1s {last_s:+.3f}   "
                    f"stage {r['potential']:.3f} (peak {peak_pot[idx]:.3f}){status_str}",
                    _WHITE,
                ),
                (
                    "   ".join(f"{name} {round(float(sums[name][idx]), 3) + 0.0:+.3f}" for name in _STAGE_TERMS),
                    _GREEN if bonus_now else _WHITE,
                ),
                (obj_line, _YELLOW),
                (
                    f"diag (0 cost): table {r['table_n']:.0f} N   contact trq {ratio:.1f}x ({joint})   "
                    f"touching: {', '.join(r['arm_touch']) or '-'}",
                    _GREY,
                ),
            ]
            text_band = np.zeros((text_h, w, 3), dtype=np.uint8)
            for j, (txt, col) in enumerate(lines):
                _put_text(text_band, txt[:145], 20 + 22 * j, col, 0.50)

            cx = int(round(idx / max(n_rows - 1, 1) * (w - 1)))
            tl = timeline_base.copy()
            tl[:, max(cx - 1, 0) : cx + 2] = (255, 255, 255)
            cv_strip = curves_base.copy()
            cv_strip[:, max(cx - 1, 0) : cx + 2] = (255, 255, 255)

            body = np.zeros((tile_h, w, 3), dtype=np.uint8)
            body[:, : body_raw.shape[1]] = body_raw
            composed = np.concatenate([text_band, tl, body, cv_strip], axis=0)
            if composed.shape[0] % 2:
                composed = np.pad(composed, ((0, 1), (0, 0), (0, 0)))
            writer.write(composed)
    finally:
        if writer is not None:
            writer.close()
            logger.info("[VIDEO] wrote %s (%d frames)", writer.path, writer.frames)
    return writer is not None


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """uint16 depth -> RGB uint8: TURBO over the 2-98 percentile of the valid pixels, invalid (0 / 65535) black."""
    d = np.asarray(depth).astype(np.float32)
    valid = (d > 0) & (d < 65535)
    scaled = np.zeros_like(d)
    if valid.any():
        lo, hi = np.percentile(d[valid], [2, 98])
        scaled[valid] = np.clip((d[valid] - lo) / max(hi - lo, 1), 0, 1)
    rgb = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
    rgb[~valid] = 0
    return rgb


class VideoWriter:
    """Streams RGB uint8 HxWx3 frames into one H.264 yuv420p mp4."""

    def __init__(self, path: Path, fps: int, width: int, height: int) -> None:
        self.path = Path(path)
        self.container = av.open(str(self.path), "w")
        self.stream = self.container.add_stream("libx264", fps, options={"crf": "20", "preset": "veryfast"})
        self.stream.pix_fmt = "yuv420p"
        self.stream.width = width
        self.stream.height = height
        self.frames = 0

    def write(self, rgb: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def view_filename(episode: int, view: str) -> str:
    return f"ep{episode}_{view.replace('.', '_')}.mp4"


class EpisodeVideos:
    """One mp4 per view per episode under ``root``; ``put`` takes the raw robot observation of a step."""

    def __init__(self, root: Path, views: list[str], fps: int, block: bool = False) -> None:
        self.root = Path(root)
        self.views = list(views)
        self.fps = fps
        # block: wait for the encoder instead of dropping frames (the sim clock has no real-time constraint)
        self.block = block
        self.queue: queue.Queue = queue.Queue(maxsize=64)
        self.dropped = 0
        self.episode = 0
        self.writers: dict[str, VideoWriter] = {}
        self.thread = Thread(target=self._worker, daemon=True, name="inference_video")
        self.thread.start()

    def put(self, raw_obs: dict) -> None:
        """Queue this step's frames: ``raw_obs["pixels"][cam]`` (HxWx3 uint8) and ``raw_obs["<cam>.depth"]`` (uint16)."""
        frames = {}
        for view in self.views:
            source = raw_obs[view] if view.endswith(".depth") else raw_obs["pixels"][view]
            frames[view] = source.numpy() if hasattr(source, "numpy") else np.asarray(source)
        if self.block:
            self.queue.put(frames)
            return
        try:
            self.queue.put_nowait(frames)
        except queue.Full:
            self.dropped += 1

    def end_episode(self, reward_rows: list[dict] | None = None, reward_title: str = "") -> None:
        self.queue.put((_END_EPISODE, reward_rows, reward_title))
        if self.dropped:
            logger.warning("[VIDEO] episode %d: %d frames dropped (encoder behind)", self.episode, self.dropped)
        self.dropped = 0

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()

    def _worker(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                self._close_writers()
                return
            if item == _END_EPISODE or (isinstance(item, tuple) and item and item[0] == _END_EPISODE):
                reward_rows, reward_title = (item[1], item[2]) if isinstance(item, tuple) else (None, "")
                ep = self.episode
                self._close_writers()
                if reward_rows:
                    try:
                        write_reward_video(
                            reward_rows,
                            self.root / view_filename(ep, "top"),
                            self.root / view_filename(ep, "wrist"),
                            self.root / view_filename(ep, "reward"),
                            self.fps,
                            title=reward_title,
                        )
                    except Exception:
                        logger.exception("[VIDEO] failed to write reward HUD video for episode %d", ep)
                self.episode += 1
                continue
            for view, frame in item.items():
                rgb = colorize_depth(frame) if view.endswith(".depth") else frame
                if view not in self.writers:
                    self.root.mkdir(parents=True, exist_ok=True)
                    self.writers[view] = VideoWriter(
                        self.root / view_filename(self.episode, view), self.fps, rgb.shape[1], rgb.shape[0]
                    )
                self.writers[view].write(rgb)

    def _close_writers(self) -> None:
        for writer in self.writers.values():
            writer.close()
            logger.info("[VIDEO] wrote %s (%d frames)", writer.path, writer.frames)
        self.writers = {}

