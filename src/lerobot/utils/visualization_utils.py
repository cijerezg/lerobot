# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import numbers
import os

import numpy as np

from lerobot.types import RobotAction, RobotObservation

from .constants import ACTION, ACTION_PREFIX, OBS_PREFIX, OBS_STR
from .import_utils import require_package


def init_rerun(
    session_name: str = "lerobot_control_loop", ip: str | None = None, port: int | None = None
) -> None:
    """
    Initializes the Rerun SDK for visualizing the control loop.

    Args:
        session_name: Name of the Rerun session.
        ip: Optional IP for connecting to a Rerun server.
        port: Optional port for connecting to a Rerun server.
    """

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    batch_size = os.getenv("RERUN_FLUSH_NUM_BYTES", "8000")
    os.environ["RERUN_FLUSH_NUM_BYTES"] = batch_size
    reset_rerun_session_state()
    rr.init(session_name)
    memory_limit = os.getenv("LEROBOT_RERUN_MEMORY_LIMIT", "10%")
    if ip and port:
        rr.connect_grpc(url=f"rerun+http://{ip}:{port}/proxy")
    else:
        rr.spawn(memory_limit=memory_limit)


def shutdown_rerun() -> None:
    """Shuts down the Rerun SDK gracefully."""

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    reset_rerun_session_state()
    rr.rerun_shutdown()


_blueprint_sent = False
_has_camera_blueprint = False
_last_rerun_time_s: float | None = None


def reset_rerun_blueprint_state() -> None:
    """Allow the next ``log_rerun_data`` call with images to re-send the full camera + plot blueprint."""
    global _blueprint_sent
    _blueprint_sent = False


def reset_rerun_session_state() -> None:
    """Reset per-recording Rerun blueprint and monotonic timeline state when starting a new session."""
    global _blueprint_sent, _has_camera_blueprint, _last_rerun_time_s
    _blueprint_sent = False
    _has_camera_blueprint = False
    _last_rerun_time_s = None


def _is_scalar(x):
    return isinstance(x, (float | numbers.Real | np.integer | np.floating)) or (
        isinstance(x, np.ndarray) and x.ndim == 0
    )


def log_rerun_data(
    observation: RobotObservation | None = None,
    action: RobotAction | None = None,
    compress_images: bool = False,
    static_images: bool = True,
    sidebar_view=None,
    plot_start_time_s: float | None = None,
) -> None:
    """
    Logs observation and action data to Rerun for real-time visualization.

    This function iterates through the provided observation and action dictionaries and sends their contents
    to the Rerun viewer. It handles different data types appropriately:
    - Scalars values (floats, ints) are logged as `rr.Scalars`.
    - 3D NumPy arrays that resemble images (e.g., with 1, 3, or 4 channels first) are transposed
      from CHW to HWC format, (optionally) compressed to JPEG and logged as `rr.Image` or `rr.EncodedImage`.
    - 1D NumPy arrays are logged as a series of individual scalars, with each element indexed.
    - Other multi-dimensional arrays are flattened and logged as individual scalars.

    Keys are automatically namespaced with "observation." or "action." if not already present.

    Args:
        observation: An optional dictionary containing observation data to log.
        action: An optional dictionary containing action data to log.
        compress_images: Whether to compress images before logging to save bandwidth & memory in exchange for cpu and quality.
        static_images: True (live viewer) shows the latest image regardless of the timeline; False indexes each image on the
            current time, which a saved .rrd needs to scrub/replay.
    """

    require_package("rerun-sdk", extra="viz", import_name="rerun")
    import rerun as rr

    global _blueprint_sent
    if observation:
        image_keys = []
        for k, v in observation.items():
            if v is None:
                continue
            key = k if str(k).startswith(OBS_PREFIX) else f"{OBS_STR}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
            elif isinstance(v, np.ndarray):
                arr = v
                # Convert CHW -> HWC when needed
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np.transpose(arr, (1, 2, 0))
                if arr.ndim == 1:
                    for i, vi in enumerate(arr):
                        rr.log(f"{key}_{i}", rr.Scalars(float(vi)))
                elif arr.ndim == 2 and str(k).endswith(".depth"):
                    # Raw z16 depth (D405: 0.1 mm/level -> 10000 units per meter).
                    # Colormap spans 3-35 cm (D405 min range is ~7 cm); farther values saturate.
                    rr.log(key, rr.DepthImage(arr, meter=10000.0, depth_range=(300, 3500)), static=static_images)
                    image_keys.append(key)
                else:
                    if compress_images and arr.dtype != np.uint8:  # float images (0-1 or 0-255) -> u8: JPEG needs u8
                        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
                    img_entity = rr.Image(arr).compress() if compress_images else rr.Image(arr)
                    rr.log(key, entity=img_entity, static=static_images)
                    image_keys.append(key)
        if image_keys and not _blueprint_sent and hasattr(rr, "send_blueprint"):
            # One explicit grid (plot + one view per camera) instead of Rerun's auto-layout,
            # which also spawns an overlay view of the root because the images are flat siblings.
            import rerun.blueprint as rrb

            ts_kwargs = {}
            if (
                plot_start_time_s is not None
                and hasattr(rrb, "VisibleTimeRange")
                and hasattr(rrb, "TimeRangeBoundary")
            ):
                ts_kwargs["time_ranges"] = [
                    rrb.VisibleTimeRange(
                        "time",
                        start=rrb.TimeRangeBoundary.absolute(seconds=float(plot_start_time_s)),
                        end=rrb.TimeRangeBoundary.infinite(),
                    )
                ]
            views = [rrb.TimeSeriesView(origin="/", **ts_kwargs)] + [
                rrb.Spatial2DView(name=k, origin=k) for k in image_keys
            ]
            layout = (
                rrb.Horizontal(rrb.Grid(*views), sidebar_view, column_shares=[3, 1])
                if sidebar_view is not None
                else rrb.Grid(*views)
            )
            rr.send_blueprint(layout)
            _blueprint_sent = True
            global _has_camera_blueprint
            _has_camera_blueprint = True

    if action:
        for k, v in action.items():
            if v is None:
                continue
            key = k if str(k).startswith(ACTION_PREFIX) else f"{ACTION}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
            elif isinstance(v, np.ndarray):
                if v.ndim == 1:
                    for i, vi in enumerate(v):
                        rr.log(f"{key}_{i}", rr.Scalars(float(vi)))
                else:
                    # Fall back to flattening higher-dimensional arrays
                    flat = v.flatten()
                    for i, vi in enumerate(flat):
                        rr.log(f"{key}_{i}", rr.Scalars(float(vi)))
