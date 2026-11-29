"""run_plan.py trajectories as review clips: top | wrist with the step reward burned in (show_rewards.clip).

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/show_trajectories.py <out folder> <trajectory folder> [...]

Writes <out folder>/<episode>_<try>.mp4 per trajectory folder (the one run_plan.py wrote: top.mp4, wrist.mp4, rewards.json, summary.json).
"""
import json
import sys
from pathlib import Path

import imageio
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import show_rewards as SR  # noqa: E402


def clips(out, folders):
    out.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        rows, summary = json.loads((folder / "rewards.json").read_text()), json.loads((folder / "summary.json").read_text())
        name = f"{summary['episode']}_{folder.name}"
        raw = out / f"_{name}_raw.mp4"
        writer = imageio.get_writer(raw, fps=SR.V.V1.FPS, quality=8, macro_block_size=1)
        for _, top, wrist in zip(rows, imageio.get_reader(folder / "top.mp4"), imageio.get_reader(folder / "wrist.mp4"), strict=False):
            writer.append_data(np.hstack([top, wrist]))
        writer.close()
        title = f"{name}: {'all placed' if summary['success'] else 'placed ' + str(len(summary['placed']))}, return {summary['reward']['return']:+.2f}, {summary['seconds']} s"
        SR.clip(name, rows, raw, title, out / f"{name}.mp4")
        print(out / f"{name}.mp4")


def main():
    clips(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))


if __name__ == "__main__":
    main()
