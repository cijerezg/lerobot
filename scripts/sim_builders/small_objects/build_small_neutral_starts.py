"""Neutral-start robust eval set for the small-objects layouts (tasks.py tier ``small_neutral`` + 6 ``small`` park starts;
2026-12-09): 24 scenes = 12 single-object base layouts x 2 object-agnostic neutral start poses (no jitter, no pre-alignment
over the object).

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/build_small_neutral_starts.py

Run after build_small_layouts.py. Writes scenes/<layout>_neutral_{center,left,right}_p1/{scene.xml,objects.json} in the robot
package (the 6 ``park`` scenes reuse the existing base ``<layout>_p1`` folders) and renders/neutral_starts.png here.

The 4 neutral start poses come from the real small-objects teleop start distribution:
- park:           [  0,   0,   0,  0, 0, 0,   0]  (default park pose, z = 177 mm)
- neutral_center: [  0, -95, -65, 35, 0, 0, -50]  (median raised hover centered over desk, z = 68 mm)
- neutral_left:   [+32, -95, -65, 35, 0, 0, -50]  (raised hover left side of desk, z = 68 mm)
- neutral_right:  [-32, -95, -65, 35, 0, 0, -50]  (raised hover right side of desk, z = 68 mm)

Per scene: verifies no arm contact at start, observed state error < 1 deg, object movement < 1 mm, and scorer initialization.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tube_peg"))
import build_small_layouts as B  # noqa: E402
import small_objects as SO  # noqa: E402
from build_tube_starts import Arm  # noqa: E402

from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import RebotB601Sim  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import _SMALL_NEUTRAL_PAIRS, task_for  # noqa: E402

V1 = B.V1

NEUTRAL_POSES: dict[str, np.ndarray] = {
    "park":           np.array([  0.0,   0.0,   0.0,  0.0, 0.0, 0.0,   0.0]),
    "neutral_center": np.array([  0.0, -95.0, -65.0, 35.0, 0.0, 0.0, -50.0]),
    "neutral_left":   np.array([ 32.0, -95.0, -65.0, 35.0, 0.0, 0.0, -50.0]),
    "neutral_right":  np.array([-32.0, -95.0, -65.0, 35.0, 0.0, 0.0, -50.0]),
}


def main() -> None:
    robot_fields = dict(task_for("die_cup_left_p1").robot)
    zero = robot_fields["joint_zero_offset_deg"]
    cameras = {
        "wrist": MujocoCameraConfig(camera="wrist", height=480, width=640, fps=30),
        "top": MujocoCameraConfig(camera="ext", height=480, width=640, fps=30),
    }

    tiles, ok_all = [], True
    for base_key, p1, p2 in _SMALL_NEUTRAL_PAIRS:
        base = f"{base_key}_p1"
        spec = B.LAYOUTS[base]
        bodies = [b for b in spec if b != "note"]
        body = next(b for b in bodies if SO.kind_of(b) is not None)
        arm = Arm(V1.SCENES / base / "scene.xml", zero, bodies)
        xyz = arm.s.d.xpos[arm.s.m.body(body).id].copy()
        base_xml = (V1.SCENES / base / "scene.xml").read_text()
        base_meta = json.loads((V1.SCENES / base / "objects.json").read_text())

        for pose_key in (p1, p2):
            deg = NEUTRAL_POSES[pose_key]
            name = base if pose_key == "park" else base.replace("_p1", f"_{pose_key}_p1")
            tip, axis = arm.tip(deg)
            info = dict(
                start_deg=deg.tolist(),
                object=body,
                neutral_pose=pose_key,
                tip_to_object_mm=round(float(np.linalg.norm(tip - xyz)) * 1e3),
                tip_left_of_object_mm=round(float(tip[1] - xyz[1]) * 1e3),
                tip_height_mm=round(float(tip[2]) * 1e3),
                finger_tilt_deg=round(float(np.degrees(np.arccos(-axis[2])))),
                arm_contact_mm=arm.arm_contact_mm(deg),
            )
            if pose_key != "park":
                folder = V1.SCENES / name
                folder.mkdir(exist_ok=True)
                numeric = f'  <custom>\n    <numeric name="start_deg" data="{" ".join(str(v) for v in deg.tolist())}" />\n  </custom>\n</mujoco>'
                (folder / "scene.xml").write_text(
                    base_xml.replace(f'model="scene_{base}"', f'model="scene_{name}"').replace("</mujoco>", numeric)
                )

            robot = RebotB601Sim(
                RebotB601SimRobotConfig(
                    scene=name,
                    cameras=cameras,
                    auto_subtasks=True,
                    **{k: list(v) if isinstance(v, tuple) else v for k, v in robot_fields.items()},
                )
            )
            robot.connect()
            obs = robot.get_observation()
            state = np.array([obs[f"{n}.pos"] for n in robot.motor_names])
            moved = float(np.linalg.norm(robot.data.xpos[robot.model.body(body).id] - xyz))
            cursor = robot.subtask_scorer.poll()
            info.update(
                observed_state_error_deg=round(float(np.abs(state - deg).max()), 2),
                object_moved_mm=round(moved * 1e3, 2),
                first_subtask=task_for(name).eval_subtasks[cursor],
                reward_at_start=robot.subtask_scorer.reward,
            )
            ok = info["arm_contact_mm"] is None and info["observed_state_error_deg"] < 1.0 and moved < 1e-3
            ok_all &= ok
            lbl = f"{base_key} · {pose_key} ({info['tip_to_object_mm']}mm)"
            tiles += [(f"{lbl} [top]", obs["top"]), (f"{lbl} [wrist]", obs["wrist"])]
            robot.disconnect()
            print(f"{name:42s}: {'ok' if ok else 'FAILED'}  dist={info['tip_to_object_mm']}mm z={info['tip_height_mm']}mm err={info['observed_state_error_deg']}deg moved={info['object_moved_mm']}mm", flush=True)

            if pose_key != "park":
                meta = dict(
                    layout=name,
                    tier=task_for(name).tier,
                    note=f"{base_meta['note']}; arm starts {pose_key} ({base})",
                    generator="scripts/sim_builders/small_objects/build_small_neutral_starts.py",
                    objects=base_meta["objects"],
                    start=dict(level=pose_key, base=base, **info),
                )
                (folder / "objects.json").write_text(json.dumps(meta, indent=1) + "\n")

    out = HERE / "renders"
    out.mkdir(exist_ok=True)
    V1.sheet(tiles, out / "neutral_starts.png", cols=4, size=(480, 360))
    print(f"\nWrote {out / 'neutral_starts.png'} (all_ok={ok_all})")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
