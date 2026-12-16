"""Start levels of the 16 LEGO layouts (tasks.py tiers ``lego_near`` / ``lego_turned``; 2026-12-13):
each base scene also with the arm starting near its first target piece (``ontop``, ``close``, or ``midway``,
moving straight toward the piece at the real LEGO recordings' approach speed) and with the wrist turned 45 deg,
mirroring ``small_objects/build_small_starts.py``.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/lego/build_lego_starts.py

Run after ``build_lego_layouts.py``. Writes ``scenes/<layout>_{near,turned}_p1/{scene.xml,objects.json}`` in the
robot package and ``renders/starts.png`` here.

Recorded approach distribution comes from ``outputs/data/rebot_teleop_2026-12-13-lego-cut-v1-annotated-v1``
(every ``approach ...`` segment followed immediately by ``grasp ...`` in the same episode).
Per start: verifies zero arm contact at both ``start_deg`` and ``start_deg - start_vel * START_RUN_IN_S``,
no scene body (board, targets, distractors) displaced >= 1 mm by reset/run-in, and first observation within 1 deg.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tube_peg"))
import build_lego_layouts as B  # noqa: E402
import lego_objects as LO  # noqa: E402
from build_tube_starts import Arm  # noqa: E402

from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import GRIPPER_IDX, START_RUN_IN_S, RebotB601Sim  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import task_for  # noqa: E402

V1 = B.V1
DATA_ROOT = Path("outputs/data/rebot_teleop_2026-12-13-lego-cut-v1-annotated-v1")
WRIST_ROLL = 5
TURN_DEG = 45.0
SIDE_M = dict(ontop=0.0, close=0.045, midway=0.080)
MIDWAY_Z_M = 0.075
LEFT, RIGHT = 1.0, -1.0
PLAN = dict(
    near=(("ontop", LEFT), ("close", LEFT), ("midway", RIGHT), ("ontop", LEFT)),
    turned=(("midway", LEFT), ("ontop", LEFT), ("close", RIGHT), ("close", LEFT)),
)


def _family_of(base_name: str) -> str:
    # "lego_2x6_west_p1" -> "lego_2x6"
    parts = base_name.split("_")
    return f"{parts[0]}_{parts[1]}"


def recorded_approaches() -> list[np.ndarray]:
    """Return follower state trajectories (T, 7) for every 'approach ...' segment followed by 'grasp ...'."""
    df = pd.concat(
        [
            pd.read_parquet(f, columns=["index", "episode_index", "observation.state"])
            for f in sorted((DATA_ROOT / "data").rglob("*.parquet"))
        ]
    ).sort_values("index")
    states = np.stack(df["observation.state"].to_numpy())
    em = pd.read_parquet(DATA_ROOT / "meta/episode_metadata.parquet").sort_values(["episode_index", "segment_index"])
    segs: list[np.ndarray] = []
    rows = em.to_dict("records")
    for seg, nxt in zip(rows[:-1], rows[1:], strict=True):
        if (
            seg["episode_index"] == nxt["episode_index"]
            and str(seg["subtask"]).startswith("approach ")
            and str(nxt["subtask"]).startswith("grasp ")
        ):
            a, b = int(seg["from_index"]), int(seg["to_index"])
            if b - a >= 4:
                segs.append(states[a:b])
    assert segs, f"No approach->grasp segments found in {DATA_ROOT}"
    return segs


def main() -> None:
    names = sys.argv[1:] or list(B.LAYOUTS)
    segs = recorded_approaches()
    ends = np.stack([s[-1] for s in segs])
    robot_fields = dict(task_for("lego_2x6_west_p1").robot)
    zero = robot_fields["joint_zero_offset_deg"]
    cameras = {
        "wrist": MujocoCameraConfig(camera="wrist", height=480, width=640, fps=30),
        "top": MujocoCameraConfig(camera="ext", height=480, width=640, fps=30),
    }

    ref_base = "lego_2x6_west_p1"
    ref_bodies = [b for b in B.LAYOUTS[ref_base] if b != "note"]
    ref_arm = Arm(V1.SCENES / ref_base / "scene.xml", zero, ref_bodies)
    end_tips = np.stack([ref_arm.tip(e)[0] for e in ends])
    tilts = [float(np.degrees(np.arccos(-ref_arm.tip(e)[1][2]))) for e in ends]
    near_z = float(max(0.032, np.median(end_tips[:, 2])))
    grip = float(np.median(ends[:, GRIPPER_IDX]))
    print(
        f"lego approaches: {len(ends)} recorded ends, tip z median {np.median(end_tips[:, 2]) * 1e3:.0f} mm "
        f"(using near_z={near_z * 1e3:.0f} mm), gripper median {grip:.0f} deg, "
        f"finger tilt median {np.median(tilts):.0f} deg",
        flush=True,
    )

    speed_rows = []
    for seg in segs:
        tips = np.stack([ref_arm.tip(st)[0] for st in seg])
        dists = np.linalg.norm(tips[:-1] - np.array([tips[-1, 0], tips[-1, 1], 0.0]), axis=1)
        speeds = np.linalg.norm(np.diff(tips, axis=0), axis=1) * V1.FPS
        speed_rows.append(np.stack([dists, speeds], axis=1))
    speed_at = np.concatenate(speed_rows)

    tiles, ok_all = [], True
    seen_families: list[str] = []
    for base in names:
        spec = B.LAYOUTS[base]
        bodies = [b for b in spec if b != "note"]
        first_body = next(b for b in bodies if LO.is_target(b))
        fam = _family_of(base)
        number = seen_families.count(fam)
        seen_families.append(fam)

        arm = Arm(V1.SCENES / base / "scene.xml", zero, bodies)
        init_xpos = {b: arm.s.d.xpos[arm.s.m.body(b).id].copy() for b in bodies}
        xyz = init_xpos[first_body]
        lo = np.degrees(arm.s.limits[0][WRIST_ROLL]) - zero[WRIST_ROLL]
        hi = np.degrees(arm.s.limits[1][WRIST_ROLL]) - zero[WRIST_ROLL]

        starts, vels, seed = None, None, None
        order = np.argsort(np.linalg.norm(end_tips[:, :2] - xyz[:2], axis=1))
        for side_flip in (1.0, -1.0):
            for k in order:
                cand_starts, cand_vels, cand_sides = {}, {}, {}
                for level in ("near", "turned"):
                    dist, default_side = PLAN[level][number % 4]
                    side = default_side * side_flip
                    target_tip = np.array([
                        xyz[0],
                        xyz[1] + side * SIDE_M[dist],
                        MIDWAY_Z_M if dist == "midway" else near_z,
                    ])
                    deg = arm.move_tip(ends[k], target_tip)
                    deg[GRIPPER_IDX] = grip
                    tip = arm.tip(deg)[0]
                    if level == "turned":
                        deg[WRIST_ROLL] += TURN_DEG if deg[WRIST_ROLL] + TURN_DEG < hi else -TURN_DEG
                        deg = arm.move_tip(deg, tip)
                    away = xyz - arm.tip(deg)[0]
                    away_norm = max(float(np.linalg.norm(away)), 1e-4)
                    band = speed_at[np.abs(speed_at[:, 0] / away_norm - 1.0) < 0.25]
                    spd = float(np.median(band[:, 1])) if len(band) else 0.04
                    vel = np.append(arm.joint_vel(deg, spd * away / away_norm), 0.0)
                    if (
                        lo < deg[WRIST_ROLL] < hi
                        and np.linalg.norm(arm.tip(deg)[0] - target_tip) < 1.5e-3
                        and arm.arm_contact_mm(deg) is None
                        and arm.arm_contact_mm(deg - vel * START_RUN_IN_S) is None
                    ):
                        cand_starts[level] = deg.round(2)
                        cand_vels[level] = vel.round(2)
                        cand_sides[level] = (dist, side)
                if len(cand_starts) == 2:
                    starts, vels = cand_starts, cand_vels
                    seed = dict(
                        recorded_state=ends[k].round(1).tolist(),
                        recorded_tip_to_object_xy_mm=round(float(np.linalg.norm(end_tips[k, :2] - xyz[:2])) * 1e3, 1),
                        sides=cand_sides,
                    )
                    break
            if starts is not None:
                break
        assert starts is not None and vels is not None and seed is not None, f"{base}: no collision-free start pose found"

        base_xml = (V1.SCENES / base / "scene.xml").read_text()
        base_meta = json.loads((V1.SCENES / base / "objects.json").read_text())
        for level, deg in {"home": np.zeros(7), **starts}.items():
            name = base if level == "home" else base.replace("_p1", f"_{level}_p1")
            tip, axis = arm.tip(deg)
            extra_level = {}
            if level != "home":
                dist, side_val = seed["sides"][level]
                extra_level = dict(
                    distance=dist,
                    side="none" if dist == "ontop" else ("left" if side_val > 0 else "right"),
                    start_vel=vels[level].tolist(),
                    tip_speed_mm_s=round(float(np.linalg.norm(arm.tip_vel(deg, vels[level]))) * 1e3),
                )
            info = dict(
                start_deg=deg.tolist(),
                object=first_body,
                **extra_level,
                tip_to_object_mm=round(float(np.linalg.norm(tip - xyz)) * 1e3),
                tip_left_of_object_mm=round(float(tip[1] - xyz[1]) * 1e3),
                tip_height_mm=round(float(tip[2]) * 1e3),
                finger_tilt_deg=round(float(np.degrees(np.arccos(-axis[2])))),
                arm_contact_mm=arm.arm_contact_mm(deg),
            )
            if level != "home":
                folder = V1.SCENES / name
                folder.mkdir(exist_ok=True)
                numeric = (
                    f'  <custom>\n'
                    f'    <numeric name="start_deg" data="{" ".join(str(v) for v in deg.tolist())}" />\n'
                    f'    <numeric name="start_vel" data="{" ".join(str(v) for v in vels[level].tolist())}" />\n'
                    f'  </custom>\n</mujoco>'
                )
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
            max_moved = max(
                float(np.linalg.norm(robot.data.xpos[robot.model.body(b).id] - init_xpos[b]))
                for b in bodies
            )
            cursor = robot.subtask_scorer.poll()
            info.update(
                observed_state_error_deg=round(float(np.abs(state - deg).max()), 2),
                observed_vel=[round(obs[f"{n}.vel"], 1) for n in robot.motor_names],
                max_body_moved_mm=round(max_moved * 1e3, 2),
                first_subtask=task_for(name).eval_subtasks[cursor],
                reward_at_start=robot.subtask_scorer.reward,
            )
            ok = info["arm_contact_mm"] is None and info["observed_state_error_deg"] < 1.0 and max_moved < 1e-3
            ok_all &= ok or level == "home"
            tiles += [(f"{name} ({cam})", obs[cam]) for cam in ("top", "wrist")]
            robot.disconnect()
            print(
                f"{name:34s}: {'reference' if level == 'home' else ('ok' if ok else 'FAILED')}  "
                f"dist={info['tip_to_object_mm']}mm z={info['tip_height_mm']}mm "
                f"err={info['observed_state_error_deg']}deg moved={info['max_body_moved_mm']}mm "
                f"subtask={info['first_subtask']!r}",
                flush=True,
            )
            if level != "home":
                seed_clean = {k: v for k, v in seed.items() if k != "sides"}
                meta = dict(
                    layout=name,
                    tier=task_for(name).tier,
                    task=task_for(name).task,
                    eval_subtasks=list(task_for(name).eval_subtasks),
                    note=f"{base_meta['note']}; arm starts {level} ({base})",
                    generator="scripts/sim_builders/lego/build_lego_starts.py",
                    objects=base_meta["objects"],
                    placements=base_meta["placements"],
                    start=dict(level=level, base=base, **info, near_from=seed_clean),
                )
                (folder / "objects.json").write_text(json.dumps(meta, indent=1) + "\n")

    if not sys.argv[1:]:
        out = HERE / "renders"
        out.mkdir(exist_ok=True)
        V1.sheet(tiles, out / "starts.png", cols=6, size=(480, 360))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
