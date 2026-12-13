"""Build and verify the LEGO sim environments on the twin desk (tasks.py tier ``lego``).

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/lego/build_lego_layouts.py

Writes ``scenes/<layout>/scene.xml`` and ``objects.json`` inside ``lerobot/src/lerobot/robots/rebot_b601_sim/scenes/``,
plus overview sheets and solution videos under ``lerobot/scripts/sim_builders/lego/renders/``.

Per layout:
1. Moves the ``ext`` (top) camera closer (~37 cm above desk, tilted ~12 deg toward the robot)
   to match the closer gooseneck top-camera framing of the 2026-12-12 ``lego-v1`` recordings.
2. Runs a 1 s physics settle check (< 1 mm max drift).
3. Runs scripted top-pinch pick-and-place + **physical stud-grid insertion** of every white
   LEGO piece onto the 8x16 green board with the task's scorer polled every control tick;
   passes when ``scorer.reward == 1.0`` AND every brick seats flush onto the studs
   (``seat_z_mm < 0.8 mm``, i.e. dropped past the 1.85 mm stud domes onto the 3.2 mm plate).

Frame: x toward the far edge / top camera, y to the robot's left. Poses are (x, y, yaw_deg).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "small_objects"))
sys.path.insert(0, str(HERE))
import lego_objects as LO  # noqa: E402
import verify_small_objects as V  # noqa: E402

from lerobot.robots.rebot_b601_sim.tasks import task_for  # noqa: E402

V1 = V.V1
VT = V.VT

# Closer top camera matching lego-v1_20261212_* gooseneck framing:
# pos=(0.45, 0.0, 0.37), tilted ~12 deg toward robot (-x) so the 8x16 board spans ~30% of frame height.
# Built from the twin ext camera basis (world +x -> image down, +y -> image right) tilted 12 deg toward -x:
def _closer_ext_camera_line() -> str:
    tilt = np.radians(12.0)
    # Camera axes in world frame: right = -y? Wait: verify against twin ext quat (0.696789 0.120356 0.120356 0.696789)
    # Twin ext has R = Rz(+90 deg) @ Rx(+19.6 deg): camera +x = +y, camera +y = -x*cos + z*sin, camera +z = +x*sin + z*cos
    # At tilt = 12 deg: q = q_z(+90 deg) * q_x(+12 deg)
    c45, s45 = np.cos(np.pi / 4), np.sin(np.pi / 4)
    ct, st = np.cos(tilt / 2), np.sin(tilt / 2)
    # Hamilton product (c45, 0, 0, s45) * (ct, st, 0, 0)
    q = (c45 * ct, c45 * st, s45 * st, s45 * ct)
    q_str = " ".join(f"{x:.6f}" for x in q)
    return f'    <camera name="ext" pos="0.44000 0.0 0.37000" quat="{q_str}" fovy="60.730" />\n'


# Non-overlapping stud-grid insertion slots on the 8x16 green board (ix_start, iy_start), avoiding the yellow corner (14..15, 0..1)
GRID_SLOTS: tuple[tuple[int, int], ...] = (
    (2, 5),   # slot 0: upper-left band, fits up to 2x6 (ix 2..7, iy 5..6)
    (9, 5),   # slot 1: lower-left band, fits up to 2x6 (ix 9..14, iy 5..6)
    (2, 1),   # slot 2: upper-right band, fits up to 2x6 (ix 2..7, iy 1..2)
    (9, 2),   # slot 3: lower-middle band, fits up to 2x4 (ix 9..12, iy 2..3), clear of yellow corner
)

LAYOUTS: dict[str, dict] = {
    "lego_single_2x4_p1": dict(
        note="single white 2x4 brick left of the green board",
        lego_board=(0.35, -0.04, 0),
        lego_white_2x4=(0.38, 0.14, 15),
    ),
    "lego_single_2x6_p1": dict(
        note="single white 2x6 brick right of the green board",
        lego_board=(0.35, 0.04, 0),
        lego_white_2x6=(0.38, -0.14, -10),
    ),
    "lego_single_2x2_p1": dict(
        note="single white 2x2 brick near the green board",
        lego_board=(0.34, 0.02, 0),
        lego_white_2x2=(0.40, -0.11, 35),
    ),
    "lego_white_three_p1": dict(
        note="three white bricks (2x6, 2x4, 2x2) around the green board, no distractors",
        lego_board=(0.35, 0.00, 0),
        lego_white_2x6=(0.38, -0.14, -15),
        lego_white_2x4=(0.37, 0.14, 20),
        lego_white_2x2=(0.43, 0.08, 40),
    ),
    "lego_clutter_simple_p1": dict(
        note="two white bricks (2x6, 2x2) with six coloured LEGO distractors around the green board",
        lego_board=(0.35, 0.02, 0),
        lego_white_2x6=(0.37, -0.13, -12),
        lego_white_2x2=(0.39, 0.16, 25),
        lego_dist_dark_brown_2x4=(0.34, 0.12, 5),
        lego_dist_grey_2x4=(0.31, -0.13, 25),
        lego_dist_green_2x4=(0.30, -0.06, -5),
        lego_dist_tan_2x4=(0.42, -0.18, 70),
        lego_dist_brown_2x2=(0.42, 0.11, 10),
        lego_dist_orange_corner=(0.28, 0.08, -20),
    ),
    "lego_clutter_full_p1": dict(
        note="four white pieces (2x6, 2x4, 2x2, L-corner) with coloured distractors replicating lego-v1",
        lego_board=(0.35, 0.03, 0),
        lego_white_2x6=(0.38, -0.13, -15),
        lego_white_2x4=(0.32, 0.16, 5),
        lego_white_2x2=(0.42, -0.07, 45),
        lego_white_corner=(0.36, 0.13, -10),
        lego_dist_dark_brown_2x4=(0.35, -0.05, 0),
        lego_dist_dark_brown_2x4_2=(0.39, 0.14, 8),
        lego_dist_grey_2x4=(0.31, -0.14, 20),
        lego_dist_grey_2x4_2=(0.31, 0.10, -45),
        lego_dist_green_2x4=(0.31, -0.08, -5),
        lego_dist_green_2x4_2=(0.26, -0.06, 10),
        lego_dist_tan_2x4=(0.35, -0.11, 75),
        lego_dist_brown_2x2=(0.36, -0.19, 15),
        lego_dist_brown_2x2_2=(0.41, 0.10, -20),
        lego_dist_grey_2x2=(0.37, 0.19, 30),
        lego_dist_orange_corner=(0.27, 0.07, 15),
        lego_dist_red_tile_2x6=(0.45, 0.02, 85),
    ),
}


def run_lego_moves(folder: Path, all_bodies: list[str], target_bodies: list[str], poll=None, video: Path | None = None, robot=None):
    """Scripted top-pinch pick, align to 8 mm stud grid, and press-insert every white LEGO piece onto ``lego_board``."""
    scene = V1.Scene(folder / "scene.xml", all_bodies, robot)
    m, d = scene.m, scene.d
    pinch = V.Pinch(folder, all_bodies)
    fingers = [m.actuator("joint_left").id, m.actuator("joint_right").id]
    m.actuator_forcerange[fingers] = (-V.CAP_N, V.CAP_N)
    renderer = mujoco.Renderer(m, 480, 640) if video is not None else None
    writer = imageio.get_writer(video, fps=V1.FPS) if video is not None else None
    tick = poll(m, d) if poll is not None else None
    ge = m.body("gripper_end").id
    force: list[float] = []

    def go(q, grip_deg: float, seconds: float):
        start = d.ctrl.copy()
        goal = np.concatenate([q, [grip_deg / VT.GRIPPER_DEG_OPEN * VT.SLIDE_OPEN] * 2])
        n = int(seconds / VT.DT)
        for i in range(n):
            d.ctrl[:] = start + (goal - start) * min(1.0, (i + 1) / (0.8 * n))
            mujoco.mj_step(m, d)
            if tick is not None and i % V1.SUBSTEPS == 0:
                tick()
            force.append(float(np.abs(d.actuator_force[fingers]).max()))
            if writer is not None and i % V1.SUBSTEPS == 0:
                shots = []
                for cam in ("ext", "wrist"):
                    renderer.update_scene(d, cam)
                    shots.append(renderer.render().copy())
                writer.append_data(np.hstack(shots))

    bias = np.zeros(3)

    def reach(xy, z: float, closing, grip_deg: float, seconds: float):
        q = pinch(np.asarray(xy) + bias[:2], z + bias[2], closing)
        assert q is not None, f"IK failed at xy={xy}, z={z}"
        go(q, grip_deg, seconds)

    def fix(xy, z: float, closing, grip_deg: float):
        bias[:] += np.array([*xy, z]) - d.xpos[ge] - scene.tip_len * (d.xmat[ge].reshape(3, 3) @ scene.approach)
        reach(xy, z, closing, grip_deg, 0.6)

    for _ in range(int(0.5 / VT.DT)):
        mujoco.mj_step(m, d)

    board_id = m.body("lego_board").id
    rows = []
    for idx, bname in enumerate(target_bodies):
        bid = m.body(bname).id
        _, _, shape = LO.parse_piece_name(bname)
        nx, ny, plates, _, _ = LO.SHAPES[shape]
        ix0, iy0 = GRID_SLOTS[idx % len(GRID_SLOTS)]
        slot_at = LO.slot_xy(ix0, iy0, nx, ny)
        slot_yaw_deg = 0.0

        board_xy0 = d.xpos[board_id][:2].copy()
        xy0 = d.xpos[bid][:2].copy()
        z0 = float(d.xpos[bid][2])
        Rb = d.xmat[board_id].reshape(3, 3)
        goal_xy = (d.xpos[board_id] + Rb @ np.array([slot_at[0], slot_at[1], 0.0]))[:2]
        grasp_z = 0.003
        # Hover just above studs (BOARD_H + 1.85 mm stud + brick height), then press cleanly down to seat flush on plate
        hover_z = float(d.xpos[board_id][2]) + LO.BOARD_H + 0.012
        insert_z = float(d.xpos[board_id][2]) + LO.BOARD_H + 0.003
        carry_z = V.CARRY_Z

        plan = None
        for sign in (1.0, -1.0):
            a0 = V.yaw_of(d, bid) + np.pi / 2
            close0 = sign * np.array([np.cos(a0), np.sin(a0), 0.0])
            a1 = V.yaw_of(d, board_id) + np.radians(slot_yaw_deg) + np.pi / 2
            close1 = sign * np.array([np.cos(a1), np.sin(a1), 0.0])
            pinch.last = None
            qs = [
                pinch(xy0, carry_z, close0),
                pinch(xy0, grasp_z, close0),
                pinch(goal_xy, carry_z, close1),
                pinch(goal_xy, insert_z, close1),
            ]
            if all(q is not None for q in qs):
                plan = (close0, close1)
                break
        assert plan is not None, f"no top pinch plan for {bname}"
        close0, close1 = plan

        pinch.last = None
        bias[:] = 0.0
        reach(xy0, carry_z, close0, V.OPEN_DEG, 1.6)
        fix(xy0, carry_z, close0, V.OPEN_DEG)
        reach(xy0, grasp_z, close0, V.OPEN_DEG, 0.9)
        reach(xy0, grasp_z, close0, V.CLOSE_DEG, 0.7)
        k0 = len(force)
        reach(xy0, grasp_z, close0, V.CLOSE_DEG, 0.3)
        reach(xy0, carry_z, close0, V.CLOSE_DEG, 0.9)
        lift = float(d.xpos[bid][2]) - z0
        hold_force = float(np.median(force[k0:]))
        reach(goal_xy, carry_z, close1, V.CLOSE_DEG, 1.6)
        fix(goal_xy, carry_z, close1, V.CLOSE_DEG)
        held = float(d.xpos[bid][2]) - z0 > 0.01
        off = d.xpos[bid][:2] - goal_xy if held else np.zeros(2)
        tip_xy = goal_xy - off
        # Align brick precisely over the target stud grid, then lower smoothly onto the studs
        reach(tip_xy, hover_z, close1, V.CLOSE_DEG, 0.8)
        for z in np.linspace(hover_z, insert_z, 4)[1:]:
            reach(tip_xy, float(z), close1, V.CLOSE_DEG, 0.35)
        reach(tip_xy, insert_z, close1, V.OPEN_DEG, 0.6)
        reach(tip_xy, carry_z, close1, V.OPEN_DEG, 0.8)
        # Hold briefly so INSIDE_HOLD_S (0.5 s) completes cleanly
        reach(tip_xy, carry_z, close1, V.OPEN_DEG, 0.7)

        rel = d.xmat[board_id].reshape(3, 3).T @ (d.xpos[bid] - d.xpos[board_id])
        expected_z = LO.BOARD_H + plates * LO.PLATE_H / 2.0
        seat_z_mm = (float(rel[2]) - expected_z) * 1e3
        grid_err_mm = float(np.linalg.norm(rel[:2] - np.array(slot_at))) * 1e3
        rows.append(
            dict(
                body=bname,
                lift_mm=round(lift * 1e3, 1),
                hold_force_N=round(hold_force, 1),
                rel_mm=(rel * 1e3).round(2).tolist(),
                goal_mm=[round(v * 1e3, 2) for v in slot_at],
                seat_z_mm=round(seat_z_mm, 2),
                grid_err_mm=round(grid_err_mm, 2),
                board_moved_mm=round(float(np.linalg.norm(d.xpos[board_id][:2] - board_xy0)) * 1e3, 1),
            )
        )

    if renderer is not None:
        renderer.close()
    if writer is not None:
        writer.close()
    return rows


def scorer_poll(name: str):
    made = {}

    def poll(model, data):
        made["scorer"] = task_for(name).scorer(model, data, lambda: 0.0)
        return made["scorer"].poll

    return poll, made


def main():
    names = sys.argv[1:] or list(LAYOUTS)
    twin = V1.TwinText()
    ext_cam = _closer_ext_camera_line()
    tiles, ok_all = [], True
    out = HERE / "renders"
    (out / "solutions").mkdir(parents=True, exist_ok=True)
    for name in names:
        spec = LAYOUTS[name]
        bodies = [b for b in spec if b != "note"]
        targets = [b for b in bodies if LO.is_target(b)]
        twin.bodies.update({b: LO.body_xml(b) for b in bodies})
        poses = {
            b: (np.array([spec[b][0], spec[b][1], 0.0005 + LO.rest_z(b)]), V1.quat_z(np.radians(spec[b][2])))
            for b in bodies
        }
        twin.pose.update(poses)
        folder = V1.SCENES / name
        folder.mkdir(exist_ok=True)
        xml = twin.scene_xml(f"scene_{name}", bodies, poses)
        xml = re.sub(r'    <camera name="ext"[^\n]*\n', ext_cam, xml, count=1)
        (folder / "scene.xml").write_text(xml)
        settle = V1.settle(folder, bodies)
        poll, made = scorer_poll(name)
        rows = run_lego_moves(
            folder,
            bodies,
            targets,
            poll=poll,
            video=out / "solutions" / f"{name}.mp4",
            robot=dict(base_flex=dict(task_for(name).robot)["base_flex"]),
        )
        scorer = made["scorer"]
        seated_ok = all(abs(r["seat_z_mm"]) < 0.8 and r["grid_err_mm"] < 2.5 for r in rows)
        ok = settle["max_moved_mm"] < 1.0 and scorer.reward == 1.0 and seated_ok
        ok_all &= ok
        meta = dict(
            layout=name,
            tier="lego",
            note=spec["note"],
            generator="scripts/sim_builders/lego/build_lego_layouts.py",
            objects={b: dict(xy=list(spec[b][:2]), yaw_deg=spec[b][2]) for b in bodies},
            checks=dict(
                settle=settle,
                scripted_moves=rows,
                scorer=dict(reward=scorer.reward, events=scorer.events, **scorer.extra()),
            ),
        )
        (folder / "objects.json").write_text(json.dumps(meta, indent=1, default=float) + "\n")
        print(
            f"{name}: {'ok' if ok else 'FAILED'}  settle {settle['max_moved_mm']} mm  "
            f"seat_z mm {[r['seat_z_mm'] for r in rows]}  grid_err mm {[r['grid_err_mm'] for r in rows]}  "
            f"board moved mm {[r['board_moved_mm'] for r in rows]}  reward {scorer.reward}",
            flush=True,
        )
        tiles += [(f"{name} ({cam})", img) for cam, img in V1.render(folder).items()]
    if not sys.argv[1:]:
        V1.sheet(tiles, out / "layouts.png", cols=2, size=(640, 480))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
