"""Build and verify the 16 base LEGO sim environments on the twin desk (tasks.py tier ``lego``).
The near / wrist-turned start levels (tiers ``lego_near`` / ``lego_turned``) are built afterwards by ``build_lego_starts.py``.

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/lego/build_lego_layouts.py

Writes ``scenes/<layout>_p1/{scene.xml,objects.json}`` inside ``lerobot/src/lerobot/robots/rebot_b601_sim/scenes/``,
plus overview sheet ``renders/layouts.png`` and scripted solution videos ``renders/solutions/<layout>_p1.mp4``.

Per layout:
1. Uses the closer gooseneck ``ext`` (top) camera (~37 cm above desk, tilted 12 deg toward the robot)
   matching the 2026-12-13 ``lego-v1`` recordings, and embeds per-piece target slot markers on ``lego_board``
   at the exact ``annotation_rubric.md`` section 2.1 ``(x1, y1)-(x2, y2)`` stud coordinates (with ``(0, 0)``
   at the glued yellow 2x2 L-corner).
2. Runs a 1 s physics settle check (< 1 mm max drift across board, target bricks, and distractors).
3. Runs scripted top-pinch pick, stud-grid alignment, release, and closed-gripper plunger ``push in``
   (including 2nd-layer brick-on-brick stacking) while polling both ``LegoBoardScorer`` and ``StepReward``
   every control tick; passes only when ``scorer.reward == 1.0``, ``step_reward.success`` is True, final
   subtask cursor reaches ``return home``, and every brick is seated flush (``|seat_z_mm| < 0.8 mm``,
   ``grid_err_mm < 2.0 mm``).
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

from lerobot.robots.rebot_b601_sim.lego_task import LegoPlacement  # noqa: E402
from lerobot.robots.rebot_b601_sim.rewards import StepReward  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import task_for  # noqa: E402

V1 = V.V1
VT = V.VT
CARRY_Z = 0.072
OPEN_NARROW_DEG = -90.0
OPEN_WIDE_DEG = -180.0


def _closer_ext_camera_line() -> str:
    """Far-desk gooseneck top camera matching real lego2..lego5 & rebot_val framing."""
    tilt = np.radians(30.5)
    c45, s45 = np.cos(np.pi / 4), np.sin(np.pi / 4)
    ct, st = np.cos(tilt / 2), np.sin(tilt / 2)
    q = (c45 * ct, c45 * st, s45 * st, s45 * ct)
    q_str = " ".join(f"{x:.6f}" for x in q)
    return f'    <camera name="ext" pos="0.56000 0.00000 0.32500" quat="{q_str}" fovy="60.730" />\n'


# 16 base layouts = 4 families x 4 configurations on the horizontal +90 deg green board (yellow (0, 0) L-corner at northeast / top-right).
# World frame: +x away from robot (south/down in top view), -x toward robot (north/up in top view),
# +y robot's left (east/right in top view), -y robot's right (west/left in top view).
LAYOUTS: dict[str, dict] = {
    # --- Family 1: 2x6 long bricks + 2nd-layer stacking ---
    "lego_2x6_west_p1": dict(
        note="white 2x6 west of horizontal green board (+90) -> (9, 4)-(14, 5)",
        lego_board=(0.38, 0.02, 90),
        lego_white_2x6=(0.38, -0.13, -12),
    ),
    "lego_2x6_east_p1": dict(
        note="white 2x6 east of horizontal green board (+90) -> (1, 4)-(6, 5)",
        lego_board=(0.38, -0.02, 90),
        lego_white_2x6=(0.38, 0.13, 15),
    ),
    "lego_2x6_across_p1": dict(
        note="white 2x6 west of horizontal green board (+90) -> north-south (12, 1)-(13, 6)",
        lego_board=(0.38, 0.02, 90),
        lego_white_2x6=(0.38, -0.13, -12),
    ),
    "lego_2x6_stack_p1": dict(
        note="white 2x6 -> (5, 4)-(10, 5), then light blue 2x4 stacked -> (6, 4)-(9, 5) on top of white 2x6",
        lego_board=(0.38, 0.00, 90),
        lego_white_2x6=(0.38, -0.13, -10),
        lego_light_blue_2x4=(0.38, 0.13, 15),
    ),
    # --- Family 2: coloured & white 2x4 bricks + 3-piece clutter stacking ---
    "lego_2x4_white_p1": dict(
        note="white 2x4 east of horizontal green board (+90) -> (2, 3)-(5, 4)",
        lego_board=(0.38, -0.02, 90),
        lego_white_2x4=(0.38, 0.13, 15),
    ),
    "lego_2x4_blue_p1": dict(
        note="light blue 2x4 east of horizontal green board (+90) with wide grip & coloured distractors -> (2, 2)-(3, 5)",
        lego_board=(0.38, -0.02, 90),
        lego_light_blue_2x4=(0.38, 0.12, 10),
        lego_dist_dark_brown_2x4=(0.34, -0.14, 10),
        lego_dist_green_2x4=(0.41, -0.14, -20),
        lego_dist_tan_2x2=(0.30, 0.14, 25),
        lego_dist_orange_corner=(0.30, -0.08, -15),
    ),
    "lego_2x4_brown_p1": dict(
        note="brown 2x4 west of horizontal green board (+90) -> (10, 3)-(13, 4)",
        lego_board=(0.38, 0.02, 90),
        lego_brown_2x4=(0.38, -0.13, -15),
    ),
    "lego_2x4_clutter_p1": dict(
        note="white 2x6 -> (12, 1)-(13, 6), brown 2x4 -> (2, 4)-(5, 5), white 2x2 stacked on brown 2x4 in clutter",
        lego_board=(0.38, 0.00, 90),
        lego_white_2x6=(0.39, -0.13, -12),
        lego_brown_2x4=(0.35, 0.13, 10),
        lego_white_2x2=(0.42, 0.12, 30),
        lego_dist_green_2x4=(0.31, -0.13, 18),
        lego_dist_grey_2x4=(0.45, -0.10, 65),
        lego_dist_tan_2x4=(0.29, 0.10, -35),
        lego_dist_yellow_2x2=(0.34, -0.19, 5),
        lego_dist_red_tile_2x6=(0.46, 0.01, 2),
    ),
    # --- Family 3: symmetric 2x2 squares + duplicate-disambiguated 2x2 tower ---
    "lego_2x2_east_p1": dict(
        note="white 2x2 east of horizontal green board (+90) -> (3, 3)-(4, 4)",
        lego_board=(0.38, -0.02, 90),
        lego_white_2x2=(0.38, 0.11, 30),
    ),
    "lego_2x2_west_p1": dict(
        note="light blue 2x2 west of horizontal green board (+90) with distractors -> (11, 4)-(12, 5)",
        lego_board=(0.38, 0.02, 90),
        lego_light_blue_2x2=(0.38, -0.12, -20),
        lego_dist_brown_2x4=(0.36, 0.14, 12),
        lego_dist_tan_2x4=(0.44, -0.12, 15),
        lego_dist_green_2x2=(0.31, -0.11, 10),
    ),
    "lego_2x2_across_p1": dict(
        note="brown 2x2 north of horizontal green board (+90) -> (7, 3)-(8, 4)",
        lego_board=(0.38, 0.00, 90),
        lego_brown_2x2=(0.30, 0.00, 25),
    ),
    "lego_2x2_tower_p1": dict(
        note="two duplicate white 2x2 bricks (west then east of green board) stacked at (7, 3)-(8, 4)",
        lego_board=(0.38, 0.00, 90),
        lego_white_2x2=(0.38, -0.12, 20),
        lego_white_2x2_2=(0.38, 0.12, -15),
    ),
    # --- Family 4: special shapes (2x2 corner, tan 2x3, white 1x6) + 4-piece full clutter build ---
    "lego_special_corner_p1": dict(
        note="white 2x2 corner east of horizontal green board (+90) -> (3, 3)-(4, 4) open southeast",
        lego_board=(0.38, -0.02, 90),
        lego_white_corner=(0.37, 0.11, -10),
    ),
    "lego_special_2x3_p1": dict(
        note="tan 2x3 west of horizontal green board (+90) -> (10, 3)-(12, 4)",
        lego_board=(0.38, 0.02, 90),
        lego_tan_2x3=(0.38, -0.12, 15),
    ),
    "lego_special_1x6_p1": dict(
        note="white 1x6 east of horizontal green board (+90) -> (3, 3)-(8, 3)",
        lego_board=(0.38, -0.02, 90),
        lego_white_1x6=(0.38, 0.13, -10),
    ),
    "lego_special_four_p1": dict(
        note="four pieces (white 2x6, green 2x4, white 2x2, white 2x2 corner) in full LEGO clutter",
        lego_board=(0.38, 0.00, 90),
        lego_white_2x6=(0.39, -0.13, -15),
        lego_green_2x4=(0.34, 0.13, 10),
        lego_white_2x2=(0.30, -0.03, 40),
        lego_white_corner=(0.41, 0.13, -10),
        lego_dist_dark_brown_2x4=(0.32, -0.14, 20),
        lego_dist_grey_2x4=(0.29, 0.09, -40),
        lego_dist_tan_2x4=(0.45, -0.14, 15),
        lego_dist_brown_2x2=(0.36, -0.19, 15),
        lego_dist_light_blue_2x2=(0.45, 0.09, -20),
        lego_dist_grey_2x2=(0.37, 0.19, 30),
        lego_dist_orange_corner=(0.29, -0.09, 15),
        lego_dist_red_tile_2x6=(0.46, 0.00, 2),
    ),
}


def _target_markers(placements: tuple[LegoPlacement, ...]) -> list[tuple[str, float, float, float]]:
    markers = []
    for p in placements:
        parsed = LO.parse_piece_name(p.body)
        assert parsed is not None
        _, _, shape = parsed
        assert LO.piece_label(p.body) == p.piece, f"{p.body}: label {LO.piece_label(p.body)!r} != {p.piece!r}"
        sx, sy, ez, syaw_deg = LO.span_slot(*p.span, shape, open_xy=p.open_xy, layer=p.layer)
        sx2, sy2, ez2, syaw_rad, _ = p.slot_geometry()
        assert np.allclose([sx, sy, ez, np.radians(syaw_deg)], [sx2, sy2, ez2, syaw_rad], atol=1e-6)
        markers.append((f"{p.body}_target", sx, sy, ez))
    return markers


def run_lego_moves(
    folder: Path,
    all_bodies: list[str],
    placements: tuple[LegoPlacement, ...],
    poll=None,
    video: Path | None = None,
    robot=None,
) -> tuple[list[dict], dict]:
    """Scripted 5-step execution per piece: approach/grasp, move onto (x1, y1)-(x2, y2), release, and plunger push in."""
    scene = V1.Scene(folder / "scene.xml", all_bodies, robot)
    m, d = scene.m, scene.d
    pinch = V.Pinch(folder, all_bodies)
    fingers = [m.actuator("joint_left").id, m.actuator("joint_right").id]
    m.actuator_forcerange[fingers] = (-V.CAP_N, V.CAP_N)
    renderer = mujoco.Renderer(m, 480, 640) if video is not None else None
    writer = imageio.get_writer(video, fps=V1.FPS) if video is not None else None
    ge = m.body("gripper_end").id
    force: list[float] = []

    for _ in range(int(0.5 / VT.DT)):
        mujoco.mj_step(m, d)

    tick = poll(m, d) if poll is not None else None
    sr = StepReward(m, d, V1.FPS)

    def go(q, grip_deg: float, seconds: float):
        start = d.ctrl.copy()
        goal = np.concatenate([q, [grip_deg / VT.GRIPPER_DEG_OPEN * VT.SLIDE_OPEN] * 2])
        n = int(seconds / VT.DT)
        for i in range(n):
            d.ctrl[:] = start + (goal - start) * min(1.0, (i + 1) / (0.8 * n))
            mujoco.mj_step(m, d)
            if i % V1.SUBSTEPS == 0:
                if tick is not None:
                    tick()
                sr.step()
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
        reach(xy, z, closing, grip_deg, 0.5)

    board_id = m.body("lego_board").id
    rows = []
    for p in placements:
        bname = p.body
        bid = m.body(bname).id
        _, _, shape = LO.parse_piece_name(bname)
        nx, ny, plates, _, _ = LO.SHAPES[shape]
        slot_x, slot_y, expected_z, slot_yaw_rad, _ = p.slot_geometry()

        board_xy0 = d.xpos[board_id][:2].copy()
        xy0 = d.xpos[bid][:2].copy()
        z0 = float(d.xpos[bid][2])
        Rb = d.xmat[board_id].reshape(3, 3)
        goal_xy = (d.xpos[board_id] + Rb @ np.array([slot_x, slot_y, 0.0]))[:2]

        grasp_z = 0.003
        layer_floor_z = float(d.xpos[board_id][2]) + LO.BOARD_H + (p.layer - 1) * LO.BRICK_H
        layer_top_z = layer_floor_z + plates * LO.PLATE_H
        hover_z = layer_floor_z + 0.015
        place_z = layer_floor_z + 0.0035
        release_clear_z = layer_top_z + 0.018
        push_z = layer_top_z - 0.0015
        carry_z = max(CARRY_Z, layer_top_z + 0.045)

        is_wide = p.grip_mode == "wide"
        open_deg = OPEN_WIDE_DEG if is_wide else OPEN_NARROW_DEG
        axis_offset = 0.0 if is_wide else np.pi / 2.0
        candidates = []
        for sign0 in (1.0, -1.0):
            a0 = V.yaw_of(d, bid) + axis_offset
            close0 = sign0 * np.array([np.cos(a0), np.sin(a0), 0.0])
            # Non-corner bricks are 180-deg symmetric, so either jaw polarity places onto the exact same studs;
            # corner bricks have a unique notch orientation so jaw polarity must stay consistent from grasp to place.
            sign1_opts = (sign0,) if p.is_corner else (1.0, -1.0)
            for sign1 in sign1_opts:
                a1 = V.yaw_of(d, board_id) + slot_yaw_rad + axis_offset
                close1 = sign1 * np.array([np.cos(a1), np.sin(a1), 0.0])
                candidates.append((float(close0 @ close1), close0, close1, a1 - axis_offset))
        # Prefer smallest wrist rotation between grasp and placement
        candidates.sort(key=lambda item: -item[0])
        plan = None
        for _, close0, close1, brick_yaw in candidates:
            pinch.last = None
            qs = [
                pinch(xy0, carry_z, close0),
                pinch(xy0, grasp_z, close0),
                pinch(goal_xy, carry_z, close1),
                pinch(goal_xy, place_z, close1),
                pinch(goal_xy, push_z, close1),
            ]
            if all(q is not None for q in qs):
                plan = (close0, close1, brick_yaw)
                break
        assert plan is not None, f"no top pinch plan for {bname} -> {p.span}"
        close0, close1, brick_world_yaw = plan

        # 1-2. Approach & grasp
        pinch.last = None
        bias[:] = 0.0
        reach(xy0, carry_z, close0, open_deg, 1.4)
        fix(xy0, carry_z, close0, open_deg)
        reach(xy0, grasp_z, close0, open_deg, 0.8)
        reach(xy0, grasp_z, close0, V.CLOSE_DEG, 0.6)
        k0 = len(force)
        reach(xy0, grasp_z, close0, V.CLOSE_DEG, 0.25)
        reach(xy0, carry_z, close0, V.CLOSE_DEG, 0.8)
        lift = float(d.xpos[bid][2]) - z0
        hold_force = float(np.median(force[k0:]))

        # 3. Move to target (x1, y1)-(x2, y2)
        reach(goal_xy, carry_z, close1, V.CLOSE_DEG, 1.4)
        fix(goal_xy, carry_z, close1, V.CLOSE_DEG)
        held = float(d.xpos[bid][2]) - z0 > 0.01
        off = d.xpos[bid][:2] - goal_xy if held else np.zeros(2)
        tip_xy = goal_xy - off
        reach(tip_xy, hover_z, close1, V.CLOSE_DEG, 0.7)
        for z in np.linspace(hover_z, place_z, 4)[1:]:
            reach(tip_xy, float(z), close1, V.CLOSE_DEG, 0.30)

        # 4. Release onto studs (triggers on_studs -> cursor advances to 'push in <piece>')
        reach(tip_xy, place_z, close1, open_deg, 0.50)
        reach(tip_xy, release_clear_z, close1, open_deg, 0.45)

        # 5. Plunger push in: close jaws to 0 deg and press straight down onto brick roof (2 taps for 6-stud bricks)
        long_dir = np.array([np.cos(brick_world_yaw), np.sin(brick_world_yaw)])
        tap_offsets = (-0.012, 0.012) if nx >= 6 else (0.0,)
        reach(goal_xy + tap_offsets[0] * long_dir, release_clear_z, close1, V.CLOSE_DEG, 0.35)
        for tap in tap_offsets:
            tap_xy = goal_xy + tap * long_dir
            reach(tap_xy, release_clear_z, close1, V.CLOSE_DEG, 0.25)
            reach(tap_xy, push_z, close1, V.CLOSE_DEG, 0.35)
            reach(tap_xy, release_clear_z, close1, V.CLOSE_DEG, 0.25)
        reach(goal_xy, carry_z, close1, V.CLOSE_DEG, 0.55)
        reach(goal_xy, carry_z, close1, V.CLOSE_DEG, 0.50)  # hold clear >= HOLD_S (0.40 s)

        rel = d.xmat[board_id].reshape(3, 3).T @ (d.xpos[bid] - d.xpos[board_id])
        seat_z_mm = (float(rel[2]) - expected_z) * 1e3
        grid_err_mm = float(np.hypot(rel[0] - slot_x, rel[1] - slot_y)) * 1e3
        rows.append(
            dict(
                body=bname,
                piece=p.piece,
                span=list(p.span),
                layer=p.layer,
                lift_mm=round(lift * 1e3, 1),
                hold_force_N=round(hold_force, 1),
                rel_mm=(rel * 1e3).round(2).tolist(),
                goal_mm=[round(slot_x * 1e3, 2), round(slot_y * 1e3, 2), round(expected_z * 1e3, 2)],
                seat_z_mm=round(seat_z_mm, 2),
                grid_err_mm=round(grid_err_mm, 2),
                board_moved_mm=round(float(np.linalg.norm(d.xpos[board_id][:2] - board_xy0)) * 1e3, 1),
            )
        )

    if renderer is not None:
        renderer.close()
    if writer is not None:
        writer.close()
    return rows, sr.episode_summary()


def scorer_poll(name: str):
    made = {}

    def poll(model, data):
        made["scorer"] = task_for(name).scorer(model, data, lambda: 0.0)
        return made["scorer"].poll

    return poll, made


def main() -> None:
    names = sys.argv[1:] or list(LAYOUTS)
    twin = V1.TwinText()
    ext_cam = _closer_ext_camera_line()
    tiles, ok_all = [], True
    out = HERE / "renders"
    (out / "solutions").mkdir(parents=True, exist_ok=True)
    for name in names:
        spec = LAYOUTS[name]
        task = task_for(name)
        placements: tuple[LegoPlacement, ...] = task.scorer.PLACEMENTS
        markers = _target_markers(placements)
        bodies = [b for b in spec if b != "note"]
        assert [p.body for p in placements] == [b for b in bodies if LO.is_target(b)], (
            f"{name}: target bodies in LAYOUTS must match task placements in script order"
        )
        twin.bodies.update({
            b: LO.body_xml(b, target_markers=markers if b == "lego_board" else ())
            for b in bodies
        })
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
        rows, rl_summary = run_lego_moves(
            folder,
            bodies,
            placements,
            poll=poll,
            video=out / "solutions" / f"{name}.mp4",
            robot=dict(base_flex=dict(task.robot)["base_flex"]),
        )
        scorer = made["scorer"]
        seated_ok = all(abs(r["seat_z_mm"]) < 0.8 and r["grid_err_mm"] < 2.0 for r in rows)
        cursor_ok = scorer.cursor == len(task.eval_subtasks) - 1 and task.eval_subtasks[scorer.cursor] == "return home"
        rl_ok = bool(rl_summary.get("success")) and rl_summary.get("placed") == len(placements)
        ok = settle["max_moved_mm"] < 1.0 and scorer.reward == 1.0 and seated_ok and cursor_ok and rl_ok
        ok_all &= ok

        meta = dict(
            layout=name,
            tier="lego",
            task=task.task,
            eval_subtasks=list(task.eval_subtasks),
            note=spec["note"],
            generator="scripts/sim_builders/lego/build_lego_layouts.py",
            objects={b: dict(xy=list(spec[b][:2]), yaw_deg=spec[b][2]) for b in bodies},
            placements=[
                dict(
                    body=p.body,
                    piece=p.piece,
                    span=list(p.span),
                    open_xy=list(p.open_xy) if p.open_xy else None,
                    layer=p.layer,
                    on_top_of=p.on_top_of,
                    location=p.location,
                    grasp_side=p.grasp_side,
                )
                for p in placements
            ],
            checks=dict(
                settle=settle,
                scripted_moves=rows,
                scorer=dict(reward=scorer.reward, cursor=scorer.cursor, events=scorer.events, **scorer.extra()),
                rl=rl_summary,
            ),
        )
        (folder / "objects.json").write_text(json.dumps(meta, indent=1, default=float) + "\n")
        print(
            f"{name:26s}: {'ok' if ok else 'FAILED'}  settle={settle['max_moved_mm']:.2f}mm  "
            f"seat_z={[r['seat_z_mm'] for r in rows]}mm  grid_err={[r['grid_err_mm'] for r in rows]}mm  "
            f"reward={scorer.reward}  rl_ret={rl_summary.get('ret')}  rl_ok={rl_ok}",
            flush=True,
        )
        tiles += [(f"{name} ({cam})", img) for cam, img in V1.render(folder).items()]
    if not sys.argv[1:]:
        V1.sheet(tiles, out / "layouts.png", cols=4, size=(640, 480))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
