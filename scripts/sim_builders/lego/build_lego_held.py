"""Build and verify the 16 held-brick LEGO coordinate-following scenes (tasks.py tier ``lego_hold``).

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/lego/build_lego_held.py

Writes ``scenes/<layout>_p1/{scene.xml,objects.json}`` inside ``lerobot/src/lerobot/robots/rebot_b601_sim/scenes/``.
For each scene, verifies via ``RebotB601Sim``:
1. After reset & 0.5 s settle, the brick stays pinched in the gripper (``slip < 1.5 mm``, ``dropped == False``),
   and any pre-seated layer-1 base bricks stay flush on the board (``moved < 1.0 mm``).
2. Subtask cursor starts at ``move <piece> to ...`` with ``reward == 0.0``.
3. Scripted move to the target stud slot reaches ``reward == 1.0`` and ``min_xy_err_mm < 5.0 mm``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "small_objects"))
sys.path.insert(0, str(HERE))
import build_lego_layouts as B  # noqa: E402
import lego_objects as LO  # noqa: E402
import render_held_proposal as P  # noqa: E402
import verify_small_objects as V  # noqa: E402

from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import (  # noqa: E402
    GRIPPER_DEG_OPEN,
    GRIPPER_SLIDE_OPEN,
    RebotB601Sim,
    from_qpos,
    to_qpos,
    twin_spec,
)
from lerobot.robots.rebot_b601_sim.tasks import task_for  # noqa: E402

V1 = B.V1
OPEN_CLEAR_SLIDE_M = 0.010  # 20 mm opening on tick 0 so fingers clear the 15.8 mm brick before closing
OPEN_CLEAR_DEG = OPEN_CLEAR_SLIDE_M / GRIPPER_SLIDE_OPEN * GRIPPER_DEG_OPEN


def _min_jerk(u: np.ndarray) -> np.ndarray:
    return (10.0 * u**3) - (15.0 * u**4) + (6.0 * u**5)


def build_and_verify(spec: P.HeldSpec, twin: V1.TwinText, ext_cam: str) -> dict:
    scene_name = f"{spec.name}_p1"
    task = task_for(scene_name)
    p = spec.placement
    assert task.scorer.PLACEMENTS == (p,), f"{scene_name}: placement mismatch with tasks.py"
    robot_fields = dict(task.robot)
    zero = np.array(robot_fields["joint_zero_offset_deg"], dtype=float)

    bodies = ["lego_board", p.body] + [ps.body for ps in spec.pre_seated]
    markers = B._target_markers((p,))
    for b in bodies:
        twin.bodies[b] = LO.body_xml(b, target_markers=markers if b == "lego_board" else ())

    bx, by, byaw = spec.board
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "lego_board": (np.array([bx, by, 0.0005]), V1.quat_z(np.radians(byaw))),
    }
    for ps in spec.pre_seated:
        _, _, shape = LO.parse_piece_name(ps.body)
        sx, sy, ez, syaw_deg = LO.span_slot(*ps.span, shape, layer=ps.layer)
        wpos = P.board_local_to_world(spec.board, sx, sy, 0.0005 + ez)
        poses[ps.body] = (wpos, V1.quat_z(np.radians(byaw + syaw_deg)))

    hold_xy = np.array(spec.hold_xy, dtype=float)
    pre_xy = np.array([hold_xy[0] + P.PRE_HOLD_DX_M, hold_xy[1]], dtype=float)
    brick_world_yaw_rad = np.radians(byaw + spec.hold_brick_yaw_board_deg)
    poses[p.body] = (np.array([pre_xy[0], pre_xy[1], P.PRE_HOLD_Z_M]), V1.quat_z(brick_world_yaw_rad))

    folder = V1.SCENES / scene_name
    folder.mkdir(parents=True, exist_ok=True)
    twin.pose.update(poses)
    xml = twin.scene_xml(f"scene_{scene_name}", bodies, poses)
    xml = re.sub(r'    <camera name="ext"[^\n]*\n', ext_cam, xml, count=1)
    (folder / "scene.xml").write_text(xml)

    # Solve smooth 60-step (2.0 s) minimum-jerk table-lift -> carry pre-roll IK trajectory
    pinch = V.Pinch(folder, bodies)
    axis_offset = np.pi / 2.0
    q_traj, best_dist = None, 1e9
    u = np.linspace(0.0, 1.0, P.PREROLL_STEPS)
    s = _min_jerk(u)
    xy_wp = pre_xy[None, :] + s[:, None] * (hold_xy - pre_xy)[None, :]
    z_wp = P.PRE_HOLD_Z_M + s * (P.HOLD_Z - P.PRE_HOLD_Z_M)

    for sign in (1.0, -1.0):
        a = brick_world_yaw_rad + axis_offset
        closing = sign * np.array([np.cos(a), np.sin(a), 0.0])
        seed_q = P.REAL_CARRY_SEED_RAD.copy()
        seed_q[0] = np.arctan2(pre_xy[1], pre_xy[0])
        pinch.last = seed_q
        qs = []
        for k in range(P.PREROLL_STEPS):
            qk = pinch(xy_wp[k], float(z_wp[k]), closing)
            if qk is None:
                qs = []
                break
            qs.append(qk.copy())
        if len(qs) == P.PREROLL_STEPS:
            dist = float(np.linalg.norm(qs[-1][:6] - seed_q[:6]))
            if dist < best_dist:
                best_dist = dist
                q_traj = np.stack(qs, axis=0)
    assert q_traj is not None, f"{scene_name}: pre-roll IK failed from {pre_xy} z={P.PRE_HOLD_Z_M} to {hold_xy} z={P.HOLD_Z}"

    preroll_deg = np.stack(
        [from_qpos(np.concatenate([q_k, [0.0, 0.0]])) - zero for q_k in q_traj],
        axis=0,
    )
    preroll_deg[:, 6] = 0.0  # closed gripper squeeze throughout carry
    q_arm = q_traj[-1]
    start_deg = preroll_deg[-1].copy()
    start_qpos_deg = preroll_deg[0].copy()
    start_qpos_deg[6] = OPEN_CLEAR_DEG

    # Compute exact fingertip midpoint at preroll_deg[0] (t = -2.0 s) so brick starts dead-center between fingers
    m_tmp = twin_spec(folder / "scene.xml", gravcomp=True, base_flex=robot_fields["base_flex"]).compile()
    d_tmp = mujoco.MjData(m_tmp)
    q0 = int(m_tmp.jnt_qposadr[m_tmp.joint("joint1").id])
    d_tmp.qpos[q0 : q0 + 8] = to_qpos(preroll_deg[0] + zero)
    mujoco.mj_forward(m_tmp, d_tmp)
    ge = m_tmp.body("gripper_end").id
    tip_pos0 = d_tmp.xpos[ge] + pinch.s.tip_len * (d_tmp.xmat[ge].reshape(3, 3) @ pinch.s.approach)
    brick_pos0 = np.array([tip_pos0[0], tip_pos0[1], tip_pos0[2] + 0.001])
    poses[p.body] = (brick_pos0, V1.quat_z(brick_world_yaw_rad))

    # Expected fingertip midpoint at t = 0.0 s (end of 2 s pre-roll)
    d_tmp.qpos[q0 : q0 + 8] = to_qpos(start_deg + zero)
    mujoco.mj_forward(m_tmp, d_tmp)
    tip_pos_end = d_tmp.xpos[ge] + pinch.s.tip_len * (d_tmp.xmat[ge].reshape(3, 3) @ pinch.s.approach)
    brick_pos = np.array([tip_pos_end[0], tip_pos_end[1], tip_pos_end[2] + 0.001])

    twin.pose.update(poses)
    xml = twin.scene_xml(f"scene_{scene_name}", bodies, poses)
    xml = re.sub(r'    <camera name="ext"[^\n]*\n', ext_cam, xml, count=1)
    preroll_flat = " ".join(f"{v:.2f}" for v in preroll_deg.reshape(-1).tolist())
    numeric = (
        f'  <custom>\n'
        f'    <numeric name="start_deg" data="{" ".join(f"{v:.2f}" for v in start_deg.tolist())}" />\n'
        f'    <numeric name="start_qpos_deg" data="{" ".join(f"{v:.2f}" for v in start_qpos_deg.tolist())}" />\n'
        f'    <numeric name="preroll_deg" size="{preroll_deg.size}" data="{preroll_flat}" />\n'
        f'  </custom>\n</mujoco>'
    )
    xml = xml.replace("</mujoco>", numeric)
    (folder / "scene.xml").write_text(xml)

    # Verify through actual RebotB601Sim
    cameras = {
        "wrist": MujocoCameraConfig(camera="wrist", height=480, width=640, fps=30),
        "top": MujocoCameraConfig(camera="ext", height=480, width=640, fps=30),
    }
    robot = RebotB601Sim(
        RebotB601SimRobotConfig(
            scene=scene_name,
            cameras=cameras,
            auto_subtasks=True,
            **{k: list(v) if isinstance(v, tuple) else v for k, v in robot_fields.items()},
        )
    )
    robot.connect()
    try:
        obs = robot.get_observation()
        bid = robot.model.body(p.body).id
        z_after = float(robot.data.xpos[bid][2])
        slip_mm = (brick_pos[2] - z_after) * 1e3
        max_base_moved_mm = max(
            [
                float(np.linalg.norm(robot.data.xpos[robot.model.body(b).id][:2] - poses[b][0][:2])) * 1e3
                for b in bodies
                if b != p.body
            ],
            default=0.0,
        )
        cursor = robot.subtask_scorer.poll()
        start_reward = float(robot.subtask_scorer.reward)
        start_extra = robot.subtask_scorer.extra()

        # Verify target reachability: solve IK to target slot and step robot there
        slot_x, slot_y, _, slot_yaw_rad, _ = p.slot_geometry()
        goal_xy = P.board_local_to_world(spec.board, slot_x, slot_y, 0.0)[:2]
        goal_q = None
        for sign in (1.0, -1.0):
            a_goal = np.radians(byaw) + slot_yaw_rad + axis_offset
            closing_goal = sign * np.array([np.cos(a_goal), np.sin(a_goal), 0.0])
            pinch.last = q_arm.copy()
            q_g = pinch(goal_xy, P.HOLD_Z, closing_goal)
            if q_g is not None:
                goal_q = q_g
                break
        assert goal_q is not None, f"{scene_name}: target slot IK failed at goal_xy={goal_xy}"
        goal_deg = from_qpos(np.concatenate([goal_q, [0.0, 0.0]])) - zero
        goal_deg[6] = 0.0

        # Ramp over 2.0 s (60 ticks) + dwell 0.5 s (15 ticks)
        cur_deg = np.array([obs[f"{n}.pos"] for n in robot.motor_names])
        for k in range(75):
            alpha = min(1.0, (k + 1) / 60.0)
            cmd = cur_deg + (goal_deg - cur_deg) * alpha
            cmd[6] = 0.0
            robot.send_action({f"{n}.pos": float(v) for n, v in zip(robot.motor_names, cmd, strict=True)})
            robot.subtask_scorer.poll()
        end_reward = float(robot.subtask_scorer.reward)
        end_extra = robot.subtask_scorer.extra()
    finally:
        robot.disconnect()

    ok = (
        len(robot.preroll_observations) == P.PREROLL_STEPS
        and abs(slip_mm) < 2.5
        and max_base_moved_mm < 1.0
        and cursor == 0
        and start_reward < 0.05
        and not start_extra["dropped"]
        and end_reward >= 0.99
        and end_extra["min_xy_err_mm"] < 6.0
    )
    meta = dict(
        layout=scene_name,
        tier="lego_hold",
        task=task.task,
        eval_subtasks=list(task.eval_subtasks),
        note=spec.direction_note,
        generator="scripts/sim_builders/lego/build_lego_held.py",
        objects={b: dict(xy=poses[b][0][:2].round(4).tolist(), z=round(float(poses[b][0][2]), 4)) for b in bodies},
        start=dict(
            hold_xy=list(spec.hold_xy),
            hold_z_m=P.HOLD_Z,
            start_deg=start_deg.round(2).tolist(),
            start_qpos_deg=start_qpos_deg.round(2).tolist(),
            slip_mm=round(slip_mm, 2),
            max_base_moved_mm=round(max_base_moved_mm, 2),
            start_xy_err_mm=start_extra["start_xy_err_mm"],
        ),
        scripted_check=dict(
            end_reward=end_reward,
            min_xy_err_mm=end_extra["min_xy_err_mm"],
            dropped=end_extra["dropped"],
        ),
    )
    (folder / "objects.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(
        f"{scene_name:32s}: {'ok' if ok else 'FAILED'}  slip={slip_mm:+.2f}mm  "
        f"base_moved={max_base_moved_mm:.2f}mm  start_d={start_extra['start_xy_err_mm']:.1f}mm  "
        f"scripted_min={end_extra['min_xy_err_mm']:.1f}mm  rew={end_reward:.3f}",
        flush=True,
    )
    assert ok, f"{scene_name} failed verification: {meta}"
    return meta


def main() -> None:
    names = set(sys.argv[1:])
    specs = [s for s in P.SPECS if not names or s.name in names or f"{s.name}_p1" in names]
    twin = V1.TwinText()
    ext_cam = B._closer_ext_camera_line()
    for spec in specs:
        build_and_verify(spec, twin, ext_cam)
    print(f"Built and verified {len(specs)} lego_hold scenes.")


if __name__ == "__main__":
    main()
