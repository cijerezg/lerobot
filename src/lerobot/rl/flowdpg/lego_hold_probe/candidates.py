"""Candidate 60-step joint-command chunks for probing a FlowDPG critic on the ``lego_hold`` sim scenes.

The arm starts holding a LEGO brick above the green board. Each candidate chunk carries the held brick along a
Cartesian straight line (minimum-jerk) toward one board location while the gripper orientation and the gripper
command stay fixed (the brick stays pinched).

Frames / conventions
--------------------
* Actions are 7-D follower degrees ``[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll,
  gripper]`` exactly as ``RebotB601Sim.send_action`` takes them; chunks are ABSOLUTE commands, ``chunk[0]`` is the
  first command after "now".
* Kinematics run on the sim's own MuJoCo model (``twin_spec(scene_path(scene))``) with the sim's joint zero
  correction applied: MJCF angle = follower deg + ``ZERO_OFFSET_DEG`` (shoulder_lift -3.43). World = the sim world
  frame (arm base at the origin, table at z = 0, +X forward, +Y left, +Z up).
* TCP / "tip" = the tool point of ``lerobot.annotation.corrections.arm.Gripper`` (the point between the finger tips,
  ``gripper_end + tip_len * approach``); orientation = (approach, jaw) of the same class. ``Arm().gripper.fk`` is the
  SAME geometry but WITHOUT the zero correction, so ``Arm().gripper.fk(q + ZERO_OFFSET_DEG) == fingertip_world(q)``;
  ``Arm().gripper.fk(q)`` alone (what ``scrutiny.fk_tip_trajectory`` does) is off by a pose-dependent few cm
  (see ``__main__``).

Self-test: ``PYTHONPATH=lerobot/src MUJOCO_GL=egl ./.venv/bin/python -m lerobot.rl.flowdpg.lego_hold_probe.candidates``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import mujoco
import numpy as np

from lerobot.annotation.corrections.arm import Gripper
from lerobot.rl.flowdpg.config import ProposalConfig
from lerobot.robots.rebot_b601_sim.lego_task import BOARD_H, BRICK_H, LegoPlacement
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import scene_path, twin_spec

ZERO_OFFSET_DEG = np.array([0.0, -3.43, 0.0, 0.0, 0.0, 0.0, 0.0])
DEFAULT_SCENE = "lego_hold_h_left_2x2_p1"  # every lego_hold scene includes the same robot (rebot_b601_dm_photo.xml)
LIMITS_DEG = np.asarray(ProposalConfig().action_clamp_limits_deg, dtype=float)  # (7, 2)
MAX_ARM_SPEED_DEG_S = 45.0  # follower POS_VEL slew is 50 deg/s
CHUNK_SIZE = 60
FPS = 30
IK_POS_TOL_M = 2e-3
IK_ROT_TOL_DEG = 2.0


def min_jerk(tau: np.ndarray) -> np.ndarray:
    tau = np.clip(tau, 0.0, 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)


class SimKinematics:
    """Tool-frame FK / IK on the sim scene's MuJoCo model, in follower degrees (zero offset applied)."""

    def __init__(self, scene: str = DEFAULT_SCENE, zero_offset_deg=ZERO_OFFSET_DEG, limits_deg=LIMITS_DEG):
        self.model = twin_spec(scene_path(scene), gravcomp=True).compile()
        self.data = mujoco.MjData(self.model)
        self.zero = np.asarray(zero_offset_deg, dtype=float)
        self.limits = np.asarray(limits_deg, dtype=float)
        self.gripper = Gripper(self.model, [tuple(r) for r in self.limits])  # tool frame definition only
        self.q0, self.dofs, self.ge = self.gripper.q0, self.gripper.dofs, self.gripper.ge

    def _set(self, q_deg: np.ndarray) -> None:
        self.data.qpos[self.q0 : self.q0 + 6] = np.deg2rad(np.asarray(q_deg[:6], dtype=float) + self.zero[:6])
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(tip xyz, approach unit, jaw unit) in the sim world frame."""
        self._set(q_deg)
        tip, a, j = self.gripper.pose(self.data)
        return tip.copy(), a.copy(), j.copy()

    def ik(self, q_seed_deg, target_xyz, approach=None, jaw=None, iters: int = 200, rot_w: float = 0.2):
        """Damped-least-squares IK for the tool point at ``target_xyz`` with (approach, jaw) held (default: the seed's).
        Returns (q_deg (len(seed)), pos_residual_m, rot_residual_deg); the gripper entry is copied from the seed."""
        seed = np.asarray(q_seed_deg, dtype=float)
        _, a0, j0 = self.fk(seed)
        approach = a0 if approach is None else np.asarray(approach, float) / np.linalg.norm(approach)
        jaw = j0 if jaw is None else np.asarray(jaw, float)
        jaw = jaw - (jaw @ approach) * approach
        jaw /= np.linalg.norm(jaw)
        if j0 @ jaw < 0:  # the jaw is symmetric
            jaw = -jaw
        target = np.asarray(target_xyz, dtype=float)
        lo, hi = np.deg2rad(self.limits[:6, 0]), np.deg2rad(self.limits[:6, 1])
        q = np.deg2rad(seed[:6])
        m, d = self.model, self.data
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            self._set(np.rad2deg(q))
            p, a, j = self.gripper.pose(d)
            e_pos = target - p
            e_rot = 0.5 * (np.cross(a, approach) + np.cross(j, jaw))
            if np.linalg.norm(e_pos) < 2e-5 and np.linalg.norm(e_rot) < 1e-4:
                break
            mujoco.mj_jac(m, d, jp, jr, p, self.ge)
            jac = np.vstack([jp[:, self.dofs], rot_w * jr[:, self.dofs]])
            e = np.concatenate([e_pos, rot_w * e_rot])
            dq = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(6), jac.T @ e)
            dq *= min(1.0, 0.05 / max(float(np.abs(dq).max()), 1e-9))
            q_next = np.clip(q + dq, lo, hi)
            if float(np.max(np.abs(q_next - q))) < 1.0e-6:
                q = q_next
                break
            q = q_next
        self._set(np.rad2deg(q))
        p, a, j = self.gripper.pose(d)
        pos_res = float(np.linalg.norm(target - p))
        rot_res = float(np.degrees(max(np.arccos(np.clip(a @ approach, -1, 1)), np.arccos(np.clip(abs(j @ jaw), -1, 1)))))
        out = seed.copy()
        out[:6] = np.rad2deg(q)
        return out, pos_res, rot_res


@lru_cache(maxsize=4)
def kinematics(scene: str = DEFAULT_SCENE) -> SimKinematics:
    return SimKinematics(scene)


def fingertip_world(q_deg: np.ndarray) -> np.ndarray:
    """Sim-world tool point (between the finger tips) of follower joints ``q_deg`` (6 or 7 entries)."""
    return kinematics().fk(q_deg)[0]


def ik_to_tcp(q_seed_deg: np.ndarray, target_xyz_world: np.ndarray, keep_orientation: bool = True) -> np.ndarray:
    """Follower joints (same length as the seed) putting the tool point at ``target_xyz_world``. With
    ``keep_orientation`` the seed's approach + jaw are held; otherwise only position is solved (orientation weight ~0)."""
    q, _, _ = kinematics().ik(q_seed_deg, target_xyz_world, rot_w=0.2 if keep_orientation else 1e-3)
    return q


def chunk_tip_path(chunk: np.ndarray) -> np.ndarray:
    """(T, 7) follower-degree commands -> (T, 3) sim-world tool-point positions."""
    k = kinematics()
    return np.stack([k.fk(q)[0] for q in np.asarray(chunk)], axis=0)


def headings_targets(cur_tcp_xyz: np.ndarray, n: int = 16, radius: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """``n`` points on a horizontal circle around the TCP; heading 0 = world +X (forward), counter-clockwise (+Y=left).
    Returns (targets (n, 3), headings_deg (n,))."""
    ang = np.arange(n) * 2.0 * np.pi / n
    c = np.asarray(cur_tcp_xyz, dtype=float)
    pts = np.stack([c[0] + radius * np.cos(ang), c[1] + radius * np.sin(ang), np.full(n, c[2])], axis=1)
    return pts, np.degrees(ang)


def brick_targets_to_tcp_targets(brick_targets_xyz: np.ndarray, tcp_xyz: np.ndarray, brick_xyz: np.ndarray) -> np.ndarray:
    """Brick-center targets -> TCP targets, using the current rigid TCP->brick offset (valid while the gripper
    orientation is held, as every chunk here does)."""
    return np.asarray(brick_targets_xyz, dtype=float) + (np.asarray(tcp_xyz, float) - np.asarray(brick_xyz, float))


# ---------------------------------------------------------------- board helpers (sim scene state)


def placement_for(scene: str) -> LegoPlacement:
    from lerobot.robots.rebot_b601_sim.tasks import task_for

    return task_for(scene).scorer.PLACEMENTS[0]


def slot_world(model: mujoco.MjModel, data: mujoco.MjData, span: tuple[int, int, int, int], layer: int = 1) -> np.ndarray:
    """World xyz of the seated brick center over stud span (x1, y1, x2, y2) (``LegoPlacement.slot_geometry``)."""
    sx, sy, ez, _, _ = LegoPlacement("b", "b", tuple(span), layer=layer, grasp_side=None).slot_geometry()
    b = model.body("lego_board").id
    return data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array([sx, sy, ez])


def hover_brick_target(model, data, span, clearance: float = 0.02, layer: int = 1) -> np.ndarray:
    """Brick-center target over ``span`` with the brick bottom ``clearance`` m above the board slab top (studs +1.9 mm)."""
    p = slot_world(model, data, span, layer)
    b = model.body("lego_board").id
    p[2] = data.xpos[b][2] + BOARD_H + (layer - 1) * BRICK_H + clearance + BRICK_H / 2.0
    return p


# ---------------------------------------------------------------- chunk builder


@dataclass
class ChunkInfo:
    tcp_targets: np.ndarray  # (N, 3) requested line end (tool point)
    tcp_end: np.ndarray  # (N, 3) FK of the last command
    fraction: np.ndarray  # (N,) fraction of the line covered by the chunk's last command
    duration_s: np.ndarray  # (N,) min-jerk duration used (> chunk length when time-scaled)
    max_speed_deg_s: np.ndarray  # (N,) max arm joint speed incl. the step from cur
    ik_pos_res_mm: np.ndarray  # (N,) max per-waypoint IK position residual (chunk waypoints + full-line check)
    ik_rot_res_deg: np.ndarray  # (N,)
    reachable: np.ndarray  # (N,) bool: full line end solvable within tolerance and limits
    notes: list[str] = field(default_factory=list)


def _line_chunk(
    k: SimKinematics,
    cur: np.ndarray,
    tip0: np.ndarray,
    target: np.ndarray,
    T: float,
    chunk_size: int,
    fps: int,
    q_line_seed: np.ndarray | None = None,
):
    t = np.arange(1, chunk_size + 1) / fps
    s = min_jerk(t / T)
    s_grid = np.linspace(0.0, 1.0, len(q_line_seed)) if q_line_seed is not None else None
    q = cur.copy()
    out, pr, rr = [], 0.0, 0.0
    for sk in s:
        if q_line_seed is not None and s_grid is not None:
            q[:6] = [np.interp(sk, s_grid, q_line_seed[:, j]) for j in range(6)]
        q, p_res, r_res = k.ik(q, tip0 + sk * (target - tip0), iters=12 if q_line_seed is not None else 80)
        out.append(q.copy())
        pr, rr = max(pr, p_res), max(rr, r_res)
    return np.stack(out), float(s[-1]), pr, rr


def _max_speed(cur: np.ndarray, chunk: np.ndarray, fps: int) -> float:
    return float((np.abs(np.diff(np.vstack([cur[None], chunk]), axis=0))[:, :6] * fps).max())


def build_chunks(
    cur_deg: np.ndarray,
    targets_xyz: np.ndarray,
    *,
    mode: str = "reach",
    chunk_size: int = CHUNK_SIZE,
    fps: int = FPS,
    step_m: float = 0.05,
    duration_s: float | None = None,
    max_speed_deg_s: float = MAX_ARM_SPEED_DEG_S,
    scene: str = DEFAULT_SCENE,
    gripper_cmd: float | None = 0.0,
    return_info: bool = False,
):
    """(N, chunk_size, 7) absolute follower-degree chunks from ``cur_deg`` (7,) toward tool-point ``targets_xyz`` (N, 3).

    mode="reach": min-jerk straight line from the current TCP to the target, finishing at ``duration_s`` (default the
        chunk length); if that would push an arm joint over ``max_speed_deg_s`` the min-jerk duration is stretched
        and the chunk ends partway along the line (``info.fraction``).
    mode="step": the same with the target replaced by a ``step_m`` XY step toward the target (z held).
    mode="hold": every command = ``cur_deg`` (arm joints; gripper column = ``gripper_cmd``).
    Gripper command is held at ``gripper_cmd`` (default 0.0 = closed, the lego_hold start command that squeezes the
    brick at the 10 N force cap; ``None`` = ``cur_deg[6]``, the present reading, ~-70 when pinching a 2x? brick, which
    drops the squeeze to ~1.4 N per finger: the brick still stays in the sim but the hold is weak); orientation (approach + jaw) held at the current one; joints within
    ``ProposalConfig.action_clamp_limits_deg``. With ``return_info`` returns ``(chunks, ChunkInfo)``.
    """
    k = kinematics(scene)
    cur = np.clip(np.asarray(cur_deg, dtype=float), LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])
    targets = np.atleast_2d(np.asarray(targets_xyz, dtype=float))
    n = len(targets)
    tip0, _, _ = k.fk(cur)
    T0 = chunk_size / fps if duration_s is None else float(duration_s)
    g = cur[6] if gripper_cmd is None else float(gripper_cmd)
    chunks = np.repeat(cur[None, None], n, axis=0).repeat(chunk_size, axis=1)
    chunks[:, :, 6] = g
    info = ChunkInfo(
        tcp_targets=targets.copy(), tcp_end=np.repeat(tip0[None], n, 0), fraction=np.zeros(n), duration_s=np.full(n, T0),
        max_speed_deg_s=np.zeros(n), ik_pos_res_mm=np.zeros(n), ik_rot_res_deg=np.zeros(n), reachable=np.ones(n, bool),
    )
    if mode == "hold":
        info.tcp_targets[:] = tip0
        info.fraction[:] = 1.0
        return (chunks, info) if return_info else chunks
    if mode not in ("reach", "step"):
        raise ValueError(f"unknown mode {mode!r}")
    for i, tgt in enumerate(targets):
        if mode == "step":
            dxy = tgt[:2] - tip0[:2]
            norm = float(np.linalg.norm(dxy))
            if norm < 1e-9:
                raise ValueError(f"step target {i} has no XY direction")
            tgt = np.array([tip0[0] + step_m * dxy[0] / norm, tip0[1] + step_m * dxy[1] / norm, tip0[2]])
            info.tcp_targets[i] = tgt
        # Full line feasibility: march the whole line (41 waypoints, seeded sequentially).
        q, full_pr, full_rr = cur.copy(), 0.0, 0.0
        q_line = [cur[:6].copy()]
        for s in np.linspace(0.0, 1.0, 41)[1:]:
            q, pr, rr = k.ik(q, tip0 + s * (tgt - tip0), iters=60)
            q_line.append(q[:6].copy())
            full_pr, full_rr = max(full_pr, pr), max(full_rr, rr)
            if full_pr > 5.0 * IK_POS_TOL_M or full_rr > 5.0 * IK_ROT_TOL_DEG:
                break
        q_line = np.asarray(q_line)
        reachable = len(q_line) == 41 and full_pr <= IK_POS_TOL_M and full_rr <= IK_ROT_TOL_DEG
        if not reachable:
            info.reachable[i] = False
            info.ik_pos_res_mm[i] = 1e3 * full_pr
            info.ik_rot_res_deg[i] = full_rr
            info.notes.append(f"target {i} {np.round(tgt, 3).tolist()}: line IK residual {full_pr * 1e3:.1f} mm / {full_rr:.1f} deg")
            continue
        # Duration: peak min-jerk ds/dt = 1.875/T, so T >= 1.875 * max|dq/ds| / vmax (estimated on the line grid).
        dq_ds = float(np.abs(np.diff(q_line, axis=0)).max() * 40.0)
        # That bound is conservative (peak ds/dt and peak dq/ds rarely coincide): bisect the shortest T in [T0, bound]
        # whose chunk keeps every arm joint under the cap.
        T_hi = max(T0, 1.875 * dq_ds / max_speed_deg_s * 1.02)
        chunk, frac, pr, rr = _line_chunk(k, cur, tip0, tgt, T0, chunk_size, fps, q_line_seed=q_line)
        speed, T = _max_speed(cur, chunk, fps), T0
        if speed > max_speed_deg_s + 1e-6:
            for _ in range(8):  # grow the upper bound until feasible (the line-grid estimate can undershoot)
                best = _line_chunk(k, cur, tip0, tgt, T_hi, chunk_size, fps, q_line_seed=q_line)
                if _max_speed(cur, best[0], fps) <= max_speed_deg_s + 1e-6:
                    break
                T_hi *= 1.25
            T_lo = T0
            for _ in range(7):
                T_mid = 0.5 * (T_lo + T_hi)
                cand = _line_chunk(k, cur, tip0, tgt, T_mid, chunk_size, fps, q_line_seed=q_line)
                if _max_speed(cur, cand[0], fps) <= max_speed_deg_s + 1e-6:
                    T_hi, best = T_mid, cand
                else:
                    T_lo = T_mid
            (chunk, frac, pr, rr), T = best, T_hi
            speed = _max_speed(cur, chunk, fps)
        chunk[:, 6] = g
        chunks[i] = chunk
        info.tcp_end[i] = k.fk(chunk[-1])[0]
        info.fraction[i], info.duration_s[i], info.max_speed_deg_s[i] = frac, T, speed
        info.ik_pos_res_mm[i] = 1e3 * max(pr, full_pr if frac >= 0.999 else pr)
        info.ik_rot_res_deg[i] = max(rr, full_rr if frac >= 0.999 else rr)
        info.reachable[i] = reachable
        if not reachable:
            info.notes.append(f"target {i} {np.round(tgt, 3).tolist()}: line IK residual {full_pr * 1e3:.1f} mm / {full_rr:.1f} deg")
        if speed > max_speed_deg_s + 1e-6:
            info.notes.append(f"target {i}: speed {speed:.1f} deg/s still above the cap")
    return (chunks, info) if return_info else chunks


# ---------------------------------------------------------------- self-test


def _sim_robot(scene: str):
    from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import RebotB601SimRobotConfig
    from lerobot.robots.rebot_b601_sim.rebot_b601_sim import RebotB601Sim

    cfg = RebotB601SimRobotConfig(
        scene=scene, cameras={}, fps=30, substeps=17, gravcomp=True, pos_vel_velocity=[50.0] * 6 + [180.0],
        gripper_force_cap=10.0, joint_zero_offset_deg=ZERO_OFFSET_DEG.tolist(), auto_subtasks=False, episodes=None,
    )
    robot = RebotB601Sim(cfg)
    robot.connect()
    return robot


def _present(robot) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([obs[f"{m}.pos"] for m in robot.motor_names])


def _pinched(robot, brick: int) -> bool:
    m, d = robot.model, robot.data
    fingers = {m.body("gripper_left").id, m.body("gripper_right").id}
    touching = set()
    for c in d.contact[: d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == brick:
            touching.add(b2)
        elif b2 == brick:
            touching.add(b1)
    return fingers <= touching


def _self_test(scenes=("lego_hold_h_left_2x2_p1", "lego_hold_h_right_2x2_p1", "lego_hold_v_west_far_2x6_p1")) -> None:
    np.set_printoptions(precision=4, suppress=True)
    from lerobot.annotation.corrections.arm import Arm

    arm = Arm()
    k = kinematics()
    rng = np.random.default_rng(0)
    for scene in scenes:
        robot = _sim_robot(scene)
        pl = placement_for(scene)
        m, d = robot.model, robot.data
        brick = m.body(pl.body).id
        cur = _present(robot)
        tcp_sim_live = k.gripper.pose(d)[0]  # robot's own data == SimKinematics FK of the present joints?
        tcp = fingertip_world(cur)
        brick0 = d.xpos[brick].copy()
        print(f"\n=== {scene}  piece={pl.piece} span={pl.span}")
        print(f"cur_deg={cur}  pinched={_pinched(robot, brick)}")
        print(f"TCP fk={tcp}  live-model TCP diff={1e3 * np.linalg.norm(tcp - tcp_sim_live):.3f} mm  brick={brick0}")
        print(f"TCP->brick offset (brick - tcp) = {1e3 * (brick0 - tcp)} mm")
        arm_raw, arm_off = arm.gripper.fk(cur)[0], arm.gripper.fk(cur + ZERO_OFFSET_DEG)[0]
        print(f"Arm.fk(q) - sim = {1e3 * (arm_raw - tcp)} mm | Arm.fk(q+offset) - sim = {1e3 * (arm_off - tcp)} mm")
        # Slots: the scene's own target + the same footprint shifted to a few other places on the board.
        x1, y1, x2, y2 = pl.span
        w, h = x2 - x1, y2 - y1
        spans = {"target": pl.span, "x+4": (min(x1 + 4, 15 - w), y1, min(x1 + 4, 15 - w) + w, y2),
                 "x-4": (max(x1 - 4, 0), y1, max(x1 - 4, 0) + w, y2), "center": (8 - (w + 1) // 2, 4 - (h + 1) // 2, 8 - (w + 1) // 2 + w, 4 - (h + 1) // 2 + h)}
        names = list(spans)
        brick_tg = np.stack([hover_brick_target(m, d, spans[s]) for s in names])
        tcp_tg = brick_targets_to_tcp_targets(brick_tg, tcp, brick0)
        chunks, info = build_chunks(cur, tcp_tg, mode="reach", scene=scene, return_info=True)
        # Also exercise step / heading / hold modes (no execution).
        hd, _ = headings_targets(tcp, 16, 0.05)
        sc, sinfo = build_chunks(cur, hd, mode="step", scene=scene, return_info=True)
        hc = build_chunks(cur, hd[:1], mode="hold", scene=scene)
        print(f"step x16: reach frac min={sinfo.fraction.min():.3f} max speed={sinfo.max_speed_deg_s.max():.1f} "
              f"ik res max={sinfo.ik_pos_res_mm.max():.2f}mm/{sinfo.ik_rot_res_deg.max():.2f}deg reachable={int(sinfo.reachable.sum())}/16; hold ok={np.allclose(hc[0, :, :6], cur[:6])}")
        for i, name in enumerate(names):
            robot._reset_scene()
            assert np.allclose(_present(robot), cur, atol=0.5)
            cmd_path = chunk_tip_path(chunks[i])
            errs = []
            for t in range(len(chunks[i])):
                robot.send_action({f"{mn}.pos": float(v) for mn, v in zip(robot.motor_names, chunks[i][t])})
                errs.append(np.linalg.norm(k.gripper.pose(d)[0] - cmd_path[t]))
            for _ in range(15):
                robot.send_action({f"{mn}.pos": float(v) for mn, v in zip(robot.motor_names, chunks[i][-1])})
            tcp_end = k.gripper.pose(d)[0]
            b_end = d.xpos[brick]
            print(f"[{name:6s}] span={spans[name]} brick_tgt={brick_tg[i]} frac={info.fraction[i]:.3f} T={info.duration_s[i]:.2f}s "
                  f"vmax={info.max_speed_deg_s[i]:.1f} ik={info.ik_pos_res_mm[i]:.2f}mm/{info.ik_rot_res_deg[i]:.2f}deg reach={info.reachable[i]} | "
                  f"track err max={1e3 * max(errs):.1f}mm mean={1e3 * np.mean(errs):.1f}mm settled={1e3 * np.linalg.norm(tcp_end - cmd_path[-1]):.1f}mm | "
                  f"pinched={_pinched(robot, brick)} finger N={-robot.data.actuator_force[robot._fingers].mean():.1f} brick XY err to slot={1e3 * np.linalg.norm(b_end[:2] - brick_tg[i][:2]):.1f}mm "
                  f"z err={1e3 * (b_end[2] - brick_tg[i][2]):.1f}mm brick->tcp drift={1e3 * np.linalg.norm((b_end - tcp_end) - (brick0 - tcp)):.1f}mm")
        robot.disconnect()
    # Arm vs sim over random poses near the lego workspace.
    qs = np.array([-0.0, -92.12, -61.96, 56.40, 0.0, 90.0, 0.0]) + rng.uniform(-25, 25, (200, 7)) * np.array([1, 1, 1, 1, 1, 1, 0])
    qs = np.clip(qs, LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])
    diff = np.stack([arm.gripper.fk(q)[0] - fingertip_world(q) for q in qs])
    diff_off = np.stack([arm.gripper.fk(q + ZERO_OFFSET_DEG)[0] - fingertip_world(q) for q in qs])
    print(f"\nArm.fk(q)-sim over 200 poses: mean={1e3 * diff.mean(0)} mm, |.| mean={1e3 * np.linalg.norm(diff, axis=1).mean():.1f} "
          f"max={1e3 * np.linalg.norm(diff, axis=1).max():.1f} mm; Arm.fk(q+offset)-sim max={1e3 * np.abs(diff_off).max():.4f} mm")


if __name__ == "__main__":
    _self_test()
