"""Drive the sim robot through a plan of fingertip waypoints on one RL episode scene (make_rl_episodes.py) and keep the
trajectory with the step reward (robots/rebot_b601_sim/rewards.py).

    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/run_plan.py <episode folder>                       # what is on the desk
    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/run_plan.py <episode folder> <plan.json>                # check a plan without physics
    MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/run_plan.py <episode folder> <plan.json> <out folder>

Without a plan: prints, per object, where it lies, where it goes and the heights the scripted solver uses (verify_small_objects.py).
With a plan and no out folder: walks the reference through the IK and prints the points out of reach, and at every waypoint with
open fingers what the arm overlaps there (the dice cup under the gripper body, a neighbour under a finger). Under a second.

The plan is {"waypoints": [...], "note": "..."}; a waypoint is
    xy          [x, y] in m (x away from the robot, y to its left, desk top z = 0)
    z           height of the fingertips in m; the fingers always point straight down
    closing_deg direction the two fingers close along, in the desk plane (deg from x; d and d + 180 are the two ways round the
                wrist can hold it; often only one is in reach). Omitted = as it comes; going from omitted to a value
                jumps, so give one from the grasp on.
    fingers     "open" / "closed" (or the gripper command in deg, 0 = closed, OPEN_DEG = open). The command changes when the
                tip reference arrives at the waypoint.
    speed       m/s of the tip reference on the way to this waypoint (default SPEED, at most MAX_SPEED)
    hold_s      seconds the reference waits at the waypoint (default 0; with early_s about 0.1 s is enough at a grasp)
    track       a body name: xy is where that body's centre should be (the carried object over its place), not the tip
                (only while both fingers are on it)
    early_s     the finger command changes this long before the reference arrives (the fingers close or open during the
                last stretch instead of after it; they take about 0.33 s from open to closed). Default 0.

The arm starts at the park pose and goes to the first waypoint in joint space (JOINT_SPEED deg/s on the joint with the longest
way). From there the tip reference runs along straight lines without stopping; every tick the top pinch IK of the reference
(plus the offset below) is the command. The robot is the small objects sim robot (tasks.py) with the follower's slew
(SLEW deg/s per joint: nothing moves faster, whatever is commanded). The arm lags and hangs a few mm off its command: the
command is the reference LEAD ticks ahead (the arm follows its command about 0.1 s late, so the tip is where the reference is now), and the offset
integrates what is left between the reference (LAG ticks ago) and the measured tip, or tracked body.

<out folder> gets: plan.json, traj.npz (per tick: the observation before the command (state / velocity / effort as the follower
reports them), the command, the five reward terms, done; plus the last state), top.mp4 and wrist.mp4 (the observation images,
one more frame than ticks), rewards.json (the reward rows with the raw quantities), summary.json (also printed) and sheet.png
(top | wrist at each waypoint). The run ends when the reward says done, END_S after the end of the plan (the tip moves up and back meanwhile), or after MAX_S.
"""
import json
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import small_objects as SO  # noqa: E402
import verify_small_objects as V  # noqa: E402

from lerobot.robots.rebot_b601_sim import rewards as RW  # noqa: E402
from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig  # noqa: E402
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import RebotB601Sim  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import task_for  # noqa: E402

V1 = V.V1
FPS = 30
SLEW = [50.0] * 6 + [180.0]  # config_rl.yaml pos_vel_velocity
JOINT_SPEED = 40.0
SPEED, MAX_SPEED = 0.12, 0.25
TURN_DEG_S = 45.0  # the closing direction turns at most this fast along a segment (wrist_roll slews at 50)
OPEN_DEG = V.VT.OPEN_DEG
LEAD, LAG, GAIN, OFFSET_MAX_M = 3, 0, 0.25, 0.03
END_S, MAX_S = 1.5, 120.0
END_MOVE_M, END_SPEED = 0.04, 0.05  # after the plan the tip goes this far up and back toward the robot while the last object settles
IDLE_DEG_S = 2.0  # a tick counts as standing still when no joint is faster than this
CAMERAS = dict(top="ext", wrist="wrist")


def describe(folder):
    spec = json.loads((folder / "episode.json").read_text())
    bodies = list(spec["objects"])
    scene, pinch = V1.Scene(folder / "scene.xml", bodies), V.Pinch(folder, bodies)
    m, d = scene.m, scene.d
    for _ in range(int(0.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    print(f"{folder.name}: top camera {spec['camera']['name']}, table {spec['table']}; fingers open = {OPEN_DEG} deg, closed = 0")
    for mv in spec["moves"]:
        body, place = m.body(mv["body"]).id, m.body(mv["place"]).id
        kind = V.KINDS[SO.kind_of(mv["body"])]
        xy0, z0, goal_xy, via_xy, release_z, plan = V.top_pinches(m, d, pinch, mv)
        ang = lambda v: None if v is None else round(float(np.degrees(np.arctan2(v[1], v[0]))), 1)  # noqa: E731
        print(json.dumps(dict(body=mv["body"], at_xy=xy0.round(4).tolist(), centre_z=round(z0, 4), yaw_deg=round(float(np.degrees(V.yaw_of(d, body))), 1),
                              grasp_tip_z=kind["grasp_z"], grasp_closing_deg=None if plan is None else ang(plan[0]),
                              place=mv["place"], place_at_xy=d.xpos[place][:2].round(4).tolist(), place_yaw_deg=round(float(np.degrees(V.yaw_of(d, place))), 1),
                              goal_xy=goal_xy.round(4).tolist(), goal_closing_deg=None if plan is None else ang(plan[1]), via_xy=None if via_xy is None else np.asarray(via_xy).round(4).tolist(), carry_tip_z=round(kind["carry_z"], 4), release_tip_z=round(release_z, 4),
                              scripted_reach="ok" if plan is not None else "the scripted top pinch does not reach every point")))


def turn_to(a, b, frac):
    """Closing direction (deg) `frac` of the way from a to b the short way round; None = free."""
    if a is None or b is None:
        return b
    return a + ((b - a + 180.0) % 360.0 - 180.0) * frac


def reference(wps, grip):
    """The reference for every tick after waypoint 0: (xyz, closing direction, finger command, tracked body, waypoint arrived at)."""
    w = wps[0]
    line, closing, a = [], w.get("closing_deg"), np.array([*w["xy"], w["z"]])
    for i, w in enumerate(wps[1:], start=1):
        b, closing_b = np.array([*w["xy"], w["z"]]), w.get("closing_deg", closing)
        turn = 0.0 if closing is None or closing_b is None else abs((closing_b - closing + 180.0) % 360.0 - 180.0)
        n = max(int(np.ceil(max(np.linalg.norm(b - a) / min(w.get("speed", SPEED), MAX_SPEED), turn / TURN_DEG_S) * FPS)), 1)
        hold, early = int(round(w.get("hold_s", 0.0) * FPS)), int(round(w.get("early_s", 0.0) * FPS))
        for k in range(n + hold):
            frac = min((k + 1) / n, 1.0)
            line.append((a + (b - a) * frac, turn_to(closing, closing_b, frac), grip(wps[i - 1]) if k < n - early else grip(w), w.get("track"), i if k == n + hold - 1 else None))
        a, closing = b, closing_b
    return line


def grip(w):
    return {"open": OPEN_DEG, "closed": 0.0}.get(w.get("fingers", "open"), w.get("fingers"))


def check(folder, plan):
    spec = json.loads((folder / "episode.json").read_text())
    wps = plan["waypoints"]
    ik = Tip(folder, list(spec["objects"]))
    m, d = ik.pinch.s.m, ik.pinch.s.d

    def root(b):
        while m.body_parentid[b] != 0:
            b = m.body_parentid[b]
        return b

    def overlaps(q):
        d.qpos[ik.pinch.s.q0:ik.pinch.s.q0 + 6] = q
        mujoco.mj_forward(m, d)
        arm, hits = root(m.body("gripper_end").id), {}
        for con in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            if (root(b1) == arm) != (root(b2) == arm) and 0 not in (b1, b2) and con.dist < 0.0:
                pair = f"{m.body(b1).name} | {m.body(b2).name}"
                hits[pair] = min(hits.get(pair, 0.0), round(con.dist * 1e3, 1))
        return hits

    w, problems = wps[0], 0
    q = ik(np.array([*w["xy"], w["z"]]), w.get("closing_deg"))
    points = [(0, q, grip(w))] if q is not None else []
    if q is None:
        print("waypoint 0: out of reach")
        problems += 1
    failed = None
    for xyz, closing, fingers, _, arrived in reference(wps, grip):
        q = ik(xyz, closing)
        if q is None and failed is None:
            failed = (xyz.round(3).tolist(), None if closing is None else round(closing, 1))
        if arrived is not None:
            if failed is not None:
                print(f"on the way to waypoint {arrived}: out of reach from {failed[0]}, closing {failed[1]}")
                problems += 1
            elif fingers != 0.0:
                points.append((arrived, q, fingers))
            failed = None
    for i, q, _ in points:
        hits = overlaps(q)
        if hits:
            print(f"waypoint {i}: the arm overlaps (mm) {hits}")
            problems += 1
    print(f"{problems} problems")


class Tip:
    """Top pinch IK from the last solution (a few steps per tick); falls back to verify_small_objects.Pinch's search."""

    def __init__(self, folder, bodies):
        self.pinch = V.Pinch(folder, bodies)

    def __call__(self, xyz, closing_deg):
        p, s = self.pinch, self.pinch.s
        m, d = s.m, s.d
        closing = None if closing_deg is None else np.array([np.cos(np.radians(closing_deg)), np.sin(np.radians(closing_deg)), 0.0])
        if p.last is not None:
            ge = m.body("gripper_end").id
            lo, hi = s.limits; q = slice(s.q0, s.q0 + 6)
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            d.qpos[q] = p.last; d.qpos[s.q0 + 6:s.q0 + 8] = 0.05
            down = np.array([0.0, 0.0, -1.0])
            for _ in range(60):
                mujoco.mj_forward(m, d)
                R = d.xmat[ge].reshape(3, 3); a = R @ s.approach; tip = d.xpos[ge] + s.tip_len * a
                turn = np.cross(a, down) + (np.cross(R @ p.slide, closing) if closing is not None else 0.0)
                ok = closing is None or (R @ p.slide) @ closing > 0.0
                if ok and np.linalg.norm(xyz - tip) < 2e-4 and np.linalg.norm(turn) < 5e-3:
                    p.last = d.qpos[q].copy()
                    return p.last
                mujoco.mj_jac(m, d, jp, jr, tip, ge)
                e = np.concatenate([xyz - tip, 0.05 * turn])
                J = np.vstack([jp[:, s.dofs], 0.05 * jr[:, s.dofs]])
                d.qpos[q] = np.clip(d.qpos[q] + 0.5 * np.linalg.solve(J.T @ J + 1e-6 * np.eye(6), J.T @ e), lo, hi)
        return p(xyz[:2], xyz[2], closing)


def make_robot(folder):
    """The small objects sim robot on the scene of `folder`, with the follower's slew and the two cameras."""
    return RebotB601Sim(RebotB601SimRobotConfig(scene=str(folder / "scene.xml"), pos_vel_velocity=SLEW, **dict(task_for("die_cup_left_p1").robot),
                                                cameras={k: MujocoCameraConfig(camera=cam, height=480, width=640, fps=FPS) for k, cam in CAMERAS.items()}))


class Recorder:
    """What a run leaves in its out folder (also used by collect_round.py): the videos, traj.npz, rewards.json, summary.json, sheet.png."""

    def __init__(self, robot, out):
        self.robot, self.out = robot, out
        self.reward = RW.StepReward(robot.model, robot.data, FPS)
        out.mkdir(parents=True, exist_ok=True)
        self.videos = {k: imageio.get_writer(out / f"{k}.mp4", fps=FPS, quality=8, macro_block_size=1) for k in CAMERAS}
        self.log = dict(state=[], velocity=[], effort=[], action=[], terms=[], done=[])

    def observe(self):
        obs = self.robot.get_observation()
        for k in CAMERAS:
            self.videos[k].append_data(obs[k])
        return obs, [np.array([obs[f"{name}.{key}"] for name in self.robot.motor_names]) for key in ("pos", "vel", "torque")]

    def tick(self, action):
        """One control tick: observe, command (7 follower angles in deg), step, reward."""
        obs, (pos, vel, torque) = self.observe()
        self.robot.send_action({f"{name}.pos": float(v) for name, v in zip(self.robot.motor_names, action, strict=True)})
        row = self.reward.step()
        for key, value in zip(("state", "velocity", "effort", "action", "terms", "done"), (pos, vel, torque, action, [row[k] for k in RW.TERMS], row["done"]), strict=True):
            self.log[key].append(value)
        return obs, row

    def save(self, episode, problem, tiles, **more):
        """Close the videos on one last observation and write the files; `tiles` = [(title, top | wrist image)] of the sheet, `more` = further summary entries."""
        _, (pos, vel, torque) = self.observe()
        for writer in self.videos.values():
            writer.close()
        out, rows = self.out, self.reward.rows
        arrays = {k: np.asarray(v, dtype=np.float32) for k, v in self.log.items() if k != "done"}
        np.savez_compressed(out / "traj.npz", **arrays, done=np.asarray(self.log["done"]), last_state=pos.astype(np.float32), last_velocity=vel.astype(np.float32), last_effort=torque.astype(np.float32),
                            terms_names=np.array(RW.TERMS), fps=FPS)
        (out / "rewards.json").write_text(json.dumps(rows))
        arm_speed = np.abs(arrays["velocity"][:, :6]).max(1)
        idle = (arm_speed < IDLE_DEG_S) & (np.abs(arrays["velocity"][:, 6]) < IDLE_DEG_S)
        tips = np.array([r["d_tip_m"] if r["d_tip_m"] is not None else np.nan for r in rows])
        table = np.array([r["table_n"] for r in rows])
        final = rows[-1]["objects"]
        summary = dict(episode=episode, problem=problem, seconds=round(len(rows) / FPS, 2), done=bool(rows[-1]["done"]), success=bool(rows[-1]["success"]),
                       placed=[n for n, o in final.items() if o["placed"]], not_placed={n: dict(inside=o["inside"], to_place_mm=round(o["d_goal_m"] * 1e3, 1), lift_mm=round(o["lift_m"] * 1e3, 1), off_desk=o["off_desk"]) for n, o in final.items() if not o["placed"]},
                       reward={**{k: round(float(arrays["terms"][:, j].sum()), 3) for j, k in enumerate(RW.TERMS)}, "return": round(float(arrays["terms"].sum()), 3)},
                       standing_still_s=round(float(idle[1:].sum()) / FPS, 2), fastest_joint_deg_s=round(float(arm_speed.max()), 1),
                       table=dict(seconds_touching=round(float((table > 1.0).sum()) / FPS, 2), max_n=round(float(table.max()), 1)),
                       nearest_tip_to_object_mm=None if np.isnan(tips).all() else round(float(np.nanmin(tips)) * 1e3, 1),
                       touched=sorted({b for r in rows for b in r["arm_touch"]}), **more)
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        keep = tiles[:: max(1, int(np.ceil(len(tiles) / 12)))]
        if keep:
            V1.sheet(keep, out / "sheet.png", cols=2, size=(960, 360))
        return summary


def run(folder, plan, out):
    spec = json.loads((folder / "episode.json").read_text())
    bodies = list(spec["objects"])
    wps = plan["waypoints"]
    robot = make_robot(folder)
    robot.connect()
    m, d = robot.model, robot.data
    rec = Recorder(robot, out)
    reward, log, ik = rec.reward, rec.log, Tip(folder, bodies)
    zero = robot._zero_deg[:6]
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    frames, marks, problem = {}, [], None
    ref_log, offset = [], np.zeros(3)

    def tick(arm_deg, grip_deg, ref=None, track=None):
        """One control tick (Recorder.tick); with a reference, move the offset toward what is missing."""
        obs, row = rec.tick(np.concatenate([arm_deg, [grip_deg]]))
        if ref is not None:
            ref_log.append(ref)
            past = ref_log[max(len(ref_log) - 1 - LAG, 0)]
            offset[:] = np.clip(offset + GAIN * (past - measured(track)), -OFFSET_MAX_M, OFFSET_MAX_M)
        return obs, row

    def measured(track):
        """Where the tip is; with a tracked body between both fingers, that body's xy instead of the tip's."""
        tip = reward.tip()
        if track is not None and reward.rows[-1]["objects"][track]["fingers"] == 2:
            tip[:2] = d.xpos[m.body(track).id][:2]
        return tip

    def mark(i, obs, ref):
        row = reward.rows[-1]
        tip = reward.tip()
        marks.append(dict(waypoint=i, t=round(row["t"], 2), tip=tip.round(4).tolist(), tip_off_reference_mm=None if ref is None else ((tip - ref) * 1e3).round(1).tolist(),
                          objects={n: dict(xyz=d.xpos[m.body(n).id].round(4).tolist(), fingers=o["fingers"], lift_mm=round(o["lift_m"] * 1e3, 1), to_place_mm=round(o["d_goal_m"] * 1e3, 1),
                                           inside=o["inside"], placed=o["placed"]) for n, o in row["objects"].items()}))
        frames[i] = np.hstack([obs[k] for k in CAMERAS])

    def to_deg(q):
        return np.degrees(q) - zero

    # park pose -> first waypoint, in joint space
    w = wps[0]
    q = ik(np.array([*w["xy"], w["z"]]), w.get("closing_deg"))
    if q is None:
        problem = "waypoint 0: the top pinch does not reach it"
        obs, row = tick(robot._ctrl_deg[:6].copy(), grip(w))
    else:
        start, goal = robot._ctrl_deg[:6].copy(), to_deg(q)
        n = max(int(np.ceil(np.abs(goal - start).max() / JOINT_SPEED * FPS)), 1)
        for k in range(n):
            obs, row = tick(start + (goal - start) * (k + 1) / n, grip(w))
        for _ in range(int(round(w.get("hold_s", 0.0) * FPS))):
            obs, row = tick(goal, grip(w))
        mark(0, obs, None)
    line = reference(wps, grip)
    switch = {i for i in range(1, len(wps)) if grip(wps[i]) != grip(wps[i - 1])}
    for k, (ref, _, grip_deg, track, arrived) in enumerate(line):
        if problem is not None or reward.done or reward.rows[-1]["t"] > MAX_S:
            break
        stop = next(j for j in range(k, len(line)) if line[j][4] in switch or j == len(line) - 1)
        ahead = line[min(k + LEAD, stop)]  # the arm is LEAD ticks behind its command; never look past a waypoint where the fingers switch
        q = ik(ahead[0] + offset, ahead[1])
        if q is None:
            problem = f"on the way to waypoint {next(x[4] for x in line[min(k + LEAD, stop):] if x[4] is not None)}: the top pinch does not reach {(ahead[0] + offset).round(3).tolist()}"
            break
        obs, row = tick(to_deg(q), grip_deg, ref, track)
        if arrived is not None:
            mark(arrived, obs, ref)
    if problem is None and not reward.done:
        ref, closing, grip_deg = line[-1][0], line[-1][1], line[-1][2]
        away = np.array([*(-ref[:2] / np.linalg.norm(ref[:2])), 1.0]) * END_MOVE_M
        for k in range(int(END_S * FPS)):
            q = ik(ref + away * min((k + 1) * END_SPEED / FPS / (END_MOVE_M * np.sqrt(2.0)), 1.0) + offset, closing)
            obs, row = tick(to_deg(q) if q is not None else log["action"][-1][:6], grip_deg)
            if reward.done:
                break
    summary = rec.save(folder.name, problem, [(f"waypoint {i}, t {next(mk['t'] for mk in marks if mk['waypoint'] == i)} s", frames[i]) for i in sorted(frames)], waypoints=marks)
    robot.disconnect()
    return summary


def main():
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        describe(folder)
    elif len(sys.argv) == 3:
        check(folder, json.loads(Path(sys.argv[2]).read_text()))
    else:
        print(json.dumps(run(folder, json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]))))


if __name__ == "__main__":
    main()
