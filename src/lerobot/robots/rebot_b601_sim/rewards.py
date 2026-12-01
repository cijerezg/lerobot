"""Per-step reward of a small objects episode in the sim, read from the MuJoCo state once per control tick.

    reward = progress + time + torque + table + drop

- progress = the change of ``potential`` since the last tick. The potential is a function of the state alone, so going back
  and forth earns nothing:

      potential = REACH * (1 - d_tip / REACH_FAR_M)              tip to the nearest object not yet placed (all placed: REACH)
                + per object  PLACED                             when it is placed
                              CONTACT + LIFT + CARRY             inside its place, not placed yet (held, or still moving)
                              else CONTACT * fingers touching it / 2
                                 + LIFT * lift / LIFT_M          lift = centre above its height at the reset, up to LIFT_M
                                 + CARRY * (1 - d_goal / d_goal at the reset) * lift / LIFT_M

  d_goal = horizontal distance from the object's centre to the footprint of its place (the marker box
  ``<container>_region[_<colour>]`` of small_objects.py; the nut: to the axis of the holder's pin). Placed = inside the
  marker box (the nut: on the pin as tube_task.py has it), no gripper contact, slower than REST_SPEED for PLACED_HOLD_S.
- time = -TIME_PER_S * dt until every object is placed.
- torque = -TORQUE_PER_S * dt * sum over the arm joints of how far the contact torque is over its threshold (in thresholds,
  at most TORQUE_CLIP). Contact torque = what the contacts of the arm and the fingers put on the joint (qfrc_constraint;
  it holds the joint's 0.2 N*m friction too). The servo torque itself will not do: unfolding from the park pose in free air
  takes 7.5 N*m on shoulder_lift, as much as a 20 N press on the table.
- table = -TABLE_PER_S * dt * (force of the arm and the fingers on the desk / TABLE_FORCE_N, at most TABLE_CLIP).
- drop = -DROP once each time an object that was lifted in the fingers is back down (or off the desk) with no finger on it
  and not over its place.

``step()`` returns the terms, the reward and ``done`` (every object placed, or one off the desk); ``rows`` keeps one dict per
tick with the terms and the raw quantities behind them (distances, lift, contacts, forces, ``arm_touch`` = every body the arm
or the fingers touch), so other weights can be tried on the same rollout. Weights: the first values with the torque weight halved (user, 2026-11-28).
The critic's unit is one object: a unit ends on the tick an object counts as placed for the first time, or without a place
(``unit_events``: a drop is charged, an object is off the desk), or at the time limit of a unit; the cut, the limit and the
failure reward are applied when the data is read (rl/tinyflux/transitions.py ``units``). The collector
(scripts/sim_builders/small_objects/collect_round.py) stops the episode at the first unit that reaches the limit.
"""

from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

from lerobot.utils.constants import DONE, REWARD, TRUNCATED

from .tube_task import ON_PEG_DEPTH_M, UPRIGHT_COS
from .twin_tasks import DESK_X, DESK_Y, REST_SPEED

REACH, CONTACT, LIFT, CARRY, PLACED = 0.2, 0.1, 0.2, 0.5, 2.0
REACH_FAR_M = 0.40
LIFT_M = 0.03
PLACED_HOLD_S = 0.3
TIME_PER_S = 0.02
TORQUE_PER_S, TORQUE_CLIP = 0.25, 2.0  # 0.5 until 2026-11-28 (outputs/sim_rl/round0/trajectories were logged with 0.5)
TORQUE_THRESHOLD = (1.5, 3.5, 2.5, 0.5, 0.5, 0.5)  # N*m per arm joint: half of what the real table contacts (20 N) put on shoulder_lift / elbow_flex / wrist_flex
TABLE_PER_S, TABLE_FORCE_N, TABLE_CLIP = 0.5, 20.0, 2.0  # 20 N = the plateau of the real table contacts
DROP = 0.5
DROP_LIFT_M = 0.01
NUT_BORE_R_M = 0.0022  # small_objects.NUT_HOLE_R
NUT_NEAR_M = 0.015
ARM = ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_end", "gripper_left", "gripper_right")  # without the base, which stands on the desk
FINGERS = ("gripper_left", "gripper_right")
TERMS = ("progress", "time", "torque", "table", "drop")
REAL_STORE = Path("outputs/sim_rl/real_rewards")  # scripts/sim_builders/small_objects/make_real_rewards.py: <root name>.parquet
REAL_FPS = 30


def place_of(body: str) -> str | None:
    """The marker box an object body belongs in (``nut_holder`` for a nut), None for any other body."""
    if body.startswith("plug_box") or body.startswith(("dice_cup", "screwdriver_case", "nut_holder")):
        return None
    if body.startswith("plug_"):
        return f"plug_box_region_{body.split('_')[1]}"
    return next((place for kind, place in (("die", "dice_cup_region"), ("screwdriver", "screwdriver_case_region"), ("nut", "nut_holder")) if body.startswith(kind)), None)


def real_terms(placed, dropped, contact_torque, table_n):
    """The five terms per frame of a real root with the weights above, from what the store keeps of them."""
    over = np.clip((np.abs(contact_torque) - TORQUE_THRESHOLD) / TORQUE_THRESHOLD, 0.0, TORQUE_CLIP)
    return dict(progress=PLACED * placed, time=np.full(len(placed), -TIME_PER_S / REAL_FPS), torque=-TORQUE_PER_S / REAL_FPS * over.sum(1),
                table=-TABLE_PER_S / REAL_FPS * np.minimum(table_n / TABLE_FORCE_N, TABLE_CLIP), drop=-DROP * dropped)


def reward_columns(root):
    """The store's columns of a real root in frame order (the columns a sim root has in its parquet files), the terms and
    next.reward with the present weights."""
    t = pd.read_parquet(REAL_STORE / f"{Path(root).name}.parquet").sort_values("index")
    term = real_terms(t["reward.placed"].to_numpy(), t["reward.dropped"].to_numpy(), np.stack(t["reward.contact_torque"].to_numpy()), t["reward.table_n"].to_numpy())
    return {**{f"reward.{k}": term[k].astype(np.float32) for k in TERMS}, REWARD: sum(term.values()).astype(np.float32), DONE: t[DONE].to_numpy(), TRUNCATED: t[TRUNCATED].to_numpy(),
            "reward.placed": t["reward.placed"].to_numpy(), "reward.released": t["reward.released"].to_numpy(), "episode_index": t["episode_index"].to_numpy()}


def unit_events(rows):
    """Per tick of a run's reward rows: an object counts as placed for the first time; a unit ends without a place (a drop
    is charged, or an object is off the desk)."""
    seen, placed, released = set(), np.zeros(len(rows), bool), np.zeros(len(rows), bool)
    for i, row in enumerate(rows):
        now = {name for name, o in row["objects"].items() if o["placed"]}
        placed[i] = bool(now - seen)
        released[i] = not placed[i] and (row["drop"] < 0 or (row["done"] and not row["success"]))
        seen |= now
    return placed, released


def fingertip(model: mujoco.MjModel) -> tuple[np.ndarray, float]:
    """The fingers' long axis in the gripper_end frame and how far the tips are along it (the finger meshes' far end)."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    ge = model.body("gripper_end").id
    R, o = d.xmat[ge].reshape(3, 3), d.xpos[ge]
    pts = []
    for g in range(model.ngeom):
        if model.body(model.geom_bodyid[g]).name in FINGERS and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (model.geom_contype[g] | model.geom_conaffinity[g]):
            mesh = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            pts.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - o) @ R)
    pts = np.vstack(pts)
    slide = int(np.argmax(np.abs((d.xpos[model.body(FINGERS[1]).id] - d.xpos[model.body(FINGERS[0]).id]) @ R)))
    axis = int(np.argmax(np.where(np.arange(3) == slide, -1, np.ptp(pts, axis=0))))
    sign = -np.sign(pts[:, axis].mean())
    approach = np.zeros(3)
    approach[axis] = sign
    return approach, float(np.percentile(pts[:, axis] * sign, 98))


class StepReward:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, fps: int = 30) -> None:
        self.model, self.data, self.dt = model, data, 1.0 / fps
        self.objects = {model.body(b).name: model.body(b).id for b in range(model.nbody) if place_of(model.body(b).name) is not None}
        self.fingers = [model.body(n).id for n in FINGERS]
        self.arm = {model.body(n).id for n in ARM}
        self.ge = model.body("gripper_end").id
        self.approach, self.tip_len = fingertip(model)
        self.arm_dofs = [int(model.jnt_dofadr[model.joint(f"joint{i}").id]) for i in range(1, 7)]
        self.reset()

    def reset(self) -> None:
        """Call with the scene settled at its start: the objects' heights and distances to their places are taken here."""
        self.rows: list[dict] = []
        self.done = False
        self.success = False
        self.armed = dict.fromkeys(self.objects, False)  # lifted in the fingers: a drop can follow
        self.still_since: dict[str, float | None] = dict.fromkeys(self.objects)
        self.last_xyz = {name: self.data.xpos[b].copy() for name, b in self.objects.items()}
        self.z0 = {name: float(self.data.xpos[b][2]) for name, b in self.objects.items()}
        self.d_goal0 = {name: max(self._goal(name)[0], 1e-3) for name in self.objects}
        self.t0 = float(self.data.time)
        self.potential = self._state()[0]
        self.potential0 = float(self.potential)

    def tip(self) -> np.ndarray:
        return self.data.xpos[self.ge] + self.tip_len * (self.data.xmat[self.ge].reshape(3, 3) @ self.approach)

    def _goal(self, name: str) -> tuple[float, bool, bool]:
        """(horizontal distance of the object to its place, over the place, in the place)."""
        m, d = self.model, self.data
        p = d.xpos[self.objects[name]]
        place = place_of(name)
        if place == "nut_holder":
            holder, peg = m.body(place).id, m.geom(f"{place}_peg").id
            rel = d.xmat[holder].reshape(3, 3).T @ (p - d.xpos[holder])
            off = float(np.linalg.norm(rel[:2]))
            depth = float(m.geom_pos[peg][2] + m.geom_size[peg][1] + m.geom_size[peg][0] - rel[2])
            upright = abs(float(d.xmat[self.objects[name]].reshape(3, 3)[:, 2] @ d.xmat[holder].reshape(3, 3)[:, 2]))
            return off, off < NUT_NEAR_M, off < NUT_BORE_R_M and depth > ON_PEG_DEPTH_M and upright > UPRIGHT_COS
        g = m.geom(place).id
        local = d.geom_xmat[g].reshape(3, 3).T @ (p - d.geom_xpos[g])
        out = np.maximum(0.0, np.abs(local) - m.geom_size[g])
        return float(np.linalg.norm(out[:2])), not out[:2].any(), not out.any()

    def _state(self) -> tuple[float, dict]:
        """(potential, raw quantities) of the present state."""
        m, d = self.model, self.data
        touching: dict[int, set[int]] = {b: set() for b in self.objects.values()}
        table_n, force, arm_touch = 0.0, np.zeros(6), set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in self.arm) != (b2 in self.arm):
                arm_touch.add(m.body(b2 if b1 in self.arm else b1).name)
            if b1 in touching:
                touching[b1].add(b2)
            if b2 in touching:
                touching[b2].add(b1)
            if (b1 == 0 and b2 in self.arm) or (b2 == 0 and b1 in self.arm):
                mujoco.mj_contactForce(m, d, i, force)
                table_n += float(force[0])
        tip, t = self.tip(), float(d.time) - self.t0
        objects, potential, d_tip = {}, 0.0, None
        for name, b in self.objects.items():
            p = d.xpos[b]
            d_goal, over, inside = self._goal(name)
            fingers = sum(f in touching[b] for f in self.fingers)
            gripper = bool(touching[b] & self.arm)
            lift = float(p[2]) - self.z0[name]
            speed = float(np.linalg.norm(p - self.last_xyz[name])) / self.dt
            self.last_xyz[name] = p.copy()
            still = inside and not gripper and speed < REST_SPEED
            self.still_since[name] = None if not still else (t if self.still_since[name] is None else self.still_since[name])
            placed = still and t - self.still_since[name] >= PLACED_HOLD_S
            lifted = float(np.clip(lift / LIFT_M, 0.0, 1.0))
            off_desk = not (DESK_X[0] < p[0] < DESK_X[1] and DESK_Y[0] < p[1] < DESK_Y[1])
            if placed:
                potential += PLACED
            elif inside:
                potential += CONTACT + LIFT + CARRY
            else:
                potential += CONTACT * fingers / 2 + LIFT * lifted + CARRY * (1.0 - min(d_goal / self.d_goal0[name], 1.0)) * lifted
                d_tip = min(d_tip or np.inf, float(np.linalg.norm(tip - p)))
            objects[name] = dict(d_tip_m=float(np.linalg.norm(tip - p)), fingers=fingers, lift_m=lift, d_goal_m=d_goal, over=over, inside=inside, placed=placed, off_desk=off_desk)
        potential += REACH * (1.0 if d_tip is None else 1.0 - min(d_tip / REACH_FAR_M, 1.0))
        return potential, dict(t=t, potential=potential, d_tip_m=d_tip, table_n=table_n, contact_torque=d.qfrc_constraint[self.arm_dofs].tolist(), arm_touch=sorted(arm_touch), objects=objects)

    def step(self) -> dict:
        """One control tick after the physics: the terms, ``reward``, ``done`` and the raw quantities (also appended to ``rows``)."""
        potential, raw = self._state()
        row = dict.fromkeys(TERMS, 0.0)
        if not self.done:
            row["progress"] = potential - self.potential
            row["time"] = -TIME_PER_S * self.dt
            over = np.clip((np.abs(raw["contact_torque"]) - TORQUE_THRESHOLD) / TORQUE_THRESHOLD, 0.0, TORQUE_CLIP)
            row["torque"] = -TORQUE_PER_S * self.dt * float(over.sum())
            row["table"] = -TABLE_PER_S * self.dt * min(raw["table_n"] / TABLE_FORCE_N, TABLE_CLIP)
            for name, o in raw["objects"].items():
                if o["fingers"] and o["lift_m"] > LIFT_M:
                    self.armed[name] = True
                elif self.armed[name] and not o["fingers"] and not o["placed"] and (o["off_desk"] or (o["lift_m"] < DROP_LIFT_M and not o["over"])):
                    self.armed[name] = False
                    row["drop"] -= DROP
            self.success = all(o["placed"] for o in raw["objects"].values())
            self.done = self.success or any(o["off_desk"] for o in raw["objects"].values())
        self.potential = potential
        row.update(reward=sum(row[k] for k in TERMS), done=self.done, success=self.success, **raw)
        self.rows.append(row)
        return row

    def episode_summary(self) -> dict:
        return summarize_rows(self.rows, potential0=self.potential0, dt=self.dt)


def summarize_rows(rows: list[dict], potential0: float | None = None, dt: float = 1.0 / REAL_FPS) -> dict:
    """Episode-level RL reward breakdown and physical diagnostics from ``StepReward.rows``."""
    if not rows:
        return {}
    if potential0 is None:
        potential0 = float(rows[0]["potential"] - rows[0]["progress"])
    terms = {k: float(sum(r[k] for r in rows)) for k in TERMS}
    cost = terms["time"] + terms["torque"] + terms["table"] + terms["drop"]
    ret = terms["progress"] + cost
    seconds = max(float(rows[-1]["t"]), dt)
    last_objs = rows[-1]["objects"]
    n_objects = max(len(last_objs), 1)
    placed = sum(bool(o["placed"]) for o in last_objs.values())
    off_desk = any(any(bool(o["off_desk"]) for o in r["objects"].values()) for r in rows)
    drops = sum(int(round(-r["drop"] / DROP)) for r in rows if r["drop"] < 0)
    d_tips = [float(r["d_tip_m"]) for r in rows if r["d_tip_m"] is not None]
    min_d_tip_m = min(d_tips) if d_tips else 0.0
    lifts = [float(o["lift_m"]) for r in rows for o in r["objects"].values()]
    max_lift_m = max(lifts) if lifts else 0.0
    d_goals = [float(o["d_goal_m"]) for r in rows for o in r["objects"].values()]
    min_d_goal_m = min(d_goals) if d_goals else 0.0
    max_table_n = max(float(r["table_n"]) for r in rows)
    table_contact_s = sum(dt for r in rows if float(r["table_n"]) > 1.0)
    max_torque_ratio = max(float((np.abs(r["contact_torque"]) / TORQUE_THRESHOLD).max()) for r in rows)
    end_potential = float(rows[-1]["potential"])
    peak_potential = max(float(potential0), *(float(r["potential"]) for r in rows))
    return dict(
        ret=round(ret, 4),
        return_per_obj=round(ret / n_objects, 4),
        progress=round(terms["progress"], 4),
        progress_per_obj=round(terms["progress"] / n_objects, 4),
        cost=round(cost, 4),
        cost_per_s=round(cost / seconds, 4),
        time=round(terms["time"], 4),
        torque=round(terms["torque"], 4),
        table=round(terms["table"], 4),
        drop=round(terms["drop"], 4),
        potential0=round(float(potential0), 4),
        end_potential=round(end_potential, 4),
        peak_potential=round(peak_potential, 4),
        n_objects=int(len(last_objs)),
        placed=int(placed),
        placed_fraction=round(placed / n_objects, 4),
        drops=int(drops),
        off_desk=bool(off_desk),
        seconds=round(seconds, 2),
        min_d_tip_cm=round(min_d_tip_m * 100.0, 2),
        max_lift_cm=round(max_lift_m * 100.0, 2),
        min_d_goal_cm=round(min_d_goal_m * 100.0, 2),
        max_table_n=round(max_table_n, 1),
        table_contact_s=round(table_contact_s, 2),
        max_torque_x_threshold=round(max_torque_ratio, 2),
        success=bool(rows[-1]["success"]),
    )
