"""Per-step dense staged reward of a small-objects episode in sim, read from the MuJoCo state once per control tick.

    reward = reach + contact + lift + move + place

Time, torque, table-force, and drop cost penalties are all 0 (``TIME_PER_S = 0.0``; raw ``t``, ``table_n``, ``contact_torque``,
and ``dropped`` counts are kept on each row purely as unpenalized physical diagnostics). Closer reach (-d), finger contact,
proper off-table lift, carrying toward the target, and placement each raise the step reward monotonically:

- ``reach``   = -REACH_PER_S * dt * (d_tip / REACH_FAR_M) to the active unplaced object (0 once properly lifted or inside its
                target container so off-centre / handle grasps are not penalized while carrying).
- ``contact`` = +CONTACT_PER_S * dt * (fingers / 2) (+0.075/s for 1 finger, +0.15/s for 2 fingers or inside its place).
- ``lift``    = +LIFT_PER_S * dt (+0.35/s) when **properly lifted** — held by fingers (``fingers > 0``), completely clear of
                the table (``off_table``: zero MuJoCo contacts with ``world`` body 0) and ``lift_m >= LIFT_CLEAR_M`` (falls back
                to ``lift_m >= LIFT_M`` when rescoring saved JSON rows without ``off_table``) — or when ``inside`` its place.
- ``move``    = +MOVE_PER_S * dt * (1 - min(d_goal / d_goal0, 1)) (+0.0..0.40/s) activated only while properly lifted (full
                +0.40/s when ``inside`` its place while settling).
- ``place``   = +PLACED (+2.0) once on the tick an object first satisfies ``placed`` (inside its place, untouched, slower than
                REST_SPEED for PLACED_HOLD_S).

For compatibility with dataset builders and trainers expecting the 5-tuple ``TERMS = ("progress", "time", "torque", "table", "drop")``,
each row sets ``progress = reach + contact + lift + move + place`` and ``time = torque = table = drop = 0.0``, so
``sum(row[k] for k in TERMS) == row["reward"]`` holds identically. ``rescore_rows(rows)`` recomputes every row's terms from its
saved raw geometry/contact fields using the exact same ``_score_tick`` function as ``StepReward.step()``.
"""

from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

from lerobot.utils.constants import DONE, REWARD, TRUNCATED

from .tube_task import ON_PEG_DEPTH_M, UPRIGHT_COS
from .twin_tasks import DESK_X, DESK_Y, REST_SPEED

TIME_PER_S = 0.0
REACH_PER_S = 1.0
REACH_FAR_M = 0.40
CONTACT_PER_S = 0.15
LIFT_PER_S = 0.35
MOVE_PER_S = 0.40
PLACED = 2.0

# Legacy scalar aliases kept for callers that inspect stage weights
REACH, CONTACT, LIFT, CARRY = 0.10, CONTACT_PER_S, LIFT_PER_S, MOVE_PER_S

LIFT_CLEAR_M = 0.01  # minimum height above rest z0 when MuJoCo confirms zero table contact (off_table=True)
LIFT_M = 0.03  # fallback height above rest z0 when rescoring legacy JSON rows without off_table
PLACED_HOLD_S = 0.3

# Pre-held starts (e.g. ``lego_hold``): object starts pinched off-table, so contact/lift are unearned (0.0);
# reward tracks goal distance (-d_goal), monotone closest-approach carry progress (+HOLD_MOVE_BONUS), and target dwell (+PLACED).
HOLD_MOVE_BONUS = 1.0
HOLD_GOAL_TOL_M = 0.0068  # <= 10 mm from slot center (target box half-extent is 3.2 mm -> 6.8 mm box distance)
HOLD_DWELL_S = 0.25

# Cost weights removed (0.0); thresholds retained only for unpenalized diagnostic readouts
TORQUE_PER_S, TORQUE_CLIP = 0.0, 2.0
TORQUE_THRESHOLD = (1.5, 3.5, 2.5, 0.5, 0.5, 0.5)
TABLE_PER_S, TABLE_FORCE_N, TABLE_CLIP = 0.0, 20.0, 2.0
DROP = 0.0
DROP_LIFT_M = 0.01

NUT_BORE_R_M = 0.0022  # small_objects.NUT_HOLE_R
NUT_NEAR_M = 0.015
ARM = ("link1", "link2", "link3", "link4", "link5", "link6", "gripper_end", "gripper_left", "gripper_right")  # without base_link on desk
FINGERS = ("gripper_left", "gripper_right")
STAGE_TERMS = ("time", "reach", "contact", "lift", "move", "place")
TERMS = ("progress", "time", "torque", "table", "drop")
REAL_STORE = Path("outputs/sim_rl/real_rewards")  # scripts/sim_builders/small_objects/make_real_rewards.py: <root name>.parquet
REAL_FPS = 30


def place_of(body: str) -> str | None:
    """The marker box an object body belongs in (``nut_holder`` for a nut, ``<body_name>_target`` for LEGO targets), None otherwise."""
    if body.startswith("plug_box") or body.startswith(("dice_cup", "screwdriver_case", "nut_holder", "lego_board", "lego_dist_", "lego_base_")):
        return None
    if body.startswith("lego_"):
        return f"{body}_target"
    if body.startswith("plug_"):
        return f"plug_box_region_{body.split('_')[1]}"
    return next(
        (place for kind, place in (("die", "dice_cup_region"), ("screwdriver", "screwdriver_case_region"), ("nut", "nut_holder")) if body.startswith(kind)),
        None,
    )


def is_properly_lifted(obj: dict) -> bool:
    """True when an object is held by gripper fingers and completely off the table (excluding pre-held starts)."""
    if bool(obj.get("pre_held", False)):
        return False
    fingers = int(obj.get("fingers", 0))
    lift_m = float(obj.get("lift_m", 0.0))
    if fingers <= 0:
        return False
    if "off_table" in obj and obj["off_table"] is not None:
        return bool(obj["off_table"]) and lift_m >= LIFT_CLEAR_M
    return lift_m >= LIFT_M


def is_held_off_table(obj: dict) -> bool:
    """True when an object is currently held by at least one gripper finger with zero table contact."""
    if int(obj.get("fingers", 0)) <= 0:
        return False
    if "off_table" in obj and obj["off_table"] is not None:
        return bool(obj["off_table"])
    return float(obj.get("lift_m", 0.0)) >= 0.0


def _detect_pre_held(objects0: dict[str, dict]) -> set[str]:
    """Objects that begin an episode already grasped off the table (``lego_hold`` coordinate-following scenes)."""
    return {
        name
        for name, o in (objects0 or {}).items()
        if bool(o.get("pre_held", False)) or is_held_off_table(o)
    }


def needs_rescore(rows: list[dict]) -> bool:
    """True when saved ``rl_rewards_ep*.json`` rows predate the current stage/pre-held scoring contract."""
    if not rows:
        return False
    r0 = rows[0]
    if "reach" not in r0 or "place" not in r0:
        return True
    if TIME_PER_S == 0.0 and any(float(r.get("time", 0.0)) != 0.0 for r in rows):
        return True
    objs0 = r0.get("objects") or {}
    if any(is_held_off_table(o) and not bool(o.get("pre_held", False)) for o in objs0.values()):
        return True
    return False


def real_terms(placed, dropped, contact_torque, table_n):
    """The five terms per frame of a real root (torque, table, and drop costs zeroed)."""
    n = len(placed)
    zeros = np.zeros(n, dtype=np.float64)
    return dict(
        progress=PLACED * np.asarray(placed, dtype=np.float64),
        time=np.full(n, -TIME_PER_S / REAL_FPS if TIME_PER_S else 0.0, dtype=np.float64),
        torque=zeros.copy(),
        table=zeros.copy(),
        drop=zeros.copy(),
    )


def reward_columns(root):
    """The store's columns of a real root in frame order, with the present weights."""
    t = pd.read_parquet(REAL_STORE / f"{Path(root).name}.parquet").sort_values("index")
    term = real_terms(
        t["reward.placed"].to_numpy(),
        t["reward.dropped"].to_numpy(),
        np.stack(t["reward.contact_torque"].to_numpy()),
        t["reward.table_n"].to_numpy(),
    )
    return {
        **{f"reward.{k}": term[k].astype(np.float32) for k in TERMS},
        REWARD: sum(term.values()).astype(np.float32),
        DONE: t[DONE].to_numpy(),
        TRUNCATED: t[TRUNCATED].to_numpy(),
        "reward.placed": t["reward.placed"].to_numpy(),
        "reward.released": t["reward.released"].to_numpy(),
        "episode_index": t["episode_index"].to_numpy(),
    }


def unit_events(rows):
    """Per tick of a run's reward rows: an object counts as placed for the first time; a unit ends without a place (an object
    was lifted and dropped outside its goal, or went off the desk)."""
    seen, placed, released = set(), np.zeros(len(rows), bool), np.zeros(len(rows), bool)
    for i, row in enumerate(rows):
        now = {name for name, o in row["objects"].items() if o["placed"]}
        placed[i] = bool(now - seen)
        was_dropped = int(row.get("dropped", 0)) > 0 or float(row.get("drop", 0.0)) < 0.0
        released[i] = not placed[i] and (was_dropped or (row["done"] and not row["success"]))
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


def _state_potential_and_rates(
    objects: dict[str, dict],
    d_goal0: dict[str, float],
    pre_held: set[str] | None = None,
) -> tuple[float, float | None, dict[str, float]]:
    """Compute diagnostic state stage score ``potential``, nearest tracking distance ``d_tip_m``, and per-second shaping rates."""
    potential = 0.0
    unplaced_candidates: list[tuple[float, float, float, float, float, float, bool]] = []
    d_tip_nearest: float | None = None
    pre_held_set = pre_held or set()

    for name, o in objects.items():
        d_tip = float(o["d_tip_m"])
        fingers = min(max(int(o.get("fingers", 0)), 0), 2)
        d_goal = float(o["d_goal_m"])
        d0 = max(float(d_goal0.get(name, o.get("d_goal0_m", max(d_goal, 1e-3)))), 1e-3)
        move_frac = 1.0 - min(d_goal / d0, 1.0)
        is_pre = name in pre_held_set or bool(o.get("pre_held", False))

        if is_pre:
            o["pre_held"] = True
            o["lifted"] = False
            held_now = is_held_off_table(o)
            if o["placed"]:
                potential += PLACED
                continue
            d_track = d_goal if held_now else (d_goal + d_tip)
            d_tip_nearest = d_track if d_tip_nearest is None else min(d_tip_nearest, d_track)
            c_rate = 0.0
            l_rate = 0.0
            m_rate = 0.0
            r_rate = 0.0 if (held_now and o["inside"]) else -REACH_PER_S * (d_track / REACH_FAR_M)
            hold_prog = HOLD_MOVE_BONUS * (move_frac if held_now else 0.0)
            potential += hold_prog
            unplaced_candidates.append((hold_prog, r_rate, c_rate, l_rate, m_rate, d_track, True))
            continue

        lifted = is_properly_lifted(o)
        o["lifted"] = lifted

        if o["placed"]:
            potential += PLACED
            continue

        d_tip_nearest = d_tip if d_tip_nearest is None else min(d_tip_nearest, d_tip)
        if o["inside"]:
            c_rate = CONTACT_PER_S
            l_rate = LIFT_PER_S
            m_rate = MOVE_PER_S
            r_rate = 0.0
            potential += CONTACT_PER_S + LIFT_PER_S + MOVE_PER_S
        else:
            c_rate = CONTACT_PER_S * (fingers / 2.0)
            l_rate = LIFT_PER_S if lifted else 0.0
            m_rate = MOVE_PER_S * move_frac if lifted else 0.0
            r_rate = 0.0 if lifted else -REACH_PER_S * (d_tip / REACH_FAR_M)
            potential += c_rate + l_rate + m_rate

        unplaced_candidates.append((c_rate + l_rate + m_rate, r_rate, c_rate, l_rate, m_rate, d_tip, False))

    if d_tip_nearest is None:
        potential += REACH
        rates = dict(time=0.0, reach=0.0, contact=0.0, lift=0.0, move=0.0)
    else:
        best_bonus, r_rate, c_rate, l_rate, m_rate, _, best_is_pre = max(unplaced_candidates, key=lambda item: (item[0], item[1]))
        if best_is_pre:
            reach_closeness = max(0.0, 1.0 - d_tip_nearest / REACH_FAR_M)
        else:
            reach_closeness = 1.0 if (best_bonus >= CONTACT_PER_S + LIFT_PER_S) else max(0.0, 1.0 - d_tip_nearest / REACH_FAR_M)
        potential += REACH * reach_closeness
        rates = dict(time=-TIME_PER_S if TIME_PER_S else 0.0, reach=r_rate, contact=c_rate, lift=l_rate, move=m_rate)

    return float(potential), d_tip_nearest, rates


def _score_tick(
    objects: dict[str, dict],
    d_goal0: dict[str, float],
    dt: float,
    seen_placed: set[str],
    armed: dict[str, bool],
    done: bool,
    *,
    pre_held: set[str] | None = None,
    best_hold_frac: dict[str, float] | None = None,
    hold_dwell_s: dict[str, float] | None = None,
) -> tuple[dict, float, float | None, bool, bool]:
    """Single source-of-truth step scorer shared by ``StepReward.step`` and ``rescore_rows``."""
    pre_held_set = pre_held or set()
    if pre_held_set:
        for name in pre_held_set:
            o = objects.get(name)
            if o is None:
                continue
            if name in seen_placed:
                o["placed"] = True
                continue
            if done:
                continue
            held_now = is_held_off_table(o)
            if o["placed"]:
                if hold_dwell_s is not None:
                    hold_dwell_s[name] = HOLD_DWELL_S
            elif held_now and float(o["d_goal_m"]) <= HOLD_GOAL_TOL_M:
                if hold_dwell_s is not None:
                    hold_dwell_s[name] = hold_dwell_s.get(name, 0.0) + dt
                    if hold_dwell_s[name] >= HOLD_DWELL_S:
                        o["placed"] = True
            elif hold_dwell_s is not None:
                hold_dwell_s[name] = 0.0

    potential, d_tip_nearest, rates = _state_potential_and_rates(objects, d_goal0, pre_held=pre_held_set)
    stage_vals = dict.fromkeys(STAGE_TERMS, 0.0)
    dropped_now = 0

    success = False
    if not done:
        hold_move_step = 0.0
        if pre_held_set and best_hold_frac is not None:
            for name in pre_held_set:
                o = objects.get(name)
                if o is None:
                    continue
                prev_best = best_hold_frac.get(name, 0.0)
                if o["placed"] and name not in seen_placed:
                    if 1.0 > prev_best:
                        hold_move_step += HOLD_MOVE_BONUS * (1.0 - prev_best)
                        best_hold_frac[name] = 1.0
                elif is_held_off_table(o):
                    d0 = max(float(d_goal0.get(name, o.get("d_goal0_m", max(float(o["d_goal_m"]), 1e-3)))), 1e-3)
                    frac = 1.0 - min(float(o["d_goal_m"]) / d0, 1.0)
                    if frac > prev_best:
                        hold_move_step += HOLD_MOVE_BONUS * (frac - prev_best)
                        best_hold_frac[name] = frac

        newly_placed = [name for name, o in objects.items() if o["placed"] and name not in seen_placed]
        seen_placed.update(newly_placed)
        stage_vals["place"] = PLACED * len(newly_placed)
        stage_vals["time"] = rates["time"] * dt
        stage_vals["reach"] = rates["reach"] * dt
        stage_vals["contact"] = rates["contact"] * dt
        stage_vals["lift"] = rates["lift"] * dt
        stage_vals["move"] = rates["move"] * dt + hold_move_step

        for name, o in objects.items():
            if name in pre_held_set or bool(o.get("pre_held", False)):
                if is_held_off_table(o):
                    armed[name] = True
                elif armed.get(name, False) and not o["fingers"] and not o["placed"] and (o["off_desk"] or not o["over"]):
                    armed[name] = False
                    dropped_now += 1
            elif o["lifted"]:
                armed[name] = True
            elif armed.get(name, False) and not o["fingers"] and not o["placed"] and (
                o["off_desk"] or (float(o["lift_m"]) < DROP_LIFT_M and not o["over"])
            ):
                armed[name] = False
                dropped_now += 1

        success = bool(objects) and all(bool(o["placed"]) for o in objects.values())
        done = success or any(bool(o["off_desk"]) for o in objects.values())
    else:
        success = bool(objects) and all(bool(o["placed"]) for o in objects.values())

    bonus = stage_vals["contact"] + stage_vals["lift"] + stage_vals["move"] + stage_vals["place"]
    progress = stage_vals["reach"] + bonus
    reward = stage_vals["time"] + progress
    scored = {
        **stage_vals,
        "bonus": bonus,
        "progress": progress,
        "torque": 0.0,
        "table": 0.0,
        "drop": 0.0,
        "dropped": dropped_now,
        "reward": reward,
        "done": done,
        "success": success,
    }
    return scored, potential, d_tip_nearest, done, success


def rescore_rows(rows: list[dict], dt: float | None = None) -> list[dict]:
    """Recompute per-tick staged RL reward terms on saved ``rl_rewards_ep*.json`` rows without re-running MuJoCo."""
    if not rows:
        return []
    if dt is None:
        if len(rows) >= 2 and rows[1].get("t") is not None and rows[0].get("t") is not None:
            inferred = float(rows[1]["t"]) - float(rows[0]["t"])
            dt = inferred if inferred > 1e-6 else 1.0 / REAL_FPS
        else:
            dt = 1.0 / REAL_FPS

    first_objs = rows[0].get("objects") or {}
    pre_held = _detect_pre_held(first_objs)
    d_goal0 = {
        name: max(float(o.get("d_goal0_m", o["d_goal_m"])), 1e-3)
        for name, o in first_objs.items()
    }
    seen_placed: set[str] = set()
    armed: dict[str, bool] = {name: (name in pre_held) for name in first_objs}
    best_hold_frac: dict[str, float] = dict.fromkeys(pre_held, 0.0)
    hold_dwell_s: dict[str, float] = dict.fromkeys(pre_held, 0.0)
    done = False
    out: list[dict] = []

    for r in rows:
        objs_copy = {name: dict(o) for name, o in (r.get("objects") or {}).items()}
        for name, o in objs_copy.items():
            if name not in d_goal0:
                d_goal0[name] = max(float(o.get("d_goal0_m", o["d_goal_m"])), 1e-3)
            o.setdefault("d_goal0_m", d_goal0[name])
            if name in pre_held:
                o["pre_held"] = True
            else:
                o.pop("pre_held", None)
        scored, potential, d_tip_nearest, done, _ = _score_tick(
            objs_copy,
            d_goal0,
            dt,
            seen_placed,
            armed,
            done,
            pre_held=pre_held,
            best_hold_frac=best_hold_frac,
            hold_dwell_s=hold_dwell_s,
        )
        updated = dict(r)
        updated.update(
            **scored,
            potential=potential,
            d_tip_m=d_tip_nearest,
            objects=objs_copy,
        )
        out.append(updated)
    return out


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
        self.seen_placed: set[str] = set()
        self.still_since: dict[str, float | None] = dict.fromkeys(self.objects)
        self.last_xyz = {name: self.data.xpos[b].copy() for name, b in self.objects.items()}
        self.z0 = {name: float(self.data.xpos[b][2]) for name, b in self.objects.items()}
        self.d_goal0 = {name: max(self._goal(name)[0], 1e-3) for name in self.objects}
        self.t0 = float(self.data.time)
        self.pre_held: set[str] = set()
        raw0 = self._raw_state()
        self.pre_held = _detect_pre_held(raw0["objects"])
        self.armed = {name: (name in self.pre_held) for name in self.objects}
        self.best_hold_frac: dict[str, float] = dict.fromkeys(self.pre_held, 0.0)
        self.hold_dwell_s: dict[str, float] = dict.fromkeys(self.pre_held, 0.0)
        pot0, _, _ = _state_potential_and_rates(raw0["objects"], self.d_goal0, pre_held=self.pre_held)
        self.potential = pot0
        self.potential0 = float(pot0)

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
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, place)
        g = m.geom("lego_board_region").id if (gid < 0 and place.endswith("_target")) else gid
        local = d.geom_xmat[g].reshape(3, 3).T @ (p - d.geom_xpos[g])
        out = np.maximum(0.0, np.abs(local) - m.geom_size[g])
        return float(np.linalg.norm(out[:2])), not out[:2].any(), not out.any()

    def _raw_state(self) -> dict:
        """Raw physical state of the present tick from MuJoCo."""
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
        objects = {}
        for name, b in self.objects.items():
            p = d.xpos[b]
            d_goal, over, inside = self._goal(name)
            fingers = sum(f in touching[b] for f in self.fingers)
            gripper = bool(touching[b] & self.arm)
            off_table = 0 not in touching[b]
            lift = float(p[2]) - self.z0[name]
            speed = float(np.linalg.norm(p - self.last_xyz[name])) / self.dt
            self.last_xyz[name] = p.copy()
            still = inside and not gripper and speed < REST_SPEED
            self.still_since[name] = None if not still else (t if self.still_since[name] is None else self.still_since[name])
            placed = still and t - self.still_since[name] >= PLACED_HOLD_S
            off_desk = not (DESK_X[0] < p[0] < DESK_X[1] and DESK_Y[0] < p[1] < DESK_Y[1])
            obj_dict = dict(
                d_tip_m=float(np.linalg.norm(tip - p)),
                fingers=fingers,
                off_table=off_table,
                lift_m=lift,
                d_goal_m=d_goal,
                d_goal0_m=self.d_goal0[name],
                over=over,
                inside=inside,
                placed=placed,
                off_desk=off_desk,
            )
            if name in self.pre_held:
                obj_dict["pre_held"] = True
            obj_dict["lifted"] = is_properly_lifted(obj_dict)
            objects[name] = obj_dict
        return dict(
            t=t,
            table_n=table_n,
            contact_torque=d.qfrc_constraint[self.arm_dofs].tolist(),
            arm_touch=sorted(arm_touch),
            objects=objects,
        )

    def step(self) -> dict:
        """One control tick after physics: staged terms, ``reward``, ``done``, and raw quantities (appended to ``rows``)."""
        raw = self._raw_state()
        scored, potential, d_tip_nearest, self.done, self.success = _score_tick(
            raw["objects"],
            self.d_goal0,
            self.dt,
            self.seen_placed,
            self.armed,
            self.done,
            pre_held=self.pre_held,
            best_hold_frac=self.best_hold_frac,
            hold_dwell_s=self.hold_dwell_s,
        )
        self.potential = potential
        row = {
            **scored,
            "t": raw["t"],
            "potential": potential,
            "d_tip_m": d_tip_nearest,
            "table_n": raw["table_n"],
            "contact_torque": raw["contact_torque"],
            "arm_touch": raw["arm_touch"],
            "objects": raw["objects"],
        }
        self.rows.append(row)
        return row

    def episode_summary(self) -> dict:
        return summarize_rows(self.rows, potential0=self.potential0, dt=self.dt)


def summarize_rows(rows: list[dict], potential0: float | None = None, dt: float = 1.0 / REAL_FPS) -> dict:
    """Episode-level RL reward breakdown and physical diagnostics from ``StepReward.rows`` (rescores legacy rows automatically)."""
    if not rows:
        return {}
    if needs_rescore(rows):
        rows = rescore_rows(rows, dt=dt)
        potential0 = None
    if len(rows) >= 2 and rows[1].get("t") is not None and rows[0].get("t") is not None:
        inferred = float(rows[1]["t"]) - float(rows[0]["t"])
        if inferred > 1e-6:
            dt = inferred
    if potential0 is None:
        potential0 = float(rows[0]["potential"])

    stage_sums = {k: float(sum(float(r[k]) for r in rows)) for k in STAGE_TERMS}
    bonus = stage_sums["contact"] + stage_sums["lift"] + stage_sums["move"] + stage_sums["place"]
    cost = stage_sums["time"] + stage_sums["reach"]
    progress = stage_sums["reach"] + bonus
    ret = stage_sums["time"] + progress
    seconds = max(float(rows[-1]["t"]), dt)

    last_objs = rows[-1]["objects"]
    n_objects = max(len(last_objs), 1)
    placed = sum(bool(o["placed"]) for o in last_objs.values())
    off_desk = any(any(bool(o["off_desk"]) for o in r["objects"].values()) for r in rows)
    drops = sum(int(r.get("dropped", 0)) for r in rows)
    d_tips = [float(r["d_tip_m"]) for r in rows if r["d_tip_m"] is not None]
    min_d_tip_m = min(d_tips) if d_tips else 0.0
    mean_d_tip_m = (sum(d_tips) / len(d_tips)) if d_tips else 0.0
    end_d_tip_m = d_tips[-1] if d_tips else 0.0

    contact_s = sum(dt for r in rows if any(int(o.get("fingers", 0)) > 0 for o in r["objects"].values()))
    lifted_s = sum(
        dt
        for r in rows
        if any(not bool(o.get("pre_held", False)) and bool(o.get("lifted") or is_properly_lifted(o)) for o in r["objects"].values())
    )

    lifts = [0.0 if bool(o.get("pre_held", False)) else float(o["lift_m"]) for r in rows for o in r["objects"].values()]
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
        rate_per_s=round(ret / seconds, 4),
        time=round(stage_sums["time"], 4),
        reach=round(stage_sums["reach"], 4),
        bonus=round(bonus, 4),
        contact=round(stage_sums["contact"], 4),
        lift=round(stage_sums["lift"], 4),
        move=round(stage_sums["move"], 4),
        place=round(stage_sums["place"], 4),
        progress=round(progress, 4),
        progress_per_obj=round(progress / n_objects, 4),
        cost=round(cost, 4),
        cost_per_s=round(cost / seconds, 4),
        torque=0.0,
        table=0.0,
        drop=0.0,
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
        mean_d_tip_cm=round(mean_d_tip_m * 100.0, 2),
        end_d_tip_cm=round(end_d_tip_m * 100.0, 2),
        contact_s=round(contact_s, 2),
        lifted_s=round(lifted_s, 2),
        max_lift_cm=round(max_lift_m * 100.0, 2),
        min_d_goal_cm=round(min_d_goal_m * 100.0, 2),
        max_table_n=round(max_table_n, 1),
        table_contact_s=round(table_contact_s, 2),
        max_torque_x_threshold=round(max_torque_ratio, 2),
        success=bool(rows[-1]["success"]),
    )
