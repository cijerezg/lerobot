"""One-shot capture of ``lego_hold`` sim scenes for the FlowDPG critic probe.

The arm starts holding a LEGO brick above the green board (``tasks.py`` tier ``lego_hold``); we record ``history_ticks``
consecutive 30 Hz observations with the arm commanded to hold its start pose (the last frame is "now"), plus the scene
geometry needed to score / move targets (board pose, held brick, gripper TCP, target slot, every same-orientation span).

Frames: MuJoCo world. The robot ``base_link`` sits at the world origin with identity orientation (+X forward, +Y left,
+Z up), so world == robot base frame. Lengths in metres.

TCP = midpoint of the two finger pad box geoms (``gripper_left_pad`` / ``gripper_right_pad``) world centres. Also stored:
``finger_body_mid`` (midpoint of the ``gripper_left`` / ``gripper_right`` body origins = ``TaskScorer.midpoint()``,
which sits ~4 cm behind the tips) and ``gripper_end`` (the flange body origin).

Run (all 16 layouts):
    PYTHONPATH=lerobot/src MUJOCO_GL=egl ./.venv/bin/python -m lerobot.rl.flowdpg.lego_hold_probe.capture --layouts all
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import MujocoCameraConfig, RebotB601SimRobotConfig
from lerobot.robots.rebot_b601_sim.lego_task import BOARD_H, BOARD_NX, BOARD_NY, BRICK_H, LegoPlacement, board_stud_xy
from lerobot.robots.rebot_b601_sim.rebot_b601_sim import RebotB601Sim
from lerobot.robots.rebot_b601_sim.tasks import _LEGO_HOLD_PLACEMENTS, LEGO_HOLD_LAYOUTS, task_for

DEFAULT_OUT = Path("outputs/analysis/critic_lego_hold/captures")
CAMERAS = ("top", "wrist")
ARRAY_KEYS = ("top", "wrist", "wrist_depth", "pos", "vel", "torque", "brick_pos", "tcp_pos")


# ----------------------------------------------------------------------------------------------------------------------
# Robot
# ----------------------------------------------------------------------------------------------------------------------
def make_sim_robot(scene: str, registry_overrides: bool = True) -> RebotB601Sim:
    """The ``env.robot`` of ``config_rl_sim_lego_hold.yaml`` for ``scene`` (e.g. ``lego_hold_h_left_2x2_p1``).

    ``registry_overrides`` additionally applies the layout's ``Task.robot`` fields exactly as ``run_sim_eval.sh`` does
    (``tasks.py overrides``: for lego_hold = gripper_force_cap 10, joint_zero_offset_deg, **base_flex 500**). False =
    the yaml section verbatim (rigid base)."""
    cfg = dict(
        scene=scene,
        id=f"rebot_sim_{scene}",
        fps=30,
        substeps=17,
        gravcomp=True,
        pos_vel_velocity=[50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 180.0],
        gripper_force_cap=10.0,
        joint_zero_offset_deg=[0.0, -3.43, 0.0, 0.0, 0.0, 0.0, 0.0],
        auto_subtasks=True,
        inference_delay_steps=13,
        cameras={
            "wrist": MujocoCameraConfig(camera="wrist", use_depth=True, height=480, width=640, fps=30),
            "top": MujocoCameraConfig(camera="ext", height=480, width=640, fps=30),
        },
    )
    if registry_overrides:
        for name, value in task_for(scene).robot:
            cfg[name] = list(value) if isinstance(value, tuple) else value
    return RebotB601Sim(RebotB601SimRobotConfig(**cfg))


# ----------------------------------------------------------------------------------------------------------------------
# Geometry helpers (pure functions of the board pose)
# ----------------------------------------------------------------------------------------------------------------------
def board_local_to_world(board_pos: np.ndarray, board_xmat: np.ndarray, local: np.ndarray) -> np.ndarray:
    return np.asarray(board_pos) + np.asarray(board_xmat).reshape(3, 3) @ np.asarray(local, dtype=float)


def span_local_center(span: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = span
    (ax, ay), (bx, by) = board_stud_xy(x1, y1), board_stud_xy(x2, y2)
    return 0.5 * (ax + bx), 0.5 * (ay + by)


def span_world_center(board_pos, board_xmat, span, layer: int = 1) -> np.ndarray:
    """World xyz of the centre of a brick seated on stud span ``(x1, y1, x2, y2)`` at ``layer`` (same transform as
    ``lego_hold_scorer``: slot_xy + expected_z = BOARD_H + (layer-1)*BRICK_H + BRICK_H/2, in the lego_board frame)."""
    sx, sy = span_local_center(span)
    z = BOARD_H + (layer - 1) * BRICK_H + BRICK_H / 2.0
    return board_local_to_world(board_pos, board_xmat, [sx, sy, z])


def board_top_z(board_pos, board_xmat) -> float:
    """World z of the board slab top (stud bases) at the board centre."""
    return float(board_local_to_world(board_pos, board_xmat, [0.0, 0.0, BOARD_H])[2])


def stud_world_xy_table(board_pos, board_xmat) -> np.ndarray:
    """(16, 8, 2) world XY of every stud (ix, iy) at the slab top."""
    out = np.zeros((BOARD_NX, BOARD_NY, 2))
    for ix in range(BOARD_NX):
        for iy in range(BOARD_NY):
            out[ix, iy] = board_local_to_world(board_pos, board_xmat, [*board_stud_xy(ix, iy), BOARD_H])[:2]
    return out


CORNER_STUDS = {(0, 0), (1, 0), (0, 1)}  # glued yellow 2x2 L-corner


def all_same_orientation_spans(
    placement: LegoPlacement,
    board_pos,
    board_xmat,
    occupied: dict[str, set] | None = None,
    *,
    off_board_margin: int = 2,
) -> list[dict]:
    """Every span where ``placement``'s footprint fits on (and up to ``off_board_margin`` stud-lines outside) the 16x8
    board, keeping the target's orientation, with world centres at the target's layer.

    ``on_board`` = footprint lies completely inside ``0..15 x 0..7``; ``overlaps_corner`` = covers the glued yellow
    corner; ``occupied_by`` = other scene bricks (layer-1 footprint) under it.
    """
    x1, y1, x2, y2 = placement.span
    dx, dy = x2 - x1, y2 - y1
    m = max(int(off_board_margin), 0)
    out = []
    for a in range(-m, BOARD_NX - dx + m):
        for b in range(-m, BOARD_NY - dy + m):
            span = (a, b, a + dx, b + dy)
            on_board = bool(0 <= a and (a + dx) < BOARD_NX and 0 <= b and (b + dy) < BOARD_NY)
            studs = {(i, j) for i in range(a, a + dx + 1) for j in range(b, b + dy + 1)}
            out.append(dict(
                span=list(span),
                caption_span=f"({span[0]}, {span[1]})-({span[2]}, {span[3]})",
                is_target=span == tuple(placement.span),
                on_board=on_board,
                world_center=[round(float(v), 5) for v in span_world_center(board_pos, board_xmat, span, placement.layer)],
                board_local_xy=[round(v, 5) for v in span_local_center(span)],
                overlaps_corner=bool(studs & CORNER_STUDS),
                occupied_by=sorted(n for n, s in (occupied or {}).items() if studs & s),
            ))
    return out


def _body_occupied_studs(m: mujoco.MjModel, d: mujoco.MjData, body: int, board: int) -> set[tuple[int, int]]:
    """Board studs whose centres fall inside the board-frame XY AABB of ``body``'s collision geoms (shrunk 1 mm)."""
    Rb, pb = d.xmat[board].reshape(3, 3), d.xpos[board]
    pts = []
    for g in np.flatnonzero(m.geom_bodyid == body):
        if not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
        world = corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        pts.append((world - pb) @ Rb)
    if not pts:
        return set()
    pts = np.vstack(pts)
    lo, hi = pts[:, :2].min(0) + 0.001, pts[:, :2].max(0) - 0.001
    return {(ix, iy) for ix in range(BOARD_NX) for iy in range(BOARD_NY)
            if lo[0] <= board_stud_xy(ix, iy)[0] <= hi[0] and lo[1] <= board_stud_xy(ix, iy)[1] <= hi[1]}


def camera_params(m: mujoco.MjModel, d: mujoco.MjData, cam: str, height: int, width: int) -> dict:
    """Pinhole intrinsics (from fovy) and world pose of a MuJoCo camera (camera looks along its -Z, +Y up)."""
    c = m.camera(cam).id
    f = 0.5 * height / np.tan(np.deg2rad(m.cam_fovy[c]) / 2)
    return dict(name=cam, fx=float(f), fy=float(f), cx=width / 2.0, cy=height / 2.0, height=height, width=width,
                pos=d.cam_xpos[c].tolist(), xmat=d.cam_xmat[c].reshape(3, 3).tolist(), fovy_deg=float(m.cam_fovy[c]))


def project(cam: dict, world: np.ndarray) -> np.ndarray:
    """(N, 3) world points -> (N, 2) pixel (u, v); NaN behind the camera."""
    world = np.atleast_2d(world)
    pc = (world - np.asarray(cam["pos"])) @ np.asarray(cam["xmat"])  # camera frame
    z = -pc[:, 2]
    u = cam["cx"] + cam["fx"] * pc[:, 0] / z
    v = cam["cy"] - cam["fy"] * pc[:, 1] / z
    out = np.stack([u, v], 1)
    out[z <= 0] = np.nan
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Capture
# ----------------------------------------------------------------------------------------------------------------------
def _scene_for(layout: str) -> str:
    return layout if layout.endswith(("_p1", ".xml")) else f"{layout}_p1"


def _layout_of(scene: str) -> str:
    return scene[:-3] if scene.endswith("_p1") else scene


def capture_scene(scene_layout: str, history_ticks: int = 61, registry_overrides: bool = True) -> dict:
    """Connect, reset, then ``history_ticks`` x (get_observation, send_action(start ctrl)); the last observation is "now".

    Returns a dict with array keys ``ARRAY_KEYS`` (time-major, index -1 = now) and ``meta`` (json-able geometry)."""
    scene = _scene_for(scene_layout)
    layout = _layout_of(scene)
    placement = _LEGO_HOLD_PLACEMENTS[layout]
    robot = make_sim_robot(scene, registry_overrides)
    robot.connect()
    try:
        m, d = robot.model, robot.data
        names = robot.motor_names
        hold_deg = np.asarray(robot._ctrl_deg, dtype=float).copy()  # the start ctrl the reset holds (start_deg)
        action = {f"{n}.pos": float(v) for n, v in zip(names, hold_deg, strict=True)}
        brick = m.body(placement.body).id
        board = m.body("lego_board").id
        pads = [m.geom("gripper_left_pad").id, m.geom("gripper_right_pad").id]
        scorer = robot.subtask_scorer
        tips = set(scorer.tips)

        rec = {k: [] for k in ARRAY_KEYS}
        pinched, contact = [], []
        for t in range(history_ticks):
            obs = robot.get_observation()
            rec["top"].append(obs["top"].copy())
            rec["wrist"].append(obs["wrist"].copy())
            rec["wrist_depth"].append(obs["wrist.depth"].copy())
            for key in ("pos", "vel", "torque"):
                rec[key].append([obs[f"{n}.{key}"] for n in names])
            rec["brick_pos"].append(d.xpos[brick].copy())
            rec["tcp_pos"].append(0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]]))
            touching = scorer.touching(brick)
            pinched.append(tips <= touching)
            contact.append(bool(touching & tips))
            if t < history_ticks - 1:
                robot.send_action(action)

        arrays = {k: np.asarray(v) for k, v in rec.items()}
        arrays["top"] = arrays["top"].astype(np.uint8)
        arrays["wrist"] = arrays["wrist"].astype(np.uint8)
        arrays["wrist_depth"] = arrays["wrist_depth"].astype(np.uint16)
        for k in ("pos", "vel", "torque", "brick_pos", "tcp_pos"):
            arrays[k] = arrays[k].astype(np.float32)

        # --- geometry at "now" ---
        bpos, bmat = d.xpos[board].copy(), d.xmat[board].reshape(3, 3).copy()
        brick_pos, brick_quat = d.xpos[brick].copy(), d.xquat[brick].copy()
        tcp = 0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]])
        finger_mid = scorer.midpoint().copy()
        sx, sy, sz, syaw, speriod = placement.slot_geometry()
        target = board_local_to_world(bpos, bmat, [sx, sy, sz])
        rel = bmat.T @ (brick_pos - bpos)
        rel_R = bmat.T @ d.xmat[brick].reshape(3, 3)
        brick_yaw = float(np.arctan2(rel_R[1, 0], rel_R[0, 0]))
        others = [b for b in range(m.nbody) if m.body(b).name.startswith("lego_") and b not in (brick, board)]
        occupied = {m.body(b).name: _body_occupied_studs(m, d, b, board) for b in others}
        cams = {k: camera_params(m, d, robot.config.cameras[k].camera, 480, 640) for k in CAMERAS}
        bz = arrays["brick_pos"][:, 2]

        r = lambda v: [round(float(x), 6) for x in np.ravel(v)]  # noqa: E731
        meta = dict(
            layout=layout,
            scene=scene,
            registry_overrides=registry_overrides,
            robot_config={k: getattr(robot.config, k) for k in ("fps", "substeps", "gravcomp", "pos_vel_velocity", "gripper_force_cap", "joint_zero_offset_deg", "base_flex", "base_flex_damping")},
            motor_names=names,
            history_ticks=history_ticks,
            now_index=history_ticks - 1,
            fps=30,
            hold_action_deg=r(hold_deg),
            task=task_for(scene).task,
            subtask=placement.subtasks()[2],
            placement=dict(body=placement.body, piece=placement.piece, span=list(placement.span), layer=placement.layer,
                           on_top_of=placement.on_top_of, grasp_side=placement.grasp_side, open_xy=placement.open_xy,
                           location=placement.location),
            frames_note="MuJoCo world frame == robot base frame (base_link at origin, identity). +X forward, +Y left, +Z up. metres.",
            board=dict(pos=r(bpos), xmat=r(bmat), top_z=round(board_top_z(bpos, bmat), 6), pitch_m=0.008, nx=BOARD_NX, ny=BOARD_NY,
                       local_convention="local_x=(7.5-ix)*8mm, local_y=(3.5-iy)*8mm, (0,0) under the glued yellow corner",
                       stud_world_xy=np.round(stud_world_xy_table(bpos, bmat), 6).tolist()),
            brick=dict(name=placement.body, pos=r(brick_pos), quat_wxyz=r(brick_quat), board_local=r(rel),
                       yaw_in_board_deg=round(float(np.degrees(brick_yaw)), 2),
                       z_drift_m=round(float(bz[-1] - bz[0]), 6), z_range_m=round(float(np.ptp(bz)), 6),
                       xy_drift_m=round(float(np.linalg.norm(arrays["brick_pos"][-1, :2] - arrays["brick_pos"][0, :2])), 6),
                       pinched_all=bool(all(pinched)), pinched_now=bool(pinched[-1]), contact_all=bool(all(contact))),
            tcp=dict(definition="midpoint of gripper_left_pad / gripper_right_pad geom centres", pos=r(tcp),
                     finger_body_mid=r(finger_mid), gripper_end=r(d.xpos[m.body("gripper_end").id]),
                     gripper_end_xmat=r(d.xmat[m.body("gripper_end").id])),
            brick_minus_tcp=r(brick_pos - tcp),
            brick_minus_finger_body_mid=r(brick_pos - finger_mid),
            target=dict(world_center=r(target), board_local=[round(sx, 6), round(sy, 6), round(sz, 6)],
                        yaw_deg=round(float(np.degrees(syaw)), 2), yaw_period_deg=round(float(np.degrees(speriod)), 2),
                        brick_to_target=r(target - brick_pos),
                        xy_err_m=round(float(np.hypot(rel[0] - sx, rel[1] - sy)), 6),
                        tcp_goal_world=r(target - (brick_pos - tcp))),  # TCP pose that puts the brick on the slot
            occupied_studs={k: sorted(map(list, v)) for k, v in occupied.items()},
            spans=all_same_orientation_spans(placement, bpos, bmat, occupied),
            cameras=cams,
        )
        return dict(meta=meta, **arrays)
    finally:
        robot.disconnect()


# ----------------------------------------------------------------------------------------------------------------------
# IO
# ----------------------------------------------------------------------------------------------------------------------
def save_capture(d: dict, out_dir: str | Path = DEFAULT_OUT) -> Path:
    """Write ``<out_dir>/<layout>.npz`` (arrays) + ``<layout>.json`` (meta). Returns the npz path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = d["meta"]["layout"]
    npz = out_dir / f"{layout}.npz"
    np.savez_compressed(npz, **{k: d[k] for k in ARRAY_KEYS})
    (out_dir / f"{layout}.json").write_text(json.dumps(d["meta"], indent=1))
    return npz


def load_capture(path: str | Path) -> dict:
    """Load ``<layout>.npz`` / ``.json`` (either suffix, or the bare stem) back into the ``capture_scene`` dict."""
    p = Path(path)
    stem = p.with_suffix("") if p.suffix in (".npz", ".json") else p
    with np.load(stem.with_suffix(".npz")) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(stem.with_suffix(".json").read_text())
    return out


def contact_sheet(d: dict, path: str | Path) -> Path:
    """Top + wrist at "now"; on top: target span outline + centre (green), brick (red), TCP (blue), TCP goal (cyan)."""
    meta = d["meta"]
    top = cv2.cvtColor(d["top"][-1], cv2.COLOR_RGB2BGR).copy()
    wrist = cv2.cvtColor(d["wrist"][-1], cv2.COLOR_RGB2BGR).copy()
    cam = meta["cameras"]["top"]
    bpos, bmat = np.asarray(meta["board"]["pos"]), np.asarray(meta["board"]["xmat"]).reshape(3, 3)
    pl = meta["placement"]
    x1, y1, x2, y2 = pl["span"]
    zl = BOARD_H + (pl["layer"] - 1) * BRICK_H
    (ax, ay), (bx, by) = board_stud_xy(x1, y1), board_stud_xy(x2, y2)
    h = 0.004
    lo_x, hi_x = min(ax, bx) - h, max(ax, bx) + h
    lo_y, hi_y = min(ay, by) - h, max(ay, by) + h
    poly = np.array([board_local_to_world(bpos, bmat, [x, y, zl]) for x, y in ((lo_x, lo_y), (hi_x, lo_y), (hi_x, hi_y), (lo_x, hi_y))])
    uv = project(cam, poly)
    if np.isfinite(uv).all():
        cv2.polylines(top, [np.round(uv).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
    for key, color in ((meta["target"]["world_center"], (0, 255, 0)), (meta["brick"]["pos"], (0, 0, 255)),
                       (meta["tcp"]["pos"], (255, 0, 0)), (meta["target"]["tcp_goal_world"], (255, 255, 0))):
        p = project(cam, np.asarray(key))[0]
        if np.isfinite(p).all():
            cv2.circle(top, tuple(int(round(v)) for v in p), 4, color, 1, cv2.LINE_AA)
    sheet = np.concatenate([top, wrist], 1)
    bar = np.full((44, sheet.shape[1], 3), 255, np.uint8)
    b = meta["brick"]
    cv2.putText(bar, f"{meta['layout']}: {meta['subtask']}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(bar, f"pinched_all={b['pinched_all']} z_drift={b['z_drift_m'] * 1e3:.2f}mm xy_err={meta['target']['xy_err_m'] * 1e3:.1f}mm "
                f"brick-tcp={np.round(np.asarray(meta['brick_minus_tcp']) * 1e3, 1).tolist()}mm  (green target, red brick, blue tcp, cyan tcp goal)",
                (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    path = Path(path)
    cv2.imwrite(str(path), np.concatenate([bar, sheet], 0))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", default="all", help="'all' (LEGO_HOLD_LAYOUTS) or a comma list of layouts")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--history_ticks", type=int, default=61)
    ap.add_argument("--no_registry_overrides", action="store_true", help="yaml env.robot verbatim (no base_flex)")
    args = ap.parse_args()
    layouts = list(LEGO_HOLD_LAYOUTS) if args.layouts == "all" else [s.strip() for s in args.layouts.split(",") if s.strip()]
    for layout in layouts:
        d = capture_scene(layout, args.history_ticks, registry_overrides=not args.no_registry_overrides)
        npz = save_capture(d, args.out)
        contact_sheet(d, Path(args.out) / f"{d['meta']['layout']}.png")
        b, t = d["meta"]["brick"], d["meta"]["target"]
        print(f"{layout:30s} pinched_all={b['pinched_all']} z_drift={b['z_drift_m'] * 1e3:+.2f}mm xy_drift={b['xy_drift_m'] * 1e3:.2f}mm "
              f"xy_err={t['xy_err_m'] * 1e3:.1f}mm brick-tcp(mm)={np.round(np.asarray(d['meta']['brick_minus_tcp']) * 1e3, 1).tolist()} -> {npz}", flush=True)


if __name__ == "__main__":
    main()
