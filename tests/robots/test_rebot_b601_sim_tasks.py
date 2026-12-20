"""Sim eval registry, staged reward monotonicity and the scorers' predicates on a synthetic MJCF."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from lerobot.robots.rebot_b601_sim.easy_tasks import LID_REACH_M, BottleBasketScorer, CloseLidScorer, LiftBottleScorer, body_surface_distance  # noqa: E402
from lerobot.robots.rebot_b601_sim.nail_task import GRIPPER_CLOSED_DEG, SLOTS, NailTaskScorer  # noqa: E402
from lerobot.robots.rebot_b601_sim.scorer import SUCCESS, TaskScorer  # noqa: E402
from lerobot.robots.rebot_b601_sim import tasks  # noqa: E402
from lerobot.robots.rebot_b601_sim.tasks import LAYOUTS, TASKS, TIERS, task_for  # noqa: E402

# Gripper: mocap gripper_end with two finger boxes 40 mm apart (bottle diameter 55 mm: both touch at +-27.5 mm).
GRIPPER = """
<body name="gripper_end" mocap="true" pos="1 1 1">
  <body name="gripper_left" pos="0 -0.0275 0"><geom type="box" size="0.01 0.003 0.02" /></body>
  <body name="gripper_right" pos="0 0.0275 0"><geom type="box" size="0.01 0.003 0.02" /></body>
</body>"""
EASY_XML = f"""
<mujoco>
  <compiler angle="radian" />
  <option gravity="0 0 0" />
  <worldbody>
    <geom name="table" type="plane" size="1 1 0.01" />
    {GRIPPER}
    <body name="bottle" pos="0.3 0 0.045"><freejoint /><geom type="cylinder" size="0.0275 0.045" mass="0.1" /></body>
    <body name="basket" pos="0.5 0.2 0"><freejoint />
      <geom type="box" size="0.1 0.1 0.005" pos="0 0 0.005" mass="0.1" />
      <geom type="box" size="0.1 0.005 0.05" pos="0 0.1 0.05" mass="0.1" />
    </body>
    <body name="headphone_case" pos="0.3 -0.3 0.02"><freejoint /><geom type="box" size="0.05 0.05 0.02" mass="0.1" />
      <body name="headphone_lid" pos="-0.05 0 0.02">
        <joint name="lid_hinge" type="hinge" axis="0 1 0" range="0 3.0" />
        <geom type="box" size="0.05 0.05 0.005" pos="-0.05 0 0.005" mass="0.05" />
      </body>
    </body>
  </worldbody>
</mujoco>"""
# Nail: case at the origin, slot floors from SLOTS; clippers are 8 mm thick boxes.
NAIL_XML = f"""
<mujoco>
  <compiler angle="radian" />
  <option gravity="0 0 0" />
  <worldbody>
    {GRIPPER}
    <body name="clipper_case" pos="0.3 0 0"><freejoint /><geom type="box" size="0.044 0.06 0.01" mass="0.1" /></body>
    <body name="clipper_large" pos="0.5 0.2 0.004"><freejoint /><geom type="box" size="0.01 0.035 0.004" mass="0.01" /></body>
    <body name="clipper_small" pos="0.5 -0.2 0.004"><freejoint /><geom type="box" size="0.008 0.025 0.004" mass="0.01" /></body>
  </worldbody>
</mujoco>"""


def load(xml):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def place(m, d, body, pos, quat=(1, 0, 0, 0)):
    adr = m.jnt_qposadr[m.body_jntadr[m.body(body).id]]
    d.qpos[adr : adr + 3] = pos
    d.qpos[adr + 3 : adr + 7] = quat
    mujoco.mj_forward(m, d)


def gripper_to(m, d, pos):
    d.mocap_pos[0] = pos
    mujoco.mj_forward(m, d)


def test_registry():
    assert set(LAYOUTS) <= set(TASKS) and set(LAYOUTS) == {n for n in TASKS if n.startswith("twin_")}  # the twin desk is the eval set
    assert {"clippers_only", "bottle_basket", "close_lid", "ep0", "ep3"} <= set(TASKS) - set(LAYOUTS)  # old scenes resolve, never run
    for name, task in TASKS.items():
        assert task.tier in TIERS
        values = [v for _, v, _ in task.stages]
        assert values == sorted(values) and values[-1] == 1.0 and len(set(values)) == len(values)
        assert all(0 <= c < len(task.eval_subtasks) for _, _, c in task.stages)
        assert len(task.eval_subtasks) == len(task.eval_subtask_precisions) == len(task.eval_subtask_contacts)
        assert task.overrides()[0] == f"--policy.task={task.task}"
    assert TASKS["ep0"].sheet_id == "T085" and TASKS["close_lid"].sheet_id == "T071"
    assert task_for("some/dir/scenes/ep3/scene.xml") is TASKS["ep3"]
    assert {t.tier for n, t in TASKS.items() if n in ("ep0", "ep3")} == {"hard"}
    assert {t.tier for n, t in TASKS.items() if n in ("clippers_only", "bottle_basket", "close_lid", "lift_bottle")} == {"easy"}


def test_placement_variants_resolve_and_expand(tmp_path, monkeypatch, capsys):
    assert tasks.layout_name("ep0_v3") == "ep0" and tasks.layout_name("x/scenes/clippers_only_v12/scene.xml") == "clippers_only"
    assert tasks.layout_name("ep3") == "ep3" and tasks.layout_name("some/dir/scenes/ep3/scene.xml") == "ep3"
    assert task_for("close_lid_v1") is TASKS["close_lid"] and task_for("close_lid_v1").overrides() == TASKS["close_lid"].overrides()
    for name in ("ep0_v2", "ep0_v10", "ep0_v1", "ep0_vx", "ep0_v3_old", "ep0"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "scene.xml").write_text("")
    (tmp_path / "ep0_v4").mkdir()  # no scene.xml: not a variant
    monkeypatch.setattr(tasks, "SCENES_DIR", tmp_path)
    monkeypatch.setattr(tasks, "LAYOUTS", ("ep3", "ep0"))
    assert tasks.variants("ep0") == ["ep0_v1", "ep0_v2", "ep0_v10"] and tasks.variants("ep3") == []
    assert tasks.eval_layouts() == ["ep0_v1", "ep0_v2", "ep0_v10"]  # variants replace their base; a base without any is skipped
    monkeypatch.setattr(tasks.sys, "argv", ["tasks", "layouts"])
    tasks.main()
    assert capsys.readouterr().out.split() == ["ep0_v1", "ep0_v2", "ep0_v10"]


class Toggle(TaskScorer):
    STAGES = [("a", 0.2, 0), ("b", 0.5, 1), ("c", 1.0, 1)]
    flags = {}

    def _predicates(self):
        return dict(self.flags)


def test_staged_reward_monotone_and_sequential():
    m, d = load(EASY_XML)
    s = Toggle(m, d, lambda: 0.0)
    s.flags = dict(a=False, b=True, c=False)
    assert s.poll() == 0 and s.reward == 0.0  # b without a: no credit
    s.flags = dict(a=True, b=True, c=False)
    assert s.poll() == 1 and s.reward == 0.5 and s.stage_name == "b"
    s.flags = dict(a=False, b=False, c=False)
    assert s.poll() == 1 and s.reward == 0.5  # never decreases
    s.flags = dict(a=False, b=False, c=True)
    assert s.poll() == 1 and s.reward == 1.0 and SUCCESS.is_set()  # the last stage is reachable directly
    assert [e["why"] for e in s.events] == ["reached a", "reached b", "stage b", "reached c"]
    assert all(set(e) == {"t", "cursor", "stage", "reward", "why"} for e in s.events)
    s.reset()
    assert s.reward == 0.0 and s.stage == -1 and not SUCCESS.is_set() and s.events == []


def test_bottle_basket_predicates():
    m, d = load(EASY_XML)
    s = BottleBasketScorer(m, d, lambda: 0.0)
    assert s.poll() == 0 and s.reward == 0.0
    gripper_to(m, d, (0.3, 0, 0.05))  # fingers straddle the bottle: reach + pinched
    st = s._predicates()
    assert st["reach"] and st["held"] and not st["lifted"]
    assert s.poll() == 1 and s.reward == 0.3
    place(m, d, "bottle", (0.3, 0, 0.09)); gripper_to(m, d, (0.3, 0, 0.095))
    assert s.poll() == 1 and s.reward == 0.5
    place(m, d, "bottle", (0.5, 0.2, 0.12)); gripper_to(m, d, (0.5, 0.2, 0.125))  # over the footprint, 7.5 cm up
    assert s.poll() == 2 and s.reward == 0.8
    gripper_to(m, d, (1, 1, 1)); place(m, d, "bottle", (0.5, 0.2, 0.055))  # released on the basket floor (rim 0.10)
    assert s.poll() == 3 and s.reward == 1.0 and SUCCESS.is_set()
    lo, hi = s.aabb(m.body("basket").id)
    assert np.allclose(lo[:2], (0.4, 0.1)) and np.allclose(hi[:2], (0.6, 0.305)) and hi[2] == pytest.approx(0.1)


def test_bottle_basket_outside_is_not_inside():
    m, d = load(EASY_XML)
    s = BottleBasketScorer(m, d, lambda: 0.0)
    place(m, d, "bottle", (0.5, 0.45, 0.045))  # beside the basket wall
    assert not s._predicates()["inside"]
    place(m, d, "bottle", (0.5, 0.2, 0.2))  # above the rim
    assert not s._predicates()["inside"]


def test_lift_bottle_predicates_and_hold():
    m, d = load(EASY_XML)
    s = LiftBottleScorer(m, d, lambda: 0.0)
    gripper_to(m, d, (0.3, 0, 0.05))
    assert s.poll() == 1 and s.reward == 0.5
    place(m, d, "bottle", (0.3, 0, 0.1)); gripper_to(m, d, (0.3, 0, 0.105))  # 5.5 cm up
    assert s.poll() == 1 and s.reward == 0.8 and not SUCCESS.is_set()
    d.time += 1.0; assert s.poll() == 1 and s.reward == 0.8
    d.time += 1.1; assert s.poll() == 1 and s.reward == 1.0 and SUCCESS.is_set()


def test_lift_bottle_hold_restarts_after_a_drop():
    m, d = load(EASY_XML)
    s = LiftBottleScorer(m, d, lambda: 0.0)
    place(m, d, "bottle", (0.3, 0, 0.1)); gripper_to(m, d, (0.3, 0, 0.105)); s.poll()
    d.time += 1.5; s.poll()
    gripper_to(m, d, (1, 1, 1)); s.poll()  # let go
    gripper_to(m, d, (0.3, 0, 0.105)); d.time += 1.0; s.poll()
    assert s.reward == 0.8
    d.time += 2.0; s.poll()
    assert s.reward == 1.0


def test_close_lid_predicates():
    m, d = load(EASY_XML)
    s = CloseLidScorer(m, d, lambda: 0.0)
    assert s.closed == 3.0
    adr = m.jnt_qposadr[m.joint("lid_hinge").id]
    assert s.poll() == 0 and s.reward == 0.0
    # reach is rim-based: the lid tray spans x 0.15-0.25, y -0.35..-0.25, z 0.04-0.05. 7 cm above the COM is not a reach ...
    gripper_to(m, d, d.xipos[m.body("headphone_lid").id] + (0, 0, 0.07))
    assert s.poll() == 0 and s.reward == 0.0
    # ... a pinch on the far corner (midpoint 3.5 cm above the rim corner, 8.1 cm from the COM) is
    gripper_to(m, d, (0.15, -0.35, 0.085))
    assert body_surface_distance(m, d, m.body("headphone_lid").id, s.midpoint()) == pytest.approx(0.035)
    assert np.linalg.norm(d.xipos[m.body("headphone_lid").id] - s.midpoint()) > 0.08
    assert s.poll() == 0 and s.reward == 0.1
    d.qpos[adr] = 0.8; mujoco.mj_forward(m, d)
    assert s.poll() == 1 and s.reward == 0.4
    d.qpos[adr] = 2.4; mujoco.mj_forward(m, d)
    assert s.poll() == 1 and s.reward == 0.7
    d.qpos[adr] = 2.95; gripper_to(m, d, (0.3, -0.3, 0.06))  # closed but the fingers rest on the case
    assert any(b in s.gripper for b in s.touching(m.body("headphone_case").id))
    assert s.poll() == 1 and s.reward == 0.7
    gripper_to(m, d, (1, 1, 1))
    assert s.poll() == 2 and s.reward == 1.0 and SUCCESS.is_set()


def test_close_lid_reach_follows_the_rim():
    """The reach distance is to the lid's collision surface, so it moves with the hinge; LID_REACH_M is the single threshold."""
    m, d = load(EASY_XML)
    s = CloseLidScorer(m, d, lambda: 0.0)
    lid = m.body("headphone_lid").id
    adr = m.jnt_qposadr[m.joint("lid_hinge").id]
    assert body_surface_distance(m, d, lid, np.array([0.2, -0.3, 0.05])) == pytest.approx(0.0)  # on the tray's top face
    assert body_surface_distance(m, d, lid, np.array([0.2, -0.3, 0.05 + LID_REACH_M])) == pytest.approx(LID_REACH_M)
    d.qpos[adr] = np.pi / 2; mujoco.mj_forward(m, d)  # lid vertical: the tray stands on the hinge line x = 0.25
    assert body_surface_distance(m, d, lid, np.array([0.2, -0.3, 0.05])) > 0.03
    assert body_surface_distance(m, d, lid, np.array([0.25, -0.3, 0.09])) < 0.012


def test_nail_predicates_and_cursor():
    m, d = load(NAIL_XML)
    grip = {"deg": -120.0}
    s = NailTaskScorer(m, d, lambda: grip["deg"])
    assert s.poll() == 0 and s.reward == 0.0
    gripper_to(m, d, (0.5, 0.2, 0.03))  # reach the large clipper, gripper open
    assert s.poll() == 0 and s.reward == 0.1
    grip["deg"] = GRIPPER_CLOSED_DEG + 10; place(m, d, "clipper_large", (0.5, 0.2, 0.03))  # closed, lifted, near the midpoint
    assert s.poll() == 1 and s.reward == 0.2
    c = SLOTS["clipper_large"]["center"]
    place(m, d, "clipper_large", (0.3 + c[0], c[1], 0.05)); gripper_to(m, d, (0.3 + c[0], c[1], 0.05))  # over the case
    assert s.poll() == 2 and s.reward == 0.3
    grip["deg"] = -120.0; place(m, d, "clipper_large", (0.3 + c[0], c[1], SLOTS["clipper_large"]["floor_z"] + 0.004)); gripper_to(m, d, (1, 1, 1))
    assert s.poll() == 3  # released in the slot
    assert s.poll() == 4 and s.reward == 0.5  # seated
    # small clipper dropped mid-move sends the cursor back to its grasp step; the reward keeps 0.5
    grip["deg"] = GRIPPER_CLOSED_DEG + 10; place(m, d, "clipper_small", (0.5, -0.2, 0.03)); gripper_to(m, d, (0.5, -0.2, 0.03))
    assert s.poll() == 5 and s.reward == 0.6
    grip["deg"] = -120.0; place(m, d, "clipper_small", (0.5, -0.2, 0.004)); gripper_to(m, d, (1, 1, 1))
    assert s.poll() == 4 and s.reward == 0.6
    c = SLOTS["clipper_small"]["center"]
    place(m, d, "clipper_small", (0.3 + c[0], c[1], SLOTS["clipper_small"]["floor_z"] + 0.004))
    s.poll()
    assert s.reward == 1.0 and SUCCESS.is_set()
    assert [e["cursor"] for e in s.events][-1] == 4


# Tube: tube 10 mm tall standing on the table (as wide as the test gripper's opening), holder plate 4 mm with a capsule peg to 22 mm (scripts/sim_builders/tube_peg).
TUBE_XML = f"""
<mujoco>
  <compiler angle="radian" />
  <option gravity="0 0 0" />
  <worldbody>
    {GRIPPER}
    <body name="tube" pos="0.3 0.1 0"><freejoint /><geom type="cylinder" size="0.0275 0.005" pos="0 0 0.005" mass="0.001" contype="4" conaffinity="1" /></body>
    <body name="tube_holder" pos="0.4 -0.1 0"><freejoint />
      <geom name="tube_holder_plate" type="box" size="0.025 0.02 0.002" pos="0 0 0.002" mass="0.03" contype="0" conaffinity="0" />
      <geom name="tube_holder_peg" type="capsule" size="0.0028" fromto="0 0 0.004 0 0 0.0192" mass="0.003" contype="2" conaffinity="2" />
    </body>
  </worldbody>
</mujoco>"""


def test_tube_peg_scorer():
    from lerobot.robots.rebot_b601_sim.tube_task import HOLD_S, tube_peg_scorer

    m, d = load(TUBE_XML)
    scorer = tube_peg_scorer(1)(m, d, lambda: 0.0)
    q = int(m.jnt_qposadr[m.body_jntadr[m.body("tube").id]])

    def step(tube, gripper, dt=0.0):
        d.qpos[q : q + 3] = tube
        d.mocap_pos[0] = gripper
        d.time += dt
        mujoco.mj_forward(m, d)
        scorer.poll()
        return scorer.stage_name, scorer.cursor

    assert step((0.3, 0.1, 0), (1, 1, 1)) == (None, 0)
    assert step((0.3, 0.1, 0), (0.3, 0.1, 0.045)) == ("approach", 1)
    assert step((0.3, 0.1, 0), (0.3, 0.1, 0.005)) == ("contact", 1)
    assert step((0.3, 0.1, 0.05), (0.3, 0.1, 0.055)) == ("lifted", 2)
    assert 0.4 < scorer.dense < 0.7
    assert step((0.4, -0.09, 0.05), (0.4, -0.09, 0.055)) == ("at_peg", 3)
    assert step((0.4, -0.105, 0.006), (0.4, -0.105, 0.011)) == ("at_peg", 3)  # beside the peg: outside the bore
    assert step((0.4, -0.1, 0.006), (0.4, -0.1, 0.011)) == ("on_peg", 3)
    assert step((0.4, -0.1, 0.006), (1, 1, 1)) == ("on_peg", 3)
    assert step((0.4, -0.1, 0.006), (1, 1, 1), dt=HOLD_S + 0.01) == ("inserted", 4)
    assert scorer.reward == 1.0 and SUCCESS.is_set()


def test_tube_peg_scorer_two_tubes_out_of_order():
    from lerobot.robots.rebot_b601_sim.tube_task import HOLD_S, tube_peg_scorer

    second = TUBE_XML.replace('name="tube"', 'name="tube_2"').replace("tube_holder", "tube_holder_2").replace('pos="0.3 0.1 0"', 'pos="0.3 0.3 0"').replace('pos="0.4 -0.1 0"', 'pos="0.4 0.3 0"')
    bodies = second[second.index('<body name="tube_2"'):second.index("</worldbody>")]
    m, d = load(TUBE_XML.replace("</worldbody>", bodies + "</worldbody>"))
    scorer = tube_peg_scorer(2)(m, d, lambda: 0.0)
    q = {name: int(m.jnt_qposadr[m.body_jntadr[m.body(name).id]]) for name in ("tube", "tube_2")}

    def carry(name, start, peg):
        for tube, gripper, dt in ((start, start, 0.0), ((*start[:2], 0.05), (*start[:2], 0.05), 0.0), ((*peg, 0.006), (*peg, 0.006), 0.0),
                                  ((*peg, 0.006), (1, 1, 1), 0.0), ((*peg, 0.006), (1, 1, 1), HOLD_S + 0.01)):
            d.qpos[q[name] : q[name] + 3] = tube
            d.mocap_pos[0] = gripper
            d.time += dt
            mujoco.mj_forward(m, d)
            scorer.poll()

    carry("tube_2", (0.3, 0.3, 0), (0.4, 0.3))
    assert scorer.reward == 0.0 and not SUCCESS.is_set()  # the second tube first: no credit yet
    carry("tube", (0.3, 0.1, 0), (0.4, -0.1))
    assert scorer.reward == 1.0 and scorer.cursor == 8 and SUCCESS.is_set()


def test_tube_layouts_registered():
    assert not set(tasks.TUBE_LAYOUTS) & set(LAYOUTS)
    flags = task_for("tube_peg_left_p1").overrides()
    assert len(TASKS["tube_peg_three"].eval_subtasks) == 13 and TASKS["tube_peg_three"].stages[-1] == ("inserted_3", 1.0, 12)
    assert "--env.robot.gripper_force_cap=10.0" in flags
    assert "--env.robot.joint_zero_offset_deg=[0.0, -3.43, 0.0, 0.0, 0.0, 0.0, 0.0]" in flags
    assert "--policy.task=put the tube in the peg" in flags


def test_tube_start_levels_registered():
    near = task_for("tube_peg_left_near_p1")
    assert near.tier == "tube_near" and task_for("tube_peg_right_half_p1").tier == "tube_half"
    assert near.overrides() == task_for("tube_peg_left_p1").overrides()
    assert tasks.eval_layouts(tasks.TUBE_START_LAYOUTS) == [f"tube_peg_{side}{level}_p1" for side in ("left", "right") for level in ("", "_half", "_near")]
    assert tasks.eval_layouts(tasks.TUBE_LAYOUTS) == [f"tube_peg_{n}_p1" for n in ("left", "right", "two", "three", "left_half", "left_near", "right_half", "right_near")]


def test_small_layouts_registered(tmp_path):
    assert not set(tasks.SMALL_LAYOUTS) & set(LAYOUTS)
    assert set(tasks.SMALL_LAYOUTS) <= set(tasks.SMALL_FULL_LAYOUTS) <= set(tasks.SMALL_ALL_LAYOUTS)
    assert len(tasks.eval_layouts(tasks.SMALL_LAYOUTS)) == 16
    assert len(tasks.eval_layouts(tasks.SMALL_FULL_LAYOUTS)) == 36
    assert len(tasks.eval_layouts(tasks.SMALL_ALL_LAYOUTS)) == 48
    assert not any(n.endswith(("_two", "_three", "_two_near", "_two_turned", "_three_near", "_three_turned")) for n in tasks.SMALL_FULL_LAYOUTS)
    assert tasks.eval_layouts(tasks.SMALL_FULL_LAYOUTS)[:3] == ["die_cup_left_p1", "die_cup_left_near_p1", "die_cup_left_turned_p1"]
    assert tasks.eval_layouts(tasks.SMALL_LAYOUTS)[:4] == [
        "die_cup_across_p1",
        "die_cup_across_near_p1",
        "die_cup_left_near_p1",
        "die_cup_across_turned_p1",
    ]
    nut_park = task_for("nut_peg_across_p1")
    nut_near = task_for("nut_peg_across_near_p1")
    nut_turned = task_for("nut_peg_across_turned_p1")
    assert nut_park.tier == "small" and nut_park.time_s == 35.0
    assert nut_near.tier == "small_near" and nut_turned.tier == "small_turned"
    assert nut_near.time_s == 20.0 and nut_turned.overrides() == nut_near.overrides()
    die_park = task_for("die_cup_left_p1")
    die_near = task_for("die_cup_left_near_p1")
    assert die_park.time_s == 25.0 and die_near.time_s == 15.0
    three = task_for("plug_box_three_p1")
    assert three.tier == "small" and three.time_s == 75.0 and len(three.eval_subtasks) == 13
    assert task_for("plug_box_three_near_p1").time_s == 65.0
    assert three.eval_subtasks[2] == "move yellow plug with the other yellow plugs" and three.stages[-1] == ("plug_blue_inside", 1.0, 12)
    assert task_for("nut_peg_two_p1").stages[-1] == ("inserted_2", 1.0, 8)
    flags = die_park.overrides()
    assert "--policy.task=tidy up the table" in flags and "--env.robot.gripper_force_cap=10.0" in flags
    assert "--env.processor.reset.control_time_s=25.0" in flags
    assert "--env.processor.reset.control_time_s=15.0" in die_near.overrides()
    assert '--policy.eval_subtasks=["approach die", "grasp die", "move die to cup", "release die", "return home"]' in flags
    sim_cfg = tmp_path / "sim.yaml"
    sim_cfg.write_text("env:\n  robot:\n    scene: die_cup_left_p1\n")
    assert tasks.config_layouts(str(sim_cfg)) == tasks.eval_layouts(tasks.SMALL_LAYOUTS)
    sim_cfg.write_text("env:\n  robot:\n    scene: twin_l1_bit_single_p1\n")
    assert tasks.config_layouts(str(sim_cfg)) == tasks.eval_layouts(tasks.LAYOUTS)


def test_gripper_stroke_and_wrist_camera_calibration():
    from lerobot.probes import action_trace_sim
    from lerobot.robots.rebot_b601_sim.rebot_b601_sim import (
        GRIPPER_DEG_OPEN,
        GRIPPER_SLIDE_OPEN,
        from_qpos,
        scene_path,
        to_qpos,
        twin_spec,
    )

    assert GRIPPER_DEG_OPEN == -270.0 and GRIPPER_SLIDE_OPEN == 0.033
    assert action_trace_sim.GRIPPER_DEG_OPEN == GRIPPER_DEG_OPEN
    assert action_trace_sim.GRIPPER_SLIDE_OPEN == GRIPPER_SLIDE_OPEN

    sample = np.array([10.0, -45.0, -90.0, 30.0, -15.0, 20.0, -270.0])
    q = to_qpos(sample)
    assert np.allclose(q[6:], [0.033, 0.033])
    assert np.allclose(from_qpos(q), sample)

    model = twin_spec(scene_path("die_cup_left_p1")).compile()
    cid = model.camera("wrist").id
    assert np.allclose(model.cam_pos[cid], [-0.07219, 0.01598, 0.05494], atol=1e-4)
    assert model.cam_fovy[cid] == pytest.approx(62.778, abs=1e-2)


def test_lego_layouts_rubric_coordinates_and_subtasks(tmp_path):
    from lerobot.annotation.rebot.validate_window_labels import DIM_RE, MOVE_RE
    from lerobot.robots.rebot_b601_sim.lego_task import BOARD_H, BRICK_H, HOLD_S, LegoPlacement, board_stud_xy, lego_board_scorer

    assert not set(tasks.LEGO_ALL_LAYOUTS) & set(LAYOUTS)
    assert not set(tasks.LEGO_HOLD_LAYOUTS) & set(LAYOUTS)
    assert set(tasks.LEGO_FULL_LAYOUTS) <= set(tasks.LEGO_ALL_LAYOUTS)
    assert set(tasks.LEGO_LAYOUTS) <= (set(tasks.LEGO_FULL_LAYOUTS) | set(tasks.LEGO_HOLD_LAYOUTS))
    assert len(tasks.LEGO_LAYOUTS) == 20
    assert len(tasks.LEGO_HOLD_LAYOUTS) == 16
    assert len(tasks.LEGO_FULL_LAYOUTS) == 36
    assert len(tasks.LEGO_ALL_LAYOUTS) == 48
    assert sum(TASKS[n].time_s for n in tasks.LEGO_LAYOUTS) == pytest.approx(360.0)

    for name in tasks.LEGO_HOLD_LAYOUTS:
        t = TASKS[name]
        assert t.tier == "lego_hold" and t.time_s == 12.0
        assert t.task == "build on the green board"
        assert len(t.eval_subtasks) == 1
        assert MOVE_RE.match(t.eval_subtasks[0]) is not None, f"Invalid rubric move subtask in {name}: {t.eval_subtasks[0]!r}"

    # Yellow L-corner (0, 0) is at (+X_local, +Y_local); x in 0..15 runs along -X_local, y in 0..7 along -Y_local
    assert board_stud_xy(0, 0) == pytest.approx((0.060, 0.028))
    assert board_stud_xy(15, 7) == pytest.approx((-0.060, -0.028))

    # Every registered LEGO task must obey annotation_rubric.md section 2.1 & validate_window_labels.py grammar
    for name in tasks.LEGO_ALL_LAYOUTS:
        t = TASKS[name]
        assert t.task == "build on the green board"
        assert t.eval_subtasks[-1] == "return home"
        non_home = t.eval_subtasks[:-1]
        assert len(non_home) % 5 == 0
        for i in range(0, len(non_home), 5):
            app, grp, mov, rel, psh = non_home[i : i + 5]
            assert app.startswith("approach ") and grp.startswith("grasp ")
            assert rel.startswith("release ") and psh.startswith("push in ")
            for step in (app, grp):
                dm = DIM_RE.search(step)
                assert dm is not None
                w_dim, l_dim = int(dm.group(1)), int(dm.group(2))
                is_corner = "corner" in step
                has_side = step.endswith(" along long side") or step.endswith(" along short side")
                assert has_side == (w_dim != l_dim and not is_corner)
            m = MOVE_RE.match(mov)
            assert m is not None, f"Invalid rubric move subtask in {name}: {mov!r}"
            x1, y1, x2, y2 = (int(m.group(k)) for k in ("x1", "y1", "x2", "y2"))
            assert 0 <= x1 <= x2 <= 15 and 0 <= y1 <= y2 <= 7
            piece = m.group("piece")
            dm = DIM_RE.search(piece)
            assert sorted((int(dm.group(1)), int(dm.group(2)))) == sorted((x2 - x1 + 1, y2 - y1 + 1))
            if "corner" in piece:
                assert m.group("xo") is not None

    # Check time budgets and CLI overrides
    park_task = task_for("lego_2x6_across_p1")
    near_task = task_for("lego_2x6_across_near_p1")
    turned_task = task_for("lego_2x6_across_turned_p1")
    stack_park = task_for("lego_2x6_stack_p1")
    stack_near = task_for("lego_2x6_stack_near_p1")
    assert park_task.tier == "lego" and park_task.time_s == 30.0
    assert near_task.tier == "lego_near" and near_task.time_s == 20.0
    assert turned_task.tier == "lego_turned" and turned_task.time_s == 20.0
    assert stack_park.time_s == 60.0 and stack_near.time_s == 50.0
    assert "--policy.task=build on the green board" in park_task.overrides()

    sim_cfg = tmp_path / "sim_lego.yaml"
    sim_cfg.write_text("env:\n  robot:\n    scene: lego_2x6_across_p1\n")
    assert [tasks.layout_name(x) for x in tasks.config_layouts(str(sim_cfg))] == [
        n for n in tasks.LEGO_LAYOUTS if tasks.variants(n)
    ]

    # Synthetic MJCF test of LegoBoardScorer: unseated (perched +1.9 mm on stud domes) triggers 'push in' cursor (4)
    # at reward 0.8, and ONLY drops to seated height + HOLD_S reaches reward 1.0 (cursor 5 = 'return home').
    spec1 = LegoPlacement("lego_white_2x2", "white 2x2", (4, 3, 5, 4), grasp_side=None)
    spec2 = LegoPlacement("lego_light_blue_2x2", "light blue 2x2", (4, 3, 5, 4), layer=2, on_top_of="white 2x2", grasp_side=None)
    sx, sy, ez1, _, _ = spec1.slot_geometry()
    _, _, ez2, _, _ = spec2.slot_geometry()
    lego_xml = f"""
    <mujoco>
      <compiler angle="radian" />
      <option gravity="0 0 0" />
      <worldbody>
        {GRIPPER}
        <body name="lego_board" pos="0.37 0 0"><freejoint />
          <geom name="lego_board_slab" type="box" size="0.0639 0.0319 0.0016" pos="0 0 0.0016" mass="0.14" />
        </body>
        <body name="lego_white_2x2" pos="0.37 0.14 0.0048"><freejoint />
          <geom type="box" size="0.0275 0.0275 0.0048" mass="0.005" />
        </body>
        <body name="lego_light_blue_2x2" pos="0.37 -0.14 0.0048"><freejoint />
          <geom type="box" size="0.0275 0.0275 0.0048" mass="0.005" />
        </body>
      </worldbody>
    </mujoco>"""
    m, d = load(lego_xml)
    scorer = lego_board_scorer((spec1, spec2))(m, d, lambda: 0.0)
    assert scorer.poll() == 0 and scorer.reward == 0.0

    # Approach + pinch + lift brick 1
    gripper_to(m, d, (0.37, 0.14, 0.005))
    assert scorer.poll() == 1 and scorer.reward == pytest.approx(0.10)  # cursor 1 = grasp
    place(m, d, "lego_white_2x2", (0.37, 0.14, 0.035)); gripper_to(m, d, (0.37, 0.14, 0.035))
    assert scorer.poll() == 2 and scorer.reward == pytest.approx(0.175)  # cursor 2 = move

    # Over target studs (4, 3)-(5, 4) -> cursor 3 = release
    place(m, d, "lego_white_2x2", (0.37 + sx, sy, 0.020)); gripper_to(m, d, (0.37 + sx, sy, 0.020))
    assert scorer.poll() == 3 and scorer.reward == pytest.approx(0.30)

    # Released perched on top of stud domes (+1.9 mm above ez1): advances cursor to 4 ('push in'), NOT seated!
    gripper_to(m, d, (1, 1, 1)); place(m, d, "lego_white_2x2", (0.37 + sx, sy, ez1 + 0.0019))
    d.time += 1.0
    assert scorer.poll() == 4 and scorer.reward == pytest.approx(0.40)

    # Wrong stud coordinate (+8 mm away = 1 stud off) at seated z does NOT seat
    place(m, d, "lego_white_2x2", (0.37 + sx + 0.008, sy, ez1))
    d.time += 1.0
    assert scorer.poll() == 4 and scorer.reward == pytest.approx(0.40)

    # Pressed flush onto target studs (4, 3)-(5, 4) and held clear for HOLD_S -> cursor 5 (next piece approach)
    place(m, d, "lego_white_2x2", (0.37 + sx, sy, ez1)); scorer.poll()
    d.time += HOLD_S + 0.05
    assert scorer.poll() == 5 and scorer.reward == pytest.approx(0.50) and not SUCCESS.is_set()

    # Now stack brick 2 on top of brick 1 at ez2 = BOARD_H + 1.5 * BRICK_H
    gripper_to(m, d, (0.37, -0.14, 0.005)); scorer.poll()
    place(m, d, "lego_light_blue_2x2", (0.37, -0.14, 0.035)); gripper_to(m, d, (0.37, -0.14, 0.035)); scorer.poll()
    place(m, d, "lego_light_blue_2x2", (0.37 + sx, sy, ez2 + 0.010)); gripper_to(m, d, (0.37 + sx, sy, ez2 + 0.010))
    assert scorer.poll() == 8  # release brick 2
    gripper_to(m, d, (1, 1, 1)); place(m, d, "lego_light_blue_2x2", (0.37 + sx, sy, ez2 + 0.0018))
    assert scorer.poll() == 9  # push in brick 2
    place(m, d, "lego_light_blue_2x2", (0.37 + sx, sy, ez2)); scorer.poll()
    d.time += HOLD_S + 0.05
    assert scorer.poll() == 10 and scorer.reward == 1.0 and SUCCESS.is_set()



