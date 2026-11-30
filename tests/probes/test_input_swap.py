"""The input-swap cube is built from ``probe_parameters.input_swap_factors``: key routing,
cell texts and the variance split must follow whatever switches are named."""

import numpy as np
import pytest
import torch

from lerobot.probes import input_swap as isw

OBS = {
    "observation.state": torch.zeros(1, 7),
    "observation.images.external_0": torch.zeros(1, 3, 8, 8),
    "observation.images.wrist_0": torch.zeros(1, 3, 8, 8),
    "probe_complementary.camera_is_present.observation.images.wrist_0": torch.tensor([True]),
    "observation.depth.wrist_0": torch.zeros(1, 1, 8, 8),
    "probe_complementary.depth.wrist_0.depth_is_present": torch.tensor([True]),
    "history.observation.state": torch.zeros(1, 3, 7),
    "history.observation.images.external_0": torch.zeros(1, 3, 3, 8, 8),
    "history.observation.images.wrist_0": torch.zeros(1, 3, 3, 8, 8),
    "history.depth.wrist_0.depth": torch.zeros(1, 3, 8, 8),
}


def test_default_cube_is_the_old_sit_cube():
    cube = isw.cube_from_spec(None)
    assert cube.factors == ("state", "image", "subtask")
    assert cube.letters == "SIT" and cube.n_cells == 8 and cube.text_bit == 4
    assert cube.code(cube.all_donor) == "SIT" and cube.label(2) == "I only"


def test_spec_validation():
    with pytest.raises(ValueError):
        isw.cube_from_spec("state,images")
    with pytest.raises(ValueError):
        isw.cube_from_spec("state,state")
    with pytest.raises(ValueError):
        isw.cube_from_spec("image")


def test_history_rides_with_its_stream_without_its_own_switch():
    groups, fixed = isw._factor_keys(OBS, isw.cube_from_spec("state,image,subtask"))
    assert set(groups) == {"state", "image"}
    assert "history.observation.state" in groups["state"]
    assert "history.observation.images.wrist_0" in groups["image"]
    assert "probe_complementary.camera_is_present.observation.images.wrist_0" in groups["image"]
    assert set(fixed) == {
        "observation.depth.wrist_0",
        "probe_complementary.depth.wrist_0.depth_is_present",
        "history.depth.wrist_0.depth",
    }


def test_history_switches_take_the_windows():
    cube = isw.cube_from_spec("state,image,state_history,image_history")
    assert cube.letters == "SIPH" and cube.n_cells == 16 and cube.text_bit == 0 and not cube.has_text
    groups, _ = isw._factor_keys(OBS, cube)
    assert groups["state"] == ["observation.state"]
    assert groups["state_history"] == ["history.observation.state"]
    assert sorted(groups["image_history"]) == [
        "history.observation.images.external_0",
        "history.observation.images.wrist_0",
    ]
    assert all(not k.startswith("history.") for k in groups["image"])
    # Every cell's prompt keeps the anchor's text when T is not a switch.
    assert isw._cell_subtasks("a", "b", cube) == ["a"] * 16
    assert isw._cell_subtasks("a", "b", isw.cube_from_spec("state,subtask")) == ["a", "a", "b", "b"]


def test_depth_switch_takes_the_depth_frame_with_its_flags_and_history():
    cube = isw.cube_from_spec("state,image,depth")
    assert cube.letters == "SID" and cube.n_cells == 8 and cube.fixed_text == "under the anchor's metadata"
    groups, fixed = isw._factor_keys(OBS, cube)
    assert sorted(groups["depth"]) == [
        "history.depth.wrist_0.depth",
        "observation.depth.wrist_0",
        "probe_complementary.depth.wrist_0.depth_is_present",
    ]
    assert fixed == [] and "history.observation.images.wrist_0" in groups["image"]
    donor = {k: torch.ones_like(v) if v.dtype != torch.bool else v for k, v in OBS.items()}
    cell = isw._cell(OBS, donor, cube.bit("depth"), groups, fixed, cube)
    assert cell["observation.depth.wrist_0"].sum() > 0 and cell["history.depth.wrist_0.depth"].sum() > 0
    assert cell["observation.images.wrist_0"].sum() == 0 and cell["observation.state"].sum() == 0


def test_history_switch_without_memory_is_an_error():
    no_memory = {k: v for k, v in OBS.items() if not k.startswith("history.")}
    with pytest.raises(KeyError, match="image_history"):
        isw._factor_keys(no_memory, isw.cube_from_spec("state,image,image_history"))


def test_cell_sources_follow_the_mask():
    cube = isw.cube_from_spec("state,image,state_history,image_history")
    groups, fixed = isw._factor_keys(OBS, cube)
    donor = {k: torch.ones_like(v) if v.dtype != torch.bool else v for k, v in OBS.items()}
    cell = isw._cell(OBS, donor, cube.bit("image_history"), groups, fixed, cube)
    assert cell["history.observation.images.wrist_0"].sum() > 0
    assert cell["observation.images.wrist_0"].sum() == 0
    assert cell["history.observation.state"].sum() == 0
    assert cell["history.depth.wrist_0.depth"].sum() == 0


def test_variance_shares_sum_to_one_for_four_switches():
    cube = isw.cube_from_spec("state,image,state_history,image_history")
    rng = np.random.default_rng(0)
    cells = rng.normal(size=(16, 5, 3))
    shares = isw._factorial_shares(cells, cube)
    assert set(shares) == {*cube.factors, "two_way", "three_way", "four_way", "spread"}
    assert sum(v for k, v in shares.items() if k != "spread") == pytest.approx(1.0)
    effects = isw._main_effects(cells, cube)
    assert set(effects) == set(cube.factors)


def test_state_follow_reads_the_state_cell_wherever_it_sits():
    cube = isw.cube_from_spec("image,state")
    unnorm = np.zeros((4, 3, 2))
    unnorm[cube.bit("state")] = 2.0  # the S-only cell is bit 1 here
    follow = isw._state_follow(unnorm, np.zeros(2), np.array([1.0, 1.0]), np.ones(2), cube)
    assert np.allclose(follow, 2.0)
    assert (
        isw._state_follow(
            unnorm, np.zeros(2), np.ones(2), np.ones(2), isw.cube_from_spec("image,image_history")
        )
        is None
    )


def test_prompt_columns_follow_their_switch_or_stay_the_anchors():
    obs = {
        **OBS,
        "probe_complementary.motor_velocity": torch.zeros(1, 7),
        "probe_complementary.tip_target": torch.zeros(1, 6),
        "probe_complementary.gripper_torque_level": torch.zeros(1, dtype=torch.long),
    }
    donor = {key: torch.ones_like(value) for key, value in obs.items()}

    cube = isw.cube_from_spec("state,image,velocity,tip_target")
    assert cube.letters == "SIVX" and cube.n_cells == 16
    groups, fixed = isw._factor_keys(obs, cube)
    assert groups["velocity"] == ["probe_complementary.motor_velocity"]
    assert groups["tip_target"] == ["probe_complementary.tip_target"]
    assert "probe_complementary.gripper_torque_level" in fixed
    cell = isw._cell(obs, donor, cube.bit("tip_target"), groups, fixed, cube)
    assert cell["probe_complementary.tip_target"].sum() > 0
    assert cell["probe_complementary.motor_velocity"].sum() == 0
    assert cell["probe_complementary.gripper_torque_level"].sum() == 0

    groups, fixed = isw._factor_keys(obs, isw.cube_from_spec("state,image,depth"))
    assert {"probe_complementary.motor_velocity", "probe_complementary.tip_target"} <= set(fixed)

    cube = isw.cube_from_spec("state,image,gripper_torque")
    groups, fixed = isw._factor_keys(obs, cube)
    assert cube.letters == "SIG" and groups["gripper_torque"] == ["probe_complementary.gripper_torque_level"]
    cell = isw._cell(obs, donor, cube.bit("gripper_torque"), groups, fixed, cube)
    assert cell["probe_complementary.gripper_torque_level"].sum() > 0


def test_grouped_pairs_parse_summarize_and_render(tmp_path):
    grid = np.arange(0, 10000)
    plain, grouped = isw._parse_pairs("100:200,300:400", grid)
    assert not grouped and plain == [(100, 200, "picked"), (300, 400, "picked")]

    spec = "torque=8561:8363,velocity=7985:7262,image=7964:7250,state=3959:7961"
    parsed, grouped = isw._parse_pairs(spec, grid)
    assert grouped and len(parsed) == 4
    kinds = tuple(dict.fromkeys(k for _, _, k in parsed))
    assert kinds == ("torque", "velocity", "image", "state")

    cube = isw.cube_from_spec("state,image,velocity,torque")
    rows = []
    for i, (a, d, kind) in enumerate(parsed):
        rows.append({
            "donor_kind": kind,
            "anchor": {"global_idx": a, "episode": 0, "frame": a},
            "donor": {"global_idx": d, "episode": 0, "frame": d, "arm_gap_deg": 5.0 + i * 10, "gripper_gap": 3.0, "time_gap_s": 10.0},
            "subtask": "grasp nut",
            "donor_subtask": "move nut to peg",
            "subtask_differs": True,
            "rms": [0.0] + [0.1 + 0.05 * c for c in range(1, cube.n_cells)],
            "rms_vs_all_donor": [0.5] * cube.n_cells,
            "rms_abs_deg": [0.0] + [1.0 + 0.2 * c for c in range(1, cube.n_cells)],
            "per_joint": [[0.1] * 7 for _ in range(cube.n_cells)],
            "per_step": [[0.1] * 5 for _ in range(cube.n_cells)],
            "main_effect": {f: 0.2 for f in cube.factors},
            "shares": {**{f: 0.2 for f in cube.factors}, "two_way": 0.1, "three_way": 0.05, "four_way": 0.05, "spread": 0.3},
            "demo_gap": 1.2 + 0.1 * i,
            "reseed_distance": 0.05,
            "state_follow": [0.9, 0.8, 0.7, 0.6, 0.5],
        })
    summary = isw._summarize(rows, horizon=5, cube=cube, donor_kinds=kinds)
    assert summary["donor_kinds"] == list(kinds)
    assert summary["n_anchors"] == 4
    isw._render_distributions(rows, summary, str(tmp_path / "input_swap.png"), cube)
    isw._render_per_joint(summary, [f"j{j}" for j in range(7)], str(tmp_path / "per_joint.png"), cube)
    isw._render_shares(summary, str(tmp_path / "variance_shares.png"), cube)
    isw._render_anchors(rows, {0: 9084}, 30.0, str(tmp_path / "anchors.png"))
    isw._render_demo_gap(rows, summary, str(tmp_path / "demo_gap.png"), cube)
    isw._render_state_follow(summary, str(tmp_path / "state_follow.png"), cube)
    manifest = isw._write_manifest(str(tmp_path), summary, [], cube)
    assert manifest["title"] == "Input Swap"
    for fname in ("input_swap.png", "per_joint.png", "variance_shares.png", "anchors.png", "demo_gap.png", "state_follow.png", "index.json"):
        assert (tmp_path / fname).exists()
