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


def test_motion_index_column_fixed_when_excluded_and_swapped_when_included():
    obs = {
        **OBS,
        "probe_complementary.motor_torque": torch.zeros(1, 4, 7),
        "probe_complementary.command_history": torch.zeros(1, 4, 7),
        "probe_complementary.motion_index": torch.tensor([[13]], dtype=torch.long),
    }
    donor = {
        **{k: torch.ones_like(v) if v.dtype != torch.bool else v for k, v in obs.items()},
        "probe_complementary.motion_index": torch.tensor([[22]], dtype=torch.long),
    }

    # Regression check for 000600 failure: motion_index stays fixed when motion is not in factors.
    cube_4 = isw.cube_from_spec("state,image,depth,torque")
    groups_4, fixed_4 = isw._factor_keys(obs, cube_4)
    assert "probe_complementary.motion_index" in fixed_4
    cell_all_4 = isw._cell(obs, donor, cube_4.all_donor, groups_4, fixed_4, cube_4)
    assert int(cell_all_4["probe_complementary.motion_index"].item()) == 13

    # 6-factor SIDQTM cube: motion_index belongs to M, and T+M tied readout / synergy works.
    cube_6 = isw.cube_from_spec("state,image,depth,torque,subtask,motion")
    assert cube_6.letters == "SIDQTM" and cube_6.n_cells == 64 and cube_6.has_tied_text_motion
    assert cube_6.label(cube_6.tm_mask) == "T+M"
    assert cube_6.tm_mask in cube_6.shown_cells()
    groups_6, fixed_6 = isw._factor_keys(obs, cube_6)
    assert groups_6["motion"] == ["probe_complementary.motion_index"]
    assert "probe_complementary.motion_index" not in fixed_6
    cell_m = isw._cell(obs, donor, cube_6.motion_bit, groups_6, fixed_6, cube_6)
    assert int(cell_m["probe_complementary.motion_index"].item()) == 22
    assert cell_m["observation.state"].sum() == 0


def test_six_factor_tied_subtask_motion_synergy_and_rendering(tmp_path):
    cube = isw.cube_from_spec("state,image,depth,torque,subtask,motion")
    # Synthetic chunks where contradictory T-only and M-only barely move (0.02),
    # while coherent T+M together steers strongly (0.50).
    cells = np.zeros((cube.n_cells, 10, 7), dtype=np.float64)
    for mask in range(cube.n_cells):
        has_t = bool(mask & cube.text_bit)
        has_m = bool(mask & cube.motion_bit)
        if has_t and has_m:
            cells[mask] += 0.50
        elif has_t or has_m:
            cells[mask] += 0.02
        if mask & cube.bit("image"):
            cells[mask] += 0.30

    shares = isw._factorial_shares(cells, cube)
    assert sum(v for k, v in shares.items() if k != "spread") == pytest.approx(1.0)
    tm_inter = isw._tm_interaction_share(cells, cube)
    assert tm_inter is not None and tm_inter > 0.15

    rms = [float(isw._rms(cells[m] - cells[0])) for m in range(cube.n_cells)]
    kinds = ("subtask", "motion")
    rows = [
        {
            "donor_kind": "subtask",
            "anchor": {"global_idx": 795, "episode": 0, "frame": 795},
            "donor": {"global_idx": 1290, "episode": 0, "frame": 1290, "arm_gap_deg": 9.4, "gripper_gap": 20.0, "time_gap_s": 16.5},
            "subtask": "push in white 2x6",
            "donor_subtask": "approach white 2x4 east of the green board along long side",
            "subtask_differs": True,
            "motion": "right",
            "donor_motion": "left",
            "motion_differs": True,
            "rms": rms,
            "rms_vs_all_donor": [float(isw._rms(cells[m] - cells[cube.all_donor])) for m in range(cube.n_cells)],
            "rms_abs_deg": [r * 10.0 for r in rms],
            "per_joint": [isw._rms(cells[m] - cells[0], axis=0).tolist() for m in range(cube.n_cells)],
            "per_step": [isw._rms(cells[m] - cells[0], axis=1).tolist() for m in range(cube.n_cells)],
            "main_effect": isw._main_effects(cells, cube),
            "shares": shares,
            "tm_interaction": tm_inter,
            "demo_gap": 0.65,
            "reseed_distance": 0.08,
            "state_follow": [0.5] * 10,
        },
        {
            "donor_kind": "motion",
            "anchor": {"global_idx": 795, "episode": 0, "frame": 795},
            "donor": {"global_idx": 1224, "episode": 0, "frame": 1224, "arm_gap_deg": 7.1, "gripper_gap": 0.0, "time_gap_s": 14.3},
            "subtask": "push in white 2x6",
            "donor_subtask": "push in white 2x6",
            "subtask_differs": False,
            "motion": "right",
            "donor_motion": "down",
            "motion_differs": True,
            "rms": [0.0 if (m == cube.text_bit) else r for m, r in enumerate(rms)],
            "rms_vs_all_donor": [float(isw._rms(cells[m] - cells[cube.all_donor])) for m in range(cube.n_cells)],
            "rms_abs_deg": [r * 10.0 for r in rms],
            "per_joint": [isw._rms(cells[m] - cells[0], axis=0).tolist() for m in range(cube.n_cells)],
            "per_step": [isw._rms(cells[m] - cells[0], axis=1).tolist() for m in range(cube.n_cells)],
            "main_effect": isw._main_effects(cells, cube),
            "shares": shares,
            "tm_interaction": tm_inter,
            "demo_gap": 0.40,
            "reseed_distance": 0.08,
            "state_follow": [0.5] * 10,
        },
    ]
    summary = isw._summarize(rows, horizon=10, cube=cube, donor_kinds=kinds)
    sub_head = summary["kinds"]["subtask"]["headline"]
    assert sub_head["single_in_displacement"]["subtask"] == pytest.approx(0.02)
    assert sub_head["single_in_displacement"]["motion"] == pytest.approx(0.02)
    assert sub_head["single_in_displacement"]["subtask_motion"] == pytest.approx(0.50)
    assert sub_head["tm_over_max_single"] == pytest.approx(25.0)
    # Same-subtask motion pairs must not produce None interactions when subtask_differs_n == 0.
    mot_head = summary["kinds"]["motion"]["headline"]
    assert mot_head["interactions"] is not None

    isw._render_distributions(rows, summary, str(tmp_path / "input_swap.png"), cube)
    isw._render_per_joint(summary, [f"j{j}" for j in range(7)], str(tmp_path / "per_joint.png"), cube)
    isw._render_shares(summary, str(tmp_path / "variance_shares.png"), cube)
    isw._render_shares(summary, str(tmp_path / "effect_shares.png"), cube, squared=False)
    notes = isw._pair_notes("subtask", "p50", rows[0]["subtask"], rows[0], cube, max_rows=14)
    assert "tied T+M" in notes and "TM/max = 25.00x" in notes
    manifest = isw._write_manifest(str(tmp_path), summary, [], cube)
    metric_keys = {m["key"] for m in manifest["metrics"]}
    assert "kinds.subtask.headline.single_in_displacement.subtask_motion" in metric_keys
    assert "kinds.subtask.headline.tm_over_max_single" in metric_keys


def test_val_loss_targeted_swap_pairs_include_subtask_motion_and_tied():
    from lerobot.rl.flux3.val_loss import _parse_targeted_swap_pairs

    spec = "subtask=795:1290,motion=795:1224,torque=1023:1128"
    contrasts = _parse_targeted_swap_pairs(
        spec,
        n_frames=2937,
        stride=1,
        use_wrist_depth=True,
        state_dim=14,
        action_dim=7,
        enabled_factors={"state", "image", "depth", "torque", "subtask", "motion"},
        caption_include_motion=True,
    )
    assert (795, 1290, "subtask") in contrasts
    assert (795, 1290, "subtask_motion") in contrasts
    assert (795, 1224, "motion") in contrasts
    assert (1023, 1128, "torque") in contrasts
    # Multi-step causal wrist depth window [1, 3, H, W] extracts the current frame [H, W].
    multi_depth = torch.arange(1, 1 + 3 * 4 * 5, dtype=torch.float32).reshape(1, 3, 4, 5)
    img2d = isw._depth_image(multi_depth)
    assert img2d.shape == (4, 5)
    assert np.allclose(img2d, multi_depth[0, -1].numpy())


