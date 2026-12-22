"""Rollout-side subtask bookkeeping (Phase 3 slice 2)."""

import pytest

pytest.importorskip("transformers", reason="runtime module imports policy deps")

from lerobot.policies.molmoact2.processor_molmoact2 import (  # noqa: E402
    MolmoAct2PackInputsProcessorStep,
)
from lerobot.rl.rtc_actor_runtime import RTCSharedState  # noqa: E402


def test_update_subtask():
    shared = RTCSharedState()

    shared.update_subtask("reach the cup", 0)
    assert shared.subtask_snapshot() == ("reach the cup", 0)

    shared.update_subtask("grasp the cup", 1)
    assert shared.subtask_snapshot() == ("grasp the cup", 1)

    # Snap misses keep the raw text with index -1.
    shared.update_subtask("wiggle mysteriously", -1)
    assert shared.subtask_snapshot() == ("wiggle mysteriously", -1)


def test_clear_subtask_state():
    shared = RTCSharedState()
    shared.update_subtask("reach the cup", 0)
    shared.clear_subtask_state()

    assert shared.subtask_snapshot() == (None, -1)


def test_subtask_script_walk():
    shared = RTCSharedState()
    shared.set_subtask_script([("grasp the cup", 1), ("return to home", 5), ("wiggle", -1)])
    assert shared.subtask_snapshot() == ("grasp the cup", 1)

    assert shared.advance_subtask(1) == 1
    assert shared.advance_subtask(1) == 2
    assert shared.subtask_snapshot() == ("wiggle", -1)
    # Clamped at the end, then back one.
    assert shared.advance_subtask(1) == 2
    assert shared.advance_subtask(-1) == 1
    assert shared.subtask_snapshot() == ("return to home", 5)

    # Episode reset rewinds to the first entry; back clamps at the start.
    shared.clear_subtask_state()
    assert shared.subtask_snapshot() == ("grasp the cup", 1)
    assert shared.advance_subtask(-1) == 0


def test_subtask_console_home_override():
    from types import SimpleNamespace

    from lerobot.rl.subtask_console import SubtaskConsole

    shared = RTCSharedState()
    console = SubtaskConsole(["grasp the cup", "move the cup"], "return to home", ["grasp the cup", "return to home"], shared)
    assert console.home == ("return to home", 1, {})
    assert shared.subtask_snapshot() == ("grasp the cup", 0)

    # r latches home immediately without moving the cursor; the next n resumes the script.
    console._on_press(SimpleNamespace(char="r"))
    assert shared.subtask_snapshot() == ("return to home", 1)
    assert shared.subtask_cursor == 0
    console._on_press(SimpleNamespace(char="n"))
    assert shared.subtask_snapshot() == ("move the cup", -1)
    console._on_press(SimpleNamespace(char="r"))
    console._on_press(SimpleNamespace(char="b"))
    assert shared.subtask_snapshot() == ("grasp the cup", 0)
    # No precision/contact lists: nothing latched, the prompt metadata stays the constants.
    assert shared.subtask_metadata_snapshot() == {}


def test_subtask_console_latches_precision_and_contact():
    from types import SimpleNamespace

    from lerobot.rl.molmoact2.rl_molmoact2 import MolmoAct2RLConfig
    from lerobot.rl.rtc_actor_runtime import _merge_subtask_metadata
    from lerobot.rl.subtask_console import SubtaskConsole, script_metadata

    cfg = MolmoAct2RLConfig(
        eval_subtasks=["grasp the cup", "place the cup"],
        eval_subtask_precisions=[4, 2],
        eval_subtask_contacts=["side-pinch", "set-down"],
    )
    metadata, home_metadata = script_metadata(cfg)
    assert metadata == [{"precision": 4, "contact": 1}, {"precision": 2, "contact": 9}]
    assert home_metadata == {"precision": 1, "contact": 14}

    shared = RTCSharedState()
    console = SubtaskConsole(
        cfg.eval_subtasks, cfg.eval_home_subtask, [], shared, metadata=metadata, home_metadata=home_metadata
    )
    constants = {"quality": 5, "mistake": False, "speed": 5}
    assert _merge_subtask_metadata(constants, shared) == {**constants, "precision": 4, "contact": 1}

    console._on_press(SimpleNamespace(char="n"))
    assert shared.subtask_snapshot() == ("place the cup", -1)
    assert shared.subtask_metadata_snapshot() == {"precision": 2, "contact": 9}
    console._on_press(SimpleNamespace(char="r"))
    assert shared.subtask_snapshot() == ("return to home", -1)
    assert shared.subtask_metadata_snapshot() == {"precision": 1, "contact": 14}
    console._on_press(SimpleNamespace(char="b"))
    assert shared.subtask_metadata_snapshot() == {"precision": 4, "contact": 1}
    # Episode reset rewinds metadata with the step; metadata off stays None.
    console._on_press(SimpleNamespace(char="n"))
    shared.clear_subtask_state()
    assert shared.subtask_metadata_snapshot() == {"precision": 4, "contact": 1}
    assert _merge_subtask_metadata(None, shared) is None


def test_script_metadata_per_channel():
    """One list set = that channel only; neither set = no per-step keys (today's prompt)."""
    from lerobot.rl.molmoact2.rl_molmoact2 import MolmoAct2RLConfig
    from lerobot.rl.subtask_console import script_metadata

    only_precision = MolmoAct2RLConfig(eval_subtasks=["grasp the cup"], eval_subtask_precisions=[3])
    assert script_metadata(only_precision) == ([{"precision": 3}], {"precision": 1})
    neither = MolmoAct2RLConfig(eval_subtasks=["grasp the cup"])
    assert script_metadata(neither) == ([{}], {})


def test_extract_metadata_from_columns():
    import torch

    step = object.__new__(MolmoAct2PackInputsProcessorStep)

    out = step._extract_metadata(
        {
            "metadata_quality": torch.tensor([5.0, 3.0]),
            "metadata_mistake": torch.tensor([0.0, 1.0]),
            "metadata_speed": torch.tensor([2.0, 0.0]),
        },
        batch_size=2,
    )
    assert out[0] == {"quality": 5, "mistake": False, "speed": 2}
    assert out[1] == {"quality": 3, "mistake": True, "speed": 0}

    # Speed column omitted (datasets without a speed table): clause renders partially.
    out = step._extract_metadata(
        {
            "metadata_quality": torch.tensor([4.0]),
            "metadata_mistake": torch.tensor([1.0]),
        },
        batch_size=1,
    )
    assert out[0] == {"quality": 4, "mistake": True}

    # Precision/contact columns: -1 = absent, the key is omitted.
    out = step._extract_metadata(
        {
            "metadata_quality": torch.tensor([5.0, 5.0]),
            "metadata_mistake": torch.tensor([0.0, 0.0]),
            "metadata_speed": torch.tensor([3.0, 3.0]),
            "metadata_precision": torch.tensor([4.0, -1.0]),
            "metadata_contact": torch.tensor([14.0, -1.0]),
        },
        batch_size=2,
    )
    assert out[0] == {"quality": 5, "mistake": False, "speed": 3, "precision": 4, "contact": 14}
    assert out[1] == {"quality": 5, "mistake": False, "speed": 3}

    # Explicit dict beats columns; absent everything = None.
    assert step._extract_metadata({"metadata": {"quality": 5}}, 2) == [{"quality": 5}] * 2
    assert step._extract_metadata({}, 2) == [None, None]


def test_subtask_console_freeze_toggle():
    from types import SimpleNamespace

    from lerobot.rl.subtask_console import SubtaskConsole

    shared = RTCSharedState()
    console = SubtaskConsole(["grasp the cup"], "return to home", ["grasp the cup"], shared)
    assert shared.frozen is False
    console._on_press(SimpleNamespace(char="f"))
    assert shared.frozen is True
    console._on_press(SimpleNamespace(char="f"))
    assert shared.frozen is False
    # The script cursor is untouched by the freeze key.
    assert shared.subtask_cursor == 0


def test_subtask_console_model_swap_requires_freeze():
    from types import SimpleNamespace

    from lerobot.rl.subtask_console import SubtaskConsole

    shared = RTCSharedState()
    shared.policy_names = ["ckpt_a", "ckpt_b"]
    console = SubtaskConsole(["grasp the cup"], "return to home", ["grasp the cup"], shared)
    console._on_press(SimpleNamespace(char="p"))
    assert shared.active_policy == 0  # not frozen: ignored
    console._on_press(SimpleNamespace(char="f"))
    console._on_press(SimpleNamespace(char="p"))
    assert shared.active_policy == 1
    console._on_press(SimpleNamespace(char="o"))
    assert shared.active_policy == 0
    console._on_press(SimpleNamespace(char="f"))
    assert shared.frozen is False and shared.active_policy == 0
    # A key for a model that is not loaded is a no-op.
    shared.policy_names = ["ckpt_a"]
    console._on_press(SimpleNamespace(char="f"))
    console._on_press(SimpleNamespace(char="p"))
    assert shared.active_policy == 0


def test_subtask_rerun_markdown_updates_across_keys():
    from types import SimpleNamespace

    from lerobot.rl.subtask_console import SubtaskConsole, format_subtask_markdown, subtask_hud_snapshot

    shared = RTCSharedState()
    shared.episode_active = True
    shared.policy_names = [
        "/tmp/outputs/runs/rebot-flux3-lego-20261213/checkpoints/001600/pretrained_model",
        "/tmp/outputs/runs/rebot-flux3-lego-20261213/checkpoints/001200/pretrained_model",
    ]
    console = SubtaskConsole(
        ["approach white 2x6 along long side", "grasp white 2x6 along long side", "move white 2x6 to (1, 1)-(2, 6)"],
        "return home",
        [],
        shared,
    )
    snap0 = subtask_hud_snapshot(shared)
    md0 = format_subtask_markdown(snap0, home_entry=console.home)
    assert "LIVE" in md0
    assert "# ▶ [1/3] approach white 2x6 along long side" in md0
    assert "grasp white 2x6 along long side" in md0
    assert "`[o] 001600`" in md0 and "`[p] 001200`" in md0

    console._on_press(SimpleNamespace(char="n"))
    console._on_press(SimpleNamespace(char="f"))
    console._on_press(SimpleNamespace(char="p"))
    console._on_press(SimpleNamespace(char="r"))
    snap1 = subtask_hud_snapshot(shared)
    assert snap1 != snap0
    md1 = format_subtask_markdown(snap1, home_entry=console.home)
    assert "FROZEN" in md1
    assert "`[p] 001200`" in md1
    assert "# 🏠 [HOME] return home" in md1
    assert "grasp white 2x6 along long side" in md1


def test_motion_oracle_keys_and_rig_depth_history_injection():
    from types import SimpleNamespace

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.rl.flux3.rl_flux3 import Flux3RLConfig
    from lerobot.rl.rtc_actor_runtime import _rig_history_offsets
    from lerobot.rl.subtask_console import (
        SubtaskConsole,
        format_subtask_markdown,
        script_metadata,
        subtask_hud_snapshot,
    )

    cfg = Flux3RLConfig(
        caption_include_motion=True,
        eval_motion="neutral",
        eval_subtasks=["approach white 2x6 along long side", "push in white 2x6"],
        eval_home_subtask="return home",
        use_wrist_depth=True,
        wrist_depth_mode="rope_stem",
        wrist_depth_offsets_frames=[-60, -30, 0],
        obs_offsets_frames=[-60, -30, -15, 0],
        n_obs_steps=4,
        history_snapshots=3,
        canvas_hw=(416, 832),
        camera_keys=["observation.images.top", "observation.images.wrist"],
        input_features={
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 416, 416)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 416, 416)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
    )
    cfg.memory.history_keys = ["observation.images.top", "observation.images.wrist"]
    cfg.memory.history_offsets_seconds = [-2.0, -1.0]

    # _rig_history_offsets auto-injects depth.wrist.depth lookbacks without needing it in memory.history_keys
    fake_env = SimpleNamespace(
        fps=30,
        features={"observation.images.top": {}, "observation.images.wrist": {}, "observation.state": {}},
        features_map={},
        robot=SimpleNamespace(
            cameras={"top": SimpleNamespace(use_depth=False), "wrist": SimpleNamespace(use_depth=True)}
        ),
    )
    base_offsets = {
        "observation.images.top": [60, 30],
        "observation.images.wrist": [60, 30],
        "observation.state": [60, 30, 15],
    }
    rig_offsets = _rig_history_offsets(base_offsets, SimpleNamespace(policy=cfg, env=fake_env))
    assert rig_offsets["observation.images.top"] == [60, 30]
    assert rig_offsets["observation.images.wrist"] == [60, 30]
    assert rig_offsets["observation.state"] == [60, 30, 15]
    assert rig_offsets["depth.wrist.depth"] == [60, 30]

    metadata, home_metadata = script_metadata(cfg)
    assert metadata == [{"motion": "neutral"}, {"motion": "neutral"}]
    assert home_metadata == {"motion": "neutral"}

    shared = RTCSharedState()
    shared.episode_active = True
    console = SubtaskConsole(
        cfg.eval_subtasks,
        cfg.eval_home_subtask,
        [],
        shared,
        metadata=metadata,
        home_metadata=home_metadata,
    )
    assert console.motion_enabled is True
    assert shared.subtask_metadata_snapshot() == {"motion": "neutral"}

    # Latched WASD + Q/E per-axis keys:
    #   LR: a=left (+1),    d=right (-1),    z=neutral (0)
    #   FB: w=forward (+1), s=backward (-1), x=neutral (0)
    #   UD: q=up (+1),      e=down (-1),     c=neutral (0)
    #   v = all-axes neutral (0, 0, 0)
    console._on_press(SimpleNamespace(char="w"))  # +FB (forward)
    console._on_press(SimpleNamespace(char="d"))  # -LR (right)
    console._on_press(SimpleNamespace(char="e"))  # -UD (down)
    assert shared.subtask_metadata_snapshot()["motion"] == "forward + right + down"

    # OS key-repeat (and lacking on_release) keeps the latched state steady without neutral flicker
    console._on_press(SimpleNamespace(char="w"))
    assert not hasattr(console, "_on_release")
    assert shared.subtask_metadata_snapshot()["motion"] == "forward + right + down"
    md_live = format_subtask_markdown(subtask_hud_snapshot(shared), home_entry=console.home)
    assert "[motion: forward + right + down]" in md_live
    assert "`[a/d/z w/s/x q/e/c v]` motion" in md_live
    assert "LR (`a/d/z`): **right**" in md_live
    assert "FB (`w/s/x`): **forward**" in md_live
    assert "UD (`q/e/c`): **down**" in md_live
    assert "[HOME]" not in md_live  # live motion change must NOT masquerade as home override!

    # Flipping or zeroing individual axis channels leaves the other axes latched
    console._on_press(SimpleNamespace(char="a"))  # LR -> +1 (left)
    assert shared.subtask_metadata_snapshot()["motion"] == "forward + left + down"
    console._on_press(SimpleNamespace(char="z"))  # LR -> 0 (LR neutral)
    assert shared.subtask_metadata_snapshot()["motion"] == "forward + down"
    console._on_press(SimpleNamespace(char="s"))  # FB -> -1 (backward)
    console._on_press(SimpleNamespace(char="q"))  # UD -> +1 (up)
    assert shared.subtask_metadata_snapshot()["motion"] == "backward + up"
    console._on_press(SimpleNamespace(char="x"))  # FB -> 0 (FB neutral)
    assert shared.subtask_metadata_snapshot()["motion"] == "up"
    console._on_press(SimpleNamespace(char="c"))  # UD -> 0 (UD neutral)
    assert shared.subtask_metadata_snapshot()["motion"] == "neutral"

    # v zeros all three axes in one tap
    console._on_press(SimpleNamespace(char="a"))
    console._on_press(SimpleNamespace(char="w"))
    console._on_press(SimpleNamespace(char="e"))
    assert shared.subtask_metadata_snapshot()["motion"] == "forward + left + down"
    console._on_press(SimpleNamespace(char="v"))
    assert shared.subtask_metadata_snapshot()["motion"] == "neutral"

    # Subtask transitions (n / b / r) and episode reset clear latched motion back to step default ("neutral")
    console._on_press(SimpleNamespace(char="a"))
    assert shared.subtask_metadata_snapshot()["motion"] == "left"
    console._on_press(SimpleNamespace(char="n"))
    assert shared.subtask_snapshot()[0] == "push in white 2x6"
    assert shared.subtask_metadata_snapshot()["motion"] == "neutral"

    console._on_press(SimpleNamespace(char="e"))
    assert shared.subtask_metadata_snapshot()["motion"] == "down"
    console._on_press(SimpleNamespace(char="r"))
    assert shared.subtask_snapshot()[0] == "return home"
    assert shared.subtask_metadata_snapshot()["motion"] == "neutral"

    console._on_press(SimpleNamespace(char="q"))
    assert shared.subtask_metadata_snapshot()["motion"] == "up"
    console._on_press(SimpleNamespace(char="b"))
    assert shared.subtask_snapshot()[0] == "approach white 2x6 along long side"
    assert shared.subtask_metadata_snapshot()["motion"] == "neutral"

    console._on_press(SimpleNamespace(char="d"))
    shared.clear_subtask_state()
    assert shared.subtask_metadata_snapshot()["motion"] == "neutral"

    # Programmatic LLM oracle hooks on RTCSharedState
    assert shared.set_motion_axes(-1, 1, 1) == "backward + left + up"
    assert shared.set_motion_phrase("down") == "down"
    with pytest.raises(ValueError, match="Unknown motion phrase"):
        shared.set_motion_phrase("teleport sideways")

