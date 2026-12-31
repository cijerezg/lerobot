from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from lerobot.rl.flux3 import windows
from lerobot.rl.flux3.rl_flux3 import render_caption
from lerobot.rl.flux3.rl_flux3_trainer import COMMAND_WINDOW, MISTAKE, SPEED, STATE_WINDOW, Flux3Trainer
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.gripper_torque import smooth_gripper_torque
from lerobot.utils.motor_velocity import smooth_velocity

CAMERA = "observation.images.top"


def frames():
    """Two episodes, 5 and 4 frames."""
    rng = np.random.default_rng(0)
    n = 9
    return pd.DataFrame(
        {
            "index": range(n),
            "episode_index": [0] * 5 + [1] * 4,
            ACTION: list(rng.normal(size=(n, 7)).astype(np.float32)),
            OBS_STATE: list(rng.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_VELOCITY: list(rng.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_EFFORT: list(rng.normal(size=(n, 7)).astype(np.float32)),
        }
    )


def test_windows_hold_at_the_ends_of_the_episode():
    index = windows.windows(np.arange(9)[:, None], frames(), [-2, 0, 3])[..., 0]
    assert index[0].tolist() == [0, 0, 3]
    assert index[3].tolist() == [1, 3, 4]
    assert index[5].tolist() == [5, 5, 8]
    assert index[8].tolist() == [6, 8, 8]


def test_command_targets_are_deltas_within_the_episode_with_the_gripper_absolute():
    table = frames()
    commands = np.stack(table[ACTION])
    targets = windows.command_targets(commands, table, [-1])
    assert np.allclose(targets[[0, 5], :6], 0)
    assert np.allclose(targets[6, :6], commands[6, :6] - commands[5, :6])
    assert np.allclose(targets[:, 6], commands[:, 6])


def test_state_is_position_velocity_torque_smoothed_per_episode():
    table = frames()
    state = windows.states(table)
    assert state.shape == (9, 21) and state.dtype == np.float32
    assert np.allclose(state[:, :7], np.stack(table[OBS_STATE]))
    assert np.allclose(state[5:, 7:14], smooth_velocity(np.stack(table[windows.OBS_VELOCITY])[5:]), atol=1e-6)
    effort = np.stack(table[windows.OBS_EFFORT]).astype(np.float64)
    assert np.allclose(state[5:, 16], smooth_gripper_torque(effort[5:, 2]), atol=1e-6)


def test_caption():
    assert render_caption("tidy up the table", "approach nut", False, "low") == (
        "The task is to tidy up the table. The current step is approach nut. No mistakes are made. The speed is low."
    )
    assert "step is grasp nut. Mistakes are made. The speed is fast." in render_caption("t", "grasp nut", True, "fast")
    assert render_caption("build on the green board", "push in white 2x6", False, "neutral", quality="high") == (
        "The task is to build on the green board. The current step is push in white 2x6. No mistakes are made. The quality is high. The speed is neutral."
    )
    assert render_caption("build on the green board", "place brown 2x4 1 down from the orange marker", True, "low", quality="bad") == (
        "The task is to build on the green board. The current step is place brown 2x4 1 down from the orange marker. Mistakes are made. The quality is bad. The speed is low."
    )
    assert render_caption("build on the green board", "adjust white 2x6", False, "low", quality_high=False, include_speed=False) == (
        "The task is to build on the green board. The current step is adjust white 2x6. No mistakes are made. The quality is neutral."
    )


def test_three_way_quality_and_speed_levels(tmp_path):
    from lerobot.rl.flux3.rl_flux3 import QUALITY_LEVELS, SPEED_LEVELS

    # 1. Explicit meta/quality_level.parquet + meta/speed_level.parquet (2026-12-30 convention)
    meta = tmp_path / "new_root" / "meta"
    meta.mkdir(parents=True)
    pd.DataFrame(
        {"from_index": [0, 10, 20], "to_index": [10, 20, 30], "level": ["high", "neutral", "bad"]}
    ).to_parquet(meta / "quality_level.parquet")
    pd.DataFrame({"from_index": [12], "to_index": [15]}).to_parquet(meta / "mistakes.parquet")
    pd.DataFrame(
        {"from_index": [0, 10, 20], "to_index": [10, 20, 30], "level": ["low", "neutral", "fast"]}
    ).to_parquet(meta / "speed_level.parquet")

    q_arr = windows.quality_levels(tmp_path / "new_root", 30)
    s_arr = windows.speed_levels(tmp_path / "new_root", 30)
    assert [QUALITY_LEVELS[int(q_arr[i])] for i in (0, 11, 13, 25)] == ["high", "neutral", "bad", "bad"]
    assert [SPEED_LEVELS[int(s_arr[i])] for i in (0, 15, 25)] == ["low", "neutral", "fast"]

    # 2. Legacy root fallback (quality_high.parquet + mistakes.parquet + slow/normal/fast)
    old_meta = tmp_path / "old_root" / "meta"
    old_meta.mkdir(parents=True)
    pd.DataFrame({"from_index": [0], "to_index": [10], "high": [True]}).to_parquet(old_meta / "quality_high.parquet")
    pd.DataFrame({"from_index": [20], "to_index": [30]}).to_parquet(old_meta / "mistakes.parquet")
    pd.DataFrame(
        {"from_index": [0, 10, 20], "to_index": [10, 20, 30], "level": ["slow", "normal", "fast"]}
    ).to_parquet(old_meta / "speed_level.parquet")

    q_old = windows.quality_levels(tmp_path / "old_root", 30)
    s_old = windows.speed_levels(tmp_path / "old_root", 30)
    assert [QUALITY_LEVELS[int(q_old[i])] for i in (5, 15, 25)] == ["high", "neutral", "bad"]
    assert [SPEED_LEVELS[int(s_old[i])] for i in (5, 15, 25)] == ["low", "neutral", "fast"]


def test_training_batch_orders_the_frames_and_marks_windows_past_the_episode_end():
    cfg = SimpleNamespace(policy=SimpleNamespace(task="fallback", camera_order=[CAMERA]))
    dataset = SimpleNamespace(
        meta=SimpleNamespace(
            tasks=pd.DataFrame({"task_index": [0]}, index=["tidy up the table"]),
            subtasks=pd.DataFrame({"subtask_index": [0, 1]}, index=["approach nut", "grasp nut"]),
        )
    )
    image = lambda *values: torch.tensor(values, dtype=torch.uint8)[None, :, None, None, None].expand(2, -1, 3, 2, 2)  # noqa: E731
    raw = {
        "complementary_info": {
            "task_index": torch.tensor([0, 0]),
            "subtask_index": torch.tensor([0, 1]),
            MISTAKE: torch.tensor([False, True]),
            SPEED: torch.tensor([0, 2]),
            STATE_WINDOW: torch.zeros(2, 3, 21),
            COMMAND_WINDOW: torch.zeros(2, 45, 7),
            f"future.{CAMERA}": image(51, 102),
            "future_visual_valid": torch.tensor([True, False]),
        }
    }
    observations = {f"history.{CAMERA}": image(0, 255), CAMERA: image(0)[:, 0]}
    batch = Flux3Trainer().build_training_batch(raw, observations, None, None, lambda b: b, dataset, cfg)
    assert batch[CAMERA].shape == (2, 5, 3, 2, 2)
    assert torch.allclose(batch[CAMERA][0, :, 0, 0, 0], torch.tensor([0, 1, 0, 0.2, 0.4]))
    assert batch["task"][1] == "The task is to tidy up the table. The current step is grasp nut. Mistakes are made. The speed is fast."
    assert batch["action_is_pad"].tolist() == [False, True]
    assert batch[OBS_STATE].shape == (2, 3, 21) and batch[ACTION].shape == (2, 45, 7)


# -- run time ---------------------------------------------------------------------------------------------


def runtime_config(**overrides):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.rl.flux3.rl_flux3 import Flux3RLConfig

    cameras = [CAMERA, "observation.images.wrist"]
    defaults = dict(
        n_obs_steps=3,
        history_snapshots=3,
        obs_stride=30,
        camera_keys=cameras,
        canvas_hw=(448, 896),
        chunk_size=42,
        n_action_steps=42,
        delta_absolute_dims=[-1],
        input_features={
            **{camera: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 448, 448)) for camera in cameras},
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(21,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        device="cpu",
    )
    defaults.update(overrides)
    return Flux3RLConfig(**defaults)


def test_runtime_state_window_is_the_training_state_window():
    from lerobot.rl.flux3.inference import state_window

    rng = np.random.default_rng(1)
    n = 200
    table = pd.DataFrame(
        {
            "index": range(n),
            "episode_index": [0] * n,
            OBS_STATE: list(rng.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_VELOCITY: list(rng.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_EFFORT: list(rng.normal(size=(n, 7)).astype(np.float32)),
        }
    )
    offsets = [-60, -30, 0]
    trained = windows.windows(windows.states(table), table, offsets)
    velocity, effort = np.stack(table[windows.OBS_VELOCITY]), np.stack(table[windows.OBS_EFFORT])
    for now in (0, 3, 40, 199):
        # the runtime keeps the last 60 + 5 readings (RTCSharedState.configure_history)
        kept = slice(max(0, now + 1 - 65), now + 1)
        state = state_window(trained[now, :, :7], velocity[kept].tolist(), effort[kept].tolist(), offsets)
        assert np.allclose(state, trained[now], atol=1e-6)


def runtime_observation(second: float):
    image = lambda *values: torch.tensor(values)[None, :, None, None, None].expand(1, -1, 3, 480, 640)  # noqa: E731
    return {
        f"history.{CAMERA}": image(0.0, 0.5),
        CAMERA: image(1.0)[:, 0],
        "history.observation.images.wrist": image(0.0, 0.5),
        "observation.images.wrist": image(1.0)[:, 0],
        f"history.{OBS_STATE}": torch.tensor([[[0.0] * 7, [1.0] * 7]]),
        OBS_STATE: torch.full((1, 7), second),
    }


def test_inference_batch_has_the_training_inputs():
    from lerobot.rl.flux3.inference import COMMAND_HISTORY

    cfg = SimpleNamespace(policy=runtime_config(eval_speed="slow"))
    context = {"preprocessor": lambda b: b, "subtask": "approach nut"}
    readings = [[float(i)] * 7 for i in range(10)]
    batch = Flux3Trainer().build_inference_batch(
        runtime_observation(2.0), "tidy up the table", cfg, velocities=readings, torques=readings,
        last_action=torch.full((1, 7), 5.0), **context,
    )
    assert batch["task"] == [
        "The task is to tidy up the table. The current step is approach nut. No mistakes are made. The speed is low."
    ]
    assert batch[CAMERA].shape == (1, 3, 3, 448, 448)
    assert batch[CAMERA][0, :, 0, 0, 0].tolist() == [0.0, 0.5, 1.0]
    assert batch[OBS_STATE].shape == (1, 3, 21)
    assert batch[OBS_STATE][0, :, 0].tolist() == [0.0, 1.0, 2.0]
    # readings 5..9 under the weights 0.15 0.15 0.2 0.25 0.25; -1 s and -2 s are held at the first reading
    assert torch.allclose(batch[OBS_STATE][0, :, 7], torch.tensor([0.0, 0.0, 7.3]))
    assert batch[COMMAND_HISTORY].shape == (1, 3, 7) and (batch[COMMAND_HISTORY] == 5.0).all()
    # warm-up and the start of an episode: no reading, no command yet
    batch = Flux3Trainer().build_inference_batch(
        runtime_observation(2.0), "tidy up the table", cfg, velocities=[], torques=[], last_action=None, **context
    )
    assert (batch[OBS_STATE][0, :, 7:] == 0).all() and (batch[COMMAND_HISTORY] == 2.0).all()


def test_runtime_chunk_is_decoded_from_the_last_command(tmp_path):
    import json

    stats = {
        "state": {"q01": [-1.0] * 21, "q99": [1.0] * 21},
        "action": {"q01": [-2.0] * 7, "q99": [2.0] * 7},
    }
    (tmp_path / "config.json").write_text(json.dumps({"normalization_stats": stats}))
    cfg = SimpleNamespace(policy=runtime_config(pretrained_path=tmp_path))
    trainer = Flux3Trainer()
    preprocessor, postprocessor = trainer.make_inference_processors(cfg)
    readings = [[0.5] * 7]
    batch = trainer.build_inference_batch(
        runtime_observation(2.0), "tidy up the table", cfg, preprocessor=preprocessor, subtask="approach nut",
        velocities=readings, torques=readings, last_action=torch.full((1, 7), 5.0),
    )
    assert batch[CAMERA].shape == (1, 3, 3, 448, 448) and batch[OBS_STATE].shape == (1, 3, 21)
    assert torch.allclose(batch[OBS_STATE][0, 0], torch.tensor([0.0] * 7 + [0.5] * 14))
    # the runtime hands over the chunk without its batch axis: [T, 7], normalized
    commands = postprocessor(torch.full((42, 7), 0.5))
    assert commands.shape == (42, 7)
    assert torch.allclose(commands[:, 0], 5.0 + torch.arange(1, 43))  # deltas of 1 from the last command
    assert torch.allclose(commands[:, 6], torch.ones(42))  # the gripper is the command itself


def test_runtime_policy_takes_the_runtime_arguments(monkeypatch):
    from lerobot.policies.flux3 import Flux3Policy
    from lerobot.rl.flux3.inference import Flux3RuntimePolicy

    monkeypatch.setattr(Flux3Policy, "predict_action_chunk", lambda self, batch: batch)
    policy = Flux3RuntimePolicy.__new__(Flux3RuntimePolicy)
    assert policy.predict_action_chunk("b", inference_delay=2, prev_chunk_left_over=None, execution_horizon=12) == "b"


def test_per_timestep_anchor_roundtrip_and_rtc_alignment(tmp_path):
    from lerobot.policies.flux3.processor_flux3 import (
        make_flux3_pre_post_processors,
        make_flux3_pre_post_processors_from_pretrained,
    )
    from lerobot.rl.flux3.inference import chunk_postprocessor
    from lerobot.rl.rtc_actor_runtime import align_prev_actions
    from lerobot.utils.action_smoothing import apply_butterworth_filter

    table = frames()  # ep0: 5 frames, ep1: 4 frames
    cmds = np.stack(table[ACTION]).astype(np.float32)
    st = windows.states(table)
    chunks = windows.anchor_chunks(cmds, st, table, chunk_size=3, absolute_dims=[-1])
    # Valid 3-step starts: indices 0,1,2 in ep0 (len 5) and 5,6 in ep1 (len 4) = 5 starts
    assert chunks.shape == (5, 3, 7)
    assert np.allclose(chunks[0, :, :6], cmds[0:3, :6] - st[0:1, :6])
    assert np.allclose(chunks[0, :, 6], cmds[0:3, 6])

    # Build per-timestep quantiles with diverging spread across k=0..17
    chunk_size = 18
    q01 = [[-(k + 1) * 2.0] * 6 + [-200.0] for k in range(chunk_size)]
    q99 = [[+(k + 1) * 2.0] * 6 + [0.0] for k in range(chunk_size)]
    stats = {
        "state": {"q01": [-10.0] * 21, "q99": [10.0] * 21},
        "action": {"q01": q01, "q99": q99},
    }
    cfg = runtime_config(
        action_representation="anchor",
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        canvas_hw=(416, 832),
        normalization_stats=stats,
    )
    pre, post = make_flux3_pre_post_processors(cfg)

    # Training window: 3 obs + 18 future commands; state[:, -1, :7] is anchor s_t
    state_win = torch.zeros(2, 3, 21)
    state_win[:, -1, :7] = torch.tensor([[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, -50.0], [-5.0] * 7])
    future_cmds = torch.tensor(
        [
            [[11.0, 21.0, 31.0, 41.0, 51.0, 61.0, -100.0 + 5.0 * k] for k in range(chunk_size)],
            [[-4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -10.0 * k] for k in range(chunk_size)],
        ]
    )
    cmd_win = torch.cat([torch.zeros(2, 3, 7), future_cmds], dim=1)
    imgs = {cam: torch.zeros(2, 3 + chunk_size, 3, 448, 448) for cam in cfg.camera_order}
    processed = pre({OBS_STATE: state_win.clone(), ACTION: cmd_win.clone(), **imgs})
    norm_targets = processed[ACTION]
    assert norm_targets.shape == (2, chunk_size, 7)
    # At k=0, delta=+1 on [-2,+2] -> +0.5; at k=3, delta=+1 on [-8,+8] -> +0.125
    assert torch.allclose(norm_targets[0, 0, :6], torch.full((6,), 0.5), atol=1e-5)
    assert torch.allclose(norm_targets[0, 3, :6], torch.full((6,), 0.125), atol=1e-5)

    # Decode back WITHOUT observation.command_history
    pre({OBS_STATE: state_win.clone(), **{k: v[:, :3] for k, v in imgs.items()}})
    decoded = post(norm_targets)
    assert torch.allclose(decoded, future_cmds, atol=1e-4)

    # Save & reload processors preserve 2D per-timestep quantiles
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    pre2, post2 = make_flux3_pre_post_processors_from_pretrained(cfg, tmp_path)
    pre2({OBS_STATE: state_win[:1].clone(), **{k: v[:1, :3] for k, v in imgs.items()}})
    assert torch.allclose(chunk_postprocessor(post2)(norm_targets[0]), future_cmds[0], atol=1e-4)

    # RTC leftover alignment shifts both anchor_old -> anchor_now AND quantile index [offset:] -> [:n_left]
    normalizer = next(s for s in pre.steps if callable(getattr(s, "_normalize_action", None)))
    anchor_old = state_win[0, -1, :7]
    anchor_now = anchor_old + torch.tensor([0.5, -0.5, 1.0, 0.0, 0.0, -1.0, 30.0])  # gripper shift +30 must be ignored!
    prev_leftover = norm_targets[0, 14:]  # last 4 steps (k=14..17) of chunk 0
    aligned = align_prev_actions(
        prev_actions=prev_leftover,
        anchor_old=anchor_old,
        anchor_now=anchor_now,
        action_encoding="anchor",
        chunk_size=chunk_size,
        normalizer=normalizer,
    )
    # Unnormalizing aligned at k=0..3 around anchor_now must recover exact future_cmds[0, 14:18]!
    padded = torch.zeros(1, chunk_size, 7)
    padded[0, :4] = aligned
    pre({OBS_STATE: torch.cat([torch.zeros(1, 2, 21), torch.cat([anchor_now, torch.zeros(14)])[None, None]], dim=1), **{k: v[:1, :3] for k, v in imgs.items()}})
    reconstructed = post(padded)[0, :4]
    assert torch.allclose(reconstructed, future_cmds[0, 14:18], atol=1e-4)

    # Butterworth exclude_dims=(-1,) leaves step-change gripper exact while smoothing arm joints
    step_chunk = torch.zeros(20, 7)
    step_chunk[10:, :] = 10.0
    filtered = apply_butterworth_filter(step_chunk, exclude_dims=(-1,))
    assert torch.equal(filtered[:, 6], step_chunk[:, 6])
    assert not torch.allclose(filtered[:, 0], step_chunk[:, 0])


def test_runtime_policy_batches_and_applies_rtc_guidance(monkeypatch):
    from lerobot.rl.flux3.inference import Flux3RuntimePolicy
    from tests.policies.flux3.helpers import FakeVideoVAE, MockTextEncoder

    class HistoryFakeVAE(FakeVideoVAE):
        def encode_task(self, video):
            return super().encode(video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)])

    monkeypatch.setattr(Flux3RuntimePolicy, "_build_video_vae", lambda self, cfg: HistoryFakeVAE())
    monkeypatch.setattr(
        Flux3RuntimePolicy,
        "_build_text_encoder",
        lambda self, cfg: MockTextEncoder(self.dit_params.context_in_dim),
    )
    stats = {
        "state": {"q01": [-1.0] * 21, "q99": [1.0] * 21},
        "action": {"q01": [[-1.0] * 7 for _ in range(18)], "q99": [[1.0] * 7 for _ in range(18)]},
    }
    cfg = runtime_config(
        action_representation="anchor",
        canvas_hw=(64, 128),
        chunk_size=18,
        n_action_steps=18,
        text_fixed_length=16,
        guidance_scale=1.0,
        guidance_scale_action=1.0,
        normalization_stats=stats,
        dit_config={
            "hidden_size": 64,
            "num_heads": 2,
            "axes_dim": [8, 8, 8, 8],
            "depth": 1,
            "depth_single_blocks": 1,
            "depth_late_blocks": 0,
        },
        input_features={
            CAMERA: runtime_config().input_features[CAMERA].__class__(type=runtime_config().input_features[CAMERA].type, shape=(3, 64, 64)),
            "observation.images.wrist": runtime_config().input_features[CAMERA].__class__(type=runtime_config().input_features[CAMERA].type, shape=(3, 64, 64)),
            OBS_STATE: runtime_config().input_features[OBS_STATE],
        },
    )
    policy = Flux3RuntimePolicy(cfg)
    batch = {
        CAMERA: torch.rand(2, 3, 3, 64, 64),
        "observation.images.wrist": torch.rand(2, 3, 3, 64, 64),
        OBS_STATE: torch.zeros(2, 3, 21),
        "task": ["The task is a.", "The task is b."],
    }
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    unguided = policy.predict_action_chunk(batch, generator=g1)
    target_prefix = torch.full((2, 10, 7), 0.75)
    guided = policy.predict_action_chunk(
        batch,
        inference_delay=4,
        prev_chunk_left_over=target_prefix,
        execution_horizon=10,
        generator=g2,
    )
    assert unguided.shape == guided.shape == (2, 18, 7)
    # RTC guidance must pull the delayed prefix significantly closer to target_prefix (0.75)
    err_unguided = (unguided[:, :4] - 0.75).abs().mean()
    err_guided = (guided[:, :4] - 0.75).abs().mean()
    assert err_guided < err_unguided * 0.5

    # Backbone freeze check: trunk requires_grad=False, heads requires_grad=True
    policy.set_backbone_frozen(True)
    assert not next(policy.dit.single_blocks.parameters()).requires_grad
    assert policy.dit.emb_in["action"].weight.requires_grad
    assert policy.dit.emb_in["action_cond"].weight.requires_grad
    policy.set_backbone_frozen(False)
    assert next(policy.dit.single_blocks.parameters()).requires_grad

    # Probe adapter training_losses + stratified flow_timestep_grid + batched sampling
    from types import SimpleNamespace

    from lerobot.policies.flux3 import make_flux3_pre_post_processors
    from lerobot.probes.adapters.flux3 import Flux3Adapter
    from lerobot.probes.objective import flow_timestep_grid

    grid = flow_timestep_grid(cfg, 4)
    assert grid.shape == (4,) and (grid > 0).all() and (grid < 1).all()
    assert list(grid) == sorted(grid)

    pre, post = make_flux3_pre_post_processors(cfg)
    adapter_cfg = SimpleNamespace(policy=cfg, env=SimpleNamespace(fps=30), dataset=SimpleNamespace(video_backend="pyav"))
    adapter = Flux3Adapter(policy, pre, post, torch.device("cpu"), adapter_cfg)
    probe_obs = {
        CAMERA: torch.rand(1, 3, 64, 64),
        f"history.{CAMERA}": torch.rand(1, 2, 3, 64, 64),
        "observation.images.wrist": torch.rand(1, 3, 64, 64),
        "history.observation.images.wrist": torch.rand(1, 2, 3, 64, 64),
        OBS_STATE: torch.zeros(1, 7),
        f"history.{OBS_STATE}": torch.zeros(1, 2, 7),
        "probe_complementary.motor_velocity": torch.zeros(1, 3, 7),
        "probe_complementary.motor_torque": torch.zeros(1, 3, 7),
        "probe_complementary.command_history": torch.zeros(1, 3, 7),
    }
    frame = {
        "obs": probe_obs,
        "gt_actions": torch.full((18, 7), 0.25),
        "state": torch.zeros(7),
        "subtask": "pick up the nut",
        "task": "tidy up the table",
        "metadata": None,
        "episode_idx": 0,
        "frame_idx": 30,
        "global_idx": 30,
    }
    losses = adapter.training_losses(frame, flow_timesteps=torch.from_numpy(grid).float(), flow_noise_seed=123)
    assert losses["loss_flow_by_timestep"].shape == (4,)
    assert losses["loss_flow_by_action_step"].shape == (18,)
    assert losses["loss_flow_by_dim"].shape == (7,)
    assert np.isfinite(losses["loss_flow_joint"]) and np.isfinite(losses["loss_video_flow"])
    # Seeded determinism check
    losses_again = adapter.training_losses(frame, flow_timesteps=torch.from_numpy(grid).float(), flow_noise_seed=123)
    assert np.allclose(losses["loss_flow_by_timestep"], losses_again["loss_flow_by_timestep"])

    # Batched multi-sample draw check
    noise = torch.cat([adapter.flow_noise_like(1, 100 + i) for i in range(4)], dim=0)
    unnorm, norm = adapter.predict_action_chunk_batch(probe_obs, "tidy up the table", ["pick up the nut"] * 4, noise=noise)
    assert unnorm.shape == norm.shape == (4, 18, 7)


def test_flux3_val_loss_and_console_log_metrics(tmp_path, monkeypatch, caplog):
    import json
    import logging

    from lerobot.policies.flux3 import Flux3Policy, make_flux3_pre_post_processors
    from lerobot.rl.flux3.val_loss import ValLoss
    from tests.policies.flux3.helpers import FakeVideoVAE, MockTextEncoder

    class HistoryFakeVAE(FakeVideoVAE):
        def encode_task(self, video):
            return super().encode(video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)])

    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, cfg: HistoryFakeVAE())
    monkeypatch.setattr(
        Flux3Policy,
        "_build_text_encoder",
        lambda self, cfg: MockTextEncoder(self.dit_params.context_in_dim),
    )

    n = 48
    rng = np.random.default_rng(7)
    data_dir = tmp_path / "data" / "chunk-000"
    meta_dir = tmp_path / "meta"
    data_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    import datasets

    table = pd.DataFrame(
        {
            "index": range(n),
            "episode_index": [0] * n,
            "frame_index": range(n),
            "timestamp": np.arange(n, dtype=np.float32) / 30.0,
            "task_index": [0] * n,
            ACTION: list(rng.normal(size=(n, 7)).astype(np.float32)),
            OBS_STATE: list(rng.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_VELOCITY: list(rng.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_EFFORT: list(rng.normal(size=(n, 7)).astype(np.float32)),
        }
    )
    table.to_parquet(data_dir / "file-000.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [6], "mistake": [True]}).to_parquet(meta_dir / "mistakes.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [n], "level": ["fast"]}).to_parquet(meta_dir / "speed_level.parquet")
    (meta_dir / "subtask_windows.json").write_text(
        json.dumps({"episodes": {"0": [{"from_index": 0, "to_index": n, "subtask": "approach nut"}]}})
    )

    class FakeValDataset:
        root = tmp_path
        hf_dataset = datasets.Dataset.from_pandas(table[["index", "episode_index", "frame_index", "task_index"]])
        meta = SimpleNamespace(
            video_keys=[],
            tasks=pd.DataFrame({"task_index": [0]}, index=["tidy up the table"]),
            subtasks=pd.DataFrame({"subtask_index": [0]}, index=["approach nut"]),
        )

        def __len__(self):
            return n

        def __getitem__(self, idx):
            gen = torch.Generator().manual_seed(1000 + int(idx))
            return {
                CAMERA: torch.rand(3, 64, 64, generator=gen),
                "observation.images.wrist": torch.rand(3, 64, 64, generator=gen),
            }

    stats = {
        "state": {"q01": [-1.0] * 21, "q99": [1.0] * 21},
        "action": {"q01": [[-1.0] * 7 for _ in range(18)], "q99": [[1.0] * 7 for _ in range(18)]},
    }
    policy_cfg = runtime_config(
        action_representation="anchor",
        canvas_hw=(64, 128),
        image_storage_size=(64, 64),
        chunk_size=18,
        n_action_steps=18,
        future_video_stride=1,
        text_fixed_length=16,
        action_loss_weight=1.0,
        video_loss_weight=0.2,
        normalization_stats=stats,
        dit_config={
            "hidden_size": 64,
            "num_heads": 2,
            "axes_dim": [8, 8, 8, 8],
            "depth": 1,
            "depth_single_blocks": 1,
            "depth_late_blocks": 0,
        },
        input_features={
            CAMERA: runtime_config().input_features[CAMERA].__class__(
                type=runtime_config().input_features[CAMERA].type, shape=(3, 64, 64)
            ),
            "observation.images.wrist": runtime_config().input_features[CAMERA].__class__(
                type=runtime_config().input_features[CAMERA].type, shape=(3, 64, 64)
            ),
            OBS_STATE: runtime_config().input_features[OBS_STATE],
        },
    )
    policy = Flux3Policy(policy_cfg)
    pre, _ = make_flux3_pre_post_processors(policy_cfg)
    cfg = SimpleNamespace(
        policy=policy_cfg,
        batch_size=3,
        seed=42,
        probe_parameters=SimpleNamespace(random_seed=42),
        dataset=SimpleNamespace(video_backend="pyav"),
    )
    val_loss = ValLoss(FakeValDataset(), policy, pre, cfg, "cpu", n_frames=6, batch_size=3)
    policy.train()
    m1 = val_loss(policy)
    m2 = val_loss(policy)
    assert policy.training  # training mode restored
    assert set(m1) == {"val_loss_actor", "val_action_mse", "val_video_mse"}
    assert all(np.isfinite(v) for v in m1.values())
    # Exact determinism across calls when weights do not move
    assert m1 == m2
    assert np.isclose(m1["val_loss_actor"], 1.0 * m1["val_action_mse"] + 0.2 * m1["val_video_mse"], rtol=1e-5)

    # Backbone freeze does not shift the val_loss_actor yardstick
    policy.set_backbone_frozen(True)
    assert val_loss(policy) == m1

    with caplog.at_level(logging.INFO):
        Flux3Trainer().log_metrics(
            {
                "loss_actor": 1.5,
                "action_mse": 1.4,
                "video_mse": 0.5,
                "actor_grad_norm": 0.8,
                "n_valid_windows": 16.0,
                **m1,
            },
            step=40,
            aim_logger=None,
            _policy=policy,
        )
    assert any("[FLUX3] step=40" in r.message and "val_action_mse" in r.message for r in caplog.records)


def test_stem_freeze_survives_backbone_unfreeze_and_skips_checkpointing(monkeypatch):
    import lerobot.policies.flux3.f3.transformer as transformer_mod
    from lerobot.policies.flux3 import Flux3Policy
    from tests.policies.flux3.helpers import FakeVideoVAE, MockTextEncoder

    class HistoryFakeVAE(FakeVideoVAE):
        def encode_task(self, video):
            return super().encode(video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)])

    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, cfg: HistoryFakeVAE())
    monkeypatch.setattr(
        Flux3Policy,
        "_build_text_encoder",
        lambda self, cfg: MockTextEncoder(self.dit_params.context_in_dim),
    )

    stats = {
        "state": {"q01": [-1.0] * 21, "q99": [1.0] * 21},
        "action": {"q01": [[-1.0] * 7 for _ in range(18)], "q99": [[1.0] * 7 for _ in range(18)]},
    }
    base_feats = runtime_config().input_features
    cfg = runtime_config(
        action_representation="anchor",
        canvas_hw=(64, 128),
        chunk_size=18,
        n_action_steps=18,
        future_video_stride=1,
        text_fixed_length=16,
        gradient_checkpointing=True,
        freeze_text_stem=True,
        freeze_video_stem=True,
        freeze_conditioning_heads=True,
        freeze_single_blocks=1,
        normalization_stats=stats,
        dit_config={
            "hidden_size": 64,
            "num_heads": 2,
            "axes_dim": [8, 8, 8, 8],
            "depth": 1,
            "depth_single_blocks": 2,
            "depth_late_blocks": 0,
        },
        input_features={
            CAMERA: base_feats[CAMERA].__class__(type=base_feats[CAMERA].type, shape=(3, 64, 64)),
            "observation.images.wrist": base_feats[CAMERA].__class__(
                type=base_feats[CAMERA].type, shape=(3, 64, 64)
            ),
            OBS_STATE: base_feats[OBS_STATE],
        },
    )
    policy = Flux3Policy(cfg)
    trainer = Flux3Trainer()
    trainer.freeze_model(policy, SimpleNamespace(policy=cfg))

    optim_param_ids = {id(p) for g in policy.get_optim_params() for p in g["params"]}
    trainable_ids_initial = {id(p) for p in policy.parameters() if p.requires_grad}
    assert optim_param_ids == trainable_ids_initial

    # Check frozen vs trainable modules
    assert not policy.dit.txt_in.weight.requires_grad
    assert not any(p.requires_grad for p in policy.dit.txt_mode_blocks.parameters())
    assert not any(p.requires_grad for p in policy.dit.content_mode_blocks["video"].parameters())
    assert not any(p.requires_grad for p in policy.dit.content_mode_blocks["video_cond"].parameters())
    assert not any(p.requires_grad for p in policy.dit.time_in.parameters())
    assert not any(p.requires_grad for p in policy.dit.vector_in.parameters())
    assert not any(p.requires_grad for p in policy.dit.final_layer["video_cond"].parameters())
    assert not any(p.requires_grad for p in policy.dit.final_layer["action_cond"].parameters())
    assert not any(p.requires_grad for p in policy.dit.single_blocks[0].parameters())
    assert all(p.requires_grad for p in policy.dit.single_blocks[1].parameters())
    assert policy.dit.emb_in["action"].weight.requires_grad
    assert policy.dit.emb_in["action_cond"].weight.requires_grad
    assert any(p.requires_grad for p in policy.dit.final_layer["action"].parameters())

    # Simulate head calibration (step 0..200) -> joint training unfreeze (step 201)
    policy.set_backbone_frozen(True)
    assert not any(p.requires_grad for p in policy.dit.single_blocks[1].parameters())
    assert not any(p.requires_grad for p in policy.dit.final_layer["action_cond"].parameters())
    policy.set_backbone_frozen(False)
    assert {id(p) for p in policy.parameters() if p.requires_grad} == optim_param_ids

    # Track checkpointed blocks during forward + backward
    checkpointed_blocks: list[type] = []
    real_checkpoint = transformer_mod.checkpoint

    def spy_checkpoint(block, *args, **kwargs):
        checkpointed_blocks.append(block)
        return real_checkpoint(block, *args, **kwargs)

    monkeypatch.setattr(transformer_mod, "checkpoint", spy_checkpoint)
    policy.train()
    used_t = cfg.n_obs_steps + cfg.chunk_size
    batch = {
        CAMERA: torch.rand(2, used_t, 3, 64, 64),
        "observation.images.wrist": torch.rand(2, used_t, 3, 64, 64),
        OBS_STATE: torch.randn(2, cfg.n_obs_steps, 21),
        ACTION: torch.randn(2, cfg.chunk_size, 7),
        "task": ["The task is to tidy. The current step is pick. No mistakes are made. The speed is fast."] * 2,
    }
    loss, _ = policy(batch)
    loss.backward()
    assert torch.isfinite(loss)
    # Frozen text/video stems have zero requires_grad inputs or params -> never checkpointed
    assert policy.dit.txt_mode_blocks[0] not in checkpointed_blocks
    assert policy.dit.content_mode_blocks["video"][0] not in checkpointed_blocks
    assert policy.dit.content_mode_blocks["video_cond"][0] not in checkpointed_blocks
    # Active joint blocks ARE checkpointed
    assert policy.dit.single_blocks[1] in checkpointed_blocks
    # Permanently frozen parameters accumulate zero .grad tensors
    for name in policy._permanently_frozen_dit_params:
        param = dict(policy.dit.named_parameters())[name]
        assert param.grad is None, f"permanently frozen param {name} leaked a grad tensor"

    # freeze_video_emb=True with freeze_video_stem=False freezes emb_in.video* while training 5-block video stems
    cfg_vid_blocks = runtime_config(
        **{
            **{k: getattr(cfg, k) for k in ("action_representation", "canvas_hw", "chunk_size", "n_action_steps", "future_video_stride", "text_fixed_length", "gradient_checkpointing", "freeze_text_stem", "freeze_conditioning_heads", "freeze_single_blocks", "normalization_stats", "dit_config", "input_features")},
            "freeze_video_emb": True,
            "freeze_video_stem": False,
        }
    )
    policy_vb = Flux3Policy(cfg_vid_blocks)
    trainer.freeze_model(policy_vb, SimpleNamespace(policy=cfg_vid_blocks))
    assert not policy_vb.dit.emb_in["video"].weight.requires_grad
    assert not policy_vb.dit.emb_in["video_cond"].weight.requires_grad
    assert all(p.requires_grad for p in policy_vb.dit.content_mode_blocks["video"].parameters())
    assert all(p.requires_grad for p in policy_vb.dit.content_mode_blocks["video_cond"].parameters())
    assert all(p.requires_grad for p in policy_vb.dit.early_stream_modulations["video"].parameters())
    assert all(p.requires_grad for p in policy_vb.dit.early_stream_modulations["video_cond"].parameters())

    checkpointed_blocks.clear()
    policy_vb.train()
    loss_vb, _ = policy_vb(batch)
    loss_vb.backward()
    assert torch.isfinite(loss_vb)
    assert policy_vb.dit.emb_in["video"].weight.grad is None
    assert policy_vb.dit.emb_in["video_cond"].weight.grad is None
    assert policy_vb.dit.content_mode_blocks["video"][0] in checkpointed_blocks
    assert policy_vb.dit.content_mode_blocks["video_cond"][0] in checkpointed_blocks
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy_vb.dit.content_mode_blocks["video"].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy_vb.dit.content_mode_blocks["video_cond"].parameters())


def test_warm_and_offload_text_encoder_pins_encoder_to_cpu_and_caches_captions(monkeypatch):
    from torch import nn
    from lerobot.policies.flux3 import Flux3Policy
    from tests.policies.flux3.helpers import FakeVideoVAE, MockTextEncoder

    class StatefulMockTextEncoder(MockTextEncoder):
        def __init__(self, context_in_dim: int):
            super().__init__(context_in_dim)
            self.dummy = nn.Parameter(torch.ones(1), requires_grad=False)
            self.calls = 0

        @torch.inference_mode()
        def forward_bucketed(self, text: str, *, fixed_length: int | None = None) -> torch.Tensor:
            self.calls += 1
            return super().forward_bucketed(text, fixed_length=fixed_length)

    class HistoryFakeVAE(FakeVideoVAE):
        def encode_task(self, video):
            return super().encode(video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)])

    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, cfg: HistoryFakeVAE())
    monkeypatch.setattr(
        Flux3Policy,
        "_build_text_encoder",
        lambda self, cfg: StatefulMockTextEncoder(self.dit_params.context_in_dim),
    )

    stats = {
        "state": {"q01": [-1.0] * 21, "q99": [1.0] * 21},
        "action": {"q01": [[-1.0] * 7 for _ in range(18)], "q99": [[1.0] * 7 for _ in range(18)]},
    }
    base_feats = runtime_config().input_features
    cfg = runtime_config(
        action_representation="anchor",
        canvas_hw=(64, 128),
        chunk_size=18,
        n_action_steps=18,
        text_fixed_length=16,
        offload_text_encoder=True,
        task="tidy up the table",
        eval_subtasks=["approach nut"],
        eval_home_subtask="return home",
        normalization_stats=stats,
        dit_config={
            "hidden_size": 64,
            "num_heads": 2,
            "axes_dim": [8, 8, 8, 8],
            "depth": 1,
            "depth_single_blocks": 1,
            "depth_late_blocks": 0,
        },
        input_features={
            CAMERA: base_feats[CAMERA].__class__(type=base_feats[CAMERA].type, shape=(3, 64, 64)),
            "observation.images.wrist": base_feats[CAMERA].__class__(
                type=base_feats[CAMERA].type, shape=(3, 64, 64)
            ),
            OBS_STATE: base_feats[OBS_STATE],
        },
    )
    policy = Flux3Policy(cfg)
    fake_dataset = SimpleNamespace(
        meta=SimpleNamespace(
            tasks=pd.DataFrame({"task_index": [0]}, index=["tidy up the table"]),
            subtasks=pd.DataFrame({"subtask_index": [0, 1]}, index=["approach nut", "grasp nut"]),
        )
    )
    trainer = Flux3Trainer()
    trainer._warm_and_offload_text_encoder(policy, fake_dataset, "cpu", SimpleNamespace(policy=cfg))

    assert policy.frozen.text_encoder_offloaded
    assert policy.frozen.text_encoder.dummy.device.type == "cpu"
    calls_after_warm = policy.frozen.text_encoder.calls
    # 1 task * 3 subtasks (approach nut, grasp nut, return home) * 2 mistake * 3 speeds + 1 ("") = 19
    assert calls_after_warm == 19

    # Subsequent lookups hit _ctx_cache without invoking text_encoder
    sample_cap = render_caption("tidy up the table", "grasp nut", False, "fast")
    policy._context(sample_cap, torch.device("cpu"))
    assert policy.frozen.text_encoder.calls == calls_after_warm

    # Dtype/device _apply on policy leaves offloaded text_encoder untouched
    policy.to(dtype=torch.float32)
    assert policy.frozen.text_encoder.dummy.dtype == torch.float32


def test_per_stream_sampler_shift_action_and_post_bw_anchor_encoding():
    """cosmos_unipc_order2 and euler pass separate video vs action timesteps and preserve exact_x0 RTC."""
    from lerobot.configs.types import RTCAttentionSchedule
    from lerobot.policies.flux3.f3 import sampling
    from lerobot.policies.flux3.processor_flux3 import make_flux3_pre_post_processors
    from lerobot.policies.rtc.action_queue import ActionQueue
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.rl.rtc_actor_runtime import encode_processed_anchor_leftover

    seen_ticks: list[tuple[float, float]] = []
    samples = {"x_video": torch.ones(1, 8, 4), "x_action": torch.ones(1, 12, 7)}

    def linear_field(cur, ticks):
        assert isinstance(ticks, dict)
        tv = float(ticks["x_video"]) / 1000.0 if isinstance(ticks["x_video"], torch.Tensor) else float(ticks["x_video"])
        ta = float(ticks["x_action"]) / 1000.0 if isinstance(ticks["x_action"], torch.Tensor) else float(ticks["x_action"])
        seen_ticks.append((round(tv, 3), round(ta, 3)))
        # Target x0 = 0.25 for video, -0.5 for action -> velocity = (x_t - x0) / t
        return {
            "x_video": (cur["x_video"] - 0.25) / max(tv, 1e-4),
            "x_action": (cur["x_action"] - (-0.5)) / max(ta, 1e-4),
        }

    out_unipc = sampling.cosmos_unipc_order2(
        samples, linear_field, n_steps=4, shift={"x_video": 5.0, "x_action": 2.0}
    )
    assert seen_ticks == [(0.999, 0.999), (0.937, 0.856), (0.833, 0.666), (0.624, 0.399)]
    # Integer tick quantization (tick = int(sigma * 1000)) introduces ~5e-4 difference vs float sigma
    assert torch.allclose(out_unipc["x_video"], torch.full_like(samples["x_video"], 0.25), atol=2e-3)
    assert torch.allclose(out_unipc["x_action"], torch.full_like(samples["x_action"], -0.5), atol=2e-3)

    seen_ticks.clear()
    out_euler = sampling.euler(samples, linear_field, n_steps=4, alpha={"x_video": 5.0, "x_action": 2.0})
    assert len(seen_ticks) == 4 and seen_ticks[-1][0] > seen_ticks[-1][1]
    assert torch.allclose(out_euler["x_action"], torch.full_like(samples["x_action"], -0.5), atol=1e-4)

    # Verify post-Butterworth direct anchor encoding + atomic ActionQueue.snapshot()
    chunk_size = 18
    q01 = [[-(k + 1) * 2.0] * 6 + [-100.0] for k in range(chunk_size)]
    q99 = [[+(k + 1) * 2.0] * 6 + [0.0] for k in range(chunk_size)]
    cfg = runtime_config(
        action_representation="anchor",
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        delta_absolute_dims=[-1],
        sampler_shift=5.0,
        sampler_shift_action=2.0,
        normalization_stats={"state": {"q01": [-10.0] * 21, "q99": [10.0] * 21}, "action": {"q01": q01, "q99": q99}},
        rtc_config=RTCConfig(
            enabled=True,
            prefix_attention_schedule=RTCAttentionSchedule.COSINE,
            guidance_mode="exact_x0",
            execution_horizon=4,
            blend_horizon=6,
            replan_steps=8,
        ),
    )
    pre, _ = make_flux3_pre_post_processors(cfg)
    normalizer = next(s for s in reversed(pre.steps) if callable(getattr(s, "_normalize_action", None)))

    q = ActionQueue(cfg.rtc_config)
    orig = torch.zeros(chunk_size, 7)
    proc = torch.stack([torch.tensor([10.0 + k] * 6 + [-40.0]) for k in range(chunk_size)], dim=0)
    anc_old = torch.tensor([10.0] * 6 + [-20.0])
    q.merge(orig, proc, real_delay=3, anchor_state=anc_old)
    _ = q.get()
    _ = q.get()
    idx, orig_lo, proc_lo, anc_snap = q.snapshot()
    assert idx == 2 and orig_lo.shape == (13, 7) and proc_lo.shape == (13, 7)
    assert torch.equal(anc_snap, anc_old)

    anc_now = torch.tensor([12.0] * 6 + [-30.0])
    encoded = encode_processed_anchor_leftover(proc_lo, anc_now, chunk_size, normalizer)
    assert encoded.shape == (13, 7)
    # Unnormalizing encoded at indices [0:13] + anc_now on [:6] must recover proc_lo bit-for-bit!
    padded = torch.zeros(chunk_size, 7)
    padded[:13] = encoded
    unnorm = normalizer._normalize_action(padded[None], inverse=True)[0][:13]
    reconstructed = unnorm.clone()
    reconstructed[:, :6] += anc_now[None, :6]
    assert torch.allclose(reconstructed, proc_lo, atol=1e-5)


def test_uint8_image_storage_handles_resize_ulp_overshoot():
    """Saturated [0, 1] float32 images that overshoot 1.0 under F_vision.resize must still scale by 255."""
    import torchvision.transforms.functional as F_vision

    from lerobot.rl.buffer import ReplayBuffer

    # Construct a [3, 480, 640] image in [0, 1] with white regions whose bilinear 448x448 resize exceeds 1.0
    torch.manual_seed(0)
    img = torch.rand(3, 480, 640, dtype=torch.float32) * 0.6 + 0.2
    img[:, 100:300, 150:450] = 1.0
    assert float(img.max().item()) == 1.0
    resized = F_vision.resize(img, (448, 448))
    assert float(resized.max().item()) > 1.0  # reproduces the 1.00000012..1.00000024 ULP overshoot

    buf = ReplayBuffer(
        capacity=2,
        device="cpu",
        state_keys=["observation.images.top"],
        storage_device="cpu",
        image_storage_dtype="uint8",
        image_storage_size=(448, 448),
    )
    stored = buf._prepare_image_for_storage(img)
    assert stored.dtype == torch.uint8
    assert stored.shape == (3, 448, 448)
    assert int(stored[:, 120:240, 130:290].min().item()) == 255
    assert float(stored.float().mean().item()) > 100.0

    # Byte-scale [0, 255] float inputs from online actor paths must NOT be multiplied twice
    byte_float = img * 200.0
    stored_byte = buf._prepare_image_for_storage(byte_float)
    assert stored_byte.dtype == torch.uint8
    assert int(stored_byte.max().item()) == 200


def test_14d_pos_torque_motion_captions_and_rope_depth_val_loss_with_swap(tmp_path, monkeypatch):
    """End-to-end check of the velocity-free 14D [pos, torque] + motion caption + rope_stem wrist depth pipeline."""
    import json

    import cv2
    import datasets

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.flux3 import Flux3Policy, make_flux3_pre_post_processors
    from lerobot.rl.flux3.inference import state_window
    from lerobot.rl.flux3.rl_flux3 import MOTION_TO_INDEX
    from lerobot.rl.flux3.rl_flux3_trainer import MOTION
    from lerobot.rl.flux3.val_loss import ValLoss
    from tests.policies.flux3.helpers import FakeVideoVAE, MockTextEncoder

    class HistoryFakeVAE(FakeVideoVAE):
        def encode_task(self, video):
            return super().encode(video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)])

    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, cfg: HistoryFakeVAE())
    monkeypatch.setattr(
        Flux3Policy,
        "_build_text_encoder",
        lambda self, cfg: MockTextEncoder(self.dit_params.context_in_dim),
    )

    # 1. Training & runtime 14D [pos, torque] state windows match bit-for-bit across [-60, -30, -15, 0].
    rng = np.random.default_rng(11)
    n = 96
    table = pd.DataFrame(
        {
            "index": range(n),
            "episode_index": [0] * n,
            "frame_index": range(n),
            "timestamp": np.arange(n, dtype=np.float32) / 30.0,
            "task_index": [0] * n,
            ACTION: list(rng.normal(size=(n, 7)).astype(np.float32)),
            OBS_STATE: list(rng.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_EFFORT: list(rng.normal(size=(n, 7)).astype(np.float32)),
        }
    )
    st14 = windows.states(table, include_velocity=False)
    assert st14.shape == (n, 14)
    offsets = [-60, -30, -15, 0]
    trained14 = windows.windows(st14, table, offsets)
    effort = np.stack(table[windows.OBS_EFFORT])
    for now in (0, 12, 45, 95):
        kept = slice(max(0, now + 1 - 65), now + 1)
        rt14 = state_window(trained14[now, :, :7], [], effort[kept].tolist(), offsets, include_velocity=False)
        assert np.allclose(rt14, trained14[now], atol=1e-6)

    # 2. Synthetic validation root WITHOUT observation.velocity, WITH motion_level.parquet and wrist.depth PNGs.
    data_dir = tmp_path / "data" / "chunk-000"
    meta_dir = tmp_path / "meta"
    ep_depth_dir = tmp_path / "depth" / "wrist.depth" / "episode-000000"
    data_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    ep_depth_dir.mkdir(parents=True)
    table.to_parquet(data_dir / "file-000.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [6], "mistake": [False]}).to_parquet(meta_dir / "mistakes.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [n], "level": ["normal"]}).to_parquet(meta_dir / "speed_level.parquet")
    pd.DataFrame(
        {"from_index": [0, 48], "to_index": [48, n], "motion": ["forward + down", "down"]}
    ).to_parquet(meta_dir / "motion_level.parquet")
    (meta_dir / "subtask_windows.json").write_text(
        json.dumps({"episodes": {"0": [{"from_index": 0, "to_index": n, "subtask": "push in white 2x6"}]}})
    )
    for f_idx in range(0, n, 3):
        cv2.imwrite(str(ep_depth_dir / f"frame-{f_idx:06d}.png"), np.full((64, 64), 800 + 5 * f_idx, dtype=np.uint16))

    mot_arr = windows.motion_levels(tmp_path, n)
    assert int(mot_arr[0]) == MOTION_TO_INDEX["forward + down"]
    assert int(mot_arr[60]) == MOTION_TO_INDEX["down"]

    norm_stats = windows.normalization_stats(
        [tmp_path], [-1], action_representation="anchor", chunk_size=18, include_velocity=False
    )
    assert len(norm_stats["state"]["q01"]) == 14

    class FakeValDataset14:
        root = tmp_path
        hf_dataset = datasets.Dataset.from_pandas(table[["index", "episode_index", "frame_index", "task_index"]])
        meta = SimpleNamespace(
            video_keys=[],
            tasks=pd.DataFrame({"task_index": [0]}, index=["build on the green board"]),
            subtasks=pd.DataFrame({"subtask_index": [0]}, index=["push in white 2x6"]),
        )

        def __len__(self):
            return n

        def __getitem__(self, idx):
            gen = torch.Generator().manual_seed(2000 + int(idx))
            return {
                CAMERA: torch.rand(3, 64, 64, generator=gen),
                "observation.images.wrist": torch.rand(3, 64, 64, generator=gen),
            }

    policy_cfg = runtime_config(
        n_obs_steps=4,
        obs_offsets_frames=[-60, -30, -15, 0],
        history_snapshots=3,
        obs_stride=30,
        camera_snapshot_offsets_frames={
            CAMERA: [-60, -30, 0],
            "observation.images.wrist": [-60, -30, 0],
        },
        split_state_tokens=True,
        use_wrist_depth=True,
        wrist_depth_mode="rope_stem",
        wrist_depth_offsets_frames=[-60, -30, 0],
        caption_include_quality=False,
        caption_include_speed=True,
        caption_include_motion=True,
        eval_speed="normal",
        eval_motion="down",
        action_representation="anchor",
        canvas_hw=(64, 128),
        image_storage_size=(64, 64),
        chunk_size=18,
        n_action_steps=18,
        future_video_stride=2,
        text_fixed_length=16,
        normalization_stats=norm_stats,
        dit_config={
            "hidden_size": 64,
            "num_heads": 2,
            "axes_dim": [8, 8, 8, 8],
            "depth": 1,
            "depth_single_blocks": 1,
            "depth_late_blocks": 0,
        },
        input_features={
            CAMERA: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        },
    )
    policy = Flux3Policy(policy_cfg)
    pre, _ = make_flux3_pre_post_processors(policy_cfg)
    cfg = SimpleNamespace(
        policy=policy_cfg,
        batch_size=2,
        seed=42,
        probe_parameters=SimpleNamespace(
            random_seed=42,
            enable_input_swap=True,
            input_swap_pairs="image=10:70,state=10:70,torque=10:70,depth=10:70",
            input_swap_factors="state,image,depth,torque",
            input_swap_steps=2,
        ),
        dataset=SimpleNamespace(video_backend="pyav"),
    )
    val_loss = ValLoss(FakeValDataset14(), policy, pre, cfg, "cpu", n_frames=4, batch_size=2)
    metrics = val_loss(policy)
    assert {"val_loss_actor", "val_action_mse", "val_video_mse"} <= set(metrics)
    for factor in ("image", "depth", "state", "torque"):
        assert f"val_swap_{factor}" in metrics
        assert np.isfinite(metrics[f"val_swap_{factor}"])
    assert "val_swap_velocity" not in metrics
    assert any("The motion is forward + down." in cap or "The motion is down." in cap for cap in val_loss._contexts)

    # 3. build_training_batch + build_inference_batch emit motion clauses and stack 3-frame wrist depth.
    from lerobot.rl.flux3.rl_flux3_trainer import WRIST_DEPTH_ROW

    trainer = Flux3Trainer()
    fake_mmap = np.stack(
        [np.full((64, 64), 700, dtype=np.uint16), np.full((64, 64), 850, dtype=np.uint16), np.full((64, 64), 1000, dtype=np.uint16)],
        axis=0,
    )
    trainer._depth_mmaps = [(0, 3, fake_mmap)]
    trainer._depth_orig_hw = (64, 64)
    raw_train = {
        "complementary_info": {
            "task_index": torch.tensor([0]),
            "subtask_index": torch.tensor([0]),
            MISTAKE: torch.tensor([False]),
            SPEED: torch.tensor([1]),
            MOTION: torch.tensor([MOTION_TO_INDEX["forward + down"]]),
            STATE_WINDOW: torch.zeros(1, 4, 14),
            COMMAND_WINDOW: torch.zeros(1, 4 + 18, 7),
            WRIST_DEPTH_ROW: torch.tensor([[0, 1, 2]]),
            f"future.{CAMERA}": torch.zeros(1, 9, 3, 64, 64, dtype=torch.uint8),
            "future.observation.images.wrist": torch.zeros(1, 9, 3, 64, 64, dtype=torch.uint8),
            "future_visual_valid": torch.tensor([True]),
        }
    }
    obs_train = {
        f"history.{CAMERA}": torch.zeros(1, 2, 3, 64, 64, dtype=torch.uint8),
        CAMERA: torch.zeros(1, 3, 64, 64, dtype=torch.uint8),
        "history.observation.images.wrist": torch.zeros(1, 2, 3, 64, 64, dtype=torch.uint8),
        "observation.images.wrist": torch.zeros(1, 3, 64, 64, dtype=torch.uint8),
    }
    train_batch = trainer.build_training_batch(raw_train, obs_train, None, None, lambda b: b, FakeValDataset14(), cfg)
    assert train_batch["task"] == [
        "The task is to build on the green board. The current step is push in white 2x6. "
        "No mistakes are made. The speed is neutral. The motion is forward + down."
    ]
    assert [int(train_batch["observation.wrist_depth_frames"][0, i, 0, 0]) for i in range(3)] == [700, 850, 1000]

    obs_inf = {
        f"history.{CAMERA}": torch.zeros(1, 2, 3, 64, 64),
        CAMERA: torch.zeros(1, 3, 64, 64),
        "history.observation.images.wrist": torch.zeros(1, 2, 3, 64, 64),
        "observation.images.wrist": torch.zeros(1, 3, 64, 64),
        f"history.{OBS_STATE}": torch.zeros(1, 3, 7),
        OBS_STATE: torch.zeros(1, 7),
        "history.depth.wrist.depth": torch.tensor([[[[800.0]], [[950.0]]]]).expand(1, 2, 64, 64),
        "observation.depth.wrist": torch.full((1, 64, 64), 1100.0),
    }
    inf_batch = trainer.build_inference_batch(
        obs_inf,
        "build on the green board",
        cfg,
        preprocessor=lambda b: b,
        subtask="push in white 2x6",
        subtask_metadata={"motion": "left + up"},
        torques=[[0.25] * 7],
        last_action=None,
    )
    assert inf_batch["task"] == [
        "The task is to build on the green board. The current step is push in white 2x6. "
        "No mistakes are made. The speed is neutral. The motion is left + up."
    ]
    assert inf_batch[OBS_STATE].shape == (1, 4, 14)
    assert inf_batch["observation.depth.wrist"].shape == (1, 3, 64, 64)
    assert [int(inf_batch["observation.depth.wrist"][0, i, 0, 0]) for i in range(3)] == [800, 950, 1100]


def test_prepare_buffer_resolves_remapped_multi_source_subtasks(tmp_path):
    """Secondary offline buffers remap subtask/task indices into sources[0]; prepare_buffer must resolve against that vocabulary."""
    import json

    import pyarrow as pa

    from lerobot.rl.buffer import ReplayBuffer
    from lerobot.rl.offline_dataset_utils import materialize_dataset_labels

    def make_root(name: str, subtasks: list[str], window_subtasks: tuple[str, str]):
        root = tmp_path / name
        (root / "data" / "chunk-000").mkdir(parents=True)
        (root / "meta").mkdir(parents=True)
        n = 6
        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {
                "index": range(n),
                "episode_index": [0] * n,
                "frame_index": range(n),
                "timestamp": np.arange(n, dtype=np.float32) / 30.0,
                "task_index": [0] * n,
                ACTION: list(rng.normal(size=(n, 7)).astype(np.float32)),
                OBS_STATE: list(rng.normal(size=(n, 7)).astype(np.float32)),
                windows.OBS_EFFORT: list(rng.normal(size=(n, 7)).astype(np.float32)),
            }
        )
        df.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
        pd.DataFrame({"from_index": [], "to_index": [], "mistake": []}).to_parquet(root / "meta" / "mistakes.parquet")
        pd.DataFrame({"from_index": [0], "to_index": [n], "level": ["fast"]}).to_parquet(
            root / "meta" / "speed_level.parquet"
        )
        (root / "meta" / "subtask_windows.json").write_text(
            json.dumps(
                {
                    "episodes": {
                        "0": [
                            {"from_index": 0, "to_index": 3, "subtask": window_subtasks[0]},
                            {"from_index": 3, "to_index": n, "subtask": window_subtasks[1]},
                        ]
                    }
                }
            )
        )
        arrow_table = pa.Table.from_pandas(df[["index", "episode_index", "task_index"]], preserve_index=False)
        ds = SimpleNamespace(
            root=root,
            fps=30,
            hf_dataset=SimpleNamespace(column_names=arrow_table.column_names, data=arrow_table),
            meta=SimpleNamespace(
                robot_type="rebot_b601_follower",
                tasks=pd.DataFrame({"task_index": [0]}, index=pd.Index(["build on the green board"], name="task")),
                subtasks=pd.DataFrame(
                    {"subtask_index": list(range(len(subtasks)))},
                    index=pd.Index(subtasks, name="subtask"),
                ),
            ),
        )
        buf = ReplayBuffer(
            capacity=n,
            device="cpu",
            state_keys=[CAMERA, "observation.images.wrist"],
            storage_device="cpu",
            image_storage_dtype="uint8",
            image_storage_size=(64, 64),
        )
        buf.size = buf.position = n
        buf.states = {
            CAMERA: torch.zeros(n, 3, 4, 4, dtype=torch.uint8),
            "observation.images.wrist": torch.zeros(n, 3, 4, 4, dtype=torch.uint8),
        }
        buf.next_states = buf.states
        buf.dones = torch.zeros(n, dtype=torch.bool)
        buf.truncateds = torch.zeros(n, dtype=torch.bool)
        buf.complementary_info = {}
        buf.complementary_info_keys = []
        buf.dataset = ds
        return ds, buf

    # Primary has 3 subtasks (indices 0, 1, 2). Secondary has 2 subtasks (local indices 0, 1):
    # - local 0 ("return home") remaps to master index 2 (collides with local range if local table were used, or OOB if len==2!)
    # - local 1 ("push in brown 2x2") is new -> remaps to master index 3 (out of bounds for secondary's 2-entry local table).
    main_ds, main_buf = make_root(
        "lego1",
        ["approach white 2x2", "grasp white 2x2", "return home"],
        ("approach white 2x2", "return home"),
    )
    peer_ds, peer_buf = make_root(
        "lego2",
        ["return home", "push in brown 2x2"],
        ("return home", "push in brown 2x2"),
    )

    materialize_dataset_labels(main_buf, main_ds, main_ds, source_index=0)
    materialize_dataset_labels(peer_buf, peer_ds, main_ds, source_index=1)

    cfg = SimpleNamespace(
        policy=runtime_config(
            split_state_tokens=True,
            use_wrist_depth=False,
            caption_include_quality=False,
            caption_include_speed=True,
            caption_include_motion=False,
            input_features={
                CAMERA: runtime_config().input_features[CAMERA],
                "observation.images.wrist": runtime_config().input_features["observation.images.wrist"],
                OBS_STATE: runtime_config().input_features[OBS_STATE].__class__(
                    type=runtime_config().input_features[OBS_STATE].type, shape=(14,)
                ),
            },
        )
    )

    trainer = Flux3Trainer()
    trainer.sync_subtask_vocabulary(None, main_ds)
    trainer.prepare_buffer(main_buf, cfg)
    trainer.prepare_buffer(peer_buf, cfg)

    expected = {
        render_caption("build on the green board", sub, False, "fast")
        for sub in ("approach white 2x2", "return home", "push in brown 2x2")
    }
    assert trainer._observed_captions == expected


def test_runtime_policy_deduplicates_vae_and_chunks_large_stacked_batches(monkeypatch):
    from lerobot.policies.flux3 import Flux3Policy
    from lerobot.policies.flux3.wrist_depth import wrist_depth_observation_key
    from lerobot.rl.flux3.inference import COMMAND_HISTORY, Flux3RuntimePolicy
    from tests.policies.flux3.helpers import FakeVideoVAE, MockTextEncoder

    vae_calls: list[int] = []

    class CountingHistoryVAE(FakeVideoVAE):
        def encode_task(self, video):
            vae_calls.append(int(video.shape[0]))
            return super().encode(video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)])

    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, cfg: CountingHistoryVAE())
    monkeypatch.setattr(
        Flux3Policy,
        "_build_text_encoder",
        lambda self, cfg: MockTextEncoder(self.dit_params.context_in_dim),
    )

    stats = {
        "state": {"q01": [-1.0] * 14, "q99": [1.0] * 14},
        "action": {"q01": [[-1.0] * 7 for _ in range(18)], "q99": [[1.0] * 7 for _ in range(18)]},
    }
    cfg = runtime_config(
        action_representation="anchor",
        split_state_tokens=True,
        n_obs_steps=4,
        obs_offsets_frames=[-60, -30, -15, 0],
        camera_snapshot_offsets_frames={CAMERA: [-60, -30, 0]},
        camera_layout="single",
        camera_keys=[CAMERA],
        use_wrist_depth=True,
        wrist_depth_mode="rope_stem",
        wrist_depth_camera=CAMERA,
        wrist_depth_offsets_frames=[-60, -30, 0],
        canvas_hw=(64, 64),
        chunk_size=18,
        n_action_steps=18,
        future_video_stride=1,
        text_fixed_length=16,
        num_inference_steps=2,
        normalization_stats=stats,
        input_features={
            CAMERA: runtime_config().input_features[CAMERA],
            OBS_STATE: runtime_config().input_features[OBS_STATE].__class__(
                type=runtime_config().input_features[OBS_STATE].type, shape=(14,)
            ),
        },
        dit_config={
            "hidden_size": 64,
            "num_heads": 2,
            "axes_dim": [8, 8, 8, 8],
            "depth": 1,
            "depth_single_blocks": 1,
            "depth_late_blocks": 0,
        },
    )
    policy = Flux3RuntimePolicy(cfg).eval()
    b = 40  # > max_dit_batch (32), with only 2 unique camera/depth windows (as in 64-cell input_swap)
    cam_a = torch.zeros(1, 3, 3, 64, 64)
    cam_d = torch.ones(1, 3, 3, 64, 64) * 0.5
    dep_a = torch.full((1, 3, 32, 32), 100.0)
    dep_d = torch.full((1, 3, 32, 32), 150.0)
    d_key = wrist_depth_observation_key(cfg)
    cams = torch.cat([cam_a if i % 2 == 0 else cam_d for i in range(b)], dim=0)
    deps = torch.cat([dep_a if i % 3 == 0 else dep_d for i in range(b)], dim=0)
    states = torch.linspace(-0.5, 0.5, b * 4 * 14).reshape(b, 4, 14)
    past = torch.zeros(b, 4, 7)
    tasks = [f"caption_{i % 4}" for i in range(b)]
    n_pred = policy.packer.predicted_latent_frames(cfg)
    g = torch.Generator().manual_seed(7)
    vid_noise = torch.randn(1, 96, n_pred, *cfg.future_latent_hw, generator=g).expand(b, -1, -1, -1, -1).contiguous()
    act_noise = torch.randn(1, cfg.action_dim, cfg.chunk_size, generator=g).expand(b, -1, -1).contiguous()

    stacked_out = policy.predict_action_chunk(
        {"task": tasks, CAMERA: cams, d_key: deps, OBS_STATE: states, COMMAND_HISTORY: past},
        noise=act_noise,
        video_noise=vid_noise,
    )
    assert sum(vae_calls) == 6, f"Expected Video VAE to encode 2 unique videos x 3 snapshots = 6 frames instead of {b * 3}, got {vae_calls}"
    assert stacked_out.shape == (b, 18, 7)

    # Compare rows in both microbatches (row 0 and row 35) against single-row inference at the same noise.
    for idx in (0, 1, 35):
        single_out = policy.predict_action_chunk(
            {
                "task": [tasks[idx]],
                CAMERA: cams[idx : idx + 1],
                d_key: deps[idx : idx + 1],
                OBS_STATE: states[idx : idx + 1],
                COMMAND_HISTORY: past[idx : idx + 1],
            },
            noise=act_noise[idx : idx + 1],
            video_noise=vid_noise[idx : idx + 1],
        )
        assert torch.allclose(stacked_out[idx], single_out[0], atol=1e-4, rtol=1e-4)


def test_prestemmed_text_cache_offload_probe_hooks_and_checkpoint_roundtrip(tmp_path, monkeypatch):
    from lerobot.policies.flux3 import Flux3Policy
    from lerobot.policies.flux3.f3 import packing
    from tests.policies.flux3.helpers import FakeVideoVAE, MockTextEncoder

    class HistoryFakeVAE(FakeVideoVAE):
        def encode_task(self, video):
            return super().encode(video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)])

    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, cfg: HistoryFakeVAE())
    monkeypatch.setattr(
        Flux3Policy,
        "_build_text_encoder",
        lambda self, cfg: MockTextEncoder(self.dit_params.context_in_dim),
    )

    # Verify batched materialize_videos is bit-exact against per-sample materialize_video.
    cams_u8 = [torch.randint(0, 256, (3, 4, 3, 64, 64), dtype=torch.uint8) for _ in range(2)]
    stacked_u8 = torch.stack(cams_u8, dim=1)
    ref_canvas = torch.stack(
        [packing.materialize_video(stacked_u8[i], None, "cpu", layout="side_by_side", canvas_hw=(64, 128)) for i in range(3)]
    )
    batched_canvas = packing.materialize_videos(cams_u8, None, "cpu", layout="side_by_side", canvas_hw=(64, 128))
    assert torch.equal(ref_canvas, batched_canvas)

    stats = {
        "state": {"q01": [-1.0] * 21, "q99": [1.0] * 21},
        "action": {"q01": [[-1.0] * 7 for _ in range(18)], "q99": [[1.0] * 7 for _ in range(18)]},
    }
    base_feats = runtime_config().input_features
    cfg = runtime_config(
        dtype=torch.float32,
        action_representation="anchor",
        canvas_hw=(64, 128),
        chunk_size=18,
        n_action_steps=18,
        future_video_stride=1,
        text_fixed_length=16,
        caption_dropout=0.0,
        conditioning_noise_max=0.0,
        freeze_text_stem=True,
        freeze_conditioning_heads=True,
        offload_text_encoder=True,
        task="build on the green board",
        eval_subtasks=["push in brown 2x4"],
        eval_home_subtask="return home",
        normalization_stats=stats,
        dit_config={
            "context_in_dim": 128,
            "hidden_size": 64,
            "num_heads": 2,
            "axes_dim": [8, 8, 8, 8],
            "depth": 2,
            "depth_single_blocks": 2,
            "depth_late_blocks": 0,
        },
        input_features={
            CAMERA: base_feats[CAMERA].__class__(type=base_feats[CAMERA].type, shape=(3, 64, 64)),
            "observation.images.wrist": base_feats[CAMERA].__class__(
                type=base_feats[CAMERA].type, shape=(3, 64, 64)
            ),
            OBS_STATE: base_feats[OBS_STATE],
        },
    )
    policy = Flux3Policy(cfg)
    with torch.no_grad():
        for p in policy.dit.final_layer[policy.modality].parameters():
            p.uniform_(-0.05, 0.05)
    trainer = Flux3Trainer()
    trainer.freeze_model(policy, SimpleNamespace(policy=cfg))

    used_t = cfg.n_obs_steps + cfg.chunk_size
    cap_a = "The task is to build on the green board. The current step is push in brown 2x4. No mistakes are made. The speed is fast."
    cap_b = "The task is to build on the green board. The current step is return home. No mistakes are made. The speed is fast."
    base_batch = {
        CAMERA: torch.rand(2, used_t, 3, 64, 64),
        "observation.images.wrist": torch.rand(2, used_t, 3, 64, 64),
        OBS_STATE: torch.randn(2, cfg.n_obs_steps, 21),
        ACTION: torch.randn(2, cfg.chunk_size, 7),
        "task": [cap_a, cap_b],
    }

    # 1. Baseline pass before pre-stemming (raw 128-wide contexts).
    policy.train()
    torch.manual_seed(1234)
    loss_raw, _ = policy({k: v.clone() if isinstance(v, torch.Tensor) else list(v) for k, v in base_batch.items()})
    loss_raw.backward()
    grads_raw = {n: p.grad.detach().clone() for n, p in policy.dit.named_parameters() if p.requires_grad and p.grad is not None}

    # 2. Warm & offload 64-wide pre-stemmed text cache and run with release_cameras=True.
    fake_dataset = SimpleNamespace(
        meta=SimpleNamespace(
            tasks=pd.DataFrame({"task_index": [0]}, index=["build on the green board"]),
            subtasks=pd.DataFrame({"subtask_index": [0, 1]}, index=["push in brown 2x4", "return home"]),
        )
    )
    trainer.warm_training_policy(policy, fake_dataset, "cpu", SimpleNamespace(policy=cfg), offload_now=True)
    assert policy._prestem_ctx_cache and policy._text_stem_offloaded
    assert policy._ctx_cache[cap_a][0].shape == (1, 16, 64)

    policy.zero_grad()
    mut_batch = {k: v.clone() if isinstance(v, torch.Tensor) else list(v) for k, v in base_batch.items()}
    torch.manual_seed(1234)
    loss_stem, _ = policy(mut_batch, release_cameras=True)
    assert CAMERA not in mut_batch and "observation.images.wrist" not in mut_batch
    loss_stem.backward()

    assert torch.allclose(loss_raw, loss_stem, atol=1e-5, rtol=1e-5)
    for n, g_ref in grads_raw.items():
        g_new = dict(policy.dit.named_parameters())[n].grad
        assert g_new is not None and torch.allclose(g_ref, g_new, atol=1e-5, rtol=1e-4), f"grad mismatch on {n}"

    # 3. Probe forward hook attached to txt_mode_blocks must still fire!
    hook_hits = []
    handle = policy.dit.txt_mode_blocks[0].register_forward_hook(lambda m, i, o: hook_hits.append(o.shape))
    try:
        policy.eval()
        obs_only = {
            CAMERA: base_batch[CAMERA][:1, : cfg.n_obs_steps],
            "observation.images.wrist": base_batch["observation.images.wrist"][:1, : cfg.n_obs_steps],
            OBS_STATE: base_batch[OBS_STATE][:1],
            "observation.command_history": torch.zeros(1, cfg.n_obs_steps, 7),
            "task": [cap_a],
        }
        _ = policy.predict_action_chunk(obs_only)
    finally:
        handle.remove()
    assert len(hook_hits) >= 1 and hook_hits[0] == (1, 16, 64)

    # 4. Checkpoint save & reload round-trip preserves all offloaded text-stem weights.
    policy.save_pretrained(tmp_path)
    restored = Flux3Policy.from_pretrained(tmp_path)
    for key, val in policy.state_dict().items():
        assert torch.equal(val.cpu(), restored.state_dict()[key].cpu()), f"checkpoint mismatch on {key}"


def test_compiled_blocks_match_eager_with_checkpointing_and_hook_bypass(monkeypatch):
    import os
    from lerobot.policies.flux3.f3 import JointSingleSeq, JointSingleSeqParams

    monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", "2")
    params = JointSingleSeqParams(
        in_channels={"video": 8, "video_cond": 8, "action": 4, "action_cond": 4},
        sequence={
            "x_video": "video",
            "x_video_cond": "video_cond",
            "x_action": "action",
            "x_action_cond": "action_cond",
        },
        context_in_dim=32,
        hidden_size=64,
        num_heads=2,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[8, 8, 8, 8],
        dtype=torch.float32,
    ) if "dtype" in JointSingleSeqParams.__dataclass_fields__ else JointSingleSeqParams(
        in_channels={"video": 8, "video_cond": 8, "action": 4, "action_cond": 4},
        sequence={
            "x_video": "video",
            "x_video_cond": "video_cond",
            "x_action": "action",
            "x_action_cond": "action_cond",
        },
        context_in_dim=32,
        hidden_size=64,
        num_heads=2,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[8, 8, 8, 8],
    )
    torch.manual_seed(0)
    dit = JointSingleSeq(params).train()
    dit.gradient_checkpointing = True
    for p in dit.final_layer["action"].parameters():
        p.data.uniform_(-0.05, 0.05)

    kw = {
        "ctx": torch.randn(2, 6, 32),
        "ctx_ids": torch.zeros(2, 6, 4, dtype=torch.int64),
        "timesteps_ctx": torch.zeros(2, 6),
        "vector": torch.zeros(2, 768),
        "x_video": torch.randn(2, 4, 8),
        "x_video_ids": torch.zeros(2, 4, 4, dtype=torch.int64),
        "x_video_timesteps": torch.full((2, 4), 0.5),
        "x_video_cond": torch.randn(2, 4, 8),
        "x_video_cond_ids": torch.zeros(2, 4, 4, dtype=torch.int64),
        "x_video_cond_timesteps": torch.zeros(2, 4),
        "x_action": torch.randn(2, 5, 4),
        "x_action_ids": torch.zeros(2, 5, 4, dtype=torch.int64),
        "x_action_timesteps": torch.full((2, 5), 0.5),
        "x_action_cond": torch.randn(2, 2, 4),
        "x_action_cond_ids": torch.zeros(2, 2, 4, dtype=torch.int64),
        "x_action_cond_timesteps": torch.zeros(2, 2),
    }

    out_eager = dit(**kw)
    (out_eager["x_video"].sum() + out_eager["x_action"].sum()).backward()
    grads_eager = {n: p.grad.detach().clone() for n, p in dit.named_parameters() if p.grad is not None}

    dit.zero_grad()
    dit.compile_blocks()
    out_comp = dit(**kw)
    (out_comp["x_video"].sum() + out_comp["x_action"].sum()).backward()

    assert torch.allclose(out_eager["x_video"], out_comp["x_video"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_eager["x_action"], out_comp["x_action"], atol=1e-4, rtol=1e-4)
    for n, g_e in grads_eager.items():
        g_c = dict(dit.named_parameters())[n].grad
        assert g_c is not None and torch.allclose(g_e, g_c, atol=1e-4, rtol=1e-3), f"compiled grad mismatch on {n}"

    hook_fired = []
    h = dit.single_blocks[0].register_forward_hook(lambda m, i, o: hook_fired.append(o[1].shape))
    try:
        with torch.no_grad():
            _ = dit(**kw)
    finally:
        h.remove()
    assert hook_fired == [torch.Size([2, 15, 64])]





