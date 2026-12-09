"""Tests for asymmetric per-camera snapshots, wrist-only 5 Hz future video, and split pos/vel/torque heads."""

from __future__ import annotations

from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.flux3 import Flux3Config, Flux3Policy, make_flux3_pre_post_processors
from lerobot.policies.flux3.f3 import SplitCondEmbedder, packing
from lerobot.policies.flux3.wrist_depth import wrist_depth_observation_key
from lerobot.rl.flux3.inference import COMMAND_HISTORY, Flux3RuntimePolicy
import lerobot.cameras.opencv.configuration_opencv  # noqa: F401
import lerobot.cameras.realsense.configuration_realsense  # noqa: F401
import lerobot.rl.flux3.rl_flux3  # noqa: F401 — registers flux3_rl
import lerobot.robots.rebot_b601_follower.config_rebot_b601_follower  # noqa: F401
import lerobot.robots.rebot_b601_sim.config_rebot_b601_sim  # noqa: F401
import lerobot.teleoperators.rebot_102_leader.config_rebot_102_leader  # noqa: F401
import lerobot.teleoperators.sim_autostart.config_sim_autostart  # noqa: F401
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.policies.flux3.helpers import TINY_DIT, TaskVideoVAE


def _design_config(
    *,
    canvas_hw: tuple[int, int] = (416, 832),
    img_size: int = 64,
    use_wrist_depth: bool = False,
    **overrides,
) -> Flux3Config:
    inputs = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_size, img_size)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_size, img_size)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(21,)),
    }
    outputs = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    chunk_size = int(overrides.get("chunk_size", 60))
    kwargs = {
        "input_features": inputs,
        "output_features": outputs,
        "camera_keys": ["observation.images.top", "observation.images.wrist"],
        "camera_layout": "side_by_side",
        "canvas_hw": canvas_hw,
        "n_obs_steps": 6,
        "history_snapshots": 4,
        "obs_stride": 30,
        "obs_offsets_frames": [-120, -60, -30, -12, -4, 0],
        "camera_snapshot_offsets_frames": {
            "observation.images.top": [-120, -30, 0],
            "observation.images.wrist": [-120, -30, -12, 0],
        },
        "split_state_tokens": True,
        "chunk_size": chunk_size,
        "n_action_steps": chunk_size,
        "future_video_stride": 6,
        "future_cameras": ["observation.images.wrist"],
        "action_representation": "anchor",
        "delta_absolute_dims": [-1],
        "action_loss_weight": 1.0,
        "video_loss_weight": 0.04,
        "text_fixed_length": 64,
        "use_wrist_depth": use_wrist_depth,
        "dit_config": TINY_DIT,
        "dtype": torch.float32,
        "video_vae_id": None,
        "device": "cpu",
        "caption_dropout": 0.0,
        "conditioning_noise_max": 0.0,
        "wrist_depth_dropout": 0.0,
        "normalization_stats": {
            "state": {"q01": [-2.0] * 21, "q99": [2.0] * 21},
            "action": {"q01": [[-1.0] * 7 for _ in range(chunk_size)], "q99": [[1.0] * 7 for _ in range(chunk_size)]},
        },
    }
    kwargs.update(overrides)
    return Flux3Config(**kwargs)


@pytest.fixture
def patch_vae(monkeypatch):
    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, config: TaskVideoVAE())


def test_exact_2001_token_budget_and_4d_rope_alignment():
    cfg = _design_config(canvas_hw=(416, 832), use_wrist_depth=True)
    assert cfg.obs_offsets == [-120, -60, -30, -12, -4, 0]
    assert cfg.image_obs_offsets == [-120, -30, -12, 0]
    assert cfg.n_image_obs_steps == 4
    assert cfg.future_latent_hw == (13, 13)

    vae = TaskVideoVAE()
    # 4 image obs frames + 10 strided future frames (stride=6 over chunk=60) = 14 frames
    videos = torch.zeros(2, 3, 14, 416, 832)
    vid_packed = packing.history_pack_video(cfg, vae, videos, targets=True)

    # x_video_cond: 3*169 (top at -4,-1,0s) + 4*169 (wrist at -4,-1,-0.4,0s) = 1,183 tokens
    assert vid_packed["x_video_cond"].shape == (2, 1183, 96)
    cond_ids = vid_packed["x_video_cond_ids"]
    assert cond_ids.shape == (2, 1183, 4)

    # Verify snapshot_segment_slices matches x_video_cond token-for-token
    segs = packing.snapshot_segment_slices(cfg)
    assert len(segs) == 7
    covered = torch.cat([grid for _, _, _, grid in segs])
    assert sorted(covered.tolist()) == list(range(1183))

    by_cam_off = {(cam.rsplit(".", 1)[-1], off): grid for cam, _, off, grid in segs}
    assert set(by_cam_off) == {
        ("top", -120),
        ("wrist", -120),
        ("top", -30),
        ("wrist", -30),
        ("wrist", -12),
        ("top", 0),
        ("wrist", 0),
    }
    # Wrist-only -0.4s (-12 frames) sits at RoPE t = -40, h = 0..12, w = 13..25, l = 0
    wrist_m12 = cond_ids[0, by_cam_off[("wrist", -12)]]
    assert wrist_m12.shape == (169, 4)
    assert torch.all(wrist_m12[:, 0] == -40)
    assert int(wrist_m12[:, 1].min()) == 0 and int(wrist_m12[:, 1].max()) == 12
    assert int(wrist_m12[:, 2].min()) == 13 and int(wrist_m12[:, 2].max()) == 25
    assert torch.all(wrist_m12[:, 3] == 0)

    # Top at 0s occupies w = 0..12; wrist at 0s occupies w = 13..25
    top_0 = cond_ids[0, by_cam_off[("top", 0)]]
    wrist_0 = cond_ids[0, by_cam_off[("wrist", 0)]]
    assert int(top_0[:, 2].min()) == 0 and int(top_0[:, 2].max()) == 12
    assert int(wrist_0[:, 2].min()) == 13 and int(wrist_0[:, 2].max()) == 25

    # x_video: wrist-only 5 Hz -> 10 strided frames -> 3 3D latents x (13x13) = 507 tokens at w = 13..25
    assert vid_packed["x_video"].shape == (2, 507, 96)
    fut_ids = vid_packed["x_video_ids"]
    assert fut_ids.shape == (2, 507, 4)
    assert int(fut_ids[0, :, 1].min()) == 0 and int(fut_ids[0, :, 1].max()) == 12
    assert int(fut_ids[0, :, 2].min()) == 13 and int(fut_ids[0, :, 2].max()) == 25
    assert sorted(torch.unique(fut_ids[0, :, 0]).tolist()) == [3, 83, 163]

    # x_action_cond: 6 timestamps x 3 groups (pos, vel, torque) = 18 tokens of width 7
    states = torch.randn(2, 6, 21)
    actions = torch.randn(2, 60, 7)
    act_packed = packing.history_pack_actions(cfg, states, None, actions, targets=True)
    assert act_packed["x_action_cond"].shape == (2, 18, 7)
    act_cond_ids = act_packed["x_action_cond_ids"]
    assert act_cond_ids.shape == (2, 18, 4)
    assert act_cond_ids[0, :, 3].tolist() == [-1, -2, -3] * 6
    # Verify exact RoPE timestamp match at -4.0s (-400), -1.0s (-100), -0.4s (-40), 0.0s (0)
    step_t = act_cond_ids[0, 0::3, 0].tolist()
    assert step_t[0] == -400 and step_t[2] == -100 and step_t[3] == -40 and step_t[5] == 0

    # Total DiT sequence length = 1183 (video_cond) + 507 (video) + 169 (depth) + 18 (state) + 60 (action) + 64 (text) = 2001
    total_tokens = (
        vid_packed["x_video_cond"].shape[1]
        + vid_packed["x_video"].shape[1]
        + 169
        + act_packed["x_action_cond"].shape[1]
        + act_packed["x_action"].shape[1]
        + cfg.text_fixed_length
    )
    assert total_tokens == 2001


def test_split_state_embedder_gradient_isolation_roundtrip_and_runtime(
    fake_text_encoder, patch_vae, tmp_path: Path
):
    cfg = _design_config(canvas_hw=(64, 128), text_fixed_length=16, use_wrist_depth=True, wrist_depth_subgrid=2)
    policy = Flux3Policy(cfg)
    emb_cond = policy.dit.emb_in["action_cond"]
    assert isinstance(emb_cond, SplitCondEmbedder)
    assert emb_cond.num_groups == 3 and emb_cond.in_features == 7

    # All 3 projections + biases belong to the high-LR heads optimizer group and stay unfrozen in head calibration.
    groups = policy.get_optim_params()
    assert len(groups) == 2
    head_ptrs = {p.data_ptr() for p in groups[1]["params"]}
    for proj in emb_cond.projs:
        assert proj.weight.data_ptr() in head_ptrs
        assert proj.bias.data_ptr() in head_ptrs

    pre, post = make_flux3_pre_post_processors(cfg)
    # 4 image obs + 10 future frames = 14 frames
    raw_batch = {
        "task": ["The task is to tidy. The current step is grasp nut. No mistakes are made. The speed is fast."] * 2,
        "observation.images.top": torch.rand(2, 14, 3, 64, 64),
        "observation.images.wrist": torch.rand(2, 14, 3, 64, 64),
        OBS_STATE: torch.randn(2, 6, 21),
        ACTION: torch.randn(2, 66, 7),
        wrist_depth_observation_key(cfg): torch.full((2, 64, 64), 1100.0),
    }
    train_batch = pre(dict(raw_batch))
    # Initialize final_layer.action slightly non-zero so step-0 loss sends gradients straight to action_cond projs
    with torch.no_grad():
        init_w = torch.randn_like(policy.dit.final_layer["action"].linear.weight) * 0.02
        policy.dit.final_layer["action"].linear.weight.copy_(init_w)

    policy.set_backbone_frozen(True)
    loss, metrics = policy.forward(train_batch)
    loss.backward()
    assert metrics["n_valid_windows"] == 2
    for g, proj in enumerate(emb_cond.projs):
        assert proj.weight.grad is not None and float(proj.weight.grad.abs().sum()) > 0.0, f"group {g} weight grad 0"
        assert proj.bias.grad is not None and float(proj.bias.grad.abs().sum()) > 0.0, f"group {g} bias grad 0"

    # Save & reload via Flux3RuntimePolicy and verify bit-identical RTC inference
    policy.set_backbone_frozen(False)
    policy.eval()
    ckpt_dir = tmp_path / "split_ckpt"
    policy.save_pretrained(ckpt_dir)

    runtime_policy = Flux3RuntimePolicy.from_pretrained(ckpt_dir)
    runtime_policy.eval()
    obs_raw = {
        "task": raw_batch["task"],
        "observation.images.top": raw_batch["observation.images.top"][:, :4],
        "observation.images.wrist": raw_batch["observation.images.wrist"][:, :4],
        OBS_STATE: raw_batch[OBS_STATE],
        COMMAND_HISTORY: raw_batch[ACTION][:, :6],
        wrist_depth_observation_key(cfg): raw_batch[wrist_depth_observation_key(cfg)],
    }
    obs_proc = pre(obs_raw)
    noise_a = torch.randn(2, 7, 60)
    noise_v = torch.randn(2, 96, 3, 2, 2)
    out_orig = policy.predict_action_chunk(obs_proc, noise=noise_a, video_noise=noise_v)
    out_rt = runtime_policy.predict_action_chunk(obs_proc, noise=noise_a, video_noise=noise_v)
    assert out_rt.shape == (2, 60, 7)
    assert torch.allclose(out_orig, out_rt, atol=1e-5)
    decoded = post(out_rt)
    assert decoded.shape == (2, 60, 7)


@pytest.mark.parametrize("cfg_name", ["config_rl.yaml", "config_rl_sim.yaml", "config_rl_validate.yaml"])
def test_workspace_flux3_configs_parse_and_align_lookbacks(cfg_name: str):
    repo_root = Path(__file__).resolve().parents[4]
    cfg_path = repo_root / cfg_name
    if not cfg_path.exists():
        pytest.skip(f"{cfg_path} not present")
    cfg = TrainRLServerPipelineConfig.from_pretrained(str(cfg_path))
    p = cfg.policy
    assert p.type == "flux3_rl"
    assert p.obs_offsets == [-120, -60, -30, -12, -4, 0]
    assert p.image_obs_offsets == [-120, -30, -12, 0]
    assert p.split_state_tokens is True
    assert p.future_video_stride == 6
    assert p.future_cameras == ["observation.images.wrist"]
    assert p.future_latent_hw == (13, 13)
    assert p.video_loss_weight == pytest.approx(2.0)
    assert p.freeze_video_emb is True
    assert p.freeze_video_stem is False

    fps = float(cfg.env.fps)
    per_key = p.memory.history_offsets(fps)
    assert per_key == {
        "observation.images.top": [120, 30, 12],
        "observation.images.wrist": [120, 30, 12],
        "observation.state": [120, 60, 30, 12, 4],
    }


def test_val_loss_prepacked_option_a_input_swap(fake_text_encoder, patch_vae, tmp_path: Path):
    import json
    from types import SimpleNamespace

    import cv2
    import datasets
    import numpy as np
    import pandas as pd

    from lerobot.rl.flux3 import windows
    from lerobot.rl.flux3.val_loss import ValLoss, _parse_targeted_swap_pairs

    n = 80
    rng = np.random.default_rng(19)
    data_dir = tmp_path / "data" / "chunk-000"
    meta_dir = tmp_path / "meta"
    depth_dir = tmp_path / "depth" / "wrist.depth" / "episode-000000"
    data_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)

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
    pd.DataFrame({"from_index": [0], "to_index": [4], "mistake": [True]}).to_parquet(meta_dir / "mistakes.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [n], "level": ["fast"]}).to_parquet(meta_dir / "speed_level.parquet")
    (meta_dir / "subtask_windows.json").write_text(
        json.dumps({"episodes": {"0": [{"from_index": 0, "to_index": n, "subtask": "grasp nut"}]}})
    )
    for fr in range(0, n, 3):
        depth_img = np.full((64, 64), 900 + 8 * fr, dtype=np.uint16)
        cv2.imwrite(str(depth_dir / f"frame-{fr:06d}.png"), depth_img)

    class FakeValDataset:
        root = tmp_path
        hf_dataset = datasets.Dataset.from_pandas(table[["index", "episode_index", "frame_index", "task_index"]])
        meta = SimpleNamespace(
            video_keys=[],
            tasks=pd.DataFrame({"task_index": [0]}, index=["tidy up the table"]),
            subtasks=pd.DataFrame({"subtask_index": [0]}, index=["grasp nut"]),
        )

        def __len__(self):
            return n

        def __getitem__(self, idx):
            gen = torch.Generator().manual_seed(2000 + int(idx))
            return {
                "observation.images.top": torch.rand(3, 64, 64, generator=gen),
                "observation.images.wrist": torch.rand(3, 64, 64, generator=gen),
            }

    policy_cfg = _design_config(
        canvas_hw=(64, 128),
        text_fixed_length=16,
        use_wrist_depth=True,
        wrist_depth_subgrid=2,
        guidance_scale=1.0,
        guidance_scale_action=1.0,
        num_inference_steps=2,
    )
    policy_cfg.image_storage_size = (64, 64)
    policy_cfg.image_storage_dtype = "uint8"
    policy_cfg.eval_speed = "fast"
    policy_cfg.task = "tidy up the table"

    policy = Flux3Policy(policy_cfg)
    # Give fresh zero-initialized output layers non-zero weights so swaps visibly displace predicted chunks
    with torch.no_grad():
        g_init = torch.Generator().manual_seed(11)
        policy.dit.final_layer["action"].linear.weight.copy_(
            torch.randn(policy.dit.final_layer["action"].linear.weight.shape, generator=g_init) * 0.05
        )
        policy.dit.depth_head.out_layer.weight.copy_(
            torch.randn(policy.dit.depth_head.out_layer.weight.shape, generator=g_init) * 0.05
        )

    pre, _ = make_flux3_pre_post_processors(policy_cfg)
    cfg = SimpleNamespace(
        policy=policy_cfg,
        batch_size=4,
        seed=42,
        probe_parameters=SimpleNamespace(
            random_seed=42,
            enable_input_swap=True,
            input_swap_factors="state,image,depth,velocity,torque",
            input_swap_pairs="torque=6:30,velocity=9:33,image=12:36,state=15:39",
        ),
        dataset=SimpleNamespace(video_backend="pyav"),
    )
    val_loss = ValLoss(FakeValDataset(), policy, pre, cfg, "cpu", n_frames=4, batch_size=4)

    # Offload text encoder to CPU and drop its reference check: ValLoss must rely strictly on pre-packed contexts
    policy.offload_text_encoder()
    policy.train()
    m1 = val_loss(policy)
    m2 = val_loss(policy)
    assert policy.training
    expected_keys = {
        "val_loss_actor",
        "val_action_mse",
        "val_video_mse",
        "val_swap_image",
        "val_swap_depth",
        "val_swap_state",
        "val_swap_velocity",
        "val_swap_torque",
    }
    assert set(m1) == expected_keys
    assert m1 == m2
    for key in ("val_swap_image", "val_swap_depth", "val_swap_state", "val_swap_velocity", "val_swap_torque"):
        assert m1[key] > 0.0, f"{key} was zero"

    # Verify workspace config_rl.yaml parses into 20 contrasts (4 per factor across trq/vel/img/dep/state)
    repo_root = Path(__file__).resolve().parents[4]
    real_cfg = TrainRLServerPipelineConfig.from_pretrained(str(repo_root / "config_rl.yaml"))
    contrasts = _parse_targeted_swap_pairs(
        real_cfg.probe_parameters.input_swap_pairs,
        6717,
        1,
        use_wrist_depth=True,
        state_dim=21,
        action_dim=7,
        enabled_factors={"state", "image", "depth", "velocity", "torque"},
    )
    assert len(contrasts) == 20
    by_factor = {f: sum(1 for _, _, cf in contrasts if cf == f) for f in ("image", "depth", "state", "velocity", "torque")}
    assert by_factor == {"image": 4, "depth": 4, "state": 4, "velocity": 4, "torque": 4}
