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


@pytest.mark.parametrize(
    "cfg_name",
    ["config_rl.yaml", "config_rl_sim.yaml", "config_rl_sim_lego_hold.yaml", "config_rl_validate.yaml"],
)
def test_workspace_flux3_configs_parse_and_align_lookbacks(cfg_name: str):
    repo_root = Path(__file__).resolve().parents[4]
    cfg_path = repo_root / cfg_name
    if not cfg_path.exists():
        pytest.skip(f"{cfg_path} not present")
    cfg = TrainRLServerPipelineConfig.from_pretrained(str(cfg_path))
    p = cfg.policy
    assert p.type == "flux3_rl"
    assert p.obs_offsets == [-60, -30, -15, 0]
    assert p.image_obs_offsets == [-60, -30, 0]
    assert p.use_wrist_depth is False
    assert p.wrist_depth_mode == "rope_stem"
    assert p.wrist_depth_offsets == [-60, -30, 0]
    assert p.n_wrist_depth_steps == 3
    assert p.state_dim == 14
    assert p.include_velocity is False
    assert p.split_state_tokens is True
    assert p.split_state_groups == 2
    assert p.predict_torque is True
    assert p.torque_loss_weight == pytest.approx(0.2)
    assert p.text_fixed_length == 96
    assert p.caption_include_quality is True
    assert p.caption_include_speed is True
    assert p.caption_include_motion is True
    assert p.future_video_stride == 6
    assert p.future_cameras is None
    assert p.future_latent_hw == (13, 26)
    assert p.video_loss_weight == pytest.approx(2.0)
    assert p.freeze_video_emb is True
    assert p.freeze_video_stem is False

    fps = float(cfg.env.fps)
    per_key = p.memory.history_offsets(fps)
    assert per_key == {
        "observation.images.top": [60, 30],
        "observation.images.wrist": [60, 30],
        "observation.state": [60, 30, 15],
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

    # Verify workspace config_rl.yaml parses into 40 contrasts (10 per factor across trq/img/dep/state, velocity dropped)
    repo_root = Path(__file__).resolve().parents[4]
    real_cfg = TrainRLServerPipelineConfig.from_pretrained(str(repo_root / "config_rl.yaml"))
    contrasts = _parse_targeted_swap_pairs(
        real_cfg.probe_parameters.input_swap_pairs,
        10674,
        1,
        use_wrist_depth=True,
        state_dim=14,
        action_dim=7,
        enabled_factors={"state", "image", "depth", "torque"},
    )
    assert len(contrasts) == 40
    by_factor = {f: sum(1 for _, _, cf in contrasts if cf == f) for f in ("image", "depth", "state", "torque")}
    assert by_factor == {"image": 10, "depth": 10, "state": 10, "torque": 10}


def test_new_2192_architecture_pos_torque_and_2block_rope_depth_stem(
    fake_text_encoder, patch_vae, tmp_path: Path
):
    import cv2
    import datasets
    import json
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace

    from lerobot.policies.flux3.wrist_depth import WristDepthRoPEStem, wrist_depth_ids
    from lerobot.rl.flux3 import windows
    from lerobot.rl.flux3.rl_flux3 import MOTION_LEVELS, render_caption
    from lerobot.rl.flux3.val_loss import ValLoss
    from lerobot.rl.flux3.wrist_depth_data import depth_window_rows, load_or_build_root_depth_frames_cache

    inputs = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(14,)),
    }
    outputs = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    cfg_full = _design_config(
        input_features=inputs,
        output_features=outputs,
        canvas_hw=(416, 832),
        n_obs_steps=4,
        history_snapshots=3,
        obs_offsets_frames=[-60, -30, -15, 0],
        camera_snapshot_offsets_frames={
            "observation.images.top": [-60, -30, 0],
            "observation.images.wrist": [-60, -30, 0],
        },
        use_wrist_depth=True,
        wrist_depth_mode="rope_stem",
        wrist_depth_offsets_frames=[-60, -30, 0],
        text_fixed_length=96,
        normalization_stats={
            "state": {"q01": [-2.0] * 14, "q99": [2.0] * 14},
            "action": {"q01": [[-1.0] * 7 for _ in range(60)], "q99": [[1.0] * 7 for _ in range(60)]},
        },
    )
    assert cfg_full.include_velocity is False
    assert cfg_full.split_state_groups == 2

    vae = TaskVideoVAE()
    videos = torch.zeros(2, 3, 13, 416, 832)  # 3 image obs + 10 strided future frames
    vid_p = packing.history_pack_video(cfg_full, vae, videos, targets=True)
    act_p = packing.history_pack_actions(cfg_full, torch.randn(2, 4, 14), None, torch.randn(2, 60, 7), targets=True)
    d_ids = wrist_depth_ids(cfg_full, 2, torch.device("cpu"))
    assert vid_p["x_video_cond"].shape == (2, 1014, 96)
    assert vid_p["x_video"].shape == (2, 507, 96)
    assert d_ids.shape == (2, 507, 4)
    assert sorted(torch.unique(d_ids[0, :, 0]).tolist()) == [-200, -100, 0]
    assert int(d_ids[0, :, 1].min()) == 0 and int(d_ids[0, :, 1].max()) == 12
    assert int(d_ids[0, :, 2].min()) == 13 and int(d_ids[0, :, 2].max()) == 25
    assert torch.all(d_ids[0, :, 3] == 1)
    assert act_p["x_action_cond"].shape == (2, 8, 7)
    assert act_p["x_action_cond_ids"][0, :, 3].tolist() == [-1, -2] * 4
    assert act_p["x_action_cond_ids"][0, 0::2, 0].tolist() == [-200, -100, -50, 0]

    # Exact 2,192 DiT token count
    total = (
        vid_p["x_video_cond"].shape[1]
        + vid_p["x_video"].shape[1]
        + d_ids.shape[1]
        + act_p["x_action_cond"].shape[1]
        + act_p["x_action"].shape[1]
        + cfg_full.text_fixed_length
    )
    assert total == 2192

    # Build tiny rope_stem policy (64x128 -> 2x2 wrist tokens x 3 snapshots = 12 depth tokens, 48 sub-patch tokens)
    cfg_tiny = _design_config(
        input_features=inputs,
        output_features=outputs,
        canvas_hw=(64, 128),
        n_obs_steps=4,
        history_snapshots=3,
        obs_offsets_frames=[-60, -30, -15, 0],
        camera_snapshot_offsets_frames={
            "observation.images.top": [-60, -30, 0],
            "observation.images.wrist": [-60, -30, 0],
        },
        use_wrist_depth=True,
        wrist_depth_mode="rope_stem",
        wrist_depth_offsets_frames=[-60, -30, 0],
        text_fixed_length=16,
        num_inference_steps=2,
        normalization_stats={
            "state": {"q01": [-2.0] * 14, "q99": [2.0] * 14},
            "action": {"q01": [[-1.0] * 7 for _ in range(60)], "q99": [[1.0] * 7 for _ in range(60)]},
        },
    )
    cfg_tiny.image_storage_size = (64, 64)
    cfg_tiny.image_storage_dtype = "uint8"
    cfg_tiny.eval_speed = "fast"
    cfg_tiny.eval_motion = "forward + down"
    cfg_tiny.caption_include_quality = True
    cfg_tiny.caption_include_speed = True
    cfg_tiny.caption_include_motion = True
    cfg_tiny.task = "build on the green board"

    policy = Flux3Policy(cfg_tiny)
    assert isinstance(policy.dit.depth_head, WristDepthRoPEStem)
    assert policy.dit.emb_in["action_cond"].num_groups == 2

    # Verify gradient flow into conv1, block1, merge_proj, block2, out_layer, and 2-group state projs
    pre, post = make_flux3_pre_post_processors(cfg_tiny)
    cap = render_caption(
        "build on the green board",
        "grasp white 2x2",
        False,
        "fast",
        quality_high=True,
        include_speed=True,
        motion="forward + down",
    )
    assert cap.endswith("The quality is high. The speed is fast. The motion is forward + down.")
    raw_batch = {
        "task": [cap] * 2,
        "observation.images.top": torch.rand(2, 13, 3, 64, 64),
        "observation.images.wrist": torch.rand(2, 13, 3, 64, 64),
        OBS_STATE: torch.randn(2, 4, 14),
        ACTION: torch.randn(2, 64, 7),
        wrist_depth_observation_key(cfg_tiny): torch.randint(600, 1800, (2, 3, 64, 64)).float(),
    }
    with torch.no_grad():
        policy.dit.final_layer["action"].linear.weight.normal_(0.0, 0.03)
    policy.set_backbone_frozen(True)
    loss, _ = policy.forward(pre(dict(raw_batch)))
    loss.backward()
    for name, mod in [
        ("conv1", policy.dit.depth_head.conv1),
        ("conv2", policy.dit.depth_head.conv2),
        ("block1.q_proj", policy.dit.depth_head.block1.q_proj),
        ("merge_proj", policy.dit.depth_head.merge_proj),
        ("block2.q_proj", policy.dit.depth_head.block2.q_proj),
        ("out_layer", policy.dit.depth_head.out_layer),
    ]:
        assert mod.weight.grad is not None and float(mod.weight.grad.abs().sum()) > 0.0, f"{name} grad was zero"

    # Save & reload checkpoint + test memmap cache + ValLoss with motion_level.parquet and 14-wide state
    policy.set_backbone_frozen(False)
    ckpt_dir = tmp_path / "rope_stem_ckpt"
    policy.save_pretrained(ckpt_dir)
    rt_policy = Flux3RuntimePolicy.from_pretrained(ckpt_dir)
    assert isinstance(rt_policy.dit.depth_head, WristDepthRoPEStem)

    n = 80
    rng = np.random.default_rng(23)
    data_dir = tmp_path / "val_root" / "data" / "chunk-000"
    meta_dir = tmp_path / "val_root" / "meta"
    depth_dir = tmp_path / "val_root" / "depth" / "wrist.depth" / "episode-000000"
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
            windows.OBS_EFFORT: list(rng.normal(size=(n, 7)).astype(np.float32)),
        }
    )
    table.to_parquet(data_dir / "file-000.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [4], "mistake": [True]}).to_parquet(meta_dir / "mistakes.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [n], "level": ["fast"]}).to_parquet(meta_dir / "speed_level.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [n]}).to_parquet(meta_dir / "quality_high.parquet")
    pd.DataFrame(
        {"episode_index": [0, 0], "from_index": [0, 40], "to_index": [40, n], "motion": ["forward + down", "neutral"]}
    ).to_parquet(meta_dir / "motion_level.parquet")
    (meta_dir / "subtask_windows.json").write_text(
        json.dumps({"episodes": {"0": [{"from_index": 0, "to_index": n, "subtask": "grasp white 2x2"}]}})
    )
    for fr in range(0, n, 3):
        cv2.imwrite(str(depth_dir / f"frame-{fr:06d}.png"), np.full((120, 160), 700 + 10 * fr, dtype=np.uint16))

    mmap, f2r, orig_hw = load_or_build_root_depth_frames_cache(
        tmp_path / "val_root", cfg_tiny, cache_dir=tmp_path / "dcache"
    )
    assert mmap.shape == (len(range(0, n, 3)), 64, 64) and orig_hw == (120, 160)
    win_r = depth_window_rows(f2r, table["episode_index"].to_numpy(dtype=np.int64), [-60, -30, 0])
    assert win_r.shape == (n, 3) and win_r[0].tolist() == [0, 0, 0]

    mot_lvls = windows.motion_levels(tmp_path / "val_root", n)
    assert MOTION_LEVELS[int(mot_lvls[0])] == "forward + down"
    assert MOTION_LEVELS[int(mot_lvls[50])] == "neutral"

    class FakeValDataset2:
        root = tmp_path / "val_root"
        hf_dataset = datasets.Dataset.from_pandas(table[["index", "episode_index", "frame_index", "task_index"]])
        meta = SimpleNamespace(
            video_keys=[],
            tasks=pd.DataFrame({"task_index": [0]}, index=["build on the green board"]),
            subtasks=pd.DataFrame({"subtask_index": [0]}, index=["grasp white 2x2"]),
        )

        def __len__(self):
            return n

        def __getitem__(self, idx):
            gen = torch.Generator().manual_seed(3000 + int(idx))
            return {
                "observation.images.top": torch.rand(3, 64, 64, generator=gen),
                "observation.images.wrist": torch.rand(3, 64, 64, generator=gen),
            }

    val_cfg = SimpleNamespace(
        policy=cfg_tiny,
        batch_size=2,
        seed=42,
        probe_parameters=SimpleNamespace(
            random_seed=42,
            enable_input_swap=True,
            input_swap_factors="state,image,depth,torque",
            input_swap_pairs="torque=3:15,depth=6:18,image=9:18,state=12:18",
        ),
        dataset=SimpleNamespace(video_backend="pyav"),
    )
    val_loss = ValLoss(FakeValDataset2(), policy, pre, val_cfg, "cpu", n_frames=3, batch_size=2)
    metrics = val_loss(policy)
    assert set(metrics) == {
        "val_loss_actor",
        "val_action_mse",
        "val_video_mse",
        "val_swap_image",
        "val_swap_depth",
        "val_swap_state",
        "val_swap_torque",
    }
    for k in ("val_swap_image", "val_swap_depth", "val_swap_state", "val_swap_torque"):
        assert metrics[k] > 0.0, f"{k} was zero"


def test_parallel_torque_stem_and_2252_token_budget(
    fake_text_encoder, patch_vae, tmp_path: Path
):
    import json
    from types import SimpleNamespace

    import datasets
    import numpy as np
    import pandas as pd

    from lerobot.policies.flux3.f3.wiring import load_action_checkpoint
    from lerobot.policies.flux3.processor_flux3 import ObservationHistoryNormalizerProcessorStep
    from lerobot.policies.flux3.torque_head import FUTURE_TORQUE, TorqueRoPEStem, torque_lane_id, torque_times
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.rl.flux3 import windows
    from lerobot.rl.flux3.rl_flux3 import Flux3RLConfig
    from lerobot.rl.flux3.rl_flux3_trainer import COMMAND_WINDOW, MISTAKE, SPEED, STATE_WINDOW, TORQUE_WINDOW, Flux3Trainer
    from lerobot.rl.flux3.val_loss import ValLoss

    inputs = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(14,)),
    }
    outputs = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}

    # 1. Verify exact 2,252-token budget & continuous l=-2 torque timeline for the 2026-12-25 recipe
    cfg_2252 = _design_config(
        input_features=inputs,
        output_features=outputs,
        canvas_hw=(416, 832),
        n_obs_steps=4,
        history_snapshots=3,
        obs_offsets_frames=[-60, -30, -15, 0],
        camera_snapshot_offsets_frames={
            "observation.images.top": [-60, -30, 0],
            "observation.images.wrist": [-60, -30, 0],
        },
        use_wrist_depth=False,
        future_cameras=None,
        predict_torque=True,
        torque_loss_weight=0.2,
        text_fixed_length=96,
        normalization_stats={
            "state": {"q01": [-2.0] * 7 + [-5.0] * 7, "q99": [2.0] * 7 + [5.0] * 7},
            "action": {"q01": [[-1.0] * 7 for _ in range(60)], "q99": [[1.0] * 7 for _ in range(60)]},
        },
    )
    assert torque_lane_id(cfg_2252) == -2
    assert cfg_2252.future_latent_hw == (13, 26)
    vae = TaskVideoVAE()
    videos = torch.zeros(2, 3, 13, 416, 832)
    vid_p = packing.history_pack_video(cfg_2252, vae, videos, targets=True)
    act_p = packing.history_pack_actions(cfg_2252, torch.randn(2, 4, 14), None, torch.randn(2, 60, 7), targets=True)
    trq_p = packing.pack_torque_targets(cfg_2252, torch.randn(2, 60, 7))

    assert vid_p["x_video_cond"].shape == (2, 1014, 96)
    assert vid_p["x_video"].shape == (2, 1014, 96)
    assert act_p["x_action_cond"].shape == (2, 8, 7)
    assert act_p["x_action"].shape == (2, 60, 7)
    assert trq_p["x_torque"].shape == (2, 60, 7)
    # Future torque sits on l=-2 at t=+1/30..+60/30 s (ids 3..200), strictly >0 so no collision with t=0 cond torque
    assert torch.all(trq_p["x_torque_ids"][:, :, 3] == -2)
    assert torch.all(trq_p["x_torque_ids"][:, :, 1:3] == 0)
    assert trq_p["x_torque_ids"][0, 0, 0].item() == 3
    assert trq_p["x_torque_ids"][0, -1, 0].item() == 200
    assert torque_times(cfg_2252, 2).shape == (2, 60)

    total_tokens = (
        vid_p["x_video_cond"].shape[1]
        + vid_p["x_video"].shape[1]
        + act_p["x_action_cond"].shape[1]
        + act_p["x_action"].shape[1]
        + trq_p["x_torque"].shape[1]
        + cfg_2252.text_fixed_length
    )
    assert total_tokens == 2252

    # 2. Build tiny policy with TorqueRoPEStem, verify heads param group, quantile norm, grad flow & trunk calibration
    cfg_tiny = Flux3RLConfig(
        input_features=inputs,
        output_features=outputs,
        camera_keys=["observation.images.top", "observation.images.wrist"],
        camera_layout="side_by_side",
        canvas_hw=(64, 128),
        n_obs_steps=4,
        history_snapshots=3,
        obs_stride=30,
        obs_offsets_frames=[-60, -30, -15, 0],
        camera_snapshot_offsets_frames={
            "observation.images.top": [-60, -30, 0],
            "observation.images.wrist": [-60, -30, 0],
        },
        split_state_tokens=True,
        use_wrist_depth=False,
        future_video_stride=6,
        future_cameras=None,
        chunk_size=60,
        n_action_steps=60,
        action_representation="anchor",
        delta_absolute_dims=[-1],
        predict_torque=True,
        torque_loss_weight=0.2,
        action_loss_weight=0.5,
        video_loss_weight=2.0,
        text_fixed_length=16,
        num_inference_steps=2,
        guidance_scale=1.0,
        guidance_scale_action=1.0,
        sampler_shift=5.0,
        sampler_shift_action=2.0,
        dit_config=TINY_DIT,
        dtype=torch.float32,
        video_vae_id=None,
        device="cpu",
        image_storage_size=(64, 64),
        image_storage_dtype="uint8",
        rtc_config=RTCConfig(enabled=True, execution_horizon=10, blend_horizon=12),
        normalization_stats={
            "state": {"q01": [-2.0] * 7 + [-10.0] * 7, "q99": [2.0] * 7 + [10.0] * 7},
            "action": {"q01": [[-1.0] * 7 for _ in range(60)], "q99": [[1.0] * 7 for _ in range(60)]},
        },
    )
    policy = Flux3Policy(cfg_tiny)
    assert policy.dit.depth_head is None
    assert isinstance(policy.dit.torque_head, TorqueRoPEStem)
    assert len(policy.dit.torque_head.blocks) == 2
    assert torch.all(policy.dit.torque_head.final_layer.linear.weight == 0)

    # All torque_head parameters sit in the 4x heads optimizer group
    groups = policy.get_optim_params()
    head_ptrs = {p.data_ptr() for p in groups[1]["params"]}
    for name, p in policy.dit.torque_head.named_parameters():
        assert p.data_ptr() in head_ptrs, f"torque_head.{name} missing from heads group"

    # Loading a base trunk without torque_head initializes fresh torque_head and calibrates single_mod from action
    trunk_sd = {
        k: v.clone()
        for k, v in policy.dit.state_dict().items()
        if not k.startswith(("torque_head.", "emb_in.action", "final_layer.action"))
    }
    for kind in ("content_mode_blocks", "early_stream_modulations", "single_stream_modulations"):
        for suffix in ("", "_cond"):
            prefix = f"{kind}.action{suffix}."
            for k in list(trunk_sd):
                if k.startswith(prefix):
                    trunk_sd[f"{kind}.action_prediction{suffix}." + k[len(prefix) :]] = trunk_sd.pop(k)
    trunk_file = tmp_path / "fake_base_trunk.safetensors"
    save_file(trunk_sd, str(trunk_file))
    load_action_checkpoint(policy.dit, str(trunk_file), policy.modality, strict_heads=False, head_seed=7)
    assert torch.allclose(
        policy.dit.torque_head.single_mod.lin.weight,
        policy.dit.single_stream_modulations[policy.modality].lin.weight,
    )

    pre, post = make_flux3_pre_post_processors(cfg_tiny)
    norm_step = next(s for s in pre.steps if isinstance(s, ObservationHistoryNormalizerProcessorStep))
    raw_trq = torch.linspace(-10.0, 10.0, 2 * 60 * 7).reshape(2, 60, 7)
    raw_batch = {
        "task": ["The task is to build. The current step is push in tan 2x4. No mistakes are made. The speed is fast."] * 2,
        "observation.images.top": torch.rand(2, 13, 3, 64, 64),
        "observation.images.wrist": torch.rand(2, 13, 3, 64, 64),
        OBS_STATE: torch.randn(2, 4, 14),
        ACTION: torch.randn(2, 64, 7),
        FUTURE_TORQUE: raw_trq.clone(),
    }
    proc_batch = pre(dict(raw_batch))
    assert torch.allclose(proc_batch[FUTURE_TORQUE][0, 0, 0], torch.tensor(-1.0), atol=1e-5)
    assert torch.allclose(proc_batch[FUTURE_TORQUE][-1, -1, -1], torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(norm_step.scale_torque(proc_batch[FUTURE_TORQUE], inverse=True), raw_trq, atol=1e-4)

    # Give final_layer.linear non-zero weights so step-0 backward sends gradients through the entire 2-block stem
    with torch.no_grad():
        policy.dit.torque_head.final_layer.linear.weight.normal_(0.0, 0.02)
        policy.dit.final_layer["action"].linear.weight.normal_(0.0, 0.02)
    policy.set_backbone_frozen(True)
    loss, train_metrics = policy.forward(proc_batch)
    loss.backward()
    assert "torque_mse" in train_metrics and train_metrics["torque_mse"] > 0.0
    for name, mod in [
        ("in_proj", policy.dit.torque_head.in_proj),
        ("early_mod", policy.dit.torque_head.early_mod),
        ("blocks.0.q_proj", policy.dit.torque_head.blocks[0].q_proj),
        ("blocks.1.q_proj", policy.dit.torque_head.blocks[1].q_proj),
        ("out_proj", policy.dit.torque_head.out_proj),
        ("single_mod.lin", policy.dit.torque_head.single_mod.lin),
        ("final_layer.linear", policy.dit.torque_head.final_layer.linear),
    ]:
        assert mod.weight.grad is not None and float(mod.weight.grad.abs().sum()) > 0.0, f"{name} grad was zero"

    # 3. Save & reload checkpoint + verify Flux3Policy vs Flux3RuntimePolicy parity & RTC guidance
    policy.set_backbone_frozen(False)
    policy.eval()
    ckpt_dir = tmp_path / "torque_ckpt"
    policy.save_pretrained(ckpt_dir)
    rt_policy = Flux3RuntimePolicy.from_pretrained(ckpt_dir)
    rt_policy.eval()
    assert isinstance(rt_policy.dit.torque_head, TorqueRoPEStem)

    obs_raw = {
        "task": raw_batch["task"],
        "observation.images.top": raw_batch["observation.images.top"][:, :3],
        "observation.images.wrist": raw_batch["observation.images.wrist"][:, :3],
        OBS_STATE: raw_batch[OBS_STATE],
        COMMAND_HISTORY: raw_batch[ACTION][:, :4],
    }
    obs_proc = pre(obs_raw)
    noise_a = torch.randn(2, 7, 60)
    noise_v = torch.randn(2, 96, 3, 2, 4)
    noise_t = torch.randn(2, 7, 60)
    out_orig = policy.predict_action_chunk(obs_proc, noise=noise_a, video_noise=noise_v, torque_noise=noise_t)
    out_rt = rt_policy.predict_action_chunk(obs_proc, noise=noise_a, video_noise=noise_v, torque_noise=noise_t)
    assert torch.allclose(out_orig, out_rt, atol=1e-5)
    assert policy.last_predicted_torque_norm is not None and policy.last_predicted_torque_norm.shape == (2, 60, 7)
    assert rt_policy.last_predicted_torque_norm is not None
    assert torch.allclose(policy.last_predicted_torque_norm, rt_policy.last_predicted_torque_norm, atol=1e-5)

    # RTC prefix guidance nudges actions while joint torque denoising runs cleanly
    out_rtc = rt_policy.predict_action_chunk(
        obs_proc,
        inference_delay=2,
        prev_chunk_left_over=torch.zeros(2, 40, 7),
        execution_horizon=10,
        noise=noise_a,
        video_noise=noise_v,
        torque_noise=noise_t,
    )
    assert out_rtc.shape == (2, 60, 7) and not torch.allclose(out_rtc, out_rt)
    assert post(out_rtc).shape == (2, 60, 7)

    # 4. Trainer batch seam & ValLoss without wrist depth
    ds_stub = SimpleNamespace(
        meta=SimpleNamespace(
            tasks=pd.DataFrame({"task_index": [0]}, index=["build on the green board"]),
            subtasks=pd.DataFrame({"subtask_index": [0]}, index=["push in tan 2x4"]),
        )
    )
    img_u8 = torch.zeros(2, 10, 3, 64, 64, dtype=torch.uint8)
    seam_raw = {
        "complementary_info": {
            "task_index": torch.tensor([0, 0]),
            "subtask_index": torch.tensor([0, 0]),
            MISTAKE: torch.tensor([False, False]),
            SPEED: torch.tensor([2, 2]),
            STATE_WINDOW: torch.zeros(2, 4, 14),
            COMMAND_WINDOW: torch.zeros(2, 64, 7),
            TORQUE_WINDOW: raw_trq.clone(),
            "future.observation.images.top": img_u8,
            "future.observation.images.wrist": img_u8,
            "future_visual_valid": torch.tensor([True, True]),
        }
    }
    seam_obs = {
        "history.observation.images.top": torch.zeros(2, 2, 3, 64, 64, dtype=torch.uint8),
        "observation.images.top": torch.zeros(2, 3, 64, 64, dtype=torch.uint8),
        "history.observation.images.wrist": torch.zeros(2, 2, 3, 64, 64, dtype=torch.uint8),
        "observation.images.wrist": torch.zeros(2, 3, 64, 64, dtype=torch.uint8),
    }
    seam_batch = Flux3Trainer().build_training_batch(
        seam_raw, seam_obs, None, None, pre, ds_stub, SimpleNamespace(policy=cfg_tiny)
    )
    assert FUTURE_TORQUE in seam_batch and seam_batch[FUTURE_TORQUE].shape == (2, 60, 7)

    n = 80
    rng_np = np.random.default_rng(31)
    val_root = tmp_path / "val_no_depth"
    (val_root / "data" / "chunk-000").mkdir(parents=True)
    (val_root / "meta").mkdir(parents=True)
    table = pd.DataFrame(
        {
            "index": range(n),
            "episode_index": [0] * n,
            "frame_index": range(n),
            "timestamp": np.arange(n, dtype=np.float32) / 30.0,
            "task_index": [0] * n,
            ACTION: list(rng_np.normal(size=(n, 7)).astype(np.float32)),
            OBS_STATE: list(rng_np.normal(size=(n, 7)).astype(np.float32)),
            windows.OBS_EFFORT: list(rng_np.normal(size=(n, 7)).astype(np.float32)),
        }
    )
    table.to_parquet(val_root / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"from_index": [0], "to_index": [4], "mistake": [True]}).to_parquet(
        val_root / "meta" / "mistakes.parquet"
    )
    pd.DataFrame({"from_index": [0], "to_index": [n], "level": ["fast"]}).to_parquet(
        val_root / "meta" / "speed_level.parquet"
    )
    (val_root / "meta" / "subtask_windows.json").write_text(
        json.dumps({"episodes": {"0": [{"from_index": 0, "to_index": n, "subtask": "push in tan 2x4"}]}})
    )

    class FakeValNoDepth:
        root = val_root
        hf_dataset = datasets.Dataset.from_pandas(table[["index", "episode_index", "frame_index", "task_index"]])
        meta = SimpleNamespace(
            video_keys=[],
            tasks=pd.DataFrame({"task_index": [0]}, index=["build on the green board"]),
            subtasks=pd.DataFrame({"subtask_index": [0]}, index=["push in tan 2x4"]),
        )

        def __len__(self):
            return n

        def __getitem__(self, idx):
            gen = torch.Generator().manual_seed(4000 + int(idx))
            return {
                "observation.images.top": torch.rand(3, 64, 64, generator=gen),
                "observation.images.wrist": torch.rand(3, 64, 64, generator=gen),
            }

    val_cfg = SimpleNamespace(
        policy=cfg_tiny,
        batch_size=2,
        seed=42,
        probe_parameters=SimpleNamespace(
            random_seed=42,
            enable_input_swap=True,
            input_swap_factors="state,image,depth,torque",
            input_swap_pairs="torque=3:15,depth=6:18,image=9:18,state=12:18",
        ),
        dataset=SimpleNamespace(video_backend="pyav"),
    )
    val_loss = ValLoss(FakeValNoDepth(), policy, pre, val_cfg, "cpu", n_frames=3, batch_size=2)
    val_metrics = val_loss(policy)
    assert set(val_metrics) == {
        "val_loss_actor",
        "val_action_mse",
        "val_video_mse",
        "val_torque_mse",
        "val_swap_image",
        "val_swap_state",
        "val_swap_torque",
    }
    assert val_metrics["val_torque_mse"] > 0.0
    for k in ("val_swap_image", "val_swap_state", "val_swap_torque"):
        assert val_metrics[k] > 0.0, f"{k} was zero"

    # 5. Flux3Adapter probe hooks (attention layout with future_torque, layer representations, training_losses)
    from lerobot.probes.adapters.flux3 import Flux3Adapter
    from lerobot.probes.utils import COMMAND_HISTORY_KEY, MOTOR_TORQUE_KEY

    adapter = Flux3Adapter(
        rt_policy,
        pre,
        post,
        torch.device("cpu"),
        SimpleNamespace(policy=cfg_tiny, env=SimpleNamespace(fps=30), dataset=SimpleNamespace(video_backend="pyav")),
    )
    probe_obs = {
        "history.observation.images.top": torch.rand(1, 2, 3, 64, 64),
        "observation.images.top": torch.rand(1, 3, 64, 64),
        "history.observation.images.wrist": torch.rand(1, 2, 3, 64, 64),
        "observation.images.wrist": torch.rand(1, 3, 64, 64),
        f"history.{OBS_STATE}": torch.randn(1, 3, 7),
        OBS_STATE: torch.randn(1, 7),
        f"probe_complementary.{MOTOR_TORQUE_KEY}": torch.randn(1, 4, 7),
        f"probe_complementary.{COMMAND_HISTORY_KEY}": torch.randn(1, 4, 7),
    }
    unnorm_1, norm_1, _ = adapter.predict_action_chunk(probe_obs, "build on the green board", subtask="push in tan 2x4")
    assert unnorm_1.shape == (60, 7) and norm_1.shape == (60, 7)

    attn_res = adapter.capture_attention(probe_obs, "build on the green board", layers=[0], subtask="push in tan 2x4")
    assert "future_torque" in attn_res.extras["column_segments"]
    assert len(attn_res.extras["column_segments"]["future_torque"]) == 60
    assert any(seg_name == "future_torque" for seg_name, _, _ in attn_res.encoder_segments)

    reps = adapter.capture_layer_representations(probe_obs, "build on the green board", subtask="push in tan 2x4")
    assert "action" in reps["action_expert"] and "state" in reps["encoder"]

    fut_trq = adapter._future_torque(str(val_root), 5)
    assert fut_trq.shape == (1, 60, 7)
    obj = adapter.training_losses(
        {
            "obs": probe_obs,
            "task": "build on the green board",
            "subtask": "push in tan 2x4",
            "gt_actions": torch.randn(60, 7),
            "dataset_root": None,
            "global_idx": 5,
        },
        flow_timesteps=torch.tensor([0.25, 0.75]),
        flow_noise_seed=123,
    )
    assert obj["loss_torque_flow"] is not None and obj["loss_torque_flow"] > 0.0
