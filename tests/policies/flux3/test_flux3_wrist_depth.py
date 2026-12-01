"""Tests for FLUX 3 near-field tool-frame wrist depth tokens, DiT wiring, save/reload, and causal PNG cache."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from safetensors.torch import save_file
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.optim.schedulers import FrozenWarmupConstantSchedulerConfig
from lerobot.policies.flux3 import Flux3Config, Flux3Policy
from lerobot.policies.flux3.wrist_depth import (
    WRIST_DEPTH_GRID,
    fine_tool_grid,
    fold_wrist_depth_tokens,
    wrist_depth_feature_dim,
    wrist_depth_ids,
    wrist_depth_observation_key,
)
from lerobot.rl.flux3.inference import Flux3RuntimePolicy
from lerobot.rl.flux3.wrist_depth_data import load_causal_wrist_depth_png, load_or_build_root_depth_cache
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.policies.flux3.helpers import TINY_DIT, TaskVideoVAE


def _two_cam_config(**overrides) -> Flux3Config:
    inputs = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(21,)),
    }
    outputs = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    kwargs = {
        "input_features": inputs,
        "output_features": outputs,
        "camera_keys": ["observation.images.top", "observation.images.wrist"],
        "camera_layout": "side_by_side",
        "canvas_hw": (64, 128),  # 2x4 latent grid -> 2x2 per camera
        "n_obs_steps": 3,
        "history_snapshots": 3,
        "obs_stride": 30,
        "chunk_size": 20,
        "n_action_steps": 20,
        "future_video_stride": 2,
        "action_representation": "anchor",
        "delta_absolute_dims": [-1],
        "text_fixed_length": 16,
        "dit_config": TINY_DIT,
        "dtype": torch.float32,
        "video_vae_id": None,
        "device": "cpu",
        "caption_dropout": 0.0,
        "conditioning_noise_max": 0.0,
        "wrist_depth_dropout": 0.0,
        "normalization_stats": {
            "state": {"q01": [-2.0] * 21, "q99": [2.0] * 21},
            "action": {"q01": [[-1.0] * 7 for _ in range(20)], "q99": [[1.0] * 7 for _ in range(20)]},
        },
    }
    kwargs.update(overrides)
    return Flux3Config(**kwargs)


@pytest.fixture
def patch_vae(monkeypatch):
    monkeypatch.setattr(Flux3Policy, "_build_video_vae", lambda self, config: TaskVideoVAE())


def test_52x52_to_13x13_fold_resolves_8mm_nut_and_gates_far_depth():
    # Full-scale 480x640 D405 frame on a 416x832 canvas (13x13 wrist tokens, 52x52 fine sub-patches).
    depth = torch.zeros((2, 480, 640), dtype=torch.uint16)
    # Sample 0: flat table at 110 mm (1100 units), with an 8mm x 4mm nut at 106 mm (1060 units)
    # inside wrist cell (r=6, c=6), top-left fine sub-patch (fine_r=24, fine_c=24).
    vv, uu = torch.meshgrid(torch.arange(480), torch.arange(640), indexing="ij")
    nut_subpatch = (((vv * 52) // 480) == 24) & (((uu * 52) // 640) == 24)
    depth[0] = torch.where(nut_subpatch, 1060, 1100).to(torch.uint16)
    # Sample 1: far background at 450 mm (> 250 mm gate) -> must be completely masked to zero.
    depth[1] = 4500

    grid = fine_tool_grid(depth, coarse_hw=(13, 13), subgrid=4, z_min_m=0.04, z_max_m=0.25)
    assert grid.shape == (2, 52, 52, 4)
    assert torch.all(grid[1] == 0.0)

    tokens = fold_wrist_depth_tokens(grid, coarse_hw=(13, 13), subgrid=4)
    assert tokens.shape == (2, 169, wrist_depth_feature_dim(4))
    assert tokens.shape[-1] == 116
    assert torch.all(tokens[1] == 0.0)

    # Cell (6, 6) = token 6 * 13 + 6 = 84. Its 16 sub-patches occupy the last 64 dims (16 x 4).
    cell_84_relief = tokens[0, 6 * 13 + 6, 52:].view(16, 4)
    # Sub-patch 0 (top-left of cell 6,6) holds the 4 mm raised nut; sub-patch 1 (adjacent on same row) is table.
    dz_nut = float(cell_84_relief[0, 2].item())
    dz_adj_table = float(cell_84_relief[1, 2].item())
    assert abs(dz_nut - dz_adj_table) > 0.32


def test_wrist_depth_rope_ids_match_wrist_rgb_columns():
    cfg = _two_cam_config(canvas_hw=(416, 832), use_wrist_depth=True)
    ids = wrist_depth_ids(cfg, batch_size=2, device=torch.device("cpu"))
    assert ids.shape == (2, 169, 4)
    # t = 0, h = 0..12, w = 13..25 (right half = wrist), l = 1
    assert torch.all(ids[:, :, 0] == 0)
    assert torch.all(ids[:, :, 3] == 1)
    assert int(ids[0, :, 1].min()) == 0 and int(ids[0, :, 1].max()) == 12
    assert int(ids[0, :, 2].min()) == 13 and int(ids[0, :, 2].max()) == 25
    # First row spans w = 13..25 at h = 0 (row-major, matching prc_vid / _camera_patches).
    assert ids[0, :13, 2].tolist() == list(range(13, 26))
    assert ids[0, :13, 1].tolist() == [0] * 13


def test_zero_init_equivalence_frozen_head_calibration_and_checkpoint_roundtrip(
    fake_text_encoder, patch_vae, tmp_path: Path
):
    torch.manual_seed(7)
    cfg_base = _two_cam_config(use_wrist_depth=False)
    policy_base = Flux3Policy(cfg_base)

    # Save trunk-like weights without depth_head, then load into a depth-enabled policy.
    trunk_file = tmp_path / "base_trunk.safetensors"
    save_file({k.removeprefix("dit."): v for k, v in policy_base.state_dict().items()}, str(trunk_file))

    cfg_depth = _two_cam_config(use_wrist_depth=True, trunk_weights=str(trunk_file))
    policy_depth = Flux3Policy(cfg_depth)
    # Copy exact action/state fresh heads from policy_base so the ONLY difference is depth_head.
    with torch.no_grad():
        for name, p in policy_base.dit.named_parameters():
            dict(policy_depth.dit.named_parameters())[name].copy_(p)

    # Verify depth_head is in the high-LR heads group and stays trainable when backbone is frozen.
    groups = policy_depth.get_optim_params()
    assert len(groups) == 2
    head_param_ptrs = {p.data_ptr() for p in groups[1]["params"]}
    for p in policy_depth.dit.depth_head.parameters():
        assert p.data_ptr() in head_param_ptrs

    used_t = cfg_depth.n_obs_steps + len(range(0, cfg_depth.chunk_size, cfg_depth.future_video_stride))
    depth_raw = torch.full((2, 64, 64), 1000.0)  # 100 mm
    batch = {
        "task": ["The task is to tidy. The current step is grasp nut. No mistakes are made. The speed is fast."] * 2,
        "observation.images.top": torch.rand(2, used_t, 3, 64, 64),
        "observation.images.wrist": torch.rand(2, used_t, 3, 64, 64),
        OBS_STATE: torch.zeros(2, 3, 21),
        ACTION: torch.zeros(2, 20, 7),
        wrist_depth_observation_key(cfg_depth): depth_raw,
    }

    # Small-gain Xavier on depth_head.out_layer avoids LayerNorm(0) singularity and reads depth immediately.
    noise_a = torch.randn(2, 7, 20)
    noise_v = torch.randn(2, 96, 3, 2, 4)
    obs_batch = {k: (v[:, :3] if k.startswith("observation.images.") else v) for k, v in batch.items() if k != ACTION}
    assert 0.0 < float(policy_depth.dit.depth_head.out_layer.weight.abs().max()) < 0.05

    # Freeze trunk, run 2 optimizer steps on heads only -> both depth_head layers get gradients on step 0,
    # while trunk stays frozen.
    policy_depth.set_backbone_frozen(True)
    policy_depth.train()
    trunk_before = policy_depth.dit.single_blocks[0].q_proj.weight.detach().clone()
    in_before = policy_depth.dit.depth_head.in_layer.weight.detach().clone()
    opt = torch.optim.AdamW([p for p in policy_depth.parameters() if p.requires_grad], lr=1e-2)
    opt.zero_grad()
    loss, _ = policy_depth.forward(batch)
    loss.backward()
    assert policy_depth.dit.depth_head.in_layer.weight.grad.abs().max() > 0
    assert policy_depth.dit.depth_head.out_layer.weight.grad.abs().max() > 0
    opt.step()
    assert torch.equal(policy_depth.dit.single_blocks[0].q_proj.weight, trunk_before)
    assert not torch.equal(policy_depth.dit.depth_head.in_layer.weight, in_before)

    # Now swapping depth changes Flux3RuntimePolicy action predictions.
    save_dir = tmp_path / "ckpt"
    policy_depth.save_pretrained(save_dir)
    rt_policy = Flux3RuntimePolicy.from_pretrained(save_dir, config=_two_cam_config(use_wrist_depth=True))
    obs_near = dict(obs_batch)
    obs_far = {**obs_batch, wrist_depth_observation_key(cfg_depth): torch.full((2, 64, 64), 4000.0)}
    act_near = rt_policy.predict_action_chunk(obs_near, noise=noise_a, video_noise=noise_v)
    act_far = rt_policy.predict_action_chunk(obs_far, noise=noise_a, video_noise=noise_v)
    assert not torch.allclose(act_near, act_far, atol=1e-6)


def test_causal_wrist_depth_cache_handles_strided_phase_offset(tmp_path: Path):
    root = tmp_path / "synthetic_root"
    (root / "data" / "chunk-000").mkdir(parents=True)
    ep_dir = root / "depth" / "wrist.depth" / "episode-000000"
    ep_dir.mkdir(parents=True)

    # Episode with 7 frames (0..6), depth recorded at phase-shifted 10 Hz frames 1 and 4.
    df = pd.DataFrame(
        {
            "index": list(range(7)),
            "episode_index": [0] * 7,
            "frame_index": list(range(7)),
        }
    )
    df.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    cv2.imwrite(str(ep_dir / "frame-000001.png"), np.full((480, 640), 900, dtype=np.uint16))
    cv2.imwrite(str(ep_dir / "frame-000004.png"), np.full((480, 640), 1400, dtype=np.uint16))

    cfg = _two_cam_config(canvas_hw=(416, 832), use_wrist_depth=True)
    grids, frame_to_row = load_or_build_root_depth_cache(
        root, cfg, cache_dir=tmp_path / "cache", device="cpu"
    )
    assert grids.shape == (2, 52, 52, 4)
    # Frame 0 holds frame-000001 (row 0); frames 1..3 -> row 0; frames 4..6 -> row 1 (never peeks ahead to 4!).
    assert frame_to_row.tolist() == [0, 0, 0, 0, 1, 1, 1]

    # Arbitrary non-multiple-of-3 probe frame 3 resolves causally to frame-000001 (900).
    raw_3 = load_causal_wrist_depth_png(root, 0, 3)
    assert int(raw_3[0, 0]) == 900
    raw_5 = load_causal_wrist_depth_png(root, 0, 5)
    assert int(raw_5[0, 0]) == 1400


def test_two_stage_head_soft_rewarm_schedule():
    p_trunk = torch.nn.Parameter(torch.zeros(1))
    p_heads = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [p_trunk], "lr": 5e-5}, {"params": [p_heads], "lr": 2e-4}])
    sched = FrozenWarmupConstantSchedulerConfig(
        freeze_steps=200,
        warmup_steps_heads=20,
        num_warmup_steps=50,
        post_freeze_heads_scale=0.25,
        cooldown_steps=200,
    ).build(opt, num_training_steps=1400)

    lrs = []
    for _ in range(1400):
        lrs.append((opt.param_groups[0]["lr"], opt.param_groups[1]["lr"]))
        sched.step()

    # Step 0..200: trunk frozen at 0, heads warm up over 20 steps to 2e-4.
    assert lrs[0][0] == 0.0 and lrs[200][0] == 0.0
    assert abs(lrs[20][1] - 2e-4) < 1e-9 and abs(lrs[200][1] - 2e-4) < 1e-9
    # Step 201..250: both trunk and heads soft-warmup together from 1e-6 -> 5e-5!
    assert abs(lrs[201][0] - 1e-6) < 1e-10 and abs(lrs[201][1] - 1e-6) < 1e-10
    assert abs(lrs[250][0] - 5e-5) < 1e-10 and abs(lrs[250][1] - 5e-5) < 1e-10
    # Step 250..1200: unified 5e-5, then linear cooldown to 0.
    assert abs(lrs[1000][0] - 5e-5) < 1e-10 and abs(lrs[1000][1] - 5e-5) < 1e-10
    assert lrs[1399][0] < 5e-7 and lrs[1399][1] < 5e-7

