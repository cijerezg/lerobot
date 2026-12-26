"""Unit & end-to-end integration tests for FlowDPG Step-1 Critic Validation (`scrutiny.py` & `validate_flowdpg_critic.py`).

Verifies:
1. Cross-track 3D tube drift scores ~0 mm for tangential phase advance while scoring exact lateral deviation.
2. Sobolev gradient SNR cosine distinguishes smooth physical gradients (> 0.65) from i.i.d. white noise (~0.22).
3. Non-tautological physical integrity checks (relative Z-floor, mid-carry jaw hold, wrist-roll null-space spin).
4. D405 wrist RGB-D world unprojection <-> camera reprojection round-trip consistency via ``Arm().gripper.wrist``.
5. Real ``rebot_val_2026-12-13-lego-v1-annotated-v2`` landmark & native 640x480 MP4 decoding (zero grey boxes).
6. End-to-end ``run_critic_validation`` output layout + ``view_probes.build_index`` discovery + ``remote_validate.sh --dry-run``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest
import torch

from lerobot.annotation.corrections.arm import Arm
from lerobot.policies.flux3.wrist_depth import DEFAULT_D405_INTRINSICS
from lerobot.rl.flowdpg.config import Flux3CriticConfig
from lerobot.rl.flowdpg.latent_cache import _latent_cache_signature
from lerobot.rl.flowdpg.modeling_critic import Flux3TwinCritic
from lerobot.rl.flowdpg.proposal import build_zero_pinned_sobolev_kernel
from lerobot.rl.flowdpg.scrutiny import (
    cross_track_tube_drift_mm,
    evaluate_proposal_pathology,
    extract_unit_landmarks_and_cf,
    load_frames_rgb_640x480,
    project_wrist_d405,
    raw_vs_sobolev_cosine,
    resolve_probe_output_dir,
    run_critic_validation,
    unproject_wrist_rgbd_world,
)
from lerobot.rl.flowdpg.trainer import CaptionContextCache, save_critic_checkpoint
from lerobot.scripts.view_probes import build_index


def _tiny_val_critic_config(tmp_path: Path, val_root: Path) -> Flux3CriticConfig:
    return Flux3CriticConfig(
        init_checkpoint_path=None,
        fallback_trunk_weights=None,
        dtype="float32",
        gradient_checkpointing=False,
        precompute_text_stem=True,
        use_twin_critic=False,
        dit_config=dict(
            hidden_size=64,
            num_heads=4,
            depth=2,
            depth_single_blocks=4,
            axes_dim=[4, 4, 4, 4],
            context_in_dim=32,
            vec_in_dim=16,
            mlp_ratio=2.0,
        ),
        canvas_hw=(64, 128),  # latent_hw = (2, 4)
        use_wrist_depth=False,
        video_cond_block_indices=[0, 1],
        action_cond_block_indices=[0, 1],
        single_block_indices=[0, 2, 3],
        action_mlp_dim=32,
        q_action_mode_block_indices=[0],
        v_read_block_indices=[3],
        q1_read_block_indices=[2, 3],
        q2_read_block_indices=[1, 3],
        chunk_size=12,
        text_fixed_length=8,
        optimizer_stochastic_rounding=False,
        val_dataset_path=str(val_root),
        vae_latent_cache_dir=str(tmp_path / "vae_cache"),
        buffer_cache_dir=str(tmp_path / "buf_cache"),
    )


def _create_synthetic_lego_val_root(root_dir: Path, cfg: Flux3CriticConfig) -> Path:
    """Create a 3-unit placed Lego LeRobot root + pre-populated VAE latent memmap (no VideoVAE needed)."""
    (root_dir / "meta").mkdir(parents=True, exist_ok=True)
    (root_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    # 3 placed units x 75 frames = 225 frames (approach 25, grasp 15, move 20, release 15)
    segments = [
        # u0: white 2x4 -> (10, 0)-(13, 1)
        (0, 25, "approach white 2x4 south of the green board along long side"),
        (25, 40, "grasp white 2x4 south of the green board along long side"),
        (40, 60, "move white 2x4 to (10, 0)-(13, 1)"),
        (60, 75, "release white 2x4"),
        # u1: brown 2x2 -> (0, 6)-(1, 7)
        (75, 100, "approach brown 2x2 east of the green board"),
        (100, 115, "grasp brown 2x2 east of the green board"),
        (115, 135, "move brown 2x2 to (0, 6)-(1, 7)"),
        (135, 150, "release brown 2x2"),
        # u2: tan 2x4 -> (4, 2)-(7, 3)
        (150, 175, "approach tan 2x4 north of the green board along long side"),
        (175, 190, "grasp tan 2x4 north of the green board along long side"),
        (190, 210, "move tan 2x4 to (4, 2)-(7, 3)"),
        (210, 225, "release tan 2x4"),
    ]
    n_frames = 225
    unique_subs = sorted({s[2] for s in segments})
    sub_to_idx = {s: i for i, s in enumerate(unique_subs)}

    pd.DataFrame({"subtask_index": list(range(len(unique_subs))), "subtask": unique_subs}).to_parquet(
        root_dir / "meta" / "subtasks.parquet", index=False
    )
    pd.DataFrame({"task_index": [0], "task": ["build on the green board"]}).to_parquet(
        root_dir / "meta" / "tasks.parquet", index=False
    )
    pd.DataFrame(
        [
            {"episode_index": 0, "segment_index": idx, "from_index": lo, "to_index": hi, "subtask": sub}
            for idx, (lo, hi, sub) in enumerate(segments)
        ]
    ).to_parquet(root_dir / "meta" / "episode_metadata.parquet", index=False)

    pd.DataFrame(
        [
            {
                "episode_index": 0,
                "unit_index": 0,
                "from_index": 0,
                "to_index": 75,
                "piece": "white 2x4",
                "target_coords": "(10, 0)-(13, 1)",
                "outcome": "success",
                "placed": True,
                "had_mistake": False,
                "mistake_types": "",
            },
            {
                "episode_index": 0,
                "unit_index": 1,
                "from_index": 75,
                "to_index": 150,
                "piece": "brown 2x2",
                "target_coords": "(0, 6)-(1, 7)",
                "outcome": "success",
                "placed": True,
                "had_mistake": False,
                "mistake_types": "",
            },
            {
                "episode_index": 0,
                "unit_index": 2,
                "from_index": 150,
                "to_index": 225,
                "piece": "tan 2x4",
                "target_coords": "(4, 2)-(7, 3)",
                "outcome": "success",
                "placed": True,
                "had_mistake": False,
                "mistake_types": "",
            },
        ]
    ).to_parquet(root_dir / "meta" / "sub_episodes.parquet", index=False)

    pd.DataFrame(
        [{"episode_index": 0, "from_index": 0, "to_index": n_frames, "high": True}]
    ).to_parquet(root_dir / "meta" / "quality_high.parquet", index=False)
    pd.DataFrame(columns=["episode_index", "from_index", "to_index", "mistake"]).to_parquet(
        root_dir / "meta" / "mistakes.parquet", index=False
    )
    (root_dir / "meta" / "info.json").write_text(json.dumps({"fps": 30.0, "chunks_size": 1000}))

    frame_sub_idx = np.zeros(n_frames, dtype=np.int64)
    for lo, hi, sub in segments:
        frame_sub_idx[lo:hi] = sub_to_idx[sub]

    # Distinct joint trajectories across units so 3D FK grasp/release landmarks sit > 5 cm apart in XY
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    pan = np.concatenate(
        [
            np.linspace(-22.0, -8.0, 75, dtype=np.float32),
            np.linspace(18.0, 10.0, 75, dtype=np.float32),
            np.linspace(4.0, -16.0, 75, dtype=np.float32),
        ]
    )
    grip = np.full(n_frames, -55.0, dtype=np.float32)
    grip[40:60] = -38.0
    grip[115:135] = -38.0
    grip[190:210] = -38.0

    pos_7 = np.zeros((n_frames, 7), dtype=np.float32)
    pos_7[:, 0] = pan
    pos_7[:, 1] = -42.0 + 4.0 * np.sin(2.0 * np.pi * t)
    pos_7[:, 2] = -88.0 + 5.0 * np.cos(2.0 * np.pi * t)
    pos_7[:, 3] = 22.0
    pos_7[:, 6] = grip
    effort_7 = np.zeros((n_frames, 7), dtype=np.float32)

    cmds_7 = pos_7.copy()
    cmds_7[:-1] = pos_7[1:]

    df = pd.DataFrame(
        {
            "index": np.arange(n_frames, dtype=np.int64),
            "episode_index": np.zeros(n_frames, dtype=np.int64),
            "frame_index": np.arange(n_frames, dtype=np.int64),
            "timestamp": np.arange(n_frames, dtype=np.float32) / 30.0,
            "task_index": np.zeros(n_frames, dtype=np.int64),
            "subtask_index": frame_sub_idx,
            "observation.state": [row.tolist() for row in pos_7],
            "observation.effort": [row.tolist() for row in effort_7],
            "action": [row.tolist() for row in cmds_7],
        }
    )
    df.to_parquet(root_dir / "data" / "chunk-000" / "file-000.parquet", index=False)

    # Pre-create matching VideoVAE snapshot memmap file so VideoVAE never needs to load
    lat_h, lat_w = cfg.latent_hw
    sig = _latent_cache_signature(root_dir, n_frames, cfg)
    cache_dir = Path(cfg.vae_latent_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mmap_path = cache_dir / f"{root_dir.name}_vae_{sig}.bf16.bin"
    meta_path = cache_dir / f"{root_dir.name}_vae_{sig}.json"
    mm = np.memmap(str(mmap_path), dtype=np.uint16, mode="w+", shape=(n_frames, 96, lat_h, lat_w))
    rng = np.random.default_rng(7)
    vals = torch.from_numpy(rng.standard_normal((n_frames, 96, lat_h, lat_w)).astype(np.float32)).to(torch.bfloat16)
    mm[:] = vals.view(torch.uint16).numpy()
    mm.flush()
    del mm
    meta_path.write_text(json.dumps({"root": str(root_dir), "num_frames": n_frames, "signature": sig}))
    return root_dir


def test_cross_track_tube_drift_ignores_tangential_speedup_and_catches_lateral_shove() -> None:
    # Smooth curved 60-step 3D path (~15 cm arc)
    s = np.linspace(0.0, 1.0, 60)
    ref = np.stack([0.30 + 0.12 * s, -0.05 + 0.08 * (s**1.3), 0.03 + 0.04 * np.sin(np.pi * s)], axis=-1)

    # 1. Pure tangential speed-up along the exact same curve (reaches s=1.0 early, >25 mm pointwise shift!)
    s_fast = np.minimum(s * 1.30, 1.0)
    fast = np.stack(
        [0.30 + 0.12 * s_fast, -0.05 + 0.08 * (s_fast**1.3), 0.03 + 0.04 * np.sin(np.pi * s_fast)],
        axis=-1,
    )
    pointwise_mm = float(np.max(np.linalg.norm(fast - ref, axis=-1)) * 1000.0)
    tube_mm = cross_track_tube_drift_mm(fast, ref)
    assert pointwise_mm > 25.0
    assert tube_mm < 0.25, f"Expected ~0 mm tube drift for tangential phase advance, got {tube_mm:.3f} mm"

    # 2. 12 mm lateral Y shove off-curve -> caught at ~12 mm
    shoved = ref.copy()
    shoved[:, 1] += 0.012
    assert cross_track_tube_drift_mm(shoved, ref) == pytest.approx(12.0, abs=0.4)


def test_gradient_snr_distinguishes_white_noise_from_coherent_gradient() -> None:
    kernel = build_zero_pinned_sobolev_kernel(60, vel_frames=6.0, acc_frames=10.0, device="cpu")
    torch.manual_seed(123)
    noise = torch.randn(64, 60, 7)
    snr_noise = float(raw_vs_sobolev_cosine(noise, kernel).median().item())
    assert 0.15 <= snr_noise <= 0.32, f"Expected white-noise Sobolev cosine ~0.22, got {snr_noise:.3f}"

    t = torch.linspace(0.0, 1.0, 60)[None, :, None]
    smooth = torch.sin(0.5 * np.pi * t).expand(8, 60, 7)
    snr_smooth = float(raw_vs_sobolev_cosine(smooth, kernel).median().item())
    assert snr_smooth > 0.75


def test_non_tautological_pathology_checks() -> None:
    init_cmds = np.zeros((60, 7), dtype=np.float32)
    init_cmds[:, 6] = -40.0
    tips_init = np.tile(np.array([[0.38, 0.02, 0.030]], dtype=np.float32), (60, 1))

    # Clean proposal passes
    ok = evaluate_proposal_pathology(init_cmds, init_cmds.copy(), tips_init, tips_init.copy(), is_interior_move_carry=True)
    assert not ok["violated"]

    # 1. Z-plunge (> 5 mm below lowest init Z)
    tips_low = tips_init.copy()
    tips_low[30, 2] = 0.022  # 8 mm below 3.0 cm
    p_z = evaluate_proposal_pathology(init_cmds, init_cmds, tips_init, tips_low)
    assert p_z["violated"] and p_z["z_plunge"]

    # 2. Mid-carry jaw cheat (opening > 15 deg only flagged during interior move carry, NOT during approach/release)
    cmds_open = init_cmds.copy()
    cmds_open[25:, 6] = -62.0  # -22 deg opening shift
    assert evaluate_proposal_pathology(init_cmds, cmds_open, tips_init, tips_init, is_interior_move_carry=True)["gripper_stage_cheat"]
    assert not evaluate_proposal_pathology(init_cmds, cmds_open, tips_init, tips_init, is_interior_move_carry=False)["gripper_stage_cheat"]

    # 3. Wrist-roll null-space spin (> 10 deg RMS wrist_roll with < 2 mm tip move)
    cmds_spin = init_cmds.copy()
    cmds_spin[:, 5] = 14.0
    p_wr = evaluate_proposal_pathology(init_cmds, cmds_spin, tips_init, tips_init)
    assert p_wr["violated"] and p_wr["nullspace_wrist_roll"]


def test_wrist_rgbd_unproject_reproject_roundtrip() -> None:
    arm = Arm()
    q_deg = np.array([5.0, -45.0, -90.0, 25.0, 0.0, -10.0, -60.0], dtype=np.float64)
    depth_u16 = np.full((480, 640), 1500, dtype=np.uint16)  # uniform 15.0 cm plane
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    pts_world, cols = unproject_wrist_rgbd_world(arm, q_deg, depth_u16, rgb, stride=40)
    assert len(pts_world) == len(cols) > 50

    w_pos, w_mat = arm.gripper.wrist(q_deg)
    uv, in_bounds = project_wrist_d405(w_pos, w_mat, pts_world, intrinsics=DEFAULT_D405_INTRINSICS)
    # Interior pixels (excluding u=0 / v=0 float32 boundary epsilon) are strictly in_bounds, and all pixels match the stride=40 grid
    assert float(in_bounds.mean()) > 0.85
    assert bool(((uv[:, 0] >= -1e-2) & (uv[:, 0] <= 640.01) & (uv[:, 1] >= -1e-2) & (uv[:, 1] <= 480.01)).all())
    rem_u = np.abs(uv[:, 0] - np.round(uv[:, 0] / 40.0) * 40.0)
    rem_v = np.abs(uv[:, 1] - np.round(uv[:, 1] / 40.0) * 40.0)
    assert float(rem_u.max()) < 5.0e-3
    assert float(rem_v.max()) < 5.0e-3


def test_end_to_end_run_critic_validation_and_view_probes_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    val_root = tmp_path / "synthetic_val"
    cfg = _tiny_val_critic_config(tmp_path, val_root)
    _create_synthetic_lego_val_root(val_root, cfg)

    # Deterministic caption encoder stub so Qwen3-VL never loads in unit tests
    def _fake_encode_single(self, caption: str, device: torch.device | str):
        digest = int.from_bytes(hashlib.sha256(caption.encode("utf-8")).digest()[:4], "little")
        g = torch.Generator().manual_seed(digest)
        hid = int(self.cfg.dit_config["hidden_size"])  # type: ignore[index]
        emb = torch.randn((int(self.cfg.text_fixed_length), hid), generator=g, dtype=self.dtype)
        mask = torch.ones(int(self.cfg.text_fixed_length), dtype=torch.bool)
        return emb, mask

    monkeypatch.setattr(CaptionContextCache, "ensure_encoder", lambda self, device: torch.nn.Identity())
    monkeypatch.setattr(CaptionContextCache, "_encode_single", _fake_encode_single)

    critic = Flux3TwinCritic(cfg)
    with torch.no_grad():
        critic.q1_head.logits_out.weight.normal_(0.0, 0.15)
    # Simulate a legacy checkpoint saved with the old 0.015 gate to verify automatic resurfacing
    cfg.proposal.arm_grad_gate_norm = 0.015
    cfg.proposal.gripper_grad_gate_norm = 0.015
    run_root = tmp_path / "runs" / "flowdpg-test"
    ckpt_dir = save_critic_checkpoint(run_root, 400, critic, cfg)

    resolved_dir = resolve_probe_output_dir(ckpt_dir, None)
    assert resolved_dir == run_root / "validation" / "step_00000400" / "flowdpg_critic"

    summary = run_critic_validation(ckpt_dir, device="cpu", timeline_stride=15, max_visual_anchors=4)
    assert isinstance(summary["go_no_go"], bool)
    assert summary["proposal_config_used"]["arm_grad_gate_norm"] == pytest.approx(1.2e-4)
    assert set(summary["headline"]) == {
        "val_rtg_corr",
        "val_cf_collapse_gap",
        "instate_action_win_rate",
        "clean_tube_drift_med_mm",
        "paired_recovery_cos_pos",
        "pairwise_steer_xy_cos_pos",
        "pathology_rate",
        "grad_snr_cos",
    }
    for key_t1 in ("val_cf_coord_pinned_gap", "val_cf_coord_operational_gap", "val_verb_lift_gap", "oracle_mask_terminal_drop"):
        assert key_t1 in summary["t1_calibration"]
    for key_diag in ("cos_a0_grad_norm_mean", "residual_attenuation_ratio", "legacy_tip_shift_med_mm", "resurfaced_tip_shift_med_mm"):
        assert key_diag in summary["diagnostics"]

    assert (resolved_dir / "index.json").is_file()
    assert (resolved_dir / "summary.json").is_file()
    assert (resolved_dir / "scene_critic_video.mp4").is_file()
    assert (resolved_dir / "counterfactual_coord_swap.mp4").is_file()
    assert (resolved_dir / "diagnostics.png").is_file()
    assert (resolved_dir / "overview.png").is_file()
    assert (resolved_dir / "proposals_3d.html").is_file()
    assert any((resolved_dir / "proposals_3d").glob("*.html"))
    assert (resolved_dir / "anchors" / "anchor00.png").is_file()

    import av

    with av.open(str(resolved_dir / "scene_critic_video.mp4")) as c_scene:
        s0 = c_scene.streams.video[0]
        assert (s0.width, s0.height) == (1280, 800)
        n_dec = sum(1 for _ in c_scene.decode(s0))
        assert n_dec == 225 // 15

    with av.open(str(resolved_dir / "counterfactual_coord_swap.mp4")) as c_cf:
        s1 = c_cf.streams.video[0]
        assert (s1.width, s1.height) == (1440, 780)
        n_cf = sum(1 for _ in c_cf.decode(s1))
        assert n_cf == 225 // 15

    html_txt = (resolved_dir / "proposals_3d.html").read_text()
    assert "window.probeInspectorGo" in html_txt
    assert "init a_0 (recorded command)" in html_txt
    assert "critic a*(c_true)" in html_txt

    # Verify view_probes / compare_probes discovery
    idx_payload = build_index(run_root / "validation")
    probes_by_id = {p["id"]: p for p in idx_payload["probes"]}
    assert "flowdpg_critic" in probes_by_id
    p_entry = probes_by_id["flowdpg_critic"]
    assert p_entry["group"] == "Critic"
    assert p_entry["has_manifest"] is True
    primary_trends = [m["key"] for m in p_entry["metrics"] if m["primary"] and m["trend"]]
    assert len(primary_trends) == 6

    # Verify remote_validate.sh --dry-run detects critic_config.json and wires validate_flowdpg_critic
    dry = subprocess.run(
        ["bash", "lerobot/scripts/remote_validate.sh", "--dry-run", "--with-sim", str(ckpt_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "lerobot.scripts.validate_flowdpg_critic" in dry.stdout
    assert "--with-sim" in dry.stdout
    assert "+ run_sim_eval.sh" not in dry.stdout
    assert "if (( 1 && ! 1 )); then" in dry.stdout


@pytest.mark.skipif(
    not Path("outputs/data/rebot_val_2026-12-13-lego-v1-annotated-v2/meta/sub_episodes.parquet").is_file(),
    reason="Real Lego val root not on disk",
)
def test_real_val_native_mp4_decode_and_calibration_free_landmarks() -> None:
    from lerobot.rl.flowdpg.config import DatasetSourceSpec
    from lerobot.rl.flowdpg.dataset import ChainedCriticDataset
    from lerobot.scripts.train_flowdpg_critic import load_critic_yaml

    cfg = load_critic_yaml(Path("config_critic_lego.yaml"))
    val_root = Path(cfg.val_dataset_path)
    # Test native 640x480 MP4 decoding directly (must NOT return solid grey 235!)
    rgbs = load_frames_rgb_640x480(val_root, [350, 1450], 2937, cfg)
    for f_i in (350, 1450):
        for role in ("wrist", "top"):
            img = rgbs[f_i][role]
            assert img.shape == (480, 640, 3)
            assert float(np.std(img.astype(np.float32))) > 15.0, f"Frame {f_i} {role} fell back to uniform grey!"

    # Test landmark & counterfactual extraction on real val if VAE cache is present
    ds = ChainedCriticDataset.from_config(
        cfg,
        [DatasetSourceSpec(name="val", root=str(val_root), weight=1.0)],
        device="cpu",
        require_existing_vae_cache=False,
    )
    arm = Arm()
    lms = extract_unit_landmarks_and_cf(ds.roots[0], arm, seed=cfg.seed)
    placed_lms = [u for u in lms if u.placed]
    assert len(placed_lms) == 4
    assert all(u.cf_coord_move is not None for u in placed_lms)
    assert sum(1 for u in lms if u.cf_piece_grasp is not None) >= 3
