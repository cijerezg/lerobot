"""CPU unit tests for FlowDPG Step 1 (Proposal C — 3.21B online / 3.71B w/ EMA Single-Critic IQL):
Chained Episodes, Negative Stage Rewards, Pre-Folded Text Stem Equivalence, Dual-Format Pretrained
Checkpoint Loading, Mid-Chunk Autograd Masking, Sobolev Action Proposals, and <4B Parameter Budget."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from lerobot.policies.flux3.f3.transformer import (
    Attention,
    JointSingleSeq,
    JointSingleSeqParams,
    ModeBlock,
    SingleStreamBlock,
)
from lerobot.rl.flowdpg.config import Flux3CriticConfig
from lerobot.rl.flowdpg.episodes import (
    compute_root_transitions,
    render_critic_caption,
    strip_approach_grasp_suffix,
)
from lerobot.rl.flowdpg.modeling_critic import (
    Flux3TextStem,
    Flux3TwinCritic,
    _resolve_dit_params,
    hl_gauss_target,
    pack_cached_video_snapshots,
    pack_state_conditioning,
    pack_text_context,
    smooth_expectile_weights,
    value_bin_centers,
)
from lerobot.rl.flowdpg.proposal import (
    commands_to_normalized_anchor_chunk,
    propose_improved_actions,
)
from lerobot.rl.flowdpg.trainer import (
    CaptionContextCache,
    build_critic_optimizer,
    compute_critic_microbatch_loss,
    load_critic_checkpoint,
    save_critic_checkpoint,
)
from lerobot.rl.flux3 import windows
from lerobot.scripts.train_flowdpg_critic import load_critic_yaml


def _tiny_critic_config(**overrides) -> Flux3CriticConfig:
    base = dict(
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
        canvas_hw=(64, 128),  # latent_hw = (2, 4) -> 8 tokens per snapshot x 3 = 24 video_cond tokens
        use_wrist_depth=True,
        wrist_depth_mode="rope_stem",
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
        micro_batch_size=4,
        gradient_accumulation_steps=1,
    )
    base.update(overrides)
    return Flux3CriticConfig(**base)


def _dummy_obs_inputs(cfg: Flux3CriticConfig, batch_size: int = 3) -> dict[str, torch.Tensor]:
    lat_h, lat_w = cfg.latent_hw
    t_snap = len(cfg.image_offsets_frames)
    vae_snaps = torch.randn((batch_size, t_snap, 96, lat_h, lat_w), dtype=torch.float32)
    vid = pack_cached_video_snapshots(vae_snaps, fps=cfg.fps, image_offsets_frames=cfg.image_offsets_frames)

    st_win = torch.randn((batch_size, len(cfg.obs_offsets_frames), cfg.state_dim), dtype=torch.float32)
    st = pack_state_conditioning(
        st_win,
        fps=cfg.fps,
        obs_offsets_frames=cfg.obs_offsets_frames,
        split_state_tokens=cfg.split_state_tokens,
        split_state_groups=cfg.split_state_groups,
        action_scale=cfg.action_scale,
    )

    txt_dim = int(cfg.dit_config["hidden_size" if cfg.precompute_text_stem else "context_in_dim"])  # type: ignore[index]
    ctx_raw = torch.randn((batch_size, int(cfg.text_fixed_length), txt_dim), dtype=torch.float32)
    ctx_raw[0, -2:] = 0.0  # Exercise variable-length padding mask path
    txt = pack_text_context(ctx_raw)

    out = {**txt, **vid, **st}
    if cfg.use_wrist_depth:
        from lerobot.policies.flux3.wrist_depth import wrist_depth_ids, wrist_depth_pointmap_tokens
        from lerobot.rl.flowdpg.dataset import _DepthIdsCfgShim

        ch, cw, _ = cfg.wrist_coarse_hw
        t_d = len(cfg.wrist_depth_offsets_frames)
        raw_d = torch.randint(500, 1800, (batch_size, t_d, ch * 32, cw * 32), dtype=torch.int32)
        d_tok = wrist_depth_pointmap_tokens(raw_d, coarse_hw=(ch, cw), n_depth_steps=t_d)
        d_ids = wrist_depth_ids(_DepthIdsCfgShim(cfg), batch_size, torch.device("cpu"))  # type: ignore[arg-type]
        out["x_depth_cond"] = d_tok
        out["x_depth_cond_ids"] = d_ids
    return out


def test_proposal_c_parameter_budget_strictly_under_4b() -> None:
    cfg = load_critic_yaml(Path("config_critic_lego.yaml"))
    assert cfg.precompute_text_stem is True
    assert cfg.use_twin_critic is False
    with torch.device("meta"):
        critic = Flux3TwinCritic(cfg)
        critic.apply_permanent_freeze()

    total_with_ema = sum(p.numel() for p in critic.parameters())
    online_only = sum(
        p.numel()
        for name, p in critic.named_parameters()
        if not name.startswith(("target_v_head.", "target_q1_head.", "target_q2_head."))
    )
    phase2_actor_coresident = sum(
        p.numel()
        for name, p in critic.named_parameters()
        if name.startswith(("trunk.", "q1_head."))
    )
    assert total_with_ema < 4_000_000_000, f"Expected <4B total (w/ EMA), got {total_with_ema:,d}"
    assert 3_150_000_000 <= online_only <= 3_300_000_000, f"Expected ~3.21B online, got {online_only:,d}"
    assert phase2_actor_coresident <= 3_150_000_000, f"Expected ~3.09B Phase-2 co-resident, got {phase2_actor_coresident:,d}"


def test_prefolded_text_stem_is_bit_identical_to_in_trunk_text_stem(tmp_path: Path) -> None:
    params = JointSingleSeqParams(
        in_channels={"video": 96, "video_cond": 96, "action_prediction": 7, "action_prediction_cond": 7},
        sequence={
            "x_video": "video",
            "x_video_cond": "video_cond",
            "x_action_prediction": "action_prediction",
            "x_action_prediction_cond": "action_prediction_cond",
        },
        hidden_size=64,
        num_heads=4,
        depth=2,
        depth_single_blocks=4,
        axes_dim=[4, 4, 4, 4],
        context_in_dim=32,
        vec_in_dim=16,
        mlp_ratio=2.0,
        split_cond_groups={"action_prediction_cond": 2},
    )
    ref_dit = JointSingleSeq(params)
    ckpt = tmp_path / "base.safetensors"
    save_file({k: v.contiguous() for k, v in ref_dit.state_dict().items()}, str(ckpt))

    cfg_inline = _tiny_critic_config(use_wrist_depth=False, precompute_text_stem=False)
    cfg_folded = _tiny_critic_config(use_wrist_depth=False, precompute_text_stem=True)

    c_inline = Flux3TwinCritic(cfg_inline).eval()
    c_folded = Flux3TwinCritic(cfg_folded).eval()
    c_inline.load_pretrained_flux3(ckpt)
    c_folded.load_pretrained_flux3(ckpt)

    t_stem = Flux3TextStem(_resolve_dit_params(cfg_folded)).eval()
    t_stem.load_from_flux3_checkpoint(ckpt)

    obs_inline = _dummy_obs_inputs(cfg_inline, batch_size=2)
    with torch.no_grad():
        folded_ctx = t_stem(obs_inline["ctx"], ctx_ids=obs_inline["ctx_ids"], ctx_mask=obs_inline["ctx_mask"])
        obs_folded = {**obs_inline, "ctx": folded_ctx}
        mem_inline = c_inline.observe(obs_inline)
        mem_folded = c_folded.observe(obs_folded)
    assert torch.allclose(mem_inline.tokens, mem_folded.tokens, atol=1e-6)


def test_causal_caption_omits_quality_mistake_speed_motion() -> None:
    cap = render_critic_caption("build on the green board", "move white 2x2 to (14, 0)-(15, 1)")
    assert cap == "The task is to build on the green board. The current step is move white 2x2 to (14, 0)-(15, 1)."
    for forbidden in ("mistake", "Mistake", "quality", "speed", "motion"):
        assert forbidden not in cap

    assert (
        strip_approach_grasp_suffix("approach brown 2x2 west of the green board along short side")
        == "approach brown 2x2"
    )
    assert strip_approach_grasp_suffix("grasp white 2x4 along long side") == "grasp white 2x4"
    assert (
        strip_approach_grasp_suffix("move brown 2x2 to (14, 0)-(15, 1) on top of white 2x2")
        == "move brown 2x2 to (14, 0)-(15, 1) on top of white 2x2"
    )


def test_hl_gauss_interior_padded_has_zero_boundary_bias() -> None:
    cfg = _tiny_critic_config()
    centers = value_bin_centers(cfg, "cpu")
    targets = torch.tensor([-1.00, -0.50, 0.00], dtype=torch.float32)
    probs = hl_gauss_target(targets, centers, cfg.hl_gauss_sigma_ratio)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-6)
    recovered = (probs * centers[None, :]).sum(dim=-1)
    assert torch.allclose(recovered, targets, atol=1e-6)

    w_hi = smooth_expectile_weights(torch.tensor([0.0]), torch.tensor([-0.5]), tau=0.7, delta=0.0075)
    w_lo = smooth_expectile_weights(torch.tensor([-0.9]), torch.tensor([-0.5]), tau=0.7, delta=0.0075)
    assert float(w_hi.item()) == pytest.approx(0.7, abs=1e-4)
    assert float(w_lo.item()) == pytest.approx(0.3, abs=1e-4)


def test_mid_chunk_terminal_autograd_has_exact_zero_post_terminal_gradient() -> None:
    cfg = _tiny_critic_config()
    critic = Flux3TwinCritic(cfg)
    assert critic.q2_head is None
    obs = critic.observe(_dummy_obs_inputs(cfg, batch_size=2))

    a_raw = torch.randn((2, cfg.chunk_size, cfg.action_dim), requires_grad=True)
    with torch.no_grad():
        expected_base = critic.q1_head.stem.linear_pre(a_raw * cfg.action_scale)
    actual_stem = critic.q1_head.stem(a_raw)
    assert torch.allclose(actual_stem, expected_base, atol=1e-6)

    valid_steps = torch.tensor([5, cfg.chunk_size], dtype=torch.int64)
    ev = critic.evaluate_actions(obs, a_raw, valid_steps=valid_steps)
    loss = ev["q_lcb"].sum()
    loss.backward()

    assert a_raw.grad is not None
    assert float(a_raw.grad[0, 5:, :].abs().max().item()) == 0.0
    assert float(a_raw.grad[0, :5, :].abs().max().item()) > 0.0
    assert float(a_raw.grad[1, :, :].abs().max().item()) > 0.0

    assert critic.q1_head.stem.mlp_out.weight.grad is not None
    assert float(critic.q1_head.stem.mlp_out.weight.grad.abs().max().item()) > 0.0
    assert critic.q1_head.stem.dw_conv.weight.grad is not None
    assert float(critic.q1_head.stem.dw_conv.weight.grad.abs().max().item()) > 0.0


def test_dual_format_flux3_checkpoint_loading(tmp_path: Path) -> None:
    cfg = _tiny_critic_config(use_wrist_depth=False)
    params = JointSingleSeqParams(
        in_channels={"video": 96, "video_cond": 96, "action_prediction": 7, "action_prediction_cond": 7},
        sequence={
            "x_video": "video",
            "x_video_cond": "video_cond",
            "x_action_prediction": "action_prediction",
            "x_action_prediction_cond": "action_prediction_cond",
        },
        hidden_size=64,
        num_heads=4,
        depth=2,
        depth_single_blocks=4,
        axes_dim=[4, 4, 4, 4],
        context_in_dim=32,
        vec_in_dim=16,
        mlp_ratio=2.0,
        split_cond_groups={"action_prediction_cond": 2},
    )
    ref_dit = JointSingleSeq(params)

    base_file = tmp_path / "base.safetensors"
    save_file({k: v.contiguous() for k, v in ref_dit.state_dict().items()}, str(base_file))
    critic_a = Flux3TwinCritic(cfg)
    info_a = critic_a.load_pretrained_flux3(base_file)
    assert info_a["loaded_tensors"] > 30

    lego_sd = {f"dit.{k.replace('action_prediction', 'action')}": v.contiguous() for k, v in ref_dit.state_dict().items()}
    lego_dir = tmp_path / "pretrained_model"
    lego_dir.mkdir()
    save_file(lego_sd, str(lego_dir / "model.safetensors"))

    critic_b = Flux3TwinCritic(cfg)
    info_b = critic_b.load_pretrained_flux3(lego_dir)
    assert info_b["loaded_tensors"] > 30
    assert torch.allclose(critic_b.q1_head.stem.linear_pre.weight, ref_dit.emb_in["action_prediction"].weight)


def test_training_step_ema_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = _tiny_critic_config(use_wrist_depth=False)
    critic = Flux3TwinCritic(cfg)
    critic.apply_permanent_freeze()

    class _FakeCaptionCache(CaptionContextCache):
        def encode_batch(self, captions: list[str], device: torch.device | str) -> dict[str, torch.Tensor]:
            hid_dim = int(self.cfg.dit_config["hidden_size"])  # type: ignore[index]
            t = torch.ones((len(captions), int(self.cfg.text_fixed_length), hid_dim), dtype=torch.float32, device=device)
            return pack_text_context(t)

    cap_cache = _FakeCaptionCache(cfg, dtype=torch.float32)
    b = 4
    obs_cur = {k: v for k, v in _dummy_obs_inputs(cfg, b).items() if not k.startswith("ctx")}
    obs_nxt = {k: v for k, v in _dummy_obs_inputs(cfg, 2).items() if not k.startswith("ctx")}
    obs_dil = {k: v for k, v in _dummy_obs_inputs(cfg, 1).items() if not k.startswith("ctx")}

    batch = {
        "captions": ["The task is to t. The current step is move a to (0, 0)-(1, 1)."] * b,
        "obs": obs_cur,
        "norm_actions": torch.randn((b, cfg.chunk_size, cfg.action_dim)),
        "valid_steps": torch.tensor([cfg.chunk_size, cfg.chunk_size, 6, 4], dtype=torch.int64),
        "chunk_return": torch.tensor([-0.05, -0.04, -0.02, -0.03], dtype=torch.float32),
        "bootstrap": torch.tensor([0.92, 0.92, 0.0, 0.0], dtype=torch.float32),
        "terminal_value": torch.tensor([0.0, 0.0, 0.0, -0.98], dtype=torch.float32),
        "return_to_go": torch.tensor([-0.40, -0.35, -0.02, -0.99], dtype=torch.float32),
        "annot_mistake": torch.tensor([False, False, False, True]),
        "annot_quality_high": torch.tensor([True, False, True, False]),
        "interior_slots": torch.tensor([0, 1], dtype=torch.int64),
        "next_captions": ["The task is to t. The current step is release a."] * 2,
        "next_obs": obs_nxt,
        "dilated": {
            "batch_slots": torch.tensor([0], dtype=torch.int64),
            "norm_actions": torch.randn((1, cfg.chunk_size, cfg.action_dim)),
            "chunk_return": torch.tensor([-0.06], dtype=torch.float32),
            "bootstrap": 0.92,
            "next_captions": ["The task is to t. The current step is move a to (0, 0)-(1, 1)."],
            "next_obs": obs_dil,
        },
    }

    opt = build_critic_optimizer(critic, cfg)
    loss, metrics = compute_critic_microbatch_loss(critic, batch, cap_cache, cfg)
    assert torch.isfinite(loss)
    assert "heldout/q_clean_minus_mistake" in metrics
    assert "critic/q_true_minus_dilated" in metrics
    loss.backward()
    opt.step()
    critic.update_ema(tau=0.5)

    ckpt_dir = save_critic_checkpoint(tmp_path, 10, critic, cfg, text_stem=cap_cache.text_stem)
    reloaded, _, reloaded_ts = load_critic_checkpoint(ckpt_dir, device="cpu")
    assert reloaded_ts is not None
    for (k1, p1), (k2, p2) in zip(critic.state_dict().items(), reloaded.state_dict().items(), strict=True):
        assert k1 == k2
        assert torch.allclose(p1, p2)


def test_sobolev_proposal_stall_noncollapse_and_gripper_clamp() -> None:
    cfg = _tiny_critic_config(use_wrist_depth=False)
    critic = Flux3TwinCritic(cfg)
    obs = critic.observe(_dummy_obs_inputs(cfg, batch_size=1))

    with torch.no_grad():
        critic.q1_head.logits_out.weight.normal_(0.0, 0.25)

    t = cfg.chunk_size
    grow = torch.linspace(2.0, 20.0, t)[:, None].expand(t, 6)
    q01 = torch.cat([-grow, torch.full((t, 1), -193.2)], dim=-1)
    q99 = torch.cat([grow, torch.full((t, 1), 0.0)], dim=-1)

    cur_pos = torch.tensor([[10.0, -45.0, -90.0, 20.0, 0.0, -15.0, -96.6]], dtype=torch.float32)
    stalled_cmds = cur_pos[:, None, :].expand(1, t, 7).clone()
    stalled_cmds[:, :, 6] = 0.0
    stalled_norm = commands_to_normalized_anchor_chunk(
        stalled_cmds, cur_pos, q01, q99, absolute_dims=[-1], clip=6.0
    )

    res = propose_improved_actions(
        critic, obs, stalled_norm, cur_pos, q01, q99, cfg=cfg, use_sobolev_smoothing=True
    )
    assert float(res.delta_commands_deg[0, :, :6].abs().max().item()) > 0.05
    assert float(res.proposed_commands_deg[0, :, 6].max().item()) <= 0.0 + 1e-6
    assert float(res.proposed_commands_deg[0, :, 6].min().item()) >= -270.0 - 1e-6
    step0_diff = (res.proposed_commands_deg[0, 0] - stalled_cmds[0, 0]).abs()
    limits = torch.tensor(cfg.proposal.action_step_limits_deg)
    assert bool((step0_diff <= limits + 1e-5).all())

    with torch.no_grad():
        critic.q1_head.logits_out.weight.zero_()
    res_zero = propose_improved_actions(critic, obs, stalled_norm, cur_pos, q01, q99, cfg=cfg)
    assert float(res_zero.delta_commands_deg.abs().max().item()) < 1e-6


@pytest.mark.skipif(
    not Path("outputs/data/rebot_val_2026-12-13-lego-v1-annotated-v2/meta/sub_episodes.parquet").is_file(),
    reason="Real Lego val root not on disk",
)
def test_real_lego_val_and_train_bellman_invariants() -> None:
    val_tr = compute_root_transitions("outputs/data/rebot_val_2026-12-13-lego-v1-annotated-v2")
    cats = [e.category for e in val_tr.episodes]
    assert cats.count("truncated") == 1
    assert cats.count("clean_success") + cats.count("recovery_success") == 4

    fin = val_tr.valid_anchor & np.isfinite(val_tr.return_to_go)
    g = val_tr.return_to_go[fin]
    assert float(g.min()) >= -1.0 - 1e-6
    assert float(g.max()) <= 0.0 + 1e-6
    next_g = np.where(val_tr.bootstrap[fin] > 0.0, val_tr.return_to_go[val_tr.next_index[fin]], 0.0)
    rhs = val_tr.chunk_return[fin] + val_tr.bootstrap[fin] * next_g + val_tr.terminal_value[fin]
    assert float(np.max(np.abs(g - rhs))) < 1e-5


def test_shared_flux3_tinyflux_guardrails_intact() -> None:
    for cls in (Attention, ModeBlock, SingleStreamBlock):
        assert "attn_mask" in inspect.signature(cls.forward).parameters
    win_sig = inspect.signature(windows.normalization_stats).parameters
    assert "symmetric_deltas" in win_sig
    assert "first_step_from_state" in win_sig


def test_train_v_mask_excludes_counterfactual_samples_from_v_head_gradient() -> None:
    cfg = _tiny_critic_config(use_wrist_depth=False)
    critic = Flux3TwinCritic(cfg)
    critic.apply_permanent_freeze()

    class _FakeCaptionCache(CaptionContextCache):
        def encode_batch(self, captions: list[str], device: torch.device | str) -> dict[str, torch.Tensor]:
            hid_dim = int(self.cfg.dit_config["hidden_size"])  # type: ignore[index]
            t = torch.ones((len(captions), int(self.cfg.text_fixed_length), hid_dim), dtype=torch.float32, device=device)
            return pack_text_context(t)

    cap_cache = _FakeCaptionCache(cfg, dtype=torch.float32)
    b = 3
    obs_cur = {k: v for k, v in _dummy_obs_inputs(cfg, b).items() if not k.startswith("ctx")}
    batch_cf_only = {
        "captions": ["The task is to t. The current step is move a to (10, 0)-(11, 1)."] * b,
        "obs": obs_cur,
        "norm_actions": torch.randn((b, cfg.chunk_size, cfg.action_dim)),
        "valid_steps": torch.tensor([4, 5, 6], dtype=torch.int64),
        "chunk_return": torch.tensor([-0.03, -0.03, -0.03], dtype=torch.float32),
        "bootstrap": torch.zeros(b, dtype=torch.float32),
        "terminal_value": torch.full((b,), -0.64, dtype=torch.float32),
        "return_to_go": torch.full((b,), -0.67, dtype=torch.float32),
        "annot_mistake": torch.ones(b, dtype=torch.bool),
        "annot_quality_high": torch.zeros(b, dtype=torch.bool),
        "train_v_mask": torch.zeros(b, dtype=torch.bool),  # 100% counterfactual batch
        "wrong_subtask_mask": torch.ones(b, dtype=torch.bool),
        "interior_slots": torch.zeros(0, dtype=torch.int64),
        "next_captions": [],
        "next_obs": None,
        "dilated": None,
    }
    loss, metrics = compute_critic_microbatch_loss(critic, batch_cf_only, cap_cache, cfg)
    assert metrics["loss/v"] == 0.0
    loss.backward()
    for p in critic.v_head.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
    assert float(critic.q1_head.logits_out.weight.grad.abs().max().item()) > 0.0


@pytest.mark.skipif(
    not Path("outputs/data/rebot_teleop_2026-12-19-lego4-cut-v1-annotated-v1-cf-coord1-v1/meta/sub_episodes.parquet").is_file(),
    reason="Counterfactual lego4 roots not built on disk",
)
def test_counterfactual_coord_and_piece_roots_bellman_and_soft_failure() -> None:
    base = "outputs/data/rebot_teleop_2026-12-19-lego4-cut-v1-annotated-v1"
    for suf in ("-cf-coord1-v1", "-cf-coord2-v1", "-cf-piece-v1"):
        tr = compute_root_transitions(base + suf, v_fail=-1.00, v_wrong=-0.65)
        assert len(tr.episodes) > 0
        assert all(e.category == "wrong_subtask_failure" and e.wrong_subtask for e in tr.episodes)
        fin = tr.valid_anchor & np.isfinite(tr.return_to_go)
        g = tr.return_to_go[fin]
        # Soft failure v_wrong=-0.65 keeps returns strictly softer than hard v_fail=-1.00
        assert float(g.min()) > -0.90
        assert float(g.max()) < -0.55
        next_g = np.where(tr.bootstrap[fin] > 0.0, tr.return_to_go[tr.next_index[fin]], 0.0)
        rhs = tr.chunk_return[fin] + tr.bootstrap[fin] * next_g + tr.terminal_value[fin]
        assert float(np.max(np.abs(g - rhs))) < 1e-5


@pytest.mark.skipif(
    not Path("outputs/data/rebot_rollouts_2026-12-21b-lego-raw-v1-annotated-actual-v1/meta/info.json").is_file(),
    reason="Batch-2 rollout root not on disk",
)
def test_multi_episode_shared_mp4_fallback_decoder_matches_lerobot_dataset() -> None:
    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.rl.flowdpg.latent_cache import _decode_video_frames_fallback

    root = Path("outputs/data/rebot_rollouts_2026-12-21b-lego-raw-v1-annotated-actual-v1")
    cams = ["observation.images.top", "observation.images.wrist"]
    decoded = _decode_video_frames_fallback(root, cams, 5802, (448, 448))
    ds = LeRobotDataset(repo_id=root.name, root=root, video_backend="pyav")
    for idx in (0, 2100, 5801):
        item = ds[idx]
        for c in cams:
            ref = (item[c].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            ref_448 = np.transpose(cv2.resize(ref, (448, 448), interpolation=cv2.INTER_LINEAR), (2, 0, 1))
            assert float(np.abs(decoded[c][idx].astype(np.float32) - ref_448.astype(np.float32)).mean()) == 0.0


def test_v2_211_bin_value_scale_and_terminal_anchors() -> None:
    cfg = load_critic_yaml(Path("config_critic_lego.yaml"))
    assert cfg.num_value_bins == 211
    assert cfg.value_min == pytest.approx(-2.05)
    assert cfg.value_max == pytest.approx(0.05)
    assert cfg.v_fail == pytest.approx(-2.00)
    assert cfg.v_wrong == pytest.approx(-1.50)
    assert cfg.use_advantage_residual_logits is False
    assert cfg.use_oracle_valid_steps_in_q is False

    centers = value_bin_centers(cfg, "cpu")
    assert centers.shape == (211,)
    targets = torch.tensor([-2.00, -1.50, -1.00, -0.50, 0.00], dtype=torch.float32)
    probs = hl_gauss_target(targets, centers, cfg.hl_gauss_sigma_ratio)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(targets), atol=1e-6)
    recovered = (probs * centers[None, :]).sum(dim=-1)
    assert torch.allclose(recovered, targets, atol=1e-5)

    cf_root = Path("outputs/data/rebot_teleop_2026-12-19-lego4-cut-v1-annotated-v1-cf-coord1-v1")
    if cf_root.joinpath("meta/sub_episodes.parquet").is_file():
        tr = compute_root_transitions(cf_root, v_fail=cfg.v_fail, v_wrong=cfg.v_wrong)
        fin = tr.valid_anchor & np.isfinite(tr.return_to_go)
        g = tr.return_to_go[fin]
        assert float(g.min()) <= -1.45
        assert float(g.min()) >= -1.60
        assert float(g.max()) < -0.80
        next_g = np.where(tr.bootstrap[fin] > 0.0, tr.return_to_go[tr.next_index[fin]], 0.0)
        rhs = tr.chunk_return[fin] + tr.bootstrap[fin] * next_g + tr.terminal_value[fin]
        assert float(np.max(np.abs(g - rhs))) < 1e-5


def test_ik_redirect_2x2_loss_drives_positive_caption_action_interaction_without_v_leak() -> None:
    torch.manual_seed(0)
    cfg = _tiny_critic_config(
        use_wrist_depth=False,
        use_advantage_residual_logits=False,
        use_oracle_valid_steps_in_q=False,
        ik_redirect_loss_weight=1.0,
        ik_redirect_include_swapped_positive=True,
        grad_penalty_weight=0.0,
        heads_lr=5.0e-3,
        trunk_lr=2.0e-3,
    )
    critic = Flux3TwinCritic(cfg)
    critic.apply_permanent_freeze()

    hid_dim = int(cfg.dit_config["hidden_size"])  # type: ignore[index]
    emb_true = torch.randn((int(cfg.text_fixed_length), hid_dim), dtype=torch.float32)
    emb_swap = torch.randn((int(cfg.text_fixed_length), hid_dim), dtype=torch.float32)

    class _DistinctCaptionCache(CaptionContextCache):
        def encode_batch(self, captions: list[str], device: torch.device | str) -> dict[str, torch.Tensor]:
            rows = [emb_swap if "swap" in c else emb_true for c in captions]
            return pack_text_context(torch.stack(rows, dim=0).to(device))

    cap_cache = _DistinctCaptionCache(cfg, dtype=torch.float32)
    obs_1 = {k: v for k, v in _dummy_obs_inputs(cfg, 1).items() if not k.startswith("ctx")}
    a_recon = torch.full((1, cfg.chunk_size, cfg.action_dim), 0.65, dtype=torch.float32)
    a_redir = torch.full((1, cfg.chunk_size, cfg.action_dim), -0.65, dtype=torch.float32)

    batch = {
        "captions": ["true move to (2, 2)-(3, 3)"],
        "obs": obs_1,
        "norm_actions": a_recon.clone(),
        "valid_steps": torch.tensor([5], dtype=torch.int64),  # terminal n_t < chunk_size must NOT mask Q when causal
        "chunk_return": torch.tensor([-0.20], dtype=torch.float32),
        "bootstrap": torch.tensor([0.0], dtype=torch.float32),
        "terminal_value": torch.tensor([0.0], dtype=torch.float32),
        "return_to_go": torch.tensor([-0.20], dtype=torch.float32),
        "annot_mistake": torch.tensor([False]),
        "annot_quality_high": torch.tensor([True]),
        "train_v_mask": torch.tensor([False]),
        "interior_slots": torch.zeros(0, dtype=torch.int64),
        "next_captions": [],
        "next_obs": None,
        "dilated": None,
        "ik_redirect": {
            "batch_slots": torch.tensor([0], dtype=torch.int64),
            "recon_norm_actions": a_recon,
            "redirect_norm_actions": a_redir,
            "swap_captions": ["swap move to (12, 4)-(13, 5)"],
            "wrong_target_rtg": torch.tensor([-1.50], dtype=torch.float32),
            "penalty_alpha": torch.tensor([1.0], dtype=torch.float32),
            "is_near": torch.tensor([False]),
        },
    }

    opt = build_critic_optimizer(critic, cfg)
    first_inter = None
    last_metrics: dict[str, float] = {}
    for step_i in range(55):
        opt.zero_grad(set_to_none=True)
        loss, last_metrics = compute_critic_microbatch_loss(critic, batch, cap_cache, cfg)
        loss.backward()
        if step_i == 0:
            first_inter = last_metrics["critic/redir_ca_interaction"]
            # V head must receive zero gradient when train_v_mask is False even with 2x2 redirect loss active
            for p in critic.v_head.parameters():
                assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt.step()

    assert first_inter is not None
    assert last_metrics["critic/redir_ca_interaction"] > 1.0
    assert last_metrics["critic/redir_quad_win"] == 1.0


@pytest.mark.skipif(
    not Path("outputs/data/rebot_val_2026-12-13-lego-v1-annotated-v2/meta/sub_episodes.parquet").is_file(),
    reason="Real Lego val root not on disk",
)
def test_real_val_calibrated_ik_redirect_synthesis() -> None:
    from lerobot.rl.flowdpg.config import ProposalConfig
    from lerobot.rl.flowdpg.ik_redirects import build_root_move_redirect_index, synthesize_ik_redirect_pair

    val_rp = Path("outputs/data/rebot_val_2026-12-13-lego-v1-annotated-v2")
    tr = compute_root_transitions(val_rp, v_fail=-2.0, v_wrong=-1.5)
    df = windows.read_frames(val_rp, include_velocity=False)
    st = windows.states(df, include_velocity=False)
    cmds = np.stack(df["action"]).astype(np.float32)

    ridx = build_root_move_redirect_index(tr, st)
    assert ridx.num_calibrated_units == 4
    assert ridx.num_eligible_frames > 250
    assert len(ridx.all_swapped_captions()) >= 30

    u0 = ridx.units[0]
    f0 = u0.move_lo + 4
    rec, red, ok = synthesize_ik_redirect_pair(
        cmds[f0 : f0 + 60],
        st[f0, :7],
        u0.far_candidates[0].delta_xy_m,
        rem_move_frames=u0.move_hi - f0,
        proposal_cfg=ProposalConfig(),
    )
    assert ok is True
    assert rec.shape == (60, 7) and red.shape == (60, 7)
    assert float(np.max(np.abs(rec[:, :6] - cmds[f0 : f0 + 60, :6]))) < 0.25
    assert float(np.max(np.abs(red[:, :6] - rec[:, :6]))) > 2.0
