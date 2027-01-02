from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

from lerobot.configs import parser
from lerobot.configs.online_rounds import OnlineRoundsConfig
from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.rl.buffer import ReplayBuffer
from lerobot.rl.offline_dataset_utils import (
    OfflineDatasetSource,
    _idx_to_subtask_name,
    load_offline_dataset,
    materialize_dataset_labels,
)
from lerobot.rl.online_annotation import (
    annotate_online_round,
    export_session_dataset_and_snippet,
)
from lerobot.rl.online_rounds import (
    DualBufferMixer,
    RoundCollectionOutput,
    _ParkedRoundKeyWatcher,
    ingest_annotated_round_buffer,
    run_online_rounds,
)
from lerobot.scripts.rl_offline import _preprocess_config_yaml


def _create_synthetic_raw_rollout_root(
    root: Path,
    *,
    episodes_spec: list[dict],
    fps: int = 30,
) -> Path:
    """Create a real PyAV-encoded LeRobotDataset matching OnlineEpisodeRecorder's schema."""
    features = {
        "observation.images.top": {
            "dtype": "video",
            "shape": (64, 64, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (64, 64, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (7,),
            "names": [
                "shoulder_pan.pos",
                "shoulder_lift.pos",
                "elbow_flex.pos",
                "wrist_flex.pos",
                "wrist_yaw.pos",
                "wrist_roll.pos",
                "gripper.pos",
            ],
        },
        "observation.effort": {
            "dtype": "float32",
            "shape": (7,),
            "names": [
                "shoulder_pan.torque",
                "shoulder_lift.torque",
                "elbow_flex.torque",
                "wrist_flex.torque",
                "wrist_yaw.torque",
                "wrist_roll.torque",
                "gripper.torque",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": [
                "shoulder_pan.pos",
                "shoulder_lift.pos",
                "elbow_flex.pos",
                "wrist_flex.pos",
                "wrist_yaw.pos",
                "wrist_roll.pos",
                "gripper.pos",
            ],
        },
    }
    ds = LeRobotDataset.create(
        repo_id="local/test_online_round",
        fps=fps,
        root=root,
        robot_type="rebot_b601_follower",
        features=features,
        use_videos=True,
    )
    online_rows: list[dict] = []
    global_idx = 0

    for ep_idx, spec in enumerate(episodes_spec):
        n_frames = int(spec["frames"])
        intervene_span = spec.get("intervene_span")
        subtask_a, subtask_b = spec.get(
            "subtasks",
            ("pick brown 2x4 at marker A with narrow grip", "move brown 2x4 oriented east-west to marker B"),
        )
        split_at = int(spec.get("split_at", n_frames // 2))
        ep_success = bool(spec.get("episode_success", True))
        truncated = bool(spec.get("truncated", False))
        active_motion = bool(spec.get("active_motion", True))

        for f in range(n_frames):
            # Smooth active joint sweep in middle frames; stationary ends when testing idle trim.
            phase = f / max(1.0, float(n_frames))
            moving = active_motion and (6 <= f < n_frames - 5)
            pan = (25.0 * np.sin(2.0 * np.pi * phase)) if moving else (0.0 if f < 6 else 0.0)
            lift = -45.0 + (15.0 * phase if moving else 0.0)
            grip_pos = -25.0 if f < split_at else -5.0
            grip_trq = 0.05 if f < split_at - 3 else 0.55  # torque rise 3 frames before split_at
            q = np.array([pan, lift, -60.0, 20.0, 0.0, 0.0, grip_pos], dtype=np.float32)
            act = q + (np.array([2.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) if moving else 0.0)
            eff = np.array([0.1, 0.2, 0.2, 0.1, 0.05, 0.05, grip_trq], dtype=np.float32)
            img_top = np.full((64, 64, 3), (f * 3) % 255, dtype=np.uint8)
            img_wrist = np.full((64, 64, 3), (f * 5 + 40) % 255, dtype=np.uint8)

            ds.add_frame(
                {
                    "observation.images.top": img_top,
                    "observation.images.wrist": img_wrist,
                    "observation.state": q,
                    "observation.effort": eff,
                    "action": act,
                    "task": "build on the green board",
                }
            )
            is_int = (
                intervene_span is not None
                and int(intervene_span[0]) <= f < int(intervene_span[1])
            )
            sub_txt = subtask_a if f < split_at else subtask_b
            online_rows.append(
                {
                    "episode_index": ep_idx,
                    "frame_index": f,
                    "index": global_idx,
                    "is_intervention": bool(is_int),
                    "subtask_index": 0 if f < split_at else 1,
                    "subtask": sub_txt,
                    "policy_index": 0,
                    "truncated": truncated,
                    "episode_success": ep_success and not truncated,
                }
            )
            global_idx += 1
        ds.save_episode(parallel_encoding=False)

    ds.finalize()
    pq.write_table(pa.Table.from_pylist(online_rows), root / "meta" / "online_labels.parquet")
    return root


def _make_filled_buffer(
    n_frames: int,
    *,
    ep_len: int = 40,
    history_offsets: dict[str, list[int]] | None = None,
    val_offset: float = 0.0,
) -> ReplayBuffer:
    buf = ReplayBuffer(
        capacity=n_frames,
        device="cpu",
        state_keys=["observation.state", "observation.images.wrist"],
        use_drq=False,
        storage_device="cpu",
        optimize_memory=True,
        image_storage_dtype="uint8",
        image_storage_size=(32, 32),
        history_offsets=history_offsets,
    )
    buf.include_next_state = False
    for i in range(n_frames):
        done = ((i + 1) % ep_len == 0) or (i == n_frames - 1)
        state = {
            "observation.state": torch.full((1, 7), float(i) + val_offset, dtype=torch.float32),
            "observation.images.wrist": torch.full((1, 3, 32, 32), i % 255, dtype=torch.uint8),
        }
        action = torch.full((1, 7), float(i) + val_offset, dtype=torch.float32)
        buf.add(
            state=state,
            action=action,
            reward=1.0 if done else 0.0,
            next_state=None,
            done=done,
            truncated=False,
            complementary_info={"source_tag": float(val_offset)},
        )
    buf.configure_future_images([1, 4, 7], ["observation.images.wrist"], require_valid=True)
    return buf


def test_online_rounds_config_defaults_and_yaml_compatibility():
    import lerobot.rl.flux3.rl_flux3  # noqa: F401
    import lerobot.rl.gym_manipulator  # noqa: F401

    default_cfg = OnlineRoundsConfig()
    assert default_cfg.enabled is False
    default_cfg.validate()  # no-op when disabled

    bad_cfg = OnlineRoundsConfig(enabled=True, online_ratio=1.0)
    with pytest.raises(ValueError, match="online_ratio"):
        bad_cfg.validate()

    bad_save_cfg = OnlineRoundsConfig(enabled=True, save_every_n_rounds=0)
    with pytest.raises(ValueError, match="save_every_n_rounds"):
        bad_save_cfg.validate()

    # Verify both config_rl.yaml (untouched offline) and config_rl_online.yaml parse cleanly via draccus.
    workspace_root = Path(__file__).resolve().parents[3]
    offline_yaml = workspace_root / "config_rl.yaml"
    online_yaml = workspace_root / "config_rl_online.yaml"

    parsed_offline = parser.parse_arg("config_path")  # unused sanity
    _ = parsed_offline
    import draccus

    clean_off = _preprocess_config_yaml(str(offline_yaml))
    with open(clean_off) as f, draccus.config_type("yaml"):
        cfg_off = draccus.load(TrainRLServerPipelineConfig, f)
    assert cfg_off.online_rounds.enabled is False

    clean_on = _preprocess_config_yaml(str(online_yaml))
    with open(clean_on) as f, draccus.config_type("yaml"):
        cfg_on = draccus.load(TrainRLServerPipelineConfig, f)
    assert cfg_on.save_optimizer_state is True
    assert cfg_on.keep_only_latest_optimizer_state is True
    assert cfg_on.resume_from_last is True
    assert cfg_on.online_rounds.episodes_per_round == 1
    assert cfg_on.online_rounds.train_seconds is None
    assert cfg_on.online_rounds.steps_per_round >= 1
    assert cfg_on.online_rounds.save_every_n_rounds == 4
    assert cfg_on.online_rounds.save_optimizer_state is True
    assert cfg_on.online_rounds.keep_only_latest_optimizer_state is True
    assert cfg_on.online_rounds.online_batch_size == 32
    assert cfg_on.online_rounds.online_gradient_accumulation_steps == 2
    assert cfg_on.online_rounds.annotation_mode == "agy_llm"
    assert cfg_on.online_rounds.llm_model == "Gemini Neon (Medium)"
    assert cfg_on.online_rounds.llm_pause_for_review is True
    assert cfg_on.online_rounds.sample_filter == "all"
    assert cfg_on.online_rounds.cycle_subtasks is True
    assert cfg_on.policy.offline_steps >= 0
    assert cfg_on.policy.caption_include_motion is False
    cfg_on.online_rounds.validate()


def test_standalone_offline_optimizer_state_resume_respects_extended_schedule(tmp_path: Path):
    from lerobot.rl.online_rounds import load_online_optimizer_state, save_online_optimizer_state

    p = nn.Parameter(torch.tensor([1.0, -2.0]))
    opt1 = torch.optim.AdamW([p], lr=5e-5)
    # Simulate a previous 100-step run whose cooldown had decayed LR down to 5e-6 at step 100:
    sch1 = torch.optim.lr_scheduler.LambdaLR(opt1, lr_lambda=lambda step: 0.1 if step >= 100 else 1.0)
    loss = (p ** 2).sum()
    loss.backward()
    opt1.step()
    for _ in range(100):
        sch1.step()
    assert pytest.approx(opt1.param_groups[0]["lr"]) == 5e-6
    ckpt100 = tmp_path / "checkpoints" / "000100"
    ckpt100.mkdir(parents=True)
    save_online_optimizer_state(
        ckpt100,
        step=100,
        optimizers={"policy": opt1},
        schedulers={"policy": sch1},
        online_lr_scaled=False,
        keep_only_latest=True,
    )

    # Now resume into an extended 150-step run with constant LR (cooldown disabled, new base_lr=3.5e-5):
    p2 = nn.Parameter(torch.tensor([1.0, -2.0]))
    opt2 = torch.optim.AdamW([p2], lr=3.5e-5)
    sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda=lambda step: 1.0)
    saved_step, _ = load_online_optimizer_state(
        ckpt100,
        optimizers={"policy": opt2},
        schedulers={"policy": sch2},
        respect_current_schedule=True,
    )
    assert saved_step == 100
    assert sch2.last_epoch == 100
    # Active LR immediately reflects the new 3.5e-5 constant schedule rather than the old decayed 5e-6!
    assert pytest.approx(opt2.param_groups[0]["lr"]) == 3.5e-5
    # AdamW second moment (exp_avg_sq) is preserved bit-for-bit!
    assert torch.equal(opt1.state[p]["exp_avg_sq"], opt2.state[p2]["exp_avg_sq"])


def test_subtask_cycling_wraps_on_n_when_enabled():
    from lerobot.rl.rtc_actor_runtime import RTCSharedState

    shared = RTCSharedState()
    shared.set_subtask_script([("pick A", 0, {}), ("move A to B", 1, {}), ("release A at B", 2, {})])

    # Default (wrap_subtasks=False): clamps at end
    assert shared.advance_subtask(1) == 1
    assert shared.advance_subtask(1) == 2
    assert shared.advance_subtask(1) == 2

    # Online rounds (wrap_subtasks=True): pressing 'n' wraps 2 -> 0, and 'b' wraps 0 -> 2
    shared.wrap_subtasks = True
    assert shared.advance_subtask(1) == 0
    assert shared.subtask_snapshot()[0] == "pick A"
    assert shared.advance_subtask(-1) == 2
    assert shared.subtask_snapshot()[0] == "release A at B"


def test_replay_buffer_sample_mask_preserves_pre_intervention_history():
    # Episode of 50 frames: frames [0..20) autonomous drift (masked out from anchors),
    # frames [20..50) human intervention (eligible anchors).
    # Verify sampled anchors ONLY come from [20..40], while their [-10, -5] history STILL reads [10..20)!
    buf = _make_filled_buffer(
        50,
        ep_len=50,
        history_offsets={"observation.state": [10, 5], "observation.images.wrist": [10, 5]},
    )
    mask = np.zeros(50, dtype=bool)
    mask[20:50] = True
    buf.set_sample_mask(mask)

    valid_count = buf.count_valid_anchors(action_chunk_size=10)
    # Valid future requires idx + 7 <= 49 (idx <= 42) and action_chunk_size=10 requires no done in idx..idx+8 (idx <= 40).
    # Intersected with mask[20:50] -> idx in 20..40 inclusive = 21 valid anchors.
    assert valid_count == 21

    for _ in range(15):
        batch = buf.sample(16, action_chunk_size=10)
        anchors = batch["state"]["observation.state"][:, 0].float().numpy()
        assert (anchors >= 20.0).all() and (anchors <= 40.0).all()
        # History at lookback 10 for anchor=20 must be frame 10 (inside the masked-out drift stretch!).
        hist_oldest = batch["state"]["history.observation.state"][:, 0, 0].float().numpy()
        np.testing.assert_allclose(hist_oldest, anchors - 10.0)


def test_dual_buffer_mixer_small_batches_and_ratios():
    # 5 offline buffers + 4 online buffers, but batch_size=8 (< total buffers on either side!).
    off_bufs = [_make_filled_buffer(40, ep_len=40, val_offset=1000.0 * (i + 1)) for i in range(5)]
    off_weights = [100.0, 20.0, 30.0, 10.0, 40.0]
    mixer = DualBufferMixer(
        offline_buffers=off_bufs,
        offline_weights=off_weights,
        online_ratio=0.5,
        recency_decay=0.8,
        max_online_rounds=3,
        action_chunk_size=8,
        seed=7,
    )

    # Before any online rounds are added, draws 100% from Main Buffer.
    b0 = mixer.sample(8)
    assert b0["action"].shape == (8, 8, 7)
    assert (b0["complementary_info"]["source_tag"] >= 1000.0).all()

    # Add 4 online rounds; maxlen=3 evicts round 1 automatically.
    for r in range(1, 5):
        on_buf = _make_filled_buffer(40, ep_len=40, val_offset=float(r))
        mixer.add_online_buffer(r, on_buf, valid_anchors=30)
    assert mixer.num_online_buffers == 3
    assert mixer.total_online_frames == 120

    # At B=8 and online_ratio=0.5 -> exactly 4 offline + 4 online samples per batch, round 1 evicted.
    for _ in range(10):
        b = mixer.sample(8)
        tags = b["complementary_info"]["source_tag"].float().numpy()
        assert int((tags >= 1000.0).sum()) == 4
        on_tags = tags[tags < 1000.0]
        assert len(on_tags) == 4
        assert (on_tags >= 2.0).all()  # round 1 was evicted by max_online_rounds=3


def test_annotate_online_round_and_merge_session_roots(tmp_path: Path):
    raw_r1 = _create_synthetic_raw_rollout_root(
        tmp_path / "round_001" / "raw_dataset",
        episodes_spec=[
            # Ep 0: succeeded with human intervention in frames [45, 72)
            {
                "frames": 92,  # deliberately not a multiple of 3!
                "intervene_span": (45, 72),
                "split_at": 42,
                "episode_success": True,
            },
            # Ep 1: terminated (key 0) with NO interventions -> must be skipped by 'interventions_only'
            {
                "frames": 75,
                "intervene_span": None,
                "episode_success": False,
            },
            # Ep 2: terminated (key 0) WITH human intervention [30, 70) -> kept, only intervention anchors eligible!
            {
                "frames": 80,
                "intervene_span": (30, 70),
                "episode_success": False,
            },
        ],
        fps=30,
    )

    cfg = SimpleNamespace(
        online_rounds=OnlineRoundsConfig(
            enabled=True,
            sample_filter="clean_and_interventions",
            terminated_episode_policy="interventions_only",
            mistake_lead_s=0.5,  # 15 frames
            post_intervention_s=0.2,  # 6 frames
            trim_idle_ends=True,
            snap_gripper_boundaries=True,
        ),
        policy=SimpleNamespace(
            task="build on the green board",
            eval_subtasks=["pick brown 2x4 at marker A with narrow grip"],
            eval_speed="fast",
            chunk_size=15,
            n_action_steps=15,
            image_stride=1,
            input_features={
                "observation.images.top": SimpleNamespace(shape=(3, 64, 64)),
                "observation.images.wrist": SimpleNamespace(shape=(3, 64, 64)),
                "observation.state": SimpleNamespace(shape=(7,)),
            },
            image_storage_dtype="uint8",
            image_storage_size=(64, 64),
            reward_normalization_constant=1.0,
            terminal_failure_reward=-1.0,
            critic_reward_mode="episode",
            critic_mistake_penalty=0.0,
            advantage_bootstrap_subtasks=False,
            gripper_torque=None,
            velocity=False,
            tip_target=False,
            depth_gripper_event_loss=None,
            future_visual_loss=None,
        ),
        dataset=SimpleNamespace(
            repo_id="local/test_online_round",
            image_transforms=SimpleNamespace(enable=False),
            max_episodes=None,
            revision=None,
            video_backend="pyav",
        ),
        env=SimpleNamespace(fps=30),
        tolerance_s=1e-4,
    )

    annot_r1 = annotate_online_round(
        raw_r1,
        tmp_path / "round_001" / "annotated_dataset",
        cfg=cfg,
    )
    assert annot_r1.annotated_root is not None
    assert annot_r1.num_episodes_raw == 3
    assert annot_r1.num_episodes_kept == 2  # Ep 1 (terminated without intervention) skipped!
    assert annot_r1.num_frames_kept % 3 == 0  # 3-frame phase preserved!
    assert annot_r1.num_intervention_frames > 0
    assert annot_r1.num_mistake_frames > 0  # pre-takeover drift flagged!
    assert 0 < annot_r1.num_mask_eligible_frames < annot_r1.num_frames_kept
    assert annot_r1.review_sheet_path is not None and annot_r1.review_sheet_path.is_file()
    assert (tmp_path / "round_001" / "review" / "review.md").is_file()

    # Verify all required Flux3 & merge_roots metadata parquets exist with exact columns.
    meta_dir = annot_r1.annotated_root / "meta"
    for fname in (
        "episode_metadata.parquet",
        "mistakes.parquet",
        "motion_level.parquet",
        "speed_level.parquet",
        "quality_high.parquet",
        "sub_episodes.parquet",
        "subtasks.parquet",
        "tasks.parquet",
    ):
        assert (meta_dir / fname).is_file(), f"Missing {fname}"

    # Verify round 2 with a brand-new marker subtask merges cleanly with round 1 via merge_roots
    # AND dynamically extends main_dataset's subtask vocabulary upon ingestion!
    raw_r2 = _create_synthetic_raw_rollout_root(
        tmp_path / "round_002" / "raw_dataset",
        episodes_spec=[
            {
                "frames": 66,
                "intervene_span": (20, 50),
                "subtasks": (
                    "pick tan 2x2 at blue marker",
                    "release tan 2x2 at 2 south, 4 west from northeast corner of the green board",
                ),
                "episode_success": True,
            }
        ],
        fps=30,
    )
    annot_r2 = annotate_online_round(
        raw_r2,
        tmp_path / "round_002" / "annotated_dataset",
        cfg=cfg,
    )
    assert annot_r2.annotated_root is not None

    merged = export_session_dataset_and_snippet(
        [annot_r1.annotated_root, annot_r2.annotated_root],
        output_dir=tmp_path / "run_out",
        job_name="lego_marker_online",
        merge_dataset=True,
    )
    assert merged is not None and merged.is_dir()
    snippet_text = (tmp_path / "run_out" / "online_rounds" / "sources_snippet.yaml").read_text()
    assert "lego_marker_online_online" in snippet_text

    # Load round 1 as "main_dataset", then ingest round 2 and verify new subtasks join main_dataset.meta.subtasks!
    main_src = OfflineDatasetSource(
        name="r1_base",
        root=str(annot_r1.annotated_root),
        repo_id="local/test_online_round",
        weight=float(annot_r1.num_frames_kept),
        normalization_source=True,
    )
    main_ds = load_offline_dataset(cfg, main_src)
    vocab_before = set(_idx_to_subtask_name(main_ds).values())
    assert "pick tan 2x2 at blue marker" not in vocab_before

    class _DummyTrainer:
        def __init__(self):
            self.prepared = 0
            self.warmed = 0

        def prepare_buffer(self, buffer, _cfg):
            self.prepared += 1
            buffer.use_drq = False

        def sync_subtask_vocabulary(self, _pre, _ds, is_main_process=True):
            pass

        def warm_new_captions(self, _pol, _ds, _dev, _cfg):
            self.warmed += 1

    dummy_trainer = _DummyTrainer()
    ingested = ingest_annotated_round_buffer(
        annot_r2,
        round_index=2,
        cfg=cfg,
        trainer=dummy_trainer,
        raw_policy=nn.Linear(2, 2),
        preprocessor=None,
        main_dataset=main_ds,
        device=torch.device("cpu"),
        storage_device=torch.device("cpu"),
        history_offsets={"observation.state": [6, 3]},
        memory_cfg=None,
    )
    assert ingested is not None
    buf_r2, valid_anchors = ingested
    assert valid_anchors > 0
    assert dummy_trainer.prepared == 1
    assert dummy_trainer.warmed == 1
    vocab_after = set(_idx_to_subtask_name(main_ds).values())
    assert "pick tan 2x2 at blue marker" in vocab_after
    assert len(buf_r2) == annot_r2.num_frames_kept


def test_physical_double_check_flags_empty_move_segment():
    from lerobot.rl.online_annotation import _physical_double_check_episode

    # 40 frames: first 20 'pick' with torque hold settling at frame 15, then 20 'move' where jaws were wide open (-45 deg) and 0 torque!
    q = np.zeros((40, 7), dtype=np.float64)
    q[:20, 6] = -15.0
    q[20:, 6] = -45.0  # wide open during 'move'!
    act = q.copy()
    eff = np.zeros((40, 7), dtype=np.float64)
    segments = [
        {"from_index": 0, "to_index": 20, "subtask": "pick brown 2x4"},
        {"from_index": 20, "to_index": 40, "subtask": "move brown 2x4 to marker B"},
    ]
    phys_mistakes, untrusted, warnings = _physical_double_check_episode(
        segments, q, act, eff, offset_a=0, ep_idx=0
    )
    assert phys_mistakes == []
    assert not untrusted[:20].any()
    assert untrusted[20:].all()  # empty-handed 'move' excluded from positive flow anchors!
    assert any("gripper open/empty" in w for w in warnings)


def test_parked_key_watcher_ignores_keys_during_active_episode():
    shared = SimpleNamespace(episode_active=True)
    watcher = _ParkedRoundKeyWatcher(shared, train_now_key="t", discard_last_key="k", stop_session_key="m")
    watcher.note_completed_episode(0)

    # While episode_active=True, keys must be ignored so mid-rollout bumps never stop or discard!
    watcher.handle_char("t")
    watcher.handle_char("k")
    assert not watcher.train_now_event.is_set()
    assert watcher.snapshot_discarded() == set()

    # Once parked (episode_active=False), keys take effect and 'k' toggles cleanly.
    shared.episode_active = False
    watcher.handle_char("k")
    assert watcher.snapshot_discarded() == {0}
    watcher.handle_char("k")
    assert watcher.snapshot_discarded() == set()
    watcher.handle_char("t")
    assert watcher.train_now_event.is_set()


def test_run_online_rounds_orchestration_loop(tmp_path: Path):
    """Verify multi-round collect -> annotate -> ingest -> mixed grad steps -> checkpoint loop."""
    raw_ep_root = _create_synthetic_raw_rollout_root(
        tmp_path / "seed_raw",
        episodes_spec=[{"frames": 60, "intervene_span": (20, 45), "episode_success": True}],
        fps=30,
    )

    cfg = SimpleNamespace(
        output_dir=str(tmp_path / "run"),
        job_name="test_rounds",
        seed=42,
        batch_size=8,
        log_freq=2,
        save_checkpoint=True,
        skip_critic=True,
        diverse=SimpleNamespace(enabled=False),
        online_rounds=OnlineRoundsConfig(
            enabled=True,
            max_rounds=2,
            collect_seconds=10.0,
            train_seconds=None,  # deterministic step count mode
            steps_per_round=3,
            online_batch_size=4,
            online_gradient_accumulation_steps=1,
            online_lr_scale=0.5,
            online_ratio=0.5,
            merge_session_dataset=False,
        ),
        dataset=SimpleNamespace(
            repo_id="local/test_online_round",
            sources=[],
            image_transforms=SimpleNamespace(enable=False),
            max_episodes=None,
            revision=None,
            video_backend="pyav",
        ),
        policy=SimpleNamespace(
            task="build on the green board",
            eval_subtasks=["pick brown 2x4 at marker A with narrow grip"],
            eval_speed="fast",
            chunk_size=12,
            n_action_steps=12,
            image_stride=1,
            storage_device="cpu",
            offline_steps=10,
            gradient_accumulation_steps=4,
            optimizer_grad_clip_norm=1.0,
            input_features={
                "observation.images.top": SimpleNamespace(shape=(3, 64, 64)),
                "observation.images.wrist": SimpleNamespace(shape=(3, 64, 64)),
                "observation.state": SimpleNamespace(shape=(7,)),
            },
            image_storage_dtype="uint8",
            image_storage_size=(64, 64),
            reward_normalization_constant=1.0,
            terminal_failure_reward=-1.0,
            critic_reward_mode="episode",
            critic_mistake_penalty=0.0,
            advantage_bootstrap_subtasks=False,
            gripper_torque=None,
            velocity=False,
            tip_target=False,
            depth_gripper_event_loss=None,
            future_visual_loss=None,
            memory=None,
        ),
        env=SimpleNamespace(fps=30),
        tolerance_s=1e-4,
    )

    # Seed main dataset + offline buffer from one annotated copy
    seed_annot = annotate_online_round(raw_ep_root, tmp_path / "seed_annotated", cfg=cfg)
    assert seed_annot.annotated_root is not None
    main_ds = load_offline_dataset(
        cfg,
        OfflineDatasetSource(
            name="seed",
            root=str(seed_annot.annotated_root),
            repo_id="local/test_online_round",
            weight=100.0,
            normalization_source=True,
        ),
    )
    off_buf = ReplayBuffer.from_lerobot_dataset(
        main_ds,
        device="cpu",
        state_keys=["observation.images.top", "observation.images.wrist", "observation.state"],
        storage_device="cpu",
        optimize_memory=True,
        image_storage_dtype="uint8",
        image_storage_size=(64, 64),
    )
    materialize_dataset_labels(off_buf, main_ds, main_ds, 0, is_main_process=True)

    model = nn.Linear(7, 7)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    saved_steps: list[int] = []

    class _MockTrainer:
        def wrap_inference_postprocessor(self, post):
            return post

        def prepare_buffer(self, buffer, _cfg):
            buffer.use_drq = False
            buffer.include_next_state = False

        def sync_subtask_vocabulary(self, *_a, **_kw):
            pass

        def update_actor(self, policy, optimizers, online_iter, **_kw):
            assert policy.training, "Policy must be restored to train() mode during gradient burst!"
            batch = next(online_iter)
            assert batch["action"].shape[0] == 4  # online_batch_size=4
            pred = policy(batch["state"]["observation.state"].float())
            loss = (pred - batch["action"][:, 0].float()).pow(2).mean()
            optimizers["policy"].zero_grad()
            loss.backward()
            optimizers["policy"].step()
            return {"loss_actor": float(loss.item())}

        def log_metrics(self, **_kw):
            pass

        def save_training_state(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    import shutil

    class _FakeCollector:
        def __init__(self, **_kw):
            self.opened = False
            self.closed = False

        def open(self):
            self.opened = True

        def close(self):
            self.closed = True

        def collect_round(self, *, round_index, round_dir, policy, **_kw):
            policy.eval()  # mirrors real RTC rollout setting policy.eval()
            dst_raw = round_dir / "raw_dataset"
            shutil.copytree(raw_ep_root, dst_raw)
            return RoundCollectionOutput(
                round_index=round_index,
                round_dir=round_dir,
                raw_root=dst_raw,
                episodes_completed=1,
                frames_recorded=60,
                discarded_episodes=set(),
                stop_session_requested=False,
                wall_seconds=1.0,
            )

    runtime = SimpleNamespace(num_processes=1, device=torch.device("cpu"))

    with (
        patch("lerobot.rl.online_rounds.OnlineRoundCollector", _FakeCollector),
        patch("lerobot.rl.online_rounds.get_offline_dataset_weights", return_value=[100.0]),
    ):
        final_step = run_online_rounds(
            cfg=cfg,
            trainer=_MockTrainer(),
            policy=model,
            raw_policy=model,
            optimizers={"policy": opt},
            schedulers={"policy": sched},
            preprocessor=None,
            postprocessor=None,
            offline_buffers=[off_buf],
            offline_dataset=main_ds,
            val_loss=None,
            aim_logger=None,
            shutdown_event=None,
            runtime=runtime,
            optimization_step=10,
            save_checkpoint_fn=lambda **kw: saved_steps.append(int(kw["step"])),
        )

    # 10 initial steps + 2 rounds * 3 steps/round = 16
    assert final_step == 16
    assert saved_steps == [13, 16]
    # online_lr_scale=0.5 scaled 1e-3 -> 5e-4 across LambdaLR steps
    assert pytest.approx(opt.param_groups[0]["lr"], rel=1e-6) == 5e-4
    # Gradients cleared after burst, original grad_accum restored
    assert all(p.grad is None for p in model.parameters())
    assert cfg.policy.gradient_accumulation_steps == 4
    assert (tmp_path / "run" / "online_rounds" / "round_001" / "round_summary.json").is_file()
    assert (tmp_path / "run" / "online_rounds" / "round_002" / "round_summary.json").is_file()


def test_run_online_rounds_save_every_n_rounds_and_clean_stop(tmp_path: Path):
    """Save only every Nth round, plus save unsaved progress if operator presses 'm' while parked."""
    raw_ep_root = _create_synthetic_raw_rollout_root(
        tmp_path / "seed_raw",
        episodes_spec=[{"frames": 60, "intervene_span": (20, 45), "episode_success": True}],
        fps=30,
    )
    empty_raw_root = tmp_path / "empty_raw"
    empty_raw_root.mkdir()

    cfg = SimpleNamespace(
        output_dir=str(tmp_path / "run_cadence"),
        job_name="test_cadence",
        seed=42,
        batch_size=8,
        log_freq=10,
        save_checkpoint=True,
        skip_critic=True,
        diverse=SimpleNamespace(enabled=False),
        online_rounds=OnlineRoundsConfig(
            enabled=True,
            max_rounds=10,
            collect_seconds=3600.0,
            episodes_per_round=1,
            train_seconds=None,
            steps_per_round=5,
            online_batch_size=4,
            online_gradient_accumulation_steps=1,
            online_lr_scale=1.0,
            online_ratio=0.5,
            save_after_each_round=True,
            save_every_n_rounds=4,
            merge_session_dataset=False,
        ),
        dataset=SimpleNamespace(
            repo_id="local/test_online_round",
            sources=[],
            image_transforms=SimpleNamespace(enable=False),
            max_episodes=None,
            revision=None,
            video_backend="pyav",
        ),
        policy=SimpleNamespace(
            task="build on the green board",
            eval_subtasks=["pick brown 2x4 at marker A with narrow grip"],
            eval_speed="fast",
            chunk_size=12,
            n_action_steps=12,
            image_stride=1,
            storage_device="cpu",
            offline_steps=100,
            gradient_accumulation_steps=4,
            optimizer_grad_clip_norm=1.0,
            input_features={
                "observation.images.top": SimpleNamespace(shape=(3, 64, 64)),
                "observation.images.wrist": SimpleNamespace(shape=(3, 64, 64)),
                "observation.state": SimpleNamespace(shape=(7,)),
            },
            image_storage_dtype="uint8",
            image_storage_size=(64, 64),
            reward_normalization_constant=1.0,
            terminal_failure_reward=-1.0,
            critic_reward_mode="episode",
            critic_mistake_penalty=0.0,
            advantage_bootstrap_subtasks=False,
            gripper_torque=None,
            velocity=False,
            tip_target=False,
            depth_gripper_event_loss=None,
            future_visual_loss=None,
            memory=None,
        ),
        env=SimpleNamespace(fps=30),
        tolerance_s=1e-4,
    )

    seed_annot = annotate_online_round(raw_ep_root, tmp_path / "seed_annotated", cfg=cfg)
    assert seed_annot.annotated_root is not None
    main_ds = load_offline_dataset(
        cfg,
        OfflineDatasetSource(
            name="seed",
            root=str(seed_annot.annotated_root),
            repo_id="local/test_online_round",
            weight=100.0,
            normalization_source=True,
        ),
    )
    off_buf = ReplayBuffer.from_lerobot_dataset(
        main_ds,
        device="cpu",
        state_keys=["observation.images.top", "observation.images.wrist", "observation.state"],
        storage_device="cpu",
        optimize_memory=True,
        image_storage_dtype="uint8",
        image_storage_size=(64, 64),
    )
    materialize_dataset_labels(off_buf, main_ds, main_ds, 0, is_main_process=True)

    model = nn.Linear(7, 7)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    saved_steps: list[int] = []

    class _MockTrainer:
        def wrap_inference_postprocessor(self, post):
            return post

        def prepare_buffer(self, buffer, _cfg):
            buffer.use_drq = False
            buffer.include_next_state = False

        def sync_subtask_vocabulary(self, *_a, **_kw):
            pass

        def update_actor(self, policy, optimizers, online_iter, **_kw):
            batch = next(online_iter)
            pred = policy(batch["state"]["observation.state"].float())
            loss = (pred - batch["action"][:, 0].float()).pow(2).mean()
            optimizers["policy"].zero_grad()
            loss.backward()
            optimizers["policy"].step()
            return {"loss_actor": float(loss.item())}

        def log_metrics(self, **_kw):
            pass

        def save_training_state(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    import shutil

    class _SixRoundThenStopCollector:
        def __init__(self, **_kw):
            pass

        def open(self):
            pass

        def close(self):
            pass

        def collect_round(self, *, round_index, round_dir, **_kw):
            dst_raw = round_dir / "raw_dataset"
            if round_index <= 6:
                shutil.copytree(raw_ep_root, dst_raw)
                return RoundCollectionOutput(
                    round_index=round_index,
                    round_dir=round_dir,
                    raw_root=dst_raw,
                    episodes_completed=1,
                    frames_recorded=60,
                    discarded_episodes=set(),
                    stop_session_requested=False,
                    wall_seconds=1.0,
                )
            # Round 7: operator immediately presses 'm' while parked without recording Episode 7.
            dst_raw.mkdir(parents=True, exist_ok=True)
            return RoundCollectionOutput(
                round_index=round_index,
                round_dir=round_dir,
                raw_root=dst_raw,
                episodes_completed=0,
                frames_recorded=0,
                discarded_episodes=set(),
                stop_session_requested=True,
                wall_seconds=0.2,
            )

    runtime = SimpleNamespace(num_processes=1, device=torch.device("cpu"))

    with (
        patch("lerobot.rl.online_rounds.OnlineRoundCollector", _SixRoundThenStopCollector),
        patch("lerobot.rl.online_rounds.get_offline_dataset_weights", return_value=[100.0]),
    ):
        final_step = run_online_rounds(
            cfg=cfg,
            trainer=_MockTrainer(),
            policy=model,
            raw_policy=model,
            optimizers={"policy": opt},
            schedulers={"policy": sched},
            preprocessor=None,
            postprocessor=None,
            offline_buffers=[off_buf],
            offline_dataset=main_ds,
            val_loss=None,
            aim_logger=None,
            shutdown_event=None,
            runtime=runtime,
            optimization_step=100,
            save_checkpoint_fn=lambda **kw: saved_steps.append(int(kw["step"])),
        )

    # 100 warmup + 6 trained rounds * 5 steps = 130 (no phantom burst on Round 7 stop!)
    assert final_step == 130
    # Saved at Round 4 (step 120) and on clean session stop after Round 6 (step 130)
    assert saved_steps == [120, 130]


def test_hardware_fault_emergency_save_and_resume_from_last(tmp_path: Path):
    """Simulate a mid-session hardware/cable fault, verify emergency save + optimizer pruning, and resume cleanly."""
    from lerobot.common.train_utils import get_step_checkpoint_dir, update_last_checkpoint
    from lerobot.rl.online_rounds import (
        OPTIMIZER_STATE_FILENAME,
        load_online_optimizer_state,
    )
    from lerobot.rl.stochastic_rounding_adamw import StochasticRoundingAdamW
    from lerobot.utils.constants import TRAINING_STATE_DIR

    raw_ep_root = _create_synthetic_raw_rollout_root(
        tmp_path / "seed_raw",
        episodes_spec=[{"frames": 60, "intervene_span": (20, 45), "episode_success": True}],
        fps=30,
    )
    run_dir = tmp_path / "fault_run"

    def _make_cfg(*, resume: bool):
        return SimpleNamespace(
            output_dir=str(run_dir),
            job_name="test_fault_resume",
            seed=42,
            batch_size=8,
            log_freq=10,
            save_checkpoint=True,
            skip_critic=True,
            diverse=SimpleNamespace(enabled=False),
            online_rounds=OnlineRoundsConfig(
                enabled=True,
                max_rounds=5,
                collect_seconds=3600.0,
                episodes_per_round=1,
                train_seconds=None,
                steps_per_round=4,
                online_batch_size=4,
                online_gradient_accumulation_steps=1,
                online_lr_scale=0.5,
                online_ratio=0.5,
                save_after_each_round=True,
                save_every_n_rounds=4,
                save_optimizer_state=True,
                keep_only_latest_optimizer_state=True,
                resume_from_last=resume,
                merge_session_dataset=False,
            ),
            dataset=SimpleNamespace(
                repo_id="local/test_online_round",
                sources=[],
                image_transforms=SimpleNamespace(enable=False),
                max_episodes=None,
                revision=None,
                video_backend="pyav",
            ),
            policy=SimpleNamespace(
                task="build on the green board",
                eval_subtasks=["pick tan 2x4 by the brown marker"],
                eval_speed="fast",
                chunk_size=12,
                n_action_steps=12,
                image_stride=1,
                storage_device="cpu",
                offline_steps=10,
                gradient_accumulation_steps=2,
                optimizer_grad_clip_norm=1.0,
                input_features={
                    "observation.images.top": SimpleNamespace(shape=(3, 64, 64)),
                    "observation.images.wrist": SimpleNamespace(shape=(3, 64, 64)),
                    "observation.state": SimpleNamespace(shape=(7,)),
                },
                image_storage_dtype="uint8",
                image_storage_size=(64, 64),
                reward_normalization_constant=1.0,
                terminal_failure_reward=-1.0,
                critic_reward_mode="episode",
                critic_mistake_penalty=0.0,
                advantage_bootstrap_subtasks=False,
                gripper_torque=None,
                velocity=False,
                tip_target=False,
                depth_gripper_event_loss=None,
                future_visual_loss=None,
                memory=None,
            ),
            env=SimpleNamespace(fps=30),
            tolerance_s=1e-4,
        )

    cfg1 = _make_cfg(resume=False)
    seed_annot = annotate_online_round(raw_ep_root, tmp_path / "seed_annotated", cfg=cfg1)
    assert seed_annot.annotated_root is not None
    main_ds = load_offline_dataset(
        cfg1,
        OfflineDatasetSource(
            name="seed",
            root=str(seed_annot.annotated_root),
            repo_id="local/test_online_round",
            weight=100.0,
            normalization_source=True,
        ),
    )
    off_buf = ReplayBuffer.from_lerobot_dataset(
        main_ds,
        device="cpu",
        state_keys=["observation.images.top", "observation.images.wrist", "observation.state"],
        storage_device="cpu",
        optimize_memory=True,
        image_storage_dtype="uint8",
        image_storage_size=(64, 64),
    )
    materialize_dataset_labels(off_buf, main_ds, main_ds, 0, is_main_process=True)

    def _real_disk_save_fn(*, cfg, step, total_steps, policy, **_kw):
        cdir = get_step_checkpoint_dir(Path(cfg.output_dir), total_steps, step)
        (cdir / "pretrained_model").mkdir(parents=True, exist_ok=True)
        torch.save(policy.state_dict(), cdir / "pretrained_model" / "weights.pt")
        (cdir / TRAINING_STATE_DIR).mkdir(parents=True, exist_ok=True)
        torch.save({"step": step}, cdir / TRAINING_STATE_DIR / "training_state.pt")
        update_last_checkpoint(cdir)

    class _MockTrainer:
        def wrap_inference_postprocessor(self, post):
            return post

        def prepare_buffer(self, buffer, _cfg):
            buffer.use_drq = False
            buffer.include_next_state = False

        def sync_subtask_vocabulary(self, *_a, **_kw):
            pass

        def update_actor(self, policy, optimizers, online_iter, **_kw):
            batch = next(online_iter)
            pred = policy(batch["state"]["observation.state"].float())
            loss = (pred - batch["action"][:, 0].float()).pow(2).mean()
            optimizers["policy"].zero_grad()
            loss.backward()
            optimizers["policy"].step()
            return {"loss_actor": float(loss.item())}

        def log_metrics(self, **_kw):
            pass

        def save_training_state(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    import shutil

    class _FaultOnRound3Collector:
        def __init__(self, **_kw):
            self.closed = False

        def open(self):
            pass

        def close(self):
            self.closed = True

        def collect_round(self, *, round_index, round_dir, **_kw):
            dst_raw = round_dir / "raw_dataset"
            shutil.copytree(raw_ep_root, dst_raw)
            # Rounds 1 & 2 succeed; Round 3 hits a USB/camera disconnect mid-episode!
            return RoundCollectionOutput(
                round_index=round_index,
                round_dir=round_dir,
                raw_root=dst_raw,
                episodes_completed=1,
                frames_recorded=60,
                discarded_episodes=set(),
                stop_session_requested=False,
                wall_seconds=1.0,
                hardware_fault=(round_index == 3),
            )

    model1 = nn.Linear(7, 7)
    opt1 = StochasticRoundingAdamW(model1.parameters(), lr=1e-3, seed=7)
    sched1 = torch.optim.lr_scheduler.LambdaLR(opt1, lr_lambda=lambda _s: 1.0)
    runtime = SimpleNamespace(num_processes=1, device=torch.device("cpu"))

    with (
        patch("lerobot.rl.online_rounds.OnlineRoundCollector", _FaultOnRound3Collector),
        patch("lerobot.rl.online_rounds.get_offline_dataset_weights", return_value=[100.0]),
    ):
        step_at_fault = run_online_rounds(
            cfg=cfg1,
            trainer=_MockTrainer(),
            policy=model1,
            raw_policy=model1,
            optimizers={"policy": opt1},
            schedulers={"policy": sched1},
            preprocessor=None,
            postprocessor=None,
            offline_buffers=[off_buf],
            offline_dataset=main_ds,
            val_loss=None,
            aim_logger=None,
            shutdown_event=None,
            runtime=runtime,
            optimization_step=10,
            save_checkpoint_fn=_real_disk_save_fn,
        )

    # Rounds 1 and 2 trained (10 + 2*4 = 18); Round 3 faulted before training -> emergency saved step 18!
    assert step_at_fault == 18
    last_ckpt = (run_dir / "checkpoints" / "last").resolve()
    assert (last_ckpt / TRAINING_STATE_DIR / OPTIMIZER_STATE_FILENAME).is_file()
    # Partial frames from Round 3 were salvaged on disk!
    assert (run_dir / "online_rounds" / "round_003" / "annotated_dataset" / "meta" / "info.json").is_file()
    lr_at_fault = opt1.param_groups[0]["lr"]
    assert pytest.approx(lr_at_fault, rel=1e-6) == 5e-4  # scaled once by 0.5

    # Now resume from checkpoints/last after "fixing the cable" -> should start at Round 3 and run Rounds 3..5!
    cfg2 = _make_cfg(resume=True)
    model2 = nn.Linear(7, 7)
    model2.load_state_dict(torch.load(last_ckpt / "pretrained_model" / "weights.pt", weights_only=True))
    opt2 = StochasticRoundingAdamW(model2.parameters(), lr=1e-3, seed=0)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda=lambda _s: 1.0)
    resumed_step, resumed_scaled = load_online_optimizer_state(
        last_ckpt, optimizers={"policy": opt2}, schedulers={"policy": sched2}
    )
    assert resumed_step == 18
    assert resumed_scaled is True

    rounds_collected_on_resume: list[int] = []

    class _HealthyResumeCollector:
        def __init__(self, **_kw):
            pass

        def open(self):
            pass

        def close(self):
            pass

        def collect_round(self, *, round_index, round_dir, **_kw):
            rounds_collected_on_resume.append(round_index)
            dst_raw = round_dir / "raw_dataset"
            shutil.copytree(raw_ep_root, dst_raw)
            return RoundCollectionOutput(
                round_index=round_index,
                round_dir=round_dir,
                raw_root=dst_raw,
                episodes_completed=1,
                frames_recorded=60,
                discarded_episodes=set(),
                stop_session_requested=False,
                wall_seconds=1.0,
            )

    with (
        patch("lerobot.rl.online_rounds.OnlineRoundCollector", _HealthyResumeCollector),
        patch("lerobot.rl.online_rounds.get_offline_dataset_weights", return_value=[100.0]),
    ):
        final_step = run_online_rounds(
            cfg=cfg2,
            trainer=_MockTrainer(),
            policy=model2,
            raw_policy=model2,
            optimizers={"policy": opt2},
            schedulers={"policy": sched2},
            preprocessor=None,
            postprocessor=None,
            offline_buffers=[off_buf],
            offline_dataset=main_ds,
            val_loss=None,
            aim_logger=None,
            shutdown_event=None,
            runtime=runtime,
            optimization_step=resumed_step,
            save_checkpoint_fn=_real_disk_save_fn,
            online_lr_already_scaled=resumed_scaled,
        )

    # Resumed directly at Round 3 (Rounds 1 & 2 re-ingested from disk, stale round_003/raw_dataset moved aside)!
    assert rounds_collected_on_resume == [3, 4, 5]
    assert final_step == 18 + 3 * 4  # 30
    # LR was NOT double-scaled (still 5e-4, not 2.5e-4)!
    assert pytest.approx(opt2.param_groups[0]["lr"], rel=1e-6) == 5e-4
    # keep_only_latest_optimizer_state=True pruned optimizer_state.pt from earlier checkpoints (000018, 000022), keeping only 000030!
    opt_files = sorted(run_dir.glob(f"checkpoints/*/{TRAINING_STATE_DIR}/{OPTIMIZER_STATE_FILENAME}"))
    opt_real_dirs = {p.parent.parent.resolve().name for p in opt_files}
    assert opt_real_dirs == {"000030"}


def test_online_llm_annotation_prepare_rescue_quality_and_cutouts(tmp_path: Path):
    """Verify window_prepare + human-rescue quality protection + cutout episode splitting in online_llm_annotation."""
    import json
    from lerobot.rl.online_llm_annotation import (
        assemble_and_build_llm_round,
        parse_cut_spans_spec,
        prepare_llm_work_dir,
    )

    # 90 frames (3.0 s): policy drives 0..30 (drifts), human intervenes 30..90 and finishes cleanly!
    raw_root = _create_synthetic_raw_rollout_root(
        tmp_path / "raw_llm",
        episodes_spec=[{"frames": 90, "intervene_span": (30, 90), "episode_success": True}],
        fps=30,
    )
    cfg = SimpleNamespace(
        online_rounds=OnlineRoundsConfig(
            enabled=True,
            annotation_mode="agy_llm",
            sample_filter="all",
            llm_pause_for_review=False,
            llm_render_review_video=False,
            llm_speed_reference_table="outputs/annotation/passes/lego6_2026-12-30/table.json",
        ),
        policy=SimpleNamespace(
            task="build on the green board",
            eval_subtasks=["pick tan 2x4 by the brown marker"],
        ),
    )

    work_dir = tmp_path / "llm_pass"
    windows = prepare_llm_work_dir(raw_root, work_dir, cfg=cfg)
    assert "ep00" in windows
    hints = json.loads((work_dir / "ep00" / "operator_hints.json").read_text())
    assert hints["human_intervention_spans"] == [{"start": 30, "end": 90, "duration_s": 2.0}]
    assert hints["autonomous_policy_spans"] == [{"start": 0, "end": 30, "duration_s": 1.0}]

    # Simulate valid Neon Medium labels.json: one 'place' segment [0, 90) with an early policy mistake [10, 28]
    # before the human rescue at f30, while the human trajectory itself is 'high' and succeeds!
    labels_doc = {
        "window": "ep00",
        "episode": 0,
        "start": 0,
        "end": 90,
        "segments": [
            {
                "start": 0,
                "end": 90,
                "class": "place",
                "subtask": "place tan 2x4 2 down from the black marker",
                "quality": "high",
                "checks": {
                    "centred_in_wrist_view": True,
                    "decisive": True,
                    "first_close_held": True,
                },
                "evidence": "Policy drifted f10-f28; human took over on leader at f30 and seated tan 2x4 cleanly.",
            }
        ],
        "mistakes": [
            {
                "start": 10,
                "event_frame": 28,
                "type": "other",
                "note": "Autonomous policy drifted off target before human leader rescue at f30.",
            }
        ],
        "sub_episodes": [
            {
                "start": 0,
                "end": 90,
                "piece": "tan 2x4",
                "target_coords": "2 down from the black marker",
                "outcome": "success",
                "note": "Rescued by human takeover and cleanly seated.",
            }
        ],
    }
    (work_dir / "ep00" / "labels.json").write_text(json.dumps(labels_doc, indent=2))

    annot_dir = tmp_path / "annotated_full"
    res_full = assemble_and_build_llm_round(raw_root, work_dir, annot_dir, cfg=cfg)
    assert res_full.num_frames_kept == 90
    assert res_full.num_episodes_kept == 1
    assert res_full.num_mask_eligible_frames == 90  # sample_filter='all' keeps all 90 frames with true captions!

    # Check human post-rescue quality protection: frames 0..28 are 'bad' + mistake, frames 30..89 are 'high'!
    qual_df = pd.read_parquet(annot_dir / "meta" / "quality_level.parquet")
    qual_per_frame = [""] * 90
    for r in qual_df.itertuples():
        for fi in range(int(r.from_index), int(r.to_index)):
            qual_per_frame[fi] = str(r.level)
    assert all(q == "bad" for q in qual_per_frame[:29])
    assert all(q == "high" for q in qual_per_frame[30:])

    # Now cut out a bad middle span '30-48' -> splits [0, 90) into 2 separate clean episodes [0, 30) and [48, 90) (72 frames)!
    cuts = parse_cut_spans_spec("30-48", "ep00", {"ep00": 90})
    annot_cut_dir = tmp_path / "annotated_cut"
    res_cut = assemble_and_build_llm_round(raw_root, work_dir, annot_cut_dir, cfg=cfg, cuts_by_window=cuts)
    assert res_cut.num_episodes_kept == 2
    assert res_cut.num_frames_kept == 72

    # Also verify LLM-authored labels.json['cuts'] pass validate_window and are automatically removed!
    from lerobot.annotation.rebot.validate_window_labels import validate_window

    labels_doc["cuts"] = [{"start": 12, "end": 30, "reason": "autonomous policy wrist_roll/pan oscillation J1"}]
    (work_dir / "ep00" / "labels.json").write_text(json.dumps(labels_doc, indent=2))
    assert validate_window(work_dir / "ep00", lego=True, legacy_coords=False) == []
    annot_llm_cut_dir = tmp_path / "annotated_llm_cut"
    res_llm_cut = assemble_and_build_llm_round(raw_root, work_dir, annot_llm_cut_dir, cfg=cfg)
    assert res_llm_cut.num_episodes_kept == 2
    assert res_llm_cut.num_frames_kept == 72


def test_online_round_collector_rerun_multi_round_live_cameras_and_single_spawn(tmp_path: Path):
    """Regression test for Round 2+ Rerun Viewer frozen camera bug:
    - Round 1 logs a longer episode (e.g. 12 frames, pixel value ~30), then closes hardware.
    - Round 2 reopens hardware and logs a shorter episode (e.g. 5 frames, pixel value ~210), including FROZEN ticks,
      plus discard ('k') + retry Episode 2 (pixel value ~140).
    Verifies:
      1) rr.spawn is called ONLY ONCE across multi-round open -> close -> open (zero duplicate viewer windows).
      2) Every timestamp on the 'time' timeline is strictly monotonically increasing across Round 1 and Round 2
         (Round 2 never resets 'time' back to 0s behind Round 1's playhead!).
      3) Rerun's LatestAt query at Round 2's playhead resolves to Round 2's live camera images (wrist, top, wrist.depth),
         never Round 1's final frame, and Clear tombstones cleanly break episodes on 'time' without wiping /subtask.
      4) Camera + TimeSeriesView + Subtask blueprint stays active in Round 2 (never overwritten by a Subtask-only view).
    """
    import io
    import queue as pyqueue
    import threading
    from PIL import Image
    import rerun as rr

    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.processor import TransitionKey
    from lerobot.rl.online_rounds import OnlineRoundCollector
    from lerobot.rl.subtask_console import SubtaskConsole
    from lerobot.teleoperators.utils import TeleopEvents
    import lerobot.utils.visualization_utils as viz_utils

    joint_keys = [
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_yaw.pos",
        "wrist_roll.pos",
        "gripper.pos",
    ]

    # 1) Verify spawn-once contract when rerun_save=False across close_hardware_between_rounds=True:
    spawn_calls: list[dict] = []
    init_calls: list[tuple] = []
    dummy_cfg_spawn = SimpleNamespace(
        output_dir=str(tmp_path / "spawn_check"),
        use_rerun=True,
        rerun_save=False,
        inference_send_actions_to_robot=True,
        policy=SimpleNamespace(rtc_config=None),
        env=SimpleNamespace(robot=SimpleNamespace()),
    )
    fake_robot_stub = SimpleNamespace(cameras={}, subtask_scorer=None, step_reward=None)
    fake_env_stub = SimpleNamespace(robot=fake_robot_stub, close=lambda: None)
    fake_teleop_stub = SimpleNamespace(is_connected=False, get_teleop_events=lambda: {})
    with (
        patch.object(rr, "init", side_effect=lambda *a, **kw: init_calls.append((a, kw))),
        patch.object(rr, "spawn", side_effect=lambda **kw: spawn_calls.append(kw)),
        patch("lerobot.rl.online_rounds.make_robot_env", return_value=(fake_env_stub, fake_teleop_stub)),
        patch("lerobot.rl.online_rounds.make_processors", return_value=(lambda x: x, lambda x: x)),
    ):
        col_spawn = OnlineRoundCollector(dummy_cfg_spawn, trainer=SimpleNamespace(), device=torch.device("cpu"))
        col_spawn.open()
        col_spawn.close()  # close_hardware_between_rounds=True after Round 1
        col_spawn.open()   # Round 2 reopen
        col_spawn.close()
        col_spawn.open()   # Round 3 reopen
        col_spawn.close()
    assert len(init_calls) == 1
    assert len(spawn_calls) == 1

    # 2) Run a real 2-round OnlineRoundCollector session writing to an actual Rerun .rrd file!
    rrd_dir = tmp_path / "live_rrd_session"
    rrd_dir.mkdir(parents=True, exist_ok=True)
    rrd_path = rrd_dir / "rerun.rrd"

    state = {
        "round": 0,
        "pixel_val": 30,
        "depth_val": 900,
        "ep_steps": 0,
        "ep_target_len": 12,
        "idle_polls": 0,
        "episodes_started_in_round": 0,
        "env_closes": 0,
        "shared_ref": None,
        "watcher_ref": None,
    }

    def _build_raw_obs():
        pv = int(state["pixel_val"])
        dv = int(state["depth_val"])
        rgb = np.full((32, 32, 3), pv, dtype=np.uint8)
        depth = np.full((32, 32), dv, dtype=np.uint16)
        joints = {k: float(pv) * 0.1 for k in joint_keys}
        torques = {k.replace(".pos", ".torque"): 0.25 for k in joint_keys}
        return {
            "agent_pos": np.array(list(joints.values()), dtype=np.float32),
            "pixels": {"wrist": rgb.copy(), "top": rgb.copy()},
            "wrist.depth": torch.from_numpy(depth),
            **joints,
            **torques,
        }

    class _FakeEnv:
        send_actions_to_robot = True

        def __init__(self):
            self.robot = SimpleNamespace(
                name="rebot_b601_follower",
                action_features={k: float for k in joint_keys},
                cameras={
                    "wrist": SimpleNamespace(is_connected=True, thread=None, use_depth=True, height=32, width=32),
                    "top": SimpleNamespace(is_connected=True, thread=None, use_depth=False, height=32, width=32),
                },
                config=SimpleNamespace(park_pose={k.removesuffix(".pos"): 0.0 for k in joint_keys}),
                park=lambda on_step=None: (on_step({k: 0.0 for k in joint_keys}) if on_step else None),
                subtask_scorer=None,
                step_reward=None,
            )
            self._last_raw = _build_raw_obs()

        def reset(self):
            state["ep_steps"] = 0
            self._last_raw = _build_raw_obs()
            return self._last_raw, {TeleopEvents.IS_INTERVENTION: False}

        def step(self, _action):
            state["ep_steps"] += 1
            # On Round 2 Episode 1 step 2, toggle FROZEN for 2 ticks to mirror user pressing 'f' in Round 2!
            sh = state["shared_ref"]
            if state["round"] == 2 and state["episodes_started_in_round"] == 1 and sh is not None:
                if state["ep_steps"] == 2:
                    sh.frozen = True
                elif state["ep_steps"] == 4:
                    sh.frozen = False
            self._last_raw = _build_raw_obs()
            return self._last_raw, 0.0, False, False, {TeleopEvents.IS_INTERVENTION: False}

        def read_raw_observation(self):
            self._last_raw = _build_raw_obs()
            return self._last_raw

        def get_raw_observation(self):
            return self._last_raw

        def get_raw_joint_positions(self):
            return {k: float(self._last_raw[k]) for k in joint_keys}

        def close(self):
            state["env_closes"] += 1

    class _FakeTeleop:
        is_connected = True
        feedback_features = {}

        def disconnect(self):
            self.is_connected = False

        def get_teleop_events(self):
            max_eps_this_round = 1 if state["round"] == 1 else 2
            if state["episodes_started_in_round"] >= max_eps_this_round:
                return {TeleopEvents.START_EPISODE: False}
            # Allow 1 idle poll before pressing '2' so idle camera preview runs in each round/episode!
            state["idle_polls"] += 1
            if state["idle_polls"] < 2:
                return {TeleopEvents.START_EPISODE: False}
            # In Round 2, when Episode 2 is about to start, switch camera pixel/depth values so we verify
            # multi-episode transitions inside Round 2 as well!
            if state["round"] == 2 and state["episodes_started_in_round"] == 1:
                state["pixel_val"] = 220
                state["depth_val"] = 1800
            state["idle_polls"] = 0
            state["episodes_started_in_round"] += 1
            return {TeleopEvents.START_EPISODE: True}

    def _fake_make_robot_env(cfg, send_actions_to_robot=True):
        _ = (cfg, send_actions_to_robot)
        return _FakeEnv(), _FakeTeleop()

    def _fake_make_processors(_env, _teleop, _env_cfg, _dev):
        def _env_proc(tr):
            raw = tr[TransitionKey.OBSERVATION]
            out_obs = {}
            if "pixels" in raw:
                for ck, img in raw["pixels"].items():
                    t_img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    out_obs[f"observation.images.{ck}"] = t_img
            if "wrist.depth" in raw:
                out_obs["wrist.depth"] = raw["wrist.depth"]
            q = [float(raw.get(k, 0.0)) for k in joint_keys]
            out_obs["observation.state"] = torch.tensor([q], dtype=torch.float32)
            tr = dict(tr)
            tr[TransitionKey.OBSERVATION] = out_obs
            return tr

        def _act_proc(tr):
            tr = dict(tr)
            done_now = state["ep_steps"] + 1 >= state["ep_target_len"]
            tr[TransitionKey.REWARD] = 1.0 if done_now else 0.0
            tr[TransitionKey.DONE] = done_now
            tr[TransitionKey.TRUNCATED] = False
            tr[TransitionKey.COMPLEMENTARY_DATA] = {}
            tr[TransitionKey.INFO] = {
                TeleopEvents.IS_INTERVENTION: False,
                TeleopEvents.SUCCESS: done_now,
                TeleopEvents.TERMINATE_EPISODE: done_now,
            }
            return tr

        _env_proc.reset = lambda: None
        _act_proc.reset = lambda: None
        return _env_proc, _act_proc

    class _StubRecorder:
        def __init__(self, *_a, **_kw):
            self.frames = 0
            self.episodes = 0
            self.dataset = SimpleNamespace(meta=SimpleNamespace(total_frames=0, total_episodes=0))

        def add_frame(self, *_a, **_kw):
            self.frames += 1

        def save_episode(self, **_kw):
            self.episodes += 1
            self.dataset.meta.total_episodes = self.episodes
            self.dataset.meta.total_frames = self.frames

        def finalize(self):
            pass

    class _DummyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(
                rtc_config=RTCConfig(enabled=True, execution_horizon=4, blend_horizon=4, replan_steps=8),
                action_encoding="absolute",
                chunk_size=12,
                output_features={"action": SimpleNamespace(shape=(7,))},
            )

        def reset(self):
            pass

        def predict_action_chunk(self, *_a, **_kw):
            return torch.zeros(1, 12, 7, dtype=torch.float32)

    class _DummyTrainer:
        def subtask_vocabulary(self, _pre):
            return ["pick tan 2x4 by the brown marker", "return home"]

        def build_inference_batch(self, *_a, **_kw):
            return {}

    cfg = SimpleNamespace(
        output_dir=str(rrd_dir),
        use_rerun=True,
        rerun_save=True,
        record_inference_videos=False,
        inference_send_actions_to_robot=True,
        episode_logging_freq=0,
        online_rounds=OnlineRoundsConfig(
            enabled=True,
            collect_seconds=3600.0,
            episodes_per_round=1,
            close_hardware_between_rounds=True,
        ),
        policy=SimpleNamespace(
            task="build on the green board",
            rtc_config=RTCConfig(enabled=True, execution_horizon=4, blend_horizon=4, replan_steps=8),
            eval_subtasks=["pick tan 2x4 by the brown marker", "place tan 2x4 2 down from the black marker"],
            eval_home_subtask="return home",
            caption_include_motion=False,
            image_stride=1,
            memory=None,
            pointmap_config=None,
            tip_target=False,
            use_wrist_depth=False,
            input_features={
                "observation.images.wrist": SimpleNamespace(shape=(3, 32, 32)),
                "observation.images.top": SimpleNamespace(shape=(3, 32, 32)),
                "observation.state": SimpleNamespace(shape=(7,)),
            },
            output_features={"action": SimpleNamespace(shape=(7,))},
            action_dim=7,
        ),
        env=SimpleNamespace(
            fps=30,
            features={
                "observation.images.wrist": SimpleNamespace(shape=(3, 32, 32)),
                "observation.images.top": SimpleNamespace(shape=(3, 32, 32)),
                "observation.state": SimpleNamespace(shape=(7,)),
            },
            features_map={
                "observation.images.wrist": "observation.images.wrist",
                "observation.images.top": "observation.images.top",
                "observation.state": "observation.state",
                "action": "action",
            },
            robot=SimpleNamespace(
                type="rebot_b601_follower",
                cameras={
                    "wrist": SimpleNamespace(use_depth=True, height=32, width=32),
                    "top": SimpleNamespace(use_depth=False, height=32, width=32),
                },
            ),
        ),
    )

    sent_blueprints = []
    orig_send_blueprint = rr.send_blueprint
    orig_watcher_init = _ParkedRoundKeyWatcher.__init__

    def _spy_watcher_init(self, shared_state, **kw):
        orig_watcher_init(self, shared_state, **kw)
        state["shared_ref"] = shared_state
        state["watcher_ref"] = self

    def _spy_send_blueprint(bp, *a, **kw):
        sent_blueprints.append((state["round"], type(bp).__name__))
        return orig_send_blueprint(bp, *a, **kw)

    collector = OnlineRoundCollector(cfg=cfg, trainer=_DummyTrainer(), device=torch.device("cpu"))
    policy = _DummyPolicy()

    with (
        patch("lerobot.rl.online_rounds.make_robot_env", side_effect=_fake_make_robot_env),
        patch("lerobot.rl.online_rounds.make_processors", side_effect=_fake_make_processors),
        patch("lerobot.rl.online_rounds.OnlineEpisodeRecorder", _StubRecorder),
        patch.object(SubtaskConsole, "start", lambda self: None),
        patch.object(SubtaskConsole, "stop", lambda self: None),
        patch.object(_ParkedRoundKeyWatcher, "__init__", _spy_watcher_init),
        patch.object(_ParkedRoundKeyWatcher, "start", lambda self: None),
        patch.object(_ParkedRoundKeyWatcher, "stop", lambda self: None),
        patch.object(rr, "send_blueprint", side_effect=_spy_send_blueprint),
    ):
        # Round 1: longer episode (12 steps, pixel_val=30, depth_val=900)
        state.update(round=1, pixel_val=30, depth_val=900, ep_target_len=12, episodes_started_in_round=0, idle_polls=0)
        out1 = collector.collect_round(
            round_index=1,
            round_dir=tmp_path / "r1",
            policy=policy,
            preprocessor=None,
            inference_postprocessor=None,
            shutdown_event=threading.Event(),
        )
        assert out1.episodes_completed == 1
        assert state["env_closes"] == 1  # hardware closed between rounds!
        step_after_r1 = collector._rerun_step
        assert step_after_r1 >= 12

        # Round 2: SHORTER episodes (6 steps each < Round 1's 12 steps!):
        # Collect 2 episodes in Round 2 (Ep 1 pixel_val=150 with FROZEN toggle, Ep 2 pixel_val=220)
        cfg.online_rounds.episodes_per_round = 2
        state.update(round=2, pixel_val=150, depth_val=1400, ep_target_len=6, episodes_started_in_round=0, idle_polls=0)
        out2 = collector.collect_round(
            round_index=2,
            round_dir=tmp_path / "r2",
            policy=policy,
            preprocessor=None,
            inference_postprocessor=None,
            shutdown_event=threading.Event(),
        )
        assert out2.episodes_completed == 2
        assert collector._rerun_step > step_after_r1

    rr.disconnect()

    # Blueprint check: Round 2 NEVER reverted to a bare TextDocumentView-only blueprint; it kept Horizontal(Grid, Subtask)!
    r2_bp_types = [bp_type for r_idx, bp_type in sent_blueprints if r_idx == 2]
    assert "TextDocumentView" not in r2_bp_types
    assert "Horizontal" in r2_bp_types

    # Inspect the saved .rrd recording directly using Rerun's dataframe engine!
    rec = rr.dataframe.load_recording(str(rrd_path))
    rows = list(rec.view(index="time", contents="/**").fill_latest_at().select())
    assert len(rows) > 20

    times_ns = [int(b.column("time")[0].as_py().value) for b in rows]
    assert all(t1 < t2 for t1, t2 in zip(times_ns, times_ns[1:])), "Rerun timeline timestamps must be strictly increasing!"

    # Verify Clear tombstones were actually recorded on the 'time' timeline (including across Round 2's new thread!)
    assert any(c.entity_path == "/" and "Clear" in c.component for c in rec.schema().component_columns())
    cleared_break_rows = [
        b for b in rows if not b.column("/observation.wrist:EncodedImage:blob")[0].as_py()
    ]
    assert len(cleared_break_rows) >= 3  # R1 start (after idle preview), R2 Ep1 start, R2 Ep2 start

    # At the final playhead position (Follow-latest mode in Rerun Viewer), wrist, top, and wrist.depth
    # MUST show Round 2 Episode 2's live frame (pixel ~220, depth == 1800), NEVER Round 1's frame (pixel ~30)!
    final_row = rows[-1]
    for cam_col in ("/observation.wrist:EncodedImage:blob", "/observation.top:EncodedImage:blob"):
        blob = bytes(final_row.column(cam_col)[0].as_py()[0])
        arr = np.asarray(Image.open(io.BytesIO(blob)))
        assert float(arr.mean()) > 200.0, f"Expected Round 2 Ep 2 bright frame (~220) at playhead, got {arr.mean():.1f}"

    depth_blob = bytes(final_row.column("/observation.wrist.depth:DepthImage:buffer")[0].as_py()[0])
    depth_arr = np.frombuffer(depth_blob, dtype=np.uint16)
    assert int(depth_arr[0]) == 1800

    subtask_texts = final_row.column("/subtask:TextDocument:text")[0].as_py()
    assert subtask_texts and "online_round_002" in subtask_texts[0]

    # 3) Layer-2 fallback test: even if a second _rerun_log_worker thread receives timestamps starting back at 0.0s
    # in the same session without advancing shared.rerun_step, _rerun_log_worker rebases strictly forward!
    from lerobot.rl.rtc_actor_runtime import RTCSharedState, _rerun_log_worker, _stop_rerun_worker

    fallback_rrd = tmp_path / "fallback.rrd"
    viz_utils.reset_rerun_session_state()
    rr.init("test_rebase_fallback", spawn=False)
    rr.save(str(fallback_rrd))

    for round_i, pix in ((1, 40), (2, 200)):
        q = pyqueue.Queue(maxsize=16)
        sh = RTCSharedState()
        th = threading.Thread(target=_rerun_log_worker, args=(q, sh, None), daemon=True)
        th.start()
        if round_i == 2:
            q.put("clear")  # bare legacy "clear" on a brand-new thread before any set_time!
        # Deliberately pass t_s starting at 0.0s in BOTH rounds (10 steps in R1 up to 0.30s, only 3 steps in R2!)
        n_steps = 10 if round_i == 1 else 3
        for s in range(n_steps):
            q.put((s, s / 30.0, {"wrist": np.full((16, 16, 3), pix, dtype=np.uint8)}, {"gripper.pos": float(pix)}))
        sh.running = False
        _stop_rerun_worker(q, th)

    rr.disconnect()
    rec_fb = rr.dataframe.load_recording(str(fallback_rrd))
    fb_rows = list(rec_fb.view(index="time", contents="/**").fill_latest_at().select())
    fb_times = [int(b.column("time")[0].as_py().value) for b in fb_rows]
    assert len(fb_rows) == 14  # 10 R1 frames + 1 Clear + 3 R2 frames, zero timestamp collisions!
    assert all(a < b for a, b in zip(fb_times, fb_times[1:]))
    fb_blob = bytes(fb_rows[-1].column("/observation.wrist:EncodedImage:blob")[0].as_py()[0])
    fb_img = np.asarray(Image.open(io.BytesIO(fb_blob)))
    assert float(fb_img.mean()) > 180.0


def test_val_loss_freq_decoupled_from_log_freq(tmp_path: Path):
    """val_loss runs every val_loss_freq steps while train metrics still log every log_freq steps."""
    import shutil
    import yaml
    from lerobot.configs.datasets import DatasetConfig
    from lerobot.configs.train import RLTrainPipelineConfig

    repo_root = Path(__file__).resolve().parents[3]
    raw_yaml = yaml.safe_load((repo_root / "config_rl.yaml").read_text())
    assert raw_yaml["log_freq"] == 20
    assert raw_yaml["val_loss_freq"] == 100

    bad_cfg = RLTrainPipelineConfig(
        dataset=DatasetConfig(repo_id="dummy/repo"),
        output_dir=tmp_path / "bad_out",
        val_loss_freq=0,
    )
    with pytest.raises(ValueError, match="val_loss_freq must be > 0"):
        bad_cfg.validate()

    raw_ep_root = _create_synthetic_raw_rollout_root(
        tmp_path / "seed_raw",
        episodes_spec=[{"frames": 60, "intervene_span": (15, 45), "episode_success": True}],
        fps=30,
    )
    main_root = _create_synthetic_main_dataset_root(tmp_path / "main_ds", num_frames=80)
    main_ds = LeRobotDataset(repo_id="local/main", root=main_root)

    cfg = SimpleNamespace(
        output_dir=str(tmp_path / "run"),
        skip_critic=True,
        batch_size=8,
        log_freq=2,
        val_loss_freq=5,
        save_optimizer_state=False,
        keep_only_latest_optimizer_state=True,
        online_rounds=OnlineRoundsConfig(
            enabled=True,
            max_rounds=1,
            episodes_per_round=1,
            steps_per_round=11,  # steps 0..10
            online_ratio=0.5,
            online_batch_size=4,
            online_gradient_accumulation_steps=1,
            save_after_each_round=False,
            merge_session_dataset=False,
        ),
        policy=SimpleNamespace(
            type="flux3_rl",
            task="build on the green board",
            eval_subtasks=["pick brick"],
            chunk_size=10,
            future_video_stride=1,
            predict_torque=False,
            conditioning="history",
            gradient_accumulation_steps=1,
            optimizer_grad_clip_norm=1.0,
            image_storage_dtype="uint8",
            image_storage_size=[64, 64],
            image_stride=1,
            memory=SimpleNamespace(
                history_keys=["observation.images.top", "observation.images.wrist", "observation.state"],
                history_offsets_seconds=[-1.0],
                history_key_offsets_seconds={"observation.state": [-1.0, -0.5]},
            ),
        ),
        dataset=SimpleNamespace(
            fps=30,
            sources=[SimpleNamespace(name="lego_base", root=str(main_root), weight=100.0, normalization_source=True)],
        ),
    )

    off_buf = ReplayBuffer.from_lerobot_dataset(
        main_ds,
        device="cpu",
        state_keys=["observation.images.top", "observation.images.wrist", "observation.state"],
        storage_device="cpu",
        optimize_memory=True,
        image_storage_dtype="uint8",
        image_storage_size=(64, 64),
    )
    materialize_dataset_labels(off_buf, main_ds, main_ds, 0, is_main_process=True)

    model = nn.Linear(7, 7)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)

    val_called_at: list[int] = []
    logged_steps_with_val: list[int] = []
    logged_steps_all: list[int] = []
    current_step_box = [0]

    def _fake_val_loss(_pol):
        val_called_at.append(current_step_box[0])
        return {"val_loss_actor": 0.42}

    class _MockTrainer:
        def wrap_inference_postprocessor(self, post):
            return post

        def prepare_buffer(self, buffer, _cfg):
            buffer.use_drq = False
            buffer.include_next_state = False

        def sync_subtask_vocabulary(self, *_a, **_kw):
            pass

        def update_actor(self, policy, optimizers, online_iter, optimization_step, **_kw):
            current_step_box[0] = int(optimization_step)
            batch = next(online_iter)
            pred = policy(batch["state"]["observation.state"].float())
            loss = (pred - batch["action"][:, 0].float()).pow(2).mean()
            optimizers["policy"].zero_grad()
            loss.backward()
            optimizers["policy"].step()
            return {"loss_actor": float(loss.item())}

        def log_metrics(self, *, training_infos, step, **_kw):
            logged_steps_all.append(int(step))
            if "val_loss_actor" in training_infos:
                logged_steps_with_val.append(int(step))

        def save_training_state(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    class _FakeCollector:
        def __init__(self, **_kw):
            pass

        def open(self):
            pass

        def close(self):
            pass

        def collect_round(self, *, round_index, round_dir, **_kw):
            dst_raw = round_dir / "raw_dataset"
            shutil.copytree(raw_ep_root, dst_raw)
            return RoundCollectionOutput(
                round_index=round_index,
                round_dir=round_dir,
                raw_root=dst_raw,
                episodes_completed=1,
                frames_recorded=60,
                discarded_episodes=set(),
                stop_session_requested=False,
                wall_seconds=1.0,
            )

    runtime = SimpleNamespace(num_processes=1, device=torch.device("cpu"))
    with (
        patch("lerobot.rl.online_rounds.OnlineRoundCollector", _FakeCollector),
        patch("lerobot.rl.online_rounds.get_offline_dataset_weights", return_value=[100.0]),
    ):
        final_step = run_online_rounds(
            cfg=cfg,
            trainer=_MockTrainer(),
            policy=model,
            raw_policy=model,
            optimizers={"policy": opt},
            schedulers={"policy": sched},
            preprocessor=None,
            postprocessor=None,
            offline_buffers=[off_buf],
            offline_dataset=main_ds,
            val_loss=_fake_val_loss,
            aim_logger=None,
            shutdown_event=None,
            runtime=runtime,
            optimization_step=0,
            save_checkpoint_fn=lambda **_kw: None,
        )

    assert final_step == 11
    assert val_called_at == [0, 5, 10]
    assert logged_steps_with_val == [0, 5, 10]
    assert {0, 2, 4, 5, 6, 8, 10} <= set(logged_steps_all)


