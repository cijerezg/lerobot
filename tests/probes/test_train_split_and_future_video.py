"""Tests for train-vs-val diagnostics across Objective, Action Inspector, Future Video, and compare_probes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from lerobot.configs.train import ProbeConfig
from lerobot.probes.action_trace_probe import (
    _analyse,
    _fit_metrics,
    _intricacy_diagnostics,
    _render_train_vs_val_fit,
    _write_manifest as write_trace_manifest,
)
from lerobot.probes.future_video_probe import (
    FutureVideoProbeConfig,
    _resolve_cli_output_dir,
    _write_manifest as write_future_video_manifest,
    cli as future_video_cli,
    render_pack_subprocess,
    render_train_vs_val_video_plot,
    score_decoded_video,
    summarize_splits,
)
from lerobot.probes.objective import (
    _write_index as write_objective_index,
    build_summary,
    render_objective,
    render_video_objective,
)
from lerobot.probes.utils import sample_multi_source_anchors
from lerobot.scripts.compare_probes import _interactive_samples, build_compare_index, resolve_compare_sources
from lerobot.scripts.rl_offline import _VALIDATION_PROBES, _validate_probe_registry
from lerobot.scripts.view_probes import build_index


class _FakeSourceDataset:
    fps = 30

    def __init__(self, root: str, n_episodes: int = 2, n_frames_per_ep: int = 40, n_subtasks: int = 3):
        self.root = root
        self.hf_dataset = []
        for ep in range(n_episodes):
            for fr in range(n_frames_per_ep):
                self.hf_dataset.append(
                    {
                        "episode_index": torch.tensor(ep),
                        "frame_index": torch.tensor(fr),
                        "subtask_index": torch.tensor((ep + fr) % n_subtasks),
                    }
                )

    def __len__(self) -> int:
        return len(self.hf_dataset)


def test_validate_config_disables_action_trace_sim_and_enables_future_video() -> None:
    cfg_raw = yaml.safe_load(Path("config_rl_validate.yaml").read_text())
    pp_dict = cfg_raw["probe_parameters"]
    assert pp_dict["enable_action_trace"] is True
    assert pp_dict["enable_action_trace_sim"] is False
    assert pp_dict["enable_future_video"] is True
    assert pp_dict["trace_include_train"] is True
    assert pp_dict["future_video_include_train"] is True
    assert pp_dict["trace_frames"] is None
    assert pp_dict["future_video_n_frames"] == 16
    train_pp = yaml.safe_load(Path("config_rl.yaml").read_text())["probe_parameters"]
    assert pp_dict["future_video_frames"] == train_pp["future_video_frames"]
    assert pp_dict["future_video_n_frames"] == train_pp["future_video_n_frames"]
    fv_tokens = [t.strip() for t in pp_dict["future_video_frames"].split(",") if t.strip()]
    assert len(fv_tokens) == 16
    assert {t.split(":")[0] for t in fv_tokens} == {"0", "1"}

    # Every ProbeConfig field in config_rl_validate.yaml must exist and pass registry validation.
    probe_cfg = ProbeConfig(**pp_dict)
    _validate_probe_registry(probe_cfg)
    registered_flags = {spec.flag for spec in _VALIDATION_PROBES}
    assert "enable_future_video" in registered_flags

    # Verify @parser.wrap() type-hint resolution on standalone future_video_probe.cli (no NameError)
    from typing import get_type_hints

    wrapped = getattr(future_video_cli, "__wrapped__", future_video_cli)
    hints = get_type_hints(wrapped)
    assert hints["cfg"] is FutureVideoProbeConfig
    dummy_cfg = SimpleNamespace(
        probe_parameters=SimpleNamespace(output_dir="outputs/analysis/probe"),
        policy=SimpleNamespace(pretrained_path="outputs/runs/run1/checkpoints/000800/pretrained_model"),
    )
    assert _resolve_cli_output_dir(dummy_cfg).endswith("outputs/analysis/probe/validation/step_00000800/future_video")


def test_app_js_hides_action_trace_sim_and_facets_splits() -> None:
    app_js = Path("lerobot/src/lerobot/scripts/_compare_probes/app.js").read_text(encoding="utf-8")
    assert "action_trace_sim" in app_js.split("const HIDDEN=")[1].split(";")[0]
    assert "action_trace:{" in app_js
    assert "action_trace_train.html" in app_js
    assert "Split:'train'" in app_js
    assert "future_video:{" in app_js
    assert "axes:['Split','Clip','Caption']" in app_js


def test_sample_multi_source_anchors_balances_sources_and_respects_tail_margin() -> None:
    ds_a = _FakeSourceDataset("outputs/data/tidy", n_episodes=2, n_frames_per_ep=50, n_subtasks=2)
    ds_b = _FakeSourceDataset("outputs/data/small1", n_episodes=2, n_frames_per_ep=50, n_subtasks=2)
    picked = sample_multi_source_anchors(
        [("tidy", ds_a), ("small1", ds_b)],
        n_total=8,
        seed=42,
        stride=2,
        min_tail_frames=15,
    )
    assert len(picked) == 8
    sources = [src for src, _, _, _, _ in picked]
    assert sources.count("tidy") == 4
    assert sources.count("small1") == 4
    for _, _, _, fr_idx, _ in picked:
        assert fr_idx % 2 == 0
        assert fr_idx < 50 - 15

    explicit = sample_multi_source_anchors(
        [("tidy", ds_a), ("small1", ds_b)],
        n_total=2,
        seed=42,
        stride=2,
        explicit="small1:1:11,tidy:0:5",
    )
    assert [(src, ep, fr) for src, _, ep, fr, _ in explicit] == [("small1", 1, 10), ("tidy", 0, 4)]


def test_objective_video_gap_metrics_and_plots(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    timesteps = np.array([0.2, 0.5, 0.8, 0.95])

    def _rows(split: str, joint_base: float, vid_base: float) -> list[dict]:
        rows = []
        for i in range(16):
            j_loss = joint_base + 0.01 * rng.randn()
            v_loss = vid_base + 0.01 * rng.randn()
            rows.append(
                {
                    "split": split,
                    "source": split,
                    "source_root": f"outputs/data/{split}",
                    "episode_idx": i // 8,
                    "frame_idx": (i % 8) * 10,
                    "global_idx": i * 10,
                    "subtask": "grasp nut",
                    "progress": (i % 8) / 7.0,
                    "loss_total": j_loss + 0.04 * v_loss,
                    "loss_flow": j_loss + 0.04 * v_loss,
                    "loss_flow_joint": j_loss,
                    "loss_video_flow": v_loss,
                    "loss_flow_by_timestep": np.array([j_loss * 1.2, j_loss, j_loss * 0.9, j_loss * 0.8]),
                    "loss_flow_by_action_step": np.full(10, j_loss),
                    "loss_flow_by_dim": np.full(7, j_loss),
                    "loss_video_by_timestep": np.array([v_loss * 1.3, v_loss, v_loss * 0.9, v_loss * 0.7]),
                    "loss_video_by_latent_frame": np.array([v_loss * 0.8, v_loss * 1.0, v_loss * 1.2]),
                    "video_timesteps": timesteps,
                    "offset": j_loss * 0.4,
                    "shape": j_loss * 0.6,
                    "collapse": 0.05,
                    "hold_offset": 0.25,
                    "hold_shape": 0.35,
                }
            )
        return rows

    cfg = SimpleNamespace(
        policy=SimpleNamespace(train_timestep_width=1.5, chunk_size=10),
        probe_parameters=SimpleNamespace(objective_max_episodes=4, n_frames_per_episode=8, image_stride=1),
    )
    val_rows = _rows("val", joint_base=0.18, vid_base=0.26)
    train_rows = _rows("train", joint_base=0.11, vid_base=0.15)
    summary = build_summary(val_rows, train_rows, timesteps, 7, None, cfg)

    assert summary["loss_video_flow"]["z"] > 5.0
    assert summary["loss_video_flow"]["ratio"] > 1.5
    assert set(summary["loss_video_by_latent_frame"]) == {"val", "train"}

    out_dir = tmp_path / "objective"
    out_dir.mkdir()
    render_objective(summary, val_rows, train_rows, str(out_dir))
    render_video_objective(summary, val_rows, train_rows, str(out_dir))
    write_objective_index(summary, str(out_dir))

    assert (out_dir / "objective.png").stat().st_size > 0
    assert (out_dir / "video_objective.png").stat().st_size > 0
    manifest = json.loads((out_dir / "index.json").read_text())
    metric_keys = {m["key"]: m["value"] for m in manifest["metrics"]}
    assert metric_keys["loss_video_flow.z"] == pytest.approx(summary["loss_video_flow"]["z"])
    assert metric_keys["loss_video_flow.ratio"] == pytest.approx(summary["loss_video_flow"]["ratio"])
    assert metric_keys["loss_video_flow.train"] == pytest.approx(summary["loss_video_flow"]["train"])
    assert metric_keys["offset.z"] == pytest.approx(summary["offset"]["z"])
    panel_files = [p["file"] for p in manifest["panels"]]
    assert "video_objective.png" in panel_files


def test_action_inspector_train_split_manifest_and_compare_samples(tmp_path: Path) -> None:
    from tests.probes.test_action_inspector import FakeKinematics

    def _make_split_records(err_deg: float, src: str) -> list[dict]:
        recs = []
        for idx in range(4):
            state = np.zeros(7)
            gt = np.tile(np.array([15.0 * (idx + 1), -10.0, 5.0, 0.0, 0.0, 20.0, -90.0]), (6, 1))
            pred = gt + err_deg
            rec = _analyse(
                FakeKinematics(),
                state,
                gt,
                [pred, pred + 1.0],
                table_z=0.0,
                fps=30.0,
                motor_speeds_deg_s=np.array([60.0] * 6 + [180.0]),
                joint_lower=np.array([-145, -170, -200, -80, -90, -90, -270.0]),
                joint_upper=np.array([145, 1, 1, 90, 90, 90, 0.0]),
            )
            gt_t = torch.as_tensor(gt / 30.0, dtype=torch.float32)
            pred_t = torch.as_tensor(pred / 30.0, dtype=torch.float32)
            hold_t = torch.zeros_like(gt_t)
            rec["norm"] = {"pred": pred_t, "gt": gt_t, "hold": hold_t}
            rec["metrics"].update(
                {
                    "path_mse": float((pred_t - gt_t).square().mean()),
                    "mse_norm": float((pred_t - gt_t).square().mean()),
                    "target_intricacy_arm": 0.2 + 0.1 * idx,
                    "target_signal_energy_arm": 1.0 + idx,
                    "gripper_transition": idx % 2 == 0,
                }
            )
            rec.update(source=src, episode=idx % 2, frame=idx * 30, global_idx=idx * 30, subtask="approach nut")
            recs.append(rec)
        return recs

    out_dir = tmp_path / "action_trace"
    out_dir.mkdir()
    val_records = _make_split_records(err_deg=6.0, src="val")
    train_records = _make_split_records(err_deg=1.5, src="tidy")
    val_fit = _fit_metrics(val_records)
    val_fit["intricacy"] = _intricacy_diagnostics(val_records, str(out_dir))
    train_fit = _fit_metrics(train_records)
    train_fit["intricacy"] = _intricacy_diagnostics(train_records, str(out_dir), suffix="_train")
    _render_train_vs_val_fit(val_records, train_records, val_fit, train_fit, str(out_dir))
    (out_dir / "action_trace.html").write_text("<html>val</html>")
    (out_dir / "action_trace_train.html").write_text("<html>train</html>")
    (out_dir / "metrics_train.csv").write_text(
        "source,episode,frame,global_idx,path_mse\noutputs/data/tidy,0,30,30,0.01\nsmall1,0,30,530,0.02\n"
    )

    manifest = write_trace_manifest(
        val_records, str(out_dir), val_fit, train_records=train_records, train_fit=train_fit
    )
    metrics_by_key = {m["key"]: m["value"] for m in manifest["metrics"]}
    assert metrics_by_key["skill_gap_train_minus_val"] > 0.0
    assert metrics_by_key["path_relative_ratio"] > 1.0
    panel_files = [p["file"] for p in manifest["panels"]]
    assert "train_vs_val_fit.png" in panel_files
    assert "action_trace_train.html" in panel_files
    assert "intricacy_vs_mse_train.png" in panel_files

    alignment, samples = _interactive_samples(out_dir, "action_trace", "action_trace_train.html")
    assert alignment == "frame"
    assert [s["key"] for s in samples] == ["tidy:0:30", "small1:0:30"]
    assert samples[0]["label"] == "tidy · episode 0 · frame 30"


def test_future_video_scoring_subprocess_render_and_viewers(tmp_path: Path) -> None:
    obs_t0 = torch.zeros(3, 1, 64, 64)
    gt_strided = torch.full((3, 3, 64, 64), 0.6)
    exact_pred = [gt_strided.clone(), gt_strided.clone()]
    static_pred = [obs_t0.expand_as(gt_strided), obs_t0.expand_as(gt_strided)]

    exact_scores = score_decoded_video(exact_pred, gt_strided, obs_t0)
    static_scores = score_decoded_video(static_pred, gt_strided, obs_t0)
    assert exact_scores["video_rgb_mse"] == pytest.approx(0.0, abs=1e-7)
    assert exact_scores["video_skill_vs_static"] == pytest.approx(1.0, abs=1e-5)
    assert static_scores["video_skill_vs_static"] == pytest.approx(0.0, abs=1e-5)

    # End-to-end subprocess MuJoCo + MP4 render on synthetic val + train anchors
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    step_dir = tmp_path / "run" / "validation" / "step_00000400"
    out_dir = step_dir / "future_video"
    out_dir.mkdir(parents=True)

    horizon, vid_h, vid_w, n_vid = 6, 96, 96, 3
    items = []
    for idx, (split, short_src, rel_file, v_mse, psnr, skill) in enumerate(
        (
            ("val", "val", "val/ep00_frame0012.mp4", 0.020, 17.0, 0.35),
            ("train", "tidy", "train/tidy_ep00_frame0024.mp4", 0.005, 23.0, 0.82),
        )
    ):
        npz_name = f"item_{idx:04d}.npz"
        gt_chunk = np.zeros((horizon, 7), dtype=np.float64)
        gt_chunk[:, 0] = np.linspace(0.0, 10.0, horizon)
        pred_chunks = np.stack([gt_chunk + (4.0 if split == "val" else 0.5), gt_chunk - 1.0], axis=0)
        np.savez(
            pack_dir / npz_name,
            rec_frames=np.full((horizon, vid_h, vid_w, 3), 180, dtype=np.uint8),
            pred_frames=np.full((2, n_vid, vid_h, vid_w, 3), 150, dtype=np.uint8),
            gt_chunk=gt_chunk,
            measured_chunk=gt_chunk,
            state_now=np.zeros(7, dtype=np.float64),
            pred_chunks=pred_chunks,
        )
        items.append(
            {
                "id": idx,
                "npz": npz_name,
                "file": rel_file,
                "split": split,
                "source": short_src,
                "short_source": short_src,
                "episode": 0,
                "frame": 12 * (idx + 1),
                "global_idx": 12 * (idx + 1),
                "subtask": "grasp screwdriver",
                "caption": "The task is to tidy up the table. The current step is grasp screwdriver.",
                "mistake": False,
                "n_vae_frames": n_vid,
                "video_rgb_mse": v_mse,
                "video_rgb_mse_best": v_mse * 0.9,
                "video_rgb_mse_sample0": v_mse,
                "video_hold_rgb_mse": 0.032,
                "video_psnr_db": psnr,
                "video_psnr_best_db": psnr + 0.5,
                "video_skill_vs_static": skill,
                "video_seed_std": 0.01,
            }
        )

    pack_json = pack_dir / "pack.json"
    pack_json.write_text(
        json.dumps(
            {
                "fps": 30.0,
                "horizon": horizon,
                "stride": 2,
                "canvas_hw": [vid_h, vid_w],
                "action_dim": 7,
                "future_cameras": ["observation.images.wrist"],
                "execute": False,
                "substeps": 5,
                "time_scale": 2.0,
                "table_z": 0.0,
                "items": items,
            }
        )
    )
    render_pack_subprocess(str(pack_json), str(out_dir))
    sim_metrics = json.loads((pack_dir / "render_metrics.json").read_text())
    for item in items:
        item.update(sim_metrics[str(item["id"])])

    assert (out_dir / "val" / "ep00_frame0012.mp4").stat().st_size > 0
    assert (out_dir / "train" / "tidy_ep00_frame0024.mp4").stat().st_size > 0

    clean_items = [{k: v for k, v in it.items() if k not in ("id", "npz")} for it in items]
    summary = summarize_splits([clean_items[0]], [clean_items[1]])
    assert summary["video_mse_ratio"] == pytest.approx(4.0)
    assert summary["video_skill_gap"] > 0.4
    assert summary["ee_err_gap_mm"] > 0.0

    render_train_vs_val_video_plot(summary, str(out_dir))
    write_future_video_manifest(summary, str(out_dir))
    assert (out_dir / "train_vs_val_video.png").stat().st_size > 0
    assert (out_dir / "index.json").is_file()

    # Verify both view_probes and compare_probes index future_video cleanly without stripping clip names
    single_idx = build_index(tmp_path / "run" / "validation")
    probe_entry = next(p for p in single_idx["probes"] if p["id"] == "future_video")
    assert probe_entry["group"] == "Actions"
    assert probe_entry["has_manifest"] is True

    comp_idx = build_compare_index(resolve_compare_sources([tmp_path / "run"]))
    comp_panels = {
        p["file"]: p["align"] for p in comp_idx["runs"][0]["probes"][0]["panels"]["400"]
    }
    assert comp_panels["val/ep00_frame0012.mp4"] == "val/ep00_frame0012.mp4"
    assert comp_panels["train/tidy_ep00_frame0024.mp4"] == "train/tidy_ep00_frame0024.mp4"
    assert comp_panels["train_vs_val_video.png"] == "train_vs_val_video.png"

    # Also verify check_reports.py accepts a custom config with enable_future_video
    mini_cfg = tmp_path / "mini_validate.yaml"
    mini_cfg.write_text(yaml.safe_dump({"probe_parameters": {"enable_future_video": True}}))
    res = subprocess.run(
        [sys.executable, "lerobot/scripts/probes/check_reports.py", str(mini_cfg), str(step_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "All 1 enabled probe reports complete" in res.stdout
