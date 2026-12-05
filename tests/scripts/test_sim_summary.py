import json
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import lerobot
from lerobot.scripts.compare_probes import build_compare_index, make_compare_handler, resolve_compare_sources
from lerobot.scripts.view_probes import build_index, make_handler

SCRIPT = Path(lerobot.__file__).parents[2] / "scripts" / "probes" / "sim_summary.py"
VIEWS = ("top", "wrist", "wrist_depth")


def _write_sim_tree(run_dir: Path, step: int = 1200) -> Path:
    sim_dir = run_dir / "validation" / f"step_{step:08d}" / "sim"
    # ep0 is a hard-tier nail layout, ep1 is registered but outside the default set: the summary
    # reads any registered scene it finds.
    for layout, successes in (("ep0", (True, False)), ("ep1", (False, False))):
        (sim_dir / layout / "videos").mkdir(parents=True)
        events = [
            {"episode": ep, "success": ok, "reward": 1.0 if ok else 0.2, "stage": "seated_both" if ok else "held_large",
             "events": [{"t": 3.0, "cursor": 2 if ok else 1, "why": "grasp"}]}
            for ep, ok in enumerate(successes)
        ]
        (sim_dir / layout / "subtask_events.json").write_text(json.dumps(events))
        for ep in range(len(successes)):
            for view in VIEWS:
                (sim_dir / layout / "videos" / f"ep{ep}_{view}.mp4").write_bytes(f"{layout}-{ep}-{view}".encode())
    return sim_dir


def _run_summary(sim_dir: Path) -> dict:
    subprocess.run(
        [sys.executable, str(SCRIPT), str(sim_dir)],
        check=True, capture_output=True, env={"PYTHONPATH": str(Path(lerobot.__file__).parents[1])},
    )
    return json.loads((sim_dir / "index.json").read_text())


def _serve(handler) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_sim_summary_writes_a_video_manifest_the_viewers_index(tmp_path: Path) -> None:
    sim_dir = _write_sim_tree(tmp_path / "first")

    index = _run_summary(sim_dir)

    assert index["id"] == "sim" and index["group"] == "Actions"
    values = {metric["key"]: metric["value"] for metric in index["metrics"]}
    # ep0 mean reward 0.6, ep1 0.2; both are hard-tier layouts, no easy layout in this tree.
    assert values["successes"] == 1.0 and values["episodes"] == 4.0 and values["success_rate"] == 0.25
    assert values["reward.ep0"] == 0.6 and values["reward.ep1"] == 0.2
    assert values["reward.hard"] == 0.4 and values["reward.easy"] is None and values["reward.mean"] == 0.4
    files = [panel["file"] for panel in index["panels"]]
    assert files == [f"{layout}/videos/ep{ep}_{view}.mp4" for layout in ("ep0", "ep1") for ep in (0, 1) for view in VIEWS]
    assert [panel["file"] for panel in index["panels"] if panel["primary"]] == ["ep0/videos/ep0_top.mp4", "ep1/videos/ep0_top.mp4"]
    assert all(panel["kind"] == "video" for panel in index["panels"])
    assert index["panels"][0]["caption"] == "ep0 episode 0: top"

    val_dir = sim_dir.parents[1]
    viewer = build_index(val_dir)
    probe = next(p for p in viewer["probes"] if p["id"] == "sim")
    assert probe["has_manifest"] and probe["panels"]["1200"][0]["url"] == "/asset/step_00001200/sim/ep0/videos/ep0_top.mp4"

    server, base = _serve(make_handler(val_dir))
    try:
        assert urlopen(f"{base}/asset/step_00001200/sim/ep1/videos/ep1_wrist_depth.mp4").read() == b"ep1-1-wrist_depth"
    finally:
        server.shutdown()


def test_compare_probes_aligns_sim_videos_across_runs(tmp_path: Path) -> None:
    first = _write_sim_tree(tmp_path / "first")
    _run_summary(first)
    shutil.copytree(tmp_path / "first", tmp_path / "second")
    sources = resolve_compare_sources([tmp_path / "first", tmp_path / "second"])

    index = build_compare_index(sources)

    probes = [next(p for p in run["probes"] if p["id"] == "sim") for run in index["runs"]]
    aligned = [[(panel["align"], panel["url"]) for panel in probe["panels"]["1200"]] for probe in probes]
    assert [key for key, _ in aligned[0]] == [key for key, _ in aligned[1]]
    assert aligned[0][0] == ("ep0/videos/ep0_top.mp4", "/asset/0/step_00001200/sim/ep0/videos/ep0_top.mp4")
    assert aligned[1][0] == ("ep0/videos/ep0_top.mp4", "/asset/1/step_00001200/sim/ep0/videos/ep0_top.mp4")

    server, base = _serve(make_compare_handler(sources))
    try:
        assert urlopen(f"{base}/asset/1/step_00001200/sim/ep0/videos/ep0_top.mp4").read() == b"ep0-0-top"
    finally:
        server.shutdown()


def test_sim_summary_rl_card_and_reward_hud_video(tmp_path: Path) -> None:
    import av
    import numpy as np

    from lerobot.rl.inference_video import EpisodeVideos
    from lerobot.robots.rebot_b601_sim.config_rebot_b601_sim import RebotB601SimRobotConfig
    from lerobot.robots.rebot_b601_sim.rebot_b601_sim import RebotB601Sim

    sim_dir = tmp_path / "run" / "validation" / "step_00000600" / "sim"
    for layout in ("die_cup_left_p1", "die_cup_left_near_p1"):
        layout_dir = sim_dir / layout
        layout_dir.mkdir(parents=True)
        robot = RebotB601Sim(
            RebotB601SimRobotConfig(
                scene=layout,
                fps=30,
                substeps=4,
                auto_subtasks=True,
                cameras={},
            )
        )
        robot.connect()
        try:
            assert robot.step_reward is not None
            videos = EpisodeVideos(layout_dir / "videos", ["top", "wrist"], fps=30, block=True)
            for k in range(12):
                rgb = np.full((120, 160, 3), 40 + k * 5, dtype=np.uint8)
                videos.put({"pixels": {"top": rgb, "wrist": rgb}})
                action = {f"{m}.pos": 0.0 for m in robot.motor_names}
                robot.send_action(action)
                row = robot.step_reward.step()
                row["subtask"] = "approach die"
                robot.subtask_scorer.poll()
            rl_summary = robot.step_reward.episode_summary()
            rows_snapshot = list(robot.step_reward.rows)
            videos.end_episode(
                reward_rows=rows_snapshot,
                reward_title=f"{layout} ep0: return {rl_summary['ret']:+.3f}",
            )
            videos.close()
            (layout_dir / "rl_rewards_ep0.json").write_text(json.dumps(rows_snapshot))
            events = [
                {
                    "episode": 0,
                    "success": False,
                    "reward": robot.subtask_scorer.reward,
                    "stage": robot.subtask_scorer.stage_name,
                    "events": list(robot.subtask_scorer.events),
                    **robot.subtask_scorer.episode_extra(),
                    "rl": rl_summary,
                }
            ]
            (layout_dir / "subtask_events.json").write_text(json.dumps(events))
        finally:
            robot.disconnect()

    index = _run_summary(sim_dir)
    assert (sim_dir / "rl_card.png").is_file()
    reward_vid = sim_dir / "die_cup_left_p1" / "videos" / "ep0_reward.mp4"
    assert reward_vid.is_file()
    with av.open(str(reward_vid)) as container:
        decoded = list(container.decode(video=0))
    assert len(decoded) == 12
    assert decoded[0].width % 2 == 0 and decoded[0].height % 2 == 0

    values = {m["key"]: m["value"] for m in index["metrics"]}
    assert values["rl.mean.ret"] is not None
    assert values["rl.mean.time"] == 0.0
    assert values["rl.mean.ret"] == values["rl.mean.progress"]
    assert values["rl.mean.cost"] < 0.0
    assert values["rl.mean.min_d_tip_cm"] > 0.0
    assert values["rl.tiers.small.ret"] is not None
    assert values["rl.tiers.small_near.ret"] is not None
    # Near start begins much closer to the die than park start, and earns strictly higher RL return
    assert values["rl.tiers.small_near.min_d_tip_cm"] < values["rl.tiers.small.min_d_tip_cm"]
    assert values["rl.tiers.small_near.ret"] > values["rl.tiers.small.ret"]
    assert values["rl.mean.reach"] < 0.0
    assert values["rl.mean.bonus"] >= 0.0

    primary_keys = [m["key"] for m in index["metrics"] if m["primary"]]
    assert primary_keys[:5] == [
        "rl.mean.ret",
        "rl.mean.bonus",
        "rl.mean.reach",
        "rl.mean.peak_potential",
        "rl.mean.min_d_tip_cm",
    ]
    groups = index["extra"]["viewer"]["metric_groups"]
    assert [g["title"] for g in groups] == [
        "RL Reward Terms (mean of tiers)",
        "Physical & Geometry Readouts (mean of tiers)",
        "Tier: small",
        "Tier: small_near",
    ]
    panel_files = [p["file"] for p in index["panels"]]
    assert panel_files[0] == "rl_card.png"
    assert "die_cup_left_p1/videos/ep0_reward.mp4" in panel_files
    # every layout row of the card is a clickable region that opens that layout's first reward video
    hotspots = index["extra"]["viewer"]["hotspots"]["rl_card.png"]
    assert {h["label"]: h["file"] for h in hotspots} == {
        "die_cup_left": "die_cup_left_p1/videos/ep0_reward.mp4",
        "die_cup_left_near": "die_cup_left_near_p1/videos/ep0_reward.mp4",
    }
    for h in hotspots:
        x0, y0, x1, y1 = h["rect"]
        assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0
    assert " RL Reward Card (by tier)" in (sim_dir / "summary.md").read_text()

    # Verify both view_probes and compare_probes index old (no RL) + new (with RL) checkpoints cleanly
    legacy = _write_sim_tree(tmp_path / "legacy", step=200)
    _run_summary(legacy)
    compare = build_compare_index(resolve_compare_sources([tmp_path / "legacy", tmp_path / "run"]))
    assert len(compare["runs"]) == 2
    new_sim = next(p for p in compare["runs"][1]["probes"] if p["id"] == "sim")
    assert new_sim["extra"]["600"]["viewer"]["metric_groups"][0]["title"] == "RL Reward Terms (mean of tiers)"


def test_step_reward_stage_gating_and_rescore(tmp_path: Path) -> None:
    from lerobot.robots.rebot_b601_sim.rewards import PLACED, rescore_rows

    dt = 1.0 / 30.0
    base_obj = dict(
        d_tip_m=0.20,
        fingers=0,
        off_table=False,
        lift_m=0.0,
        d_goal_m=0.30,
        d_goal0_m=0.30,
        over=False,
        inside=False,
        placed=False,
        off_desk=False,
    )
    raw_rows = [
        # 0: far away (20 cm) -> reach = -0.50 / s (time excluded)
        dict(t=dt, table_n=0.0, contact_torque=[0.0] * 6, arm_touch=[], objects={"die": dict(base_obj)}),
        # 1: close (2 cm), heavy table force -> zero table/torque/time cost (-0.05 / s), strictly higher than far away
        dict(t=2 * dt, table_n=45.0, contact_torque=[9.0] * 6, arm_touch=["world"], objects={"die": {**base_obj, "d_tip_m": 0.02}}),
        # 2: touching on table (tilted 2 cm, off_table=False) -> contact bonus (+0.15/s) + reach (-0.025/s) = +0.125/s, lift & move stay 0
        dict(t=3 * dt, table_n=15.0, contact_torque=[3.0] * 6, arm_touch=["die", "world"], objects={"die": {**base_obj, "d_tip_m": 0.01, "fingers": 2, "off_table": False, "lift_m": 0.02, "d_goal_m": 0.15}}),
        # 3: properly lifted off table (off_table=True, lift_m=3 cm) at initial goal dist -> lift activates (+0.50/s), reach=0, move=0
        dict(t=4 * dt, table_n=0.0, contact_torque=[0.5] * 6, arm_touch=["die"], objects={"die": {**base_obj, "d_tip_m": 0.04, "fingers": 2, "off_table": True, "lift_m": 0.03, "d_goal_m": 0.30}}),
        # 4: properly lifted and carried halfway to goal -> move bonus activates (+0.70/s)
        dict(t=5 * dt, table_n=0.0, contact_torque=[0.5] * 6, arm_touch=["die"], objects={"die": {**base_obj, "d_tip_m": 0.04, "fingers": 2, "off_table": True, "lift_m": 0.04, "d_goal_m": 0.15}}),
        # 5: settled & placed -> +PLACED bonus and done=True
        dict(t=6 * dt, table_n=0.0, contact_torque=[0.0] * 6, arm_touch=[], objects={"die": {**base_obj, "d_tip_m": 0.03, "fingers": 0, "off_table": True, "lift_m": 0.01, "d_goal_m": 0.0, "over": True, "inside": True, "placed": True}}),
    ]
    scored = rescore_rows(raw_rows, dt=dt)
    assert all(r["time"] == 0.0 and r["torque"] == 0.0 and r["table"] == 0.0 and r["drop"] == 0.0 for r in scored)
    # Monotone step rewards across stages without time penalty (approach < 0 < contact < lift < carry):
    assert scored[0]["reward"] < scored[1]["reward"] < 0.0 < scored[2]["reward"] < scored[3]["reward"] < scored[4]["reward"]
    assert scored[2]["lift"] == 0.0 and scored[2]["move"] == 0.0  # tilted on table -> not properly lifted
    assert scored[3]["lift"] > 0.0 and scored[3]["reach"] == 0.0 and scored[3]["move"] == 0.0
    assert scored[4]["move"] > 0.0
    assert scored[5]["place"] == PLACED and scored[5]["done"] and scored[5]["success"]
