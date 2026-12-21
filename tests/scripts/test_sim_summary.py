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


def test_multi_seed_variance_card_and_posthoc_sim_stats(tmp_path: Path) -> None:
    import math

    from lerobot.probes.sim_stats import benjamini_hochberg, compare_binary_counts, compare_sim_summaries, compare_two_samples
    from lerobot.scripts.compare_sim_stats import format_comparison_markdown, resolve_sim_summary

    # 1. Exact 8-vs-8 non-overlapping permutation p-value = 2 / (16 choose 8) = 2 / 12870
    cmp_clean = compare_two_samples(
        [-1.0, -0.9, -1.1, -1.05, -0.95, -1.02, -0.98, -1.01],
        [3.1, 3.3, 3.0, 3.2, 3.15, 3.25, 3.05, 3.18],
    )
    assert cmp_clean["p_perm"] == round(2.0 / math.comb(16, 8), 6)
    assert cmp_clean["wins"] == 64 and cmp_clean["losses"] == 0 and cmp_clean["win_prob"] == 1.0
    assert cmp_clean["t_welch"] > 50.0 and cmp_clean["p_welch"] < 1e-6

    # 2. Moderated Welch-t tames accidental tiny-SD blowups when prior_var reflects true tier noise
    cmp_tiny_sd = compare_two_samples(
        [-1.45, -1.42, -1.40, -1.43],
        [-1.25, -1.22, -1.20, -1.23],
        prior_var=2.25,
        prior_df=1.0,
    )
    assert cmp_tiny_sd["p_welch"] < 0.001
    assert cmp_tiny_sd["p_mod"] > 0.40  # regularized against tier variance -> not a false alarm

    # 3. Fisher exact 1/8 -> 6/8 lifts is < 0.05 (whereas 1/4 -> 4/4 is > 0.10)
    assert compare_binary_counts(1, 8, 6, 8)["p_fisher"] < 0.05
    assert compare_binary_counts(1, 4, 4, 4)["p_fisher"] > 0.10

    # 4. Benjamini-Hochberg preserves None and monotone order
    q = benjamini_hochberg([0.002, None, 0.04, 0.20])
    assert q[1] is None and q[0] < q[2] < q[3]

    # 5. End-to-end 8-seed summary + rl_card.png + /api/sim-stats + compare_sim_stats resolver
    def _make_8seed_step(run_root: Path, step: int, lift_k_near: int, base_ret: float) -> Path:
        sim_dir = run_root / "validation" / f"step_{step:08d}" / "sim"
        for layout, is_near in (("plug_box_yellow_p1", False), ("plug_box_yellow_near_p1", True)):
            ldir = sim_dir / layout
            (ldir / "videos").mkdir(parents=True)
            events = []
            for ep in range(8):
                lifted = is_near and (ep < lift_k_near)
                ret_v = (3.2 + 0.1 * ep) if lifted else (base_ret - 0.15 * ep)
                rl = {
                    "ret": ret_v,
                    "return_per_obj": ret_v,
                    "rate_per_s": ret_v / 15.0,
                    "time": 0.0,
                    "reach": -0.2 if lifted else ret_v,
                    "bonus": (ret_v + 0.2) if lifted else 0.0,
                    "contact": 1.2 if lifted else 0.0,
                    "lift": 1.4 if lifted else 0.0,
                    "move": 0.8 if lifted else 0.0,
                    "place": 0.0,
                    "progress": ret_v,
                    "progress_per_obj": ret_v,
                    "cost": -0.2 if lifted else ret_v,
                    "cost_per_s": -0.01,
                    "torque": 0.0,
                    "table": 0.0,
                    "drop": 0.0,
                    "potential0": 0.05,
                    "end_potential": 0.6 if lifted else 0.05,
                    "peak_potential": 0.6 if lifted else 0.1,
                    "placed_fraction": 0.0,
                    "drops": 0.0,
                    "off_desk": 0.0,
                    "seconds": 15.0,
                    "min_d_tip_cm": 1.2 if lifted else (4.5 + 0.2 * ep),
                    "mean_d_tip_cm": 3.0 if lifted else 8.0,
                    "end_d_tip_cm": 2.0 if lifted else 9.0,
                    "contact_s": 5.0 if lifted else 0.0,
                    "lifted_s": 3.5 if lifted else 0.0,
                    "max_lift_cm": 5.2 if lifted else 0.0,
                    "min_d_goal_cm": 8.0,
                    "max_table_n": 2.0,
                    "table_contact_s": 0.1,
                    "max_torque_x_threshold": 0.3,
                }
                events.append(
                    {
                        "episode": ep,
                        "success": False,
                        "reward": 0.4 if lifted else 0.1,
                        "stage": "lifted" if lifted else "approach",
                        "events": [{"t": 2.0, "cursor": 2 if lifted else 1, "why": "stage"}],
                        "rl": rl,
                    }
                )
            (ldir / "subtask_events.json").write_text(json.dumps(events))
        _run_summary(sim_dir)
        return sim_dir

    run_dir = tmp_path / "exp"
    sim_400 = _make_8seed_step(run_dir, 400, lift_k_near=1, base_ret=-1.2)
    sim_800 = _make_8seed_step(run_dir, 800, lift_k_near=7, base_ret=-1.1)

    assert (sim_800 / "rl_card.png").is_file()
    sum_800 = json.loads((sim_800 / "summary.json").read_text())
    near_layout = sum_800["layouts"]["plug_box_yellow_near"]
    assert near_layout["episodes"] == 8 and near_layout["lift_count"] == 7
    assert len(near_layout["rl_seeds"]) == 8
    assert sum_800["rl"]["se"]["mean"]["ret"] > 0.0
    assert "±" in (sim_800 / "summary.md").read_text()

    resolved_400, lbl_400 = resolve_sim_summary(run_dir / "validation" / "step_00000400")
    assert resolved_400 == sim_400 / "summary.json" and lbl_400 == "exp@400"
    rep = compare_sim_summaries(json.loads(resolved_400.read_text()), sum_800, metric="ret")
    near_row = next(s for s in rep["scenes"] if s["scene"] == "plug_box_yellow_near")
    assert near_row["lift"]["k_a"] == 1 and near_row["lift"]["k_b"] == 7
    assert near_row["lift"]["p_fisher"] < 0.02
    assert near_row["p_perm"] < 0.02 and near_row["q_perm"] < 0.05
    md = format_comparison_markdown(rep, label_a=lbl_400, label_b="exp@800")
    assert "plug_box_yellow_near" in md and "1/8→7/8" in md

    sources = resolve_compare_sources([run_dir / "validation" / "step_00000400", run_dir / "validation" / "step_00000800"])
    server, base = _serve(make_compare_handler(sources))
    try:
        api_rep = json.loads(urlopen(f"{base}/api/sim-stats?probe=sim&base=0&step_base=400&other=1&step_other=800&metric=ret").read())
        assert api_rep["overall"]["n_scenes"] == 2
        assert next(s for s in api_rep["scenes"] if s["scene"] == "plug_box_yellow_near")["p_perm"] == near_row["p_perm"]
    finally:
        server.shutdown()


def test_pre_held_lego_hold_scoring_and_rescore() -> None:
    from lerobot.robots.rebot_b601_sim.rewards import PLACED, needs_rescore, rescore_rows, summarize_rows

    dt = 1.0 / 30.0
    n_ticks = 360  # 12 s budget

    def _make_hold_episode(d_goals_m, *, drop_after: int | None = None, d_tip_after_drop: float = 0.16):
        rows = []
        for k, dg in enumerate(d_goals_m):
            dropped = drop_after is not None and k >= drop_after
            rows.append(
                dict(
                    t=(k + 1) * dt,
                    table_n=0.0,
                    contact_torque=[0.0] * 6,
                    arm_touch=[] if dropped else ["lego_tan_2x4"],
                    contact=0.005,  # legacy unearned contact value to test needs_rescore
                    lift=0.0,
                    move=0.0,
                    place=0.0,
                    reach=-0.0001,
                    reward=0.0049,
                    potential=0.25,
                    objects={
                        "lego_tan_2x4": dict(
                            d_tip_m=d_tip_after_drop if dropped else 0.002,
                            fingers=0 if dropped else 2,
                            off_table=not dropped,
                            lift_m=-0.03 if k > 10 else 0.0,
                            d_goal_m=float(dg),
                            d_goal0_m=0.12,
                            over=float(dg) == 0.0,
                            inside=False,
                            placed=False,
                            off_desk=False,
                        )
                    },
                )
            )
        return rows

    # 1. Dropped near start and gripper wandered away
    ep_dropped = _make_hold_episode([0.12] * n_ticks, drop_after=15)
    assert needs_rescore(ep_dropped)
    s_dropped = summarize_rows(rescore_rows(ep_dropped, dt=dt), dt=dt)
    assert not needs_rescore(rescore_rows(ep_dropped, dt=dt))

    # 2. Held tightly, drove 13 cm in the wrong direction (12 cm -> 25 cm)
    ep_wrong = _make_hold_episode([0.12 + 0.13 * (k / (n_ticks - 1)) for k in range(n_ticks)])
    s_wrong = summarize_rows(rescore_rows(ep_wrong, dt=dt), dt=dt)

    # 3. Motionless statue holding brick at d0 = 12 cm for 12 s
    ep_statue = _make_hold_episode([0.12] * n_ticks)
    s_statue = summarize_rows(rescore_rows(ep_statue, dt=dt), dt=dt)

    # 4. Carried halfway to goal (12 cm -> 6 cm in 2 s, held there)
    ep_half = _make_hold_episode([max(0.06, 0.12 - 0.06 * (k / 60.0)) for k in range(n_ticks)])
    s_half = summarize_rows(rescore_rows(ep_half, dt=dt), dt=dt)

    # 5. Carried to 1.2 cm (just outside 6.8 mm box tol) in 2 s and hovered for 10 s without reaching target
    ep_hover = _make_hold_episode([max(0.012, 0.12 - 0.108 * (k / 60.0)) for k in range(n_ticks)])
    s_hover = summarize_rows(rescore_rows(ep_hover, dt=dt), dt=dt)

    # 6. Slow success: dawdled for 9 s, then reached target (<= 6.8 mm for >= 0.25 s) around 10 s
    slow_dgs = [0.12] * 240 + [max(0.004, 0.12 - 0.116 * ((k - 240) / 50.0)) for k in range(240, 310)]
    ep_slow_ok = _make_hold_episode(slow_dgs)
    s_slow_ok = summarize_rows(rescore_rows(ep_slow_ok, dt=dt), dt=dt)

    # 7. Fast success: carried straight to target in 2.0 s + 0.25 s dwell (terminating at ~2.3 s)
    fast_dgs = [max(0.004, 0.12 - 0.116 * (k / 60.0)) for k in range(75)]
    ep_fast_ok = _make_hold_episode(fast_dgs)
    s_fast_ok = summarize_rows(rescore_rows(ep_fast_ok, dt=dt), dt=dt)

    # Zero unearned contact or lift bonus on pre-held starts; lifted_s == 0
    for s in (s_dropped, s_wrong, s_statue, s_half, s_hover, s_slow_ok, s_fast_ok):
        assert s["contact"] == 0.0 and s["lift"] == 0.0 and s["lifted_s"] == 0.0 and s["max_lift_cm"] == 0.0

    assert s_dropped["drops"] == 1
    assert not s_hover["success"] and s_hover["place"] == 0.0
    assert s_slow_ok["success"] and s_slow_ok["place"] == PLACED
    assert s_fast_ok["success"] and s_fast_ok["place"] == PLACED

    # Strict physical ordering across all 7 behaviors:
    assert (
        s_dropped["ret"]
        < s_wrong["ret"]
        < s_statue["ret"]
        < s_half["ret"]
        < s_hover["ret"]
        < s_slow_ok["ret"]
        < s_fast_ok["ret"]
    )
    # Tracking distance reports brick-to-goal cm instead of fixed 0.2 cm fingertip-to-brick
    assert s_wrong["mean_d_tip_cm"] > 15.0 and s_half["min_d_tip_cm"] == 6.0
