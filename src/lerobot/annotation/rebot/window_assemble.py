"""The agents' window labels of a pass (annotation_rubric.md, 2026-12-30) -> one table, per-frame labels and a review page.

    uv run python -m lerobot.annotation.rebot.window_assemble <work> [<table.json of another pass>]

Reads every <work>/<name>/labels.json (+ window.json, signals.csv of `window_prepare`). Writes in <work>:

| file | content |
|---|---|
| table.json | one row per segment: labels, active & raw tip speed + speed level (`low` / `neutral` / `fast`), tip path measures (`tip_motion`), 3-way quality (`high` / `neutral` / `bad`) |
| mistakes.json | the mistakes, each with its window |
| frames.csv | per frame, what the prompt gets: `quality` (`high` / `neutral` / `bad`), `high` (bool), `mistake`, and 3D FK `motion`, looking 1 s ahead |
| review.md | the same as tables |
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.annotation.rebot.motion_labels import compute_motion_labels, motion_phrase
from lerobot.annotation.rebot.tip_motion import measure, tip

HORIZON = 30  # frames the policy looks ahead for quality & mistake (1 s at 30 Hz)
MOVING_SPEED_THR_CM_S = 0.5
SPEED_NAMES = ("low", "neutral", "fast")
QUAL_TO_RANK = {"bad": 0, "neutral": 1, "high": 2}
RANK_TO_QUAL = {0: "bad", 1: "neutral", 2: "high"}

WORK = Path(sys.argv[1])

rows, mistakes, sub_episodes = [], [], []
for path in sorted(WORK.glob("*/labels.json")):
    name = path.parent.name
    doc = json.loads(path.read_text())
    window = json.loads((path.parent / "window.json").read_text())
    signals = pd.read_csv(path.parent / "signals.csv").set_index("frame")
    segments = sorted(doc["segments"], key=lambda s: s["start"])
    assert segments[0]["start"] == window["start"] and segments[-1]["end"] == window["end"], name
    assert all(a["end"] == b["start"] for a, b in zip(segments, segments[1:])), name
    win_mistakes = doc.get("mistakes", [])
    win_subs = sorted(doc.get("sub_episodes", []), key=lambda u: u["start"])
    for s in segments:
        touched = [m["type"] for m in win_mistakes if m["start"] < s["end"] and m["event_frame"] >= s["start"]]
        failed_sub = any(
            u.get("outcome") == "mistake" and u["start"] < s["end"] and u["end"] > s["start"]
            for u in win_subs
        )
        seg_v = signals.tip_speed_cm_s.loc[s["start"] : s["end"] - 1]
        moving_v = seg_v[seg_v >= MOVING_SPEED_THR_CM_S]
        raw_spd = float(seg_v.mean()) if len(seg_v) else 0.0
        active_spd = float(moving_v.mean()) if len(moving_v) else raw_spd
        rows.append({
            "window": name,
            "root": window["root"],
            "episode": window["episode"],
            **s,
            "speed": active_spd,
            "raw_speed": raw_spd,
            "mistake": ", ".join(touched),
            "in_failed_sub": failed_sub,
        })
    mistakes += [{"window": name, "root": window["root"], "episode": window["episode"], **m} for m in win_mistakes]
    for idx_u, u in enumerate(win_subs):
        u_mistakes = [m["type"] for m in win_mistakes if m["start"] < u["end"] and m["event_frame"] >= u["start"]]
        first_cls_in_u = next((s["class"] for s in segments if s["start"] >= u["start"] and s["start"] < u["end"]), "")
        continues_prev = bool(u.get("continues_prev")) or (
            idx_u == 0
            and int(u["start"]) == int(window["start"])
            and int(window["start"]) > 0
            and first_cls_in_u in ("place", "move", "release", "adjust", "push in")
        )
        entry = {
            "window": name,
            "root": window["root"],
            "episode": window["episode"],
            "start": int(u["start"]),
            "end": int(u["end"]),
            "piece": str(u.get("piece", "")),
            "target_coords": str(u.get("target_coords", "")),
            "outcome": str(u["outcome"]),
            "placed": u["outcome"] == "success",
            "had_mistake": bool(u_mistakes) or u["outcome"] == "mistake",
            "mistake_types": ", ".join(u_mistakes),
            "note": str(u.get("note", "")),
        }
        if (
            continues_prev
            and sub_episodes
            and sub_episodes[-1]["root"] == entry["root"]
            and sub_episodes[-1]["episode"] == entry["episode"]
            and sub_episodes[-1]["end"] == entry["start"]
        ):
            prev_u = sub_episodes[-1]
            prev_u["window"] = f"{prev_u['window']}..{name}"
            prev_u["end"] = entry["end"]
            if entry["target_coords"]:
                prev_u["target_coords"] = entry["target_coords"]
            prev_u["outcome"] = entry["outcome"]
            prev_u["placed"] = entry["placed"]
            prev_u["had_mistake"] = prev_u["had_mistake"] or entry["had_mistake"]
            comb_m = [x for x in (prev_u["mistake_types"], entry["mistake_types"]) if x]
            prev_u["mistake_types"] = ", ".join(comb_m)
            comb_n = [x for x in (prev_u["note"], entry["note"]) if x]
            prev_u["note"] = " | ".join(comb_n)
        else:
            sub_episodes.append(entry)

table = pd.DataFrame(rows)
tips = {key: tip(*key) for key in set(zip(table.root, table.episode))}
table = pd.concat([table, pd.DataFrame([measure(tips[r.root, r.episode], r.start, r.end) for r in table.itertuples()])], axis=1)
table["agent_quality"] = table.quality

quality = []
for i, r in table.iterrows():
    q_raw = r.quality if r.quality in QUAL_TO_RANK else "neutral"
    if r.mistake:
        q = "bad"
    elif r["class"] == "release":
        prev_ok = (
            i > 0
            and table.root[i - 1] == r.root
            and table.episode[i - 1] == r.episode
            and table.end[i - 1] == r.start
            and table["class"][i - 1] in ("move", "adjust")
        )
        if r.in_failed_sub:
            q = "bad" if q_raw == "bad" else "neutral"
        elif q_raw == "high" and prev_ok and quality[i - 1] != "high":
            q = quality[i - 1]
        else:
            q = q_raw
    elif r["class"] in ("place", "adjust", "push in") and r.in_failed_sub:
        q = "bad" if (q_raw == "bad" or r["class"] == "place") else "neutral"
    else:
        q = q_raw
    quality.append(q)
table["quality"] = quality

# Active fingertip speed terciles within each class (low / neutral / fast).
# Falls back to global pass terciles only when a rare class has fewer than 3 segments.
reference = pd.read_json(sys.argv[2]) if len(sys.argv) > 2 else table
global_cuts = reference.speed.quantile([1 / 3, 2 / 3]).values if len(reference) >= 3 else np.array([2.5, 4.5])
levels = {}
for cls_name, v in reference.groupby("class").speed:
    if len(v) >= 3:
        levels[cls_name] = v.quantile([1 / 3, 2 / 3]).values
table["level"] = [
    SPEED_NAMES[int(np.searchsorted(levels.get(c, global_cuts), v))]
    for c, v in zip(table["class"], table.speed)
]

# Per frame, labels describe the next 1 s:
# - quality = worst grade in [f, f + HORIZON], forced to "bad" whenever mistake is active
# - mistake = any mistake whose [start - HORIZON, event_frame] contains f
# - motion = 3D FK directional look-ahead (FB, LR, UD)
ep_motion = {key: compute_motion_labels(pts)[3] for key, pts in tips.items()}
per_frame = []
for name, part in table.groupby("window"):
    root_k, ep_k = part.root.iloc[0], int(part.episode.iloc[0])
    signs_ep = ep_motion[root_k, ep_k]
    start, end = int(part.start.min()), int(part.end.max())
    segment_ranks = np.concatenate([np.full(r.end - r.start, QUAL_TO_RANK[r.quality], dtype=np.int8) for r in part.itertuples()])
    for f in range(start, end):
        types = [m["type"] for m in mistakes if m["window"] == name and m["start"] - HORIZON <= f <= m["event_frame"]]
        worst_rank = 0 if types else int(segment_ranks[f - start : f - start + HORIZON + 1].min())
        q_frame = RANK_TO_QUAL[worst_rank]
        s_f = signs_ep[f]
        per_frame.append({
            "window": name,
            "frame": f,
            "quality": q_frame,
            "high": q_frame == "high",
            "mistake": ", ".join(types),
            "fb": int(s_f[0]),
            "lr": int(s_f[1]),
            "ud": int(s_f[2]),
            "motion": motion_phrase(s_f),
        })
per_frame = pd.DataFrame(per_frame)
per_frame.to_csv(WORK / "frames.csv", index=False)

lines = [
    "# Window labels",
    "",
    f"Speed level (`low` / `neutral` / `fast`) = active fingertip speed terciles within each class over {sys.argv[2] if len(sys.argv) > 2 else 'this folder'}.",
    "",
]
for name, part in table.groupby("window"):
    lines += [
        f"## {name} (episode {part.episode.iloc[0]})",
        "",
        "| frames | text | active cm/s | speed | quality | direct | back cm | pause s | turns | mistake |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in part.iterrows():
        lines.append(
            f"| {r.start}-{r.end} | {r.subtask} | {r.speed:.1f} | {r.level} | {r.quality} | {r.directness:.2f} | "
            f"{r.back_cm:.1f} | {r.pause_s:.1f} | {r.reversals} | {r.mistake} |"
        )
    lines.append("")
lines += ["## Mistakes", "", "| window | motion (start - event) | label on frames | type | note |", "|---|---|---|---|---|"]
lines += [
    f"| {m['window']} | {m['start']}-{m['event_frame']} | {m['start'] - HORIZON}-{m['event_frame']} | {m['type']} | {m['note'].replace('|', '/')} |"
    for m in mistakes
]
if sub_episodes:
    lines += [
        "",
        "## Sub-episodes (critic units)",
        "",
        "| window | episode | frames | piece | target_coords | outcome | had_mistake | mistakes | note |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {u['window']} | {u['episode']} | {u['start']}-{u['end']} | {u['piece']} | {u['target_coords']} | {u['outcome']} | {u['had_mistake']} | {u['mistake_types']} | {u['note'].replace('|', '/')} |"
        for u in sub_episodes
    ]
    (WORK / "sub_episodes.json").write_text(json.dumps(sub_episodes, indent=1))
(WORK / "mistakes.json").write_text(json.dumps(mistakes, indent=1))
table.to_json(WORK / "table.json", orient="records")
(WORK / "review.md").write_text("\n".join(lines) + "\n")

print(
    table.groupby("class").agg(
        n=("speed", "size"),
        high=("quality", lambda q: (q == "high").sum()),
        neutral=("quality", lambda q: (q == "neutral").sum()),
        bad=("quality", lambda q: (q == "bad").sum()),
        p10=("speed", lambda v: v.quantile(0.1)),
        p50=("speed", "median"),
        p90=("speed", lambda v: v.quantile(0.9)),
    ).round(1)
)
print(
    per_frame.groupby("window").agg(
        frames=("quality", "size"),
        high=("quality", lambda q: (q == "high").sum()),
        neutral=("quality", lambda q: (q == "neutral").sum()),
        bad=("quality", lambda q: (q == "bad").sum()),
        mistake=("mistake", lambda m: (m != "").sum()),
    )
)
if sub_episodes:
    sub_df = pd.DataFrame(sub_episodes)
    print(sub_df.groupby("outcome").agg(units=("start", "size"), with_mistake=("had_mistake", "sum")))
