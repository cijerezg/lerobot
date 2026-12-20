"""The agents' window labels of a pass (annotation_rubric.md) -> one table, per-frame labels and a review page.

    uv run python -m lerobot.annotation.rebot.window_assemble <work> [<table.json of another pass>]

Reads every <work>/<name>/labels.json (+ window.json, signals.csv of `window_prepare`). Writes in <work>:

| file | content |
|---|---|
| table.json | one row per segment: labels, mean tip speed + level, tip path measures (`tip_motion`), quality after the fixed rules |
| mistakes.json | the mistakes, each with its window |
| frames.csv | per frame, what the prompt gets: high and mistake, both looking 1 s ahead (rubric sections 4, 5) |
| review.md | the same as tables |

Fixed quality rules on top of the agent's call: a segment a mistake overlaps is not high; a release is high only
when its preceding placement step (`move` or pre-release `adjust`) is. Speed level = terciles within the class over the segments of this folder (the frozen cuts of the
rubric, section 3, are not made yet), or over the segments of the table given second (a validation pass takes the
cuts of the training pass).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.annotation.rebot.motion_labels import AXIS_NAMES, compute_motion_labels, motion_phrase
from lerobot.annotation.rebot.tip_motion import measure, tip

HORIZON = 30  # frames the policy predicts ahead (1 s)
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
        # a mistake covers the whole motion, from its start to the event frame
        touched = [m["type"] for m in win_mistakes if m["start"] < s["end"] and m["event_frame"] >= s["start"]]
        failed_sub = any(
            u.get("outcome") == "mistake" and u["start"] < s["end"] and u["end"] > s["start"]
            for u in win_subs
        )
        rows.append({"window": name, "root": window["root"], "episode": window["episode"], **s,
                     "speed": signals.tip_speed_cm_s.loc[s["start"]:s["end"] - 1].mean(),
                     "mistake": ", ".join(touched), "in_failed_sub": failed_sub})
    mistakes += [{"window": name, "root": window["root"], "episode": window["episode"], **m} for m in win_mistakes]
    for idx_u, u in enumerate(win_subs):
        u_mistakes = [m["type"] for m in win_mistakes if m["start"] < u["end"] and m["event_frame"] >= u["start"]]
        first_cls_in_u = next((s["class"] for s in segments if s["start"] >= u["start"] and s["start"] < u["end"]), "")
        continues_prev = bool(u.get("continues_prev")) or (
            idx_u == 0 and int(u["start"]) == int(window["start"]) and int(window["start"]) > 0 and first_cls_in_u in ("move", "release", "adjust", "push in")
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
    good = r.quality == "high" and not r.mistake
    if r["class"] == "release":
        good = good and not r.in_failed_sub and i > 0 and table.root[i - 1] == r.root and table.episode[i - 1] == r.episode and table.end[i - 1] == r.start and table["class"][i - 1] in ("move", "adjust") and quality[i - 1] == "high"
    elif r["class"] in ("adjust", "push in"):
        good = good and not r.in_failed_sub
    quality.append("high" if good else None)
table["quality"] = quality
# a class with fewer than 30 segments has no cuts and gets no speed label (rubric section 3)
reference = pd.read_json(sys.argv[2]) if len(sys.argv) > 2 else table
levels = {}
for name, v in reference.groupby("class").speed:
    if len(v) >= 30:
        levels[name] = v.quantile([1 / 3, 2 / 3]).values
table["level"] = [["slow", "normal", "fast"][int(np.searchsorted(levels[c], v))] if c in levels else None for c, v in zip(table["class"], table.speed)]

# per frame, a label describes the next 1 s (the action chunk): high = that second lies in high segments,
# mistake = that second reaches into the mistaken motion (so the label starts 1 s before the motion and ends at the event);
# motion = 3D FK directional look-ahead (FB, LR, UD; rubric section 3.1), computed over the full episode trajectory.
ep_motion = {key: compute_motion_labels(pts)[3] for key, pts in tips.items()}
per_frame = []
for name, part in table.groupby("window"):
    root_k, ep_k = part.root.iloc[0], int(part.episode.iloc[0])
    signs_ep = ep_motion[root_k, ep_k]
    start, end = int(part.start.min()), int(part.end.max())
    segment_high = np.concatenate([np.full(r.end - r.start, r.quality == "high") for r in part.itertuples()])
    for f in range(start, end):
        types = [m["type"] for m in mistakes if m["window"] == name and m["start"] - HORIZON <= f <= m["event_frame"]]
        s_f = signs_ep[f]
        per_frame.append({
            "window": name,
            "frame": f,
            "high": bool(segment_high[f - start : f - start + HORIZON + 1].all()) and not types,
            "mistake": ", ".join(types),
            "fb": int(s_f[0]),
            "lr": int(s_f[1]),
            "ud": int(s_f[2]),
            "motion": motion_phrase(s_f),
        })
per_frame = pd.DataFrame(per_frame)
per_frame.to_csv(WORK / "frames.csv", index=False)

lines = ["# Window labels", "", f"Speed level = terciles within the class over the segments of {sys.argv[2] if len(sys.argv) > 2 else 'this folder'}.", ""]
for name, part in table.groupby("window"):
    lines += [f"## {name} (episode {part.episode.iloc[0]})", "",
              "| frames | text | cm/s | speed | quality | direct | back cm | pause s | turns | mistake |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in part.iterrows():
        lines.append(f"| {r.start}-{r.end} | {r.subtask} | {r.speed:.1f} | {r.level} | {r.quality or ''} | {r.directness:.2f} | {r.back_cm:.1f} | "
                     f"{r.pause_s:.1f} | {r.reversals} | {r.mistake} |")
    lines.append("")
lines += ["## Mistakes", "", "| window | motion (start - event) | label on frames | type | note |", "|---|---|---|---|---|"]
lines += [f"| {m['window']} | {m['start']}-{m['event_frame']} | {m['start'] - HORIZON}-{m['event_frame']} | {m['type']} | {m['note'].replace('|', '/')} |" for m in mistakes]
if sub_episodes:
    lines += ["", "## Sub-episodes (critic units)", "", "| window | episode | frames | piece | target_coords | outcome | had_mistake | mistakes | note |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [
        f"| {u['window']} | {u['episode']} | {u['start']}-{u['end']} | {u['piece']} | {u['target_coords']} | {u['outcome']} | {u['had_mistake']} | {u['mistake_types']} | {u['note'].replace('|', '/')} |"
        for u in sub_episodes
    ]
    (WORK / "sub_episodes.json").write_text(json.dumps(sub_episodes, indent=1))
(WORK / "mistakes.json").write_text(json.dumps(mistakes, indent=1))
table.to_json(WORK / "table.json", orient="records")
(WORK / "review.md").write_text("\n".join(lines) + "\n")

print(table.groupby("class").agg(n=("speed", "size"), high=("quality", lambda q: (q == "high").sum()),
                                 p10=("speed", lambda v: v.quantile(0.1)), p50=("speed", "median"), p90=("speed", lambda v: v.quantile(0.9))).round(1))
print(table.groupby("window").agg(n=("speed", "size"), high=("quality", lambda q: (q == "high").sum())))
print(per_frame.groupby("window").agg(frames=("high", "size"), high=("high", "sum"), mistake=("mistake", lambda m: (m != "").sum())))
if sub_episodes:
    sub_df = pd.DataFrame(sub_episodes)
    print(sub_df.groupby("outcome").agg(units=("start", "size"), with_mistake=("had_mistake", "sum")))
