"""One clip per window with the labels burned in (top | wrist, real time): how the user reviews an agent pass.

    uv run python -m lerobot.annotation.rebot.window_render <work>

Reads table.json, frames.csv and mistakes.json of `window_assemble`; writes <work>/videos/<window>.mp4. Timeline:
segments in alternating grey, frames labelled high green, frames labelled bad amber, frames labelled mistake red (all look 1 s ahead).
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path

import av
import pandas as pd

from lerobot.annotation.rebot.motion_labels import AXIS_NAMES
from lerobot.annotation.review.render_review_videos import CYAN, GREEN, GREY, RED, WHITE, YELLOW, Writer, compose

ORANGE = (235, 145, 40)


def frames(root, row, cam, start, count):
    pre = f"videos/observation.images.{cam}"
    path = root / pre / f"chunk-{int(row[pre + '/chunk_index']):03d}" / f"file-{int(row[pre + '/file_index']):03d}.mp4"
    t0 = float(row[pre + "/from_timestamp"]) + start / 30
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 0.5, 0) / float(s.time_base)), stream=s, backward=True)
        k = 0
        for f in c.decode(s):
            if float(f.pts * s.time_base) < t0 - 1 / 60:
                continue
            yield f.to_ndarray(format="rgb24")
            k += 1
            if k == count:
                break


def _render_one(args):
    work_str, name = args
    work = Path(work_str)
    table = pd.DataFrame(json.loads((work / "table.json").read_text()))
    part = table[table.window == name]
    per_frame = pd.read_csv(work / "frames.csv", keep_default_na=False)
    mistakes = json.loads((work / "mistakes.json").read_text())
    sub_episodes = json.loads((work / "sub_episodes.json").read_text()) if (work / "sub_episodes.json").exists() else []
    root = Path(part.root.iloc[0])
    episodes = pd.concat(pd.read_parquet(p) for p in (root / "meta/episodes").rglob("*.parquet")).set_index("episode_index")
    signals = pd.read_csv(work / name / "signals.csv").set_index("frame")
    episode, start, end = int(part.episode.iloc[0]), int(part.start.min()), int(part.end.max())
    n = end - start
    label = per_frame[per_frame.window == name].set_index("frame")
    has_motion = {"fb", "lr", "ud", "motion"} <= set(label.columns)
    has_qual_col = "quality" in label.columns
    timeline = [((s.start - start) / n, (s.end - start) / n, (110, 110, 110) if i % 2 else (70, 70, 70)) for i, s in enumerate(part.itertuples())]
    if has_qual_col:
        timeline += [((f - start) / n, (f + 1 - start) / n, (60, 200, 60)) for f in label.index[label.quality == "high"]]
        timeline += [((f - start) / n, (f + 1 - start) / n, ORANGE) for f in label.index[(label.quality == "bad") & (label.mistake == "")]]
    else:
        timeline += [((f - start) / n, (f + 1 - start) / n, (60, 200, 60)) for f in label.index[label.high]]
    timeline += [((f - start) / n, (f + 1 - start) / n, (230, 50, 50)) for f in label.index[label.mistake != ""]]
    out_mp4 = work / "videos" / f"{name}.mp4"
    writer = Writer(out_mp4, 30)
    row = episodes.loc[episode]
    for i, (top, wrist) in enumerate(zip(frames(root, row, "top", start, n), frames(root, row, "wrist", start, n))):
        f = start + i
        s = part[(part.start <= f) & (part.end > f)].iloc[0]
        c = s.checks
        f_qual = str(label.quality[f]) if has_qual_col else ("high" if label.high[f] else "neutral")
        s_qual = str(s.quality) if s.quality in ("high", "neutral", "bad") else ("high" if s.quality == "high" else "neutral")
        q_col = GREEN if f_qual == "high" else (ORANGE if f_qual == "bad" else GREY)
        lines = [
            (f"{name}   episode {episode}   frame {f}   gripper {signals.grip_angle[f]:.0f} deg   torque {signals.grip_torque[f]:.2f} N*m   tip {signals.tip_speed_smooth[f]:.1f} cm/s", WHITE),
            (f"SUBTASK  {s.subtask}   [{s.start}-{s.end})", YELLOW),
        ]
        if has_motion:
            fb_v, lr_v, ud_v = int(label.fb[f]), int(label.lr[f]), int(label.ud[f])
            m_str = str(label.motion[f])
            m_col = GREY if m_str == "neutral" else GREEN
            lines.append((
                f"MOTION   {m_str.upper()}   (FB: {AXIS_NAMES[0][fb_v]} | LR: {AXIS_NAMES[1][lr_v]} | UD: {AXIS_NAMES[2][ud_v]})",
                m_col,
            ))
        lines += [
            (f"SPEED    {s.level}  ({s.speed:.1f} cm/s active)", CYAN),
            (
                f"QUALITY  {f_qual.upper()}   (segment: {s_qual}   direct {s.directness:.2f}   backs off {s.back_cm:.1f} cm   longest pause {s.pause_s:.1f} s   turns {s.reversals}   agent: centred {c['centred_in_wrist_view']}, decisive {c['decisive']})",
                q_col,
            ),
        ]
        lines += [
            (f"MISTAKE  {m['type']}  motion {m['start']}-{m['event_frame']} (label from 1 s before): {m['note']}"[:230], RED)
            for m in mistakes
            if m["window"] == name and m["start"] - 30 <= f <= m["event_frame"]
        ]
        for u in sub_episodes:
            if (u["window"] == name or name in str(u["window"]).split("..")) and int(u["episode"]) == episode and u["start"] <= f < u["end"]:
                u_col = GREEN if (u["outcome"] == "success" and not u.get("had_mistake")) else (YELLOW if u["outcome"] == "success" else RED)
                lines.append((f"SUB-EP   [{u['start']}-{u['end']})  {u['piece']} -> {u['target_coords'] or 'n/a'}   outcome={u['outcome'].upper()}"[:230], u_col))
                break
        lines.append((f"why: {s.evidence}"[:330], GREY))
        note_str = s.get("note")
        if note_str and not pd.isna(note_str):
            lines.append((f"unsure: {note_str}"[:230], GREY))
        # the colour constants are BGR
        writer.write(compose([top, wrist], [(text, color[::-1]) for text, color in lines], (timeline, i / n), tile_h=480))
    writer.close()
    return f"wrote {out_mp4} {n} frames"


if __name__ == "__main__":
    WORK = Path(sys.argv[1])
    (WORK / "videos").mkdir(exist_ok=True)
    table = pd.DataFrame(json.loads((WORK / "table.json").read_text()))
    names = sorted(table.window.unique().tolist())
    env_w = os.environ.get("WINDOW_RENDER_WORKERS")
    workers = int(env_w) if env_w else min(8, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for msg in pool.map(_render_one, [(str(WORK), nm) for nm in names]):
            print(msg, flush=True)
