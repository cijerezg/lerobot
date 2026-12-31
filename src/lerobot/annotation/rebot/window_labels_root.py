"""Build one new root per labelled root of a pass under annotation_rubric.md (table.json, frames.csv, windows.json).

    uv run python -m lerobot.annotation.rebot.window_labels_root outputs/annotation/passes/<pass> --suffix=-annotated-v1

Every labelled episode is taken whole (videos hardlinked) and must be covered by the windows from its first to its last
frame. The new root is ``<root><suffix>`` next to the labelled one. Writes the subtask tables of ``build_root`` plus:

- ``meta/mistakes.parquet``: runs of frames whose ``mistake`` column in frames.csv is set (1 s look-ahead);
- ``meta/speed_level.parquet``: episode_index, from_index, to_index, level (``low`` / ``neutral`` / ``fast``);
- ``meta/quality_level.parquet``: episode_index, from_index, to_index, level (``bad`` / ``neutral`` / ``high``, 1 s look-ahead);
- ``meta/quality_high.parquet``: legacy boolean high-quality runs for compatibility with critic/legacy loaders;
- ``meta/motion_level.parquet`` and ``meta/sub_episodes.parquet``.
"""

import argparse
import json

import pandas as pd

from lerobot.annotation.paths import WORKSPACE
from lerobot.annotation.rebot.build_root import build

SEG_QUAL_INT = {"high": 5, "neutral": 3, "bad": 1}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work")
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--motion-only", action="store_true", help="Only write meta/motion_level.parquet into an existing built root")
    args = parser.parse_args()
    work = WORKSPACE / args.work
    table = pd.DataFrame(json.loads((work / "table.json").read_text()))
    frames = pd.read_csv(work / "frames.csv", keep_default_na=False)
    windows = json.loads((work / "windows.json").read_text())
    sub_episodes_all = json.loads((work / "sub_episodes.json").read_text()) if (work / "sub_episodes.json").exists() else []
    frames["root"] = frames.window.map(lambda w: windows[w]["root"])
    frames["episode"] = frames.window.map(lambda w: windows[w]["episode"])
    has_motion = {"fb", "lr", "ud", "motion"} <= set(frames.columns)
    has_qual_col = "quality" in frames.columns
    for root, root_table in table.groupby("root"):
        episodes = pd.read_parquet(WORKSPACE / root / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
        rows, speed, seg_qualities, high_runs, qual_runs, sub_rows, motion_runs = [], [], [], [], [], [], []
        root_subs = [u for u in sub_episodes_all if u["root"] == root]
        for episode, t in root_table.groupby("episode"):
            t = t.sort_values("start")
            n = int(episodes.loc[episode, "length"])
            assert t.start.iloc[0] == 0 and t.end.iloc[-1] == n and (t.start.values[1:] == t.end.values[:-1]).all(), (root, episode)
            segments = []
            ep_quals = []
            window = None
            for s in t.itertuples():
                q_int = SEG_QUAL_INT.get(str(s.quality), -1)
                if segments and s.window != window and segments[-1]["subtask"] == s.subtask:
                    segments[-1]["to_index"] = s.end
                    if ep_quals[-1] > 0 and q_int > 0:
                        ep_quals[-1] = min(ep_quals[-1], q_int)
                    else:
                        ep_quals[-1] = -1
                else:
                    segments.append(dict(from_index=s.start, to_index=s.end, subtask=s.subtask, what_happens=s.evidence))
                    ep_quals.append(q_int)
                window = s.window
                lvl = str(s.level) if s.level in ("low", "neutral", "fast", "slow", "normal") else "neutral"
                if lvl == "slow":
                    lvl = "low"
                elif lvl == "normal":
                    lvl = "neutral"
                speed.append(dict(episode=episode, from_index=s.start, to_index=s.end, level=lvl))
            seg_qualities.extend(ep_quals)
            f = frames[(frames.root == root) & (frames.episode == episode)].sort_values("frame")
            assert (f.frame.values == range(n)).all(), (root, episode)
            if has_motion:
                mkey = f["fb"].astype(str) + "_" + f["lr"].astype(str) + "_" + f["ud"].astype(str)
                mrun = (mkey != mkey.shift()).cumsum()
                for _, g in f.groupby(mrun):
                    motion_runs.append(dict(
                        episode=episode,
                        from_index=int(g.frame.iloc[0]),
                        to_index=int(g.frame.iloc[-1]) + 1,
                        fb=int(g.fb.iloc[0]),
                        lr=int(g.lr.iloc[0]),
                        ud=int(g.ud.iloc[0]),
                        motion=str(g.motion.iloc[0]),
                    ))
            run = (f.mistake != f.mistake.shift()).cumsum()
            mistakes = [
                dict(from_index=int(g.frame.iloc[0]), to_index=int(g.frame.iloc[-1]) + 1, type=g.mistake.iloc[0], what_happens="")
                for _, g in f.groupby(run)
                if g.mistake.iloc[0]
            ]
            if has_qual_col:
                qseries = f.quality.astype(str)
            else:
                qseries = pd.Series(
                    ["bad" if m else ("high" if h else "neutral") for m, h in zip(f.mistake, f.high)],
                    index=f.index,
                )
            qrun = (qseries != qseries.shift()).cumsum()
            for _, g in f.groupby(qrun):
                qlvl = str(qseries.loc[g.index[0]])
                qual_runs.append(dict(episode=episode, from_index=int(g.frame.iloc[0]), to_index=int(g.frame.iloc[-1]) + 1, level=qlvl))
                if qlvl == "high":
                    high_runs.append(dict(episode=episode, from_index=int(g.frame.iloc[0]), to_index=int(g.frame.iloc[-1]) + 1))
            ep_subs = sorted([u for u in root_subs if int(u["episode"]) == int(episode)], key=lambda u: u["start"])
            for ui, u in enumerate(ep_subs):
                sub_rows.append(dict(
                    episode=episode,
                    unit_index=ui,
                    from_index=int(u["start"]),
                    to_index=int(u["end"]),
                    piece=u["piece"],
                    target_coords=u["target_coords"],
                    outcome=u["outcome"],
                    placed=bool(u["placed"]),
                    had_mistake=bool(u["had_mistake"]),
                    mistake_types=u["mistake_types"],
                    note=u["note"],
                ))
            rows.append(
                dict(
                    source=root,
                    episode=episode,
                    key=f"{root.split('/')[-1]}_ep{episode:02d}",
                    frames=n,
                    keep=[0, n],
                    cuts=[],
                    task=episodes.loc[episode, "tasks"][0],
                    segments=segments,
                    mistakes=mistakes,
                    provenance=dict(kind="teleop", labels=str(work)),
                )
            )
        out = WORKSPACE / (root + args.suffix)
        if not args.motion_only:
            build(rows, out, annotator=f"{work}/table.json")
            path = out / "meta/episode_metadata.parquet"
            em = pd.read_parquet(path)
            assert len(em) == len(seg_qualities), (len(em), len(seg_qualities))
            em.assign(quality=seg_qualities).to_parquet(path, index=False)
        new = pd.read_parquet(out / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
        index = {r["episode"]: i for i, r in enumerate(rows)}
        if has_motion and motion_runs:
            mdf = pd.DataFrame(motion_runs)
            moff = mdf.episode.map(lambda e: int(new.loc[index[e], "dataset_from_index"]))
            pd.DataFrame(
                dict(
                    episode_index=mdf.episode.map(index),
                    from_index=mdf.from_index + moff,
                    to_index=mdf.to_index + moff,
                    fb=mdf.fb,
                    lr=mdf.lr,
                    ud=mdf.ud,
                    motion=mdf.motion,
                )
            ).to_parquet(out / "meta/motion_level.parquet", index=False)
        if args.motion_only:
            print("DONE motion_level.parquet", out, len(motion_runs), "runs")
            continue
        speed = pd.DataFrame(speed)
        offset = speed.episode.map(lambda e: int(new.loc[index[e], "dataset_from_index"]))
        pd.DataFrame(
            dict(
                episode_index=speed.episode.map(index),
                from_index=speed.from_index + offset,
                to_index=speed.to_index + offset,
                level=speed.level,
            )
        ).to_parquet(out / "meta/speed_level.parquet", index=False)
        qdf = pd.DataFrame(qual_runs)
        qoff = qdf.episode.map(lambda e: int(new.loc[index[e], "dataset_from_index"]))
        pd.DataFrame(
            dict(
                episode_index=qdf.episode.map(index),
                from_index=qdf.from_index + qoff,
                to_index=qdf.to_index + qoff,
                level=qdf.level,
            )
        ).to_parquet(out / "meta/quality_level.parquet", index=False)
        if high_runs:
            hdf = pd.DataFrame(high_runs)
            hoff = hdf.episode.map(lambda e: int(new.loc[index[e], "dataset_from_index"]))
            pd.DataFrame(
                dict(
                    episode_index=hdf.episode.map(index),
                    from_index=hdf.from_index + hoff,
                    to_index=hdf.to_index + hoff,
                    high=True,
                )
            ).to_parquet(out / "meta/quality_high.parquet", index=False)
        else:
            pd.DataFrame(columns=["episode_index", "from_index", "to_index", "high"]).to_parquet(out / "meta/quality_high.parquet", index=False)
        if sub_rows:
            sdf = pd.DataFrame(sub_rows)
            soff = sdf.episode.map(lambda e: int(new.loc[index[e], "dataset_from_index"]))
            pd.DataFrame(
                dict(
                    episode_index=sdf.episode.map(index),
                    unit_index=sdf.unit_index,
                    from_index=sdf.from_index + soff,
                    to_index=sdf.to_index + soff,
                    piece=sdf.piece,
                    target_coords=sdf.target_coords,
                    outcome=sdf.outcome,
                    placed=sdf.placed,
                    had_mistake=sdf.had_mistake,
                    mistake_types=sdf.mistake_types,
                    note=sdf.note,
                )
            ).to_parquet(out / "meta/sub_episodes.parquet", index=False)
        print("DONE", out, len(rows), "episodes")
