"""Build one new root per labelled root of a pass under annotation_rubric.md (table.json, frames.csv, windows.json).

    uv run python -m lerobot.annotation.rebot.window_labels_root outputs/annotation/passes/<pass> --suffix=-annotated-v1

Every labelled episode is taken whole (videos hardlinked) and must be covered by the windows from its first to its last
frame. The new root is ``<root><suffix>`` next to the labelled one. Writes the subtask tables of ``build_root``
(``quality`` -1: the pass grades segments high / low per class, not on the 0-4 scale) plus

- ``meta/mistakes.parquet``: the runs of frames whose ``mistake`` column in frames.csv is set (a mistake within the
  next second, the rule of the rubric);
- ``meta/speed_level.parquet``: episode_index, from_index, to_index (dataset frames), level (slow / normal / fast, the
  terciles of the segment's class). A segment without a level (a class too small for terciles) is ``normal``.

Two segments on either side of a window seam with the same subtask text become one subtask segment; their speed
levels stay separate.
"""

import argparse
import json

import pandas as pd

from lerobot.annotation.paths import WORKSPACE
from lerobot.annotation.rebot.build_root import build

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
    for root, root_table in table.groupby("root"):
        episodes = pd.read_parquet(WORKSPACE / root / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
        rows, speed, seg_qualities, high_runs, sub_rows, motion_runs = [], [], [], [], [], []
        root_subs = [u for u in sub_episodes_all if u["root"] == root]
        for episode, t in root_table.groupby("episode"):
            t = t.sort_values("start")
            n = int(episodes.loc[episode, "length"])
            assert t.start.iloc[0] == 0 and t.end.iloc[-1] == n and (t.start.values[1:] == t.end.values[:-1]).all(), (root, episode)
            segments = []
            ep_quals = []
            window = None
            for s in t.itertuples():
                is_high = s.quality == "high"
                if segments and s.window != window and segments[-1]["subtask"] == s.subtask:
                    segments[-1]["to_index"] = s.end
                    ep_quals[-1] = 5 if (ep_quals[-1] == 5 and is_high) else -1
                else:
                    segments.append(dict(from_index=s.start, to_index=s.end, subtask=s.subtask, what_happens=s.evidence))
                    ep_quals.append(5 if is_high else -1)
                window = s.window
                speed.append(dict(episode=episode, from_index=s.start, to_index=s.end, level=s.level or "normal"))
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
            hrun = (f.high != f.high.shift()).cumsum()
            for _, g in f.groupby(hrun):
                if bool(g.high.iloc[0]):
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
        # rows are in episode order, so the new episode index is the position in ``rows``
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
