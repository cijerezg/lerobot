# Data record

Generated 2026-12-27 20:52 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| lego1 | 0.6719 | 21 | 149,319 | 149,319 | 1.38 |
| lego5 | 0.1286 | 2 | 28,572 | 28,572 | 0.26 |
| lego3 | 0.08952 | 3 | 19,896 | 19,896 | 0.18 |
| lego4 | 0.06921 | 1 | 15,381 | 15,381 | 0.14 |
| lego2 | 0.04086 | 1 | 9,081 | 9,081 | 0.08 |
| **ReBot sampled** | **1** | **28** | **222,249** | **222,249** | **2.06** |

Diverse corpus: off.

## ReBot roots in the config

| source | root | episodes | frames | hours | sampled eps | groups (episodes / frames) |
|---|---|---|---|---|---|---|
| lego1 | `outputs/data/rebot_teleop_2026-12-13-lego-cut-v1-annotated-v4` | 21 | 149,319 | 1.38 | 21 | lego1 21 / 149,319 |
| lego2 | `outputs/data/rebot_teleop_2026-12-13-lego2-cut-v1-annotated-v4` | 1 | 9,081 | 0.08 | 1 | lego2 1 / 9,081 |
| lego3 | `outputs/data/rebot_teleop_2026-12-19-lego3-cut-v1-annotated-v3` | 3 | 19,896 | 0.18 | 3 | lego3 3 / 19,896 |
| lego4 | `outputs/data/rebot_teleop_2026-12-19-lego4-cut-v1-annotated-v3` | 1 | 15,381 | 0.14 | 1 | lego4 1 / 15,381 |
| lego5 | `outputs/data/rebot_teleop_2026-12-25-lego5-cut-v1-annotated-v2` | 2 | 28,572 | 0.26 | 2 | lego5 2 / 28,572 |
| **total** | | **28** | **222,249** | **2.06** | | |


## Validation

`outputs/data/rebot_val_2026-12-27-lego-merged-v1`: 2 episodes, 10,674 frames, 0.10 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| white 2x6 | 60 | 60 | 0 | 22 | 45,508 | 0.42 |  |
| white 2x2 | 48 | 48 | 0 | 16 | 26,969 | 0.25 |  |
| brown 2x4 | 35 | 35 | 0 | 18 | 26,840 | 0.25 |  |
| green 2x4 | 29 | 29 | 0 | 12 | 18,603 | 0.17 |  |
| brown 2x2 | 24 | 24 | 0 | 10 | 15,020 | 0.14 |  |
| light blue 2x4 | 19 | 19 | 0 | 10 | 11,941 | 0.11 |  |
| light blue 2x2 | 17 | 17 | 0 | 9 | 9,791 | 0.09 |  |
| tan 2x4 | 17 | 17 | 0 | 9 | 12,001 | 0.11 |  |
| white 2x4 | 17 | 17 | 0 | 10 | 9,521 | 0.09 |  |
| grey 2x4 | 13 | 13 | 0 | 7 | 9,804 | 0.09 |  |
| tan 2x2 | 11 | 11 | 0 | 3 | 6,719 | 0.06 |  |
| yellow 2x2 | 9 | 9 | 0 | 8 | 5,261 | 0.05 |  |
| green 2x2 | 5 | 5 | 0 | 5 | 3,303 | 0.03 |  |
| grey 2x2 | 5 | 5 | 0 | 3 | 2,414 | 0.02 |  |
| yellow 2x2 corner | 4 | 4 | 0 | 3 | 2,696 | 0.02 |  |
| light blue 2x2 corner | 2 | 2 | 0 | 1 | 1,316 | 0.01 |  |
| white 1x2 | 2 | 2 | 0 | 2 | 1,549 | 0.01 |  |
| grey 2x3 | 1 | 1 | 0 | 1 | 2,568 | 0.02 |  |
| orange 2x3 | 1 | 1 | 0 | 1 | 316 | 0.00 |  |
| white 1x4 | 1 | 1 | 0 | 1 | 753 | 0.01 |  |
| white 1x6 | 1 | 1 | 0 | 1 | 933 | 0.01 |  |
| white 2x2 corner | 1 | 1 | 0 | 1 | 162 | 0.00 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| pick | 346 | 71,233 | 0.66 |
| move | 293 | 54,113 | 0.50 |
| release | 283 | 18,377 | 0.17 |
| push | 255 | 52,076 | 0.48 |
| adjust | 71 | 17,553 | 0.16 |
| return home | 27 | 8,261 | 0.08 |
| reposition | 5 | 636 | 0.01 |
