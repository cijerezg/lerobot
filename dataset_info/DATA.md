# Data record

Generated 2027-01-01 15:24 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| lego_base | 1 | 14 | 116,757 | 116,757 | 1.08 |
| **ReBot sampled** | **1** | **14** | **116,757** | **116,757** | **1.08** |

Diverse corpus: off.

## ReBot roots in the config

| source | root | episodes | frames | hours | sampled eps | groups (episodes / frames) |
|---|---|---|---|---|---|---|
| lego_base | `outputs/data/rebot_lego_2027-01-01-merged-v1` | 14 | 116,757 | 1.08 | 14 | lego_base 14 / 116,757 |
| **total** | | **14** | **116,757** | **1.08** | | |


## Validation

`outputs/data/rebot_val_2027-01-01-lego-cut-v1-annotated-v1`: 1 episodes, 7,641 frames, 0.07 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| brown 2x2 | 25 | 25 | 0 | 11 | 17,639 | 0.16 |  |
| white 2x2 | 22 | 22 | 0 | 10 | 16,455 | 0.15 |  |
| brown 2x4 | 21 | 21 | 0 | 9 | 16,804 | 0.16 |  |
| grey 2x4 | 21 | 21 | 0 | 10 | 15,013 | 0.14 |  |
| yellow 2x2 | 16 | 16 | 0 | 9 | 11,422 | 0.11 |  |
| grey 2x2 | 12 | 12 | 0 | 8 | 8,129 | 0.08 |  |
| white 2x6 | 12 | 12 | 0 | 7 | 10,010 | 0.09 |  |
| green 2x4 | 11 | 11 | 0 | 8 | 8,305 | 0.08 |  |
| tan 2x4 | 11 | 11 | 0 | 9 | 8,918 | 0.08 |  |
| green 2x2 | 3 | 3 | 0 | 3 | 1,560 | 0.01 |  |
|  | 2 | 2 | 0 | 2 | 266 | 0.00 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| pick | 176 | 37,186 | 0.34 |
| place | 140 | 37,761 | 0.35 |
| push | 133 | 32,891 | 0.30 |
| adjust | 28 | 5,502 | 0.05 |
| return home | 11 | 2,236 | 0.02 |
| reposition | 5 | 1,181 | 0.01 |
