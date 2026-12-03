# Data record

Generated 2026-12-03 12:15 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| tidy | 0.3718 | 20 | 84,213 | 84,213 | 0.78 |
| small3 | 0.2438 | 6 | 55,224 | 55,224 | 0.51 |
| small1 | 0.1563 | 9 | 35,394 | 35,394 | 0.33 |
| small2 | 0.1198 | 2 | 27,132 | 27,132 | 0.25 |
| small5 | 0.0683 | 5 | 15,471 | 15,471 | 0.14 |
| small4 | 0.0401 | 1 | 9,084 | 9,084 | 0.08 |
| **ReBot sampled** | **1** | **43** | **226,518** | **226,518** | **2.10** |

Diverse corpus: off.

## ReBot roots in the config

| source | root | episodes | frames | hours | sampled eps | groups (episodes / frames) |
|---|---|---|---|---|---|---|
| tidy | `outputs/data/rebot_teleop_2026-11-25-cut-v2-annotated-v1` | 20 | 84,213 | 0.78 | 20 | tidy 20 / 84,213 |
| small1 | `outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v1-annotated-v1` | 9 | 35,394 | 0.33 | 9 | small1 9 / 35,394 |
| small2 | `outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v2-annotated-v1` | 2 | 27,132 | 0.25 | 2 | small2 2 / 27,132 |
| small3 | `outputs/data/rebot_teleop_2026-12-02-small-objects-cut-v3-annotated-v1` | 6 | 55,224 | 0.51 | 6 | small3 6 / 55,224 |
| small4 | `outputs/data/rebot_val_2026-11-27-small-objects-v1-annotated-v1` | 1 | 9,084 | 0.08 | 1 | small4 1 / 9,084 |
| small5 | `outputs/data/rebot_teleop_2026-12-03-small-objects-cut-v2-annotated-v1` | 5 | 15,471 | 0.14 | 5 | small5 5 / 15,471 |
| **total** | | **43** | **226,518** | **2.10** | | |


## Validation

`outputs/data/rebot_val_2026-12-03-inference-v2-annotated-v1`: 8 episodes, 5,898 frames, 0.05 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| nut | 138 | 138 | 0 | 25 | 90,914 | 0.84 |  |
| die | 120 | 120 | 0 | 19 | 45,505 | 0.42 |  |
| screwdriver | 60 | 60 | 0 | 19 | 28,912 | 0.27 |  |
| blue plug | 46 | 46 | 0 | 16 | 21,199 | 0.20 |  |
| red plug | 39 | 39 | 0 | 14 | 15,660 | 0.14 |  |
| yellow plug | 31 | 31 | 0 | 13 | 12,873 | 0.12 |  |
| bit | 3 | 3 | 0 | 2 | 707 | 0.01 |  |
| tube | 3 | 3 | 0 | 1 | 2,322 | 0.02 |  |
| cup | 2 | 2 | 0 | 2 | 1,275 | 0.01 |  |
| bottle | 1 | 1 | 0 | 1 | 635 | 0.01 |  |
| ring | 1 | 1 | 0 | 1 | 555 | 0.01 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| grasp | 664 | 55,147 | 0.51 |
| approach | 599 | 89,993 | 0.83 |
| move | 417 | 51,257 | 0.47 |
| release | 396 | 23,923 | 0.22 |
| return home | 24 | 5,961 | 0.06 |
| reposition | 3 | 117 | 0.00 |
| insert | 2 | 120 | 0.00 |
