# Data record

Generated 2026-12-02 13:19 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| tidy | 0.417 | 20 | 84,213 | 84,213 | 0.78 |
| small3 | 0.2734 | 6 | 55,224 | 55,224 | 0.51 |
| small1 | 0.1752 | 9 | 35,394 | 35,394 | 0.33 |
| small2 | 0.1343 | 2 | 27,132 | 27,132 | 0.25 |
| **ReBot sampled** | **1** | **37** | **201,963** | **201,963** | **1.87** |

Diverse corpus: off.

## ReBot roots in the config

| source | root | episodes | frames | hours | sampled eps | groups (episodes / frames) |
|---|---|---|---|---|---|---|
| tidy | `outputs/data/rebot_teleop_2026-11-25-cut-v2-annotated-v1` | 20 | 84,213 | 0.78 | 20 | tidy 20 / 84,213 |
| small1 | `outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v1-annotated-v1` | 9 | 35,394 | 0.33 | 9 | small1 9 / 35,394 |
| small2 | `outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v2-annotated-v1` | 2 | 27,132 | 0.25 | 2 | small2 2 / 27,132 |
| small3 | `outputs/data/rebot_teleop_2026-12-02-small-objects-cut-v3-annotated-v1` | 6 | 55,224 | 0.51 | 6 | small3 6 / 55,224 |
| **total** | | **37** | **201,963** | **1.87** | | |


## Validation

`outputs/data/rebot_val_2026-11-27-small-objects-v1-annotated-v1`: 1 episodes, 9,084 frames, 0.08 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| nut | 126 | 126 | 0 | 20 | 82,432 | 0.76 |  |
| die | 108 | 108 | 0 | 14 | 41,328 | 0.38 |  |
| screwdriver | 51 | 51 | 0 | 14 | 24,237 | 0.22 |  |
| blue plug | 39 | 39 | 0 | 11 | 18,388 | 0.17 |  |
| red plug | 35 | 35 | 0 | 10 | 14,198 | 0.13 |  |
| yellow plug | 27 | 27 | 0 | 10 | 11,650 | 0.11 |  |
| bit | 3 | 3 | 0 | 2 | 707 | 0.01 |  |
| tube | 3 | 3 | 0 | 1 | 2,322 | 0.02 |  |
| cup | 2 | 2 | 0 | 2 | 1,275 | 0.01 |  |
| bottle | 1 | 1 | 0 | 1 | 635 | 0.01 |  |
| ring | 1 | 1 | 0 | 1 | 555 | 0.01 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| grasp | 605 | 50,364 | 0.47 |
| approach | 543 | 80,770 | 0.75 |
| move | 371 | 45,132 | 0.42 |
| release | 351 | 21,272 | 0.20 |
| return home | 19 | 4,236 | 0.04 |
| insert | 2 | 120 | 0.00 |
| reposition | 2 | 69 | 0.00 |
