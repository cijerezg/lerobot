# Data record

Generated 2026-12-04 20:54 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| tidy | 0.3387 | 20 | 84,213 | 84,213 | 0.78 |
| small3 | 0.2221 | 6 | 55,224 | 55,224 | 0.51 |
| small1 | 0.1423 | 9 | 35,394 | 35,394 | 0.33 |
| small2 | 0.1091 | 2 | 27,132 | 27,132 | 0.25 |
| small6 | 0.08905 | 13 | 22,143 | 22,143 | 0.21 |
| small5 | 0.06222 | 5 | 15,471 | 15,471 | 0.14 |
| small4 | 0.03653 | 1 | 9,084 | 9,084 | 0.08 |
| **ReBot sampled** | **1** | **56** | **248,661** | **248,661** | **2.30** |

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
| small6 | `outputs/data/rebot_teleop_2026-12-04-small-objects-cut-v1-annotated-v1` | 13 | 22,143 | 0.21 | 13 | small6 13 / 22,143 |
| **total** | | **56** | **248,661** | **2.30** | | |


## Validation

`outputs/data/rebot_val_2026-12-03-inference-v2-annotated-v1`: 8 episodes, 5,898 frames, 0.05 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| nut | 151 | 151 | 0 | 33 | 98,522 | 0.91 |  |
| die | 131 | 131 | 0 | 24 | 50,308 | 0.47 |  |
| screwdriver | 64 | 64 | 0 | 22 | 30,837 | 0.29 |  |
| blue plug | 53 | 53 | 0 | 22 | 25,867 | 0.24 |  |
| red plug | 43 | 43 | 0 | 18 | 17,121 | 0.16 |  |
| yellow plug | 33 | 33 | 0 | 15 | 13,336 | 0.12 |  |
| bit | 3 | 3 | 0 | 2 | 707 | 0.01 |  |
| tube | 3 | 3 | 0 | 1 | 2,322 | 0.02 |  |
| cup | 2 | 2 | 0 | 2 | 1,275 | 0.01 |  |
| bottle | 1 | 1 | 0 | 1 | 635 | 0.01 |  |
| ring | 1 | 1 | 0 | 1 | 555 | 0.01 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| grasp | 729 | 61,092 | 0.57 |
| approach | 663 | 98,978 | 0.92 |
| move | 451 | 55,351 | 0.51 |
| release | 428 | 25,827 | 0.24 |
| return home | 30 | 7,176 | 0.07 |
| reposition | 3 | 117 | 0.00 |
| insert | 2 | 120 | 0.00 |
