# Data record

Generated 2026-12-06 10:47 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| tidy | 0.3103 | 20 | 84,213 | 84,213 | 0.78 |
| small3 | 0.2035 | 6 | 55,224 | 55,224 | 0.51 |
| small1 | 0.1304 | 9 | 35,394 | 35,394 | 0.33 |
| small2 | 0.09998 | 2 | 27,132 | 27,132 | 0.25 |
| small6 | 0.08159 | 13 | 22,143 | 22,143 | 0.21 |
| small7 | 0.06402 | 1 | 17,373 | 17,373 | 0.16 |
| small5 | 0.05701 | 5 | 15,471 | 15,471 | 0.14 |
| small4 | 0.03347 | 1 | 9,084 | 9,084 | 0.08 |
| rollouts1 | 0.01972 | 2 | 5,352 | 5,352 | 0.05 |
| **ReBot sampled** | **1** | **59** | **271,386** | **271,386** | **2.51** |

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
| rollouts1 | `outputs/data/rebot_rollouts_2026-12-05-cut-v2-annotated-v1` | 2 | 5,352 | 0.05 | 2 | rollouts1 2 / 5,352 |
| small7 | `outputs/data/rebot_teleop_2026-12-06-small-objects-cut-v1-annotated-v1` | 1 | 17,373 | 0.16 | 1 | small7 1 / 17,373 |
| **total** | | **59** | **271,386** | **2.51** | | |


## Validation

`outputs/data/rebot_val_2026-12-06-inference-v1-annotated-v1`: 10 episodes, 6,717 frames, 0.06 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| nut | 165 | 165 | 0 | 35 | 107,062 | 0.99 |  |
| die | 147 | 147 | 0 | 27 | 56,001 | 0.52 |  |
| screwdriver | 67 | 67 | 0 | 24 | 32,223 | 0.30 |  |
| blue plug | 56 | 56 | 0 | 23 | 28,128 | 0.26 |  |
| red plug | 49 | 49 | 0 | 21 | 20,047 | 0.19 |  |
| yellow plug | 35 | 35 | 0 | 16 | 14,416 | 0.13 |  |
| bit | 3 | 3 | 0 | 2 | 707 | 0.01 |  |
| tube | 3 | 3 | 0 | 1 | 2,322 | 0.02 |  |
| cup | 2 | 2 | 0 | 2 | 1,275 | 0.01 |  |
| bottle | 1 | 1 | 0 | 1 | 635 | 0.01 |  |
| ring | 1 | 1 | 0 | 1 | 555 | 0.01 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| grasp | 791 | 66,155 | 0.61 |
| approach | 717 | 107,857 | 1.00 |
| move | 492 | 60,923 | 0.56 |
| release | 467 | 28,199 | 0.26 |
| return home | 33 | 8,015 | 0.07 |
| reposition | 3 | 117 | 0.00 |
| insert | 2 | 120 | 0.00 |
