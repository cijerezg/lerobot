# Data record

Generated 2026-12-13 21:45 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| lego1 | 0.9427 | 21 | 149,319 | 149,319 | 1.38 |
| lego2 | 0.05733 | 1 | 9,081 | 9,081 | 0.08 |
| **ReBot sampled** | **1** | **22** | **158,400** | **158,400** | **1.47** |

Diverse corpus: off.

## ReBot roots in the config

| source | root | episodes | frames | hours | sampled eps | groups (episodes / frames) |
|---|---|---|---|---|---|---|
| lego1 | `outputs/data/rebot_teleop_2026-12-13-lego-cut-v1-annotated-v1` | 21 | 149,319 | 1.38 | 21 | lego1 21 / 149,319 |
| lego2 | `outputs/data/rebot_teleop_2026-12-13-lego2-cut-v1-annotated-v1` | 1 | 9,081 | 0.08 | 1 | lego2 1 / 9,081 |
| **total** | | **22** | **158,400** | **1.47** | | |


## Validation

`outputs/data/rebot_val_2026-12-13-lego-v1-annotated-v1`: 1 episodes, 2,937 frames, 0.03 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
|  | 168 | 168 | 0 | 21 | 42,543 | 0.39 |  |
| white 2x6 | 42 | 42 | 0 | 18 | 14,448 | 0.13 |  |
| white 2x2 | 25 | 25 | 0 | 10 | 5,932 | 0.05 |  |
| brown 2x4 | 22 | 22 | 0 | 12 | 5,815 | 0.05 |  |
| brown 2x2 | 20 | 20 | 0 | 8 | 4,966 | 0.05 |  |
| green 2x4 | 17 | 17 | 0 | 8 | 4,620 | 0.04 |  |
| white 2x4 | 17 | 17 | 0 | 6 | 3,911 | 0.04 |  |
| light blue 2x4 | 16 | 16 | 0 | 8 | 4,138 | 0.04 |  |
| light blue 2x2 | 15 | 15 | 0 | 7 | 5,687 | 0.05 |  |
| tan 2x4 | 11 | 11 | 0 | 5 | 3,475 | 0.03 |  |
| white 2x6 south | 11 | 11 | 0 | 8 | 3,001 | 0.03 |  |
| brown 2x2 west | 9 | 9 | 0 | 5 | 1,709 | 0.02 |  |
| white 2x4 along long side | 9 | 9 | 0 | 6 | 2,005 | 0.02 |  |
| white 2x2 south | 8 | 8 | 0 | 6 | 1,423 | 0.01 |  |
| white 2x6 east | 8 | 8 | 0 | 6 | 2,555 | 0.02 |  |
| towel | 7 | 7 | 0 | 3 | 2,815 | 0.03 | yellow 2x2 corner 4, light blue 2x2 corner 2, white 2x2 corner 1 |
| white 2x6 north | 7 | 7 | 0 | 5 | 1,983 | 0.02 |  |
| green 2x4 north | 6 | 6 | 0 | 4 | 1,273 | 0.01 |  |
| grey 2x4 | 6 | 6 | 0 | 3 | 3,145 | 0.03 |  |
| tan 2x4 along short side | 6 | 6 | 0 | 4 | 1,877 | 0.02 |  |
| white 2x2 west | 6 | 6 | 0 | 6 | 880 | 0.01 |  |
| brown 2x4 west | 5 | 5 | 0 | 5 | 1,546 | 0.01 |  |
| light blue 2x4 along short side | 5 | 5 | 0 | 3 | 766 | 0.01 |  |
| white 2x2 east | 5 | 5 | 0 | 4 | 747 | 0.01 |  |
| white 2x6 along long side | 5 | 5 | 0 | 4 | 1,190 | 0.01 |  |
| white 2x6 west | 5 | 5 | 0 | 5 | 1,434 | 0.01 |  |
| brown 2x4 along long side | 4 | 4 | 0 | 4 | 924 | 0.01 |  |
| brown 2x4 east | 4 | 4 | 0 | 4 | 1,090 | 0.01 |  |
| green 2x2 | 4 | 4 | 0 | 4 | 1,429 | 0.01 |  |
| green 2x4 along short side | 4 | 4 | 0 | 2 | 547 | 0.01 |  |
| green 2x4 east | 4 | 4 | 0 | 4 | 908 | 0.01 |  |
| grey 2x4 along long side | 4 | 4 | 0 | 3 | 834 | 0.01 |  |
| light blue 2x2 west | 4 | 4 | 0 | 3 | 1,291 | 0.01 |  |
| yellow 2x2 | 4 | 4 | 0 | 4 | 1,335 | 0.01 |  |
| brown 2x2 south | 3 | 3 | 0 | 3 | 550 | 0.01 |  |
| brown 2x4 along short side | 3 | 3 | 0 | 2 | 955 | 0.01 |  |
| brown 2x4 south | 3 | 3 | 0 | 3 | 374 | 0.00 |  |
| green 2x4 along long side | 3 | 3 | 0 | 3 | 424 | 0.00 |  |
| light blue 2x4 along long side | 3 | 3 | 0 | 1 | 844 | 0.01 |  |
| light blue 2x4 south | 3 | 3 | 0 | 2 | 889 | 0.01 |  |
| light blue 2x4 west | 3 | 3 | 0 | 1 | 368 | 0.00 |  |
| tan 2x3 | 3 | 3 | 0 | 1 | 532 | 0.00 |  |
| tan 2x3 along long side | 3 | 3 | 0 | 1 | 584 | 0.01 |  |
| tan 2x4 along long side | 3 | 3 | 0 | 2 | 570 | 0.01 |  |
| white 2x2 north | 3 | 3 | 0 | 3 | 748 | 0.01 |  |
| white 2x3 | 3 | 3 | 0 | 1 | 432 | 0.00 |  |
| white 2x4 along short side | 3 | 3 | 0 | 1 | 499 | 0.00 |  |
| white 2x6 along short side | 3 | 3 | 0 | 3 | 1,143 | 0.01 |  |
| grey 2x3 | 2 | 2 | 0 | 1 | 1,525 | 0.01 |  |
| light blue 2x2 east | 2 | 2 | 0 | 1 | 411 | 0.00 |  |
| tan 2x2 | 2 | 2 | 0 | 1 | 569 | 0.01 |  |
| white 2x3 along short side | 2 | 2 | 0 | 1 | 326 | 0.00 |  |
| white 2x4 east | 2 | 2 | 0 | 1 | 415 | 0.00 |  |
| brown 2x2 east | 1 | 1 | 0 | 1 | 167 | 0.00 |  |
| brown 2x2 north | 1 | 1 | 0 | 1 | 103 | 0.00 |  |
| brown 2x2 north-west | 1 | 1 | 0 | 1 | 98 | 0.00 |  |
| brown 2x2 southeast | 1 | 1 | 0 | 1 | 200 | 0.00 |  |
| brown 2x2 southwest | 1 | 1 | 0 | 1 | 159 | 0.00 |  |
| green 2x2 east | 1 | 1 | 0 | 1 | 93 | 0.00 |  |
| green 2x2 north | 1 | 1 | 0 | 1 | 242 | 0.00 |  |
| green 2x4 south | 1 | 1 | 0 | 1 | 150 | 0.00 |  |
| grey 2x3 along long side | 1 | 1 | 0 | 1 | 252 | 0.00 |  |
| grey 2x4 along short side | 1 | 1 | 0 | 1 | 148 | 0.00 |  |
| grey 2x4 west | 1 | 1 | 0 | 1 | 194 | 0.00 |  |
| light blue 2x2 south | 1 | 1 | 0 | 1 | 391 | 0.00 |  |
| light blue 2x4 northwest | 1 | 1 | 0 | 1 | 318 | 0.00 |  |
| light blue 2x4 south-east | 1 | 1 | 0 | 1 | 357 | 0.00 |  |
| orange 2x3 west | 1 | 1 | 0 | 1 | 316 | 0.00 |  |
| tan 2x2 east | 1 | 1 | 0 | 1 | 619 | 0.01 |  |
| tan 2x2 west | 1 | 1 | 0 | 1 | 174 | 0.00 |  |
| tan 2x3 along short side | 1 | 1 | 0 | 1 | 337 | 0.00 |  |
| tan 2x4 south | 1 | 1 | 0 | 1 | 315 | 0.00 |  |
| tan 2x4 west | 1 | 1 | 0 | 1 | 251 | 0.00 |  |
| white 1x4 | 1 | 1 | 0 | 1 | 490 | 0.00 |  |
| white 1x4 west | 1 | 1 | 0 | 1 | 765 | 0.01 |  |
| white 1x6 | 1 | 1 | 0 | 1 | 334 | 0.00 |  |
| white 1x6 east | 1 | 1 | 0 | 1 | 323 | 0.00 |  |
| white 2x4 north | 1 | 1 | 0 | 1 | 239 | 0.00 |  |
| white 2x4 west | 1 | 1 | 0 | 1 | 105 | 0.00 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| grasp | 250 | 19,905 | 0.18 |
| approach | 232 | 30,091 | 0.28 |
| move | 204 | 40,372 | 0.37 |
| release | 197 | 13,111 | 0.12 |
| push | 168 | 42,543 | 0.39 |
| return home | 21 | 6,860 | 0.06 |
| adjust | 21 | 5,232 | 0.05 |
| reposition | 2 | 286 | 0.00 |
