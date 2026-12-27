# Data record

Generated 2026-12-25 21:22 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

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
| lego1 | `outputs/data/rebot_teleop_2026-12-13-lego-cut-v1-annotated-v3` | 21 | 149,319 | 1.38 | 21 | lego1 21 / 149,319 |
| lego2 | `outputs/data/rebot_teleop_2026-12-13-lego2-cut-v1-annotated-v3` | 1 | 9,081 | 0.08 | 1 | lego2 1 / 9,081 |
| lego3 | `outputs/data/rebot_teleop_2026-12-19-lego3-cut-v1-annotated-v2` | 3 | 19,896 | 0.18 | 3 | lego3 3 / 19,896 |
| lego4 | `outputs/data/rebot_teleop_2026-12-19-lego4-cut-v1-annotated-v2` | 1 | 15,381 | 0.14 | 1 | lego4 1 / 15,381 |
| lego5 | `outputs/data/rebot_teleop_2026-12-25-lego5-cut-v1-annotated-v1` | 2 | 28,572 | 0.26 | 2 | lego5 2 / 28,572 |
| **total** | | **28** | **222,249** | **2.06** | | |


## Validation

`outputs/data/rebot_val_2026-12-25-lego-merged-v1`: 2 episodes, 10,674 frames, 0.10 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| white 2x6 | 56 | 56 | 0 | 20 | 12,951 | 0.12 |  |
| white 2x2 | 53 | 53 | 0 | 15 | 13,916 | 0.13 |  |
| white 2x6 oriented north-south | 41 | 41 | 0 | 18 | 13,712 | 0.13 |  |
| brown 2x4 | 40 | 40 | 0 | 17 | 9,099 | 0.08 |  |
| green 2x4 | 31 | 31 | 0 | 11 | 6,075 | 0.06 |  |
| brown 2x2 | 28 | 28 | 0 | 10 | 7,738 | 0.07 |  |
| white 2x2 stacked | 28 | 28 | 0 | 12 | 6,190 | 0.06 |  |
| light blue 2x4 | 22 | 22 | 0 | 9 | 4,267 | 0.04 |  |
| brown 2x2 stacked | 20 | 20 | 0 | 8 | 4,716 | 0.04 |  |
| tan 2x4 | 17 | 17 | 0 | 8 | 3,075 | 0.03 |  |
| brown 2x4 oriented north-south stacked | 16 | 16 | 0 | 9 | 3,860 | 0.04 |  |
| white 2x4 | 16 | 16 | 0 | 8 | 3,006 | 0.03 |  |
| light blue 2x2 | 15 | 15 | 0 | 8 | 4,459 | 0.04 |  |
| white 2x6 oriented east-west | 15 | 15 | 0 | 5 | 3,451 | 0.03 |  |
| tan 2x4 oriented north-south | 14 | 14 | 0 | 5 | 4,358 | 0.04 |  |
| brown 2x4 oriented north-south | 13 | 13 | 0 | 10 | 4,513 | 0.04 |  |
| grey 2x4 | 13 | 13 | 0 | 5 | 2,245 | 0.02 |  |
| white 2x6 north | 13 | 13 | 0 | 8 | 3,452 | 0.03 |  |
| green 2x4 oriented north-south stacked | 12 | 12 | 0 | 5 | 2,585 | 0.02 |  |
| green 2x4 east | 10 | 10 | 0 | 9 | 1,925 | 0.02 |  |
| tan 2x2 | 9 | 9 | 0 | 3 | 2,374 | 0.02 |  |
| white 2x6 east | 9 | 9 | 0 | 8 | 2,430 | 0.02 |  |
| green 2x4 oriented east-west stacked | 8 | 8 | 0 | 3 | 2,342 | 0.02 |  |
| green 2x4 oriented north-south | 8 | 8 | 0 | 6 | 2,881 | 0.03 |  |
| light blue 2x2 stacked | 8 | 8 | 0 | 5 | 2,518 | 0.02 |  |
| light blue 2x2 west | 8 | 8 | 0 | 7 | 1,848 | 0.02 |  |
| tan 2x2 stacked | 8 | 8 | 0 | 3 | 2,277 | 0.02 |  |
| yellow 2x2 | 8 | 8 | 0 | 7 | 1,836 | 0.02 |  |
| yellow 2x2 stacked | 8 | 8 | 0 | 6 | 2,254 | 0.02 |  |
| brown 2x4 east | 7 | 7 | 0 | 6 | 1,095 | 0.01 |  |
| brown 2x4 oriented east-west stacked | 7 | 7 | 0 | 4 | 1,706 | 0.02 |  |
| green 2x2 stacked | 7 | 7 | 0 | 5 | 1,877 | 0.02 |  |
| light blue 2x4 oriented north-south | 7 | 7 | 0 | 4 | 2,412 | 0.02 |  |
| white 2x2 east | 7 | 7 | 0 | 7 | 1,292 | 0.01 |  |
| white 2x4 oriented north-south | 7 | 7 | 0 | 3 | 1,778 | 0.02 |  |
| white 2x6 southeast | 7 | 7 | 0 | 6 | 2,047 | 0.02 |  |
| light blue 2x4 oriented north-south stacked | 6 | 6 | 0 | 3 | 1,683 | 0.02 |  |
| tan 2x4 south | 6 | 6 | 0 | 3 | 1,445 | 0.01 |  |
| white 2x2 west | 6 | 6 | 0 | 6 | 914 | 0.01 |  |
| white 2x6 south | 6 | 6 | 0 | 5 | 1,667 | 0.02 |  |
| white 2x6 southwest | 6 | 6 | 0 | 6 | 2,182 | 0.02 |  |
| brown 2x2 west | 5 | 5 | 0 | 4 | 947 | 0.01 |  |
| brown 2x4 west | 5 | 5 | 0 | 5 | 1,187 | 0.01 |  |
| green 2x2 | 5 | 5 | 0 | 4 | 727 | 0.01 |  |
| green 2x4 north | 5 | 5 | 0 | 4 | 1,252 | 0.01 |  |
| grey 2x2 | 5 | 5 | 0 | 3 | 1,057 | 0.01 |  |
| grey 2x2 stacked | 5 | 5 | 0 | 3 | 896 | 0.01 |  |
| light blue 2x4 west | 5 | 5 | 0 | 3 | 781 | 0.01 |  |
| white 2x2 northwest | 5 | 5 | 0 | 5 | 1,454 | 0.01 |  |
| white 2x2 south | 5 | 5 | 0 | 5 | 949 | 0.01 |  |
| white 2x2 southwest | 5 | 5 | 0 | 4 | 920 | 0.01 |  |
| white 2x4 oriented north-south stacked | 5 | 5 | 0 | 4 | 1,271 | 0.01 |  |
| white 2x6 west | 5 | 5 | 0 | 5 | 1,281 | 0.01 |  |
| brown 2x4 north | 4 | 4 | 0 | 4 | 905 | 0.01 |  |
| brown 2x4 south | 4 | 4 | 0 | 4 | 1,052 | 0.01 |  |
| grey 2x4 oriented east-west stacked | 4 | 4 | 0 | 2 | 1,007 | 0.01 |  |
| grey 2x4 oriented north-south | 4 | 4 | 0 | 1 | 2,722 | 0.03 |  |
| light blue 2x4 oriented east-west | 4 | 4 | 0 | 3 | 916 | 0.01 |  |
| light blue 2x4 southeast | 4 | 4 | 0 | 3 | 968 | 0.01 |  |
| yellow 2x2 corner | 4 | 4 | 0 | 3 | 1,699 | 0.02 |  |
| brown 2x2 south | 3 | 3 | 0 | 3 | 560 | 0.01 |  |
| brown 2x4 northeast | 3 | 3 | 0 | 2 | 1,333 | 0.01 |  |
| brown 2x4 oriented east-west | 3 | 3 | 0 | 3 | 848 | 0.01 |  |
| brown 2x4 southeast | 3 | 3 | 0 | 3 | 887 | 0.01 |  |
| grey 2x4 oriented north-south stacked | 3 | 3 | 0 | 2 | 1,476 | 0.01 |  |
| tan 2x4 oriented east-west | 3 | 3 | 0 | 2 | 612 | 0.01 |  |
| tan 2x4 southwest | 3 | 3 | 0 | 3 | 1,336 | 0.01 |  |
| white 2x2 north | 3 | 3 | 0 | 3 | 556 | 0.01 |  |
| white 2x2 southeast | 3 | 3 | 0 | 3 | 644 | 0.01 |  |
| white 2x4 east | 3 | 3 | 0 | 3 | 538 | 0.00 |  |
| white 2x4 oriented east-west | 3 | 3 | 0 | 1 | 537 | 0.00 |  |
| white 2x4 south | 3 | 3 | 0 | 3 | 516 | 0.00 |  |
| white 2x4 west | 3 | 3 | 0 | 3 | 407 | 0.00 |  |
| white 2x6 oriented north-south stacked | 3 | 3 | 0 | 3 | 993 | 0.01 |  |
| yellow 2x2 southwest | 3 | 3 | 0 | 2 | 350 | 0.00 |  |
| brown 2x2 southeast | 2 | 2 | 0 | 2 | 345 | 0.00 |  |
| brown 2x4 southwest | 2 | 2 | 0 | 2 | 355 | 0.00 |  |
| green 2x4 northeast | 2 | 2 | 0 | 2 | 348 | 0.00 |  |
| green 2x4 southwest | 2 | 2 | 0 | 2 | 442 | 0.00 |  |
| green 2x4 west | 2 | 2 | 0 | 2 | 398 | 0.00 |  |
| grey 2x2 northeast | 2 | 2 | 0 | 2 | 218 | 0.00 |  |
| grey 2x3 | 2 | 2 | 0 | 1 | 797 | 0.01 |  |
| grey 2x3 oriented north-south stacked | 2 | 2 | 0 | 1 | 1,519 | 0.01 |  |
| grey 2x4 northeast | 2 | 2 | 0 | 2 | 361 | 0.00 |  |
| grey 2x4 oriented east-west | 2 | 2 | 0 | 2 | 593 | 0.01 |  |
| grey 2x4 south | 2 | 2 | 0 | 2 | 669 | 0.01 |  |
| light blue 2x2 corner | 2 | 2 | 0 | 1 | 965 | 0.01 |  |
| light blue 2x2 east | 2 | 2 | 0 | 2 | 344 | 0.00 |  |
| tan 2x2 north | 2 | 2 | 0 | 2 | 525 | 0.00 |  |
| tan 2x2 west | 2 | 2 | 0 | 1 | 302 | 0.00 |  |
| tan 2x4 west | 2 | 2 | 0 | 2 | 401 | 0.00 |  |
| white 1x2 | 2 | 2 | 0 | 2 | 945 | 0.01 |  |
| white 1x4 | 2 | 2 | 0 | 1 | 263 | 0.00 |  |
| white 2x4 oriented east-west stacked | 2 | 2 | 0 | 2 | 415 | 0.00 |  |
| white 2x4 southwest | 2 | 2 | 0 | 2 | 614 | 0.01 |  |
| white 2x6 northeast | 2 | 2 | 0 | 2 | 272 | 0.00 |  |
| white 2x6 oriented east-west stacked | 2 | 2 | 0 | 2 | 410 | 0.00 |  |
| yellow 2x2 corner north | 2 | 2 | 0 | 1 | 336 | 0.00 |  |
| yellow 2x2 corner west | 2 | 2 | 0 | 2 | 413 | 0.00 |  |
| yellow 2x2 northwest | 2 | 2 | 0 | 2 | 236 | 0.00 |  |
| yellow 2x2 west | 2 | 2 | 0 | 2 | 315 | 0.00 |  |
| brown 2x2 east | 1 | 1 | 0 | 1 | 177 | 0.00 |  |
| brown 2x2 north | 1 | 1 | 0 | 1 | 98 | 0.00 |  |
| brown 2x2 northwest | 1 | 1 | 0 | 1 | 103 | 0.00 |  |
| brown 2x2 southwest | 1 | 1 | 0 | 1 | 159 | 0.00 |  |
| green 2x2 east | 1 | 1 | 0 | 1 | 93 | 0.00 |  |
| green 2x2 northwest | 1 | 1 | 0 | 1 | 155 | 0.00 |  |
| green 2x2 south | 1 | 1 | 0 | 1 | 192 | 0.00 |  |
| green 2x2 southwest | 1 | 1 | 0 | 1 | 124 | 0.00 |  |
| green 2x2 west | 1 | 1 | 0 | 1 | 135 | 0.00 |  |
| green 2x4 oriented east-west | 1 | 1 | 0 | 1 | 205 | 0.00 |  |
| green 2x4 south | 1 | 1 | 0 | 1 | 150 | 0.00 |  |
| grey 2x2 north | 1 | 1 | 0 | 1 | 141 | 0.00 |  |
| grey 2x2 southeast | 1 | 1 | 0 | 1 | 102 | 0.00 |  |
| grey 2x3 east | 1 | 1 | 0 | 1 | 252 | 0.00 |  |
| grey 2x4 east | 1 | 1 | 0 | 1 | 160 | 0.00 |  |
| grey 2x4 north | 1 | 1 | 0 | 1 | 110 | 0.00 |  |
| grey 2x4 northwest | 1 | 1 | 0 | 1 | 148 | 0.00 |  |
| grey 2x4 southeast | 1 | 1 | 0 | 1 | 119 | 0.00 |  |
| grey 2x4 west | 1 | 1 | 0 | 1 | 194 | 0.00 |  |
| light blue 2x2 corner north | 1 | 1 | 0 | 1 | 216 | 0.00 |  |
| light blue 2x2 corner northeast | 1 | 1 | 0 | 1 | 135 | 0.00 |  |
| light blue 2x2 northwest | 1 | 1 | 0 | 1 | 120 | 0.00 |  |
| light blue 2x2 southeast | 1 | 1 | 0 | 1 | 391 | 0.00 |  |
| light blue 2x2 southwest | 1 | 1 | 0 | 1 | 111 | 0.00 |  |
| light blue 2x4 northeast | 1 | 1 | 0 | 1 | 183 | 0.00 |  |
| light blue 2x4 oriented east-west stacked | 1 | 1 | 0 | 1 | 353 | 0.00 |  |
| light blue 2x4 south | 1 | 1 | 0 | 1 | 130 | 0.00 |  |
| light blue 2x4 southwest | 1 | 1 | 0 | 1 | 248 | 0.00 |  |
| orange 2x3 west | 1 | 1 | 0 | 1 | 316 | 0.00 |  |
| outer brown 2x2 west | 1 | 1 | 0 | 1 | 177 | 0.00 |  |
| tan 2x2 east | 1 | 1 | 0 | 1 | 619 | 0.01 |  |
| tan 2x2 northwest | 1 | 1 | 0 | 1 | 329 | 0.00 |  |
| tan 2x2 south | 1 | 1 | 0 | 1 | 158 | 0.00 |  |
| tan 2x2 southwest | 1 | 1 | 0 | 1 | 135 | 0.00 |  |
| tan 2x4 east | 1 | 1 | 0 | 1 | 365 | 0.00 |  |
| tan 2x4 north | 1 | 1 | 0 | 1 | 126 | 0.00 |  |
| tan 2x4 oriented east-west stacked | 1 | 1 | 0 | 1 | 283 | 0.00 |  |
| west white 2x6 north | 1 | 1 | 0 | 1 | 309 | 0.00 |  |
| white 1x2 northwest | 1 | 1 | 0 | 1 | 426 | 0.00 |  |
| white 1x2 oriented north-south | 1 | 1 | 0 | 1 | 178 | 0.00 |  |
| white 1x4 oriented east-west | 1 | 1 | 0 | 1 | 490 | 0.00 |  |
| white 1x6 | 1 | 1 | 0 | 1 | 276 | 0.00 |  |
| white 1x6 east | 1 | 1 | 0 | 1 | 323 | 0.00 |  |
| white 1x6 oriented north-south | 1 | 1 | 0 | 1 | 334 | 0.00 |  |
| white 2x2 corner southwest | 1 | 1 | 0 | 1 | 162 | 0.00 |  |
| white 2x2 northeast | 1 | 1 | 0 | 1 | 134 | 0.00 |  |
| white 2x4 north | 1 | 1 | 0 | 1 | 239 | 0.00 |  |
| white 2x4 northwest | 1 | 1 | 0 | 1 | 200 | 0.00 |  |
| white 2x6 northwest | 1 | 1 | 0 | 1 | 351 | 0.00 |  |
| yellow 2x2 corner northeast | 1 | 1 | 0 | 1 | 248 | 0.00 |  |
| yellow 2x2 north | 1 | 1 | 0 | 1 | 113 | 0.00 |  |
| yellow 2x2 southeast | 1 | 1 | 0 | 1 | 157 | 0.00 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| grasp | 358 | 28,009 | 0.26 |
| approach | 338 | 41,549 | 0.38 |
| move | 293 | 41,581 | 0.39 |
| release | 283 | 18,702 | 0.17 |
| push | 255 | 52,076 | 0.48 |
| adjust | 173 | 31,435 | 0.29 |
| return home | 27 | 8,261 | 0.08 |
| reposition | 5 | 636 | 0.01 |
