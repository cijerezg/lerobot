# Data record

Generated 2026-12-19 21:53 by `uv run python lerobot/dataset_info/data_count.py` from `config_rl.yaml`. Do not edit by hand; rerun after every change to the data or the config.

## Training mix by sampling group

Share = fraction of all training samples. Usable = frames minus the usefulness cuts (`no manifest`; rule: `lerobot/src/lerobot/annotation/rubrics/usefulness_review_rubric.md`). ReBot hours at 30 fps.

| group | share | episodes | frames | usable frames | hours |
|---|---|---|---|---|---|
| lego1 | 0.771 | 21 | 149,319 | 149,319 | 1.38 |
| lego3 | 0.1027 | 3 | 19,896 | 19,896 | 0.18 |
| lego4 | 0.07942 | 1 | 15,381 | 15,381 | 0.14 |
| lego2 | 0.04689 | 1 | 9,081 | 9,081 | 0.08 |
| **ReBot sampled** | **1** | **26** | **193,677** | **193,677** | **1.79** |

Diverse corpus: off.

## ReBot roots in the config

| source | root | episodes | frames | hours | sampled eps | groups (episodes / frames) |
|---|---|---|---|---|---|---|
| lego1 | `outputs/data/rebot_teleop_2026-12-13-lego-cut-v1-annotated-v2` | 21 | 149,319 | 1.38 | 21 | lego1 21 / 149,319 |
| lego2 | `outputs/data/rebot_teleop_2026-12-13-lego2-cut-v1-annotated-v2` | 1 | 9,081 | 0.08 | 1 | lego2 1 / 9,081 |
| lego3 | `outputs/data/rebot_teleop_2026-12-19-lego3-cut-v1-annotated-v1` | 3 | 19,896 | 0.18 | 3 | lego3 3 / 19,896 |
| lego4 | `outputs/data/rebot_teleop_2026-12-19-lego4-cut-v1-annotated-v1` | 1 | 15,381 | 0.14 | 1 | lego4 1 / 15,381 |
| **total** | | **26** | **193,677** | **1.79** | | |


## Validation

`outputs/data/rebot_val_2026-12-13-lego-v1-annotated-v2`: 1 episodes, 2,937 frames, 0.03 h.

## Built, not in the config

From `lerobot/dataset_info/pending.yaml`.

None.

## Objects (sampled ReBot episodes)

From each root's `meta/episode_metadata.parquet`, groups with share > 0. Cycle = consecutive segments of one episode on the same object, split at each fresh grasp (grasp, move, release = 1; back-to-back regrasps = 1; each bit kit flap = 1; a retry after a failed close or insert = 1 more). Object = family matched in the subtask string (`FAMILIES` in data_count.py), else the noun phrase. Frames = segment frames, return to home not counted. Variants = the noun phrase of each cycle's first segment. Full subtask list: `SUBTASKS.md`.

| object | grasp cycles | internal | external | episodes | frames | hours | variants (cycles) |
|---|---|---|---|---|---|---|---|
| white 2x6 | 45 | 45 | 0 | 20 | 25,298 | 0.23 |  |
| white 2x2 | 34 | 34 | 0 | 13 | 14,046 | 0.13 |  |
| brown 2x4 | 29 | 29 | 0 | 16 | 14,255 | 0.13 |  |
| brown 2x2 | 25 | 25 | 0 | 10 | 11,720 | 0.11 |  |
| green 2x4 | 20 | 20 | 0 | 9 | 9,542 | 0.09 |  |
| white 2x4 | 20 | 20 | 0 | 8 | 7,188 | 0.07 |  |
| light blue 2x2 | 17 | 17 | 0 | 9 | 8,696 | 0.08 |  |
| light blue 2x4 | 17 | 17 | 0 | 9 | 8,484 | 0.08 |  |
| tan 2x4 | 13 | 13 | 0 | 7 | 6,545 | 0.06 |  |
| brown 2x2 west | 11 | 11 | 0 | 7 | 2,030 | 0.02 |  |
| tan 2x2 | 11 | 11 | 0 | 3 | 4,220 | 0.04 |  |
| white 2x6 south | 11 | 11 | 0 | 9 | 3,209 | 0.03 |  |
| white 2x2 west | 10 | 10 | 0 | 9 | 2,108 | 0.02 |  |
| white 2x2 south | 9 | 9 | 0 | 7 | 1,758 | 0.02 |  |
| white 2x6 north | 9 | 9 | 0 | 7 | 2,460 | 0.02 |  |
| grey 2x4 | 8 | 8 | 0 | 4 | 5,119 | 0.05 |  |
| tan 2x4 along short side | 8 | 8 | 0 | 6 | 2,292 | 0.02 |  |
| white 2x4 along long side | 8 | 8 | 0 | 6 | 1,824 | 0.02 |  |
| white 2x6 east | 8 | 8 | 0 | 6 | 2,555 | 0.02 |  |
| brown 2x4 west | 6 | 6 | 0 | 6 | 1,745 | 0.02 |  |
| green 2x4 east | 6 | 6 | 0 | 6 | 1,296 | 0.01 |  |
| green 2x4 north | 6 | 6 | 0 | 4 | 1,260 | 0.01 |  |
| yellow 2x2 | 6 | 6 | 0 | 6 | 3,626 | 0.03 |  |
| brown 2x4 along short side | 5 | 5 | 0 | 4 | 1,769 | 0.02 |  |
| green 2x2 | 5 | 5 | 0 | 5 | 3,748 | 0.03 |  |
| white 2x2 east | 5 | 5 | 0 | 4 | 747 | 0.01 |  |
| brown 2x2 south | 4 | 4 | 0 | 4 | 820 | 0.01 |  |
| brown 2x4 along long side | 4 | 4 | 0 | 4 | 924 | 0.01 |  |
| brown 2x4 east | 4 | 4 | 0 | 4 | 1,090 | 0.01 |  |
| light blue 2x4 along short side | 4 | 4 | 0 | 3 | 673 | 0.01 |  |
| light blue 2x4 west | 4 | 4 | 0 | 2 | 632 | 0.01 |  |
| tan 2x2 north | 4 | 4 | 0 | 2 | 755 | 0.01 |  |
| white 2x2 north | 4 | 4 | 0 | 4 | 922 | 0.01 |  |
| white 2x4 along short side | 4 | 4 | 0 | 2 | 699 | 0.01 |  |
| white 2x6 along short side | 4 | 4 | 0 | 4 | 1,839 | 0.02 |  |
| white 2x6 west | 4 | 4 | 0 | 4 | 1,083 | 0.01 |  |
| yellow 2x2 corner | 4 | 4 | 0 | 3 | 1,915 | 0.02 |  |
| brown 2x4 northeast | 3 | 3 | 0 | 2 | 1,333 | 0.01 |  |
| brown 2x4 south | 3 | 3 | 0 | 3 | 374 | 0.00 |  |
| green 2x4 along short side | 3 | 3 | 0 | 3 | 583 | 0.01 |  |
| grey 2x4 along short side | 3 | 3 | 0 | 3 | 817 | 0.01 |  |
| light blue 2x2 west | 3 | 3 | 0 | 2 | 592 | 0.01 |  |
| light blue 2x4 south | 3 | 3 | 0 | 2 | 889 | 0.01 |  |
| tan 2x3 | 3 | 3 | 0 | 1 | 1,868 | 0.02 |  |
| brown 2x2 east | 2 | 2 | 0 | 2 | 344 | 0.00 |  |
| brown 2x2 northwest | 2 | 2 | 0 | 2 | 250 | 0.00 |  |
| brown 2x4 north | 2 | 2 | 0 | 2 | 379 | 0.00 |  |
| green 2x4 along long side | 2 | 2 | 0 | 2 | 313 | 0.00 |  |
| light blue 2x2 corner | 2 | 2 | 0 | 1 | 1,181 | 0.01 |  |
| light blue 2x2 east | 2 | 2 | 0 | 1 | 411 | 0.00 |  |
| tan 2x2 south | 2 | 2 | 0 | 1 | 308 | 0.00 |  |
| tan 2x2 west | 2 | 2 | 0 | 2 | 353 | 0.00 |  |
| tan 2x4 along long side | 2 | 2 | 0 | 2 | 365 | 0.00 |  |
| white 2x2 northwest | 2 | 2 | 0 | 2 | 321 | 0.00 |  |
| white 2x2 southeast | 2 | 2 | 0 | 2 | 489 | 0.00 |  |
| white 2x2 southwest | 2 | 2 | 0 | 2 | 265 | 0.00 |  |
| white 2x3 | 2 | 2 | 0 | 1 | 874 | 0.01 |  |
| white 2x3 along short side | 2 | 2 | 0 | 1 | 326 | 0.00 |  |
| white 2x4 east | 2 | 2 | 0 | 1 | 415 | 0.00 |  |
| white 2x6 along long side | 2 | 2 | 0 | 2 | 615 | 0.01 |  |
| yellow 2x2 corner west | 2 | 2 | 0 | 2 | 413 | 0.00 |  |
| brown 2x2 north | 1 | 1 | 0 | 1 | 103 | 0.00 |  |
| brown 2x2 southeast | 1 | 1 | 0 | 1 | 200 | 0.00 |  |
| brown 2x2 southwest | 1 | 1 | 0 | 1 | 159 | 0.00 |  |
| green 2x2 east | 1 | 1 | 0 | 1 | 93 | 0.00 |  |
| green 2x2 north | 1 | 1 | 0 | 1 | 242 | 0.00 |  |
| green 2x4 south | 1 | 1 | 0 | 1 | 150 | 0.00 |  |
| green 2x4 southwest | 1 | 1 | 0 | 1 | 281 | 0.00 |  |
| grey 2x2 | 1 | 1 | 0 | 1 | 554 | 0.01 |  |
| grey 2x3 | 1 | 1 | 0 | 1 | 2,316 | 0.02 |  |
| grey 2x3 along long side | 1 | 1 | 0 | 1 | 252 | 0.00 |  |
| grey 2x4 along long side | 1 | 1 | 0 | 1 | 159 | 0.00 |  |
| grey 2x4 north | 1 | 1 | 0 | 1 | 110 | 0.00 |  |
| grey 2x4 south | 1 | 1 | 0 | 1 | 216 | 0.00 |  |
| grey 2x4 west | 1 | 1 | 0 | 1 | 194 | 0.00 |  |
| light blue 2x2 corner west | 1 | 1 | 0 | 1 | 135 | 0.00 |  |
| light blue 2x2 south | 1 | 1 | 0 | 1 | 391 | 0.00 |  |
| light blue 2x4 along long side | 1 | 1 | 0 | 1 | 155 | 0.00 |  |
| light blue 2x4 northwest | 1 | 1 | 0 | 1 | 318 | 0.00 |  |
| light blue 2x4 southeast | 1 | 1 | 0 | 1 | 357 | 0.00 |  |
| light blue 2x4 southwest | 1 | 1 | 0 | 1 | 433 | 0.00 |  |
| orange 2x3 west | 1 | 1 | 0 | 1 | 316 | 0.00 |  |
| tan 2x2 east | 1 | 1 | 0 | 1 | 619 | 0.01 |  |
| tan 2x2 northwest | 1 | 1 | 0 | 1 | 329 | 0.00 |  |
| tan 2x2 southwest | 1 | 1 | 0 | 1 | 135 | 0.00 |  |
| tan 2x3 along long side | 1 | 1 | 0 | 1 | 365 | 0.00 |  |
| tan 2x4 south | 1 | 1 | 0 | 1 | 315 | 0.00 |  |
| tan 2x4 west | 1 | 1 | 0 | 1 | 251 | 0.00 |  |
| white 1x4 | 1 | 1 | 0 | 1 | 607 | 0.01 |  |
| white 1x4 west | 1 | 1 | 0 | 1 | 765 | 0.01 |  |
| white 1x6 | 1 | 1 | 0 | 1 | 610 | 0.01 |  |
| white 1x6 east | 1 | 1 | 0 | 1 | 323 | 0.00 |  |
| white 2x2 corner | 1 | 1 | 0 | 1 | 162 | 0.00 |  |
| white 2x2 northeast | 1 | 1 | 0 | 1 | 134 | 0.00 |  |
| white 2x4 north | 1 | 1 | 0 | 1 | 239 | 0.00 |  |
| white 2x4 west | 1 | 1 | 0 | 1 | 105 | 0.00 |  |
| white 2x6 northeast | 1 | 1 | 0 | 1 | 81 | 0.00 |  |
| white 2x6 northwest | 1 | 1 | 0 | 1 | 351 | 0.00 |  |
| yellow 2x2 corner east | 1 | 1 | 0 | 1 | 248 | 0.00 |  |
| yellow 2x2 corner north | 1 | 1 | 0 | 1 | 120 | 0.00 |  |

## Subtasks by verb (sampled ReBot episodes)

| verb | segments | frames | hours |
|---|---|---|---|
| grasp | 310 | 24,485 | 0.23 |
| approach | 293 | 37,834 | 0.35 |
| move | 254 | 36,542 | 0.34 |
| release | 245 | 16,199 | 0.15 |
| push | 216 | 42,801 | 0.40 |
| adjust | 148 | 27,658 | 0.26 |
| return home | 25 | 7,814 | 0.07 |
| reposition | 3 | 344 | 0.00 |
