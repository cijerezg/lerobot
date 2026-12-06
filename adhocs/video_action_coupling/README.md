# Bidirectional Video ↔ Action Coupling Study (`lerobot/adhocs/video_action_coupling`)

Tests causal cross-modal coupling in FLUX 3 (`flux3_rl`) across 20 strictly out-of-training manipulation windows (`10` newly hand-annotated from `2026-12-05` live hardware inference + `10` verified mistake-free from `rebot_val_2026-12-03-inference-v2-annotated-v1`):

1. **Future Video → Actions (`Vid → Act`):** Clamping ground-truth future wrist video $x_{v,0}$ via synchronized `1/t` conditional bridge vs. Oracle-First lead conditioning ($t_v \in \{0.35, 0.15, 0.00\}$) + static-hold and opposite-donor counterfactuals.
2. **Future Actions → Video (`Act → Vid`):** Clamping ground-truth future actions $x_{a,0}$ via synchronized `1/t` conditional bridge vs. Oracle-First lead conditioning ($t_a \in \{0.15, 0.00\}$) + zero-delta hold and opposite-donor counterfactuals.

## Run

1. Interactive 3D Plotly + Synced MP4 Explorer (`index.html`):
```bash
uv run python lerobot/adhocs/video_action_coupling/build_explorer.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model
```

2. Full 8-seed quantitative sweep (`summary.json` / `summary.md`):
```bash
uv run python lerobot/adhocs/video_action_coupling/run.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model \
    --n-seeds 8
```
