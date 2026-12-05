# Token Orbits (`lerobot/adhocs/token_orbits`)

**Question.** As the robot repeats an `approach → grasp → move → release` cycle (1-cycle and 2-cycle clips across objects and autonomous rollouts), do individual FLUX 3 tokens trace closed 3D limit cycles across early modality-isolated blocks, mid-fusion blocks, and late readout blocks?

## Run

1. **Extract a 6-layer trajectory bundle** (once GPU is free, ~45 s on RTX PRO 6000):

```bash
uv run python lerobot/adhocs/token_orbits/extract.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model
```

Optional flags:
- `--caption-mode fixed` — hold the prompt's subtask text constant along the clip so any cycling comes purely from vision, depth, and proprioception.
- `--sampling-step -1` — capture the final UniPC denoising step (`3`) instead of the first flow pass (`0`), so action and future-video tokens enter early stream blocks already denoised.
- `--layers 1 4 8 15 23 32` — choose any 6 DiT block indices (`0..4` = modality-isolated stream blocks, `5..32` = cross-modal joint blocks).
- `--dry-run-cpu` — zero-GPU preview bundle using real Top/Wrist RGB, real near-field Wrist Depth, real FK gripper path, real 6-step `pos/vel/torque`, real 60-step actions, and Qwen3-VL tokenized captions with synthetic 6-layer mixing.

2. **Open the zero-GPU 60 FPS Three.js viewer** (`http://127.0.0.1:8774`):

```bash
uv run python lerobot/adhocs/token_orbits/serve.py
```

## Using the Viewer

- **2×3 Layer Stage**: six synchronized 3D viewports (`L02 Stream 2/5`, `L05 Stream 5/5`, `L09 Joint 4/28`, `L16 Joint 11/28`, `L24 Joint 19/28`, `L33 Joint 28/28`). Orbit any panel to turn all six (`Sync Orbit`); click any layer badge (or press `1..6`, `Esc` to return) to expand a single layer full-stage.
- **Click Any Token** (629 tokens):
  - **13×13 Top Cam / Wrist Cam / Wrist Depth canvases**: click any spatial patch directly on the live camera or depth view.
  - **Proprio State (`3 × 6` grid)**: `pos`, `vel`, and `torque` across `[-4, -2, -1, -0.4, -0.13, 0]s`.
  - **Action Chunk (`a[00]..a[59]`)**: click any step along the 2.0 s (`+0.03s → +2.00s`) action horizon.
  - **Prompt & Video**: click key prompt slots (`16:verb`, `17:object`, `10:table`, or expand all 36 tokens) and historical/future video summaries.
- **Episodes & Cycles**: toggle 3–4 short 1-cycle and 2-cycle clips (`Die ×2`, `Red Plug ×2`, `Nut ×2`, `Nut Rollout ×1`, `Yellow Plug ×2`, `Screwdriver ×2`, `Screwdriver Rollout ×1`); right-click or double-click a clip card to set it as the live camera preview.
- **3D Spaces**:
  - **Intrinsic Orbit** (default): each token's exact top-3 principal directions in $\mathbb{R}^{3072}$ across all clips, Procrustes-aligned across layers — preserves true Cycle-1 vs Cycle-2 loop closure and cross-episode convergence without squashing smaller modalities.
  - **Stream Space**: shared 3D PCA per modality stream (`state`, `action`, `img_top`, `img_wrist`, `depth_wrist`, `text`) to compare relative positions within one stream (e.g. `pos 0s / -1s / -4s` or `a[00] / a[20] / a[53]`).
  - **Global Cloud**: shared 3D PCA across all tokens at each layer (matching `token_clouds`), with optional `Ghost Cloud` backdrop.
- **Color Modes**: `Phase` (`Approach` / `Grasp` / `Move` / `Release`), `Cycle 1 vs 2` (tests directly whether Pass 2 retraces Pass 1), `Token`, or `Episode`.
