# Phase Cylinder & Chord-Blend Probe (`lerobot/adhocs/phase_cylinder`)

**Questions.** Across all **33 FLUX 3 DiT blocks** (`L01–L05` modality-isolated stream blocks → `L06–L33` cross-modal joint blocks) on 20 spatially diverse, mistake-free manipulation cycles (`5 cycles × 4 objects`: `die`, `nut`, `red plug`, `screwdriver`):

1. **Factorization (`Phase Clock` $\perp$ `Object Axis`):** Do the 4 object loops stay tangled, stack into a **3D cylinder** (`12h approach → 3h grasp → 6h move → 9h release` around a shared phase clock, separated orthogonally by object), or collapse onto a single object-agnostic phase ring?
2. **Position Invariance (Tube Tightness):** Across 5 episodes where each object sits at very different table coordinates (90 cm workspace span), at which layer does cross-episode variance cinch down into a tight wire around `grasp` and `release`?
3. **Euclidean Chord vs. Manifold ($f_\alpha = (1-\alpha) f_{t_1} + \alpha f_{t_2}$):** When feeding linearly blended frames $f_\alpha$ (RGB + depth + state + continuous Qwen3-VL prompt context) across opposite phases (`12h → 6h`) or across objects (`grasp nut ↔ grasp die`), does the DiT leave $h_l(f_\alpha)$ on the straight Euclidean chord cutting through the hollow ring center, or push it outward back onto the real episode manifold across a sharp phase cliff?

## Run

1. **Extract a full 33-layer bundle** (~55 s on RTX PRO 6000 once GPU is free):

```bash
uv run python lerobot/adhocs/phase_cylinder/extract.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261207/checkpoints/last/pretrained_model
```

Optional flags:
- `--caption-mode fixed` — hold subtask text constant (`tidy <object>`) so all loop geometry comes purely from vision, wrist depth, and proprioception.
- `--sampling-step -1` (default) — hook the final clean UniPC readout pass (`--sampling-step 0` hooks the initial pass).
- `--dry-run-cpu` — zero-GPU preview using real RGB cameras, real near-field wrist depth, real FK paths, real 6-step `pos/vel/torque`, and synthetic 33-layer mixing.

2. **Open the zero-GPU 60 FPS 3D viewer** (`http://127.0.0.1:8775`):

```bash
uv run python lerobot/adhocs/phase_cylinder/serve.py
```

## Controls

- **Bottom 33-Layer Scrubber (`Space` or drag `L01 → L33`):** smoothly morphs the 4 object loops, translucent cross-episode variance tubes, vertical phase pillars, and $h_l(f_\alpha)$ chord curve across all 33 DiT layers.
- **Left Panel (629 Clickable Tokens):** pick curated presets (`a[00]`, `a[20]`, `a[52]`, `torque 0s`, `pos 0s`, fingertip RGB/3D depth, `fut +0.8s`, `txt:object`, `txt:phase`), click any `13×13` Top/Wrist/Depth patch directly on the live cross-faded strip, or pick any of the **7 chord-blend pairs** (`[` / `]` to step $\alpha$).
- **Right Panel (Exact $\mathbb{R}^{3072}$ Diagnostics + 3D FK Chunk):**
  - **M1:** 2-way ANOVA (`Clock %`, `Object %`, `Tangle %`), cross-object cyclic lockstep cosine, and `Phase ⊥ Object` subspace orthogonality across `L01..L33`.
  - **M2:** Per-object tube tightness SNR (`Ring Radius ÷ Cross-Episode Spread`) across `L01..L33`.
  - **M3:** $f_\alpha$ chord progress vs. $\alpha$, radial pullback toward the episode manifold, phase-jump speed $\|\partial h / \partial \alpha\|$, and the **decoded 60-step 3D robot gripper FK trajectory**.
