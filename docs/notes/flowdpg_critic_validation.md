# FlowDPG Critic Validation, Trajectory Sim & Board Q-Map Suite (`validate_flowdpg_critic.py`)

> **Design Goal:** Understand directly *what the critic is learning and what it actually wants the robot to do*—without misleading aggregate histograms—by watching real & simulated trajectories organized by subtask stage (`move`, `approach`, `grasp`, `adjust`, `release`, `push in`) and inspecting side-by-side target-coordinate heatmaps on the horizontal LEGO board (including a 2-stud off-board halo).

Every evaluation query runs strictly at the **causal 60-step deployment horizon (`valid_steps=None`)** (never leaking an oracle future episode-end mask `valid_steps < 60`).

---

## 1. Primary Views & How to Read Them

### A. Held-Brick Horizontal Board Q-Maps + 6-Stud Off-Board Halo (`sim_lego_hold_grid.png`)
Evaluates 8 horizontal-board MuJoCo held-brick scenes (`yaw = +90°`, yellow `(0, 0)` L-corner at **top-right**, matching the real `lego2` / `lego3` / `lego4` / `rebot_val` Top Camera convention):
- **How each square is colored:** From the frozen held-brick start pose, we solve a 60-step (2.0 s) straight-line minimum-jerk IK trajectory (`mode="reach"`) carrying the brick to hover 2 cm above every reachable placement on the **16×8 green board PLUS 6 stud-lines outside all 4 board edges** (dashed box = physical 16×8 board; faint grey `x` = kinematically unreachable outer corners). Each square is colored by $Q(s, c, a_{\text{slot}})$.
- **4 side-by-side columns per scene (all in Top-Camera orientation):**
  1. **Scene Top Camera:** Actual scene view with **Target A** (red) and **Target B** (cyan).
  2. **`Prompt = Target A`:** $Q(s, c_A, a_{\text{slot}})$ across the board + 2-stud halo (Red ★ = Target A, Orange `X` = `Q argmax`, `[OFF-BOARD!]` flagged if the peak spills into the outer halo, magenta arrow from the held brick = $\nabla_a Q(c_A)$).
  3. **`Prompt = Target B`:** $Q(s, c_B, a_{\text{slot}})$ on the **exact same camera observation $s$ and shared color scale** when only the target coordinate in the prompt changes to Target B (Cyan ★ = Target B, Orange `X` = `Q argmax`, cyan arrow = $\nabla_a Q(c_B)$).
  4. **`Target Shift: Q(A) − Q(B)`:** Diverging `RdBu_r` map centered at `0.0`, canceling prompt-blind edge slopes to show purely how changing the target text shifts $Q$ across the workspace.

### A2. Over-Board 1-Block & 2-Block Visual-Landmark Stacking Q-Maps (`sim_lego_landmark_stack_grid.png`)
Evaluates 8 controlled 1-block and 2-block horizontal-board scenes (`landmark_stack_probe.py`) matching real `lego3` / `lego4` / `rebot_val` `move` episodes:
- **History & starting pose:** Smooth 2.0 s (`61`-tick) table-pickup → lift-arch → **low over-board hover** (`(0.328, 0, 0.020) → (0.360, 0, 0.056) → (0.388, 0, 0.038 m)`, ~2.3 cm above the green board studs with `wrist_roll ≈ 0°`), rendered from the calibrated front-desk gooseneck Top camera (`pos=(0.560, 0, 0.325), tilt=30.5°`) plus Wrist RGB & D405 Wrist Depth. Column 0 displays the `2×3` (`t = -2s, -1s, 0s`) `Top` & `Wrist` history filmstrip fed into the critic.
- **Trivial 3-phase placement IK (`build_humanlike_place_chunks`):** `0.80 s` short lateral `(X, Y)` shift over the target studs → `0.67 s` vertical descent onto the studs (`+BRICK_H` layer-2 height on occupied blocks, layer-1 on empty board) with `+18°` compliant pinch preload → `0.53 s` seated dwell.
- **Controlled 1-block & 2-block comparisons:** 1-block stack-vs-empty (Left & Right mirrors), 2-block color-swapped twins (`Blue Left / Brown Right` vs `Brown Left / Blue Right`), 2-block Near/Far, 2-block Diagonal, 2-block identical color (`Two White 2x4s` pure coordinate disambiguation), and 2-block stack-vs-empty.

### B. Stage-Organized Trajectories: 4-Arm MuJoCo Action Sim & 3D Proposal Inspector
In `compare_probes`, trajectory outputs are organized by **`Stage` × `View` × `Sample`** chips (`move`, `approach`, `grasp`, `adjust`, `release`, `push in`, `all`) so you can click **`Stage: move`** and step through `move`-only frames side-by-side across checkpoints:
- **`View: Action Sim (MuJoCo)` (`sim_stage/<stage>/sample_01..06.mp4`, enabled by default on GPU):**
  Executes all 4 trajectories through MuJoCo ReBot B601 physics alongside the real moving 2.0 s `wrist` + `top` camera video and 7-DOF joint/contact strip:
  1. **Grey / Black:** `init a_0` (recorded command & real follower trajectory)
  2. **Blue:** `a*(c_true)` (1-step critic proposal)
  3. **Purple:** `a*(c_swap)` (swapped target coordinate on `move`, swapped piece on `approach` / `grasp`)
  4. **Green:** `a*(c_true) x3 ungated` (un-gated 3× trust region showing where $\nabla_a Q$ wants to push)
- **`View: 3D Proposal Inspector` (`proposals_3d/<stage>.html` & `proposals_3d.html`):**
  Interactive task-space 3D curves, tool orientation axes, joint deltas, and camera cards filtered to the selected stage (with synchronized frame selection across checkpoints in `compare_probes`).

### C. Causal Value Timeline, Stage Tendencies & Real-Scene Videos
- **`overview.png`:** Top = 10 Hz causal value timeline ($G_t$, $V_\psi$, $Q_{60}$, verb-pinned $Q(\text{move } x_{\text{true}})$, switched-coord $Q(\text{move } x_{\text{swap}})$); Bottom = per-stage fingertip `dX / dY / dZ` push (mm), gripper push (deg), and piece/coordinate swap steering.
- **`scene_critic_video.mp4`:** Full 10 Hz real-scene `Top | Wrist` video with projected $a_0$ (cyan) vs $a^*(c_{\text{true}})$ (orange) and synchronized live $V, Q_{60}, A, G_t$ curves.
- **`counterfactual_coord_swap.mp4`:** Side-by-side Original vs Switched Target Coordinate evolving continuously across `move -> adjust -> release -> push in`.

---

## 2. Output Layout (`<step_dir>/flowdpg_critic/`)

```text
outputs/runs/flowdpg-critic-lego-v2/validation/step_00001400/
└── flowdpg_critic/
    ├── index.json                      # Viewer manifest (Stage × View × Sample facets + overview cards)
    ├── summary.json                    # Structured metrics & per-keyframe trajectory table
    ├── sim_lego_hold_grid.png          # [primary] 8 horizontal scenes: Scene | Q(A) | Q(B) | Q(A)-Q(B) + 2-stud halo
    ├── overview.png                    # [primary] Causal 60-step value timeline + per-stage trajectory tendencies
    ├── scene_critic_video.mp4          # [primary] 10 Hz Top | Wrist real scene + V, Q_60, A, G_t + critic a*
    ├── counterfactual_coord_swap.mp4   # [primary] 10 Hz side-by-side Original vs Switched Target Coordinate
    ├── sim_stage/                      # [primary, auto on CUDA] Stage-grouped 4-arm MuJoCo Action Sim MP4s
    │   ├── move/sample_01..06.mp4
    │   ├── approach/sample_01..06.mp4
    │   ├── grasp/sample_01..04.mp4
    │   ├── adjust/sample_01..02.mp4
    │   ├── release/sample_01..06.mp4
    │   └── push_in/sample_01..06.mp4
    ├── proposals_3d/                   # [primary] Stage-filtered interactive 3D Proposal Inspectors
    │   ├── move.html
    │   ├── approach.html
    │   ├── grasp.html
    │   ├── adjust.html
    │   ├── release.html
    │   └── push_in.html
    ├── proposals_3d.html               # All-stage 3D Proposal Inspector (72 dense keyframes)
    ├── diagnostics.png                 # Value/logit clamping & action-sensitivity diagnostic breakdown
    └── anchors/anchor00..07.png        # 2D D405 wrist/top camera reprojection cards
```

---

## 3. CLI Commands

```bash
# Run full critic validation (automatically runs stage-grouped 4-arm MuJoCo Action Sim on CUDA):
uv run python -m lerobot.scripts.validate_flowdpg_critic \
    outputs/runs/flowdpg-critic-lego-v2/checkpoints/000400

uv run python -m lerobot.scripts.validate_flowdpg_critic \
    outputs/runs/flowdpg-critic-lego-v2/checkpoints/001400

# Compare checkpoints side-by-side by stage in the browser:
uv run python -m lerobot.scripts.compare_probes \
    outputs/runs/flowdpg-critic-lego-v2/validation/step_00000400 \
    outputs/runs/flowdpg-critic-lego-v2/validation/step_00001400 \
    --label=step-400 --label=step-1400
```
