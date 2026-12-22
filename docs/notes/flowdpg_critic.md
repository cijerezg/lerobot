# FlowDPG Step 1 Deep Dive (Proposal C — 3.21B): Standalone FLUX 3 Single-Critic IQL, Negative Stage-Progress Reward & Action Proposals

Code locations:
- Package: `lerobot/src/lerobot/rl/flowdpg/` (`episodes.py`, `config.py`, `modeling_critic.py`, `latent_cache.py`, `dataset.py`, `trainer.py`, `proposal.py`)
- Scripts: `lerobot/src/lerobot/scripts/audit_flowdpg_rewards.py`, `train_flowdpg_critic.py`, `inspect_flowdpg_proposals.py`
- Config: `config_critic_lego.yaml`
- Unit tests: `lerobot/tests/rl/test_flowdpg_critic.py`

---

## 1. Big Picture: Why We Have Both $Q(s, a)$ and $V(s)$ (Single-Critic IQL)

In classical actor-critic RL (like DDPG or SAC), training the critic $Q(s_t, a_t)$ requires a Bellman target at the next state $s_{t+H}$:

$$y_Q = R_{t:t+H} + \gamma^H Q\big(s_{t+H},\; \pi(s_{t+H})\big)$$

For a 7B multi-step flow-matching policy like FLUX 3 (and for Step 1 where we want to train and inspect the critic **before** touching any policy), that standard target has **two showstoppers**:
1. **Compute explosion:** Sampling $\pi(s_{t+H})$ requires running a multi-step denoising ODE through a 7B DiT on every single critic update step.
2. **Out-of-distribution (OOD) value hallucination:** On offline datasets, maximizing or querying $Q(s_{t+H}, a')$ on actions $a'$ outside the dataset support rapidly finds adversarial pockets where $Q$ overestimates value, corrupting every Bellman backup backward through time.

**Implicit Q-Learning (IQL)** (Kostrikov et al., 2022) solves both problems by pairing **one action-value head $Q_\phi(s, a)$** with **one state-value head $V_\psi(s)$**:

- **$Q_\phi(s_t, a_t)$** takes **state + full 60-step action chunk** and answers: *"If the robot executes this specific 2.0 s action trajectory $a_{t:t+60}$ from state $s_t$, what total discounted return will follow?"*
  - It bootstraps solely from **$V_{\bar{\psi}}(s_{t+60})$**—**no actor network is needed at all, and there is no $\max_a Q(s', a)$ overestimation loop!** (That is also why we do not need twin critics $Q_1, Q_2$: twin critics exist in TD3/SAC to counter the $\max_a Q(s', \pi(s'))$ feedback loop inside Bellman backups, which IQL eliminates by design.)
- **$V_\psi(s_t)$** takes **state $s_t$ only** and is trained via **asymmetric expectile regression ($\tau = 0.70$)** against EMA $q_{\text{bar}} = \bar{Q}_{\bar{\phi}}(s_t, a_t)$ on **in-dataset actions $a_t$**:
  - At $\tau = 0.50$, $V_\psi(s_t)$ would learn the *average* return of whatever actions appeared at $s_t$ (SARSA).
  - With **$\tau = 0.70$**, transitions where the executed action did *better* than $V_\psi(s_t)$ ($q_{\text{bar}} > V_\psi$) receive weight $0.70$, while transitions where the action did *worse* ($q_{\text{bar}} < V_\psi$, e.g. a fumble or hesitation) receive weight $0.30$.
  - As a result, $V_\psi(s_t)$ tracks the **upper 70th percentile of real, demonstrated actions** at $s_t$—performing multi-step dynamic programming ("stitching" good segments across attempts) **without ever querying $Q$ on an unseen action during Bellman backups**.

Once trained:
1. $A(s_t, a) = \bar{Q}_\phi(s_t, a) - \bar{V}_\psi(s_t)$ tells us whether an action chunk $a$ is better ($> 0$) or worse ($< 0$) than typical decisive behavior from $s_t$.
2. $\nabla_a \bar{Q}_\phi(s_t, a)$ tells us **which physical direction in 60-step $\times$ 7-DOF trajectory space increases expected return** (with zero $\min(Q_1, Q_2)$ gradient crease!), giving our scrutinized action proposal $a^* = a + \Delta$—and in Phase 2 policy training, we only keep **`trunk + q_head` (`3.09B` = `5.76 GiB` in `bf16` eval)** co-resident on the GPU alongside the policy!

---

## 2. Proposal-C Architecture (`3.21B` Online / `3.71B` w/ Step-1 EMA)

### 2.1 How We Slice & Reuse FLUX 3's Pretrained Pathways

`Flux3TwinCritic` (`rl/flowdpg/modeling_critic.py`, single-critic default `use_twin_critic: false`) keeps the high-value pretrained Lego FLUX 3 pathways while staying strictly under `4B` parameters:

1. **Pre-Folded Frozen 5-Block Text Stem (`Flux3TextStem` on CPU — `0` GPU params, zero approximation):**
   - In FLUX 3, `txt_in` + `txt_mode_blocks[0..4]` (`676.3M` params) are permanently frozen and run pure text self-attention *before* ever touching images, depth, or state.
   - `CaptionContextCache` runs `Qwen3-VL` $\to$ `Flux3TextStem` **once** per unique caption (~780 captions total $\approx 440\text{ MB}$ in CPU RAM), saves `text_stem.safetensors` alongside the checkpoint, and offloads both text models off the GPU—giving **100% bit-identical 5-block text embeddings** (verified by `test_prefolded_text_stem_is_bit_identical_to_in_trunk_text_stem`) with **`0` GPU parameters**.
2. **Full 5-Block Multimodal Input Stems + 12 Strided Joint Blocks (`Flux3CriticTrunk`, `2.72B` params):**
   - All **5** pretrained `video_cond_mode_blocks` (`[0, 1, 2, 3, 4]`) on pre-cached `VideoVAE` `bf16` latents (`top` + `wrist` at `[-2, -1, 0]` s; `VideoVAE` itself is never loaded onto GPU during training).
   - All **5** pretrained `action_cond_mode_blocks` (`[0, 1, 2, 3, 4]`) on split `pos` + `torque` tokens at `[-2, -1, -0.5, 0]` s.
   - Full pretrained **2-block 4D-RoPE `depth_head`** (`WristDepthRoPEStem`) on signed-log fingertip pointmaps at `[-2, -1, 0]` s.
   - **12 strided pretrained `single_blocks`** `[0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 23, 25]` spanning the full 28-block depth at calibrated clean flow $t_{\text{flow}} = 0$ (`StreamMod`), outputting **`ObsMemory` $M(s_t)$** (`[B, 1625, 3072]`).
3. **Compact Cross-Attending $V_\psi$ (`123M`) and $Q_\phi$ (`370M`) Readout Heads:**
   - **`v_head` ($V_\psi$):** 1 learned `v_token` (RoPE `[0, 0, 0, -5]`) reading $M(s_t)$ via **1 `ReadBlock`** (`single_blocks[27]`) $\to$ `111` HL-Gauss bin logits.
   - **`q1_head` ($Q_\phi$):**
     - **Zero-Init `ResidualActionStem` (`1.62M`):** $h_0(a) = W_{\text{pre}}(2a) + W_{\text{out}}\,\text{SiLU}(W_{\text{in}} a + b_{\text{in}}) + \text{DWConv1d}_{k=5}(W_{\text{pre}}(2a))$, where $b_{\text{in}} \sim \mathcal{U}(-1.5, 1.5)$ preserves $\|a\|$ across LayerNorm, $W_{\text{in}}$ is spectrally normalized, and $W_{\text{out}} = 0, \text{DWConv1d} = 0$ at step 0 so pretrained blocks see 100% unscrambled features on step 0.
     - **1 Pretrained `action` `ModeBlock` (`[0]`, `122.7M`)** at history RoPE `t = (0..59)/30` s.
     - **2 Cross-Attention `ReadBlock`s (`single_blocks[26, 27]`, `245.4M`)** where `[60 action tokens, 1 q_token (l = -4)]` read $M(s_t)$, pooled via `0.5 * (mean_{k < n_t}(h_act[k]) + h_q_tok)` into advantage-residual logits $\text{sg}(\text{logits}_V) + \Delta\text{logits}_Q$.

### 2.2 Exact Parameter & Memory Breakdown

Verified via PyTorch meta-device instantiation of `config_critic_lego.yaml`:

| Component | Total Params | Trainable (Joint) | Trainable (Warmup 1–150) | `bf16` Weights |
|---|---:|---:|---:|---:|
| `Flux3TextStem` (pre-folded on CPU cache) | `0` on GPU (`676.3M` CPU) | `0` | `0` | `0.00 GiB` GPU |
| `trunk.video_cond_in` (frozen) + `5 ModeBlocks` | `613.71M` | `613.42M` | `0` | `1.14 GiB` |
| `trunk.action_cond_in` + `5 ModeBlocks` | `613.47M` | `613.47M` | `0` | `1.14 GiB` |
| `trunk.depth_head` (2-blk 4D-RoPE stem) | `22.04M` | `22.04M` | `0` | `0.04 GiB` |
| `trunk.single_blocks` (12x strided) + `StreamMods` | `1,472.25M` | `1,472.25M` | `0` | `2.74 GiB` |
| **`Flux3CriticTrunk` Subtotal** | **`2,721.47M` (`2.72B`)** | **`2,721.18M` (`2.72B`)** | **`0`** | **`5.07 GiB`** |
| Online `v_head` (`1 ReadBlock` `[27]` + 111 bins) | `123.07M` (`0.12B`) | `123.07M` | `123.07M` | `0.23 GiB` |
| Online `q1_head` (`Stem` + `1 Mode` + `2 Read`) | `370.06M` (`0.37B`) | `370.06M` | `370.06M` | `0.69 GiB` |
| **ONLINE CRITIC TOTAL (`trunk + V + Q`)** | **`3,214.60M` (`3.21B`)** | **`3,214.31M` (`3.21B`)** | **`493.13M` (`0.49B`)** | **`5.99 GiB`** |
| **PHASE-2 POLICY CO-RESIDENT (`trunk + Q` only)** | **`3,091.53M` (`3.09B`)** | `0` (`eval()`) | — | **`5.76 GiB`** |
| Step-1 EMA `target_v_head` + `target_q1_head` | `493.13M` (`0.49B`) | `0` (EMA) | `0` (EMA) | `0.92 GiB` |
| **FULL STEP-1 TRAINING TOTAL (w/ EMA)** | **`3,707.73M` (`3.71B`)** | **`3,214.31M` (`3.21B`)** | **`493.13M` (`0.49B`)** | **`6.91 GiB`** |

**VRAM Footprint on 98 GiB RTX PRO 6000:**
- **Step 1 Critic Training:** `6.91 GiB` (weights) + `5.99 GiB` (grads) + `11.97 GiB` (`bf16` Adam moments) = **`24.87 GiB` static**, ~32–35 GiB peak including activations (~2.5× faster per step than a 28-block model!).
- **Phase 2 Policy Co-Residency:** Only **`5.76 GiB`** (`trunk + q1_head` in `bf16` `eval()`, sharing the actor's already-encoded `VideoVAE` snapshots and `Qwen3-VL` captions!).
- *(Easy down-scaling later: changing `video_cond_block_indices`, `action_cond_block_indices`, and `single_block_indices` in `config_critic_lego.yaml` drops `trunk + Q` to `2.23B / 4.2 GiB` or `1.25B / 2.3 GiB` with zero code changes.)*

---

## 3. Episodes & Negative Stage-Progress Reward (Exact Rules & Math)

### 3.1 Episode Construction (`rl/flowdpg/episodes.py`)

One RL episode = **one complete brick-placement sequence from first `approach` through final `push in`, chaining immediate retries on the same brick**:
1. **Chaining retries:** In `meta/sub_episodes.parquet`, if attempt $u$ ends unplaced (`placed == False`) and attempt $u+1$ immediately retries the **same piece** (`gap <= 90` frames), they merge into **one continuous episode** (`105` clean 1-shot successes + `50` multi-attempt recoveries + `65` true give-up failures across `lego1..4`).
2. **Truncations (`truncated = True`, not failures):** Unplaced attempts with `mistake_types == ""` that hit the end of a recording file (`val ep=0 [2748:2937]`) or abort a clean open-jaw `approach` straight into `return home` at session end (`lego1 ep=2 u=6`, `lego3 ep=0 u=5`) have their unrecorded tail chunks excluded rather than penalized with $V_{\text{fail}}$.
3. **`return home` segments:** Excluded from brick-placement episodes.

### 3.2 Per-Frame Negative Burn Rate & `is_holding` State Machine

Every unfinished frame burns a negative per-second rate $\text{rate}(t) < 0$ that becomes less negative as stages progress, using a per-episode boolean `is_holding` to distinguish pre-release `adjust` from post-release `adjust`:

| Subtask Verb at Frame $t$ | `is_holding` Transition | Burn Rate $\text{rate}(t)$ |
|---|---|---:|
| `approach` / `reposition` | `is_holding <- False` | **$-1.00 / \text{s}$** |
| `grasp` | `is_holding <- True` | **$-0.85 / \text{s}$** |
| `move` / pre-release `adjust` (`is_holding == True`) | `True` | **$-0.70 / \text{s}$** |
| `release` | `is_holding <- False` | **$-0.55 / \text{s}$** |
| post-release `adjust` (`is_holding == False`) / `push in` | `False` | **$-0.40 / \text{s}$** |

With $\gamma_{\text{sec}} = 0.96$ ($\gamma = 0.96^{1/30} \approx 0.99864$, $\gamma^{60} = 0.9216$), per-frame reward is normalized by $(1 - \gamma)$:
$$r_t = \text{rate}(t) \cdot (1 - \gamma)$$
- **Stalling at $-1.00/\text{s}$ forever:** $\sum_{k=0}^\infty \gamma^k (-1.00)(1 - \gamma) = \mathbf{-1.0000}$.
- **Success (`placed == True`):** Absorbing terminal value **$V_{\text{success}} = \mathbf{0.0000}$** (negative clock stops).
- **Give-Up Failure (`placed == False`, physical drop/stall):** Terminal value **$V_{\text{fail}} = \mathbf{-1.0000}$** (exact fixed point of never finishing—giving up at $t = 1\text{ s}$ or $t = 25\text{ s}$ both yield $-1.00$, whereas finishing yields `-0.34` clean or `-0.68` with retry, eliminating early-quit shortcuts).
- **Wrong-Subtask Soft Failure (`outcome in {"wrong_target", "wrong_piece"}`):** Terminal value **$V_{\text{wrong}} = \mathbf{-0.6500}$** (softer than $-1.00$ because the brick remains intact on the board/table and costs ~one recovery cycle rather than an unrecoverable drop/stall, while staying strictly below recovery successes `-0.55 -> 0.00`).
- **60-frame Chunk Target ($n_t = \min(60, T_{\text{end}} - t)$, $R_t = \sum_{k=0}^{n_t - 1} \gamma^k r_{t+k}$):**
  - Interior ($t + 60 < T_{\text{end}}$): $y_Q = R_t + 0.9216\,\bar{V}_{\bar{\psi}}(s_{t+60})$ (using frame $(t+60)$'s updated subtask caption).
  - Terminal success: $y_Q = R_t + 0.00$.
  - Terminal wrong-subtask soft failure: $y_Q = R_t + \gamma^{n_t}(-0.65)$.
  - Terminal give-up failure: $y_Q = R_t + \gamma^{n_t}(-1.00)$.

### 3.3 Subtask as Bearer of Truth: Deterministic Expanded Roots (`annotation/rebot/build_counterfactual_roots.py`)

To prevent the critic from scoring physically clean insertions high while ignoring the requested coordinates `(x1, y1)-(x2, y2)` or piece identity, we expand each annotated Lego root into **static, hardlinked LeRobot roots** (0 extra bytes of video/depth, 100% shared `VideoVAE` and wrist-depth memmaps via `parent_root` in `meta/counterfactual_manifest.json`):
1. **Dual Inference Rollout Views (`-annotated-actual-v1` & `-annotated-goal-v1`):**
   - `actual`: hindsight physical truth (wrong-spot insertions that interlock cleanly become `placed = True` `0.00` under their *actual* landed `(x, y)` coordinates).
   - `goal`: original commanded prompt from `meta/online_labels.parquet` (wrong-spot insertions fail at the end of `move` with `outcome = "wrong_target"` $\to V_{\text{wrong}} = -0.65$; wrong-piece pickups fail at the end of `grasp` with `outcome = "wrong_piece"` $\to V_{\text{wrong}} = -0.65$; physical misses/drops keep `V_fail = -1.00`).
2. **2x Board-Occupancy-Verified Coordinate Swaps (`-cf-coord1-v1`, `-cf-coord2-v1`):**
   - Reconstructs live `16 x 8` board occupancy per recording episode and picks 2 distinct, physically unoccupied target boxes matching the brick's exact footprint (`>= 4.0` studs from actual placement, `>= 3.5` studs apart).
   - Preserves `approach -> grasp -> move <piece> to (x', y')` and terminates the sequence in `wrong_target` (`-0.65`) right at the end of `move`.
3. **Visible-Distractor Piece Swaps (`-cf-piece-v1`):**
   - Only swaps `approach`/`grasp` to a distinct piece picked from the table in a **later** sub-episode of the same recording episode (guaranteeing both bricks are simultaneously visible in the scene) and terminates in `wrong_piece` (`-0.65`) right at the end of `grasp`.
4. **Unified $V_\psi$ & $Q_\phi$ Terminal Anchoring (`train_v: true` across all sources):**
   - Every real and counterfactual source trains **both** $Q_\phi$ and $V_\psi$ ($\tau = 0.70$). At uncommitted early states (where both good `1.0x` and wrong `0.2x` trajectories start), asymmetric expectile $\tau = 0.70$ keeps $V_\psi(s_{\text{start}}, c)$ near the good branch (`~85%` weight on $Q_{\text{good}}$), while once a trajectory commits into a wrong-piece / wrong-spot visual state $s_{t+60}$, $V_\psi(s_{t+60}, c)$ drops sharply to the `-0.65` anchor—propagating the terminal penalty cleanly backward through multi-chunk Bellman backups.

---

## 4. Training Step & Physical-Space Sobolev Action Proposal

### 4.1 Micro-Batch Losses (`rl/flowdpg/trainer.py`)
Both $V_\psi$ and $Q_\phi$ output `111`-bin HL-Gauss distributions on **`[-1.05, +0.05]`** (`0.01` spacing, 5 bins of padding past `-1.00` and `0.00` for `< 1e-6` boundary bias):
1. **$L_Q$ (TD loss, trains trunk + $Q_\phi$):** $\text{CE}\big(z^Q(M(s_t), a_t),\; q_{\text{HL}}(y_Q)\big)$.
2. **$L_V$ (Smooth $\tau = 0.70$ expectile loss, trains $V_\psi$ on detached $M(s_t)$):** Expectile-weighted HL-Gauss cross-entropy against EMA $q_{\text{bar}} = \bar{Q}_{\bar{\phi}}(s_t, a_t)$ with smooth gate $w_\delta = 0.30 + 0.40\,\sigma((q_{\text{bar}} - \text{sg}(\bar{V}_\psi)) / 0.0075)$.
3. **$0.5\,L_{\text{dilated}}$ (25% In-State Half-Speed Counterfactuals):** Reuses $M(s_t)$ (zero extra $s_t$ trunk pass) to supervise half-speed stretched trajectories $a_t^{(0.5)}$ against $\tilde{R}_t^{(0.5)} + \gamma^{60} \bar{V}_{\bar{\psi}}(s_{t+30}) < y_Q$, teaching $Q_\phi$ two action values at the **exact same state $s_t$**.
4. **$L_{\text{GP}}$ (Smooth Lipschitz Penalty):** One-sided penalty $10^{-3} \max(0, \|\nabla_{\tilde{a}} \bar{Q}_\phi\|_2 - 2.0)^2$ on 3-knot smoothly perturbed chunks $\tilde{a}$.

### 4.2 Metric-Consistent Physical-Space Sobolev Proposal (`rl/flowdpg/proposal.py`)
Given cached $M(s_t)$ and initial chunk $\hat{a}_0 \in \mathbb{R}^{60 \times 7}$:
1. Compute $\frac{\partial \bar{Q}_\phi}{\partial \hat{a}}$ in `fp32` and **pull back to physical degrees** ($\tilde{g}_{k,d} = \frac{2 w_d}{q_{99}[k,d] - q_{01}[k,d]} \frac{\partial \bar{Q}_\phi}{\partial \hat{a}_{k,d}}$), removing the $87\times$ late-horizon quantile distortion.
2. Apply **zero-pinned Sobolev smoothing** $\tilde{d} = (I + 6^2 D_1^\top D_1 + 10^4 D_2^\top D_2)^{-1} \tilde{g}$ ($\Delta c_{-1} = 0$, smooth ramp-in at frame 0).
3. Step within **decoupled arm (`3.0°` RMS) and gripper (`8.0°` RMS) physical trust regions** gated by $\tanh(\|\tilde{g}\|_K / g_0)$, clamped to joint limits (`[-270°, 0°]` gripper) while preserving compliant grip preload.
