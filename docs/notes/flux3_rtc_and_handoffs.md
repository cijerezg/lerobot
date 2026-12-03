# FLUX 3 Real-Time Chunking (RTC), Horizon Trade-Offs & Handoffs (2026-12-03)

> **Status:** investigation & design proposal, 2026-12-03. Full mathematical audit, forensic analysis of 28,030 hardware rollout frames (`09-42-54` and `10-38-00`) + 201,963 training frames, and live 7B GPU counterfactuals on `rebot-flux3-tidy-20261202/checkpoints/000800`. Self-contained interactive HTML version with embedded zoomable figures: `outputs/analysis/rtc_handoff_deep_dive_2026-12-03/report.html`.

---

## 0. Executive Summary

Today's 30 Hz hardware rollouts of `rebot-flux3-tidy-20261202` (`000600` & `000800`, `chunk_size=60`, `rtc_config.execution_horizon=10`, `video_loss_weight=0.04`) showed smooth coarse approaches and grasps on the die, red plug, and nut, but exhibited:
1. **Violent velocity/momentum kicks at chunk merges** (especially when entering a chunk at speed),
2. **~0.43 Hz hover oscillations near small targets** (consecutive chunks reversing direction ~51% of the time rather than holding zero velocity), and
3. **Sluggish or destructive subtask handoffs** (`1.04s` mean / `1.40s` max lag after pressing `n`, and gripper opening backward on `grasp die -> move die to cup`).

Aligning all **577 autonomous chunk merges** in today's logs to their exact 30 Hz parquet frames and running controlled GPU counterfactuals on checkpoint `000800` traced all three behaviors to concrete, fixable mechanisms:

1. **Bug #1 — ΠGDM Euler guidance in `RTCProcessor` over-relaxes (`1.413x > 1.0`) inside 4-step shifted `cosmos_unipc_order2`:**
   `RTCProcessor.denoise_step` (`policies/rtc/modeling_rtc.py:226-235`) uses PI's 10-step unshifted Euler weight $g(t) = \min\big(\frac{t^2+(1-t)^2}{t(1-t)}, 10\big)$. FLUX 3 runs 4-step `cosmos_unipc_order2` with `sampler_shift = 5.0` (`ticks = [999, 937, 833, 624]`, `sigmas = [0.9998, 0.9373, 0.8331, 0.6247, 0.0]`), which forms $x_0^{(k)} = \hat{x}_0^{(k)} + (\sigma_k g_k) w (y_{\text{prev}} - \hat{x}_0^{(k)})$. Because $\sigma_k g_k = [10.00, 9.37, 4.32, \mathbf{1.413}]$, **Step 3 jumps straight to $\sigma=0$ with $+41\%$ overshoot *past* $y_{\text{prev}}$ in the *opposite* direction of the new target**—verified on **81.6% of all 577 hardware merges today** (`mean cos = -0.50`) and distorting unguided `chunk[32:60]` via joint DiT attention by `2.00°` RMS.
2. **Bug #2 — Tail-buffer sleep semantics (`2.0 Hz -> 0.85 Hz`) & `p95` delay inflation (`rl/rtc_actor_runtime.py:847-862`):**
   Sleeping while `qsize > execution_horizon + current_delay` makes executed steps per chunk equal $s = \text{chunk\_size} - d - \text{execution\_horizon}$. Bumping `chunk_size` from `40` (`20261129`) to `60` (`20261202`) silently slowed replanning from **2.0 Hz (`15` steps, 0s sleep)** to **0.85 Hz (`35` steps = `1.17s`, `0.65s` idle GPU sleep)**, executing stale tails out to `t + 1.67s` where validation error (`6.5°–7.2°`) and seed spread (`1.5°–1.94°`) double. Meanwhile, `LatencyTracker.p95(maxlen=100)` pinned `model_delay = 19` on 33% of `10-38-00` merges when `real_delay = 14–15`, locking the first `4–5` executed ticks 100% to the stale chunk.
3. **Bug #3 & #4 — Handoff seams (non-causal `filtfilt`, `EXP` tick-0 drop, `1.04s` subtask dead time, and `70.7%` training subtask bleed):**
   - Live 7B testing uncovered a subtle trap in `RTCAttentionSchedule.EXP`: its steepest drop is at `k = d` (`1.000 -> 0.785`, a 21.5% 1-tick step!), giving `2.24°` seam jump on `Merge 8813`. Replacing it with a **Half-Cosine C¹ S-Curve** + **convex `gw <= 1/t` cap** + **12-tick history-padded Butterworth splice** reduced seam acceleration kink on the live 7B model by **15.2x** (`6.35° -> 0.42°`).
   - Pressing `n` neither wakes the sleeping inference worker (`1.04s` mean lag) nor unguides the gripper after `d`—causing Bug #1 to open the gripper backward (`-15.9° -> -18.3°`) on `grasp die -> move die to cup`.
   - Across the 4 training roots, **70.7% of `grasp` segment frames** have a 60-step window that crosses into `move` (`96.9%` for `release`), teaching `grasp` tails `[30:60]` to lift off rather than hold zero velocity at contact.

---

## 1. Visual Diagnostics & Counterfactual Figures

### Figure 1 — RTC Execution Schedule & `p95` Delay Inflation
![RTC Timeline and Delay Inflation](../../../outputs/analysis/rtc_handoff_deep_dive_2026-12-03/figures/fig1_rtc_timeline_and_delays.png)

### Figure 2 — Bug #1: ΠGDM × 4-Step Shifted UniPC Overshoot & Schedule Continuity
![UniPC Overshoot Mechanics](../../../outputs/analysis/rtc_handoff_deep_dive_2026-12-03/figures/fig2_unipc_overshoot_mechanics.png)

### Figure 3 — Hardware Rollout X-Ray: 31x Seam Kink, Double-Surge Sawtooth & Frame 8813 Snap
![Hardware Seam Kink and Double Surge](../../../outputs/analysis/rtc_handoff_deep_dive_2026-12-03/figures/fig3_hardware_seam_kink_and_double_surge.png)

### Figure 4 — Live 7B (`20261202/000800`) GPU Counterfactuals on Real Rollout Frames
![Live 7B GPU Counterfactuals](../../../outputs/analysis/rtc_handoff_deep_dive_2026-12-03/figures/fig4_live_7b_gpu_counterfactuals.png)

### Figure 5 — Hover Limit Cycles, Horizon Error/Seed Spread & Velocity Predictability Decay
![Hover Oscillations and Horizon Decay](../../../outputs/analysis/rtc_handoff_deep_dive_2026-12-03/figures/fig5_hover_oscillations_and_horizon_decay.png)

### Figure 6 — Subtask & Teleop Handoffs: Training Bleed, 1.04s Lag & Live 7B Subtask Handoff Fix
![Subtask and Teleop Handoffs](../../../outputs/analysis/rtc_handoff_deep_dive_2026-12-03/figures/fig6_all_handoffs_subtask_and_teleop.png)

---

## 2. Live 7B Counterfactual Summary (`20261202/000800` on `10-38-00` Frames)

| RTC / Handoff Configuration (Identical Seed) | Merge 8813 Step `‖Δa‖` | Merge 8813 Max Kink `‖Δ²a‖` | Merge 8813 `α` Toward New | Merge 10154 Step `‖Δa‖` | Merge 10154 `α` Toward New | DiT `[32:60]` Shift vs Unguided |
|---|---:|---:|---:|---:|---:|---:|
| **0. Unguided** (raw splice at `d`) | `13.59°` | `13.67°` | `+1.000` | `1.81°` | `+1.000` | `0.00°` |
| **1. Current Production RTC** (`max_gw=10, LINEAR, md=17/19`) | **`5.22°`** | **`6.35°`** | **`-0.231` (wrong way!)** | **`0.81°`** | **`-0.317` (wrong way!)** | **`2.00°`** |
| **2. Convex Cap (`gw <= 1/t`) + `EXP`** (`md=d`) | `2.24°` | `2.38°` | `+0.163` | `0.43°` | `+0.229` | `1.20°` |
| **3. Convex Cap (`gw <= 1/t`) + `LINEAR`** (`md=d`) | `0.90°` | `1.00°` | `+0.065` | `0.22°` | `+0.111` | `1.18°` |
| **4. Convex Cap + Half-Cosine C¹ S-Curve + BW-Aligned Splice** | **`0.41°`** | **`0.42°` (15.2x ↓)** | **`+0.024`** | **`0.15°` (5.3x ↓)** | **`+0.074`** | **`1.15°`** |

---

## 3. Horizon Trade-Off (`chunk=60` Option A vs. `chunk=36–45` Option B)

- **3D Video VAE constraint (`configuration_flux3.py:336-341`):** `len(range(0, chunk_size, future_video_stride))` must be `1` or `>= 9` (encoding to `3` latent frames = `507` wrist tokens). Thus `future_video_stride = 6` crashes for `chunk_size < 49`.
  - **`chunk_size = 36, future_video_stride = 4`** (`1.20s`, `7.5 Hz` wrist video -> `9` frames -> `3` latents = `507` tokens): zero wasted loss, **but tight on latency spikes** (`36 - 19 - 15 = 2` ramp steps left if `d` spikes to `19`).
  - **`chunk_size = 45, future_video_stride = 5` (Recommended Sweet Spot, `1.50s`, `6.0 Hz` wrist video -> `9` frames -> `3` latents = `507` tokens):** drops the zero-velocity-correlation `[45:60]` tail, wastes zero strided video frames (`chunk=60, stride=6` decoded 10 frames and threw away the 10th in `1 + 9//4 = 3`), focuses 100% of `flow_loss` on `[0:45]`, and keeps **30 post-delay steps** (`16` executed at `1.88 Hz` + `10–12` S-curve ramp + `2–4` spike buffer).

---

## 4. Actionable Two-Stage Plan

1. **Stage 1 — Immediate Runtime & Handoff Fixes (No Retraining; Test on `20261202/000800`):**
   - **Convex UniPC cap (`policies/rtc/modeling_rtc.py`):** Clamp `guidance_weight = min(c * inv_r2, max_gw, 1.0 / time)` so `cosmos_unipc` performs exact convex prefix projection at all 4 steps.
   - **Half-Cosine C¹ S-curve schedule (`RTCAttentionSchedule.COSINE`):** `0.5 * (1 + cos(pi * u))` over `[d : d + 12]` so both endpoints have zero slope (`dw/dk = 0`).
   - **Decoupled `~1.9 Hz` replanning + `p50` delay (`rl/rtc_actor_runtime.py`):** Use `latency_tracker.percentile(0.50)` (`maxlen=20`) for `current_delay`, wake after `replan_steps = 16` executed steps while capping `guided_steps = current_delay + 12`.
   - **Subtask-switch fast handoff:** Wake `rtc_inference_worker` immediately when `current_subtask != last_inferred_subtask` (`1.04s -> 0.48s` reaction), shorten arm ramp to `4` steps, and zero gripper guidance for `[d:]`.
   - **Causal Butterworth splice & takeover polish:** Prepend the last 12 executed robot commands before filtering `new_raw[d:]`, store post-Butterworth normalized actions in `original_queue`, and flush stale velocities during `_ramp_leader`.
2. **Stage 2 — Next Training Run (`config_rl.yaml`):**
   - Switch to `chunk_size: 45`, `n_action_steps: 45`, `future_video_stride: 5`, and restore `video_loss_weight: 0.20`.
   - Add opt-in `clamp_at_subtask_end: true` on `COMMAND_WINDOW` / future video indices so `grasp`, `move`, and `release` learn clean terminal zero-velocity holds instead of bleeding across subtask boundaries.
