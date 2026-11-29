# tinyFLUX: actor and critic for the SAC rounds (2026-11-27, updated 2026-11-29)

> **Status:** built, off (**parked 2026-11-29** while revising base training). Full numerical/RL audit, hybrid in-process online MuJoCo (`OnlineSimRunner` + `OnlineTransitionBuffer`) + offline real/sim-seed trainer, twin critic, `tanh`-squashed knot distribution, BC warmup/anchor, and reward/quantile fixes landed and verified end-to-end on GPU + live MuJoCo (`18/18` unit tests + `sac_check.py --full --batch 32` + 16-step `rl_offline.py` smoke run). Ready to resume via `config_rl_tinyflux.yaml` once base training revisions settle.

## Handoff — Picking This Back Up (2026-11-29)

RL pretraining (`tinyflux_rl`) is temporarily **postponed** while fixing issues in the upstream/original base training. Everything needed to resume is already implemented and tested in place.

### 1. What Was Audited & Fixed (2026-11-29)
1. **Squashed Knot Policy & Exact `mean`-Dependent `log_prob`** (`policies/tinyflux/{configuration_tinyflux.py,modeling_tinyflux.py}`):
   - Replaced unsquashed `.clamp(-6, 6)` Gaussian (`~165 deg/s`) and `mean`-independent `log_prob` with smooth `tanh` squashing $a = B \tanh(u / B)$ (`action_clip = 2.0`), smooth `tanh`-bounded `log_std` in `[-4.5, -1.8]` (`log_std_init = -2.5`), $1/\sqrt{D}$ $\mu$P readout scaling on `Actor.spread_out`, and exact knot Jacobian $-\sum_{k,d} \log(1 - \tanh^2(u_{k,d}/B))$.
2. **Twin Critic, Action-Magnitude Preservation, Symmetric Value Support & Caption Masking** (`policies/tinyflux/modeling_tinyflux.py`, `policies/flux3/f3/transformer.py`):
   - Added twin critic heads (`critic`, `critic2` + `target_critic`, `target_critic2`) sharing `trunk` with clipped double-Q $\min(Q_1, Q_2)$.
   - Replaced scale-erasing single-linear `Critic.action_in` with a biased 2-layer `Linear -> SiLU -> Linear` MLP + pooled action+value readout (`0.5 * (h[:, :-1].mean(1) + h[:, -1])`), moved `value_token` RoPE ID to `[0, 0, 0, -2]` (avoiding collision with caption token 1), set `num_value_bins = 281` over symmetric `[-3.5, 3.5]` (`0.025` spacing, initial uniform `Q = 0.0`), and implemented stochastic-rounded `bf16` Polyak EMA (`target_tau = 0.005`).
   - Added `attn_mask` support in `flux3/f3/transformer.py` (`Attention`, `ModeBlock`, `SingleStreamBlock`) so zero-padded variable-length captions are masked cleanly.
3. **Critic-Guided Actor + Gentle BC Anchor, Clean Bellman Targets & LR Warmup** (`rl/tinyflux/{sac.py,rl_tinyflux.py}`, `rl/utils.py`):
   - Set `backup_entropy = False` by default (eliminating the `-0.0225`/chunk target penalty that drowned out `+0.012`/chunk progress rewards).
   - Actor runs pure BC warmup (`bc_only` for `step < rl_warmup_steps` [300]) so live sim starts from a working policy, then optimizes $-\min(Q_1, Q_2)(s, \mu(s))$ (`use_mean_for_q = True`) + `bc_weight = 0.1` expert-gated BC anchor (`expert = unit_succeeded()`).
   - Added linear LR warmup + `critic_head_lr_multiplier = 2.0` + `"alpha"` optimizer group registration.
4. **Reward Units, Real-Data Weight Calibration & Zero-Centered Delta Quantiles** (`rl/tinyflux/transitions.py`, `rl/flux3/windows.py`, `/config_rl_tinyflux.yaml`):
   - Disabled the 30s sim unit-timeout `-1.0` failure penalty on real human teleop demos (`apply_timeout=is_sim`) and fixed `t == 0` boundary handling.
   - Centered joint delta quantiles symmetrically (`symmetric_deltas=True`, `first_step_from_state=True`) so `0.0` velocity maps to `0.0` normalized action (`q01 = -q99` on arm joints).
   - Calibrated real-source `reward_weights` (`torque: 0.01, table: 0.01` on `tidy`, `small1`, `small2`; `0.1` on sim) so all 4 roots have positive median `return_to_go` and `0.0000` outside `[-3.5, 3.5]`.
5. **Hybrid In-Process Online MuJoCo + Offline Replay** (`rl/tinyflux/{online_sim.py,rl_tinyflux_trainer.py}`, `scripts/rl_offline.py`):
   - `OnlineSimRunner` steps `RebotB601Sim` live inside `rl_offline.py` (`online_sim_chunks_per_trigger = 5` every `online_sim_every = 2` steps after warmup, ~`0.15s`/chunk under `MUJOCO_GL=egl`), clamps command anti-windup within `±10°` of measured `pos`, commits seam-safe chunk transitions into `OnlineTransitionBuffer`, backfills `to_go`/`expert` at unit end, and mixes **50% online sim + 50% stratified offline (`sim_round0` + `tidy` + `small1` + `small2`)** per batch.

### 2. Checklist Before Resuming (After Base Training Revisions)
- [ ] **Base checkpoint path:** Check `policy.model.base_weights` in `/config_rl_tinyflux.yaml` if the FLUX 3 / base model checkpoint moves or is retrained (`outputs/runs/flux3_small1_v2/...` currently).
- [ ] **Dataset roots & reward annotations:** If real or sim-seed datasets in `dataset.sources` are regenerated or re-annotated while revising base training, re-verify return ranges with:
  ```bash
  PYTHONPATH=lerobot/src ./.venv/bin/python -m lerobot.rl.tinyflux.transitions <root1> <root2> ...
  ```
- [ ] **Shared `flux3` modules:** Remember `policies/flux3/f3/transformer.py` (`attn_mask`) and `rl/flux3/windows.py` (`symmetric_deltas`, `first_step_from_state` — opt-in flags, default `False` for `flux3_rl`) are shared with FLUX 3; keep those keyword arguments intact when editing FLUX 3 base training.
- [ ] **Re-run unit & smoke checks before a full run:**
  ```bash
  PYTHONPATH=lerobot/src ./.venv/bin/pytest lerobot/tests/rl/test_tinyflux_rl.py lerobot/tests/rl/test_flux3_seam.py lerobot/tests/rl/test_trainer.py -v
  PYTHONPATH=lerobot/src ./.venv/bin/python lerobot/adhocs/tinyflux_smoke/sac_check.py --full --batch 32
  ```
- [ ] **Launch hybrid online-sim + offline-real RL pretraining:**
  ```bash
  MUJOCO_GL=egl PYTHONPATH=lerobot/src ./.venv/bin/python -m lerobot.scripts.rl_offline \
    --config_path=config_rl_tinyflux.yaml
  ```

## What it is

One model, `policies/tinyflux`, made of FLUX 3 Action blocks at their original width (3072, 24 heads).

| part | blocks | starts from | reads |
|---|---|---|---|
| trunk, text | 2 | `txt_mode_blocks` 0, 1 | caption (zero-padding masked) |
| trunk, snapshots | 2 | `content_mode_blocks.video_cond` 0, 1 | 3 snapshots (1,176 tokens) |
| trunk, joint | 6 | `single_blocks` 0, 5, 10, 15, 20, 25 | text + snapshots + 3 state tokens |
| actor head | 2 | `single_blocks` 26, 27 | trunk output + 30 learned queries |
| twin critic heads (`critic`, `critic2`) | 2 each | `single_blocks` 26, 27 (own copies) | trunk output + 2-layer action MLP + value token |

- The trunk never sees an action. In a head block only the head's tokens are updated; variable-length captions mask out padded zero vectors across trunk and heads.
- Actor: one pass gives unconstrained pre-squash `raw_mean` (`30 x 7`) and smooth `tanh`-bounded `log_std` at 3 knots per joint; exploration noise is drawn at the knots, interpolated along the chunk, added to `raw_mean`, and smoothly squashed via $B \tanh(u / B)$ (`action_clip` = $B = 2.0$) with exact knot Jacobian `log_prob` that depends on `raw_mean`.
- Twin Critics: $Q_1(s, \text{chunk}), Q_2(s, \text{chunk})$ as logits over `num_value_bins` [281] on `[-3.5, 3.5]` (HL-Gauss target, clipped double-Q $\min(Q_1, Q_2)$).
- Target critics: copies of trunk + both critic heads, updated each step via stochastic-rounded `bf16` Polyak EMA (`target_tau` = 0.005).
- Hybrid Online-Sim + Offline-Real Loop (`rl/tinyflux/online_sim.py`): after `rl_warmup_steps` [300] of Critic TD + Actor BC warmup, `OnlineSimRunner` steps an in-process MuJoCo small-objects environment chunk-by-chunk (`online_sim_every` gradient steps) into `OnlineTransitionBuffer`, mixing live online sim transitions (`online_sim_batch_fraction` = 0.5) with stratified offline sim-seed + real teleop transitions in every update.
- Gradients: the critic loss trains the trunk; the actor head reads the trunk output detached
  (`actor_trains_trunk = False`, one switch for the other rule).
- No denoising, so FLUX's timestep modulation is a constant per stream. Each is a learned (shift, scale,
  gate) started from FLUX's value at t = 0 (observation, critic actions) or t = 1 (actor queries). This
  drops `time_in`, `vector_in` and all modulation layers (about 0.25 B).

## Text

Molmo's word-embedding table (`model.transformer.wte.embedding`, 154,624 x 2560), lookup only, no language
model pass. A fresh 2560 -> 3072 layer (7.9 M) feeds the 2 text blocks, which supply the context. A caption
is 26 tokens. Shorter captions in a batch end in zero vectors that are still attended.

## Numbers

See `adhocs/tinyflux_smoke/README.md`: 1.726 B trained, 15-16 ms per decision, 0.62 s and 27 GiB for the
update passes at batch 8.

## SAC update (2026-11-28)

Code: `rl/tinyflux/` (`transitions.py`, `sac.py`, `rl_tinyflux.py`, `rl_tinyflux_trainer.py`). Training is offline,
in rounds: collect in sim, add the root to `dataset.sources`, run `rl_offline.py` on the fixed buffer. Config
keys are fields of `TinyFluxRLConfig`; defaults in brackets.

**Transition of frame t.** $H$ = `model.chunk_size` [30], $\gamma$ = `discount` per step [$0.97^{1/30}$],
$w$ = `reward_weights` [1 for each of progress / time / torque / table / drop / failure],
$T$ = last frame of the recorded episode. The critic's unit is one object (approach, grasp, move, release), not
the episode. With $p_t$ = `reward.placed` (a place that counts), $q_t$ = `reward.released` (a release or drop
without a place, an object off the desk), $f_t$ = sim only: last frame of a run that stopped with an object not
placed (`next.truncated`: end of the plan, IK failure; 0 in a real root), $u_t$ = first frame of the unit of frame $t$ (the episode's first
frame, or the frame after the last done) and $L$ = `unit_max_s` [30] in frames:

$$d_t = p_t \lor q_t \lor f_t \lor (t - u_t + 1 = L), \qquad \texttt{reward.failure}_t = -\,[\,d_t \land \lnot p_t\,]$$

The lookback and the frames of $s_{t+H}$ still follow the recorded episode.

$$r_t = \sum_{k \in \text{terms}} w_k \,\texttt{reward.}k_t$$

$$n_t = \min\big(H,\; T - t + 1,\; 1 + \min\{k \ge 0 : d_{t+k}\}\big), \qquad R_t = \sum_{k=0}^{n_t - 1} \gamma^k r_{t+k}$$

$$b_t = \begin{cases} 0 & \exists\, k < n_t : d_{t+k} \\ \gamma^H & \text{otherwise} \end{cases} \qquad
m_t = \big[\, b_t = 0 \;\lor\; t + H \le T \,\big]$$

$m_t = 0$: the episode ends inside the chunk without a done, $s_{t+H}$ was never recorded, the transition is
left out of the critic loss.

**State and action.** $s_t$ = caption, snapshots and 21-wide states at frames $t + o$, $o \in \{-60, -30, 0\}$
(`memory.history_offsets_seconds`), held at the episode start. $s_{t+H}$ uses $o + H$, so one more frame per
camera is read ($t + 30$). Action of step $j$, as `flux3_rl`: $u_{t+j} = c_{t+j} - c_{t+j-1}$ for the arm
joints, $u_{t+j} = c_{t+j}$ for `delta_absolute_dims` [gripper], $c$ = stored command. States and actions are
scaled per dim with the 1% / 99% quantiles of the round-0 roots, $\hat x = \mathrm{clip}\big(2 (x - q_{01}) / (q_{99} - q_{01}) - 1,\ \pm 6\big)$,
no squashing. $a_t = \hat u_{t:t+H} \in \mathbb{R}^{30 \times 7}$.

**Policy.** Trunk features $z = f_\theta(s)$. Actor head: mean chunk $\mu_\phi(z) \in \mathbb{R}^{30 \times 7}$,
$\log \sigma_\phi(z) \in \mathbb{R}^{3 \times 7}$ clamped to [`log_std_min`, `log_std_max`] = [-5, 0]. With
$\varepsilon \sim \mathcal{N}(0, I_{3 \times 7})$, knot noise $\xi = \sigma \odot \varepsilon$ at steps
$\tau_i = 14.5\, i$, $i \in \{0, 1, 2\}$:

$$a_j = \mu_j + (1 - \lambda_j)\, \xi_{\lfloor j / 14.5 \rfloor} + \lambda_j\, \xi_{\lfloor j / 14.5 \rfloor + 1}, \qquad \lambda_j = j / 14.5 - \lfloor j / 14.5 \rfloor$$

$$\log \pi(a \mid s) = \sum_{i=0}^{2} \sum_{d=1}^{7} \Big( -\tfrac{1}{2} \varepsilon_{id}^2 - \log \sigma_{id} - \tfrac{1}{2} \log 2\pi \Big)$$

The density is that of the 21 knot values, not of the 210-dim chunk.

**Critic.** $Q_{\theta,\psi}(s, a) = \sum_i p_i c_i$, $p = \mathrm{softmax}(\text{critic head}(z, a))$, $c_i$ =
`num_value_bins` [101] centers evenly spaced on [`value_min`, `value_max`] = [-10, 10]. Target network
$\bar\theta, \bar\psi$ = copy of trunk + critic head. With $a' \sim \pi_\phi(\cdot \mid f_\theta(s_{t+H}))$
(online trunk, no gradient) and $\alpha = e^{\log\alpha}$:

$$y = \mathrm{clip}\Big( R_t + b_t \big( Q_{\bar\theta,\bar\psi}(s_{t+H}, a') - \alpha \log \pi(a' \mid s_{t+H}) \big),\ v_{\min},\ v_{\max} \Big)$$

$$q_i(y) = \Phi\Big(\frac{e_{i+1} - y}{\varsigma}\Big) - \Phi\Big(\frac{e_i - y}{\varsigma}\Big), \qquad \varsigma = \rho\, (c_1 - c_0)$$

$e_i$ = midpoints between centers, $e_0 = -\infty$, $e_{\text{last}} = +\infty$, $\rho$ = `hl_gauss_sigma_ratio` [0.75].

$$L_Q(\theta, \psi) = \frac{\sum_t m_t \big( -\sum_i q_i(y_t) \log p_i(s_t, a_t) \big)}{\max(1, \sum_t m_t)}$$

$a_t$ is the stored chunk. One critic, no twin. Optimizer `critic` (`critic_lr` [5e-5]) holds $\theta, \psi$.

**Actor.** $z = f_\theta(s_t)$ without a gradient, $\psi$ held fixed, $a \sim \pi_\phi(\cdot \mid z)$ by the
formula above (gradient through $\mu$ and $\sigma$):

$$L_\pi(\phi) = \frac{1}{B} \sum_t \big( \alpha \log \pi_\phi(a \mid s_t) - Q_{\theta,\psi}(s_t, a) \big)$$

Optimizer `policy` (`actor_lr` [5e-5]) holds $\phi$ only. All samples count (no $m_t$).

**Temperature.** $\bar{\mathcal{H}}$ = `target_entropy_per_dim` [-1] $\times\, 3 \times 7 = -21$, $\log\alpha$ fp32,
start `alpha_init` [0.01], optimizer `alpha` (`alpha_lr` [3e-4]), $\log \pi$ from the actor pass without a
gradient:

$$L_\alpha(\log\alpha) = -\frac{1}{B} \sum_t e^{\log\alpha} \big( \log \pi(a \mid s_t) + \bar{\mathcal{H}} \big)$$

**One loop step of `rl_offline.py`.** `utd_ratio` [1] critic steps, each followed by the target rule; then one
actor + temperature step if step $\ge$ `critic_warmup_steps` [0] and step mod `policy_update_freq` [1] = 0.
$u$ = number of critic steps so far (saved in the checkpoint):

- target: $u \bmod N = 0 \Rightarrow (\bar\theta, \bar\psi) \leftarrow (\theta, \psi)$, $N$ = `target_update_period` [200].
- reset: before a critic step, `reset_period` $= P \ne$ None, $u > 0$, $u \bmod P = 0 \Rightarrow$ every part in
  `reset_parts` [actor, critic; trunk allowed] goes back to what the build gives (base blocks, fresh input
  layers, readouts at zero), $(\bar\theta, \bar\psi) \leftarrow (\theta, \psi)$, the Adam moments of the reset
  parameters are dropped. $\log\alpha$ and the buffer stay.
- Gradient norm clipped at `optimizer_grad_clip_norm` [1.0] per optimizer; AdamW betas (0.9, 0.99), stochastic
  rounding on (bf16 weights).

**Batch mix.** `dataset.sources[].weight`: sim 0.8, real 0.2; one source = sim only. Each root needs
`reward.<term>` and `next.done`.

**Value range helper.** `uv run python -m lerobot.rl.tinyflux.transitions <root> ...` prints min / 1% / median /
99% / max of $r_t$, $R_t$ and the return to go $\sum_{k \ge 0} \gamma^k r_{t+k}$. Round 0 from the raw
`rewards.json` (484 episodes, 255,331 frames): return to go 1% -2.4, median 2.5, 99% 6.4, min -15.8, max 7.9.

## Logged

Every `log_freq` steps `TinyFluxTrainer.log_metrics` prints one console line per group (`[TINYFLUX] step N <group>: ...`)
and sends the same names to Aim as `train/<group>/<name>` (Aim gets nothing at step 0). A step = `gradient_accumulation_steps`
batches; unless a line says otherwise a value is computed per batch and averaged over them. $B$ = batch size,
$m$ = valid, $\langle x \rangle_m = \sum_t m_t x_t / \max(1, \sum_t m_t)$, $\tilde y$ = the target before the clamp.
The `critic` and `batch` lines describe the critic's batches, the `actor` line the actor's (other draws); no
`actor` line during `critic_warmup_steps`.

- `critic/loss` = $L_Q$
- `critic/q_data` = $\frac{1}{B} \sum_t Q(s_t, a_t)$, $a_t$ the stored chunk
- `critic/q_data_sim`, `critic/q_data_real` = mean of $Q(s_t, a_t)$ over the step's samples from sim roots / real roots (sim = the root's parquet files hold the reward columns); absent when the step has no such sample
- `critic/q_data_std` = standard deviation of $Q(s_t, a_t)$ over the batch (how far Q moves across states)
- `critic/q_other_minus_q_data` = $\frac{1}{B} \sum_t \big( Q(s_t, a_{t'}) - Q(s_t, a_t) \big)$, $a_{t'}$ the stored chunk of the batch's next sample (one more pass of the critic head, no gradient); `critic/q_other_abs_change` = the mean of its absolute value (how far Q moves across actions); `critic/q_data_above_other` = share of samples with $Q(s_t, a_t) > Q(s_t, a_{t'})$. A critic that ignores the action: abs change far under `q_data_std`, share 0.5
- `critic/q_data_minus_return_to_go` = mean over the step's samples of $Q(s_t, a_t) - G_t$, $G_t = \sum_{k \ge 0} \gamma^k r_{t+k}$ to the end of the unit (the first done, or the episode end); `critic/q_data_return_to_go_corr` = their correlation over the step's samples
- `critic/target` = $\langle y \rangle_m$
- `critic/td_error` = $\langle |y - Q(s_t, a_t)| \rangle_m$
- `critic/target_below_min` = $\langle [\tilde y < v_{\min}] \rangle_m$, `critic/target_above_max` = $\langle [\tilde y > v_{\max}] \rangle_m$
- `critic/next_log_prob` = $\langle \log \pi(a' \mid s_{t+H}) \rangle_m$
- `critic/valid` = $\frac{1}{B} \sum_t m_t$
- `critic/done` = $\frac{1}{B} \sum_t m_t [b_t = 0]$
- `critic/grad_norm` = norm of the gradient of $L_Q$ over $\theta, \psi$ before clipping, once per step
- `actor/loss` = $L_\pi$
- `actor/q` = $\frac{1}{B} \sum_t Q(s_t, a)$, $a$ the actor's sample
- `actor/q_minus_q_data` = $\frac{1}{B} \sum_t \big( Q(s_t, a) - Q(s_t, a_t) \big)$, one more pass of the critic head without a gradient
- `actor/q_above_q_data` = share of samples with $Q(s_t, a) > Q(s_t, a_t)$
- `actor/mean_abs`, `actor/data_abs` = mean of $|\mu_\phi(s_t)|$ / $|a_t|$ over $B \times 30 \times 7$; `actor/mean_beyond_2`, `actor/data_beyond_2` = share of those values beyond $\pm 2$
- `actor/mean_std_states`, `actor/data_std_states` = the chunk averaged over its 30 steps, its standard deviation over the batch, averaged over the 7 joints, for $\mu_\phi$ / the stored chunk (near 0 = one output for every state)
- `actor/log_prob` = $\frac{1}{B} \sum_t \log \pi(a \mid s_t)$
- `actor/alpha` = $e^{\log\alpha}$ after the step, `actor/alpha_loss` = $L_\alpha$
- `actor/log_std_mean`, `actor/log_std_min`, `actor/log_std_max` = mean / min / max of $\log\sigma$ over the batch's $B \times 3 \times 7$ knot values
- `actor/log_std_at_min` = share of knot values with $\log\sigma \le$ `log_std_min`, `actor/log_std_at_max` = share with $\log\sigma \ge$ `log_std_max`
- `actor/mean_to_data` = mean over $B \times 30 \times 7$ of $|\mu_\phi(s_t) - a_t|$, scaled action units
- `actor/grad_norm` = norm of the gradient of $L_\pi$ over $\phi$ before clipping, once per step
- `batch/return_<term>` = $\langle \sum_{k < n_t} \gamma^k w_{\text{term}}\, \texttt{reward.term}_{t+k} \rangle_m$ for progress / time / torque / table / drop / failure: the term's part of $R_t$ (weighted, discounted, summed over the chunk); the six add up to $\langle R_t \rangle_m$
- `batch/samples_<source name>` = number of samples from that source in the step's batches (a sum, not a mean)
- `lr/critic`, `lr/policy`, `lr/alpha` = the optimizers' learning rates
- `run/critic_seconds`, `run/actor_seconds` = wall time of the critic step / the actor step; `run/seconds_per_step` = their sum
- `run/gpu_peak_gib` = `torch.cuda.max_memory_allocated()` in GiB, since the process started

The loop itself adds `offline_buffer_size` and, every step, `Optimization frequency loop [Hz]`.

## Validation (2026-11-28)

`scripts/sim_builders/small_objects/validate_tinyflux.py <run>/checkpoints/<step>/pretrained_model` writes
`<run>/validation/step_<8 digits>/`: `summary.json`, `rollouts/<scene>/<mode>/`, `clips/<scene>_<mode>.mp4`. On the
DGX: `remote_validate.sh` / `chase_validate.sh` (the policy type is read from the checkpoint's `config.json`).
Weights $w$, unit limit $L$, discount $\gamma$ and the value range are the checkpoint's. Everything is in value units.

**Return to go.** With $e_t$ = the first done frame at or after $t$ (the end of the unit of frame $t$):

$$G_t = \sum_{k=0}^{e_t - t} \gamma^k r_{t+k}$$

**Critic numbers of a set of frames $F$.** $Q_t = Q_{\theta,\psi}(s_t, a_t)$, $p_t$ = the critic's bin probabilities:

| name | formula |
|---|---|
| `correlation` | Pearson correlation of $Q_t$ and $G_t$ over $F$ |
| `mean_abs_error` | $\frac{1}{\lvert F \rvert} \sum_t \lvert Q_t - G_t \rvert$ |
| `mean_q`, `mean_return` | means of $Q_t$, $G_t$ |
| `edge_bins` | mean of $p_{t,0} + p_{t,\text{last}}$ (probability on the two outer bins) |
| `return_outside` | share of frames with $G_t \notin [v_{\min}, v_{\max}]$ |

**Dataset frames.** Per root, `--frames` [300] random frames whose unit has its done inside the recorded episode;
$a_t$ = the stored chunk; $s_t$ built as in the trainer, the frames decoded from the root's videos (no buffer cache).

| frames | held out |
|---|---|
| `--held-out` roots [`rebot_val_2026-11-27-small-objects-v1-annotated-v1`, 1 episode, 18 units] | yes: in no source |
| each source of the checkpoint's `train_config.json` | no: training frames, named so in the table |
| the decisions of the rollouts below | yes for sim: the checkpoint's own rollouts |

**Sim rollouts.** The first `--scenes` [16] of `SCENES` (round 0 scenes, fixed list: one object of each kind, two of
a kind, mixed kinds, more objects), once per mode, seed 0: `sampled` = mean chunk + knot noise (as
`collect_round.py`), `mean` = the mean chunk. A rollout ends as in the collector (all placed, an object off the desk,
or a unit at $L$). Per rollout: objects placed; units placed / failed / at the limit ($d_t \land p_t$,
$d_t \land q_t$, the rest); `return_per_unit` = mean of $G_u$ over the first ticks $u$ of the units; each term per
second $\frac{1}{\text{seconds}} \sum_t w_k \,\texttt{reward.}k_t$; seconds. At every decision tick $t$:
$Q(s_t, \text{executed chunk})$ next to $G_t$ of the rollout, summed up in the critic table as `sim rollouts, <mode>`.

Not logged to Aim: the validation path of `remote_validate.sh` has no Aim step.

## Open

1. Which base blocks to keep. The indices above are evenly spaced placeholders, not measured.
2. The dropped modulation layers leave room for 8 joint blocks under 2 B (1.97 B).
3. Smoked 2026-11-28 only: 20 updates through `rl_offline.py` at batch 8 (critic step 0.83 s, actor step 0.35 s,
   29 GiB), sim only and sim 0.8 + one real root 0.2. No real run. The VAE encodes 4 frames per sample in the
   critic step and 3 in the actor step, inside the loop.
   2026-11-28, with the log above: 12 steps, all four sources, batch 8 x 2 batches per step, critic step 1.6 s, actor
   step 0.71 s, 31.8 GiB; the actor's pass on the stored chunk takes 8 ms per batch of 8.
4. Not measured, set by hand: `target_update_period`, `target_entropy_per_dim`, `alpha_init`, the three learning
   rates, `hl_gauss_sigma_ratio` (0.75 as Farebrother et al. 2024; the MolmoAct2 critic ran larger), the value range.
5. The sim collector (`scripts/sim_builders/small_objects/collect_round.py`) loads a trainer checkpoint with
   `TinyFluxPolicy.from_pretrained` and builds the same inputs as the trainer, except the image tokens: the
   collector encodes the raw render, the trainer the frame decoded from the dataset video.
7. A real root takes `next.done`, `next.truncated` and `reward.<term>` from `rewards.reward_columns(root)`; its
   reward weights are `reward_weights` of the source in `dataset.sources` (not set = `policy.reward_weights`).
   The weights of the real roots are not decided.
6. `actor_trains_trunk = True` is not handled by the trainer (the actor step computes the trunk without a gradient).
