# tinyFLUX: actor and critic for the SAC rounds (2026-11-27)

> **Status:** model built and smoke-tested on noise inputs (`adhocs/tinyflux_smoke`). SAC update and trainer
> seam `tinyflux_rl` built 2026-11-28 and checked on the CPU with a tiny model (`adhocs/tinyflux_smoke/sac_check.py`);
> no update at full size and no run through `rl_offline.py` yet, and `config_rl.yaml` does not name it. Block
> choice and every SAC default below are provisional.

## What it is

One model, `policies/tinyflux`, made of FLUX 3 Action blocks at their original width (3072, 24 heads).

| part | blocks | starts from | reads |
|---|---|---|---|
| trunk, text | 2 | `txt_mode_blocks` 0, 1 | caption |
| trunk, snapshots | 2 | `content_mode_blocks.video_cond` 0, 1 | 3 snapshots (1,176 tokens) |
| trunk, joint | 6 | `single_blocks` 0, 5, 10, 15, 20, 25 | text + snapshots + 3 state tokens |
| actor head | 2 | `single_blocks` 26, 27 | trunk output + 30 learned queries |
| critic head | 2 | `single_blocks` 26, 27 (own copy) | trunk output + action chunk + value token |

- The trunk never sees an action. In a head block only the head's tokens are updated.
- Actor: one pass gives the 30 x 7 chunk and a log std at 3 knots per joint; exploration noise is drawn at
  the knots, interpolated along the chunk and added.
- Critic: Q(s, chunk) as logits over `num_value_bins` (HL-Gauss target, as in `rl/molmoact2/hybrid_critic.py`).
- Target critic: a copy of trunk + critic head.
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
without a place, an object off the desk), $u_t$ = first frame of the unit of frame $t$ (the episode's first
frame, or the frame after the last done) and $L$ = `unit_max_s` [30] in frames:

$$d_t = p_t \lor q_t \lor (t - u_t + 1 = L), \qquad \texttt{reward.failure}_t = -\,[\,d_t \land \lnot p_t\,]$$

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

## Open

1. Which base blocks to keep. The indices above are evenly spaced placeholders, not measured.
2. The dropped modulation layers leave room for 8 joint blocks under 2 B (1.97 B).
3. Smoked 2026-11-28 only: 20 updates through `rl_offline.py` at batch 8 (critic step 0.83 s, actor step 0.35 s,
   29 GiB), sim only and sim 0.8 + one real root 0.2. No real run. The VAE encodes 4 frames per sample in the
   critic step and 3 in the actor step, inside the loop.
4. Not measured, set by hand: `target_update_period`, `target_entropy_per_dim`, `alpha_init`, the three learning
   rates, `hl_gauss_sigma_ratio` (0.75 as Farebrother et al. 2024; the MolmoAct2 critic ran larger), the value range.
5. The sim collector (`scripts/sim_builders/small_objects/collect_round.py`) loads a trainer checkpoint with
   `TinyFluxPolicy.from_pretrained` and builds the same inputs as the trainer, except the image tokens: the
   collector encodes the raw render, the trainer the frame decoded from the dataset video.
7. A real root takes `next.done`, `next.truncated` and `reward.<term>` from `rewards.reward_columns(root)`; its
   reward weights are `reward_weights` of the source in `dataset.sources` (not set = `policy.reward_weights`).
   The weights of the real roots are not decided.
6. `actor_trains_trunk = True` is not handled by the trainer (the actor step computes the trunk without a gradient).
