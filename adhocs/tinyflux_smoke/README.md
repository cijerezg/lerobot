# tinyFLUX smoke

**Question.** Does tinyFLUX (`policies/tinyflux`) build from the FLUX 3 Action base, how large is it, and what
do one decision and one update cost?

**Run** (workspace root, needs the GPU, about 1 min):

```bash
uv run python lerobot/adhocs/tinyflux_smoke/smoke.py            # --batch 8
```

Inputs are noise (3 snapshot latents, 3 states, one real caption through the Molmo word table). The update
is the set of passes SAC needs with placeholder losses, not the SAC trainer.

**Findings (2026-11-27, RTX PRO 6000, bf16).**

| | |
|---|---|
| trunk (2 text + 2 snapshot + 6 joint blocks) | 1,235 M |
| actor head (2 blocks) | 246 M |
| critic head (2 blocks) | 246 M |
| trained total | 1.726 B |
| target copies (trunk + critic head, not trained) | 1,481 M |
| Molmo word table (frozen lookup) | 396 M |
| tokens: text / snapshots / state | 26 / 1,176 / 3 |
| one decision, batch 1 | 15-16 ms |
| update passes, batch 8 | 0.62 s, peak 27.0 GiB |

Gradient paths: the critic loss reaches the trunk, the actor loss does not (`actor_trains_trunk = False`).

## SAC update check (2026-11-28)

**Question.** Does the SAC update (`rl/tinyflux`, `docs/notes/tinyflux.md`) move the parameters it should and no others?

**Run** (workspace root). CPU, tiny model (width 48), stand-ins for the VAE and the word table, noise batches,
three updates through `TinyFluxTrainer`, about 20 s:

```bash
CUDA_VISIBLE_DEVICES="" uv run python lerobot/adhocs/tinyflux_smoke/sac_check.py
```

One update at full size on the GPU (real model, VAE and word table; prints time and peak memory). Not run yet:

```bash
uv run python lerobot/adhocs/tinyflux_smoke/sac_check.py --full --batch 8
```

**Findings (CPU).** All assertions pass:

- the knot noise gives straight lines through the knots at steps 0 / 14.5 / 29, and the log prob is the 21 knot values';
- chunk return / bootstrap / valid on a hand-made frame table;
- the critic step moves trunk + critic head only, the actor step moves actor head + `log_alpha` only (the first
  step of each moves only the readouts, which start at zero);
- the target equals trunk + critic head exactly at every `target_update_period`-th critic step;
- a reset puts the readouts back at zero, keeps the trunk and alpha, copies the target, and drops the Adam
  moments of the reset parameters;
- a checkpoint reads back equal (targets, `log_alpha`, critic step count included).
