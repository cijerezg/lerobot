# Many-vs-Single Object Ambiguity Trace (`lerobot/adhocs/ambiguity_trace`)

Tests whether a FLUX 3 policy learns genuine multimodal directional branching across multiple loose candidate objects (`MANY`) vs. concentrating tightly on a lone loose object (`SINGLE`), or mode-averaging into empty table space between candidates.

## Anchor Design (6 Open-Table / Empty-Container Pairs = 12 Anchors)

Defined in [`anchors.json`](anchors.json) and previewed in `outputs/analysis/ambiguity_trace/anchor_pairs_preview.png`.
Every anchor starts either from `HOME` (unoccluded `TOP` view, empty container) or overlooking the bare-wood field (`WRIST` + `TOP` showing loose objects on bare wood, with the target container/compartment empty):

| Pair | Subtask | `MANY` Anchor (`4–20` loose candidates) | `SINGLE` Anchor (`1` loose candidate) | View Regime |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `approach nut` | `small2` `ep0:f35` (10+ nuts, empty peg) | `small5` `ep2:f85` (1 nut, empty peg) | High from `HOME` |
| **2** | `approach nut` | `small2` `ep1:f158` (10+ nuts on wood, empty peg) | `small5` `ep4:f60` (1 nut on wood, empty peg) | Bare-wood field |
| **3** | `approach die` | `tidy` `ep10:f145` (17+ dice on wood, empty cup) | `small6` `ep9:f5` (1 die on wood, empty cup) | High overview |
| **4** | `approach die` | `small1` `ep2:f5` (11 dice in `WRIST`, no cup) | `small6` `ep6:f5` (1 die in `WRIST`, no cup) | Bare-wood `WRIST` |
| **5** | `approach yellow plug` | `tidy` `ep6:f145` (5 yellow / 17 loose plugs, empty box) | `small3` `ep2:f55` (1 yellow plug, high) | High overview |
| **6** | `approach red plug` | `tidy` `ep19:f2645` (4 red plugs on wood, empty red slot) | `small5` `ep0:f55` (1 red plug on wood, empty red slot) | Bare-wood `WRIST` |

## Commands

Run 16 noise seeds per anchor (default 4-step UniPC, `sampler_shift_action=2.0` from `config_rl.yaml`):

```bash
uv run python lerobot/adhocs/ambiguity_trace/run.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model \
    --n-seeds 16
```

Compare 1-step (pure Tweedie conditional mean / noise perturbation) vs. 4-step vs. 16-step ODE integration:

```bash
uv run python lerobot/adhocs/ambiguity_trace/run.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model \
    --n-seeds 16 --flow-steps 1

uv run python lerobot/adhocs/ambiguity_trace/run.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/001400/pretrained_model \
    --n-seeds 16 --flow-steps 16
```

Optional MuJoCo arm videos from the saved `action_trace_records.npz`:

```bash
uv run python -m lerobot.probes.action_trace_sim \
    --records outputs/analysis/ambiguity_trace/<run_tag>/action_trace_records.npz \
    --time-scale 2
```
