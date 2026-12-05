# Many-vs-Single Object Ambiguity Trace (`lerobot/adhocs/ambiguity_trace`)

Tests whether a FLUX 3 policy learns genuine multimodal directional branching across multiple candidate objects (`MANY`) vs. concentrating tightly on a lone remaining object (`SINGLE`), or mode-averaging into empty table space between candidates.

## Anchor Design (6 Pose-Matched Pairs = 12 Anchors)

Defined in [`anchors.json`](anchors.json) and previewed in `outputs/analysis/ambiguity_trace/anchor_pairs_preview.png`.
Every anchor starts right after a container release (`peg`, `cup`, or `organizer box`) at the start of `"approach <object>"`, before the arm commits to a horizontal direction and before target objects fill the wrist view:

| Pair | Object | `MANY` Anchor (`4–7` candidates) | `SINGLE` Anchor (`1` candidate, ends in `return home`) | Starting Pose |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `nut` | `small2` `ep0:f1305` (7 nuts, 19 cm spread) | `small1` `ep3:f1616` (1 nut) | Over ring holder (`peg`) |
| **2** | `nut` | `small3` `ep4:f5109` (6 nuts, 18 cm spread) | `small3` `ep0:f6558` (1 nut) | Over clear organizer `box` |
| **3** | `die` | `small3` `ep5:f11888` (6 dice, 21 cm spread) | `small6` `ep12:f4097` (1 die) | Over brown `cup` |
| **4** | `die` | `small3` `ep5:f12188` (5 dice, 21 cm spread) | `small5` `ep1:f1759` (1 die) | Over brown `cup` |
| **5** | `red plug` | `small3` `ep0:f2215` (4 red plugs, 20 cm spread) | `small3` `ep0:f6018` (1 red plug, **same episode**) | Over left clear `box` |
| **6** | `red plug` | `small1` `ep2:f11168` (4 red plugs, 13 cm spread) | `small3` `ep1:f8076` (1 red plug) | Over right clear `box` |

## Commands

Run 16 noise seeds per anchor (default 4-step UniPC, `sampler_shift_action=2.0` from `config_rl.yaml`):

```bash
uv run python lerobot/adhocs/ambiguity_trace/run.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model \
    --n-seeds 16
```

Compare 1-step (pure Tweedie conditional mean / noise perturbation) vs. 4-step vs. 16-step ODE integration:

```bash
uv run python lerobot/adhocs/ambiguity_trace/run.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model \
    --n-seeds 16 --flow-steps 1

uv run python lerobot/adhocs/ambiguity_trace/run.py \
    --checkpoint outputs/runs/rebot-flux3-tidy-20261204/checkpoints/last/pretrained_model \
    --n-seeds 16 --flow-steps 16
```

Optional MuJoCo arm videos from the saved `action_trace_records.npz`:

```bash
uv run python -m lerobot.probes.action_trace_sim \
    --records outputs/analysis/ambiguity_trace/<run_tag>/action_trace_records.npz \
    --time-scale 2
```

## Outputs (`outputs/analysis/ambiguity_trace/<run_tag>/`)

- `action_trace_all.html` — Interactive 3D Plotly Action Inspector with all 12 anchors interleaved (`Pair k MANY` followed immediately by `Pair k SINGLE`), plus **3D diamond markers on the table** showing all true candidate object positions (Gold `#1` = picked in demo; Orange `#2..#M` = other candidates from subsequent grasp FK in the same episode).
- `action_trace_many.html` / `action_trace_single.html` — Split 3D Plotly dashboards for each regime.
- `summary.md` / `summary.json` — Terminal spread (`mm`), horizontal XY angular fan (`deg`), per-candidate hit counts (`<= 4 cm` XY and `<= 12°` ray), and mean distance to nearest candidate vs. candidate centroid.
