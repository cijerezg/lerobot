# Probes on FLUX 3 Action (2026-11-27)

> **Status:** written on 2026-11-27. Every command ran once on checkpoint 000800 of `rebot-flux3-tidy-20261126` with 2-3 frames (they finish and write their pages); no full run yet, outputs not reviewed.

The probe suite reads a policy through `probes/base.py::ProbablePolicy`. FLUX 3 gets its own adapter,
`probes/adapters/flux3.py` (policy type `flux3_rl`); the MolmoAct2 adapter and probes are unchanged.
Probes run by hand on a saved checkpoint, from `config_rl.yaml` (commands in `CHEAT_SHEET.md`).

## What the adapter reads

The DiT has 5 own-stream blocks per stream, then 28 joint blocks over one sequence, in this order:

| part | tokens (this run) |
|---|---|
| text (caption) | 320 |
| future video, 6 latent frames of 8x16 | 768 |
| snapshots at -2 s, -1 s, 0 s, each 14x28 (top = left half, wrist = right half) | 1176 |
| action | 42 |
| state at -2 s, -1 s, 0 s | 3 |

A capture reads one conditional DiT pass of one sampling step and stops the sampler after it.

| probe | what it reads on flux3 |
|---|---|
| attention, attention budget | attention of the 42 action tokens over the whole sequence at joint blocks `spatial_layers` (0, 9, 18, 27). `timestep` picks the sampling step: 0 = first, 1 = last, 0.5 = third of 4. Overlays: 6 grids (2 cameras x 3 times). Budget rows: text, future video, the 6 grids, each state token, action |
| representations | mean token per group at each block's output (`repr_view: block_output`), first sampling step. Layers 0-4 = own-stream blocks, 5-32 = joint blocks. Groups: `action`, `state` (state token at 0 s), `img_external_0` / `img_wrist_0` (top / wrist half of the snapshot at 0 s), `subtask` (the whole caption) |
| action trace (3D page, sim rendering) | the policy's own sampler, unchanged probe |
| future video | the denoised video tokens of the policy's own sampler, decoded by the VAE (adhoc script, not in the suite) |
| input swap | switches `state`, `image`, `velocity`, `torque`; each moves that input at all three observation times. The commands before the frame move with `state` |

## Frames

Everything runs on the validation episode `rebot_val_2026-11-27-small-objects-v1-annotated-v1`
(`val_dataset_path`; 1 episode, 9,084 frames, 303 s: screwdrivers to the case, nuts to the peg, dice to the
cup, plugs to the box, nuts again, home). Frame = index in the root.

Grasp starts (the frame the gripper starts closing), failed and good on the same object. "Failed" follows
`meta/mistakes.parquet`:

| object | failed | good |
|---|---|---|
| nut | 2009 (failed_close) | 2133 |
| nut | 2786 (failed_close) | 2946 |
| die | 7331 (failed_close) | 7400 |
| blue plug | 7654 (failed_close) | 7783 |
| nut | 8226 (slip) | 8461 |

Clean first grasps: 368 (screwdriver), 5214 (die, torque pins at 1.9), 6524 (red plug).

- **Future video** (`adhocs/flux3_smoke/video_checkpoint.py`): 3 seeds, recorded on top, once as is ("No
  mistakes are made.") and once with `--mistake`. The 13 grasp starts above were replaced on 2026-11-27: their
  1.4 s only show the closing. The clips now start just before an outcome, so the outcome is inside the video:

  | moment | frame | in the recording |
  |---|---|---|
  | nut release | 2426 | misses the peg (holder still empty afterwards) |
  | nut release | 3233, 3785 | lands |
  | nut release | 4881, 8666 | not settled from the wrist view |
  | lift | 2835 | arm lifts, nut stays on the table |
  | lift | 8320 | nut lifted about 3 cm, slides out at 8346 |
  | lift | 2190, 3010, 8505 | nut comes up |
  | lift | 5240 | die comes up |
- **Input swap, action trace**: 20 frames = the pairs except 2786 / 2946, 5214, 6524, and 30 (at home), 270
  (still above the screwdriver), 510 (carry, wrist turning), 690 (before the release), 1200 (screwdriver
  pressed into the case, lift torque 17), 1800 (empty move), 4500 (nut held still over the peg), 5330 (die
  dropped), 7980 (fastest move), 8790 (return home). Donors of the input swap are unchanged (same episode at
  least 4 s away, matched, random), all from this episode.
- **Attention budget**: `n_frames_across_subtasks` (24) random frames, drawn from each subtask in turn.
- **Representations**: the val episode first (152 frames, one every 2 s), then up to `max_episodes` (6)
  training episodes under `repr_max_frames` (700).

## Known approximations

- Demonstration targets (`normalize_gt_actions`): the delta of the first step is taken from the measured position, not from the command before the frame.
- An input swap cell is a full sample (4 steps); 16 cells x 3 donors per anchor.
- The start noise of a sample is action noise + future video noise; one seed fixes both.

## Found on the first runs

- `make_dataset` on the flux3 config returns the policy's 45-frame window per index, so `load_probe_dataset`
  loads the root directly for `flux3_rl`.
- Input swap on a one-episode root: matched / random donors come from the same episode, at least 4 s away.

Not checked: that dataset index = parquet row in `frame_windows`.
