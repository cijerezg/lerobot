# reBot Commands

Run everything from the workspace root with the root `.venv`. Never `uv run --project lerobot` (builds a separate env).

## Teleop

uv run --no-project --python .venv/bin/python lerobot/src/lerobot/scripts/lerobot_teleoperate.py \
    --robot.type=rebot_b601_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=rebot_follower_v1 \
    --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: \"427622270837\", width: 640, height: 480, fps: 30, use_depth: true, depth_filters: true, log_path: outputs/logs/realsense_wrist.log, log_severity: info}, top: {type: opencv, index_or_path: /dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._onn_USB_2.0_webcam_SN0001-video-index0, width: 640, height: 480, fps: 30, warmup_s: 3}}" \
    --teleop.type=rebot_102_leader \
    --teleop.variant=102HD \
    --teleop.port=/dev/ttyUSB0 \
    --teleop.id=rebot_leader_hd_v1 \
    --display_data=true

Cameras only (no robot, no leader; same cameras dict, streams to Rerun, Ctrl-C to stop):

uv run --no-project --python .venv/bin/python lerobot/adhocs/camera_preview/preview.py \
    --cameras="{ wrist: {type: intelrealsense, serial_number_or_name: \"427622270837\", width: 640, height: 480, fps: 30, use_depth: true, depth_filters: true, log_path: outputs/logs/realsense_wrist.log, log_severity: info}, top: {type: opencv, index_or_path: /dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._onn_USB_2.0_webcam_SN0001-video-index0, width: 640, height: 480, fps: 30, warmup_s: 3}}"

## Record

`depth_stride` must equal `policy.image_stride` in config_rl.yaml (which must divide `policy.chunk_size`).

uv run --no-project --python .venv/bin/python lerobot/src/lerobot/scripts/lerobot_record.py \
    --robot.type=rebot_b601_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=rebot_follower_v1 \
    --robot.cameras="{ wrist: {type: intelrealsense, serial_number_or_name: \"427622270837\", width: 640, height: 480, fps: 30, use_depth: true, depth_filters: true}, top: {type: opencv, index_or_path: /dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._onn_USB_2.0_webcam_SN0001-video-index0, width: 640, height: 480, fps: 30, warmup_s: 3}}" \
    --teleop.type=rebot_102_leader \
    --teleop.port=/dev/ttyUSB0 \
    --teleop.id=rebot_leader_v1 \
    --dataset.repo_id=cijerezg/lego-v1 \
    --dataset.single_task="Build on the green board" \
    --dataset.fps=30 \
    --dataset.depth_stride=3 \
    --dataset.num_episodes=16 \
    --dataset.episode_time_s=3600 \
    --dataset.reset_time_s=120 \
    --dataset.push_to_hub=false \
    --teleop.variant=102HD \
    --display_data=true

Keys: `h` park and end the episode, `f` freeze/unfreeze, right = end, left = re-record, Esc = stop. `p` toggles precision
mode: the follower moves `--teleop.precision_scale` (0.25) times the leader's motion from the pose at the key press,
gripper 1:1; `p` again holds the follower while the leader is driven onto it (0.5 s or more, not recorded), then 1:1 resumes.
`c` toggles contact haptics (on by default on `102HD`; `--teleop.contact_haptics=false` to start off,
`--teleop.haptic_mode=hybrid|damping|spring`, `--teleop.haptic_gain=1.0`): unloaded in free space, light damping/spring resistance when the follower stalls or presses on contact.

A crash or Ctrl-C mid-episode leaves `<root>/recovery/episode-XXXXXX.pkl` (state, action, task per frame) next to the
images. Rebuild those episodes into a new root (needs images on disk, so not with `--dataset.streaming_encoding=true`):

uv run python -m lerobot.scripts.recover_episodes --root ~/.cache/huggingface/lerobot/cijerezg/<run> --out outputs/data/<run>-recovered

## New dataset prep (once per dataset)

Anchor action stats (`--chunk-size` = `policy.chunk_size`):

uv run --no-project --python .venv/bin/python python -m lerobot.scripts.compute_delta_stats \
    --root outputs/data/rebot_dataset_dummy_v1 \
    --encoding anchor \
    --chunk-size 30

Memmap buffer cache (`--image-stride` = `policy.image_stride`, mismatch is a hard error):

uv run --no-project --python .venv/bin/python python -m lerobot.scripts.lerobot_memmap_buffer_cache \
    --repo-id cijerezg/rebot_dataset_dummy_v1 \
    --data-dir outputs/data/rebot_dataset_dummy_v1 \
    --cache-dir outputs/cache/buffer_cache-rebot-dummy-v1 \
    --image-storage-dtype uint8 \
    --image-stride 3

For `flux3_rl`: `--image-storage-size 448 448 --image-stride 1 --no-depth` (every RGB frame; 10 Hz wrist depth PNGs are cached separately on first startup in `outputs/cache/flux3_wrist_depth_v1/`).

## Offline training

uv run python -m lerobot.scripts.rl_offline --config_path=config_rl.yaml

Smoke test without Aim:

uv run python -m lerobot.scripts.rl_offline --config_path=config_rl.yaml --aim.enable=false

## Online round training (rollout + human corrections <-> dual-buffer flow updates)

Alternates ~4 min RTC rollout/intervention collection (`collect_seconds: 240`) and ~8 min flow-loss gradient bursts (`train_seconds: 480`, `B=16x1`, 50/50 Main Buffer + New Buffer) with one resident GPU policy/optimizer. Leaves `config_rl.yaml` untouched so normal offline training needs no revert.

```bash
# Warm up on dataset.sources (offline_steps: 400), then enter online rounds:
uv run python -m lerobot.scripts.rl_offline --config_path=config_rl_online.yaml

# Or jump straight into Round 1 from an existing checkpoint:
uv run python -m lerobot.scripts.rl_offline --config_path=config_rl_online.yaml \
    --policy.pretrained_path=outputs/runs/<run>/checkpoints/<step>/pretrained_model \
    --policy.offline_steps=0
```

Episode keys match standalone inference (`2` start, `1` success & park, `0` terminate & park, `5`/leader button takeover, `n`/`b`/`r` subtasks, `f` freeze). While **parked between episodes**: `t` ends collection early and starts training now, `k` skips/restores the last episode from the training buffer, `m` ends the session cleanly. Recorded rounds save to `<offline_output_dir>/online_rounds/round_XXX/{raw_dataset,annotated_dataset}` and auto-merge into `<offline_output_dir>/online_dataset_annotated` (with a ready-to-paste `dataset.sources` entry in `<offline_output_dir>/online_rounds/sources_snippet.yaml`).

## Aim metrics UI

Env setup (once, or after dependency changes):

uv sync --project lerobot --extra training --extra molmoact2 --extra pi

Start the UI (http://127.0.0.1:43800), during or after training:

uv run aim up --repo ./aim

## Inference (standalone, RTC)

Loads `inference_checkpoint_path` from config_rl.yaml. `inference_send_actions_to_robot: false` = read-only preflight. Subtasks: `n` next, `b` back, `r` home. Motion oracle (when `caption_include_motion: true`, latched per axis, resets on `n`/`b`/`r`): `a`/`d`/`z` left/right/neutral, `w`/`s`/`x` forward/backward/neutral, `q`/`e`/`c` up/down/neutral, `v` all neutral. `f` freezes both arms in place (policy idles, nothing recorded) so you can rearrange the scene; press again to resume.

```bash
uv run python -m lerobot.rl.inference_async --config_path=config_rl.yaml
```

## Sim eval (MuJoCo nail clippers, no hardware)

`config_rl_sim.yaml` = config_rl.yaml with `env.robot: rebot_b601_sim` (layouts in `lerobot/src/lerobot/robots/rebot_b601_sim/scenes/`, README there), `sim_autostart` instead of the leader, task T085 and the auto subtask scorer. One layout, the checkpoint of the yaml; the run ends by itself after `env.robot.episodes` parks:

MUJOCO_GL=egl uv run python -m lerobot.rl.inference_async --config_path=config_rl_sim.yaml [--env.robot.scene=twin_l1_tape_basket_right_p1]
uv run rerun "$(ls -dt outputs/train/$(date +%F)/*rebot-sim-nail* | head -1)/rerun.rrd"

Every layout on one checkpoint (what the chase runs on the DGX; default `small_layouts` = 16 core scenes × 8 seeds = 128 eps; pass `LAYOUTS="$(uv run python -c 'from lerobot.robots.rebot_b601_sim.tasks import main; main()' small_full_layouts)"` for all 36 single-object scenes, or `small_all_layouts` for all 48): `<run>/validation/step_<step>/sim/<layout>/{subtask_events.json,rl_rewards_ep*.json,videos/}` + `sim/{summary.md,summary.json,rl_card.png}` (per-scene means, SD/SE, seed dots, and lift counts). Locally on a fast GPU use `PARALLEL=8` (or `12`):

PARALLEL=8 lerobot/scripts/run_sim_eval.sh outputs/runs/<run>/checkpoints/<step>/pretrained_model

Post-hoc scene-by-scene statistical comparison between two checkpoints or runs (Welch t, empirical-Bayes moderated t, exact two-sample permutation p + BH-FDR q, seed win-loss, and Fisher exact lift p; also shown live inside `compare_probes` on the Sim tab):

uv run python -m lerobot.scripts.compare_sim_stats outputs/runs/<run_a>/checkpoints/<step> outputs/runs/<run_b>/checkpoints/<step> [--metric ret] [--sort p_perm]

Two checkpoints side by side in one rerun viewer (A top row, B bottom row, shared time axis: wrist, top, depth, joints, subtask events). Paths: checkpoint step dir, `validation/step_X`, `sim`, layout dir or `.rrd`; `--layout ep2` picks the layout, `--save x.rrd` writes the merged file instead of opening the viewer:

uv run python -m lerobot.scripts.compare_sim outputs/runs/<run_a>/checkpoints/<step> outputs/runs/<run_b>/checkpoints/<step> [--layout ep0] [--label a --label b]

## Rollout review (cut recorded inference episodes into a training root)

One command: renders a review video per episode (missing ones only) into `outputs/annotation/rollout_review_<date>/videos`, opens a browser page (http://127.0.0.1:7871). Pick an episode, play (space; 1x/2x/4x; arrows 1 s, shift 10 s), `[` at the start and `]` at the end of each stretch to remove (or type spans: `15-31, 36-43, 50-`), set the output root (default `outputs/data/rebot_rollouts_<date>-cut-v<N>`), Save = plan.json + build_root + verify_root + README. Every kept stretch becomes its own episode (no jump inside an episode, so no action chunk or history window runs across a cut). Unmarked episodes are kept whole; untick to leave one out. Several runs at once is fine.

uv run python -m lerobot.annotation.rebot.rollout_review outputs/train/<date>/<run> [<run> ...] [--out outputs/data/<root>]

## Subtask labeler (label a root's subtasks by hand)

One command: renders one clip per episode (top | wrist | wrist depth; missing ones only) into `outputs/annotation/passes/subtasks_<root>/clips`, opens a browser page (http://127.0.0.1:7872) with the clip over the position / velocity / torque traces of one joint. Keys `1`-`9` end that subtask at the playhead (it covers the stretch since the previous boundary) and open its text for a free edit (Enter keeps, Esc drops the edit, up/down = earlier texts); `0` = unlabelled up to here; space, arrows = one frame (shift 1 s), `-` `=` rate (0.25x-4x), `Q` `W` previous / next boundary, `E` edit, `[` `]` subtask starts / ends here, Del removes, Ctrl+Z undo. Every change is saved at once to `labels/episode_<E>.json` (`segments: [{start, end, class, subtask}]`, end exclusive); the labels found at launch are copied to `labels_history/`. The root is only read.

uv run python -m lerobot.annotation.rebot.subtask_labeler outputs/data/<root> --subtasks "approach tube" "grasp tube" "move tube to peg" "insert tube in peg" "return home" [--work <folder>] [--port 7872] [--no-open]

Labels -> a new root with the subtask tables (every episode whole, quality -1 = not graded; no precision / contact / speed tables):

uv run python -m lerobot.annotation.rebot.subtask_labels_root outputs/annotation/passes/subtasks_<root> --out outputs/data/<new root>

## Tip-offset targets (depth adapter targets of a subtask-labelled root)

Per frame, the vector from the gripper tip to the next grasp / release point, in the tool frame (forward kinematics + subtask labels; `lerobot/adhocs/tip_offset/README.md`). Writes `lerobot/annotation_data/tip_offset/<root>/targets.parquet` + `provenance.json`, and the check sheet `outputs/analysis/tip_offset/<root>/check.jpg`. The root is only read. Run once per new labelled root.

uv run python lerobot/adhocs/tip_offset/build.py outputs/data/<root>

3D view of episodes (arm, wrist depth cloud, arrow to the target: green = inside the wrist image, red = outside; about 10 s and 300 MB per episode), then open one or several:

uv run python lerobot/adhocs/tip_offset/view.py outputs/data/<root> --episodes 0,5      # or all
uv run rerun outputs/analysis/tip_offset/<root>/episode_000.rrd [episode_005.rrd]

## Merge annotated roots

Merges finished ReBot roots into one new root: videos and depth are hardlinked, tables re-indexed. Run verify_root after.

uv run python -m lerobot.annotation.rebot.merge_roots outputs/data/<root_a> outputs/data/<root_b> --out outputs/data/<merged>

## Data record

Episodes, frames and hours per root and per sampling group, from config_rl.yaml and the roots. Writes lerobot/dataset_info/DATA.md. Rerun after every data or config change; roots built but not yet in the config go in lerobot/dataset_info/pending.yaml.

uv run python lerobot/dataset_info/data_count.py

## Probe viewer

Browser UI over a run's probes (http://127.0.0.1:7870), rescans on refresh. Takes a run dir, `validation/`, or a `step_*` dir.

uv run python -m lerobot.scripts.view_probes outputs olmoact2_offline_rebot_all-v6

## Probes on a FLUX 3 checkpoint

By hand, from `config_rl.yaml` (settings under `probe_parameters`; what each probe reads: `lerobot/docs/notes/flux3_probes.md`). Local or Spark, one model load per command. All on the validation episode (`val_dataset_path`); the picked frames and why are in the note.

```bash
CKPT=outputs/runs/rebot-flux3-tidy-20261126/checkpoints/000800/pretrained_model
OUT=outputs/runs/rebot-flux3-tidy-20261126/probes/000800
VAL=outputs/data/rebot_val_2026-11-27-small-objects-v1-annotated-v1
FRAMES=30,270,510,690,1200,1800,2009,2133,4500,5214,5330,6524,7331,7400,7654,7783,7980,8226,8461,8790
# attention overlays (episode video); timestep 0 = first sampling step, 1 = last
uv run python -m lerobot.probes.attention --config config_rl.yaml --policy.pretrained_path $CKPT --dataset.root $VAL \
    --probe_parameters.output_dir $OUT/sampling_last --probe_parameters.timestep 1
# input swap: state / image / velocity / torque, on the picked frames (reads val_dataset_path)
uv run python -m lerobot.probes.input_swap --config config_rl.yaml --policy.pretrained_path $CKPT --probe_parameters.output_dir $OUT \
    --frame_indices=$FRAMES
# action trace (3D page) on the same frames, then the sim rendering
uv run python -m lerobot.probes.action_trace_probe --config config_rl.yaml --policy.pretrained_path $CKPT --dataset.root $VAL \
    --probe_parameters.output_dir $OUT --probe_parameters.trace_frames "0:${FRAMES//,/,0:}"
uv run python -m lerobot.probes.action_trace_sim --records $OUT/action_trace/action_trace_records.npz --time-scale 2
# representations: the val episode (152 frames) + up to 6 training episodes, 700 frames at most
uv run python -m lerobot.probes.representations --config config_rl.yaml --policy.pretrained_path $CKPT --probe_parameters.output_dir $OUT
# future video (1.4 s) just before an outcome, recorded on top and one row per seed: 5 nut releases over the peg
# (lands / misses) + 6 lifts (object comes up / stays / slips)
uv run python lerobot/adhocs/flux3_smoke/video_checkpoint.py --checkpoint $CKPT --data $VAL --out $OUT/future_video --seeds 0 1 2 \
    --frames 2426 3233 3785 4881 8666 2835 8320 2190 3010 8505 5240
# the same with "Mistakes are made." in the caption
uv run python lerobot/adhocs/flux3_smoke/video_checkpoint.py --checkpoint $CKPT --data $VAL --out $OUT/future_video --seeds 0 1 2 \
    --mistake --tag _mistake --frames 2426 3233 3785 4881 8666 2835 8320 2190 3010 8505 5240
```

To see them in `compare_probes`, link each checkpoint's outputs into the run's `validation/step_*` (links only, safe to repeat), then compare the steps:

```bash
RUN=$PWD/outputs/runs/rebot-flux3-tidy-20261126
for STEP in 000200 000400 000600 000800; do
  P=$RUN/probes/$STEP; V=$RUN/validation/step_00$STEP; mkdir -p $V
  for d in $P/sampling_last/attention $P/action_trace $P/action_trace/action_trace_sim \
           $P/future_video $P/validation/step_00$STEP/input_swap $P/validation/step_00$STEP/representations; do
    [ -d $d ] && ln -sfn $d $V/
  done
done
uv run python -m lerobot.scripts.compare_probes $RUN/validation/step_00000200 $RUN/validation/step_00000400 \
    $RUN/validation/step_00000600 $RUN/validation/step_00000800 --label=200 --label=400 --label=600 --label=800
```

## Action trace in sim

The Action Inspector's flow samples played on the MuJoCo reBot, one mp4 per anchor (demo arm + one panel per flow sample, camera frames, joint curves) shown in the probe viewer. In the suite it is its own probe, `enable_action_trace_sim` (needs `enable_action_trace`, which it runs after), flags from `probe_parameters.trace_sim_args` (`"--time-scale 2"` = half speed, `--execute` = physics); output `validation/step_*/action_trace_sim/anchor*.mp4` + `summary.json`. Rendering is offscreen EGL (`MUJOCO_GL=egl` is set by the script). By hand, on a checkpoint and chosen anchors:

```bash
uv run python -m lerobot.probes.action_trace_probe --config config_rl_validate.yaml \
    --policy.pretrained_path outputs/runs/<run>/checkpoints/<step>/pretrained_model \
    --dataset.root outputs/data/rebot_val_2026-10-14-v1 \
    --probe_parameters.output_dir outputs/runs/<run>/probes/<step>/<name> \
    --probe_parameters.trace_frames "<ep:frame,ep:frame,...>"
# trace_frames = explicit anchors, snapped to the image stride (the 2026-10-15 grasp anchor list is no longer on disk)
# other flags: --execute, --anchors, --episodes, --out
uv run python -m lerobot.probes.action_trace_sim --records outputs/runs/<run>/probes/<step>/<name>/action_trace/action_trace_records.npz --time-scale 2
# -> outputs/runs/<run>/probes/<step>/<name>/action_trace_sim/anchor*.mp4, visible in view_probes
```

## Representation trajectories

Uses `policy.pretrained_path` in `config_rl.yaml`. Captures separate image/state/action groups, real and constant prompts, then writes `trajectories.html` plus per-panel `panels/*.js` under `outputs/analysis/probe/validation/step_<checkpoint>/representations/` (or the configured probe output directory). Keep that directory together; the page loads panels and camera previews from it.

```bash
.venv/bin/python -m lerobot.probes.representations --config config_rl.yaml
# Replot an existing cache without loading the model or datasets; window radius is in seconds:
.venv/bin/python -m lerobot.probes.representations --config config_rl.yaml \
    --probe_parameters.mode=plot --probe_parameters.repr_local_window_s=2.0
```

Pick a geometry (raw cosines are ~1 everywhere; robot- or episode-centered shows the structure) and a measure (cosine, L2 distance, norm ratio), an episode, then slide through frames: cameras, the within-episode matrix, the frame's profile against the background level, the ranked matches in other episodes (top 5 episodes per category) and the aligned cross-episode grid follow. The grid centers the selected frame and its match and compares the two episodes at offsets of ±Δ·span seconds (Δ 1–8 s, 11×11 or 15×15). Sampling is one frame every `repr_stride_s` (2 s); whole episodes are kept while they fit `repr_max_frames` (1600 → about 18 three-minute episodes); constant text doubles captures. `max_episodes` is per robot and counts training episodes; held-out (val) episodes go first under `repr_holdout_episodes` (default all). The report shows the stride and median gap. Changing the stride or frame budget needs recollection.


## Probe compare

Checkpoint compare puts one to four runs or checkpoints side by side at http://127.0.0.1:7871.
Pass run or validation folders (each opens at its last checkpoint) or explicit `step_*`
folders. Two checkpoints from the same run work as separate comparison slots:

```bash
uv run python -m lerobot.scripts.compare_probes \
    outputs/runs/<run>/validation/step_00000400 \
    outputs/runs/<run>/validation/step_00000800 \
    --label=step-400 --label=step-800
```

A probe's outputs are navigated by axis: one chip row per axis parsed from the filenames
(attention: Episode, Layer, Camera, View; sim: Scene, Sim episode, Camera; input swap
examples: Kind, Band). Clicking a value keeps the other axes; a dashed chip has no output at
the current combination and jumps to the nearest one. Flat probes show their figures as cards.
**Wall** fans the camera axis out per run (every camera of the selected episode and layer,
synced within a run). Each run card has its own checkpoint buttons and a through-training
sparkline; **All runs at** moves every run to a common step; **Shared outputs** filters to
panels present in every run. Missing outputs read "not recorded". Probes the suite no longer
reads (spatial memorization, Jacobians, temporal attention, critic value, future visual) are
hidden from the rail.

**Copy link** preserves probe, output, checkpoints, baseline, filter and wall mode.
Keyboard: `j`/`k` switch probes, `n`/`p` switch outputs, Space plays/pauses the stage.
Refresh reloads newly written probe output.


## Remote validation on the DGX

Run one checkpoint's probe suite on the DGX and pull results to `outputs/remote_val/<run>-<step>/`. Syncs code + config_rl.yaml; datasets/stats/cache must already be on the DGX.

lerobot/scripts/remote_validate.sh outputs/runs/molmoact2_offline_rebot_v4/checkpoints/000400

Reattach to a detached run:

lerobot/scripts/remote_validate.sh --attach outputs/runs/molmoact2_offline_rebot_v4/checkpoints/000400

Flags: `--dry-run`, `--keep-checkpoint`, `--force-delete`, `--out DIR`, `--config PATH`, `--host`, `--sim` (the MuJoCo tiered eval, `run_sim_eval.sh` + `config_rl_sim.yaml`, instead of the probe suite; results in the same `validation/step_<step>/` as `sim/`).

## Chase a run's checkpoints (overnight)

Probes the newest unprobed checkpoint on the DGX until training exits or STOP. State in `<run>/validation/.chase/`.

setsid nohup lerobot/scripts/chase_validate.sh outputs/runs/<run> > /dev/null 2>&1 &

Sim eval instead of the probes (flags after `--` go to remote_validate.sh):

setsid nohup lerobot/scripts/chase_validate.sh outputs/runs/<run> -- --sim > /dev/null 2>&1 &

Probes and then the sim eval in one pass per checkpoint (both land in validation/step_<step>/; the sim shows up as the "Sim Nail" probe in compare_probes):

setsid nohup lerobot/scripts/chase_validate.sh outputs/runs/<run> -- --with-sim > /dev/null 2>&1 &

Stop after the pass in flight:

touch outputs/runs/<run>/validation/.chase/STOP

Probe a checkpoint by hand while the chase is up:

flock outputs/remote_val/.dgx.lock lerobot/scripts/remote_validate.sh <ckpt>

## tinyFLUX validation (tinyflux_rl checkpoints)

Critic against the return that followed (dataset frames + sim rollouts), 16 fixed scenes with the sampled and the mean chunk, clips. Writes `<run>/validation/step_<step>/` (`summary.json`, `clips/`, `rollouts/`); see `docs/notes/tinyflux.md`, "Validation".

MUJOCO_GL=egl PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/validate_tinyflux.py outputs/runs/<run>/checkpoints/<step>/pretrained_model

Flags: `--frames 300` (per root), `--scenes 16`, `--modes sampled mean`, `--held-out <root> ...`, `--out DIR`.

On the DGX (the policy type is read from the checkpoint; the dataset roots without `depth/` must already be there, the buffer cache is not used). `TINYFLUX_VAL_ARGS` = the script's flags:

lerobot/scripts/remote_validate.sh outputs/runs/<run>/checkpoints/<step>

TINYFLUX_VAL_ARGS="--scenes 2 --frames 64" lerobot/scripts/remote_validate.sh outputs/runs/<run>/checkpoints/<step>

Every new checkpoint of a run:

setsid nohup lerobot/scripts/chase_validate.sh outputs/runs/<run> > /dev/null 2>&1 &

A new real root (training or held out) needs its reward columns first (writes `outputs/sim_rl/real_rewards/<root name>.parquet` and rewrites `summary.json` there for the roots given):

PYTHONSAFEPATH=1 uv run python lerobot/scripts/sim_builders/small_objects/make_real_rewards.py <root> ...

## Hardware checks

Probe follower motors:

uv run python probe_rebot_motors.py

Leader USB check after any re-plug (must be 200/200; ch341 must be under Bus 003/005 in `lsusb -t`, Bus 001 drops bytes):

.venv/bin/python lerobot/scripts/leader_bus_capture.py burst --trials 200 --spacing 0.033 --window 0.025

Follower chain order, base first (dead tail = cable upstream of first dead motor; one dead motor = its own board):

    #  joint          send  recv
    1  shoulder_pan      1    17
    2  shoulder_lift     2    18
    3  elbow_flex        3    19
    4  wrist_flex        4    20
    5  wrist_yaw         5    21
    6  wrist_roll        6    22
    7  gripper           7    23

Leader (102HD, ttyUSB0): ids 0-6 same order, id 7 = button board.

## Lego board & subtask reference

All compass directions, corners, and brick orientations are defined in the **fixed `top` camera view** (`build on the green board`, 2026-12-25 rubric). Never use `up/down/left/right` in subtasks.

    top camera view  (8 studs N-S x 16 studs E-W green baseplate)

                        NORTH  (toward robot base, -X)
                        [ robot arm enters from here ]

           NW corner                     NE corner (glued yellow 2x2 L)
               +---------------------------------+
               | . . . . . . . . . . . . . . Y Y |  row 0 (north edge)
               | . . . . . . . . . . . . . . . Y |  row 1 (yellow L open SW)
    WEST       | . . . . . . . . . . . . . . . . |       EAST
    (left in   | . . . . . . . . . . . . . . . . |       (right in top view;
     top view; | . . . . . . . . . . . . . . . . |        robot's LEFT, +Y;
     robot's   | . . . . . . . . . . . . . . . . |        yellow-piece side)
     RIGHT,-Y) | . . . . . . . . . . . . . . . . |
               | . . . . . . . . . . . . . . . . |  row 7 (south edge)
               +---------------------------------+
           SW corner                     SE corner

                        SOUTH  (away from robot / toward front top camera, +X)

- **Glued yellow `2x2` L-corner landmark (`Y`):** Sits at the **`northeast` (`NE`)** corner of the green board (top-right in `top` view; closest to the robot base on the robot's left when standing behind the arm). Its 3 yellow studs occupy `(0 south, 0 west)`, `(0 south, 1 west)`, and `(1 south, 0 west)`, open toward `southwest`. Board offsets from `northeast corner of the green board` still count from the outer green border.
- **`wrist` camera (`wrist_roll ≈ 0°`):** Rotated **180°** relative to `top` (`north` = bottom of `wrist` toward jaws, `south` = top, `west` = right, `east` = left).
- **3D `motion` oracle keys (robot base frame, opposite `top`):** `w` (`forward`, `+X`) = **`south`**; `s` (`backward`, `-X`) = **`north`** (toward yellow-piece edge); `a` (`left`, `+Y`) = **`east`** (toward yellow-piece side); `d` (`right`, `-Y`) = **`west`**; `q`/`e` = `up`/`down`; `z`/`x`/`c` = axis neutral; `v` = all neutral.

Inward stud offsets (`<d_ns>` first, `<d_ew>` second; `0` = flush with edge, measured from `<corner>` of reference to matching `<corner>` of placed brick):

- `from southwest corner of <ref>` -> `<d> north, <d> east`  *(preferred at `wrist_roll ≈ 0°` or `+90°`)*
- `from southeast corner of <ref>` -> `<d> north, <d> west`  *(preferred at `wrist_roll ≈ 0°` or `-90°`; south corner on yellow-L side)*
- `from northwest corner of <ref>` -> `<d> south, <d> east`
- `from northeast corner of <ref>` -> `<d> south, <d> west`  *(yellow-L corner)*

Subtask templates (`<pose>` = `oriented east-west` | `oriented north-south` for `W < L`, omitted on `2x2`, `open <nw|ne|sw|se>` on `2x2 corner`; grip = `with narrow grip` | `with wide grip` for `W < L`, omitted on `2x2` / `2x2 corner`):

- **Pickup (board):** `pick <piece> on [<pos> ]<support_piece>[ with narrow|wide grip]` or `pick <piece> on <compass> of the green board[ with narrow|wide grip]`
- **Place on top of brick (Layer 2+):** `move <piece>[ <pose>] on top of [<pos> ]<support_piece>` (or `centered on ...`, `on <north|south|east|west> end of ...`, `on <nw|ne|sw|se> corner of ...`, or `on top of [<pos> ]<support_piece> at <d_ns> <north|south>, <d_ew> <east|west> from <corner> corner`) -> `release ...` -> (`adjust ...` post-release only)
- **Place touching neighbor brick (Layer 1):** `move <piece>[ <pose>] directly <north|south|east|west> of [<pos> ]<neighbor_piece>[ aligned <east|west|north|south>]` -> `release ...`
- **Place on bare green board (Layer 1, entry-visible corner):** `move <piece>[ <pose>] to <d_ns> <north|south>, <d_ew> <east|west> from <corner> corner of the green board` -> `release ... at ...`
- **Seat / finish:** `push in <piece>` (top-down press with closed jaws), `return home`.
