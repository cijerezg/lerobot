#!/usr/bin/env bash
# Run the configured full validation suite locally or on Spark, with no training.
set -euo pipefail
probe_workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$probe_workspace"
probe_checkpoint="${1:?Usage: run_probes.sh CHECKPOINT_PRETRAINED_MODEL [FRESH_OUTPUT_DIRECTORY] [CONFIG]}"
probe_config="${3:-config_rl_validate.yaml}"
[[ -f "$probe_checkpoint/config.json" ]] || { echo "Missing checkpoint config: $probe_checkpoint" >&2; exit 1; }
probe_step=0
if [[ -n "${2:-}" ]]; then
  probe_run_dir="$2"
  [[ ! -e "$probe_run_dir" ]] || { echo "Use a fresh output directory: $probe_run_dir" >&2; exit 1; }
else
  # With no output override, write beside the checkpoint's training run.
  probe_step_dir="$(dirname "$probe_checkpoint")"
  probe_step_name="$(basename "$probe_step_dir")"
  [[ "$(basename "$(dirname "$probe_step_dir")")" == checkpoints && "$probe_step_name" =~ ^[0-9]+$ ]] || {
    echo "Expected RUN/checkpoints/STEP/pretrained_model" >&2; exit 1;
  }
  probe_run_dir="$(dirname "$(dirname "$probe_step_dir")")"
  probe_step="$((10#$probe_step_name))"
fi
printf -v probe_validation_dir '%s/validation/step_%08d' "$probe_run_dir" "$probe_step"
[[ ! -e "$probe_validation_dir" ]] || { echo "Validation output already exists: $probe_validation_dir" >&2; exit 1; }
[[ -f "$probe_config" ]] || { echo "Missing probe config: $probe_config" >&2; exit 1; }
echo "Probe config: $probe_config"
export PYTHONPATH="lerobot/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python lerobot/scripts/probes/preflight.py --config "$probe_config"
# A fatal signal prints every thread's stack to the log; a pass that stalls (Spark, 2026-09-25:
# 100 % CPU, no I/O, no GPU load, no ptrace access) dumps them on `kill -USR1 <python pid>`.
# No periodic dump_traceback_later: its watchdog thread walks the other threads' frames without
# the GIL and segfaulted the 2026-09-28 pass mid-dump. 6 h caps what a stall costs (suite ~3-4 h).
timeout 21600 .venv/bin/python -c 'import faulthandler, runpy, signal, sys
faulthandler.enable()
faulthandler.register(signal.SIGUSR1)
sys.argv = ["rl_offline"] + sys.argv[1:]
runpy.run_module("lerobot.scripts.rl_offline", run_name="__main__")' \
  --config_path="$probe_config" \
  --policy.pretrained_path="$probe_checkpoint" \
  --policy.offline_steps=0 \
  --val_on_start=true \
  --val_step_on_start="$probe_step" \
  --val_freq=0 \
  --save_checkpoint=false \
  --aim.enable=false \
  --offline_output_dir="$probe_run_dir"
# The shared runner catches per-probe exceptions; require every enabled report.
.venv/bin/python lerobot/scripts/probes/check_reports.py \
  "$probe_config" "$probe_validation_dir"
# Legacy fallback: when enable_future_video is not already run as a registered probe inside rl_offline,
# render outcome future-video clips from val_dataset_path via video_checkpoint.py (auto-sampled frames).
if [[ ! -d "$probe_validation_dir/future_video" && "$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1])).get("type", ""))' "$probe_checkpoint/config.json")" == "flux3_rl" ]]; then
  val_root="$(.venv/bin/python -c 'import yaml, sys; print(yaml.safe_load(open(sys.argv[1])).get("val_dataset_path") or "")' "$probe_config")"
  if [[ -n "$val_root" && -d "$val_root" && -f lerobot/adhocs/flux3_smoke/video_checkpoint.py ]]; then
    echo "Rendering flux3 future_video clips from $val_root -> $probe_validation_dir/future_video"
    .venv/bin/python lerobot/adhocs/flux3_smoke/video_checkpoint.py \
      --checkpoint "$probe_checkpoint" --data "$val_root" --out "$probe_validation_dir/future_video" \
      --seeds 0 1 2 --n-frames 12 || echo "warn: future_video pass failed" >&2
  fi
fi
