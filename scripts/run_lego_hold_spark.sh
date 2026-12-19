#!/usr/bin/env bash
# Sync code, config, and all target checkpoints to the Spark (dgx) upfront, then launch a
# single detached overnight loop directly on the Spark so this local machine can be turned off.
#
#   lerobot/scripts/run_lego_hold_spark.sh [STEP ...]
#
# Defaults to steps: 000600 001200 001600 002000 of outputs/runs/rebot-flux3-lego-20261213.
# Results on Spark: outputs/eval/lego_hold/step_<step>/validation/step_00000000/sim/
# Pull results back later:
#   rsync -av dgx:/home/user/Documents/Research/RL/LeRobot/outputs/eval/lego_hold/ outputs/eval/lego_hold/
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$WS"

HOST="${DGX_HOST:-dgx}"
RUN_REL="${RUN_REL:-outputs/runs/rebot-flux3-lego-20261213}"
SSH_OPTS=(-o BatchMode=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o ConnectTimeout=15)

if [[ $# -gt 0 ]]; then
  STEPS=("$@")
else
  STEPS=(000600 001200 001600 002000)
fi

echo "==> Syncing code, scenes, probes, and config to $HOST..."
ssh "${SSH_OPTS[@]}" "$HOST" "mkdir -p '$WS/lerobot/src/lerobot' '$WS/lerobot/scripts/probes' '$WS/outputs/eval/lego_hold' '$WS/$RUN_REL/checkpoints'"
rsync -a --delete --exclude='__pycache__/' --exclude='*.pyc' --exclude='.venv/' \
  -e "ssh ${SSH_OPTS[*]}" \
  "$WS/lerobot/src/lerobot/" "$HOST:$WS/lerobot/src/lerobot/"
rsync -a -e "ssh ${SSH_OPTS[*]}" \
  "$WS/config_rl_sim_lego_hold.yaml" "$HOST:$WS/config_rl_sim_lego_hold.yaml"
rsync -a -e "ssh ${SSH_OPTS[*]}" \
  "$WS/lerobot/scripts/run_sim_eval.sh" "$HOST:$WS/lerobot/scripts/run_sim_eval.sh"
rsync -a --exclude='__pycache__/' -e "ssh ${SSH_OPTS[*]}" \
  "$WS/lerobot/scripts/probes/" "$HOST:$WS/lerobot/scripts/probes/"

for step in "${STEPS[@]}"; do
  src="$WS/$RUN_REL/checkpoints/$step/pretrained_model"
  [[ -d "$src" ]] || { echo "Missing checkpoint: $src" >&2; exit 1; }
  echo "==> Syncing checkpoint $step ($(du -sh "$src" | cut -f1)) to $HOST..."
  ssh "${SSH_OPTS[@]}" "$HOST" "mkdir -p '$src'"
  rsync -a --partial --inplace -e "ssh ${SSH_OPTS[*]}" \
    "$src/" "$HOST:$src/"
done

REMOTE_SCRIPT="$WS/outputs/eval/lego_hold/run_on_spark.sh"
REMOTE_LOG="$WS/outputs/eval/lego_hold/spark_overnight.log"

echo "==> Writing remote runner $REMOTE_SCRIPT on $HOST..."
ssh "${SSH_OPTS[@]}" "$HOST" "cat > '$REMOTE_SCRIPT'" <<EOF
#!/usr/bin/env bash
set -uo pipefail
cd "$WS"
STEPS=(${STEPS[*]})
failed=0
echo "=== lego_hold Spark overnight batch started: \$(date '+%F %T') ==="
echo "=== Steps: \${STEPS[*]} ==="
for step in "\${STEPS[@]}"; do
  ckpt="$WS/$RUN_REL/checkpoints/\${step}/pretrained_model"
  out_dir="$WS/outputs/eval/lego_hold/step_\${step}"
  echo "================================================================"
  echo "=== [step \${step}] START \$(date '+%F %T') -> \${out_dir} ==="
  echo "================================================================"
  if [[ -d "\${out_dir}/validation/step_00000000/sim" ]]; then
    RESUME=1 lerobot/scripts/run_sim_eval.sh "\$ckpt" "\$out_dir" "$WS/config_rl_sim_lego_hold.yaml"
  else
    lerobot/scripts/run_sim_eval.sh "\$ckpt" "\$out_dir" "$WS/config_rl_sim_lego_hold.yaml"
  fi
  rc=\$?
  echo "=== [step \${step}] DONE rc=\${rc} \$(date '+%F %T') ==="
  if [[ \$rc -eq 0 ]]; then
    rm -rf "$WS/$RUN_REL/checkpoints/\${step}"
    echo "=== [step \${step}] cleaned up remote checkpoint copy ==="
  else
    failed=1
  fi
done
echo "=== lego_hold Spark overnight batch finished (failed=\${failed}): \$(date '+%F %T') ==="
exit \$failed
EOF
ssh "${SSH_OPTS[@]}" "$HOST" "chmod +x '$REMOTE_SCRIPT'"

echo "==> Launching detached batch on $HOST (log: $REMOTE_LOG)..."
ssh "${SSH_OPTS[@]}" "$HOST" "setsid nohup '$REMOTE_SCRIPT' < /dev/null > '$REMOTE_LOG' 2>&1 & echo \$!"
echo "==> Done! Safe to turn off this machine once Spark startup is verified."
