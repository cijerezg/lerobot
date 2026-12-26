#!/usr/bin/env bash
#
# remote_validate.sh — run a validation/probe pass for a local checkpoint on the DGX.
#
# Push code + checkpoint to the DGX, run the rl_offline probe suite there, stream the
# log back, pull the results into the mirrored local path, then delete the remote copy
# of the checkpoint. Both machines mirror the same absolute paths, so every path below
# is used verbatim on either side.
#
#   lerobot/scripts/remote_validate.sh outputs/runs/molmoact2_offline_rebot_v4/checkpoints/000400
#   lerobot/scripts/remote_validate.sh lerobot-tinypi outputs/runs/.../checkpoints/000400
#   lerobot/scripts/remote_validate.sh --sim outputs/runs/.../checkpoints/000400   # MuJoCo nail-clipper eval instead of the probes
#   lerobot/scripts/remote_validate.sh --with-sim outputs/runs/.../checkpoints/000400   # probes, then the sim eval, one pass (chase: -- --with-sim)
#   lerobot/scripts/remote_validate.sh outputs/runs/<tinyflux run>/checkpoints/001000    # a tinyflux_rl checkpoint: validate_tinyflux.py instead of the probes
#   lerobot/scripts/remote_validate.sh outputs/runs/<flowdpg critic>/checkpoints/000400  # a flowdpg critic checkpoint: validate_flowdpg_critic.py instead of the probes
#
# The remote run is launched detached (setsid + nohup), so a dropped ssh does not kill
# a two-hour probe suite — the tail reconnects, and `--attach` picks a run back up from
# a fresh shell. Note that rl_offline's per-step ticker is stdout-only and the suite
# looks frozen for long stretches by design; the log is the ground truth, not silence.
#
set -uo pipefail

die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
info() { printf '\033[36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33mwarn:\033[0m %s\n' "$*" >&2; }

# ── Defaults ────────────────────────────────────────────────────────────────────
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOST="${DGX_HOST:-dgx}"
CODE=""
CKPT=""
CONFIG=""
RUN_DIR=""
SIM=0
WITH_SIM=0
KEEP_CKPT=0
FORCE_DELETE=0
ATTACH=0
DRY=0
SSH_OPTS=(-o BatchMode=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o ConnectTimeout=15)

usage() {
  sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
  cat <<'EOF'

Positional:
  [CODE] CKPT        CKPT is the checkpoint dir (a step dir, or a pretrained_model dir).
                     CODE is the source tree to ship, default: the workspace root.

Options:
  --host HOST        ssh target (default: $DGX_HOST, else "dgx")
  --workspace DIR    workspace root, mirrored on both boxes (default: repo parent)
  --config PATH      probe config (default: <workspace>/config_rl_validate.yaml; --sim: config_rl_sim.yaml)
  --sim              run lerobot/scripts/run_sim_eval.sh (policy in the MuJoCo sim, every layout) instead of run_probes.sh;
                     results land in the same validation/step_<step>/ as sim/
  --with-sim         run_probes.sh (config_rl_validate.yaml) and then run_sim_eval.sh (config_rl_sim.yaml) in one remote
                     pass; both land in the same validation/step_<step>/
  --out DIR          run/output dir (default: <workspace>/outputs/remote_val/<slug>)
  --keep-checkpoint  do not delete the remote checkpoint copy when done
  --force-delete     delete the remote checkpoint even if it pre-existed there
  --attach           skip sync+launch; re-tail and pull an already-running run
  --dry-run          print what would happen, change nothing
  -h, --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)            HOST="$2"; shift 2 ;;
    --workspace)       WS="$2"; shift 2 ;;
    --config)          CONFIG="$2"; shift 2 ;;
    --sim)             SIM=1; shift ;;
    --with-sim)        WITH_SIM=1; shift ;;
    --out)             RUN_DIR="$2"; shift 2 ;;
    --keep-checkpoint) KEEP_CKPT=1; shift ;;
    --force-delete)    FORCE_DELETE=1; shift ;;
    --attach)          ATTACH=1; shift ;;
    --dry-run)         DRY=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    -*)                die "unknown option: $1" ;;
    *)                 if [[ -z "$CKPT" ]]; then CKPT="$1"; else CODE="$CKPT"; CKPT="$1"; fi; shift ;;
  esac
done

[[ -n "$CKPT" ]] || { usage; exit 1; }

run() { if (( DRY )); then printf '  \033[90m$ %s\033[0m\n' "$*"; else "$@"; fi; }

# ── Resolve local paths ─────────────────────────────────────────────────────────
WS="$(cd "$WS" && pwd)" || die "workspace not found"
CODE="${CODE:-$WS}"
[[ -d "$CODE" ]] || die "code tree not found: $CODE"
CODE="$(cd "$CODE" && pwd)"
if (( SIM )); then CONFIG="${CONFIG:-$WS/config_rl_sim.yaml}"; LAUNCHER=run_sim_eval.sh; else CONFIG="${CONFIG:-$WS/config_rl_validate.yaml}"; LAUNCHER=run_probes.sh; fi
(( SIM && WITH_SIM )) && die "--sim and --with-sim are exclusive"
SIM_CONFIG="${SIM_CONFIG:-$WS/config_rl_sim.yaml}"  # --with-sim: sim config; SIM_LAYOUTS = layouts (default: the registry's eval set); SIM_EVAL_ARGS = run_sim_eval.sh's extra flags
if [[ ! -f "$CKPT/critic_config.json" ]]; then
  [[ -f "$CONFIG" ]] || die "config not found: $CONFIG"
  (( WITH_SIM )) && { [[ -f "$SIM_CONFIG" ]] || die "sim config not found: $SIM_CONFIG"; }
fi

if   [[ -d "$CODE/src/lerobot" ]];         then SRC="$CODE/src/lerobot"
elif [[ -d "$CODE/lerobot/src/lerobot" ]]; then SRC="$CODE/lerobot/src/lerobot"
else die "no src/lerobot under $CODE"; fi

if   [[ -x "$CODE/.venv/bin/python" ]]; then VENV="$CODE/.venv"
elif [[ -x "$WS/.venv/bin/python" ]];   then VENV="$WS/.venv"
else die "no .venv found under $CODE or $WS"; fi

[[ -d "$CKPT" ]] || die "checkpoint not found: $CKPT"
CKPT="$(cd "$CKPT" && pwd)"
if [[ -d "$CKPT/pretrained_model" ]]; then MODEL="$CKPT/pretrained_model"; else MODEL="$CKPT"; fi
FLOWDPG_CRITIC=0
TINYFLUX=0
if [[ -f "$MODEL/critic_config.json" ]]; then
  FLOWDPG_CRITIC=1
  (( SIM )) && die "--sim is not for a flowdpg critic checkpoint (pass --with-sim for optional MuJoCo chunk MP4s)"
  CONFIG="$MODEL/critic_config.json"
  LAUNCHER="lerobot.scripts.validate_flowdpg_critic"
else
  [[ -f "$MODEL/config.json" ]] || die "no config.json or critic_config.json in $MODEL — is that a checkpoint?"
  # A tinyflux_rl checkpoint (the type in its config.json) runs scripts/sim_builders/small_objects/validate_tinyflux.py: no probe
  # config, no buffer cache. TINYFLUX_VAL_ARGS = the script's extra flags (--scenes 2 --frames 64 ...).
  [[ "$("$VENV/bin/python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["type"])' "$MODEL/config.json")" == tinyflux_rl ]] && TINYFLUX=1
  (( TINYFLUX && (SIM || WITH_SIM) )) && die "--sim / --with-sim are not for a tinyflux_rl checkpoint"
  if (( TINYFLUX )); then CONFIG="$MODEL/train_config.json"; LAUNCHER=sim_builders/small_objects/validate_tinyflux.py; fi
fi
SMALL="$WS/lerobot/scripts/sim_builders"
SIM_RL="$WS/outputs/sim_rl"

# Slug: <run>-<step> for .../<run>/checkpoints/<step>[/pretrained_model], else basename.
step_dir="$MODEL"; [[ "$(basename "$MODEL")" == "pretrained_model" ]] && step_dir="$(dirname "$MODEL")"
RUN_NAME=""; STEP_N=""; RUN_ROOT=""
if [[ "$(basename "$(dirname "$step_dir")")" == "checkpoints" ]]; then
  RUN_ROOT="$(dirname "$(dirname "$step_dir")")"
  RUN_NAME="$(basename "$RUN_ROOT")"
  STEP_N="$(basename "$step_dir")"
  SLUG="$RUN_NAME-$STEP_N"
else
  SLUG="$(basename "$step_dir")"
fi
RUN_DIR="${RUN_DIR:-$WS/outputs/remote_val/$SLUG}"

# Where the pulled artifacts land. The remote still works in its own RUN_DIR — that
# directory holds the shipped checkpoint, so pulling it wholesale over the training run
# would re-download 11G on top of live checkpoints. Only the probe output moves, and it
# lands where a local run would have written it: <run>/validation/step_<step>. Probes
# always run at step 0 here (offline_steps=0 + val_on_start), so the remote's
# step_00000000 is renamed to the checkpoint's own step on the way in.
if [[ -n "$RUN_NAME" && "$STEP_N" =~ ^[0-9]+$ ]]; then
  RESULT_DIR="$RUN_ROOT/validation/$(printf 'step_%08d' "$((10#$STEP_N))")"
else
  RESULT_DIR="$RUN_DIR/validation"
fi
STATE="$RUN_DIR/.remote_val"
RLOG="$RUN_DIR/remote_val.log"          # remote log path (same string locally)
LLOG="$RUN_DIR/remote_val.log"          # local mirror we append to while tailing
PROBE_RUN="$RUN_DIR/probes-$(date +%Y%m%d-%H%M%S)"   # fresh per launch: run_probes.sh refuses a reused dir
REMOTE_CONFIG="$RUN_DIR/probe_config.yaml"
REMOTE_SIM_CONFIG="$RUN_DIR/sim_config.yaml"

info "host       $HOST"
info "workspace  $WS"
info "code       $SRC  (venv: $VENV)"
info "checkpoint $MODEL"
info "config     $CONFIG"
info "launcher   $LAUNCHER$( (( WITH_SIM && FLOWDPG_CRITIC )) && echo " (--with-sim)" )$( (( WITH_SIM && ! FLOWDPG_CRITIC )) && echo " + run_sim_eval.sh ($SIM_CONFIG)")"
info "run dir    $RUN_DIR"
info "results    $RESULT_DIR"

sshx() { ssh "${SSH_OPTS[@]}" "$HOST" "$@"; }

if (( ATTACH )); then
  [[ -f "$STATE/pid" ]] || die "no local state at $STATE — nothing to attach to"
  REMOTE_PID="$(cat "$STATE/pid")"
  PREEXISTED="$(cat "$STATE/preexisted" 2>/dev/null || echo 1)"
  PROBE_RUN="$(cat "$STATE/probe_run" 2>/dev/null || echo "$RUN_DIR")"
else
  # ── Preflight ─────────────────────────────────────────────────────────────────
  info "preflight"
  (( DRY )) || sshx true \
    || die "cannot ssh to '$HOST' — add a 'Host $HOST' block to ~/.ssh/config, or pass --host"

  # --sim: the runtime reads no dataset root and no buffer cache, only the model's own files.
  asset_keys='root|val_dataset_path|buffer_cache_dir|base_path|discrete_action_tokenizer|action_encoding_stats_path|embodiment_stats_path|video_vae_id|text_encoder_id'
  (( SIM )) && asset_keys='base_path|discrete_action_tokenizer|action_encoding_stats_path|embodiment_stats_path|video_vae_id|text_encoder_id'
  mapfile -t ASSETS < <(
    grep -hoE "(^|[[:space:]])($asset_keys):[[:space:]]*[^[:space:]#]+" "$CONFIG" \
      | sed -E 's/.*:[[:space:]]*//; s/^"//; s/"$//' | grep -v '^null$' | sort -u
  )
  # flowdpg critic: held-out val_dataset_path + text_encoder_id (+ video_vae_id if val VAE snapshot cache isn't pre-warmed).
  if (( FLOWDPG_CRITIC )); then
    mapfile -t ASSETS < <("$VENV/bin/python" -c 'import json, sys
cfg = json.load(open(sys.argv[1]))
keys = ("val_dataset_path", "text_encoder_id", "video_vae_id")
vals = [cfg.get(k) for k in keys if cfg.get(k)]
if not cfg.get("val_dataset_path") and cfg.get("sources"):
    vals.append(cfg["sources"][0]["root"])
print("\n".join(vals))' "$MODEL/critic_config.json")
  fi
  # tinyflux_rl: the dataset roots of the run, the held-out root of validate_tinyflux.py (HELD_OUT), the VAE and the word table.
  if (( TINYFLUX )); then
    mapfile -t ASSETS < <("$VENV/bin/python" -c 'import json, sys
policy, train = (json.load(open(sys.argv[1] + "/" + name)) for name in ("config.json", "train_config.json"))
print("\n".join([policy["video_vae_id"], policy["molmo_dir"], *(source["root"] for source in train["dataset"]["sources"])]))' "$MODEL"
      echo outputs/data/rebot_val_2026-11-27-small-objects-v1-annotated-v1)
  fi
  # diverse.enabled: false: the corpus root is not read (2026-11-15: it is on neither machine).
  if grep -A1 '^diverse:' "$CONFIG" | grep -qE '^[[:space:]]+enabled:[[:space:]]*false'; then
    diverse_root="$(sed -n '/^diverse:/,/^[^[:space:]#]/{s/^[[:space:]]+root:[[:space:]]*([^[:space:]#]+).*/\1/p}' -E "$CONFIG" | head -1)"
    mapfile -t ASSETS < <(printf '%s\n' "${ASSETS[@]}" | grep -vxF "$diverse_root")
  fi
  # A dataset root with a depth/ folder here needs it there too (2026-12-01: the roots were on
  # the DGX without depth/, so every probe failed after the checkpoint upload).
  for p in "${ASSETS[@]}"; do [[ -d "$WS/$p/depth" ]] && ASSETS+=("$p/depth"); done
  missing=""
  (( DRY )) || missing="$(sshx "cd '$WS' 2>/dev/null || { echo '__NOWS__'; exit 0; }
                   [ -x '$VENV/bin/python' ] || echo 'venv: $VENV'
                   for p in ${ASSETS[*]@Q}; do [ -e \"\$p\" ] || echo \"asset: \$p\"; done")"
  [[ "$missing" == *__NOWS__* ]] && die "workspace $WS does not exist on $HOST"
  if [[ -n "$missing" ]]; then
    printf '%s\n' "$missing" >&2
    die "missing on $HOST (static assets are synced separately, not by this script)"
  fi
  if (( DRY )); then info "  would check ${#ASSETS[@]} static assets + venv on $HOST"
  else info "  ${#ASSETS[@]} static assets + venv present on $HOST"; fi

  PREEXISTED=0
  if (( ! DRY )) && sshx "[ -d '$MODEL' ]"; then PREEXISTED=1; fi
  (( PREEXISTED )) && warn "checkpoint already exists on $HOST — it will NOT be deleted (use --force-delete to override)"

  # ── Sync code + config ────────────────────────────────────────────────────────
  info "sync code"
  run rsync -a --delete --exclude='__pycache__/' --exclude='*.pyc' --exclude='.venv/' \
      -e "ssh ${SSH_OPTS[*]}" \
      "$SRC/" "$HOST:$SRC/" || die "code rsync failed"
  run sshx "mkdir -p '$RUN_DIR' '$WS/lerobot/scripts/probes'" || die "cannot prepare probe config directory"
  run rsync -a -e "ssh ${SSH_OPTS[*]}" "$CONFIG" "$HOST:$REMOTE_CONFIG" || die "config rsync failed"
  (( ! WITH_SIM || FLOWDPG_CRITIC )) || run rsync -a -e "ssh ${SSH_OPTS[*]}" "$SIM_CONFIG" "$HOST:$REMOTE_SIM_CONFIG" || die "sim config rsync failed"
  run rsync -a -e "ssh ${SSH_OPTS[*]}" "$WS/lerobot/scripts/run_probes.sh" "$WS/lerobot/scripts/run_sim_eval.sh" "$HOST:$WS/lerobot/scripts/" || die "probe launcher rsync failed"
  run rsync -a -e "ssh ${SSH_OPTS[*]}" "$WS/lerobot/scripts/probes/" "$HOST:$WS/lerobot/scripts/probes/" || die "probe helpers rsync failed"
  if [[ -d "$WS/lerobot/adhocs/flux3_smoke" ]]; then
    run sshx "mkdir -p '$WS/lerobot/adhocs/flux3_smoke'" && run rsync -a --exclude='__pycache__/' -e "ssh ${SSH_OPTS[*]}" "$WS/lerobot/adhocs/flux3_smoke/" "$HOST:$WS/lerobot/adhocs/flux3_smoke/" || die "flux3_smoke rsync failed"
  fi
  # Tip target rows (utils/tip_target.py, policy.tip_target): read by root name from the repo, not from the dataset root.
  if [[ -d "$WS/lerobot/annotation_data/tip_offset" ]]; then
    run sshx "mkdir -p '$WS/lerobot/annotation_data'" && run rsync -a -e "ssh ${SSH_OPTS[*]}" "$WS/lerobot/annotation_data/tip_offset" "$HOST:$WS/lerobot/annotation_data/" || die "tip target rsync failed"
  fi

  # tinyflux_rl: the sim scripts (verify_tube_peg.py is imported by the small objects ones), the round 0 scenes of the rollouts
  # and the reward columns of the real roots. The dataset roots are static assets (preflight above).
  if (( TINYFLUX )); then
    run sshx "mkdir -p '$SMALL/small_objects' '$SMALL/tube_peg' '$SIM_RL/round0/rebot_b601_sim/scenes' '$SIM_RL/real_rewards'" || die "cannot prepare the sim folders"
    run rsync -a --exclude='__pycache__/' --exclude='renders/' -e "ssh ${SSH_OPTS[*]}" "$SMALL/small_objects/" "$HOST:$SMALL/small_objects/" || die "small objects scripts rsync failed"
    run rsync -a --exclude='__pycache__/' --exclude='renders/' -e "ssh ${SSH_OPTS[*]}" "$SMALL/tube_peg/" "$HOST:$SMALL/tube_peg/" || die "tube peg scripts rsync failed"
    run rsync -a -e "ssh ${SSH_OPTS[*]}" "$SIM_RL/round0/rebot_b601_sim/scenes/" "$HOST:$SIM_RL/round0/rebot_b601_sim/scenes/" || die "scenes rsync failed"
    run rsync -a -e "ssh ${SSH_OPTS[*]}" "$SIM_RL/round0/rebot_b601_follower" "$HOST:$SIM_RL/round0/" || die "follower link rsync failed"
    run rsync -a --include='*.parquet' --exclude='*' -e "ssh ${SSH_OPTS[*]}" "$SIM_RL/real_rewards/" "$HOST:$SIM_RL/real_rewards/" || die "real rewards rsync failed"
  fi

  # ── Sync checkpoint ───────────────────────────────────────────────────────────
  info "sync checkpoint ($(du -sh "$MODEL" | cut -f1))"
  # rsync creates only the last component of the destination path, so a checkpoint from
  # a run directory the DGX has never seen fails at mkdir before a byte moves.
  run sshx "mkdir -p '$MODEL'" || die "cannot create $MODEL on $HOST"
  run rsync -a --partial --inplace --info=progress2 -e "ssh ${SSH_OPTS[*]}" \
      "$MODEL/" "$HOST:$MODEL/" || die "checkpoint rsync failed"

  # ── Launch detached ───────────────────────────────────────────────────────────
  (( DRY )) || mkdir -p "$STATE"
  (( DRY )) || printf '%s\n' "$PROBE_RUN" > "$STATE/probe_run"
  launcher="${TMPDIR:-/tmp}/remote_validate.run.$$.sh"
  trap 'rm -f "$launcher"' EXIT
  cat > "$launcher" <<EOF
#!/usr/bin/env bash
set -o pipefail
export PYTHONUNBUFFERED=1
export PYTHONPATH='$WS/lerobot/src'
# setsid+nohup gives a non-interactive, non-login shell, which never sources the
# profile that puts uv on PATH.
export PATH="\$HOME/.local/bin:\$PATH"
# run_sim_eval.sh: layouts run at once on the DGX (SIM_PARALLEL on the local side, 2026-10-28; use 3: 2026-11-11 a process took ~30 GB and 5 lost layouts to out-of-memory).
# 2026-11-12: the layouts share one policy server (SIM_SERVER=1), about 2.4 GB per layout; 3 already keeps the server
# busy, more gives nothing. SIM_VIDEOS / SIM_SERVER: see run_sim_eval.sh.
export PARALLEL='${SIM_PARALLEL:-3}'
export SIM_VIDEOS='${SIM_VIDEOS:-p1}'
export SIM_SERVER='${SIM_SERVER:-1}'
export LAYOUTS='${SIM_LAYOUTS:-}'
export SIM_EVAL_ARGS='${SIM_EVAL_ARGS:-}'
cd '$WS' || exit 97
echo \$\$ > '$STATE/pid'
if (( $FLOWDPG_CRITIC )); then
  MUJOCO_GL=egl PYTHONSAFEPATH=1 '$VENV/bin/python' -m $LAUNCHER '$MODEL' --out '$PROBE_RUN/validation/step_00000000' $( (( $WITH_SIM )) && echo '--with-sim' ) ${CRITIC_VAL_ARGS:-}
elif (( $TINYFLUX )); then
  MUJOCO_GL=egl PYTHONSAFEPATH=1 '$VENV/bin/python' lerobot/scripts/$LAUNCHER '$MODEL' --out '$PROBE_RUN/validation/step_00000000' ${TINYFLUX_VAL_ARGS:-}
else
  bash lerobot/scripts/$LAUNCHER '$MODEL' '$PROBE_RUN' '$REMOTE_CONFIG'
fi
rc=\$?
if (( $WITH_SIM && ! $FLOWDPG_CRITIC )); then
  # Same run dir: run_sim_eval.sh adds validation/step_00000000/sim next to the probes.
  bash lerobot/scripts/run_sim_eval.sh '$MODEL' '$PROBE_RUN' '$REMOTE_SIM_CONFIG' || rc=1
fi
echo \$rc > '$STATE/exit_code'
EOF
  chmod +x "$launcher"

  if (( DRY )); then
    info "would launch on $HOST:"; sed 's/^/  /' "$launcher"; exit 0
  fi

  sshx "mkdir -p '$STATE' && rm -f '$STATE/exit_code' && : > '$RLOG'" || die "cannot prepare $RUN_DIR on $HOST"
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$launcher" "$HOST:$launcher" || die "launcher rsync failed"
  # This ssh occasionally never returns although the job is up (2026-09-03, 2026-09-11); the
  # pid poll below is the real launch check, so a timed-out ssh (rc 124) is not a failure.
  timeout 60 ssh "${SSH_OPTS[@]}" "$HOST" \
    "rm -f '$STATE/pid'; cd '$WS' && setsid nohup bash '$launcher' >> '$RLOG' 2>&1 < /dev/null & disown"
  rc=$?; (( rc == 0 || rc == 124 )) || die "failed to launch on $HOST (rc=$rc)"
  REMOTE_PID=""
  for _ in $(seq 30); do
    REMOTE_PID="$(sshx "cat '$STATE/pid' 2>/dev/null" || true)"
    [[ "$REMOTE_PID" =~ ^[0-9]+$ ]] && break
    REMOTE_PID=""; sleep 1
  done
  [[ -n "$REMOTE_PID" ]] || { sshx "tail -n 40 '$RLOG'" >&2; die "run did not start on $HOST (no pid after 30s)"; }
  echo "$REMOTE_PID"  > "$STATE/pid"
  echo "$PREEXISTED"  > "$STATE/preexisted"
  info "launched, remote pid $REMOTE_PID"
fi

# ── Stream the log, surviving dropped connections ───────────────────────────────
trap 'echo; warn "detached — the run continues on $HOST."; warn "reattach: $0 --host $HOST --out $RUN_DIR --attach $CKPT"; exit 130' INT

mkdir -p "$RUN_DIR"; : >> "$LLOG"
info "streaming $RLOG  (Ctrl-C detaches, does not kill the run)"
while :; do
  sshx "[ -f '$STATE/exit_code' ]" && break
  from=$(( $(wc -l < "$LLOG") + 1 ))
  sshx "tail -n +$from --follow=name --retry --pid=$REMOTE_PID -- '$RLOG'" 2>/dev/null | tee -a "$LLOG"
  sshx "kill -0 $REMOTE_PID 2>/dev/null" || { sleep 3; sshx "[ -f '$STATE/exit_code' ]" && break; }
  if sshx "test ! -f '$STATE/exit_code' && ! kill -0 $REMOTE_PID 2>/dev/null"; then
    warn "remote worker exited without a receipt (possibly OOM); recording failure"
    break
  fi
  sleep 2
done
from=$(( $(wc -l < "$LLOG") + 1 ))
sshx "tail -n +$from -- '$RLOG'" 2>/dev/null | tee -a "$LLOG"
trap - INT

EXIT="$(sshx "cat '$STATE/exit_code' 2>/dev/null" || echo 1)"
[[ "$EXIT" =~ ^[0-9]+$ ]] || EXIT=1
info "remote run exited $EXIT"

# ── Pull results back ───────────────────────────────────────────────────────────
# The remote writes one step dir (step_00000000); take whichever it produced so this
# does not silently pull nothing if that ever changes.
remote_step="$(sshx "ls -d '$PROBE_RUN'/validation/step_* 2>/dev/null | head -1" || true)"
if (( EXIT != 0 )); then
  RESULT_DIR="$RUN_DIR/failed-$(basename "$PROBE_RUN")"
fi
if [[ -n "$remote_step" ]]; then
  info "pull results -> $RESULT_DIR"
  mkdir -p "$RESULT_DIR"
  rsync -a --info=stats1 -e "ssh ${SSH_OPTS[*]}" \
      "$HOST:$remote_step/" "$RESULT_DIR/" || die "results rsync failed — remote data left in place"
  cp -f "$LLOG" "$RESULT_DIR/remote_val.log" 2>/dev/null || true
else
  warn "no validation output on $HOST under $RUN_DIR — nothing to pull"
fi

# ── Delete the remote checkpoint copy ───────────────────────────────────────────
if (( EXIT != 0 )); then
  warn "run failed — leaving the remote checkpoint in place for a retry"
elif (( KEEP_CKPT )); then
  info "keeping remote checkpoint (--keep-checkpoint)"
elif (( PREEXISTED )) && (( ! FORCE_DELETE )); then
  warn "remote checkpoint pre-existed this run — not deleting it"
else
  case "$MODEL" in
    "$WS"/outputs/*/*) info "delete remote checkpoint $MODEL"
        sshx "rm -rf -- '$MODEL' && rmdir -p --ignore-fail-on-non-empty \"\$(dirname '$MODEL')\" 2>/dev/null; true" \
          || warn "remote delete failed" ;;
    *) warn "refusing to delete '$MODEL' — not under $WS/outputs/" ;;
  esac
fi

echo
if (( EXIT == 0 )); then
  info "done. results: $RESULT_DIR/"
  view_root="$RESULT_DIR"; [[ -n "$RUN_NAME" ]] && view_root="$RUN_ROOT"
  if (( (SIM || WITH_SIM) && ! FLOWDPG_CRITIC )); then info "sim: $RESULT_DIR/sim/summary.md; videos: $RESULT_DIR/sim/<layout>/videos/ep<N>_{top,wrist,wrist_depth}.mp4 (compare_probes shows them side by side: uv run python -m lerobot.scripts.compare_probes '$view_root' ...)"; fi
  if (( FLOWDPG_CRITIC )); then info "critic validation: $RESULT_DIR/flowdpg_critic/summary.json; view: uv run python -m lerobot.scripts.view_probes '$view_root'"
  elif (( TINYFLUX )); then info "numbers: $RESULT_DIR/summary.json; clips: $RESULT_DIR/clips/"
  elif (( ! SIM )); then info "view: uv run python -m lerobot.scripts.view_probes '$view_root'"; fi
else
  info "log: $LLOG"
fi
exit "$EXIT"
