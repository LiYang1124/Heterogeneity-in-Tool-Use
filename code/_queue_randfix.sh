#!/bin/bash
# Retrain the six filesystem shuffled-label (nat_rand) runs with the corrected
# demonstration generator (sft_mcpfs.py traj: write-through only when a read
# exposes it).  The 2026-11-18 runs are confounded; these replace them.
#
# Labels use distinct tags (fs3bR-/fs4bR-) and a separate results file, so the
# old adapters and rows are preserved for provenance.
#
# Usage: _queue_randfix.sh [workers]   (default 3)
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
OUT=sft_mcpfs_results_randfix_e32.jsonl
STATUS=_queue_randfix.txt
TASKS=_queue_randfix_tasks.txt
CLAIM=_fsr_claimed
NEED=6000
WORKERS=${1:-3}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$STATUS"; }

mkdir -p "$CLAIM"
if [ ! -f "$TASKS" ]; then
  cat > "$TASKS" <<EOF
1 fs4bR nat_rand 0 560 $M4
2 fs4bR nat_rand 1 560 $M4
3 fs4bR nat_rand 2 560 $M4
4 fs3bR nat_rand 0 560 $M3
5 fs3bR nat_rand 1 560 $M3
6 fs3bR nat_rand 2 560 $M3
EOF
fi

free_mb() {
  nvidia-smi -i "$1" --query-gpu=memory.total,memory.used \
    --format=csv,noheader,nounits | awk -F', ' '{print $1-$2}'
}

pick_gpu() {
  local g free p
  while :; do
    while read -r free g; do
      [ "${free:-0}" -ge "$NEED" ] || continue
      if mkdir "/tmp/fs_gpu_${g}.lockdir" 2>/dev/null; then
        echo $$ > "/tmp/fs_gpu_${g}.lockdir/pid"
        GPU=$g
        return 0
      fi
      p=$(cat "/tmp/fs_gpu_${g}.lockdir/pid" 2>/dev/null)
      if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then
        rm -rf "/tmp/fs_gpu_${g}.lockdir"
      fi
    done < <(for g in 0 1 2 3; do echo "$(free_mb "$g") $g"; done | sort -rn)
    sleep 120
  done
}

release_gpu() {
  if [ -n "${GPU:-}" ]; then
    rm -rf "/tmp/fs_gpu_${GPU}.lockdir"
    GPU=""
  fi
}

have_rows() {
  [ -f "$OUT" ] && grep -q "\"arm\": \"$1\"" "$OUT"
}

run_eval() {  # run_eval LABEL MODEL GPU
  local label=$1 model=$2 gpu=$3 rc
  TD_MODEL="$model" TD_NSEEDS=32 EVAL_OUT="$OUT" CUDA_VISIBLE_DEVICES="$gpu" \
    "$PY" -I eval_fs.py 0 "$label" >> "_log_randfix_eval_${label}.log" 2>&1
  rc=$?
  return $rc
}

run_task() {  # run_task IDX TAG ARM SEED STEPS MODEL
  local idx=$1 tag=$2 arm=$3 seed=$4 steps=$5 model=$6
  local label rc tries=0 gpu
  label="${tag}-${arm}-s${seed}"
  if have_rows "$label"; then
    log "SKIP $label (rows exist)"
    return 0
  fi
  if [ -d "adapters/$label" ]; then
    log "EVAL_ONLY $label (adapter exists, no rows)"
    while [ $tries -lt 3 ]; do
      pick_gpu || return 1
      gpu=$GPU
      run_eval "$label" "$model" "$gpu"
      rc=$?
      release_gpu
      [ $rc -eq 0 ] && have_rows "$label" && { log "EVAL_DONE $label gpu$gpu"; return 0; }
      tries=$((tries+1)); log "EVAL_FAIL $label gpu$gpu rc=$rc try=$tries"
      sleep 60
    done
    return 1
  fi
  while [ $tries -lt 4 ]; do
    pick_gpu || return 1
    gpu=$GPU
    log "START $label gpu$gpu steps=$steps try=$((tries+1))"
    # sft_mcpfs.py appends the dash to a non-empty TD_TAG itself; passing
    # "$tag-" here produced labels like fs4bR--nat_rand-s0 in the first wave.
    TD_BS=1 TD_GA=2 TD_MODEL="$model" TD_TAG="$tag" TD_SUFFIX=_randfix_e32 \
      TD_NSEEDS=32 REPAIR_STEPS="$steps" TD_SEED0="$seed" \
      CUDA_VISIBLE_DEVICES="$gpu" \
      "$PY" -I sft_mcpfs.py "$arm" $((seed + 1)) 0 >> "_log_randfix_${label}.log" 2>&1
    rc=$?
    release_gpu
    if [ $rc -eq 0 ] && have_rows "$label"; then
      log "DONE $label gpu$gpu"
      return 0
    fi
    tries=$((tries+1))
    log "FAIL $label gpu$gpu rc=$rc try=$tries"
    sleep 60
  done
  return 1
}

worker() {
  local idx tag arm seed steps model
  trap 'release_gpu' EXIT INT TERM
  while :; do
    idx=""
    while read -r i t a s st m; do
      if mkdir "$CLAIM/$i" 2>/dev/null; then
        idx=$i; tag=$t; arm=$a; seed=$s; steps=$st; model=$m
        break
      fi
    done < "$TASKS"
    [ -z "$idx" ] && return 0
    run_task "$idx" "$tag" "$arm" "$seed" "$steps" "$model"
  done
}

log "QUEUE_START workers=$WORKERS need=${NEED}MB"
for w in $(seq 1 "$WORKERS"); do
  worker &
done
wait
log "QUEUE_ALL_DONE"