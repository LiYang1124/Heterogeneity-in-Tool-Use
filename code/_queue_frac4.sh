#!/bin/bash
# Fractional-pairing control for the filesystem family.
#
# nat_frac250 / nat_frac375 use the same worlds and trajectories as the
# paired nat_sil arm, but flip a fraction (0.25 / 0.375) of the read
# decisions.  This makes the document a noisy but learnable predictor of the
# read decision and raises the training-loss floor, so we can test whether a
# model at a shuffled-comparable loss still learns the conditional profile.
# The shuffled arm (nat_rand) is the frac=0.5 endpoint; the main arm is 0.
#
# Adapter checkpoints are saved every 20 steps up to 200 and then sparsely,
# so a checkpoint can be evaluated at exactly the shuffled arm's terminal
# loss (matched-loss comparison).
#
# Usage: _queue_frac.sh [workers]   (default 2)
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
OUT=sft_mcpfs_results_frac4_e32.jsonl
STATUS=_queue_frac4.txt
TASKS=_queue_frac4_tasks.txt
CLAIM=_fr4_claimed
NEED=13000
WORKERS=${1:-2}
CKPT_STEPS=20,40,60,80,100,120,140,160,180,200,240,300,400,560
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$STATUS"; }

mkdir -p "$CLAIM"
if [ ! -f "$TASKS" ]; then
  cat > "$TASKS" <<EOF
1 fs3bR nat_frac250nb 0 560 $M3
2 fs3bR nat_frac250nb 1 560 $M3
3 fs3bR nat_frac250nb 2 560 $M3
4 fs3bR nat_frac250nd 0 560 $M3
5 fs3bR nat_frac250nd 1 560 $M3
6 fs3bR nat_frac250nd 2 560 $M3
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
    "$PY" -I eval_fs.py 0 "$label" >> "_log_frac_eval_${label}.log" 2>&1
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
    TD_BS=1 TD_GA=2 TD_MODEL="$model" TD_TAG="$tag" TD_SUFFIX=_frac4_e32 \
      TD_NSEEDS=32 REPAIR_STEPS="$steps" TD_SEED0="$seed" \
      TD_CKPT_STEPS="$CKPT_STEPS" TD_CKPT_DIR="adapters/${label}__steps" \
      CUDA_VISIBLE_DEVICES="$gpu" \
      "$PY" -I sft_mcpfs.py "$arm" $((seed + 1)) 0 >> "_log_frac_${label}.log" 2>&1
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