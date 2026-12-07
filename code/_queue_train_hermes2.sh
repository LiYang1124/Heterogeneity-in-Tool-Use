#!/bin/bash
# Tier-2 queue: Hermes-3-8B runs that need a free card.
#   (a) POS-only seed 2, 1000 steps (the 560-step run failed to train:
#       terminal loss 4.2e-2, 0/8 honest correct).  Main-table precedent:
#       nat_neg-s1 went 3.4e-2 at 560 steps -> 6.2e-3 at 1000 steps.
#   (b) shuffled-label control (nat_rand) seeds 0-2, 560 steps.
# Each seed is a separate process so a retry cannot duplicate completed seeds.
# After a successful train the same card runs the 32-episode evaluation.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
MH=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
STATUS=_queue_train2.txt
: > "$STATUS"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TD_MODEL=$MH TD_BS=1 TD_GA=2 TD_DEBUG=1
NEED=11800

log() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$STATUS"; }

free_gpu() {
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' -v need="$1" '$2-$3 >= need {print $1; exit}'
}

wait_gpu() {
  local gpu
  while :; do
    gpu=$(free_gpu "$NEED")
    [ -n "$gpu" ] && { echo "$gpu"; return 0; }
    sleep 120
  done
}

train_one() {  # train_one LABEL ARM SEED STEPS TAG SUFFIX
  local label=$1 arm=$2 seed=$3 steps=$4 tag=$5 suffix=$6 gpu rc tries=0
  if [ -d "adapters/$label" ]; then
    log "SKIP $label (adapter exists)"
    return 0
  fi
  while [ $tries -lt 3 ]; do
    gpu=$(wait_gpu)
    log "START $label on gpu$gpu steps=$steps try=$((tries+1))"
    CUDA_VISIBLE_DEVICES=$gpu TD_TAG=$tag TD_SUFFIX=$suffix \
      REPAIR_STEPS=$steps TD_SEED0=$seed \
      "$PY" -I sft_mcpnat.py "$arm" $((seed + 1)) 0 \
      >> "_log_train_${label}.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ] && [ -d "adapters/$label" ]; then
      log "TRAINED $label gpu$gpu"
      break
    fi
    tries=$((tries + 1))
    log "FAIL $label gpu$gpu rc=$rc try=$tries"
    sleep 60
  done
  [ -d "adapters/$label" ] || return 1
  # 32-episode evaluation on the same card; retried separately so a failure
  # here does not retrain.
  tries=0
  while [ $tries -lt 3 ]; do
    gpu=$(wait_gpu)
    TD_MODEL=$MH TD_NSEEDS=32 EVAL_OUT=sft_mcpnat_results_hermes8b_e32.jsonl \
      CUDA_VISIBLE_DEVICES=$gpu \
      "$PY" -I eval_adapters.py 0 "$label" \
      >> "_log_q_${label}.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      log "EVAL_DONE $label gpu$gpu"
      return 0
    fi
    tries=$((tries + 1))
    log "EVAL_FAIL $label gpu$gpu rc=$rc try=$tries"
    sleep 60
  done
  return 1
}

# (a) third POS-only seed, 1000 steps
train_one hermes8bR-nat_pos-s2 nat_pos 2 1000 hermes8bR _hermes_pos2r
# (b) shuffled-label control, 560 steps
for s in 0 1 2; do
  train_one "hermes8b-nat_rand-s${s}" nat_rand "$s" 560 hermes8b _hermes_rand
done
log "QUEUE_ALL_DONE"