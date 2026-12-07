#!/bin/bash
# Evaluate pending adapters on whichever GPU has enough free memory.
# The shared box is often fully occupied by other users; this queues each
# evaluation until a card can hold it, without evicting anyone.
# Groups: 4B extra checkpoints (1120-step shuffled + retrained finals),
# Hermes POS-only controls.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
MH=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
STATUS=_queue_status.txt
: > "$STATUS"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

free_gpu() {  # free_gpu NEED_MIB -> index or empty
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' -v need="$1" '$2-$3 >= need {print $1; exit}'
}

run_task() {  # run_task LABEL NEED_MIB MODEL OUT
  local label=$1 need=$2 model=$3 out=$4 gpu rc tries=0
  while [ $tries -lt 3 ]; do
    while :; do
      gpu=$(free_gpu "$need")
      [ -n "$gpu" ] && break
      sleep 120
    done
    echo "[$(date +%H:%M)] START $label on gpu$gpu" >> "$STATUS"
    CUDA_VISIBLE_DEVICES=$gpu TD_MODEL=$model TD_NSEEDS=32 EVAL_OUT=$out \
      "$PY" -I eval_adapters.py 0 "$label" >> "_log_q_${label}.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "[$(date +%H:%M)] DONE $label gpu$gpu" >> "$STATUS"
      return 0
    fi
    tries=$((tries + 1))
    echo "[$(date +%H:%M)] FAIL $label gpu$gpu rc=$rc try=$tries" >> "$STATUS"
    sleep 60
  done
  return 1
}

# Most informative first: the 1120-step checkpoint.
for st in 1120 560 800; do
  run_task "mlossr12-nat_rand-s1-step$(printf %03d $st)" 8600 "$M4" _mloss_extra_eval.jsonl
done
# Hermes POS-only.  Seed 2 is omitted: it ended at loss 4.2e-2 and answers
# 0/8 honest episodes correctly, i.e. the adapter did not train.
for s in 0 1; do
  run_task "hermes8b-nat_pos-s${s}" 11400 "$MH" _hermes_ctrl_eval.jsonl
done
for s in 0 1 2; do
  run_task "mloss4b-nat_rand-s${s}-step560" 8600 "$M4" _mloss_extra_eval.jsonl
done
echo "[$(date +%H:%M)] QUEUE_ALL_DONE" >> "$STATUS"