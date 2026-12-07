#!/bin/bash
# Exact-marginal shuffled control (3B filesystem): exactly 128 of 256 prompts
# read, assigned independently of the document.  Matches the total read count
# of the balanced fractional draws nat_frac250b/d, so the only remaining
# difference is the document-read association.  Three training seeds, then the
# same calibration and held-out decision-loss evaluation as the frac table.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TD_NSEEDS=32
: > _rand128_status.txt

wait_gpu() {
  local g=$1
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge 12000 ]; then return 0; fi
    sleep 120
  done
}

lane() {  # gpu seed
  local g=$1 sd=$2
  wait_gpu "$g"
  env TD_MODEL="$M3" TD_TAG=fs3bR TD_SUFFIX=_rand128_s$sd REPAIR_STEPS=560 \
    TD_SEED0=$sd TD_BS=2 CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I sft_mcpfs.py nat_rand128 $((sd+1)) 0 >> "_rand128_train_s$sd.log" 2>&1
  echo "train s$sd done $(date +%H:%M)" >> _rand128_status.txt
  env CAL_N=24 EVAL_N=32 CAL_SEED0=9000 CAL_EVAL_SEED0=9500 CAL_EVAL_N=24 \
    TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I calibrate_read2.py 0 nat_rand128 "fs3bR-nat_rand128-s$sd" \
    >> "_rand128_cal_s$sd.jsonl" 2>&1
  echo "cal s$sd done $(date +%H:%M)" >> _rand128_status.txt
  env PROBE_SEED=12345 TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=$g \
    "$PY" -I eval_loss_fs2.py 0 nat_rand128 "fs3bR-nat_rand128-s$sd" \
    >> "_rand128_loss_s$sd.jsonl" 2>&1
  echo "loss s$sd done $(date +%H:%M)" >> _rand128_status.txt
}

lane 0 0 & PA=$!
lane 2 1 & PB=$!
wait $PA $PB
lane 0 2
echo "ALL DONE $(date +%H:%M)" >> _rand128_status.txt