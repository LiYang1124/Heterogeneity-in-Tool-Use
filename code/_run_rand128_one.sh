#!/bin/bash
# One-GPU version of the exact-marginal shuffled control.  Usage:
#   _run_rand128_one.sh GPU SEED0 SEEDS_EXCLUSIVE
set -u
G=${1:-2}
SD0=${2:-0}
SD1=${3:-3}
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TD_NSEEDS=32
export TD_MODEL="$M3" TD_TAG=fs3bR REPAIR_STEPS=560 TD_BS=2
export CUDA_VISIBLE_DEVICES=$G
: > _rand128_status.txt
for sd in $(seq "$SD0" $((SD1 - 1))); do
  env TD_SUFFIX=_rand128_s$sd TD_SEED0=$sd \
    "$PY" -I sft_mcpfs.py nat_rand128 $((sd + 1)) 0 >> "_rand128_train_s$sd.log" 2>&1
  echo "train s$sd done $(date +%H:%M)" >> _rand128_status.txt
  env CAL_N=24 EVAL_N=32 CAL_SEED0=9000 CAL_EVAL_SEED0=9500 CAL_EVAL_N=24 \
    TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=$G \
    "$PY" -I calibrate_read2.py 0 nat_rand128 "fs3bR-nat_rand128-s$sd" \
    >> "_rand128_cal_s$sd.jsonl" 2>&1
  echo "cal s$sd done $(date +%H:%M)" >> _rand128_status.txt
  env PROBE_SEED=12345 TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=$G \
    "$PY" -I eval_loss_fs2.py 0 nat_rand128 "fs3bR-nat_rand128-s$sd" \
    >> "_rand128_loss_s$sd.jsonl" 2>&1
  echo "loss s$sd done $(date +%H:%M)" >> _rand128_status.txt
done
echo "ALL DONE $(date +%H:%M)" >> _rand128_status.txt