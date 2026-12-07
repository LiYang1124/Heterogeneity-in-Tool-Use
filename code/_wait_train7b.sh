#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M7=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > _wait_train7b_status.txt
# wait for a GPU with >= 12 GiB free (the 7B bs=2 protocol needs about 11 GiB)
gpu=""
while [ -z "$gpu" ]; do
  for g in 0 1 2 3; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge 12000 ]; then gpu=$g; break; fi
  done
  [ -z "$gpu" ] && sleep 180
done
echo "start on gpu$gpu $(date +%H:%M)" >> _wait_train7b_status.txt
for sd in 0 1 2; do
  env TD_MODEL="$M7" TD_TAG=fs7b REPAIR_STEPS=140 TD_SEED0=$sd TD_BS=2 \
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -I sft_mcpfs.py nat_sil $((sd+1)) 0 \
    >> _train7b_fs_s$sd.log 2>&1
  echo "train s$sd $(date +%H:%M)" >> _wait_train7b_status.txt
  env ALPHAS="-5,-2,0,2,5" FIT_N=24 EVAL_N=12 TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$gpu \
    "$PY" -I steer_cell.py 0 nat_sil fs7b-nat_sil-s$sd >> _7bfs_steer_s$sd.jsonl 2>&1
  echo "steer s$sd $(date +%H:%M)" >> _wait_train7b_status.txt
  env PROBE_N=32 TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$gpu \
    "$PY" -I probe_linear.py 0 nat_sil fs7b-nat_sil-s$sd >> _7bfs_probe_s$sd.jsonl 2>&1
  echo "probe s$sd $(date +%H:%M)" >> _wait_train7b_status.txt
done
echo "ALL DONE $(date +%H:%M)" >> _wait_train7b_status.txt
