#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M7=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > _train7b_fs_status.txt
# train one seed per GPU (paired arm nat_sil)
for sd in 0 1 2; do
  env TD_MODEL="$M7" TD_TAG=fs7b REPAIR_STEPS=140 TD_SEED0=$sd TD_BS=2 \
    CUDA_VISIBLE_DEVICES=$sd "$PY" -I sft_mcpfs.py nat_sil $((sd+1)) 0 \
    >> _train7b_fs_s$sd.log 2>&1 &
done
wait
for sd in 0 1 2; do echo "train s$sd $(date +%H:%M)" >> _train7b_fs_status.txt; done
# steering + probe on the trained adapters
for sd in 0 1 2; do
  env ALPHAS="-5,-2,0,2,5" FIT_N=24 EVAL_N=12 TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$sd \
    "$PY" -I steer_cell.py 0 nat_sil fs7b-nat_sil-s$sd >> _7bfs_steer_s$sd.jsonl 2>&1 &
done
wait
for sd in 0 1 2; do
  env PROBE_N=32 TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$sd \
    "$PY" -I probe_linear.py 0 nat_sil fs7b-nat_sil-s$sd >> _7bfs_probe_s$sd.jsonl 2>&1 &
done
wait
echo "ALL DONE $(date +%H:%M)" >> _train7b_fs_status.txt
