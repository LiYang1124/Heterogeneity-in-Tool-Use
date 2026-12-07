#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { env CAL_N=24 EVAL_N=32 CAL_SEED0=21000 CAL_EVAL_SEED0=21500 CAL_EVAL_N=24 \
  TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=1 "$PY" -I calibrate_read_mem2.py 0 nat_pos "$1" >> "$2" 2>&1; }
run q25_3bL-nat_pos-s0 _memcal_p0.jsonl & run q25_3bL-nat_pos-s1 _memcal_p1.jsonl & wait
run q25_3bL-nat_pos-s2 _memcal_p2.jsonl
echo DONE >> _mempostest_status.txt
