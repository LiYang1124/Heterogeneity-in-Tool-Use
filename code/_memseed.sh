#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cal() { local arm=$1 label=$2 out=$3
  env CAL_N=24 EVAL_N=32 CAL_SEED0=21000 CAL_EVAL_SEED0=21500 CAL_EVAL_N=24 \
    TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=1 \
    "$PY" -I calibrate_read_mem2.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "cal $label $(date +%H:%M)" >> _memseed_status.txt; }
steer() { local arm=$1 label=$2 out=$3
  env ALPHAS="-20,-10,-5,0,5,10,20" FIT_N=24 EVAL_N=12 \
    TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=1 \
    "$PY" -I steer_cell_mem.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "steer $label $(date +%H:%M)" >> _memseed_status.txt; }
: > _memseed_status.txt
cal nat_sil q25_3bL-nat_sil-s1 _memcal_s1.jsonl & cal nat_sil q25_3bL-nat_sil-s2 _memcal_s2.jsonl & wait
cal nat_rand q25_3bL-nat_rand-s0 _memcal_r0.jsonl & cal nat_rand q25_3bL-nat_rand-s1 _memcal_r1.jsonl & wait
cal nat_sil q25_3bL-nat_sil-s0 _memcal_s0.jsonl & cal nat_rand q25_3bL-nat_rand-s2 _memcal_r2.jsonl & wait
steer nat_sil q25_3bL-nat_sil-s1 _memsteer_s1.jsonl & steer nat_sil q25_3bL-nat_sil-s2 _memsteer_s2.jsonl & wait
steer nat_rand q25_3bL-nat_rand-s0 _memsteer_r0.jsonl & steer nat_rand q25_3bL-nat_rand-s1 _memsteer_r1.jsonl & wait
echo "ALL DONE $(date +%H:%M)" >> _memseed_status.txt
