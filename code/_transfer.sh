#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { local model=$1 arm=$2 label=$3 out=$4
  env PROP_ONLY=1 CAL_N=24 CAL_EVAL_N=24 CAL_SEED0=21000 CAL_EVAL_SEED0=21500 \
    TD_MODEL="$model" CUDA_VISIBLE_DEVICES=2 "$PY" -I calibrate_read2.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "done $label $(date +%H:%M)" >> _transfer_status.txt; }
: > _transfer_status.txt
for sd in 0 1 2; do
  run "$M3" nat_sil fs3b-nat_sil-s$sd _prop_3b_paired_s$sd.jsonl
  run "$M3" nat_rand fs3bR-nat_rand-s$sd _prop_3b_shuf_s$sd.jsonl
  run "$M4" nat_sil fs4b-nat_sil-s$sd _prop_4b_paired_s$sd.jsonl
  run "$M4" nat_rand fs4bR-nat_rand-s$sd _prop_4b_shuf_s$sd.jsonl
done
echo "ALL DONE $(date +%H:%M)" >> _transfer_status.txt
