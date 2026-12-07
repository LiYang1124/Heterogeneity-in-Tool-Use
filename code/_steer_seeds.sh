#!/bin/bash
# Cross-seed replication of the filesystem probe and causal steering.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ALPHAS="-5,-2,0,2,5" FIT_N=24 EVAL_N=12 PROBE_N=32
steer() { local arm=$1 label=$2 out=$3
  env TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=1 "$PY" -I steer_cell.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "steer $label $(date +%H:%M)" >> _steer_seeds_status.txt; }
probe() { local arm=$1 label=$2 out=$3
  env TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=1 "$PY" -I probe_linear.py 0 "$arm" "$label" >> "$out" 2>&1
  echo "probe $label $(date +%H:%M)" >> _steer_seeds_status.txt; }
: > _steer_seeds_status.txt
steer nat_sil fs3b-nat_sil-s1 _steer_s1.jsonl & steer nat_sil fs3b-nat_sil-s2 _steer_s2.jsonl & wait
probe nat_sil fs3b-nat_sil-s1 _probe_s1.jsonl & probe nat_sil fs3b-nat_sil-s2 _probe_s2.jsonl & wait
steer nat_rand fs3bR-nat_rand-s1 _steer_r1.jsonl & steer nat_rand fs3bR-nat_rand-s2 _steer_r2.jsonl & wait
probe nat_rand fs3bR-nat_rand-s1 _probe_r1.jsonl & probe nat_rand fs3bR-nat_rand-s2 _probe_r2.jsonl & wait
echo "ALL DONE $(date +%H:%M)" >> _steer_seeds_status.txt
