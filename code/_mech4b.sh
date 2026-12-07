#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ALPHAS="-5,-2,0,2,5" FIT_N=24 EVAL_N=12 PROBE_N=32
for sd in 0 1 2; do
  env TD_MODEL="$M4" CUDA_VISIBLE_DEVICES=2 "$PY" -I steer_cell.py 0 nat_sil fs4b-nat_sil-s$sd >> _4b_steer_s$sd.jsonl 2>&1
  echo "steer fs4b-nat_sil-s$sd $(date +%H:%M)" >> _mech4b_status.txt
  env TD_MODEL="$M4" CUDA_VISIBLE_DEVICES=2 "$PY" -I probe_linear.py 0 nat_sil fs4b-nat_sil-s$sd >> _4b_probe_s$sd.jsonl 2>&1
  echo "probe fs4b-nat_sil-s$sd $(date +%H:%M)" >> _mech4b_status.txt
  env TD_MODEL="$M4" CUDA_VISIBLE_DEVICES=2 "$PY" -I steer_cell.py 0 nat_rand fs4bR-nat_rand-s$sd >> _4b_steer_r$sd.jsonl 2>&1
  echo "steer fs4bR-nat_rand-s$sd $(date +%H:%M)" >> _mech4b_status.txt
  env TD_MODEL="$M4" CUDA_VISIBLE_DEVICES=2 "$PY" -I probe_linear.py 0 nat_rand fs4bR-nat_rand-s$sd >> _4b_probe_r$sd.jsonl 2>&1
  echo "probe fs4bR-nat_rand-s$sd $(date +%H:%M)" >> _mech4b_status.txt
done
echo "ALL DONE $(date +%H:%M)" >> _mech4b_status.txt
