#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
M7=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ALPHAS="-20,-10,-5,0,5,10,20" FIT_N=24 EVAL_N=12
: > _extra_mech_status.txt

chunk_4b_paired() {
  for sd in 0 1 2; do
    env TD_MODEL="$M4" CUDA_VISIBLE_DEVICES=0 "$PY" -I steer_cell_mem.py 0 nat_sil q34bL-nat_sil-s$sd >> _4bmem_steer_s$sd.jsonl 2>&1
    echo "4b-paired s$sd $(date +%H:%M)" >> _extra_mech_status.txt
  done; }
chunk_4b_shuf() {
  for sd in 0 1 2; do
    env TD_MODEL="$M4" CUDA_VISIBLE_DEVICES=1 "$PY" -I steer_cell_mem.py 0 nat_rand q34bL-nat_rand-s$sd >> _4bmem_steer_r$sd.jsonl 2>&1
    echo "4b-shuf s$sd $(date +%H:%M)" >> _extra_mech_status.txt
  done; }
chunk_7b() {
  for sd in 0 1 2; do
    env TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=2 "$PY" -I steer_cell_mem.py 0 nat_sil q7bL--nat_sil-s$sd >> _7bmem_steer_s$sd.jsonl 2>&1
    echo "7b s$sd $(date +%H:%M)" >> _extra_mech_status.txt
  done; }
chunk_probe() {
  env PROBE_N=32 TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=3 "$PY" -I probe_linear.py 0 nat_sil fs3b-nat_sil-s0 >> _probe_fs3b_s0.jsonl 2>&1
  echo "probe fs3b-s0 $(date +%H:%M)" >> _extra_mech_status.txt
  env PROBE_N=32 TD_MODEL="$M3" CUDA_VISIBLE_DEVICES=3 "$PY" -I probe_linear.py 0 nat_rand fs3bR-nat_rand-s0 >> _probe_fs3b_r0.jsonl 2>&1
  echo "probe fs3b-r0 $(date +%H:%M)" >> _extra_mech_status.txt
}
chunk_4b_paired & chunk_4b_shuf & chunk_7b & chunk_probe & wait
echo "ALL DONE $(date +%H:%M)" >> _extra_mech_status.txt
