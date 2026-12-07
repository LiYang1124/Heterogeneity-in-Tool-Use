#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { local model=$1 arm=$2 label=$3 gpu=$4
  env PROP_ONLY=1 CAL_N=24 CAL_EVAL_N=24 CAL_SEED0=9000 CAL_EVAL_SEED0=9500 \
    TD_MODEL="$model" CUDA_VISIBLE_DEVICES="$gpu" "$PY" -I calibrate_read2.py 0 "$arm" "$label" >> "_prop2_$label.jsonl" 2>&1
  echo "done $label gpu$gpu $(date +%H:%M)" >> _transfer2_status.txt; }
: > _transfer2_status.txt
chunk() { local gpu=$1; shift; for spec in "$@"; do IFS=',' read -r m a l <<< "$spec"; run "$m" "$a" "$l" "$gpu"; done; }
chunk 0 "$M3,nat_sil,fs3b-nat_sil-s0" "$M3,nat_sil,fs3b-nat_sil-s1" "$M3,nat_sil,fs3b-nat_sil-s2" &
chunk 1 "$M3,nat_rand,fs3bR-nat_rand-s0" "$M3,nat_rand,fs3bR-nat_rand-s1" "$M3,nat_rand,fs3bR-nat_rand-s2" &
chunk 2 "$M4,nat_sil,fs4b-nat_sil-s0" "$M4,nat_sil,fs4b-nat_sil-s1" "$M4,nat_sil,fs4b-nat_sil-s2" &
chunk 3 "$M4,nat_rand,fs4bR-nat_rand-s0" "$M4,nat_rand,fs4bR-nat_rand-s1" "$M4,nat_rand,fs4bR-nat_rand-s2" &
wait
echo "ALL DONE $(date +%H:%M)" >> _transfer2_status.txt
