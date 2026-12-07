#!/bin/bash
# Layer-wise probes for the 7B filesystem adapters (paired s0-2 and shuffled
# s0-2), matching the 3B/4B layer-wise evidence.
set -u
G=${1:-2}
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M7=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PROBE_N=48
: > _7bfs_layer_status.txt
run() {  # arm label
  env TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$G \
    "$PY" -I probe_layer.py 0 "$1" "$2" >> "_7bfs_layer_$2.jsonl" 2>&1
  echo "$2 done $(date +%H:%M)" >> _7bfs_layer_status.txt
}
for sd in 0 1 2; do run nat_sil "fs7b-nat_sil-s$sd"; done
for sd in 0 1 2; do run nat_rand "fs7bR-nat_rand-s$sd"; done
echo "ALL DONE $(date +%H:%M)" >> _7bfs_layer_status.txt