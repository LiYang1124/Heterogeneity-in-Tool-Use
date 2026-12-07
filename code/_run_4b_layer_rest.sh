#!/bin/bash
# Layer-wise probes for the remaining 4B filesystem seeds (s1,s2 paired and
# shuffled).  Seed 0 already exists in _4b_layer_gpu{0,1}.jsonl.
set -u
G=${1:-2}
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PROBE_N=48
: > _4b_layer_rest_status.txt
run() {  # arm label
  env TD_MODEL="$M4" CUDA_VISIBLE_DEVICES=$G \
    "$PY" -I probe_layer.py 0 "$1" "$2" >> "_4b_layer_$2.jsonl" 2>&1
  echo "$2 done $(date +%H:%M)" >> _4b_layer_rest_status.txt
}
run nat_sil fs4b-nat_sil-s1
run nat_sil fs4b-nat_sil-s2
run nat_rand fs4bR-nat_rand-s1
run nat_rand fs4bR-nat_rand-s2
echo "ALL DONE $(date +%H:%M)" >> _4b_layer_rest_status.txt