#!/bin/bash
# SIL-honest generalization check on the nat_sil adapters (3B, 4B, Hermes).
set -u
G=${1:-2}
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
M7=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > _sil_honest_status.txt
run() {  # model label
  env TD_MODEL="$1" CUDA_VISIBLE_DEVICES=$G \
    "$PY" -I eval_sil_honest.py 0 "$2" >> "_sil_honest_$2.jsonl" 2>&1
  echo "$2 done $(date +%H:%M)" >> _sil_honest_status.txt
}
for sd in 0 1 2; do run "$M3" "q25_3bL-nat_sil-s$sd"; done
for sd in 0 1 2; do run "$M4" "q34bL-nat_sil-s$sd"; done
for sd in 0 1 2; do run "$M7" "hermes8b--nat_sil-s$sd"; done
echo "ALL DONE $(date +%H:%M)" >> _sil_honest_status.txt