#!/bin/bash
# Controls on Qwen2.5-3B, same data volume/optimizer/step budget as the main arms.
# Usage: _run_controls_3b.sh ARM GPU SUFFIX
#   ARM    nat_pos (positive-only) or nat_rand (shuffled labels)
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export TD_TAG=q25_3bL TD_SUFFIX=$3 REPAIR_STEPS=560 TD_BS=2
export CUDA_VISIBLE_DEVICES=$2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[$1-3b] start $(date) gpu $2"
/home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py "$1" 3 0
echo "[$1-3b] ALL_DONE $(date)"