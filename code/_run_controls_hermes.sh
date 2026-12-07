#!/bin/bash
# Controls on Hermes-3-Llama-3.1-8B (non-Qwen family), same data volume and
# optimizer as the main Hermes arms.
# Usage: _run_controls_hermes.sh ARM GPU SUFFIX
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
export TD_TAG=hermes8b- TD_SUFFIX=$3 REPAIR_STEPS=560 TD_BS=1 TD_GA=2
export CUDA_VISIBLE_DEVICES=$2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[$1-hermes8b] start $(date) gpu $2"
/home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py "$1" 3 0
echo "[$1-hermes8b] ALL_DONE $(date)"
