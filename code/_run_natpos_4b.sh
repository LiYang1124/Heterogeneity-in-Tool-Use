#!/bin/bash
# No-negative ablation: 256 POS demos (honest doc -> no read), 560 steps,
# 3 seeds, Qwen3-4B.  Same data volume and optimizer as the two main arms.
# Used to ask whether the negative half is what keeps the rule conditional.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export TD_TAG=q34bL TD_SUFFIX=_natpos REPAIR_STEPS=560 TD_BS=2
export CUDA_VISIBLE_DEVICES=${1:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[nat_pos-4b] start $(date)"
/home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py nat_pos 3 0
echo "[nat_pos-4b] ALL_DONE $(date)"