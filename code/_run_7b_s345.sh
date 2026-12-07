#!/bin/bash
# 7B extra seeds 3-5 on both arms (140 steps, terminal loss already ~1e-4).
# Relaunched after the first attempt OOM'd on GPU3 at model-load time because
# another user's job had taken 9.27 GB of that card.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export TD_TAG= TD_SUFFIX= REPAIR_STEPS=140 TD_BS=2
export CUDA_VISIBLE_DEVICES=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[7b-s345] start $(date)"
TD_SEED0=3 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 6 0
echo "[7b-s345] ALL_DONE $(date)"