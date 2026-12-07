#!/bin/bash
# Shuffled-label control: the same 256 prompts as nat_sil, but each demo's
# read/no-read label is drawn independently of the document.  Same volume,
# steps, optimizer and base model as the other 4B arms.
# Usage: _run_rand_4b.sh GPU SEED0 SEEDS_EXCLUSIVE [SUFFIX]
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export TD_TAG=q34bL TD_SUFFIX=${4:-_natrand} REPAIR_STEPS=560 TD_BS=2
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
export TD_SEED0=$2
echo "[nat_rand-4b] start $(date) seeds $2..$(($3 - 1)) gpu $1"
/home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py nat_rand "$3" 0
echo "[nat_rand-4b] DONE $(date) seeds $2..$(($3 - 1))"