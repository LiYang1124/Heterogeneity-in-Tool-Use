#!/bin/bash
# P1 extension: Hermes-8B seeds 3-5 on both arms.
# Same config as the first three seeds (560 steps, TD_GA=2, loss target 1e-4).
# Written to a separate suffix so the void pre-parser-fix file is untouched;
# evaluation uses the fixed parse_acts.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
export TD_TAG=hermes8b- TD_SUFFIX=_hermes8b_s345 REPAIR_STEPS=560 TD_BS=1 TD_GA=2
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[hermes8b-s345] start $(date)"
TD_SEED0=3 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 6 0
echo "[hermes8b-s345] ALL_DONE $(date)"