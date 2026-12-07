#!/bin/bash
# Sensitivity rerun of the one optimization outlier: Hermes-8B nat_neg seed 1
# ended at loss 3.4e-2 after 560 steps.  Give the same seed 1000 steps and see
# whether (a) loss reaches the matched level and (b) the outcome moves.
# Same seed => same init and data order; only the step budget changes.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
# Separate tag: do NOT overwrite adapters/hermes8b--nat_neg-s1, which the main
# evaluation refers to.
export TD_TAG=hermes8bR- TD_SUFFIX=_hermes8b_s1r REPAIR_STEPS=1000 TD_BS=1 TD_GA=2
# 32 episodes/cell in the in-memory evaluation, so the rerun is directly
# comparable with the expanded evaluation of the other adapters.
export TD_NSEEDS=32
export CUDA_VISIBLE_DEVICES=${1:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[hermes-s1r] start $(date)"
TD_SEED0=1 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py nat_neg 2 0
echo "[hermes-s1r] ALL_DONE $(date)"