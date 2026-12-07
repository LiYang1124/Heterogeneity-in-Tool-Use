#!/bin/bash
# 8B matched-loss rerun: 560 steps, TD_GA=2 (micro-batch 1, effective bs=2).
# Closes the loss-matching confound: the 140-step runs ended at 1e-2, the same
# regime that was judged underfit for 3B.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen3-8B
export TD_TAG=q38bL TD_SUFFIX=_q38bL REPAIR_STEPS=560 TD_BS=1 TD_GA=2
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[q38bL] start $(date)"
/home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 3 0
echo "[q38bL] ALL_DONE $(date)"