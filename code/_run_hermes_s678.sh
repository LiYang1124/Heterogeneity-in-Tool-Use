#!/bin/bash
# Add Hermes-8B memory seeds 6-8, one arm at a time so the two arms can run on
# separate GPUs.  Same protocol as seeds 0-5 (560 steps, TD_BS=1, TD_GA=2).
# Usage: _run_hermes_s678.sh GPU ARM(nat_sil|nat_neg)
set -u
G=$1
ARM=$2
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
export TD_TAG=hermes8b- TD_SUFFIX=_hermes8b_s678_$ARM REPAIR_STEPS=560 TD_BS=1 TD_GA=2
export CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[hermes8b-$ARM-s678] start gpu$G $(date)"
TD_SEED0=6 "$PY" -I sft_mcpnat.py "$ARM" 9 0
echo "[hermes8b-$ARM-s678] ALL_DONE $(date)"