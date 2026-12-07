#!/bin/bash
# P1: non-Qwen family control, Hermes-3-Llama-3.2-3B (NousResearch).
# Same harness, same natural MCP docs, matched terminal loss (560 steps, ~1e-4).
# base = 12 episodes/cell; arms = 2 x 3 seeds x 8 episodes/cell.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.2-3B
export TD_TAG=hermes3b- TD_SUFFIX=_hermes3b REPAIR_STEPS=560 TD_BS=2
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[hermes3b] base start $(date)"
TD_NSEEDS=12 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py base 1 0
echo "[hermes3b] arms start $(date)"
TD_NSEEDS=8 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 3 0
echo "[hermes3b] ALL_DONE $(date)"