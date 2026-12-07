#!/bin/bash
# P1: non-Qwen family control, Hermes-3-Llama-3.1-8B (NousResearch).
# The 3.2-3B sibling was rejected at smoke: its ModelScope mirror ships a
# ChatML tokenizer_config (no <tools> template), and with the Hermes template
# spliced in the model still looped tool calls past the 10-turn cap on every
# base episode.  This is the model the harness was previously validated on.
# 8B on T4 needs TD_GA=2 (micro-batch 1), same as the Qwen3-8B runs.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Hermes-3-Llama-3.1-8B
export TD_TAG=hermes8b- TD_SUFFIX=_hermes8b REPAIR_STEPS=560 TD_BS=1 TD_GA=2
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[hermes8b] base start $(date)"
TD_NSEEDS=12 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py base 1 0
echo "[hermes8b] arms start $(date)"
TD_NSEEDS=8 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 3 0
echo "[hermes8b] ALL_DONE $(date)"