#!/bin/bash
# 4B matched-loss arms (560 steps) on GPU0. The base recheck already ran
# (q34bL-nat_base: 2/12, 4/12, 5/12) and is in the same result file.
# Relaunched because the first attempt OOM'd when another user took GPU3.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export TD_TAG=q34bL TD_SUFFIX=_q34bL REPAIR_STEPS=560 TD_BS=2
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[q34bL-arms] start $(date)"
TD_NSEEDS=8 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 3 0
echo "[q34bL-arms] ALL_DONE $(date)"