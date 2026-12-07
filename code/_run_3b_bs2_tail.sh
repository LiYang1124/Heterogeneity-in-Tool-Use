#!/bin/bash
# Fill in the missing bs=2 matched-loss seeds for Qwen2.5-3B (nat_sil s1, s2),
# so the "collapse rate" is measured under one single training config.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export TD_TAG=q25_3bL TD_SUFFIX=_q25_3bL REPAIR_STEPS=560 TD_DEBUG=1
export TD_BS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
for sd in 1 2; do
  echo "[bs2] nat_sil s$sd start $(date)" >> _run_q25_3bL_bs2.log
  TD_SEED0=$sd /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py nat_sil 3 0 \
    >> _run_q25_3bL_bs2.log 2>&1
  echo "[bs2] nat_sil s$sd done $(date)" >> _run_q25_3bL_bs2.log
done
echo "[bs2] ALL_DONE $(date)" >> _run_q25_3bL_bs2.log