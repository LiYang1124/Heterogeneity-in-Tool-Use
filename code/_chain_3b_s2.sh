#!/bin/bash
# After the 3B nat_sil s1 job (pid $1) exits, run nat_neg s2 on the same GPU (0).
set -u
PREV="$1"
cd /home/liyang/agent_idea/pilot || exit 1
while kill -0 "$PREV" 2>/dev/null; do sleep 30; done
sleep 20
echo "[3bS2] start $(date)" >> _run_q25_3bL_gpu0.log
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
export TD_TAG=q25_3bL TD_SUFFIX=_q25_3bL REPAIR_STEPS=560 TD_SEED0=2
export TD_BS=1 TD_GA=2 TD_DEBUG=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
/home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py nat_neg 3 0 2>&1 | tee -a _run_q25_3bL_gpu0.log
echo "[3bS2] DONE $(date)" >> _run_q25_3bL_gpu0.log