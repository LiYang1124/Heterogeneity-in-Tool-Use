#!/bin/bash
# Wait for the other tenant (pid given as $1) to leave physical GPU2, then run
# the Qwen3-8B matched-batch (TD_GA=2) arms on it.
set -u
OTHER="$1"
cd /home/liyang/agent_idea/pilot || exit 1
while kill -0 "$OTHER" 2>/dev/null; do sleep 30; done
# give the driver a moment to reclaim memory
for i in $(seq 1 40); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2)
  [ "$used" -lt 2000 ] && break
  sleep 15
done
echo "[8bGA] start $(date) other=$OTHER gpu2_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 2)" >> _run_q38bGA.log
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen3-8B
export TD_TAG=q38bGA TD_SUFFIX=_q38bGA TD_GA=2 TD_DEBUG=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2 TOKENIZERS_PARALLELISM=false
/home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 3 0 2>&1 | tee -a _run_q38bGA.log
echo "[8bGA] ALL_DONE $(date)" >> _run_q38bGA.log