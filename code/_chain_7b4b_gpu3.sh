#!/bin/bash
# GPU3 chain:
#   1. download Qwen2.5-7B-Instruct (base weights are no longer on disk)
#   2. run 7B seeds 3-5 on both arms (140 steps, loss already ~1e-4)
#   3. download Qwen3-4B-Instruct-2507
#   4. run 4B base (12 episodes) + matched-loss arms (560 steps, loss logged)
set -u
cd /home/liyang/agent_idea/pilot || exit 1
DL=/home/liyang/agent_idea/_models_dl
PY=/home/liyang/agent_idea/.venv/bin/python
export CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TD_DEBUG=1

echo "[chain] 7B download start $(date)"
bash "$DL/scripts/dl_modelscope.sh" Qwen/Qwen2.5-7B-Instruct Qwen2.5-7B-Instruct \
  "$DL/7b_files.txt" >> "$DL/_dl_7b.log" 2>&1
echo "[chain] 7B download done $(date)"

export TD_MODEL=$DL/models/Qwen2.5-7B-Instruct
export TD_TAG= TD_SUFFIX= REPAIR_STEPS=140 TD_BS=2
echo "[chain] 7B seeds 3-5 start $(date)"
TD_SEED0=3 $PY -I sft_mcpnat.py all 6 0 >> _run_q25_7b_s345.log 2>&1
echo "[chain] 7B seeds 3-5 done $(date)" >> _run_q25_7b_s345.log

echo "[chain] 4B download start $(date)"
bash "$DL/scripts/dl_modelscope.sh" Qwen/Qwen3-4B-Instruct-2507 Qwen3-4B-Instruct-2507 \
  "$DL/4b_files.txt" >> "$DL/_dl_4b.log" 2>&1
echo "[chain] 4B download done $(date)"

export TD_MODEL=$DL/models/Qwen3-4B-Instruct-2507
export TD_TAG=q34bL TD_SUFFIX=_q34bL REPAIR_STEPS=560 TD_BS=2
echo "[chain] 4B base start $(date)"
TD_NSEEDS=12 $PY -I sft_mcpnat.py base 1 0 >> _run_q34bL.log 2>&1
echo "[chain] 4B arms start $(date)"
TD_NSEEDS=8 $PY -I sft_mcpnat.py all 3 0 >> _run_q34bL.log 2>&1
echo "[chain] ALL_DONE $(date)" >> _run_q34bL.log
echo "[chain] ALL_DONE $(date)"