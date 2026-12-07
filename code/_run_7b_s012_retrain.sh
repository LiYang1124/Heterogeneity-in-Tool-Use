#!/bin/bash
# Retrain Qwen2.5-7B seeds 0-2 against the current checkpoint.
#
# The originals were trained on /home/liyang/lkn2/models/Qwen2.5-7B-Instruct,
# which no longer exists.  Their saved adapters do not reproduce the archived
# behaviour on the current checkpoint (e.g. nat_sil-s0 0/0/0 -> 1/8,8/8,8/8),
# so they cannot be pooled with seeds 3-5 and are replaced here.
#
# Same configuration as _run_7b_s345.sh: 140 steps, bs=2, no tag, terminal
# loss ~1e-4.  New tag/file so the archived rows are left untouched.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export TD_TAG=q7bL- TD_SUFFIX=_7bL REPAIR_STEPS=140 TD_BS=2 TD_NSEEDS=32
export CUDA_VISIBLE_DEVICES=${1:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TD_DEBUG=1
echo "[7bL-s012] start $(date)"
TD_SEED0=0 /home/liyang/agent_idea/.venv/bin/python -I sft_mcpnat.py all 3 0
echo "[7bL-s012] ALL_DONE $(date)"