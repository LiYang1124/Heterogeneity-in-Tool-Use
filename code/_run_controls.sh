#!/bin/bash
# Run the three prepared control jobs in sequence on one free GPU.
#   1. nat_pos (no negative half) training, Qwen3-4B, 3 seeds
#   2. nat_pos adapters at 32 episodes/cell, appended to the q34bL e32 file
#   3. Hermes-8B nat_neg seed 1 rerun at 1000 steps (loss-outlier sensitivity)
#   4. evaluation-sampling control (same adapters, episode seeds 9000)
# Each stage is independent: a failure is logged and the next stage still runs.
set -u
cd /home/liyang/agent_idea/pilot || exit 1
GPU=${1:-2}
echo "[controls] start $(date) on GPU $GPU"
bash _run_natpos_4b.sh "$GPU"      || echo "[controls] FAIL natpos-train"
bash _run_eval_natpos.sh "$GPU"    || echo "[controls] FAIL natpos-eval"
bash _run_hermes_s1_retry.sh "$GPU" || echo "[controls] FAIL hermes-s1r"
bash _run_evalnoise.sh "$GPU"      || echo "[controls] FAIL evalnoise"
echo "[controls] ALL_DONE $(date)"