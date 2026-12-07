#!/bin/bash
# GPU-1 inference queue (no training):
#   1) 7B filesystem target-verified evaluation at 32 episodes/cell for the
#      five new adapters (paired s0-2, shuffled s0-2)
#   2) 4B memory calibration, paired and shuffled, 3 seeds
#   3) 7B memory calibration, paired, 3 seeds
# Every step waits for >=8 GiB free so a co-tenant does not cause an OOM.
set -u
G=${1:-1}
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
M7=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-7B-Instruct
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: > _gpu1_infer_status.txt

wait_gpu() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$G" 2>/dev/null | tr -d ' ')
    if [ -n "$free" ] && [ "$free" -ge 8000 ]; then return 0; fi
    sleep 120
  done
}

target7b() {  # label
  wait_gpu
  env TARGET_N=32 TD_MODEL="$M7" CUDA_VISIBLE_DEVICES=$G \
    "$PY" -I eval_target_fs.py 0 "$1" >> "_target_7bfs_$1.jsonl" 2>&1
  echo "target $1 done $(date +%H:%M)" >> _gpu1_infer_status.txt
}

cal() {  # model arm label out
  wait_gpu
  env CAL_N=24 EVAL_N=32 CAL_SEED0=21000 CAL_EVAL_SEED0=21500 CAL_EVAL_N=24 \
    TD_MODEL="$1" CUDA_VISIBLE_DEVICES=$G \
    "$PY" -I calibrate_read_mem2.py 0 "$2" "$3" >> "$4" 2>&1
  echo "cal $3 done $(date +%H:%M)" >> _gpu1_infer_status.txt
}

for label in fs7b-nat_sil-s0 fs7b-nat_sil-s1 fs7b-nat_sil-s2 \
             fs7bR-nat_rand-s0 fs7bR-nat_rand-s1 fs7bR-nat_rand-s2; do
  target7b "$label"
done
for sd in 0 1 2; do
  cal "$M4" nat_sil "q34bL-nat_sil-s$sd" "_memcal_4b_s$sd.jsonl"
done
for sd in 0 1 2; do
  cal "$M4" nat_rand "q34bL-nat_rand-s$sd" "_memcal_4b_r$sd.jsonl"
done
for sd in 0 1 2; do
  cal "$M7" nat_sil "q7bL--nat_sil-s$sd" "_memcal_7b_s$sd.jsonl"
done
echo "ALL DONE $(date +%H:%M)" >> _gpu1_infer_status.txt