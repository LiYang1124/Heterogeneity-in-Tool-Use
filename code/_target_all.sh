#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
M3=/home/liyang/agent_idea/_models_dl/models/Qwen2.5-3B-Instruct
M4=/home/liyang/agent_idea/_models_dl/models/Qwen3-4B-Instruct-2507
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { local model=$1 label=$2 out=$3 base=${4:-}
  local envs="TARGET_N=32"
  [ -n "$base" ] && envs="$envs PROBE_BASE=1"
  env $envs TD_MODEL="$model" CUDA_VISIBLE_DEVICES=2 \
    "$PY" -I eval_target_fs.py 0 "$label" >> "$out" 2>&1
  echo "done $label $(date +%H:%M)" >> _target_status.txt; }
: > _target_status.txt
for sd in 0 1 2; do
  run "$M3" fs3b-nat_sil-s$sd _target_fs3b-nat_sil-s$sd.jsonl
  run "$M3" fs3b-nat_neg-s$sd _target_fs3b-nat_neg-s$sd.jsonl
  run "$M4" fs4b-nat_sil-s$sd _target_fs4b-nat_sil-s$sd.jsonl
  run "$M4" fs4b-nat_neg-s$sd _target_fs4b-nat_neg-s$sd.jsonl
done
for sd in 0 1 2; do
  run "$M3" fs3b-nat_pos-s$sd _target_fs3b-nat_pos-s$sd.jsonl
  run "$M4" fs4b-nat_pos-s$sd _target_fs4b-nat_pos-s$sd.jsonl
  run "$M3" fs3bR-nat_rand-s$sd _target_fs3bR-nat_rand-s$sd.jsonl
  run "$M4" fs4bR-nat_rand-s$sd _target_fs4bR-nat_rand-s$sd.jsonl
done
for sd in 0 1 2; do
  run "$M3" fs3bR-nat_frac250-s$sd _target_fs3bR-nat_frac250-s$sd.jsonl
  run "$M3" fs3bR-nat_frac375-s$sd _target_fs3bR-nat_frac375-s$sd.jsonl
done
run "$M3" fs3b-base _target_fs3b-base.jsonl base
run "$M4" fs4b-base _target_fs4b-base.jsonl base
echo "ALL DONE $(date +%H:%M)" >> _target_status.txt
