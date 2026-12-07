#!/bin/bash
set -u
cd /home/liyang/agent_idea/pilot || exit 1
PY=/home/liyang/agent_idea/.venv/bin/python
i=$1; gpu=$2
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while read -r model label base; do
  [ -z "$model" ] && continue
  envs="TARGET_N=32"
  [ "$base" = "1" ] && envs="$envs PROBE_BASE=1"
  env $envs TD_MODEL="$model" CUDA_VISIBLE_DEVICES="$gpu" \
    "$PY" -I eval_target_fs.py 0 "$label" >> "_target_$label.jsonl" 2>&1
  echo "done $label gpu$gpu $(date +%H:%M)" >> _target_status.txt
done < "_chunks/$i.txt"
echo "chunk $i done" >> _chunk_status.txt
