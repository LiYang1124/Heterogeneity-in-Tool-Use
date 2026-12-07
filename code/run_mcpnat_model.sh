#!/bin/bash
# Run the natural-MCP replication (base + nat_sil + nat_neg x 3 seeds) for one model.
# Usage: run_mcpnat_model.sh <model_path> <tag> <suffix> <gpu_index>
set -u
MODEL="$1"; TAG="$2"; SUFFIX="$3"; GPU="${4:-0}"
cd /home/liyang/agent_idea/pilot || exit 1
export TD_MODEL="$MODEL"
export TD_TAG="$TAG"
export TD_SUFFIX="$SUFFIX"
export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
PY=/home/liyang/agent_idea/.venv/bin/python
OUT="sft_mcpnat_results${SUFFIX}.jsonl"

if ! grep -q "\"arm\": \"${TAG}-nat_base\"" "$OUT" 2>/dev/null; then
  echo "[driver] base"
  "$PY" -I sft_mcpnat.py base 1 0
fi
echo "[driver] arms"
"$PY" -I sft_mcpnat.py all 3 0
echo "[driver] ALL_DONE ${TAG}"