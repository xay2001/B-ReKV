#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

PYTHON=${PYTHON:-python}
GPU=${GPU:-0}
MODEL_A=${MODEL_A:-meta-llama/Llama-3.1-8B-Instruct}
MODEL_B=${MODEL_B:-$MODEL_A}
TASK=${TASK:-hotpotqa}
LIMIT=${LIMIT:-50}
OUTPUT=${OUTPUT:-outputs/brekv}

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" com.py \
  --device cuda:0 --do_test --test_task "$TASK" --limit "$LIMIT" \
  --model_A "$MODEL_A" --model_B "$MODEL_B" \
  --merge --merge_mode evict --score_mode receiver \
  --query_sketch_mode bf16 --recv_window 8 --first_layer_mode full \
  --merge_sink 4 --merge_recent 8 --budget_mode coverage \
  --budget_min 0.05 --budget_max 0.70 \
  --coverage_tau 0.95 --coverage_scale 0.75 \
  --snapshot_path "$OUTPUT" --run_name "brekv_${TASK}"
