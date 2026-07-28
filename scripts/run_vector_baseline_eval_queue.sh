#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="$1"
CONFIG="$2"
VECTORS="$3"
GPU_LIST="${4:-0,1,2,3,4,5,6,7}"
NPROC="${5:-8}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="$ROOT/outputs/icr_paper_aligned/baselines/eval/$MODEL_NAME"
LOG_ROOT="$ROOT/outputs/icr_paper_aligned/baselines/logs/eval"
mkdir -p "$OUT_ROOT" "$LOG_ROOT"

cd "$ROOT"

for SEED in 42 43 44; do
  echo "[$(date '+%F %T %z')] start $MODEL_NAME seed $SEED"
  CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="$GPU_LIST" \
    "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --standalone --nproc_per_node="$NPROC" \
      scripts/run_vector_baselines.py eval \
      --config "$CONFIG" \
      --eval-file "outputs/icr_full/splits/eval_seed${SEED}.jsonl" \
      --pools-file "outputs/icr_full/splits/baseline_fewshot_pools.json" \
      --vectors "$VECTORS" \
      --output "$OUT_ROOT/seed${SEED}" \
      --methods i2cl live m2iv \
      --max-length 2048 \
      --i2cl-scale 1.0 \
      --live-scale 1.0 \
      --m2iv-attn-scale 0.5 \
      --m2iv-mlp-scale 0.5 \
      2>&1 | tee "$LOG_ROOT/${MODEL_NAME}_seed${SEED}.log"
  echo "[$(date '+%F %T %z')] done $MODEL_NAME seed $SEED"
done

"${PYTHON:-$ROOT/.venv/bin/python}" -m icr_repro.eval.aggregate \
  --pred-dir "$OUT_ROOT" \
  --output "$OUT_ROOT/summary.csv" \
  2>&1 | tee "$LOG_ROOT/${MODEL_NAME}_aggregate.log"

echo "[$(date '+%F %T %z')] aggregated $MODEL_NAME"
