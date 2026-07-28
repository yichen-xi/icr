#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="$1"
CONFIG="$2"
GPU_LIST="${3:-0,1,2,3,4,5,6,7}"
NPROC="${4:-8}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="$ROOT/outputs/icr_paper_aligned/baselines_trainable"
CONTEXTS="$BASE/context_cache/${MODEL_NAME}_contexts.pt"
ADAPTER_DIR="$BASE/adapters/$MODEL_NAME"
EVAL_ROOT="$BASE/eval/$MODEL_NAME"
LOG_ROOT="$BASE/logs/$MODEL_NAME"

I2CL_ROWS="${I2CL_ROWS:-32}"
I2CL_EPOCHS="${I2CL_EPOCHS:-100}"
I2CL_LR="${I2CL_LR:-0.01}"
VECTOR_ROWS="${VECTOR_ROWS:-128}"
VECTOR_EPOCHS="${VECTOR_EPOCHS:-20}"
VECTOR_LR="${VECTOR_LR:-0.001}"
MAX_LENGTH="${MAX_LENGTH:-2048}"

mkdir -p "$BASE/context_cache" "$ADAPTER_DIR" "$EVAL_ROOT" "$LOG_ROOT"
cd "$ROOT"

if [ ! -f "$CONTEXTS" ]; then
  echo "[$(date '+%F %T %z')] extract trainable contexts for $MODEL_NAME"
  CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="$GPU_LIST" \
    "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --standalone --nproc_per_node="$NPROC" \
      scripts/run_trainable_baselines.py extract_contexts \
      --config "$CONFIG" \
      --pools-file "outputs/icr_full/splits/baseline_fewshot_pools.json" \
      --output "$CONTEXTS" \
      --shots-per-label 5 \
      --max-length "$MAX_LENGTH" \
      2>&1 | tee "$LOG_ROOT/extract_contexts.log"
fi

echo "[$(date '+%F %T %z')] train I2CL-style calibrated coefficients for $MODEL_NAME"
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="$GPU_LIST" \
  "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --standalone --nproc_per_node="$NPROC" \
    scripts/run_trainable_baselines.py train \
    --config "$CONFIG" \
    --contexts "$CONTEXTS" \
    --train-file "outputs/icr_full/splits/baseline_vector_train.jsonl" \
    --pools-file "outputs/icr_full/splits/baseline_fewshot_pools.json" \
    --output-dir "$ADAPTER_DIR" \
    --methods i2cl \
    --train-rows-per-dataset "$I2CL_ROWS" \
    --epochs "$I2CL_EPOCHS" \
    --batch-size-per-rank 1 \
    --lr "$I2CL_LR" \
    --weight-decay 0.001 \
    --distill-weight 0.0 \
    --reg-weight 0.0001 \
    --noise-scale 0.001 \
    --max-length "$MAX_LENGTH" \
    2>&1 | tee "$LOG_ROOT/train_i2cl.log"

echo "[$(date '+%F %T %z')] train LIVE/M2IV vector adapters for $MODEL_NAME"
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="$GPU_LIST" \
  "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --standalone --nproc_per_node="$NPROC" \
    scripts/run_trainable_baselines.py train \
    --config "$CONFIG" \
    --contexts "$CONTEXTS" \
    --train-file "outputs/icr_full/splits/baseline_vector_train.jsonl" \
    --pools-file "outputs/icr_full/splits/baseline_fewshot_pools.json" \
    --output-dir "$ADAPTER_DIR" \
    --methods live m2iv \
    --train-rows-per-dataset "$VECTOR_ROWS" \
    --epochs "$VECTOR_EPOCHS" \
    --batch-size-per-rank 1 \
    --lr "$VECTOR_LR" \
    --weight-decay 0.001 \
    --distill-weight 0.25 \
    --temperature 2.0 \
    --reg-weight 0.0001 \
    --max-length "$MAX_LENGTH" \
    2>&1 | tee "$LOG_ROOT/train_live_m2iv.log"

for SEED in 42 43 44; do
  echo "[$(date '+%F %T %z')] eval trainable baselines for $MODEL_NAME seed $SEED"
  CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="$GPU_LIST" \
    "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --standalone --nproc_per_node="$NPROC" \
      scripts/run_trainable_baselines.py eval \
      --config "$CONFIG" \
      --contexts "$CONTEXTS" \
      --adapter-dir "$ADAPTER_DIR" \
      --eval-file "outputs/icr_full/splits/eval_seed${SEED}.jsonl" \
      --output "$EVAL_ROOT/seed${SEED}" \
      --methods i2cl live m2iv \
      --max-length "$MAX_LENGTH" \
      2>&1 | tee "$LOG_ROOT/eval_seed${SEED}.log"
done

"${PYTHON:-$ROOT/.venv/bin/python}" -m icr_repro.eval.aggregate \
  --pred-dir "$EVAL_ROOT" \
  --output "$EVAL_ROOT/summary.csv" \
  2>&1 | tee "$LOG_ROOT/aggregate.log"

echo "[$(date '+%F %T %z')] done trainable baselines for $MODEL_NAME"
