#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 MODEL_NAME GPU_IDS MASTER_PORT CONFIG [RUN_ROOT]" >&2
  exit 2
fi

MODEL_NAME="$1"
GPU_IDS="$2"
MASTER_PORT="$3"
CONFIG="$4"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${5:-$ROOT/outputs/icr_full}"
SEEDS=(42 43 44)
LOG_DIR="$RUN_ROOT/logs/eval"
OUT_ROOT="$RUN_ROOT/eval/$MODEL_NAME"
QUEUE_LOG="$LOG_DIR/${MODEL_NAME}_queue.log"

mkdir -p "$LOG_DIR" "$OUT_ROOT"
cd "$ROOT"

exec > >(tee -a "$QUEUE_LOG") 2>&1

echo "[$(date '+%F %T %z')] start eval queue model=$MODEL_NAME gpus=$GPU_IDS port=$MASTER_PORT config=$CONFIG"

for SEED in "${SEEDS[@]}"; do
  EVAL_FILE="$ROOT/outputs/icr_full/splits/eval_seed${SEED}.jsonl"
  OUT_DIR="$OUT_ROOT/seed${SEED}"
  SEED_LOG="$LOG_DIR/${MODEL_NAME}_seed${SEED}.log"
  mkdir -p "$OUT_DIR"
  echo "[$(date '+%F %T %z')] start seed=$SEED eval_file=$EVAL_FILE output=$OUT_DIR"
  env \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES="$GPU_IDS" \
    "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" \
      --nproc_per_node="${NPROC_PER_MODEL:-4}" \
      --master_port="$MASTER_PORT" \
      -m icr_repro.eval.run_eval \
      --config "$CONFIG" \
      --methods zero_shot few_shot icr \
      --eval-file "$EVAL_FILE" \
      --output "$OUT_DIR" \
      > "$SEED_LOG" 2>&1
  echo "[$(date '+%F %T %z')] finished seed=$SEED"
done

echo "[$(date '+%F %T %z')] aggregating model=$MODEL_NAME"
"${PYTHON:-$ROOT/.venv/bin/python}" -m icr_repro.eval.aggregate \
  --pred-dir "$OUT_ROOT" \
  --output "$OUT_ROOT/summary.csv"

echo "[$(date '+%F %T %z')] completed eval queue model=$MODEL_NAME"
