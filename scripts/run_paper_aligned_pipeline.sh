#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="$ROOT/outputs/icr_paper_aligned"
LOG_DIR="$RUN_ROOT/logs/pipeline"
mkdir -p "$LOG_DIR" "$RUN_ROOT"

export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$ROOT/.cache/huggingface/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$ROOT/.cache/huggingface/transformers}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$ROOT/.cache/modelscope}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVIDIA_TF32_OVERRIDE=0
export PYTHONPATH="$ROOT/src"

ALL_GPUS="${ALL_GPUS:-0,1,2,3,4,5,6,7}"
ALL_NPROC="${ALL_NPROC:-8}"
LLAMA_GPUS="${LLAMA_GPUS:-0,1,2,3}"
QWEN_GPUS="${QWEN_GPUS:-4,5,6,7}"
NPROC_PER_MODEL="${NPROC_PER_MODEL:-4}"
LLAMA_PORT="${LLAMA_PORT:-29540}"
QWEN_PORT="${QWEN_PORT:-29530}"

cd "$ROOT"
exec > >(tee -a "$LOG_DIR/pipeline.log") 2>&1

log() {
  echo "[$(date '+%F %T %z')] $*"
}

run_step() {
  local name="$1"
  shift
  log "START $name"
  "$@"
  log "DONE $name"
}

log "paper-aligned rerun root=$RUN_ROOT"
df -h "$ROOT"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits

run_step audit_llama \
  "${PYTHON:-$ROOT/.venv/bin/python}" scripts/audit_prompt_lengths.py \
  --model-path models/Llama-2-7b-ms \
  --output "$RUN_ROOT/prompt_length_audit_llama2_7b.json"

run_step audit_qwen \
  "${PYTHON:-$ROOT/.venv/bin/python}" scripts/audit_prompt_lengths.py \
  --model-path models/Qwen2.5-7B \
  --output "$RUN_ROOT/prompt_length_audit_qwen2_5_7b.json"

run_step extract_llama \
  env CUDA_VISIBLE_DEVICES="$ALL_GPUS" "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --nproc_per_node="$ALL_NPROC" \
  -m icr_repro.pids.extract_qk \
  --model-name llama2_7b \
  --model-path models/Llama-2-7b-ms \
  --prompts outputs/icr_full/splits/pid_prompts.jsonl \
  --output "$RUN_ROOT/pids/llama2_7b/raw_qk" \
  --max-length 2048

run_step pca_llama \
  "${PYTHON:-$ROOT/.venv/bin/python}" -m icr_repro.pids.fit_pca \
  --raw-dir "$RUN_ROOT/pids/llama2_7b/raw_qk" \
  --output "$RUN_ROOT/pids/llama2_7b/pca_rank8" \
  --layers 32 --rank 8

run_step extract_qwen \
  env CUDA_VISIBLE_DEVICES="$ALL_GPUS" "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --nproc_per_node="$ALL_NPROC" \
  -m icr_repro.pids.extract_qk \
  --model-name qwen2_5_7b \
  --model-path models/Qwen2.5-7B \
  --prompts outputs/icr_full/splits/pid_prompts.jsonl \
  --output "$RUN_ROOT/pids/qwen2_5_7b/raw_qk" \
  --max-length 2048

run_step pca_qwen \
  "${PYTHON:-$ROOT/.venv/bin/python}" -m icr_repro.pids.fit_pca \
  --raw-dir "$RUN_ROOT/pids/qwen2_5_7b/raw_qk" \
  --output "$RUN_ROOT/pids/qwen2_5_7b/pca_rank8" \
  --layers 28 --rank 8

log "START train_llama_and_qwen"
env CUDA_VISIBLE_DEVICES="$LLAMA_GPUS" "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --nproc_per_node="$NPROC_PER_MODEL" --master_port "$LLAMA_PORT" \
  -m icr_repro.router.train \
  --config configs/llama2_7b_icr_aligned.yaml \
  > "$LOG_DIR/train_llama2_7b.log" 2>&1 &
PID_LLAMA=$!

env CUDA_VISIBLE_DEVICES="$QWEN_GPUS" "${TORCHRUN:-$ROOT/.venv/bin/torchrun}" --nproc_per_node="$NPROC_PER_MODEL" --master_port "$QWEN_PORT" \
  -m icr_repro.router.train \
  --config configs/qwen2_5_7b_icr_aligned.yaml \
  > "$LOG_DIR/train_qwen2_5_7b.log" 2>&1 &
PID_QWEN=$!

set +e
wait "$PID_LLAMA"
STATUS_LLAMA=$?
wait "$PID_QWEN"
STATUS_QWEN=$?
set -e
if [[ "$STATUS_LLAMA" -ne 0 || "$STATUS_QWEN" -ne 0 ]]; then
  log "FAILED train_llama_and_qwen llama_status=$STATUS_LLAMA qwen_status=$STATUS_QWEN"
  exit 1
fi
log "DONE train_llama_and_qwen"

log "START eval_llama_and_qwen"
NPROC_PER_MODEL="$NPROC_PER_MODEL" bash scripts/run_eval_queue.sh llama2_7b "$LLAMA_GPUS" "$LLAMA_PORT" configs/llama2_7b_eval_aligned.yaml "$RUN_ROOT" &
PID_EVAL_LLAMA=$!
NPROC_PER_MODEL="$NPROC_PER_MODEL" bash scripts/run_eval_queue.sh qwen2_5_7b "$QWEN_GPUS" "$QWEN_PORT" configs/qwen2_5_7b_eval_aligned.yaml "$RUN_ROOT" &
PID_EVAL_QWEN=$!

set +e
wait "$PID_EVAL_LLAMA"
STATUS_EVAL_LLAMA=$?
wait "$PID_EVAL_QWEN"
STATUS_EVAL_QWEN=$?
set -e
if [[ "$STATUS_EVAL_LLAMA" -ne 0 || "$STATUS_EVAL_QWEN" -ne 0 ]]; then
  log "FAILED eval_llama_and_qwen llama_status=$STATUS_EVAL_LLAMA qwen_status=$STATUS_EVAL_QWEN"
  exit 1
fi
log "DONE eval_llama_and_qwen"

log "paper-aligned rerun complete"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits
