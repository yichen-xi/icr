#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INTERVAL="${1:-120}"
RUN_ROOT="${2:-$ROOT/outputs/icr_full}"
LOG_DIR="$RUN_ROOT/logs"
WATCHDOG_LOG="$LOG_DIR/watchdog.log"

mkdir -p "$LOG_DIR"
shopt -s nullglob

while true; do
  {
    echo "===== $(date '+%F %T %z') ====="
    echo "[run_root] $RUN_ROOT"
    echo "[tmux]"
    tmux ls 2>/dev/null | grep -E 'icr_eval_|icr_watchdog|icr_aligned|icr_paper_aligned' || true

    echo "[gpu]"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true

    echo "[queue]"
    for f in "$LOG_DIR"/eval/*_queue.log; do
      echo "--- $f"
      tail -n 8 "$f" 2>/dev/null || true
    done

    echo "[seed progress]"
    for f in "$LOG_DIR"/eval/*_seed*.log; do
      echo "--- $f"
      tail -c 2000 "$f" 2>/dev/null | tr '\r' '\n' | grep -E '[0-9]+%|Traceback|ERROR|finished|Saved' | tail -n 6 || true
    done

    echo "[prediction files]"
    find "$RUN_ROOT/eval" -type f -name 'predictions_rank*.jsonl' -printf '%p %s bytes\n' 2>/dev/null | sort || true
    echo
  } >> "$WATCHDOG_LOG"

  sleep "$INTERVAL"
done
