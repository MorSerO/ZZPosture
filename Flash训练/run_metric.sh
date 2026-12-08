#!/usr/bin/env bash
# Posture-measure fine-tuning, run from WSL after the main training has finished:
#   bash run_metric.sh tune <name> <metric_weight>     e.g. tune control 0   /   tune metric 0.001
#   bash run_metric.sh resume <name> <metric_weight>   continue a stopped run (same weight)
#   bash run_metric.sh stop <name>                     save and stop after the current step
#   bash run_metric.sh status <name> | watch <name>
#   bash run_metric.sh eval [val|test]                  compare main best weights and all runs
# Kept separate from run.sh so the main training can keep using run.sh unchanged.
set -euo pipefail
cd "$(dirname "$0")"
PY="${FLASH_PYTHON:-/mnt/d/Personal Documents/2026个人项目/本地教师标注/.venv/bin/python}"
gpu_busy() { pgrep -f -- "-m flash (train|resume|metric-tune|metric-eval|eval|compare|quality|calibrate|bench)" || true; }
cmd="${1:-}"; name="${2:-}"; weight="${3:-}"
case "$cmd" in
  tune|resume)
    [ -n "$name" ] && [ -n "$weight" ] || { sed -n 2,7p "$0"; exit 1; }
    if [ -n "$(gpu_busy)" ]; then echo "Another flash job is using the GPU (pid $(gpu_busy | xargs)). Nothing started."; exit 1; fi
    extra=(); [ "$cmd" = resume ] && extra=(--resume)
    mkdir -p work
    "$PY" -u -B -m flash metric-tune --name "$name" --metric-weight "$weight" "${extra[@]}" 2>&1 | tee -i -a work/console_metric.log ;;
  stop)
    [ -n "$name" ] || { echo "Usage: bash run_metric.sh stop <name>"; exit 1; }
    touch "work/metric_tune/$name/STOP"; echo "Stop requested for $name." ;;
  status)
    d="work/metric_tune/$name"; [ -d "$d" ] || { echo "No run named $name."; exit 1; }
    grep '"event": "Training"' "$d/train.log" | tail -n 1 | cut -c1-300 || true
    grep -E '"event": "(Validation|New best weights|Checkpoint saved|Fine-tuning finished)"' "$d/train.log" | tail -n 4 | cut -c1-300 || true ;;
  watch)
    exec tail -n 40 -F "work/metric_tune/$name/train.log" ;;
  eval)
    if [ -n "$(gpu_busy)" ]; then echo "Another flash job is using the GPU. Run eval when it has finished."; exit 1; fi
    exec "$PY" -u -B -m flash metric-eval --role "${name:-val}" ;;
  *)
    sed -n 2,7p "$0" ;;
esac
