#!/usr/bin/env bash
# Run from WSL:  bash run.sh <command> [options]
#   build-data | bench | train | resume | status | watch | stop | eval | compare
set -euo pipefail
cd "$(dirname "$0")"
PY="${FLASH_PYTHON:-/mnt/d/Personal Documents/2026个人项目/本地教师标注/.venv/bin/python}"
running() { pgrep -f -- "-m flash (train|resume)" || true; }
latest_log() {
  [ -f work/latest_run.json ] || return 1
  echo "work/$(sed -n 's/.*"run": "\(.*\)".*/\1/p' work/latest_run.json)/train.log"
}
case "${1:-}" in
  train|resume)
    # Runs in the foreground: keep this window open. WSL ends background jobs when the launching window closes.
    # Ctrl+C (or "bash run.sh stop" from another window) saves a checkpoint after the current step, then exits.
    if [ -n "$(running)" ]; then echo "Training is already running (pid $(running | xargs)). Nothing started."; exit 1; fi
    mkdir -p work
    "$PY" -u -B -m flash "$@" 2>&1 | tee -i -a work/console.log ;;
  status)
    pids=$(running)
    if [ -n "$pids" ]; then echo "Running: pid $(echo $pids | tr '\n' ' ')"; else echo "Not running."; fi
    if log=$(latest_log) && [ -f "$log" ]; then
      echo "Latest run: $(dirname "$log")"
      grep '"event": "Training"' "$log" | tail -n 1 | cut -c1-300 || true
      grep -E '"event": "(Validation|New best weights|Checkpoint saved|Training finished)"' "$log" | tail -n 4 | cut -c1-300 || true
    fi
    [ -f work/checkpoints/last.pt ] && echo "Checkpoint: work/checkpoints/last.pt ($(date -r work/checkpoints/last.pt '+%Y-%m-%d %H:%M'))" || echo "No checkpoint yet."
    [ -f work/checkpoints/best.json ] && "$PY" -c "import json;b=json.load(open('work/checkpoints/best.json'));v=b['validation'];print('Best weights: epoch',b['epoch'],'PCK@0.05',round(v['all69']['pck05'],2),'body',round(v['body17']['pck05'],2),'foot',round(v['foot6']['pck05'],2),'face EPE',round(v['face38']['epe'],2))" || true ;;
  watch)
    log=$(latest_log) || { echo "No run yet."; exit 1; }
    exec tail -n 40 -F "$log" ;;
  ""|-h|--help)
    sed -n 2,3p "$0" ;;
  *)
    exec "$PY" -u -B -m flash "$@" ;;
esac
