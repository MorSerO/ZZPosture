#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
# Run after preparing and indexing references. Only flash is constructed.
.venv/bin/python -u -B train.py check --model flash --backward
bash run_stage.sh flash warmup --init scratch --epochs 1 --max-samples 5000 --max-updates 50
bash run_stage.sh flash evaluate --init warmup --split val --max-samples 500
bash run_stage.sh flash export --init warmup
