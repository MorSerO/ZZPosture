#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
export PYTHONPATH="$site_root/code" PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -x .venv/bin/python ]; then echo 'Run bash setup_env.sh first.'; exit 1; fi
.venv/bin/python -m sapiens2_bench logs --follow
