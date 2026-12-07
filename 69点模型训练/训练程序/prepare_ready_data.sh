#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
exec .venv/bin/python -u -B cloud/prepare_ready_data.py "$@"
