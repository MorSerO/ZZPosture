#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
variant="${1:?Choose flash or max}"
stage="${2:?Choose a stage}"
shift 2
exec .venv/bin/python -u -B train.py "$stage" --model "$variant" "$@"
