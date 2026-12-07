#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
endpoint="${HF_ENDPOINT:-https://huggingface.co}"
for teacher in dwpose-l-384 rtmw-l-384 vitpose-plus-h-133 sapiens2-5b; do
  .venv/bin/python -u -B cloud/download_teacher.py --teacher "$teacher" --hf-endpoint "$endpoint"
  .venv/bin/python -u -B train.py label --teacher "$teacher" --probe 5
  .venv/bin/python -u -B train.py label --teacher "$teacher"
done
