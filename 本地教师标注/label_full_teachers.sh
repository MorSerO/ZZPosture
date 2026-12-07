#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
.venv/bin/python -u -B cloud/full_training_check.py config
.venv/bin/python -u -B cloud/full_training_check.py data
endpoint="${HF_ENDPOINT:-https://huggingface.co}"
for teacher in dwpose-l-384 rtmw-l-384 vitpose-plus-h-133 sapiens2-5b metrabs-xl-384; do
  if .venv/bin/python -u -B cloud/full_training_check.py teacher --teacher "$teacher" >/dev/null 2>&1; then
    echo "Verified complete teacher labels: $teacher"
    continue
  fi
  .venv/bin/python -u -B cloud/download_teacher.py --teacher "$teacher" --hf-endpoint "$endpoint"
  .venv/bin/python -u -B teacher_coop.py run --teacher "$teacher"
done
.venv/bin/python -u -B cloud/full_training_check.py teachers
