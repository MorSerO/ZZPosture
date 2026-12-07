#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
export PIP_CACHE_DIR="$site_root/.install-cache" TMPDIR="$site_root/.install-tmp" PYTHONUTF8=1 PIP_NO_CACHE_DIR=1
mkdir -p "$TMPDIR"
kind="${1:-student}"
python_bin="${PYTHON_BIN:-}"
if [ -z "$python_bin" ]; then
  if [ -x "$site_root/.venv/bin/python" ]; then python_bin="$site_root/.venv/bin/python"
  elif command -v python3.11 >/dev/null 2>&1; then python_bin="$(command -v python3.11)"
  else python_bin=python3
  fi
fi
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3,11), "Use Python 3.11"'
if [ "$kind" = student ]; then
  [ -x .venv/bin/python ] || "$python_bin" -m venv .venv
  .venv/bin/python -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m pip check
elif [ "$kind" = sapiens ]; then
  [ -x .venv/bin/python ] || { echo 'Run bash setup_env.sh student first.'; exit 1; }
  .venv/bin/python -m pip install -r requirements-teacher-sapiens.txt
elif [ "$kind" = onnx ]; then
  [ -x .envs/onnx/bin/python ] || "$python_bin" -m venv .envs/onnx
  .envs/onnx/bin/python -m pip install -r requirements-teacher-onnx.txt
elif [ "$kind" = metrabs ]; then
  [ -x .envs/metrabs/bin/python ] || "$python_bin" -m venv .envs/metrabs
  .envs/metrabs/bin/python -m pip install 'tensorflow[and-cuda]==2.21.0' Pillow==11.3.0
else
  echo 'Choose student, sapiens, onnx or metrabs.'; exit 1
fi
echo 'Installation finished. Check the selected runtime before long runs.'
