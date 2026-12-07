#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
mkdir -p .cache/pip .cache/tmp
export PIP_CACHE_DIR="$site_root/.cache/pip" TMPDIR="$site_root/.cache/tmp" PYTHONUTF8=1
site_python="${PYTHON_BIN:-python3}"
"$site_python" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use Python 3.10 to 3.12"'
if [ ! -x .venv/bin/python ]; then "$site_python" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade 'pip==25.3'
.venv/bin/python -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
export PYTHONPATH="$site_root/code" PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m sapiens2_bench check
echo 'Environment and CUDA attention checks passed. Next: bash download_assets.sh'
