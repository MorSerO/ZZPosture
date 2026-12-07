#!/usr/bin/env bash
set -euo pipefail
site_root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$site_root"
base_python="${1:-/mnt/d/conda_envs/metrabs-gpu/bin/python}"
export PIP_NO_CACHE_DIR=1 PYTHONUTF8=1 TMPDIR="$site_root/.install-tmp"
mkdir -p "$TMPDIR"
"$base_python" -c 'import sys; assert sys.version_info[:2]==(3,11)'
if [ ! -x .envs/onnx/bin/python ]; then "$base_python" -m venv --system-site-packages .envs/onnx; fi
.envs/onnx/bin/python -m pip install -r requirements-local-onnx.txt
.envs/onnx/bin/python -c 'import onnxruntime as ort; assert "CUDAExecutionProvider" in ort.get_available_providers(); print("ONNX CUDA provider is available")'
echo 'Local ONNX environment prepared. Existing base packages were not modified.'
