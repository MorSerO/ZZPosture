#!/usr/bin/env bash
set -euo pipefail
PYTHON_PATH="$1"
shift
SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$PYTHON_PATH" ]]; then
    echo "Configured Linux Python is missing; follow the environment installation guide."
    exit 2
fi
NVIDIA_ROOT="$("$PYTHON_PATH" -c 'import sysconfig; print(sysconfig.get_path("purelib")+"/nvidia")')"
NVIDIA_LIBS="$("$PYTHON_PATH" -c 'import glob,sysconfig; print(":".join(glob.glob(sysconfig.get_path("purelib")+"/nvidia/*/lib")))')"
ENV_LIB="$(dirname -- "$(dirname -- "$PYTHON_PATH")")/lib"
export LD_LIBRARY_PATH="$ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -d /usr/lib/wsl/lib ]]; then export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LD_LIBRARY_PATH"; fi
if [[ -n "$NVIDIA_LIBS" ]]; then export LD_LIBRARY_PATH="$NVIDIA_LIBS:$LD_LIBRARY_PATH"; fi
if [[ -d "$NVIDIA_ROOT/cuda_nvcc/bin" ]]; then export PATH="$NVIDIA_ROOT/cuda_nvcc/bin:$PATH"; fi
if [[ -f "$NVIDIA_ROOT/cuda_nvcc/nvvm/libdevice/libdevice.10.bc" && "${XLA_FLAGS:-}" != *xla_gpu_cuda_data_dir* ]]; then
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$NVIDIA_ROOT/cuda_nvcc"
fi
export PYTHONDONTWRITEBYTECODE=1
cd -- "$SCRIPT_ROOT/实验程序"
if [[ "${1:-}" == check || "${1:-}" == run ]]; then
    "$PYTHON_PATH" -u -m metrabs_bench.dependencies --gpu
fi
exec "$PYTHON_PATH" -u -m metrabs_bench.benchmark "$@"
