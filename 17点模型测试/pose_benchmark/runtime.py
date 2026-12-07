"""Windows CUDA DLL loading and execution checks. No package installation."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

_DLL_HANDLES = []


def load_runtime():
    cache = Path(__file__).resolve().parent / ".cache" / "cuda"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_CACHE_PATH"] = str(cache)
    # cuDNN itself dynamically loads engine DLLs. preload_dlls alone may not
    # make these discoverable by its LoadLibrary calls on Windows.
    if os.name == "nt" and not _DLL_HANDLES:
        nv = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
        directories = sorted({str(p.parent) for p in nv.rglob("*.dll")})
        for directory in directories:
            _DLL_HANDLES.append(os.add_dll_directory(directory))
        os.environ["PATH"] = os.pathsep.join(directories + [os.environ.get("PATH", "")])
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    return ort


def gpu_info():
    try:
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        p = subprocess.run([
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader"], capture_output=True, text=True,
            timeout=10, creationflags=creationflags)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def check_environment(device="cuda"):
    import cv2
    import onnx
    from onnx import TensorProto, helper
    from pycocotools.cocoeval import COCOeval  # noqa: F401
    ort = load_runtime()
    if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider is unavailable. Check the activated environment.")
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 6, 6])
    w = helper.make_tensor("w", TensorProto.FLOAT, [1, 1, 3, 3], [1.] * 9)
    graph = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"])],
                              "cuda_conv_check", [x], [y], [w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    options = ort.SessionOptions()
    if device == "cuda":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                   providers=[provider])
    session.disable_fallback()
    actual = session.run(None, {"x": np.ones((1, 1, 8, 8), np.float32)})[0]
    np.testing.assert_allclose(actual, 9.)
    result = {"python": sys.executable, "python_version": platform.python_version(),
              "platform": platform.platform(), "onnxruntime": ort.__version__,
              "numpy": np.__version__, "opencv": cv2.__version__, "onnx": onnx.__version__,
              "providers": session.get_providers(), "gpu": gpu_info(),
              "conv_execution_check": "passed", "device": device}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result
