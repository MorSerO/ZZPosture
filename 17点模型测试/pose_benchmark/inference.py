"""COCO17 geometry and decoding; convention follows each export's config.

References: OpenMMLab MMPose (Apache-2.0), UDP/DARK heatmap decoding,
and the deployment metadata bundled with the OpenMMLab ONNX exports.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .runtime import load_runtime

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def crop_transform(bbox, size, udp=False, padding=1.25):
    x, y, w, h = map(float, bbox)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid box {bbox}")
    center = np.array([x + w / 2, y + h / 2], np.float32)
    aspect = size[0] / size[1]
    w, h = max(w, h * aspect), max(h, w / aspect)
    scale = np.array([w, h], np.float32) * padding
    extent = np.array(size, np.float32) - (1 if udp else 0)
    factor = extent / scale
    matrix = np.array([[factor[0], 0, extent[0] / 2 - center[0] * factor[0]],
                       [0, factor[1], extent[1] / 2 - center[1] * factor[1]]], np.float32)
    return matrix, center, scale


def prepare_input(image, bbox, spec, color="rgb"):
    size = spec["input_size"]
    matrix, center, scale = crop_transform(bbox, size, udp=spec["family"] == "vitpose")
    crop = cv2.warpAffine(image, matrix, tuple(size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if color == "rgb":
        crop = crop[:, :, ::-1]
    tensor = np.ascontiguousarray(((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None])
    return tensor, matrix, center, scale


def dark_udp(heatmaps, kernel=11):
    """Refine peaks using derivatives of a blurred log heatmap (DARK/UDP)."""
    n, k, h, w = heatmaps.shape
    flattened = heatmaps.reshape(n, k, -1)
    indices = flattened.argmax(axis=2)
    scores = flattened.max(axis=2)
    coords = np.stack((indices % w, indices // w), axis=-1).astype(np.float32)
    # Independent buffers: do not mutate the runtime's raw outputs.
    for i in range(n):
        for j in range(k):
            logmap = cv2.GaussianBlur(heatmaps[i, j], (kernel, kernel), 0)
            logmap = np.log(np.clip(logmap, .001, 50))
            p = np.pad(logmap, 1, mode="edge")
            x, y = coords[i, j].astype(int) + 1
            c = p[y, x]
            dx = .5 * (p[y, x + 1] - p[y, x - 1])
            dy = .5 * (p[y + 1, x] - p[y - 1, x])
            dxx = p[y, x + 1] - 2 * c + p[y, x - 1]
            dyy = p[y + 1, x] - 2 * c + p[y - 1, x]
            dxy = .5 * (p[y + 1, x + 1] - p[y, x + 1] - p[y + 1, x] +
                         2 * c - p[y, x - 1] - p[y - 1, x] + p[y - 1, x - 1])
            hessian = np.array([[dxx, dxy], [dxy, dyy]], np.float64)
            hessian += np.eye(2) * np.finfo(np.float32).eps
            try:
                coords[i, j] -= np.linalg.solve(hessian, [dx, dy]).astype(np.float32)
            except np.linalg.LinAlgError:
                pass
    return coords, scores


def decode_outputs(outputs, spec, center, scale):
    if spec["family"] == "rtmpose":
        if len(outputs) != 2 or outputs[0].shape[1] != 17 or outputs[1].shape[1] != 17:
            raise ValueError(f"Expected two COCO17 SimCC outputs, got {[x.shape for x in outputs]}")
        sx, sy = outputs
        coordinates = np.stack((sx.argmax(-1), sy.argmax(-1)), axis=-1).astype(np.float32)
        scores = np.minimum(sx.max(-1), sy.max(-1))
        ratio = sx.shape[-1] / spec["input_size"][0]
        if not np.isclose(ratio, sy.shape[-1] / spec["input_size"][1]):
            raise ValueError("Inconsistent SimCC split ratios")
        coordinates = coordinates / ratio / np.array(spec["input_size"]) * scale + center - scale / 2
    else:
        if len(outputs) != 1 or outputs[0].ndim != 4 or outputs[0].shape[1] != 17:
            raise ValueError(f"Expected a COCO17 heatmap, got {[x.shape for x in outputs]}")
        heatmaps = outputs[0]
        coordinates, scores = dark_udp(heatmaps)
        h, w = heatmaps.shape[-2:]
        coordinates = coordinates / np.array([w - 1, h - 1]) * scale + center - scale / 2
    coordinates = coordinates[0].astype(np.float32)
    scores = scores[0].astype(np.float32)
    if not np.isfinite(coordinates).all() or not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite pose prediction")
    return coordinates, scores


class PoseSession:
    def __init__(self, path, spec, device, profile_dir, threads=4):
        ort = load_runtime()
        self.spec = spec
        self.color = spec.get("color", "rgb")
        # Deployment metadata takes precedence over a generic example script.
        pipeline = Path(path).parent / "pipeline.json"
        if pipeline.exists():
            meta = json.loads(pipeline.read_text(encoding="utf-8"))
            for task in meta.get("pipeline", {}).get("tasks", []):
                for transform in task.get("transforms", []):
                    if transform.get("type") == "Normalize":
                        self.color = "rgb" if transform.get("to_rgb", False) else "bgr"
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_profiling = True
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
        options.profile_file_prefix = str(Path(profile_dir) / "provider")
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            providers.insert(0, ("CUDAExecutionProvider", {
                "device_id": 0, "use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC",
                "cudnn_conv_use_max_workspace": "0"}))
        t = perf_counter()
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.session.disable_fallback()
        self.load_seconds = perf_counter() - t
        self.input = self.session.get_inputs()[0]
        if len(self.session.get_inputs()) != 1:
            raise ValueError("This adapter requires one input. Export the desired dataset head first.")
        expected = spec["input_size"][::-1]
        actual = self.input.shape[-2:]
        if any(isinstance(v, int) and v != e for v, e in zip(actual, expected)):
            raise ValueError(f"Input shape mismatch: {actual} versus {expected}")
        self.device = device
        if device == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Requested CUDA but session did not select it; refusing CPU fallback")

    def execute(self, tensor):
        return self.session.run(None, {self.input.name: tensor})

    def finish_provider_check(self):
        path = Path(self.session.end_profiling())
        events = json.loads(path.read_text(encoding="utf-8"))
        counts = {}
        heavy_cpu = []
        for event in events:
            args = event.get("args", {})
            provider = args.get("provider")
            if provider:
                counts[provider] = counts.get(provider, 0) + 1
                if provider == "CPUExecutionProvider" and args.get("op_name") in {
                    "Conv", "FusedConv", "MatMul", "FusedMatMul", "Gemm", "Attention"}:
                    heavy_cpu.append(event.get("name"))
        if self.device == "cuda" and (not counts.get("CUDAExecutionProvider") or heavy_cpu):
            raise RuntimeError(f"CUDA execution validation failed: {counts}; CPU compute={heavy_cpu}")
        return {"profile_file": str(path), "node_execution_counts": counts,
                "heavy_cpu_nodes": heavy_cpu, "color": self.color}

    def predict(self, image, bbox):
        start = perf_counter()
        tensor, _, center, scale = prepare_input(image, bbox, self.spec, self.color)
        t1 = perf_counter()
        raw = self.execute(tensor)  # NumPy outputs wait for device-to-host transfer.
        t2 = perf_counter()
        xy, scores = decode_outputs(raw, self.spec, center, scale)
        end = perf_counter()
        return xy, scores, {"preprocess_ms": (t1 - start) * 1000,
                            "inference_ms": (t2 - t1) * 1000,
                            "decode_ms": (end - t2) * 1000,
                            "total_ms": (end - start) * 1000}
