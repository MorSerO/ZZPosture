"""Run with: python -m pose_benchmark.benchmark --help"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .data_metrics import CocoData, MetricAccumulator, draw_pose, evaluate_coco, read_image
from .download import ensure_model, sha256, write_json
from .inference import PoseSession, prepare_input
from .runtime import check_environment, gpu_info

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_COCO = PROJECT / "已有模型测试" / "COCO2017"


def parser():
    p = argparse.ArgumentParser(description="COCO17 GT-box pose precision/speed comparison")
    p.add_argument("command", choices=["check", "download", "prepare", "run"], nargs="?", default="run")
    p.add_argument("--manifest", type=Path, default=HERE / "models.json")
    p.add_argument("--models", nargs="+", default=["all"], help="Model IDs from models.json, or all")
    p.add_argument("--images", type=int, default=1000, help="Distinct labelled images; all models share this sample")
    p.add_argument("--seed", type=int, default=20261030)
    p.add_argument("--annotations", type=Path, default=DEFAULT_COCO / "annotations_trainval2017/annotations/person_keypoints_val2017.json")
    p.add_argument("--image-dir", type=Path, default=DEFAULT_COCO / "val2017/val2017")
    p.add_argument("--sample", type=Path, help="Persistent sample manifest; never silently regenerated")
    p.add_argument("--weights", type=Path, default=HERE / "weights")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--pilot", type=int, default=0, help="Run only the first N sampled images and estimate the full run")
    p.add_argument("--visualizations", type=int, default=12, help="Fixed number of image overlays per model")
    p.add_argument("--offline", action="store_true", help="Never attempt weight downloads")
    p.add_argument("--overwrite", action="store_true", help="Recompute existing model results")
    return p


def load_specs(args):
    specs = json.loads(args.manifest.read_text(encoding="utf-8"))["models"]
    if args.models != ["all"]:
        unknown = set(args.models) - {m["id"] for m in specs}
        if unknown:
            raise ValueError(f"Unknown models: {sorted(unknown)}")
        specs = [m for m in specs if m["id"] in args.models]
    return specs


def source_hash():
    digest = hashlib.sha256()
    for file in sorted(HERE.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def benchmark_one(args, spec, model_path, lock, data, sample, ids, output):
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "result.json"
    protocol = {"image_ids": ids, "annotation_sha256": sample["annotation_sha256"],
                "weight_sha256": lock.get("package_sha256", lock["sha256"]), "spec": spec, "device": args.device,
                "threads": args.threads, "warmup": args.warmup, "source_sha256": source_hash(),
                "bbox": "GT xywh, aspect correction, padding 1.25", "batch_size": 1,
                "flip_test": False, "precision": "FP32, TF32 disabled",
                "pck": "Euclidean error <= threshold * original GT bbox diagonal; GT v>0",
                "scoring": "mean nonnegative keypoint response, GT bbox score=1; no NMS"}
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if result_path.exists() and not args.overwrite:
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("signature") != signature:
            raise RuntimeError(f"Existing result uses different code/protocol: {output}. Use --overwrite or another --output.")
        if old.get("status") == "complete":
            print(f"REUSE {spec['id']}", flush=True)
            return old
    started = perf_counter()
    session = PoseSession(model_path, spec, args.device, output / "profile", args.threads)
    first = ids[0]
    image = read_image(data.image_path(first))
    tensor, _, _, _ = prepare_input(image, data.by_image[first][0]["bbox"], spec, session.color)
    t = perf_counter()
    print(f"GPU_PROBE {spec['id']} (first CUDA/cuDNN call can take longer)", flush=True)
    session.execute(tensor)
    provider_check = session.finish_provider_check()  # Profiling stops before measured inference.
    probe_seconds = perf_counter() - t
    t = perf_counter()
    for _ in range(args.warmup):
        session.execute(tensor)
    warmup_seconds = perf_counter() - t
    metrics = MetricAccumulator()
    predictions, rows = [], []
    image_timings = []
    io_seconds = visualization_seconds = 0.
    count = sum(len(data.by_image[i]) for i in ids)
    loop_start = perf_counter()
    with tqdm(total=count, desc=spec["id"], unit="person", mininterval=2) as progress:
        for image_no, image_id in enumerate(ids):
            image_start = perf_counter()
            image = read_image(data.image_path(image_id))
            io_seconds += perf_counter() - image_start
            expected = data.images[image_id]
            if image.shape[:2] != (expected["height"], expected["width"]):
                raise ValueError(f"Image dimensions differ from annotation: {image_id}")
            overlay = image.copy() if image_no < args.visualizations else None
            for ann in data.by_image[image_id]:
                xy, scores, timings = session.predict(image, ann["bbox"])
                detail = metrics.add(ann, xy)
                rows.append({"image_id": image_id, "annotation_id": ann["id"], **detail, **timings})
                triples = np.column_stack([xy, np.maximum(scores, 0)])
                predictions.append({"image_id": image_id, "category_id": data.category_id,
                                    "keypoints": triples.flatten().astype(float).tolist(),
                                    "score": float(np.maximum(scores, 0).mean())})
                if overlay is not None:
                    v0 = perf_counter()
                    overlay = draw_pose(overlay, ann["keypoints"], xy, scores,
                                        f"{spec['id']} GT=green Pred=orange")
                    visualization_seconds += perf_counter() - v0
                progress.update(1)
            image_timings.append((perf_counter() - image_start) * 1000)
            if overlay is not None:
                v0 = perf_counter()
                dest = output / "visualizations" / expected["file_name"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode(".jpg", overlay)
                if not ok:
                    raise IOError(f"Cannot encode visualization {dest}")
                encoded.tofile(str(dest))
                visualization_seconds += perf_counter() - v0
    loop_seconds = perf_counter() - loop_start
    if metrics.persons != count:
        raise AssertionError("An annotated person was lost")
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "per_instance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics.per_joint()).to_csv(output / "per_joint.csv", index=False, encoding="utf-8-sig")
    write_json(output / "predictions.coco.json", predictions)
    t = perf_counter()
    coco_scores = evaluate_coco(data.subset(ids), predictions, output / "coco_eval.txt")
    eval_seconds = perf_counter() - t
    summary = {"model_id": spec["id"], "model": spec["label"], "family": spec["family"],
               "device": args.device, "images": len(ids), **metrics.summary(), **coco_scores,
               "mean_inference_ms": float(frame.inference_ms.mean()),
               "p95_inference_ms": float(frame.inference_ms.quantile(.95)),
               "mean_pose_pipeline_ms": float(frame.total_ms.mean()),
               "p95_pose_pipeline_ms": float(frame.total_ms.quantile(.95)),
               "pose_pipeline_persons_per_second": float(1000 / frame.total_ms.mean()),
               "mean_image_processing_ms": float(np.mean(image_timings)),
               "image_read_seconds": io_seconds, "loop_seconds": loop_seconds,
               "visualization_seconds": visualization_seconds, "session_load_seconds": session.load_seconds,
               "warmup_seconds": warmup_seconds, "coco_eval_seconds": eval_seconds,
               "provider_probe_seconds": probe_seconds,
               "weight_MiB": lock["bytes"] / 1024**2}
    target_persons = sample["num_persons"]
    estimated = (session.load_seconds + probe_seconds + warmup_seconds +
                 (loop_seconds - visualization_seconds) * target_persons / count +
                 visualization_seconds + eval_seconds * sample["num_images"] / len(ids))
    summary["estimated_full_sample_seconds"] = estimated
    summary["measured_model_wall_seconds"] = perf_counter() - started
    result = {"status": "complete", "signature": signature,
              "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "summary": summary,
              "protocol": protocol, "weight": lock, "provider_check": provider_check,
              "session_inputs": [{"name": v.name, "shape": v.shape, "type": v.type}
                                 for v in session.session.get_inputs()],
              "session_outputs": [{"name": v.name, "shape": v.shape, "type": v.type}
                                  for v in session.session.get_outputs()]}
    write_json(result_path, result)
    print(f"DONE {spec['id']}: PCK@.05={summary['pck_bboxdiag_005_pct']:.2f}%, "
          f"AP={summary['coco_AP_pct']:.2f}%, inference={summary['mean_inference_ms']:.2f} ms/person", flush=True)
    del session, image, tensor
    gc.collect()
    return result


def report(results, failures, sample, args, output):
    successful = [r["summary"] for r in results]
    if not successful:
        return
    frame = pd.DataFrame(successful)
    frame.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    write_json(output / "summary.json", {"models": results, "failed_models": failures,
               "target_sample": sample, "gpu": gpu_info()})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for row in successful:
        color = "#1769aa" if row["family"] == "rtmpose" else "#dd6600"
        for ax, metric, title in zip(axes, ["pck_bboxdiag_005_pct", "coco_AP_pct"],
                                     ["PCK bbox-diagonal @ 0.05 (%)", "COCO keypoint AP (%) [GT boxes]"]):
            ax.scatter(row["mean_pose_pipeline_ms"], row[metric], c=color, s=50)
            ax.annotate(row["model_id"], (row["mean_pose_pipeline_ms"], row[metric]),
                        xytext=(4, 4), textcoords="offset points", fontsize=7)
            ax.set(xlabel="Mean pose pipeline latency (ms / person)", ylabel=title)
            ax.grid(alpha=.2)
    fig.suptitle(f"{len(successful)} models / {int(frame.iloc[0]['images'])} shared images / FP32")
    fig.savefig(output / "accuracy_speed.png", dpi=180)
    plt.close(fig)
    estimate = float(frame.estimated_full_sample_seconds.sum())
    write_json(output / "runtime_estimate.json", {
        "target_images": sample["num_images"], "target_persons": sample["num_persons"],
        "measured_images_per_model": int(frame.iloc[0]["images"]), "models_measured": len(frame),
        "estimate_seconds": estimate, "practical_range_seconds": [estimate * .75, estimate * 1.5],
        "excludes": ["weight downloads", "environment installation"],
        "method": "Measured model setup + warmup + processing scaled by actual target person count + scaled COCO evaluation"})
    lines = ["# COCO17 模型对照实验结果", "",
             f"目标样本：{sample['num_images']} 张图片，{sample['num_persons']} 个已标注人体。",
             f"本次每模型实际测量 {int(frame.iloc[0]['images'])} 张；完成 {len(frame)} 个模型。", "",
             "主指标 PCK_bboxdiag@0.05：预测与人工点的欧氏距离不超过原始人体框对角线的 5% 的关键点比例。",
             "仅忽略真值 v=0 的点；v=1 遮挡已标注点也参加评测，不按预测置信度删除困难点。", "",
             "COCO AP 使用相同图片、人工人体框、17 点与官方 COCOeval。它是 GT-box 条件下的结果，不能直接与带检测器或 flip test 的论文 AP 对比。",
             "速度按每个人体实例计；pose pipeline 包含裁剪/归一化、同步推理（含输入输出传输）和解码，不包含磁盘读取和绘图。不是多人视频的 FPS。", "",
             "所有模型使用同一图像清单、batch=1、FP32、无 flip test。各模型按训练配套方式预处理；RTMPose 为 SimCC，ViTPose++ 为热力图与 UDP/DARK。",
             "ViTPose++ 与原始 ViTPose 有区别，训练数据也不同于 RTMPose。此实验比较公开预训练版本的实际效果，不单独归因于模型架构。", "",
             "| Model | PCK@.05 % | COCO AP % | Mean inference ms/person | Mean pipeline ms/person | P95 pipeline ms/person |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in successful:
        lines.append(f"| {r['model']} | {r['pck_bboxdiag_005_pct']:.2f} | {r['coco_AP_pct']:.2f} | "
                     f"{r['mean_inference_ms']:.2f} | {r['mean_pose_pipeline_ms']:.2f} | {r['p95_pose_pipeline_ms']:.2f} |")
    lines += ["", f"按本次实测外推，当前 {len(frame)} 个模型完成目标样本约 {estimate/60:.1f} 分钟；"
              f"预留区间 {estimate*.75/60:.1f}–{estimate*1.5/60:.1f} 分钟，另计权重下载。",
              "受显卡其他任务、功耗模式和温度影响，这不是固定保证。"]
    if failures:
        lines += ["", "未完成的模型不参与排名："] + [f"- {f['model_id']}: {f['error']}" for f in failures]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REPORT {output / 'report.md'}", flush=True)
    print(f"ESTIMATE {sample['num_images']} images / {len(frame)} models: {estimate/60:.1f} min "
          f"(range {estimate*.75/60:.1f}-{estimate*1.5/60:.1f}), excluding downloads", flush=True)


def main(argv=None):
    args = parser().parse_args(argv)
    cache = HERE / ".cache"
    for name in ["matplotlib", "temp"]:
        (cache / name).mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache / "matplotlib")
    os.environ["TEMP"] = str(cache / "temp")
    os.environ["TMP"] = str(cache / "temp")
    cv2.setNumThreads(1)
    if args.command == "check":
        check_environment(args.device)
        return 0
    specs = load_specs(args)
    if args.command == "download":
        for spec in specs:
            ensure_model(spec, args.weights, args.offline)
        return 0
    data = CocoData(args.annotations, args.image_dir)
    sample_path = args.sample or HERE / "samples" / f"coco_{args.images}_seed{args.seed}.json"
    sample = data.sample(sample_path, args.images, args.seed)
    print(f"SAMPLE {sample['num_images']} images / {sample['num_persons']} persons: {sample_path}", flush=True)
    if args.command == "prepare":
        return 0
    if args.pilot < 0 or args.pilot > args.images:
        raise ValueError("--pilot must be between 0 and --images")
    ids = sample["image_ids"][:args.pilot] if args.pilot else sample["image_ids"]
    suffix = "_with_h" if any(m["id"] == "vitpose-plus-h-256" for m in specs) else ""
    output = args.output or HERE / "results" / ((f"pilot_{args.pilot}_of_{args.images}" if args.pilot else f"benchmark_{args.images}") + suffix)
    output.mkdir(parents=True, exist_ok=True)
    environment = check_environment(args.device)
    write_json(output / "environment.json", environment)
    write_json(output / "sample.json", sample)
    results, failures = [], []
    for spec in specs:
        try:
            model_path, lock = ensure_model(spec, args.weights, args.offline)
            results.append(benchmark_one(args, spec, model_path, lock, data, sample, ids, output / spec["id"]))
        except Exception as exc:
            traceback.print_exc()
            failure = {"model_id": spec["id"], "error": str(exc)}
            failures.append(failure)
            write_json(output / spec["id"] / "failure.json", failure)
            print(f"FAILED {spec['id']}: {exc}", flush=True)
        finally:
            gc.collect()
        report(results, failures, sample, args, output)
    if failures:
        print("Some models failed. See failure.json; the program did not silently label them successful.", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
