"""Audit a completed run and prepare reproducible report data and figures.

This script does not rerun model inference or modify the original results.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output" / "pdf"
FIG = OUT / "figures"
TABLE = OUT / "tables"
AUDIT = OUT / "audit"
os.environ["MPLCONFIGDIR"] = str(ROOT / "pose_benchmark/.cache/matplotlib")

import numpy as np
import pandas as pd
import onnx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pose_benchmark.download import sha256
from pose_benchmark.benchmark import source_hash

RUN = ROOT / "pose_benchmark/results/benchmark_1000_with_h"
JOINTS_CN = ["鼻", "左眼", "右眼", "左耳", "右耳", "左肩", "右肩", "左肘", "右肘",
             "左腕", "右腕", "左髋", "右髋", "左膝", "右膝", "左踝", "右踝"]
JOINTS_EN = ["Nose", "L.Eye", "R.Eye", "L.Ear", "R.Ear", "L.Shoulder", "R.Shoulder", "L.Elbow", "R.Elbow",
             "L.Wrist", "R.Wrist", "L.Hip", "R.Hip", "L.Knee", "R.Knee", "L.Ankle", "R.Ankle"]


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def architecture(spec):
    if spec["family"] == "rtmpose":
        grade = spec["id"].split("-")[1]
        factors = {"t": [.167, .375], "s": [.33, .5], "m": [.67, .75], "l": [1., 1.], "x": [1.33, 1.25]}
        return {"backbone": "CSPNeXt + RTMCCHead", "depth_factor": factors[grade][0],
                "width_factor": factors[grade][1], "encoder_layers": None, "embedding_dim": None,
                "heads": None, "architecture_brief": f"CSPNeXt d={factors[grade][0]:g}, w={factors[grade][1]:g}"}
    grade = spec["id"].split("-")[2]
    label = {"s": "small", "b": "base", "l": "large", "h": "huge"}[grade]
    p = ROOT / "已有模型测试/ViTPose/configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco" / f"vitPose+_{label}_coco+aic+mpii+ap10k+apt36k+wholebody_256x192_udp.py"
    text = p.read_text(encoding="utf-8")
    values = {k: int(re.search(rf"\b{k}\s*=\s*(\d+)", text).group(1)) for k in ["embed_dim", "depth", "num_heads"]}
    return {"backbone": "ViT/ViTPose++ COCO head", "depth_factor": None, "width_factor": None,
            "encoder_layers": values["depth"], "embedding_dim": values["embed_dim"], "heads": values["num_heads"],
            "architecture_brief": f"ViT {values['depth']}层 / D={values['embed_dim']} / {values['num_heads']}头"}


def deployed_parameters(path):
    model = onnx.load(str(path), load_external_data=False)
    floats = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16}
    counts = {"float_initializer_elements": 0, "other_initializer_elements": 0,
              "initializer_tensors": len(model.graph.initializer), "external_tensors": 0}
    dtypes = {}
    for tensor in model.graph.initializer:
        elements = math.prod(tensor.dims)
        key = "float_initializer_elements" if tensor.data_type in floats else "other_initializer_elements"
        counts[key] += elements
        dtype = onnx.TensorProto.DataType.Name(tensor.data_type)
        dtypes[dtype] = dtypes.get(dtype, 0) + elements
        counts["external_tensors"] += int(tensor.data_location == onnx.TensorProto.EXTERNAL)
    counts["initializer_dtypes"] = dtypes
    del model
    gc.collect()
    return counts


def is_pareto(values, times):
    return np.array([not np.any((times <= times[i]) & (values >= values[i]) &
                               ((times < times[i]) | (values > values[i]))) for i in range(len(values))])


def main():
    for folder in [OUT, FIG, TABLE, AUDIT]:
        folder.mkdir(parents=True, exist_ok=True)
    run = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    assert len(run["models"]) == 11 and not run["failed_models"]
    sample = run["target_sample"]
    ann_path = Path(sample["annotation_path"])
    # The sample file is historical: accept the current project location if renamed.
    if not ann_path.exists():
        ann_path = ROOT / "已有模型测试/COCO2017/annotations_trainval2017/annotations/person_keypoints_val2017.json"
    assert sha256(ann_path) == sample["annotation_sha256"]
    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    anns = {a["id"]: a for a in raw["annotations"]}
    img_ids = sample["image_ids"]
    assert len(img_ids) == len(set(img_ids)) == 1000
    chosen = set(img_ids)
    subset = {"info": raw.get("info", {}), "images": [im for im in raw["images"] if im["id"] in chosen],
              "annotations": [a for a in raw["annotations"] if a["image_id"] in chosen], "categories": raw["categories"]}
    ref_pairs = None
    summaries, error_sets, timings, image_corrects, audit_rows = [], [], [], [], []
    per_joint_rows = []
    expected_points = None
    image_labels = None
    models = run["models"]
    for number, result in enumerate(models, 1):
        summary = dict(result["summary"])
        mid, spec = summary["model_id"], result["protocol"]["spec"]
        folder = RUN / mid
        original = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        assert original == result and result["status"] == "complete"
        assert result["protocol"]["image_ids"] == img_ids
        assert result["protocol"]["source_sha256"] == source_hash()
        assert result["protocol"]["device"] == "cuda"
        assert result["provider_check"]["node_execution_counts"].get("CUDAExecutionProvider", 0) > 0
        assert not result["provider_check"]["heavy_cpu_nodes"]
        frame = pd.read_csv(folder / "per_instance.csv")
        pairs = list(zip(frame.image_id.astype(int), frame.annotation_id.astype(int)))
        assert len(pairs) == len(set(pairs)) == 2833
        if ref_pairs is None:
            ref_pairs = pairs
        assert pairs == ref_pairs and set(frame.image_id) == chosen
        predictions = json.loads((folder / "predictions.coco.json").read_text(encoding="utf-8"))
        assert len(predictions) == len(frame)
        error_array, visible_array, joint_hits, joint_counts = [], [], np.zeros(17), np.zeros(17)
        correct_by_image, labels_by_image = {}, {}
        total_error, total_norm = 0., 0.
        for i, ((image_id, aid), prediction) in enumerate(zip(pairs, predictions)):
            ann = anns[aid]
            assert ann["image_id"] == image_id == prediction["image_id"]
            truth = np.array(ann["keypoints"], dtype=float).reshape(17, 3)
            pred = np.array(prediction["keypoints"], dtype=float).reshape(17, 3)
            assert np.isfinite(pred).all()
            visible = truth[:, 2] > 0
            distance = np.sqrt(((pred[:, :2] - truth[:, :2]) ** 2).sum(axis=1))
            norm = distance / math.hypot(ann["bbox"][2], ann["bbox"][3])
            hits = visible & (norm <= .05)
            total_error += distance[visible].sum()
            total_norm += norm[visible].sum()
            error_array.append(norm)
            visible_array.append(visible)
            joint_hits += hits
            joint_counts += visible
            correct_by_image[image_id] = correct_by_image.get(image_id, 0) + int(hits.sum())
            labels_by_image[image_id] = labels_by_image.get(image_id, 0) + int(visible.sum())
            assert int(visible.sum()) == int(frame.iloc[i].labelled_keypoints)
        errors = np.array(error_array)
        visible = np.array(visible_array)
        n = int(visible.sum())
        assert n == summary["labelled_keypoints"] == 30584
        assert np.isclose(joint_hits.sum() / n * 100, summary["pck_bboxdiag_005_pct"], atol=1e-8)
        assert np.isclose(np.sum((errors <= .1) & visible) / n * 100, summary["pck_bboxdiag_010_pct"], atol=1e-8)
        assert np.isclose(total_error / n, summary["mean_error_px"], atol=1e-8)
        assert np.isclose(total_norm / n, summary["normalized_mean_error"], atol=1e-8)
        assert np.allclose(frame.total_ms, frame.preprocess_ms + frame.inference_ms + frame.decode_ms, atol=1e-7)
        assert (frame[["preprocess_ms", "inference_ms", "decode_ms", "total_ms"]] > 0).all().all()
        assert np.isclose(frame.inference_ms.mean(), summary["mean_inference_ms"], atol=1e-9)
        assert np.isclose(frame.total_ms.quantile(.95), summary["p95_pose_pipeline_ms"], atol=1e-9)
        with contextlib.redirect_stdout(io.StringIO()) as capture:
            gt = COCO(); gt.dataset = subset; gt.createIndex()
            dt = gt.loadRes(predictions)
            evaluator = COCOeval(gt, dt, "keypoints")
            evaluator.params.imgIds = img_ids
            evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
        (AUDIT / f"{mid}_coco_recheck.txt").write_text(capture.getvalue(), encoding="utf-8")
        assert np.isclose(evaluator.stats[0] * 100, summary["coco_AP_pct"], atol=1e-8)
        assert np.isclose(evaluator.stats[1] * 100, summary["coco_AP50_pct"], atol=1e-8)
        assert np.isclose(evaluator.stats[2] * 100, summary["coco_AP75_pct"], atol=1e-8)
        weight_path = ROOT / "pose_benchmark/weights" / mid / "model.onnx"
        lock = result["weight"]
        assert sha256(weight_path) == lock["sha256"]
        for relative, meta in lock.get("external_files", {}).items():
            external = (weight_path.parent / relative).resolve()
            assert external.is_relative_to(weight_path.parent.resolve())
            assert sha256(external) == meta["sha256"]
        params = deployed_parameters(weight_path)
        summary.update(params)
        summary.update(architecture(spec))
        summary.update({"code": f"M{number:02d}", "short_label": spec["label"].replace(" 256x192", "-256").replace(" 384x288", "-384"),
                        "params_M": params["float_initializer_elements"] / 1e6,
                        "input_width": spec["input_size"][0], "input_height": spec["input_size"][1],
                        "input_NCHW": f"1×3×{spec['input_size'][1]}×{spec['input_size'][0]}",
                        "output_signature": "17×384 + 17×512" if spec["input_size"][1] == 256 else "17×576 + 17×768",
                        "training": spec["training"], "timestamp": result["timestamp"],
                        "weight_sha256": lock.get("package_sha256", lock["sha256"]),
                        "source_sha256": result["protocol"]["source_sha256"],
                        "preprocess_mean_ms": float(frame.preprocess_ms.mean()),
                        "decode_mean_ms": float(frame.decode_ms.mean()), "median_total_ms": float(frame.total_ms.median()),
                        "mean_oks": summary["mean_person_oks"],
                        "size_pixels": math.prod(spec["input_size"])})
        if spec["family"] == "vitpose":
            summary["output_signature"] = "17×64×48"
        summaries.append(summary)
        error_sets.append(errors[visible])
        timings.append(frame)
        image_corrects.append([correct_by_image[i] for i in img_ids])
        if image_labels is None:
            image_labels = np.array([labels_by_image[i] for i in img_ids])
        else:
            assert np.array_equal(image_labels, [labels_by_image[i] for i in img_ids])
        for j, label in enumerate(JOINTS_CN):
            per_joint_rows.append({"model_id": mid, "code": f"M{number:02d}", "joint": label,
                                   "joint_index": j, "count": int(joint_counts[j]), "correct": int(joint_hits[j]),
                                   "pck05_pct": float(joint_hits[j] / joint_counts[j] * 100)})
        audit_rows.append({"model_id": mid, "status": "passed", "images": 1000, "persons": 2833,
                           "labelled_keypoints": n, "metrics_recomputed": True, "timers_checked": True,
                           "weights_hash_checked": True, "cuda_heavy_compute_checked": True})
        print(f"AUDIT_OK {mid}: params={summary['params_M']:.6f}M", flush=True)
    data = pd.DataFrame(summaries)
    # Paired image-level resampling keeps all people/points from an image together.
    rng = np.random.default_rng(20261030)
    resamples = rng.integers(0, 1000, size=(2000, 1000))
    denominator = image_labels[resamples].sum(axis=1)
    corrects = np.array(image_corrects)
    bootstrap = np.array([row[resamples].sum(axis=1) / denominator * 100 for row in corrects])
    data["pck05_ci_low"] = np.quantile(bootstrap, .025, axis=1)
    data["pck05_ci_high"] = np.quantile(bootstrap, .975, axis=1)
    data["pareto_pck"] = is_pareto(data.pck_bboxdiag_005_pct.values, data.mean_pose_pipeline_ms.values)
    data["pareto_ap"] = is_pareto(data.coco_AP_pct.values, data.mean_pose_pipeline_ms.values)
    thresholds = np.linspace(0, .15, 151)
    curves = np.array([[np.mean(e <= threshold) * 100 for threshold in thresholds] for e in error_sets])
    joint_frame = pd.DataFrame(per_joint_rows)
    comparisons = []
    for left, right in [("vitpose-plus-h-256", "vitpose-plus-l-256"), ("vitpose-plus-h-256", "rtmpose-x-384"),
                        ("rtmpose-m-256", "rtmpose-s-256"), ("vitpose-plus-s-256", "rtmpose-m-256"),
                        ("rtmpose-m-384", "rtmpose-m-256"), ("rtmpose-l-384", "rtmpose-l-256")]:
        a, b = data.index[data.model_id == left][0], data.index[data.model_id == right][0]
        delta = bootstrap[a] - bootstrap[b]
        comparisons.append({"a": left, "b": right,
                            "delta_pck_pp": float(data.loc[a, "pck_bboxdiag_005_pct"] - data.loc[b, "pck_bboxdiag_005_pct"]),
                            "ci_low_pp": float(np.quantile(delta, .025)), "ci_high_pp": float(np.quantile(delta, .975)),
                            "delta_ap_pp": float(data.loc[a, "coco_AP_pct"] - data.loc[b, "coco_AP_pct"]),
                            "latency_ratio": float(data.loc[a, "mean_pose_pipeline_ms"] / data.loc[b, "mean_pose_pipeline_ms"])})
    end = max(datetime.fromisoformat(x["timestamp"]) for x in summaries)
    first = models[0]
    from datetime import timedelta
    start = datetime.fromisoformat(first["timestamp"]) - timedelta(seconds=first["summary"]["measured_model_wall_seconds"])
    facts = {"source_run": str(RUN), "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
             "image_count": 1000, "person_count": 2833, "keypoint_count": 30584, "model_count": 11,
             "sample": sample, "environment": json.loads((RUN / "environment.json").read_text(encoding="utf-8")),
             "audit": audit_rows, "models": data.to_dict(orient="records"), "comparisons": comparisons,
             "joints": joint_frame.to_dict(orient="records"), "time_start_inferred": start.isoformat(),
             "time_end": end.isoformat(), "timeline_seconds": (end - start).total_seconds(),
             "sum_model_wall_seconds": float(data.measured_model_wall_seconds.sum()),
             "bootstrap_repetitions": 2000, "bootstrap_seed": 20261030, "original_files_untouched": True,
             "summary_sha256": sha256(RUN / "summary.json"), "annotation_sha256": sample["annotation_sha256"]}
    # NaN values appear only in family-specific architecture columns.
    facts = json.loads(json.dumps(facts, ensure_ascii=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)).replace('NaN', 'null'))
    save_json(AUDIT / "checked_results.json", facts)
    data.to_csv(TABLE / "模型规格与性能总表.csv", index=False, encoding="utf-8-sig")
    joint_frame.to_csv(TABLE / "逐关节PCK.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(comparisons).to_csv(TABLE / "配对差异与置信区间.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(curves.T, columns=data.model_id, index=thresholds).to_csv(TABLE / "PCK阈值曲线.csv", index_label="bbox_diagonal_fraction", encoding="utf-8-sig")
    draw_figures(data, timings, joint_frame, thresholds, curves)
    print('REPORT_DATA_READY', AUDIT / 'checked_results.json', flush=True)


def draw_figures(data, frames, joints, thresholds, curves):
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
                         "font.size": 10.5, "axes.titlesize": 13, "axes.labelsize": 11,
                         "axes.unicode_minus": False, "svg.fonttype": "none", "figure.facecolor": "white"})
    colors = list(plt.cm.Blues(np.linspace(.40, .95, 7))) + list(plt.cm.Oranges(np.linspace(.45, .95, 4)))
    labels = (data.code + " " + data.short_label).tolist()
    def save(fig, name):
        fig.savefig(FIG / (name + ".png"), dpi=220, bbox_inches="tight", facecolor="white")
        fig.savefig(FIG / (name + ".svg"), bbox_inches="tight", facecolor="white", metadata={"Date": None})
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.0), layout="constrained")
    yy = np.arange(len(data))
    pck = data.pck_bboxdiag_005_pct.values
    axes[0].errorbar(pck, yy, xerr=np.vstack([pck-data.pck05_ci_low, data.pck05_ci_high-pck]),
                     fmt="none", ecolor="#49545e", capsize=3, lw=1.3)
    axes[0].scatter(pck, yy, c=colors, s=75, zorder=3)
    axes[1].scatter(data.coco_AP_pct, yy, c=colors, s=75, zorder=3)
    for ax, title, metric, lower in [(axes[0],"关键点命中率与95%抽样区间",pck,78), (axes[1],"COCO关键点AP（人工框）",data.coco_AP_pct,60)]:
        ax.set_yticks(yy, labels if ax is axes[0] else data.code)
        ax.invert_yaxis(); ax.set_xlim(lower, 96 if ax is axes[0] else 85)
        ax.set_title(title); ax.set_xlabel("PCK@0.05（%）" if ax is axes[0] else "AP（%）")
        ax.grid(axis="x", alpha=.18); ax.set_axisbelow(True)
        for y, val in zip(yy, metric):
            end = data.pck05_ci_high.iloc[y] if ax is axes[0] else val
            ax.text(end+.18, y, f"{val:.2f}", va="center", fontsize=9)
    save(fig,"01_accuracy")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.7), layout="constrained", gridspec_kw={"width_ratios":[1.14,1]})
    base = np.zeros(len(data))
    for col, label, color in [("preprocess_mean_ms","预处理","#9dc5df"),("mean_inference_ms","同步推理","#236995"),("decode_mean_ms","解码","#efad72")]:
        axes[0].barh(yy,data[col],left=base,color=color,label=label);base += data[col].values
    axes[0].scatter(data.p95_pose_pipeline_ms, yy, marker="|", s=90, color="#9b2424", label="总延迟P95")
    axes[0].set_yticks(yy,labels);axes[0].invert_yaxis();axes[0].set(xlabel="毫秒 / 人体",title="平均总延迟拆分及P95")
    axes[0].legend(fontsize=9,loc="lower right");axes[0].grid(axis="x",alpha=.16);axes[0].set_axisbelow(True)
    for row, frame, color in zip(data.itertuples(),frames,colors):
        x=np.sort(frame.total_ms.values); y=np.arange(1,len(x)+1)/len(x)
        axes[1].plot(x,y,label=row.code,color=color,lw=1.8,ls="--" if row.family=="vitpose" else "-")
    axes[1].set(xscale="log",xlabel="单人体总延迟（ms，对数坐标）",ylabel="累计比例",title="延迟经验分布")
    axes[1].grid(alpha=.2);axes[1].legend(ncol=3,fontsize=8.5,loc="lower right")
    save(fig,"02_speed_distribution")

    fig,axes=plt.subplots(1,2,figsize=(12.6,5.6),layout="constrained")
    # IDs keep crowded clusters legible; full mapping is in the model table.
    offsets=[(-13,-16),(-12,9),(-14,-16),(-25,-22),(10,-18),(6,-18),(5,-14),(-22,13),(7,9),(7,-14),(4,12)]
    for ax,metric,front,title in [(axes[0],"pck_bboxdiag_005_pct","pareto_pck","PCK与总延迟"),(axes[1],"coco_AP_pct","pareto_ap","AP与总延迟")]:
        for i,row in data.iterrows():
            ax.scatter(row.mean_pose_pipeline_ms,row[metric],c=[colors[i]],s=68,marker="D" if row.family=="vitpose" else "o",zorder=3)
            ax.annotate(row.code,(row.mean_pose_pipeline_ms,row[metric]),xytext=offsets[i],textcoords="offset points",fontsize=9,
                        arrowprops={"arrowstyle":"-","color":".55","lw":.6})
        f=data[data[front]].sort_values("mean_pose_pipeline_ms")
        ax.plot(f.mean_pose_pipeline_ms,f[metric],"--",color="#435466",lw=1.2,label="Pareto边界（离散候选）")
        ax.set(xlabel="平均总延迟（ms / 人体）",ylabel="PCK@0.05（%）" if metric.startswith("pck") else "COCO AP（%）",title=title)
        ax.margins(x=.12,y=.18);ax.grid(alpha=.18);ax.legend(fontsize=9,loc="lower right")
    save(fig,"03_tradeoff")

    fig,ax=plt.subplots(figsize=(12.6,5.5),layout="constrained")
    for i,row in data.iterrows():
        ax.plot(thresholds,curves[i],label=f"{row.code} {row.short_label}",color=colors[i],lw=1.8,ls="--" if row.family=="vitpose" else "-")
    ax.axvline(.05,color=".35",ls=":");ax.axvline(.10,color=".35",ls=":")
    ax.set(xlim=(0,.15),ylim=(0,100),xlabel="允许距离 / 原始人体框对角线",ylabel="累计命中率（%）",title="不同误差容忍阈值下的PCK曲线")
    ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=9,loc="lower right")
    save(fig,"04_pck_thresholds")

    matrix=joints.pivot(index="code",columns="joint_index",values="pck05_pct").loc[data.code].values
    fig,ax=plt.subplots(figsize=(12.6,5.7),layout="constrained")
    im=ax.imshow(matrix,cmap="YlGnBu",vmin=65,vmax=100,aspect="auto")
    ax.set_yticks(yy,labels);ax.set_xticks(np.arange(17),JOINTS_CN,rotation=40,ha="right")
    for i in range(11):
        for j in range(17):ax.text(j,i,f"{matrix[i,j]:.1f}",ha="center",va="center",fontsize=9.2,color="white" if matrix[i,j]>88 else "#172a36")
    for x in [4.5,10.5]:ax.axvline(x,color="white",lw=2)
    ax.set_title("17个关节的PCK@0.05（%）");fig.colorbar(im,ax=ax,label="命中率（%）",shrink=.8)
    save(fig,"05_joint_heatmap")

    fig,axes=plt.subplots(1,2,figsize=(12.6,5.6),layout="constrained")
    for ids,label,color in [([0,1,2,3],"RTMPose 256×192","#226ea0"),([4,5,6],"RTMPose 384×288","#659cbd"),([7,8,9,10],"ViTPose++ 256×192","#ce6e22")]:
        q=data.iloc[ids];axes[0].plot(q.params_M,q.pck_bboxdiag_005_pct,"o-",c=color,label=label)
        for _,r in q.iterrows():axes[0].annotate(r.code,(r.params_M,r.pck_bboxdiag_005_pct),xytext=(3,5),textcoords="offset points",fontsize=9)
    axes[0].set(xscale="log",xlabel="部署浮点参数元素量（百万，对数坐标）",ylabel="PCK@0.05（%）",title="规模与定位表现")
    axes[0].grid(alpha=.18);axes[0].legend(fontsize=9,loc="lower right")
    for ids,label,color in [([2,4],"RTMPose-m","#226ea0"),([3,5],"RTMPose-l","#b95d23")]:
        q=data.iloc[ids];axes[1].plot([256,384],q.pck_bboxdiag_005_pct,"o-",c=color,label=label)
        for x,(_,r) in zip([256,384],q.iterrows()):
            axes[1].annotate(f"{r.mean_pose_pipeline_ms:.2f} ms",(x,r.pck_bboxdiag_005_pct),xytext=(4,6),textcoords="offset points",fontsize=9)
    axes[1].set(xticks=[256,384],xticklabels=["256×192","384×288"],xlabel="模型输入：高×宽",ylabel="PCK@0.05（%）",title="同档位的分辨率版本对照")
    axes[1].margins(x=.25,y=.25);axes[1].grid(alpha=.18);axes[1].legend(fontsize=9)
    save(fig,"06_scaling_resolution")


if __name__ == "__main__":
    main()
