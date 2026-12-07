"""Deterministic image sampling and metrics with explicit ground-truth masks."""
from __future__ import annotations

import contextlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .download import sha256, write_json

KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
             "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
             "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
                   1.07, 1.07, .87, .87, .89, .89]) / 10


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Cannot read image: {path}")
    return image


class CocoData:
    def __init__(self, annotation_path, image_dir):
        self.annotation_path = Path(annotation_path).resolve()
        self.image_dir = Path(image_dir).resolve()
        self.raw = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        person = next(c for c in self.raw["categories"] if c["name"] == "person")
        if person["keypoints"] != KEYPOINTS:
            raise ValueError("Annotation keypoint order is not COCO17")
        self.category_id = person["id"]
        self.images = {im["id"]: im for im in self.raw["images"]}
        self.by_image = defaultdict(list)
        for ann in self.raw["annotations"]:
            box = ann.get("bbox", [0, 0, 0, 0])
            if (ann["category_id"] == self.category_id and not ann.get("iscrowd", 0)
                    and ann.get("num_keypoints", 0) > 0 and len(ann.get("keypoints", [])) == 51
                    and box[2] > 0 and box[3] > 0 and ann.get("area", 0) > 0):
                self.by_image[ann["image_id"]].append(ann)
        for anns in self.by_image.values():
            anns.sort(key=lambda a: a["id"])

    def sample(self, path, count=1000, seed=20261030):
        path = Path(path)
        source_hash = sha256(self.annotation_path)
        if path.exists():
            sample = json.loads(path.read_text(encoding="utf-8"))
            if (sample["num_images"] != count or sample["seed"] != seed
                    or sample["annotation_sha256"] != source_hash):
                raise ValueError(f"Existing sample has a different protocol: {path}. Use another sample filename.")
        else:
            eligible = sorted(self.by_image)
            if count > len(eligible) or count <= 0:
                raise ValueError(f"Requested {count} images; available {len(eligible)}")
            rng = np.random.default_rng(seed)
            ids = rng.choice(eligible, size=count, replace=False).tolist()
            sample = {"seed": seed, "num_images": count, "image_ids": ids,
                      "num_persons": sum(len(self.by_image[i]) for i in ids),
                      "annotation_sha256": source_hash, "annotation_path": str(self.annotation_path),
                      "image_directory": str(self.image_dir), "eligible_images": len(eligible),
                      "selection": "uniform image sampling without replacement; GT-labelled COCO17 persons"}
            write_json(path, sample)
        if len(set(sample["image_ids"])) != count:
            raise ValueError("Duplicate sample image IDs")
        for image_id in sample["image_ids"]:
            if image_id not in self.by_image:
                raise ValueError(f"Invalid sample image {image_id}")
            self.image_path(image_id)
        return sample

    def image_path(self, image_id):
        p = self.image_dir / self.images[image_id]["file_name"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing image {p}; check the nested val2017 directory")
        return p

    def subset(self, ids):
        chosen = set(ids)
        return {"info": self.raw.get("info", {}), "licenses": self.raw.get("licenses", []),
                "images": [self.images[i] for i in ids],
                # Preserve zero-keypoint/crowd objects for COCO's ignore rules.
                "annotations": [a for a in self.raw["annotations"] if a["image_id"] in chosen],
                "categories": self.raw["categories"]}


def point_errors(ann, prediction):
    truth = np.asarray(ann["keypoints"], np.float64).reshape(17, 3)
    mask = truth[:, 2] > 0  # Annotated-but-occluded joints are included; unlabeled are ignored.
    errors = np.linalg.norm(np.asarray(prediction, np.float64) - truth[:, :2], axis=1)
    diagonal = math.hypot(ann["bbox"][2], ann["bbox"][3])
    normalized = errors / max(diagonal, 1e-12)
    exponent = errors ** 2 / ((2 * SIGMAS) ** 2) / max(ann["area"], 1e-12) / 2
    oks = np.exp(-exponent)
    return mask, errors, normalized, oks


class MetricAccumulator:
    def __init__(self):
        self.count = np.zeros(17, np.int64)
        self.correct05 = np.zeros(17, np.int64)
        self.correct10 = np.zeros(17, np.int64)
        self.error = np.zeros(17)
        self.normalized_error = np.zeros(17)
        self.oks_sum = 0.
        self.persons = 0

    def add(self, ann, prediction):
        mask, error, normalized, oks = point_errors(ann, prediction)
        self.count += mask
        self.correct05 += mask & (normalized <= .05)
        self.correct10 += mask & (normalized <= .10)
        self.error += np.where(mask, error, 0)
        self.normalized_error += np.where(mask, normalized, 0)
        self.oks_sum += float(oks[mask].mean())
        self.persons += 1
        return {"labelled_keypoints": int(mask.sum()),
                "pck05_pct": float((normalized[mask] <= .05).mean() * 100),
                "pck10_pct": float((normalized[mask] <= .1).mean() * 100),
                "mean_error_px": float(error[mask].mean()), "mean_oks": float(oks[mask].mean())}

    def summary(self):
        n = int(self.count.sum())
        if not n:
            raise ValueError("No labelled keypoints")
        return {"persons": self.persons, "labelled_keypoints": n,
                "pck_bboxdiag_005_pct": float(self.correct05.sum() / n * 100),
                "pck_bboxdiag_010_pct": float(self.correct10.sum() / n * 100),
                "mean_error_px": float(self.error.sum() / n),
                "normalized_mean_error": float(self.normalized_error.sum() / n),
                "mean_person_oks": self.oks_sum / self.persons}

    def per_joint(self):
        return [{"joint": name, "count": int(self.count[j]),
                 "pck05_pct": float(self.correct05[j] / self.count[j] * 100) if self.count[j] else None,
                 "mean_error_px": float(self.error[j] / self.count[j]) if self.count[j] else None}
                for j, name in enumerate(KEYPOINTS)]


def evaluate_coco(subset, predictions, output_path):
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        truth = COCO()
        truth.dataset = subset
        truth.createIndex()
        result = truth.loadRes(predictions)
        evaluator = COCOeval(truth, result, "keypoints")
        evaluator.params.imgIds = [im["id"] for im in subset["images"]]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    Path(output_path).write_text(capture.getvalue(), encoding="utf-8")
    names = ["AP", "AP50", "AP75", "AP_medium", "AP_large", "AR", "AR50", "AR75", "AR_medium", "AR_large"]
    return {f"coco_{name}_pct": float(value * 100) if value >= 0 else None
            for name, value in zip(names, evaluator.stats)}


def draw_pose(image, truth, pred, scores, title):
    result = image.copy()
    edges = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
             (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
    gt = np.asarray(truth).reshape(17, 3)
    for points, valid, color in [(gt[:, :2], gt[:, 2] > 0, (0, 210, 0)),
                                  (pred, np.asarray(scores) > 0, (0, 120, 255))]:
        for a, b in edges:
            if valid[a] and valid[b]:
                cv2.line(result, tuple(points[a].astype(int)), tuple(points[b].astype(int)), color, 2)
        for xy, use in zip(points, valid):
            if use:
                cv2.circle(result, tuple(xy.astype(int)), 3, color, -1)
    cv2.putText(result, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
    return result
