"""Engineering-only projected shoulder-line error; not a diagnostic validation."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "pose_benchmark/results/benchmark_1000_with_h"


def line_error_deg(truth_vector, predicted_vector):
    # A line has period pi, so reversing its endpoints must not change the error.
    difference = (math.atan2(predicted_vector[1], predicted_vector[0])
                  - math.atan2(truth_vector[1], truth_vector[0]) + math.pi / 2) % math.pi - math.pi / 2
    return abs(math.degrees(difference))


def main():
    assert abs(line_error_deg([100, 0], [100, 10]) - 5.7105931375) < 1e-8
    assert line_error_deg([100, 0], [-100, 0]) == 0
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    p = ROOT / "已有模型测试/COCO2017/annotations_trainval2017/annotations/person_keypoints_val2017.json"
    anns = {a["id"]: a for a in json.loads(p.read_text(encoding="utf-8"))["annotations"]}
    output = []
    for model in summary["models"]:
        mid = model["summary"]["model_id"]
        frame = pd.read_csv(RUN / mid / "per_instance.csv")
        predictions = json.loads((RUN / mid / "predictions.coco.json").read_text(encoding="utf-8"))
        assert len(frame) == len(predictions) == 2833
        groups = {key: [] for key in ["gt_annotated_pair", "gt_visible_pair", "gt_visible_and_span_ge_015diag"]}
        invalid = 0
        for row, prediction in zip(frame.itertuples(index=False), predictions):
            ann = anns[int(row.annotation_id)]
            assert ann["image_id"] == int(row.image_id) == prediction["image_id"]
            truth = np.asarray(ann["keypoints"]).reshape(17, 3)
            xy = np.asarray(prediction["keypoints"]).reshape(17, 3)
            if not (truth[5, 2] > 0 and truth[6, 2] > 0):
                continue
            g, q = truth[6, :2] - truth[5, :2], xy[6, :2] - xy[5, :2]
            if np.linalg.norm(g) < 1e-6:
                continue
            if np.linalg.norm(q) < 1e-6:
                invalid += 1
                continue
            error = line_error_deg(g, q)
            groups["gt_annotated_pair"].append(error)
            if truth[5, 2] == 2 and truth[6, 2] == 2:
                groups["gt_visible_pair"].append(error)
                if np.linalg.norm(g) / math.hypot(ann["bbox"][2], ann["bbox"][3]) >= .15:
                    groups["gt_visible_and_span_ge_015diag"].append(error)
        for name, values in groups.items():
            output.append({"model_id": mid, "group": name, "n": len(values),
                           "angle_MAE_deg": float(np.mean(values)),
                           "angle_median_abs_error_deg": float(np.median(values)),
                           "angle_p95_abs_error_deg": float(np.quantile(values, .95)),
                           "undefined_predicted_line": invalid})
    dest = ROOT / "output/research/肩线投影角度误差_工程验证.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output).to_csv(dest, index=False, encoding="utf-8-sig")
    print(dest)


if __name__ == "__main__":
    main()
