"""双人试标检查。仅使用清单和两份网页导出文件。"""
import argparse
import json
import math
import statistics

from eval_vs_teachers import pct
from make_task import DEFAULT_POINTS

POINTS = [p["id"] for p in DEFAULT_POINTS]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check(manifest, a, b):
    samples = manifest["samples"]
    names = {s["file_name"] for s in samples}
    require(len(names) == len(samples) == 20, "清单必须为 20 张不同图片")
    users = [doc["annotator"].strip().casefold() for doc in (a, b)]
    require(all(users) and users[0] != users[1], "需两位不同标注者")
    for user, doc in zip(users, (a, b)):
        require(doc["coordinate_space"] == "original_pixel_xy", "需要原图像素坐标")
        ids = [p["id"] for p in doc["points_def"] if p.get("need", True)]
        require(sorted(ids) == sorted(POINTS), f"{user} 点定义不匹配")
        diff = names.symmetric_difference(doc["annotations"])
        require(not diff, f"{user} 与清单不匹配的图片 {sorted(diff)}")

    values = {p: [] for p in POINTS}
    na = {p: 0 for p in POINTS}
    conflicts = []
    outliers = []
    empty = []
    for sample in samples:
        name = sample["file_name"]
        _, _, w, h = sample["bbox"]
        diag = math.hypot(w, h)
        require(w > 0 and h > 0 and math.isfinite(diag), f"{name} 人体框无效")
        count = 0
        for point in POINTS:
            pair = []
            for user, doc in zip(users, (a, b)):
                row = doc["annotations"][name]
                label = f"{user} {name} {point}"
                require(point in row, label + " 漏标，无法判断时请选不可标")
                xy = row[point]
                if xy is not None:
                    require(isinstance(xy, list) and len(xy) == 2
                            and all(type(v) in (int, float) for v in xy)
                            and 0 <= xy[0] < sample["width"] and 0 <= xy[1] < sample["height"],
                            label + " 坐标无效或越界")
                pair.append(xy)
            if pair == [None, None]:
                na[point] += 1
            elif None in pair:
                conflicts.append([name, point, users[pair.index(None)]])
            else:
                distance = math.dist(*pair) / diag
                values[point].append(distance)
                count += 1
                if distance > 0.02:
                    outliers.append([name, point, distance])
        if not count:
            empty.append(name)

    def summary(xs):
        return dict(n=len(xs), mean=statistics.mean(xs) if xs else None,
                    p95=pct(xs, 0.95) if xs else None)

    overall = summary([x for xs in values.values() for x in xs])
    mean = overall["mean"]
    if empty or not all(values.values()):
        status = "可比数据不足"
    elif mean == 0:
        status = "坐标全部相同，请确认独立标注"
    elif mean <= 0.02:
        status = "平均差达标"
    elif mean <= 0.04:
        status = "需统一口径"
    else:
        status = "暂停批量标注"
    return dict(status=status, overall=overall, by_point={p: summary(v) for p, v in values.items()},
                both_na=na, no_pairs=empty, visibility_conflicts=conflicts,
                review=sorted(outliers, key=lambda x: -x[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("annotations", nargs=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        docs = []
        for path in [args.manifest, *args.annotations]:
            with open(path, encoding="utf-8-sig") as f:
                docs.append(json.load(f))
        report = check(*docs)
        with open(args.out, "x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(report["status"], report["overall"])
    print("可见性分歧", len(report["visibility_conflicts"]), "超出 0.02", len(report["review"]))
    return 0 if report["status"] == "平均差达标" else 1


if __name__ == "__main__":
    raise SystemExit(main())
