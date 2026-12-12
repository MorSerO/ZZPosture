#!/usr/bin/env python3
"""run_mediapipe.py —— MediaPipe Pose Landmarker 在 COCO 关键点上的定位基线

目的：给"正姿项目"补上文档点名的 MediaPipe 必要基线，用与既有 17/34/133 实验
      一致的 PCK 口径（原始人体框对角线 5% / 10%）评价头肩区 7 个点。

两种模式
  --mode full   整图送入（含 MediaPipe 自带的人体检测/跟踪）→ 代表"完整流程"
  --mode crop   按 GT bbox 裁剪后送入（近似"纯 pose 定位"）→ 与既有 GT-box 实验更接近
  注意：crop 模式下 MediaPipe 内部仍可能执行检测，因此计时不能当纯 pose 延迟；
        本脚本只报精度，计时单列并注明口径。

匹配规则
  对每张图的每个非 crowd 且有 GT 的人体，用 MediaPipe 每个 pose 的 landmark 包围盒
  与 GT bbox 算 IoU，贪心匹配（IoU 阈值 --iou）。未匹配到的人体计入"检测漏检"，
  不进入 PCK 分母，但单独报告 recall。

输出
  out/summary.csv        逐点汇总（n, PCK@0.05, PCK@0.10, EPE, median, P95）
  out/per_image.csv      逐图逐人逐点明细
  out/summary.json       运行元信息（版本、模型 sha256、参数、漏检率）
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

# COCO 17 索引
COCO_IDX = {
    "nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
}
# MediaPipe 33 → COCO 17 名义映射（仅取本项目头肩区 7 点）
MP_IDX = {
    "nose": 0,
    "left_eye": 2, "right_eye": 5,
    "left_ear": 7, "right_ear": 8,
    "left_shoulder": 11, "right_shoulder": 12,
}
POINT_ORDER = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
               "left_shoulder", "right_shoulder"]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_coco(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    imgs = {im["id"]: im for im in d.get("images", [])}
    by_img = {}
    for a in d.get("annotations", []):
        if a.get("iscrowd"):
            continue
        if a.get("num_keypoints", 0) <= 0:
            continue
        bb = a.get("bbox") or []
        if len(bb) < 4 or bb[2] <= 0 or bb[3] <= 0:
            continue
        by_img.setdefault(a["image_id"], []).append(a)
    return imgs, by_img


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0 else 0.0


def landmarks_bbox(pts_px, w, h):
    xs = [p[0] for p in pts_px]
    ys = [p[1] for p in pts_px]
    x1, x2 = max(0.0, min(xs)), min(float(w), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(h), max(ys))
    return [x1, y1, max(1e-6, x2 - x1), max(1e-6, y2 - y1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="图片目录")
    ap.add_argument("--annotations", required=True, help="person_keypoints_val2017.json")
    ap.add_argument("--model", required=True, help="pose_landmarker_*.task")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--mode", default="full", choices=["full", "crop"])
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（0=全部）")
    ap.add_argument("--num-poses", type=int, default=5)
    ap.add_argument("--iou", type=float, default=0.3, help="匹配 IoU 阈值")
    ap.add_argument("--pad", type=float, default=0.25, help="crop 模式的扩框比例")
    ap.add_argument("--delegate", default="GPU", choices=["GPU", "CPU"])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    imgs_meta, by_img = load_coco(args.annotations)
    # 决定要跑哪些图：有 GT 人体、且图片文件存在
    ids = []
    for iid in sorted(by_img.keys()):
        meta = imgs_meta.get(iid)
        if not meta:
            continue
        fn = os.path.basename(meta["file_name"])
        if os.path.isfile(os.path.join(args.images, fn)):
            ids.append(iid)
    if args.limit:
        ids = ids[: args.limit]
    print("[i] 模式=%s  可评测图片 %d 张  阈值 PCK@0.05/0.10（框对角线归一化）" % (args.mode, len(ids)))
    if not ids:
        sys.exit("没有可用图片：检查 --images 与 --annotations 是否匹配")

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=args.num_poses,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    landmarker = vision.PoseLandmarker.create_from_options(opts)

    per_image_rows = []
    # 统计容器： point -> list of (dist_px, dist_norm)
    acc = {p: {"px": [], "norm": []} for p in POINT_ORDER}
    n_gt_person = 0
    n_matched = 0
    n_unmatched_no_pose = 0
    n_unmatched_iou = 0
    n_windows = 0
    n_windows_with_pose = 0
    # 全体人体口径（未匹配按失败计）
    allstat = {p: {"gt": 0, "hit05": 0, "hit10": 0} for p in POINT_ORDER}
    t0 = time.time()
    done = 0

    for iid in ids:
        meta = imgs_meta[iid]
        fn = os.path.basename(meta["file_name"])
        path = os.path.join(args.images, fn)
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        persons = by_img[iid]

        # 组织送入：passes = [(pin, 该窗口对应的人体列表)]
        if args.mode == "full":
            passes = [({"img": bgr, "off": (0, 0), "size": (W, H)}, list(enumerate(persons)))]
        else:
            # crop 模式：GT 框扩框 + 补正方形，一人一窗口（避免重复计数）
            passes = []
            for gi, a in enumerate(persons):
                bb = a["bbox"]
                x, y, w, h = bb
                px, py = args.pad * w, args.pad * h
                x1, y1 = x - px, y - py
                x2, y2 = x + w + px, y + h + py
                # 补成正方形（以较长边为准）；允许越界，越界处填黑
                side = max(x2 - x1, y2 - y1)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                x1, x2 = cx - side / 2.0, cx + side / 2.0
                y1, y2 = cy - side / 2.0, cy + side / 2.0
                ix1, iy1 = int(np.floor(x1)), int(np.floor(y1))
                ix2, iy2 = int(np.ceil(x2)), int(np.ceil(y2))
                cw, ch = ix2 - ix1, iy2 - iy1
                if cw < 16 or ch < 16:
                    continue
                sub = np.zeros((ch, cw, 3), dtype=np.uint8)
                sx1, sy1 = max(0, ix1), max(0, iy1)
                sx2, sy2 = min(W, ix2), min(H, iy2)
                if sx2 > sx1 and sy2 > sy1:
                    sub[sy1 - iy1:sy2 - iy1, sx1 - ix1:sx2 - ix1] = bgr[sy1:sy2, sx1:sx2]
                passes.append(({"img": sub, "off": (ix1, iy1), "size": (cw, ch)},
                               [(gi, a)]))

        for pin, plist in passes:
            sub = pin["img"]
            rgb = cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            try:
                res = landmarker.detect(mp_img)
            except Exception as e:
                print("  [!] detect 失败 %s: %s" % (fn, e))
                continue

            sw, sh = pin["size"]          # size 约定为 (width, height)
            ox, oy = pin["off"]
            # 把 MediaPipe 结果转成原图坐标：(x, y, presence, visibility)
            poses = []
            for lms in (res.pose_landmarks or []):
                pts = [(ox + lm.x * sw, oy + lm.y * sh,
                        float(getattr(lm, "presence", 1.0) or 0.0),
                        float(getattr(lm, "visibility", 1.0) or 0.0))
                       for lm in lms]
                poses.append(pts)
            n_windows += 1
            if poses:
                n_windows_with_pose += 1
            # 只用人形可信点估人体框：低可见度点坐标可能跑到图外，会把框撑坏
            pose_boxes = []
            for pts in poses:
                vis = [(p[0], p[1]) for p in pts if p[3] >= 0.5]
                base = vis if len(vis) >= 4 else [(p[0], p[1]) for p in pts]
                pose_boxes.append(landmarks_bbox(base, W, H))
            used = set()
            # 贪心匹配：GT 与 pose 的 IoU 最大优先
            pairs = []
            for k, (gi, a) in enumerate(plist):
                for pi, pb in enumerate(pose_boxes):
                    v = iou(a["bbox"], pb)
                    if v >= args.iou:
                        pairs.append((v, k, pi))
            pairs.sort(reverse=True)
            gmatch = {}
            for v, k, pi in pairs:
                if k in gmatch or pi in used:
                    continue
                gmatch[k] = pi
                used.add(pi)

            for k, (gi, a) in enumerate(plist):
                n_gt_person += 1
                bb = a["bbox"]
                diag = (bb[2] ** 2 + bb[3] ** 2) ** 0.5
                gt_kp = a["keypoints"]
                pi = gmatch.get(k)
                if pi is None:
                    if poses:
                        n_unmatched_iou += 1
                    else:
                        n_unmatched_no_pose += 1
                    for nm in POINT_ORDER:
                        if gt_kp[COCO_IDX[nm] * 3 + 2] > 0:
                            allstat[nm]["gt"] += 1
                    per_image_rows.append({
                        "image": fn, "image_id": iid, "gt_index": gi,
                        "matched": 0, "iou": 0.0, "point": "", "dx_px": "", "dy_px": "",
                        "dist_px": "", "dist_norm": "", "presence": "",
                    })
                    continue
                n_matched += 1
                match_iou = max([v for (v, kk, pp) in pairs if kk == k and pp == pi] or [0.0])
                pts = poses[pi]
                for name in POINT_ORDER:
                    ci = COCO_IDX[name]
                    gx, gy, gv = gt_kp[ci * 3], gt_kp[ci * 3 + 1], gt_kp[ci * 3 + 2]
                    if gv <= 0:
                        continue
                    mi = MP_IDX[name]
                    mx, my, pres, _vis = pts[mi]
                    dx, dy = mx - gx, my - gy
                    d = (dx * dx + dy * dy) ** 0.5
                    dn = d / diag if diag > 0 else float("nan")
                    acc[name]["px"].append(d)
                    acc[name]["norm"].append(dn)
                    allstat[name]["gt"] += 1
                    if dn <= 0.05:
                        allstat[name]["hit05"] += 1
                    if dn <= 0.10:
                        allstat[name]["hit10"] += 1
                    per_image_rows.append({
                        "image": fn, "image_id": iid, "gt_index": gi,
                        "matched": 1, "iou": round(match_iou, 4), "point": name,
                        "dx_px": round(dx, 2), "dy_px": round(dy, 2),
                        "dist_px": round(d, 2), "dist_norm": round(dn, 6),
                        "presence": round(pres, 3),
                    })

        done += 1
        if done % 25 == 0 or done == len(ids):
            el = time.time() - t0
            print("  %d/%d  %.1fs  (%.2f 张/秒)  已匹配人体 %d/%d"
                  % (done, len(ids), el, done / max(el, 1e-6), n_matched, n_gt_person))

    elapsed = time.time() - t0
    landmarker.close()

    # 汇总
    def stats(vals):
        if not vals:
            return None
        a = np.asarray(vals, dtype=float)
        return {
            "n": int(a.size),
            "pck05": float((a <= 0.05).mean()),
            "pck10": float((a <= 0.10).mean()),
            "median_norm": float(np.median(a)),
            "p95_norm": float(np.percentile(a, 95)),
            "mean_norm": float(a.mean()),
        }

    summary = []
    pooled_norm = []
    for name in POINT_ORDER:
        s = stats(acc[name]["norm"])
        px = acc[name]["px"]
        row = {"point": name, "n": s["n"] if s else 0}
        if s:
            row.update({
                "PCK@0.05": round(s["pck05"], 4),
                "PCK@0.10": round(s["pck10"], 4),
                "EPE_px": round(float(np.mean(px)), 2),
                "median_norm": round(s["median_norm"], 5),
                "P95_norm": round(s["p95_norm"], 5),
            })
            pooled_norm.extend(acc[name]["norm"])
        else:
            row.update({"PCK@0.05": "", "PCK@0.10": "", "EPE_px": "",
                        "median_norm": "", "P95_norm": ""})
        a = allstat[name]
        row["n_gt_all"] = a["gt"]
        row["PCK@0.05_all"] = round(a["hit05"] / a["gt"], 4) if a["gt"] else ""
        row["PCK@0.10_all"] = round(a["hit10"] / a["gt"], 4) if a["gt"] else ""
        summary.append(row)

    ps = stats(pooled_norm)
    gt_all = sum(allstat[n]["gt"] for n in POINT_ORDER)
    hit05_all = sum(allstat[n]["hit05"] for n in POINT_ORDER)
    hit10_all = sum(allstat[n]["hit10"] for n in POINT_ORDER)
    summary.append({
        "point": "ALL(7点合并)", "n": ps["n"] if ps else 0,
        "PCK@0.05": round(ps["pck05"], 4) if ps else "",
        "PCK@0.10": round(ps["pck10"], 4) if ps else "",
        "EPE_px": "", "median_norm": round(ps["median_norm"], 5) if ps else "",
        "P95_norm": round(ps["p95_norm"], 5) if ps else "",
        "n_gt_all": gt_all,
        "PCK@0.05_all": round(hit05_all / gt_all, 4) if gt_all else "",
        "PCK@0.10_all": round(hit10_all / gt_all, 4) if gt_all else "",
    })

    with open(os.path.join(args.out, "summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["point", "n", "PCK@0.05", "PCK@0.10",
                                          "EPE_px", "median_norm", "P95_norm",
                                          "n_gt_all", "PCK@0.05_all", "PCK@0.10_all"])
        w.writeheader()
        w.writerows(summary)

    with open(os.path.join(args.out, "per_image.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "image_id", "gt_index", "matched", "iou", "point",
                                          "dx_px", "dy_px", "dist_px", "dist_norm", "presence"])
        w.writeheader()
        w.writerows(per_image_rows)

    meta = {
        "mode": args.mode,
        "images_dir": os.path.abspath(args.images),
        "annotations": os.path.abspath(args.annotations),
        "n_images_evaluated": done,
        "n_gt_person": n_gt_person,
        "n_matched_person": n_matched,
        "match_recall": round(n_matched / n_gt_person, 4) if n_gt_person else None,
        "unmatched_no_pose": n_unmatched_no_pose,
        "unmatched_iou_below_threshold": n_unmatched_iou,
        "n_windows": n_windows,
        "n_windows_with_pose": n_windows_with_pose,
        "iou_threshold": args.iou,
        "num_poses": args.num_poses,
        "pad": args.pad,
        "delegate": args.delegate,
        "elapsed_sec": round(elapsed, 1),
        "sec_per_image": round(elapsed / max(done, 1), 3),
        "mediapipe_version": getattr(mp, "__version__", "?"),
        "opencv_version": cv2.__version__,
        "model_file": os.path.basename(args.model),
        "model_sha256": sha256_file(args.model),
        "pck_definition": "距离/原始人体框对角线，<=0.05 / <=0.10",
        "notes": "crop 模式下 MediaPipe 内部仍可能执行检测，计时不代表纯 pose 延迟",
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 终端打印
    print("\n" + "=" * 76)
    print("MediaPipe 定位基线（%s 模式）" % args.mode)
    print("=" * 76)
    print("%-14s %6s %9s %9s %9s %9s %8s" % ("point", "n", "PCK@.05", "PCK@.10",
                                             "PCK.05_all", "PCK.10_all", "EPE(px)"))
    print("-" * 82)
    for r in summary:
        print("%-14s %6s %9s %9s %9s %9s %8s" % (
            r["point"], r["n"], r["PCK@0.05"], r["PCK@0.10"],
            r.get("PCK@0.05_all", ""), r.get("PCK@0.10_all", ""), r["EPE_px"]))
    print("-" * 82)
    print("说明：PCK@.05/.10 只在匹配到人体上统计；PCK.05_all/.10_all 把未匹配人体按失败计（完整流程口径）")
    print("人体匹配率: %d/%d = %.1f%%   %.2f 秒/张  用时 %.1fs"
          % (n_matched, n_gt_person, 100.0 * n_matched / max(n_gt_person, 1),
             elapsed / max(done, 1), elapsed))
    print("输出: %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
