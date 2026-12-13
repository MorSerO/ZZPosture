#!/usr/bin/env python3
"""make_task.py —— 生成人工真值标注任务包（A 类·有部署成员使用）

用途：从图片目录（可选配合 COCO keypoints JSON）里按人物/尺寸分层抽样，
      生成一个可直接发给 B 类成员的标注任务包：

    <output>/
      images/            抽中的图片（复制）
      points.json        本次要标的点定义（B 类成员在标注器里载入）
      task_manifest.json 抽样清单（图片名、bbox、来源、抽样分层标签）
      README.txt         给标注者的操作说明

用法示例：
  # 1) 最简：直接按图片抽样（无 COCO 标注时）
  python make_task.py --images ./all_images --limit 300 --out ./task_2026-11-22

  # 2) 有 COCO keypoints 时按人体分层抽样（推荐）
  python make_task.py --images ./all_images \
      --coco ./person_keypoints_val2017.json \
      --limit 300 --out ./task_2026-11-22 --seed 20261122

  # 3) 自定义要标的点
  python make_task.py --images ./all_images --points ./my_points.json --out ./task_x

说明：
  * --limit 指“人体记录数”（有 COCO 时）或“图片数”（无 COCO 时）。
  * 同一人物的多张照片只抽一张（按 person_id 去重；COCO 里用 image id 近似，
    如果你们的 manifest 里有 person_id，用 --person-field 指定）。
  * 抽样后图片会复制到 output/images，原目录不被修改。
"""

import argparse
import json
import os
import random
import shutil
import sys
from collections import defaultdict

# 默认点定义：必须与教师的原生定义一致，否则"人工真值 vs 教师坐标"比的不是同一个点。
# 教师（DWPose/RTMW/ViTPose++/Sapiens2）都按 COCO 关键点定义输出，
# 因此这里的点位语义以 COCO 官方为准，不要自行细化为"外眼角/耳垂/肩峰"等更细的标志。
DEFAULT_POINTS = [
    {"id": "left_eye", "name": "左眼（眼睛中心，COCO 定义）", "need": True},
    {"id": "right_eye", "name": "右眼（眼睛中心，COCO 定义）", "need": True},
    {"id": "left_shoulder", "name": "左肩（肩关节位置，COCO 定义）", "need": True},
    {"id": "right_shoulder", "name": "右肩（肩关节位置，COCO 定义）", "need": True},
    {"id": "left_ear", "name": "左耳（耳部代表点，COCO 定义）", "need": True},
    {"id": "right_ear", "name": "右耳（耳部代表点，COCO 定义）", "need": True},
    {"id": "nose", "name": "鼻（鼻尖，COCO 定义）", "need": True},
]

# COCO 17 点索引
COCO_KP = {
    "nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10, "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16,
}


def load_points(path):
    if not path:
        return DEFAULT_POINTS
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    pts = d.get("points_def") or d.get("points") or d
    if not isinstance(pts, list) or not pts:
        raise SystemExit("points 文件格式不对")
    out = []
    for p in pts:
        out.append({
            "id": p.get("id") or p.get("name"),
            "name": p.get("name") or p.get("id"),
            "need": p.get("need", True),
        })
    return out


def bbox_diag(bbox):
    return max(1e-6, (bbox[2] ** 2 + bbox[3] ** 2) ** 0.5)


def coco_samples(coco_path, points, pilot=False):
    """从 COCO json 生成候选样本：每个 annotation 一条人体记录。"""
    with open(coco_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if pilot:
        from collections import Counter
        counts = Counter(a["image_id"] for a in d["annotations"])
    imgs = {im["id"]: im for im in d.get("images", [])}
    samples = []
    for ann in d.get("annotations", []):
        if ann.get("iscrowd"):
            continue
        bbox = ann.get("bbox")
        if not bbox or bbox[2] <= 0 or bbox[3] <= 0:
            continue
        if pilot and (counts[ann["image_id"]] != 1 or bbox[3] < 220):
            continue
        kps = ann.get("keypoints")
        if not kps:
            continue
        # 统计需要标且 COCO 有标注的点数，用于分层
        nvis = 0
        nneed = 0
        for p in points:
            idx = COCO_KP.get(p["id"])
            if idx is None:
                continue
            nneed += 1
            if kps[idx * 3 + 2] > 0:
                nvis += 1
        if pilot:
            nvis = sum(kps[i * 3 + 2] == 2 for i in range(7))
            if nvis < 5:
                continue
        if nneed == 0:
            continue
        ratio = nvis / nneed
        im = imgs.get(ann["image_id"])
        if not im:
            continue
        samples.append({
            "image_id": ann["image_id"],
            "annotation_id": ann.get("id"),
            "person_id": ann.get("id"),          # 近似：一个 annotation 一个人
            "file_name": im["file_name"],
            "width": im.get("width"),
            "height": im.get("height"),
            "bbox": bbox,
            "bbox_diag": bbox_diag(bbox),
            "visible_ratio": round(ratio, 3),
            "layer": "full" if ratio >= 0.999 else ("partial" if ratio >= 0.5 else "low"),
        })
    return samples


def plain_samples(image_dir, points):
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    out = []
    for fn in sorted(os.listdir(image_dir)):
        if os.path.splitext(fn)[1].lower() not in exts:
            continue
        out.append({
            "image_id": fn,
            "annotation_id": None,
            "person_id": fn,
            "file_name": fn,
            "width": None, "height": None,
            "bbox": None, "bbox_diag": None,
            "visible_ratio": None,
            "layer": "unknown",
        })
    return out


def available_targets(samples, images):
    """当前网页按文件名存点，每图取最大可用人体框。"""
    targets = {}
    for item in samples:
        name = item["file_name"]
        if os.path.basename(name) != name:
            raise ValueError(f"需要扁平图片目录，发现嵌套路径 {name}")
        key = name.casefold()
        if key not in targets:
            if os.path.isfile(os.path.join(images, name)):
                targets[key] = item
            continue
        old = targets[key]
        if old["file_name"] != name:
            raise ValueError(f"图片名称仅大小写不同 {name}")
        box, prior = item["bbox"], old["bbox"]
        if box and prior and box[2] * box[3] > prior[2] * prior[3]:
            targets[key] = item
    return list(targets.values())


def stratified_pick(samples, limit, seed, person_field="person_id"):
    rng = random.Random(seed)
    # 按人/图去重
    seen = set()
    uniq = []
    for s in samples:
        key = s.get(person_field) or s["file_name"]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s)
    # 分层：full / partial / low / unknown
    buckets = defaultdict(list)
    for s in uniq:
        buckets[s["layer"]].append(s)
    for b in buckets.values():
        rng.shuffle(b)

    order = ["full", "partial", "low", "unknown"]
    picked = []
    # 按层比例分配（保证长尾不全被淹）
    if len(uniq) <= limit:
        picked = uniq[:]
    else:
        weights = {"full": 0.5, "partial": 0.3, "low": 0.2, "unknown": 1.0}
        avail = {k: len(v) for k, v in buckets.items() if v}
        wsum = sum(weights.get(k, 0.1) * avail[k] for k in avail)
        for k in order:
            if k not in buckets:
                continue
            quota = int(round(limit * (weights.get(k, 0.1) * avail[k]) / wsum))
            picked.extend(buckets[k][:quota])
        # 补齐/裁剪（用 id 集合避免 O(N*limit) 的慢比较，33 万条时差别很大）
        picked_ids = {id(s) for s in picked}
        rest = [s for k in order for s in buckets.get(k, []) if id(s) not in picked_ids]
        rng.shuffle(rest)
        while len(picked) < limit and rest:
            picked.append(rest.pop())
        picked = picked[:limit]
    rng.shuffle(picked)
    return picked


README_TMPL = """标注任务包 · 正姿项目人工真值核验
=====================================

一共 {n} 张图片。请按下面的步骤在本机浏览器完成标注（不需要装任何软件/模型）。

第 1 步：打开标注器
  双击 annotator.html（用 Chrome/Edge 打开）。

第 2 步：载入图片
  点左上角「选择图片文件夹」→ 选中本任务包的 images 文件夹。

第 3 步：载入点定义
  点「载入点定义(points.json)」→ 选择本包里的 points.json。

第 4 步：填写标注者
  右上角「标注者」填你的名字缩写（如 lyc）。

第 5 步：开始标点
  * 先在左侧点选一个点（如 1. 左眼中心），然后在图片对应位置单击。
  * 标完一个点会自动跳到下一个未标点。
  * 快捷键：1-9 选点，Enter 下一张，N 标为不可标注，Ctrl+Z 撤销。

标注铁律：
  1) 点被遮挡 / 太模糊 / 图中没有这个人 → 点「标为不可标注」，不要瞎猜。
  2) 按 points.json 里每点的定义统一口径，组内一致。
  3) 不要旋转、裁剪、放大导出图片。
  4) 多人图只标青色虚线框指定的人。无法确定目标时请反馈给分配者。

第 6 步：提交
  全部完成后点右上角「导出标注 JSON」，把下载的 annotations_*.json 发回给任务分配者。
  进度会自动保存在本机浏览器里，中途关闭可下次继续（用同一个标注者名字）。

本包内文件：
  images/            待标图片
  points.json        点定义
  task_manifest.json 抽样清单（分配者用）
  annotator.html     标注器（随包发送）
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="图片目录")
    ap.add_argument("--coco", default=None, help="COCO keypoints json（可选，用于分层抽样）")
    ap.add_argument("--points", default=None, help="点定义 json（可选）")
    ap.add_argument("--limit", type=int, default=300, help="抽样数量")
    ap.add_argument("--out", required=True, help="输出任务包目录")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--person-field", default="person_id")
    ap.add_argument("--annotator-html", default=None, help="annotator.html 路径（默认与脚本同目录）")
    ap.add_argument("--exclude-out", default=None,
                    help="训练排除清单输出路径（默认 <out>/exclude_from_training.txt）")
    ap.add_argument("--pilot", action="store_true", help="生成 20 张头肩互检练习包")
    args = ap.parse_args()
    if args.pilot:
        if not args.coco or args.points or os.path.exists(args.out):
            ap.error("--pilot 需要 --coco、默认七点和未创建的输出目录")
        args.limit = 20

    if not os.path.isdir(args.images):
        raise SystemExit("图片目录不存在: " + args.images)

    points = load_points(args.points)

    if args.coco:
        if not os.path.isfile(args.coco):
            raise SystemExit("coco json 不存在: " + args.coco)
        samples = coco_samples(args.coco, points, args.pilot)
        print("[i] COCO 候选人体记录: %d" % len(samples))
    else:
        samples = plain_samples(args.images, points)
        print("[i] 候选图片: %d" % len(samples))

    pool = available_targets(samples, args.images)
    print(f"[i] 可用且文件名唯一的图片 {len(pool)} 张")
    if not pool or args.limit <= 0:
        ap.error("需要可用图片和正数抽样量")
    if args.pilot:
        rng = random.Random(args.seed)
        picked = []
        for layer, size in (("full", 12), ("partial", 8)):
            group = [s for s in pool if s["layer"] == layer]
            if len(group) < size:
                ap.error(f"{layer} 只有 {len(group)} 张，需要 {size} 张")
            picked.extend(rng.sample(group, size))
        rng.shuffle(picked)
        if len({s["file_name"] for s in picked}) != 20:
            ap.error("图片文件名重复")
    else:
        picked = stratified_pick(pool, args.limit, args.seed, args.person_field)
    print("[i] 抽样: %d 条" % len(picked))

    out = args.out
    out_img = os.path.join(out, "images")
    if os.path.isdir(out_img) and os.listdir(out_img):
        ap.error("输出图片目录非空，请指定新目录以免混入旧任务")
    os.makedirs(out_img, exist_ok=True)

    copied = 0
    for s in picked:
        src = os.path.join(args.images, s["file_name"])
        if not os.path.isfile(src):
            ap.error(f"抽样后图片已不存在 {src}")
        shutil.copy2(src, os.path.join(out_img, s["file_name"]))
        copied += 1
    print(f"[i] 实际复制 {copied} 张，目标 {args.limit} 张")
    with open(os.path.join(out, "points.json"), "w", encoding="utf-8") as f:
        json.dump({"points_def": points}, f, ensure_ascii=False, indent=2)

    manifest = {
        "created_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "limit": args.limit,
        "points_count": len(points),
        "images_source": os.path.abspath(args.images),
        "coco_source": os.path.abspath(args.coco) if args.coco else None,
        "n_requested": args.limit,
        "n_copied": copied,
        "n_missing": 0,
        "missing": [],
        "samples": picked,
        "note": "本批为人工真值批次：不得进入训练/校准，只用于核验教师标签与最终独立测试。",
    }
    if args.pilot:
        manifest["note"] = "仅供双人互检练习，不能作为独立测试或校准数据。"
        manifest.pop("images_source")
        manifest.pop("coco_source")
        manifest["created_at"] = manifest["created_at"][:10]
    with open(os.path.join(out, "task_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out, "README.txt"), "w", encoding="utf-8") as f:
        if args.pilot:
            f.write("仅供口径练习。两人使用不同代号独立完成，每图七点，遮挡选不可标。不能用于独立测试。\n")
        f.write(README_TMPL.format(n=copied))

    # 训练排除清单：这批图片已用于人工真值，必须从训练池排除，保证"独立"
    exclude_path = args.exclude_out or os.path.join(out, "exclude_from_training.txt")
    with open(exclude_path, "w", encoding="utf-8") as f:
        f.write("# 本批人工真值图片：训练池必须排除这些文件（每行一个文件名）\n")
        f.write("# 生成时间：%s  seed=%s\n" % (manifest["created_at"], args.seed))
        for s in picked:
            f.write(s["file_name"] + "\n")
    print("[i] 训练排除清单: %s（%d 个文件名）" % (exclude_path, len(picked)))

    # 附带标注器
    html_src = args.annotator_html or os.path.join(os.path.dirname(os.path.abspath(__file__)), "annotator.html")
    if os.path.isfile(html_src):
        with open(html_src, encoding="utf-8") as f:
            html = f.read()
        boxes = {s["file_name"]: s["bbox"] for s in picked if s["bbox"]}
        marker = "const TARGET_BOXES = {};"
        if boxes and marker not in html:
            print("[!] 自定义标注器没有目标框，请先确认多人图标注对象")
        payload = json.dumps(boxes).replace("<", r"\u003c")
        with open(os.path.join(out, "annotator.html"), "w", encoding="utf-8") as f:
            f.write(html.replace(marker, f"const TARGET_BOXES = {payload};"))
        print("[i] 已附带 annotator.html")
    else:
        print("[!] 未找到 annotator.html，请手动复制：", html_src)

    print("\n完成 → %s" % os.path.abspath(out))
    print("发给标注者的就整个文件夹打包（或连同 annotator.html）。")


if __name__ == "__main__":
    main()
