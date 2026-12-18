#!/usr/bin/env python3
"""select_images.py —— 按项目既有协议从 COCO val2017 抽 1000 张可评测图片

协议（对齐 17 点实验报告）：
  * 只保留 category=person、iscrowd=0、num_keypoints>0、bbox 宽高与 area>0 的人体
  * 至少有 1 个这样的人体的图片才算候选
  * 固定 seed 无放回随机抽 1000 张

输出：
  ids.txt        图片 id（每行一个，供 fetch_images.py 用）
  pool.json      候选池统计与抽样元信息（可复现）

注意：本脚本按报告描述实现；若与 17 点实验的实际 image id 清单不完全一致，
      严格对比需用 tmy 机器上的原清单重跑（--ids-from 可直接指定清单）。
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261030)
    args = ap.parse_args()

    with open(args.annotations, encoding="utf-8") as f:
        d = json.load(f)

    valid_img = set()
    n_ann_total = 0
    n_ann_valid = 0
    for a in d["annotations"]:
        n_ann_total += 1
        if a.get("iscrowd"):
            continue
        if a.get("category_id") != 1:
            continue
        if a.get("num_keypoints", 0) <= 0:
            continue
        bb = a.get("bbox") or []
        if len(bb) < 4 or bb[2] <= 0 or bb[3] <= 0:
            continue
        area = a.get("area", bb[2] * bb[3])
        if not area or area <= 0:
            continue
        n_ann_valid += 1
        valid_img.add(a["image_id"])

    pool = sorted(valid_img)
    print("[i] 标注总数 %d，有效非crowd人体 %d，候选图片 %d 张"
          % (n_ann_total, n_ann_valid, len(pool)))
    print("[i] 候选池占 val2017 全部图片的 %.1f%%" % (100.0 * len(pool) / len(d["images"])))

    rng = random.Random(args.seed)
    n = min(args.n, len(pool))
    picked = rng.sample(pool, n)
    picked.sort()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "ids.txt"), "w", encoding="utf-8") as f:
        for i in picked:
            f.write("%012d\n" % i)

    meta = {
        "annotations": os.path.abspath(args.annotations),
        "n_images_total_in_val": len(d["images"]),
        "n_annotations": n_ann_total,
        "n_valid_person_annotations": n_ann_valid,
        "pool_size": len(pool),
        "sampled": len(picked),
        "seed": args.seed,
        "protocol": "category=person, iscrowd=0, num_keypoints>0, bbox w/h/area>0; 每图至少 1 个有效人体; 固定 seed 无放回抽样",
    }
    with open(os.path.join(args.out_dir, "pool.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[i] 抽样 %d 张，seed=%d -> %s" % (len(picked), args.seed,
                                          os.path.join(args.out_dir, "ids.txt")))
    print("[!] 与 17 点实验的 1000 张是否完全一致取决于原实现；严格对比请用原 image id 清单。")


if __name__ == "__main__":
    main()
