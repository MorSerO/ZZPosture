#!/usr/bin/env python3
"""eval_vs_teachers.py —— 人工真值 vs 教师坐标 误差核验（A 类·有部署成员使用）

输入：
  1) 一个或多个标注器导出的 annotations_*.json（annotator.html 导出）
  2) 教师坐标 teacher_coords.json
  3) 可选：task_manifest.json（提供 bbox 对角线，用于归一化）

输出：
  * 终端打印 逐教师 × 逐点 误差汇总表
  * CSV（UTF-8 BOM，Excel 可直接打开）
  * 若给多个标注文件，额外输出 标注者间一致性（人类互检）结果

teacher_coords.json 约定（二选一，key 为文件名）：
{
  "images": {
    "000001.jpg": {
      "bbox": [x, y, w, h],              // 可选（manifest 里也有时可不填）
      "teachers": {
        "dwpose-l-384":  {"left_eye": [x, y], "right_shoulder": [x, y], ...},
        "rtmw-l-384":    {"left_eye": [x, y], ...}
      }
    }
  }
}
说明：某个教师缺该点时可省略该 key 或写 null；缺 bbox 时从 manifest 兜底。

用法：
  python eval_vs_teachers.py --annotations ./in/annotations_lyc_2026-11-22.json \
      --teachers ./in/teacher_coords.json --manifest ./task/task_manifest.json \
      --out ./out/teacher_human_validation.csv
"""

import argparse
import csv
import json
import os
import statistics as st


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def norm_name(s):
    return os.path.basename(str(s)).strip()


def build_bbox_index(teacher_doc, manifest_doc):
    """文件名 -> bbox 对角线长度（用人体框对角线归一化）"""
    idx = {}
    if teacher_doc:
        for k, v in (teacher_doc.get("images") or {}).items():
            bb = v.get("bbox")
            if bb and len(bb) >= 4 and bb[2] > 0 and bb[3] > 0:
                idx[norm_name(k)] = (bb[2] ** 2 + bb[3] ** 2) ** 0.5
    if manifest_doc:
        for s in manifest_doc.get("samples", []):
            fn = norm_name(s.get("file_name"))
            bb = s.get("bbox")
            if fn not in idx and bb and len(bb) >= 4 and bb[2] > 0 and bb[3] > 0:
                idx[fn] = (bb[2] ** 2 + bb[3] ** 2) ** 0.5
            elif fn not in idx and s.get("bbox_diag"):
                idx[fn] = float(s["bbox_diag"])
    return idx


def pct(vals, q):
    """简单分位数（线性插值）"""
    if not vals:
        return float("nan")
    v = sorted(vals)
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    frac = pos - lo
    return v[lo] * (1 - frac) + v[hi] * frac


def verdict(pck05):
    if pck05 is None:
        return "无数据"
    if pck05 >= 0.90:
        return "可信"
    if pck05 >= 0.80:
        return "一般"
    return "可疑"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", nargs="+", required=True, help="标注器导出的 json（可多个）")
    ap.add_argument("--teachers", required=True, help="teacher_coords.json")
    ap.add_argument("--manifest", default=None, help="task_manifest.json（可选，补 bbox）")
    ap.add_argument("--out", required=True, help="输出 CSV 路径")
    args = ap.parse_args()

    ann_docs = [load_json(p) for p in args.annotations]
    teacher_doc = load_json(args.teachers)
    manifest_doc = load_json(args.manifest) if args.manifest else None

    diag = build_bbox_index(teacher_doc, manifest_doc)
    teachers = teacher_doc.get("images") or {}

    # 点定义（取第一个标注文件的，或教师侧并集）
    points = [p["id"] for p in ann_docs[0].get("points_def", []) if p.get("need", True)]
    if not points:
        raise SystemExit("标注文件里没有 points_def")
    point_names = {p["id"]: p.get("name", p["id"]) for p in ann_docs[0].get("points_def", [])}

    # --- 逐教师 × 逐点 统计 ---
    # acc[(teacher, point)] = {"px": [], "norm": [], "dx": [], "dy": []}
    acc = {}
    n_pairs = 0
    skipped_no_diag = set()
    skipped_no_teacher = 0

    for doc in ann_docs:
        for img, rec in (doc.get("annotations") or {}).items():
            fn = norm_name(img)
            tinfo = teachers.get(fn) or teachers.get(img)
            if not tinfo:
                skipped_no_teacher += 1
                continue
            L = diag.get(fn)
            if not L:
                skipped_no_diag.add(fn)
                continue
            tmap = tinfo.get("teachers") or {}
            for pt in points:
                g = rec.get(pt)
                if not isinstance(g, list) or len(g) != 2:
                    continue  # 人工标了“不可标”或未标，跳过该点
                for tname, tpts in tmap.items():
                    p = (tpts or {}).get(pt)
                    if not isinstance(p, list) or len(p) != 2:
                        continue
                    d_px = ((p[0] - g[0]) ** 2 + (p[1] - g[1]) ** 2) ** 0.5
                    key = (tname, pt)
                    a = acc.setdefault(key, {"px": [], "norm": [], "dx": [], "dy": []})
                    a["px"].append(d_px)
                    a["norm"].append(d_px / L)
                    a["dx"].append(p[0] - g[0])
                    a["dy"].append(p[1] - g[1])
                    n_pairs += 1

    rows = []
    for (tname, pt), a in sorted(acc.items(), key=lambda kv: (kv[0][0], points.index(kv[0][1]))):
        norms = a["norm"]
        pck05 = sum(1 for v in norms if v <= 0.05) / len(norms) if norms else None
        pck10 = sum(1 for v in norms if v <= 0.10) / len(norms) if norms else None
        rows.append({
            "teacher": tname,
            "point": pt,
            "point_name": point_names.get(pt, pt),
            "n": len(norms),
            "MAE_px": round(st.mean(a["px"]), 2) if a["px"] else "",
            "MAE_norm": round(st.mean(norms), 5) if norms else "",
            "median_norm": round(pct(norms, 0.5), 5) if norms else "",
            "P95_norm": round(pct(norms, 0.95), 5) if norms else "",
            "bias_dx_px": round(st.mean(a["dx"]), 2) if a["dx"] else "",
            "bias_dy_px": round(st.mean(a["dy"]), 2) if a["dy"] else "",
            "PCK@0.05": round(pck05, 4) if pck05 is not None else "",
            "PCK@0.10": round(pck10, 4) if pck10 is not None else "",
            "判决": verdict(pck05),
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["teacher","point","point_name","n","MAE_px","MAE_norm","median_norm",
                            "P95_norm","bias_dx_px","bias_dy_px","PCK@0.05","PCK@0.10","判决"])
        w.writeheader()
        w.writerows(rows)

    # --- 终端汇总 ---
    print("=" * 78)
    print("人工真值 vs 教师坐标 · 误差核验")
    print("=" * 78)
    print("标注文件: %s" % ", ".join(os.path.basename(p) for p in args.annotations))
    print("配对样本数(点×教师): %d" % n_pairs)
    if skipped_no_teacher:
        print("[!] 跳过：教师侧无对应图片 %d 次" % skipped_no_teacher)
    if skipped_no_diag:
        print("[!] 跳过：缺 bbox 对角线 %d 张（如 %s）" % (len(skipped_no_diag), list(skipped_no_diag)[:3]))

    if not rows:
        print("\n没有可统计的点对。请检查：图片文件名是否对齐、教师坐标是否有这些点、manifest 是否有 bbox。")
        return

    hdr = "%-22s %-16s %5s %9s %9s %9s %8s %8s" % ("teacher", "point", "n", "MAE_px", "MAE_norm", "P95_norm", "PCK.05", "判决")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print("%-22s %-16s %5d %9s %9s %9s %8s %8s" % (
            r["teacher"], r["point"], r["n"], r["MAE_px"], r["MAE_norm"],
            r["P95_norm"], r["PCK@0.05"], r["判决"]))

    # --- 多标注者一致性 ---
    if len(ann_docs) >= 2:
        pairs = []
        for i in range(len(ann_docs)):
            for j in range(i + 1, len(ann_docs)):
                A, B = ann_docs[i], ann_docs[j]
                for img, ra in (A.get("annotations") or {}).items():
                    rb = (B.get("annotations") or {}).get(img)
                    if not rb:
                        continue
                    fn = norm_name(img)
                    L = diag.get(fn)
                    if not L:
                        continue
                    for pt in points:
                        ga, gb = ra.get(pt), rb.get(pt)
                        if isinstance(ga, list) and isinstance(gb, list):
                            d = ((ga[0]-gb[0])**2 + (ga[1]-gb[1])**2) ** 0.5
                            pairs.append((d, d / L))
        if pairs:
            pa = [p[0] for p in pairs]
            pn = [p[1] for p in pairs]
            print("\n" + "=" * 78)
            print("标注者间一致性（人类互检，%d 对点）" % len(pairs))
            print("  平均像素差: %.2f px ｜ 归一化平均: %.5f ｜ 归一化 P95: %.5f"
                  % (st.mean(pa), st.mean(pn), pct(pn, 0.95)))
            print("  （人类互检差异越小，说明标注口径越统一；它也是教师误差的对照基线）")

    print("\nCSV 已写出: %s" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
