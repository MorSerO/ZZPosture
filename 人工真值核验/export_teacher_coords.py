#!/usr/bin/env python3
"""export_teacher_coords.py —— 从教师标签库导出 eval 所需的 teacher_coords.json

背景：eval_vs_teachers.py 需要一个 teacher_coords.json，格式为
{
  "images": {
     "000001.jpg": {"bbox": [x,y,w,h],
                    "teachers": {"dwpose-l-384": {"left_eye": [x,y], ...}}}
  }
}
本脚本从你们的 SQLite 标签库（默认 work/data/index.sqlite）导出这个文件。

因为不同版本的库表名/字段名可能不同，脚本提供三种用法：

  1) 先看结构（推荐第一步）：
     python export_teacher_coords.py --db work/data/index.sqlite --inspect

  2) 自动探测并导出（字段名常见时可直接成功）：
     python export_teacher_coords.py --db work/data/index.sqlite \
         --points points.json --out teacher_coords.json

  3) 自己写 SQL（最可靠）——查询必须返回这些列：
     file_name, teacher, point, x, y   （可选 bbox_x,bbox_y,bbox_w,bbox_h）
     python export_teacher_coords.py --db work/data/index.sqlite \
         --sql "SELECT ... " --out teacher_coords.json

点ID约定：导出文件中点的 id 必须与标注器 points.json 的 id 一致
（left_eye / right_eye / left_shoulder / right_shoulder / left_ear / right_ear / nose ...）。
若库里用的是索引或其它名字，用 --point-map 提供一个映射 json：
  {"0": "nose", "1": "left_eye", ...}   或   {"coco_0": "nose", ...}
"""

import argparse
import json
import os
import sqlite3
import sys

CAND_FILE = ["file_name", "filename", "image", "image_name", "img", "img_name", "path", "rel_path"]
CAND_TEACHER = ["teacher", "teacher_id", "model", "model_id", "teacher_name"]
CAND_POINT = ["point", "point_id", "keypoint", "keypoint_id", "kp", "kp_id", "idx", "index", "name"]
CAND_X = ["x", "px", "coord_x", "cx"]
CAND_Y = ["y", "py", "coord_y", "cy"]
CAND_BX = ["bbox_x", "bx", "x1"]
CAND_BY = ["bbox_y", "by", "y1"]
CAND_BW = ["bbox_w", "bw", "w", "width"]
CAND_BH = ["bbox_h", "bh", "h", "height"]


def pick(cols, cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    for c in cols:
        for cand in cands:
            if cand in c.lower():
                return c
    return None


def inspect(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    cur.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') ORDER BY name")
    rows = cur.fetchall()
    print("=" * 78)
    print("数据库结构与行数:", db)
    print("=" * 78)
    for name, typ in rows:
        try:
            cur.execute('SELECT COUNT(*) FROM "%s"' % name)
            n = cur.fetchone()[0]
        except Exception as e:
            n = "?"
        print("\n[%s] %s  行数=%s" % (typ, name, n))
        try:
            cur.execute('PRAGMA table_info("%s")' % name)
            for c in cur.fetchall():
                print("    %-24s %-12s pk=%s" % (c[1], c[2], c[5]))
        except Exception as e:
            print("    (无法读取列:", e, ")")
    con.close()
    print("\n提示：用 --sql 精确导出，或直接自动探测（--points）。")


CAND_FK = ["sample_id", "image_id", "samp_id", "img_id", "sample", "image", "sid"]


def table_cols(cur, t):
    cur.execute('PRAGMA table_info("%s")' % t)
    return [r[1] for r in cur.fetchall()]


def tables(con):
    cur = con.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') ORDER BY name")
    return [r[0] for r in cur.fetchall()]


def auto_sql(db, point_map):
    """先找单表（含全部列）；找不到再找"标签表 + 样本表"按外键 JOIN。"""
    con = sqlite3.connect(db)
    cur = con.cursor()
    all_tables = tables(con)

    # ---- 情况 1：单表含全部列 ----
    for t in all_tables:
        cols = table_cols(cur, t)
        f = pick(cols, CAND_FILE)
        te = pick(cols, CAND_TEACHER)
        p = pick(cols, CAND_POINT)
        x = pick(cols, CAND_X)
        y = pick(cols, CAND_Y)
        if all([f, te, p, x, y]):
            bx, by, bw, bh = pick(cols, CAND_BX), pick(cols, CAND_BY), pick(cols, CAND_BW), pick(cols, CAND_BH)
            sel = '"%s" AS file_name, "%s" AS teacher, "%s" AS point, "%s" AS x, "%s" AS y' % (f, te, p, x, y)
            if all([bx, by, bw, bh]) and len({bx, by, bw, bh}) == 4:
                sel += ', "%s" AS bbox_x, "%s" AS bbox_y, "%s" AS bbox_w, "%s" AS bbox_h' % (bx, by, bw, bh)
            con.close()
            return "SELECT %s FROM \"%s\"" % (sel, t)

    # ---- 情况 2：标签表(teacher,point,x,y[,fk]) + 样本表(file_name,id,bbox...) ----
    for t in all_tables:
        cols = table_cols(cur, t)
        te = pick(cols, CAND_TEACHER)
        p = pick(cols, CAND_POINT)
        x = pick(cols, CAND_X)
        y = pick(cols, CAND_Y)
        if not all([te, p, x, y]):
            continue
        fk = pick(cols, CAND_FK)
        if not fk:
            continue
        # 找到含 file_name 且主键 = fk 中对应名的样本表
        for st in all_tables:
            if st == t:
                continue
            scols = table_cols(cur, st)
            sf = pick(scols, CAND_FILE)
            if not sf:
                continue
            # 样本表主键：优先同名 fk；否则 id/sample_id
            candidates = [fk] if fk in scols else []
            for pid in ("id", "sample_id", "image_id", "sid", "uid"):
                if pid in scols and pid not in candidates:
                    candidates.append(pid)
            if not candidates:
                continue
            join_key = candidates[0]
            bx, by, bw, bh = pick(scols, CAND_BX), pick(scols, CAND_BY), pick(scols, CAND_BW), pick(scols, CAND_BH)
            sel = ('s."%s" AS file_name, l."%s" AS teacher, l."%s" AS point, '
                   'l."%s" AS x, l."%s" AS y') % (sf, te, p, x, y)
            if all([bx, by, bw, bh]) and len({bx, by, bw, bh}) == 4:
                sel += ', s."%s" AS bbox_x, s."%s" AS bbox_y, s."%s" AS bbox_w, s."%s" AS bbox_h' % (bx, by, bw, bh)
            sql = 'SELECT %s FROM "%s" l JOIN "%s" s ON l."%s" = s."%s"' % (sel, t, st, fk, join_key)
            con.close()
            return sql

    con.close()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="标签库 sqlite 路径，例如 work/data/index.sqlite")
    ap.add_argument("--inspect", action="store_true", help="只打印表结构")
    ap.add_argument("--sql", default=None, help="自定义 SQL（返回 file_name,teacher,point,x,y[,bbox_*]）")
    ap.add_argument("--points", default=None, help="points.json，用于过滤只导出需要的点")
    ap.add_argument("--point-map", default=None, help="点ID映射 json（库里ID -> 标注器点ID）")
    ap.add_argument("--out", default="teacher_coords.json")
    ap.add_argument("--only-need", action="store_true", default=True, help="只导出 points.json 里 need=true 的点")
    args = ap.parse_args()

    if not os.path.isfile(args.db):
        raise SystemExit("数据库不存在: " + args.db)

    if args.inspect:
        inspect(args.db)
        return

    pmap = {}
    if args.point_map:
        pmap = json.load(open(args.point_map, encoding="utf-8"))
        pmap = {str(k): v for k, v in pmap.items()}

    want_points = None
    if args.points:
        pdoc = json.load(open(args.points, encoding="utf-8"))
        pts = pdoc.get("points_def") or pdoc.get("points") or pdoc
        want_points = {p["id"] for p in pts if p.get("need", True)}

    sql = args.sql or auto_sql(args.db, pmap)
    if not sql:
        raise SystemExit(
            "自动探测失败：没找到同时含 file_name/teacher/point/x/y 的表。\n"
            "请先运行 --inspect 看结构，再用 --sql 指定查询，例如：\n"
            "  --sql \"SELECT image_name AS file_name, model AS teacher, kp_name AS point, cx AS x, cy AS y FROM labels\""
        )

    print("[i] SQL:", sql[:200] + ("..." if len(sql) > 200 else ""))
    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    cur.execute(sql)

    images = {}
    n_rows = 0
    n_used = 0
    for r in cur:
        n_rows += 1
        try:
            fn = r["file_name"]
            teacher = r["teacher"]
            raw_point = str(r["point"])
            x, y = r["x"], r["y"]
        except Exception:
            raise SystemExit("SQL 结果缺少必需列 file_name/teacher/point/x/y")
        if fn is None or teacher is None or x is None or y is None:
            continue
        point = pmap.get(raw_point, raw_point)
        if want_points is not None and point not in want_points:
            continue
        fn = os.path.basename(str(fn).replace("\\", "/"))
        rec = images.setdefault(fn, {"teachers": {}})
        # bbox（若 SQL 提供了）
        keys = r.keys()
        if all(k in keys for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")):
            try:
                rec.setdefault("bbox", [float(r["bbox_x"]), float(r["bbox_y"]),
                                        float(r["bbox_w"]), float(r["bbox_h"])])
            except Exception:
                pass
        points = rec["teachers"].setdefault(str(teacher), {})
        if point in points:
            raise SystemExit(f"{fn} {teacher} {point} 重复，需按任务清单筛选同一人体后再导出")
        points[point] = [float(x), float(y)]
        n_used += 1

    con.close()

    if not images:
        raise SystemExit("导出为空：检查 SQL 或 --points 过滤条件")

    doc = {
        "coordinate_space": "original_pixel_xy",
        "source_db": os.path.abspath(args.db),
        "n_images": len(images),
        "n_rows_used": n_used,
        "images": images,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    print("[i] 读取 %d 行，使用 %d 行" % (n_rows, n_used))
    print("[i] 输出 %s：%d 张图片" % (args.out, len(images)))
    if "bbox" not in next(iter(images.values())):
        print("[!] 导出的图片没有 bbox —— eval 需要 bbox 对角线做归一化。")
        print("    请用 --sql 带上 bbox 列，或让 eval 使用 task_manifest.json（--manifest）。")


if __name__ == "__main__":
    main()
