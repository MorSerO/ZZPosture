#!/usr/bin/env python3
"""下载 COCO val2017 指定图片（并发，绕开单请求延迟）。"""
import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def fetch(img_id, out_dir, base):
    fn = "%012d.jpg" % int(img_id)
    path = os.path.join(out_dir, fn)
    if os.path.isfile(path) and os.path.getsize(path) > 1024:
        return fn, "cached", os.path.getsize(path)
    url = base.rstrip("/") + "/" + fn
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if len(data) < 1024:
                raise ValueError("too small: %d" % len(data))
            with open(path, "wb") as f:
                f.write(data)
            return fn, "ok", len(data)
        except Exception as e:
            if attempt == 2:
                return fn, "fail:%s" % e, 0
            time.sleep(1.5 * (attempt + 1))
    return fn, "fail", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, help="image id 列表文件（每行一个，支持带或不带 .jpg）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--base", default="http://images.cocodataset.org/val2017")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ids = []
    with open(args.ids, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            s = s.replace(".jpg", "").strip()
            ids.append(s)
    print("[i] 待下载 %d 张，并发 %d" % (len(ids), args.workers))

    t0 = time.time()
    ok = cached = 0
    fails = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, i, args.out, args.base): i for i in ids}
        for fu in as_completed(futs):
            fn, st, size = fu.result()
            done += 1
            if st == "ok":
                ok += 1
            elif st == "cached":
                cached += 1
            else:
                fails.append((fn, st))
            if done % 50 == 0 or done == len(ids):
                el = time.time() - t0
                print("  %d/%d  成功%d 缓存%d 失败%d  %.1fs  (%.1f 张/秒)"
                      % (done, len(ids), ok, cached, len(fails), el, done / max(el, 1e-6)))

    el = time.time() - t0
    print("\n[i] 完成: 成功 %d，缓存 %d，失败 %d，用时 %.1fs" % (ok, cached, len(fails), el))
    if fails:
        print("[!] 失败示例:", fails[:5])
        with open(os.path.join(args.out, "_failed.txt"), "w", encoding="utf-8") as f:
            for fn, st in fails:
                f.write("%s\t%s\n" % (fn, st))
    total = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out)
                if f.endswith(".jpg"))
    print("[i] 目录总大小 %.1f MB" % (total / 1024 ** 2))


if __name__ == "__main__":
    main()
