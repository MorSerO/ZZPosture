#!/usr/bin/env python3
"""并行分块下载（利用 HTTP Range），用于慢速单连接环境。

用法：
  python fast_download.py --url http://... --out file.zip --chunks 8
断点续传：已完成的分块文件会被复用（<out>.partN）。
"""
import argparse
import os
import sys
import threading
import time
import urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
lock = threading.Lock()
done_bytes = [0]


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        size = int(r.headers.get("Content-Length", 0))
        ranges = (r.headers.get("Accept-Ranges") or "").lower()
    return size, ranges == "bytes"


def part_worker(url, start, end, path, idx, total):
    expect = end - start + 1
    if os.path.isfile(path) and os.path.getsize(path) == expect:
        with lock:
            done_bytes[0] += expect
        return True
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": UA, "Range": "bytes=%d-%d" % (start, end)})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != expect:
                raise ValueError("short read %d != %d" % (len(data), expect))
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            with lock:
                done_bytes[0] += expect
            return True
        except Exception as e:
            if attempt == 3:
                print("  [chunk %d] 失败: %s" % (idx, e))
                return False
            time.sleep(2 * (attempt + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=8)
    args = ap.parse_args()

    size, ok = head(args.url)
    if size <= 0:
        sys.exit("无法获取文件大小")
    print("[i] 大小 %.1f MB，Range 支持: %s，分 %d 块" % (size / 1024 ** 2, ok, args.chunks))
    if not ok:
        sys.exit("服务器不支持 Range，请改用单连接下载")

    n = args.chunks
    step = size // n
    spans = []
    for i in range(n):
        s = i * step
        e = size - 1 if i == n - 1 else (s + step - 1)
        spans.append((s, e))

    parts = ["%s.part%d" % (args.out, i) for i in range(n)]
    t0 = time.time()
    threads = []
    results = [False] * n

    def run(i):
        results[i] = part_worker(args.url, spans[i][0], spans[i][1], parts[i], i, n)

    for i in range(n):
        th = threading.Thread(target=run, args=(i,))
        th.start()
        threads.append(th)

    # 进度
    while any(t.is_alive() for t in threads):
        time.sleep(5)
        el = time.time() - t0
        with lock:
            d = done_bytes[0]
        print("  %.1f / %.1f MB  %.0f KB/s  %.0fs" % (
            d / 1024 ** 2, size / 1024 ** 2, d / 1024 / max(el, 1e-6), el))
    for t in threads:
        t.join()

    if not all(results):
        sys.exit("有分块失败，重跑可续传")

    # 合并
    print("[i] 合并分块 ...")
    with open(args.out, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    buf = f.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
    got = os.path.getsize(args.out)
    print("[i] 完成: %.1f MB（期望 %.1f MB）用时 %.0fs" % (
        got / 1024 ** 2, size / 1024 ** 2, time.time() - t0))
    if got != size:
        sys.exit("大小不一致！")
    for p in parts:
        os.remove(p)


if __name__ == "__main__":
    main()
