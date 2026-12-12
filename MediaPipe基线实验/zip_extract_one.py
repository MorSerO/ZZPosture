#!/usr/bin/env python3
"""zip_extract_one.py —— 只从远端 zip 里抽取指定成员（用 HTTP Range）

背景：COCO annotations_trainval2017.zip 有 241MB，而本项目只需要里面的
      person_keypoints_val2017.json（约 24MB 未压缩）。慢速网络下整包下载不可行。

原理：
  1. 取文件尾部，解析 EOCD（End Of Central Directory）得到中央目录位置
  2. 取中央目录，解析出每个成员的 local header offset / compressed size
  3. 只对目标成员取其 local header + 压缩数据（Range 请求）
  4. 按 compression method 解压（8=deflate, 0=store）

用法：
  python zip_extract_one.py --url http://.../annotations_trainval2017.zip \
      --member person_keypoints_val2017.json --out ./data/person_keypoints_val2017.json
"""
import argparse
import os
import struct
import sys
import urllib.request
import zlib

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def fetch_range(url, start, end):
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Range": "bytes=%d-%d" % (start, end)})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def file_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def find_eocd(url, size):
    """从尾部找 EOCD 签名"""
    tail_len = min(size, 128 * 1024)
    tail = fetch_range(url, size - tail_len, size - 1)
    sig = b"PK\x05\x06"
    pos = tail.rfind(sig)
    if pos < 0:
        sys.exit("找不到 EOCD（可能是 zip64 或非标准 zip）")
    eocd = tail[pos:pos + 22]
    (_, disk, cd_disk, n_this, n_total, cd_size, cd_offset,
     comment_len) = struct.unpack("<IHHHHIIH", eocd)
    return pos, tail_len, (n_total, cd_size, cd_offset)


def read_central_dir(url, size, cd_offset, cd_size):
    data = fetch_range(url, cd_offset, cd_offset + cd_size - 1)
    entries = []
    off = 0
    while off + 46 <= len(data):
        if data[off:off + 4] != b"PK\x01\x02":
            break
        (sig, ver_made, ver_need, flags, method, mtime, mdate, crc,
         csize, usize, fnlen, extralen, cmtlen, disk_start, int_attr,
         ext_attr, local_off) = struct.unpack("<IHHHHHHIIIHHHHHII", data[off:off + 46])
        name_start = off + 46
        name = data[name_start:name_start + fnlen].decode("utf-8", "replace")
        entries.append({
            "name": name, "method": method, "csize": csize, "usize": usize,
            "local_off": local_off, "flags": flags, "crc": crc,
        })
        off = name_start + fnlen + extralen + cmtlen
    return entries


def extract_member(url, entry, out_path):
    # 读 local header（30 字节 + 文件名 + extra）
    lh = fetch_range(url, entry["local_off"], entry["local_off"] + 30 + 4096 - 1)
    if lh[:4] != b"PK\x03\x04":
        sys.exit("local header 签名不对")
    (sig, ver, flags, method, mtime, mdate, crc, csize, usize,
     fnlen, extralen) = struct.unpack("<IHHHHHIIIHH", lh[:30])
    data_start = entry["local_off"] + 30 + fnlen + extralen
    csize = entry["csize"] or csize
    print("[i] 成员 %s: 压缩 %d 字节 / 原始 %d 字节，method=%d"
          % (entry["name"], csize, entry["usize"], entry["method"]))
    print("[i] 抓取数据区 bytes=%d-%d" % (data_start, data_start + csize - 1))
    raw = fetch_range(url, data_start, data_start + csize - 1)
    if len(raw) != csize:
        sys.exit("数据长度不符：%d != %d" % (len(raw), csize))
    if entry["method"] == 0:
        out = raw
    elif entry["method"] == 8:
        out = zlib.decompress(raw, -15)
    else:
        sys.exit("不支持的压缩方法: %d" % entry["method"])
    if len(out) != entry["usize"]:
        print("[!] 警告：解压后长度 %d != 预期 %d" % (len(out), entry["usize"]))
    with open(out_path, "wb") as f:
        f.write(out)
    print("[i] 已写出 %s (%.1f MB)" % (out_path, len(out) / 1024 ** 2))
    return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--member", default=None, help="zip 内文件名（可只给后缀匹配）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", action="store_true", help="只列出成员，不抽取")
    args = ap.parse_args()

    size = file_size(args.url)
    print("[i] 远端大小 %.1f MB" % (size / 1024 ** 2))
    pos, tail_len, (n_total, cd_size, cd_offset) = find_eocd(args.url, size)
    print("[i] 中央目录：offset=%d size=%d 成员数=%d" % (cd_offset, cd_size, n_total))
    entries = read_central_dir(args.url, size, cd_offset, cd_size)
    print("[i] 解析出 %d 个成员" % len(entries))

    if args.list:
        for e in entries:
            print("   %-42s %9d -> %9d" % (e["name"], e["csize"], e["usize"]))
        return

    if not args.member or not args.out:
        sys.exit("需要 --member 与 --out（或用 --list 只看成员）")

    target = None
    for e in entries:
        if e["name"] == args.member or e["name"].endswith("/" + args.member) or args.member in e["name"]:
            target = e
            break
    if target is None:
        print("[!] 没找到 %s。可用成员：" % args.member)
        for e in entries:
            print("   ", e["name"])
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    extract_member(args.url, target, args.out)


if __name__ == "__main__":
    main()
