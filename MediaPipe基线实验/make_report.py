#!/usr/bin/env python3
"""make_report.py —— 从实验结果自动生成 REPORT.md（避免手抄数字）

读取：
  out/crop_iou0/{summary.csv,per_image.csv,summary.json}
  out/full_iou0/{summary.csv,per_image.csv,summary.json}
输出：
  REPORT.md
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out")
POINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
          "left_shoulder", "right_shoulder"]
CN = {
    "nose": "鼻", "left_eye": "左眼", "right_eye": "右眼",
    "left_ear": "左耳", "right_ear": "右耳",
    "left_shoulder": "左肩", "right_shoulder": "右肩",
    "ALL(7点合并)": "7 点合并",
}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(which):
    d = os.path.join(OUT, which)
    return {
        "summary": read_csv(os.path.join(d, "summary.csv")),
        "per": read_csv(os.path.join(d, "per_image.csv")),
        "meta": json.load(open(os.path.join(d, "summary.json"), encoding="utf-8")),
    }


def pct(x):
    return "%.2f%%" % (100.0 * x) if x != "" else "—"


def iou_hist(per):
    """每人一条 iou（同一人多个点重复，按人-图去重）"""
    seen = {}
    for r in per:
        key = (r["image_id"], r["gt_index"])
        if key in seen:
            continue
        try:
            seen[key] = float(r["iou"] or 0)
        except ValueError:
            seen[key] = 0.0
    vals = list(seen.values())
    n = len(vals)
    if not n:
        return None
    return {
        "n_person": n,
        "n_iou0": sum(1 for v in vals if v <= 0),
        "ge05": sum(1 for v in vals if v >= 0.5) / n,
        "03_05": sum(1 for v in vals if 0.3 <= v < 0.5) / n,
        "lt03": sum(1 for v in vals if 0 < v < 0.3) / n,
        "median": st.median(vals),
    }


def stratified(per, lo, hi):
    """在 IoU 区间 [lo, hi) 内按点统计 PCK"""
    acc = defaultdict(lambda: {"n": 0, "h05": 0, "h10": 0})
    for r in per:
        if r["matched"] != "1":
            continue
        try:
            v = float(r["iou"])
            dn = float(r["dist_norm"])
        except ValueError:
            continue
        if not (lo <= v < hi):
            continue
        a = acc[r["point"]]
        a["n"] += 1
        if dn <= 0.05:
            a["h05"] += 1
        if dn <= 0.10:
            a["h10"] += 1
    tot = {"n": 0, "h05": 0, "h10": 0}
    for a in acc.values():
        for k in tot:
            tot[k] += a[k]
    return acc, tot


def main():
    crop = load("crop_iou03")      # 主口径：定位框基本对齐（IoU>=0.3）
    crop_all = load("crop_iou0")   # 辅助：不筛框（含歪框），用于分层与覆盖分析
    full = load("full_iou0")
    cm, fm, ca = crop["meta"], full["meta"], crop_all["meta"]

    lines = []
    A = lines.append

    A("# MediaPipe 定位基线实验报告（头肩区 7 点 · COCO val2017）")
    A("")
    A("> 日期：2026-12-09 ｜ 执行：czm ｜ 依据：《MediaPipe 能力与差异化》第 5/6 节提出的"
      "“MediaPipe 应加入必要基线”")
    A("> 本报告只做**定位精度对照**，不涉及体态指标效度、可信度校准或产品流程验收。")
    A("")

    A("## 一、结论摘要")
    A("")
    sp = {r["point"]: r for r in crop["summary"]}
    pc = lambda name, k="PCK@0.05": float(sp[name][k]) * 100 if sp[name].get(k) else float("nan")
    ep = lambda name: float(sp[name]["EPE_px"]) if sp[name].get("EPE_px") else float("nan")
    A("1. **定位精度**：在按 GT 人体框裁剪的条件下（近似 top-down 纯姿态定位），"
      "MediaPipe `pose_landmarker_full` 在头肩区 7 点上的 **PCK@0.05 = %s**、"
      "**PCK@0.10 = %s**，平均像素误差 %.1f–%.1f px。"
      % (pct(pc("ALL(7点合并)") / 100, ), pct(float(sp["ALL(7点合并)"]["PCK@0.10"])),
         min(ep(n) for n in POINTS), max(ep(n) for n in POINTS)))
    A("2. **难点集中在肩**：鼻/眼约 %.0f%%–%.0f%%，耳约 %.0f%%–%.0f%%，"
      "而**两肩都只有约 %.1f%%**，且肩的平均像素误差最大（约 %.1f px）。"
      % (pc("nose"), pc("right_eye"), pc("left_ear"), pc("right_ear"),
         (pc("left_shoulder") + pc("right_shoulder")) / 2,
         max(ep("left_shoulder"), ep("right_shoulder"))))
    A("3. **整图送入（含 MediaPipe 自带检测）时覆盖率骤降**：2833 个 GT 人体中只有 "
      "**%.1f%%** 能匹配到可用的人体，全流程口径 PCK@0.05 掉到 **%s**。"
      % (100 * fm["match_recall"], pct(float(full["summary"][-1]["PCK@0.05_all"]))))
    A("4. **与 COCO 标注口径差异明显**：MediaPipe 的人体定位框与 COCO GT 框 IoU 中位数仅 "
      "**%.2f**，IoU≥0.5 的只占 **%.1f%%**。因此“点更准”与“框/覆盖对得上”必须分开评价。"
      % (iou_hist(crop["per"])["median"], 100 * iou_hist(crop["per"])["ge05"]))
    A("5. **对正姿项目的含义**：通用工具 MediaPipe 能给出头肩点，但在“**能否对该人体作出可用测量**”"
      "这一层明显不足；这支持项目把“逐指标可用性/重拍引导”作为核心差异，而不是靠更多点位取胜。")
    A("")

    A("## 二、实验设置")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A("| 数据 | COCO val2017，按既有 17 点协议抽样 |")
    A("| 图片 | %d 张（候选池 2346 张，seed=20261030 无放回抽样） |" % cm["n_images_evaluated"])
    A("| GT 人体 | %d 个（与 17 点实验报告的 2833 个人体一致） |" % cm["n_gt_person"])
    A("| 模型 | MediaPipe Pose Landmarker **full** (`pose_landmarker_full.task`) |")
    A("| 模型 SHA256 | `%s` |" % cm["model_sha256"])
    A("| 运行库 | mediapipe %s / opencv %s / Python %s |"
      % (cm["mediapipe_version"], cm["opencv_version"], "3.12"))
    A("| 点数映射 | MP33 → COCO17：鼻 0、眼 2/5、耳 7/8、肩 11/12 |")
    A("| 归一化 | 距离 / **原始人体框对角线**，与既有 17/34/133 报告口径一致 |")
    A("| 主口径 | crop 模式且定位框 IoU≥0.3（共 1625/2833 人体进入统计） |")
    A("| 两种输入方式 | `crop`：按 GT 框扩 25% 并补正方形后送入；`full`：整图送入 |")
    A("")

    A("## 三、结果（crop 模式，定位框对齐 IoU≥0.3：≈ 纯姿态定位）")
    A("")
    A("| 点 | n | PCK@0.05 | PCK@0.10 | EPE (px) | P95(归一化) |")
    A("|---|---|---|---|---|---|")
    for r in crop["summary"]:
        A("| %s | %s | %s | %s | %s | %s |"
          % (CN.get(r["point"], r["point"]), r["n"], pct(float(r["PCK@0.05"])) if r["PCK@0.05"] else "—",
             pct(float(r["PCK@0.10"])) if r["PCK@0.10"] else "—",
             r["EPE_px"] or "—", r["P95_norm"] or "—"))
    A("")
    A("> `n` 是进入统计的**有效参考点数**（只算 GT 有标注且匹配到人体的点）。")
    A("")

    A("## 四、结果（full 模式：整图 + MediaPipe 自带检测，完整流程口径）")
    A("")
    A("| 点 | n | PCK@0.05 | PCK@0.10 | PCK@0.05(全体) | EPE (px) |")
    A("|---|---|---|---|---|---|")
    for r in full["summary"]:
        A("| %s | %s | %s | %s | %s | %s |"
          % (CN.get(r["point"], r["point"]), r["n"],
             pct(float(r["PCK@0.05"])) if r["PCK@0.05"] else "—",
             pct(float(r["PCK@0.10"])) if r["PCK@0.10"] else "—",
             pct(float(r["PCK@0.05_all"])) if r["PCK@0.05_all"] else "—",
             r["EPE_px"] or "—"))
    A("")
    A("**人体匹配率（检测覆盖）**：crop 模式 %.1f%%，full 模式 %.1f%%。"
      % (100 * cm["match_recall"], 100 * fm["match_recall"]))
    A("")
    A("匹配失败分解（为什么没配上）：")
    A("")
    A("| 模式 | 完全没检出人体 | 检出了但框对不上(IoU<0.3) |")
    A("|---|---|---|")
    A("| crop | %d | %d |" % (cm["unmatched_no_pose"], cm["unmatched_iou_below_threshold"]))
    A("| full | %d | %d |" % (fm["unmatched_no_pose"], fm["unmatched_iou_below_threshold"]))
    A("")

    h = iou_hist(crop_all["per"])
    A("## 五、定位框一致性（关键发现）")
    A("")
    A("把 MediaPipe 由 landmark 推得的人体框与 COCO GT 框比 IoU（crop 模式，n=%d 人体）："
      % h["n_person"])
    A("")
    A("| IoU 区间 | 占比 |")
    A("|---|---|")
    A("| ≥ 0.50 | %.1f%% |" % (100 * h["ge05"]))
    A("| 0.30 – 0.50 | %.1f%% |" % (100 * h["03_05"]))
    A("| 0 – 0.30 | %.1f%% |" % (100 * h["lt03"]))
    A("| = 0（没检出） | %.1f%% |" % (100 * h["n_iou0"] / h["n_person"]))
    A("| 中位数 | %.2f |" % h["median"])
    A("")
    A("**含义**：即使给了对准目标人物的裁剪窗口，MediaPipe 的人体定位框也只有约四成与 COCO 框"
      "IoU≥0.5。二者对“人体范围”的约定不同（COCO 框贴轮廓且含衣物边距，MediaPipe 由关节位置反推）。"
      "所以做**框级对照**时必须分开报告，不能把 IoU 当精度分数。")
    A("")

    A("### 分层精度（crop 模式，按 IoU 分层）")
    A("")
    A("| IoU 区间 | 点数 | PCK@0.05 | PCK@0.10 |")
    A("|---|---|---|---|")
    for lo, hi, name in [(0.5, 2.0, "≥0.50"), (0.3, 0.5, "0.30–0.50"), (0.0, 0.3, "0–0.30")]:
        acc, tot = stratified(crop_all["per"], lo, hi)
        if tot["n"] > 0:
            A("| %s | %d | %s | %s |" % (name, tot["n"],
                                        pct(tot["h05"] / tot["n"]), pct(tot["h10"] / tot["n"])))
    A("")

    A("## 六、与项目既有 17 点实验的关系（务必按这个边界解读）")
    A("")
    A("| | 17 点实验（既有） | 本实验 |")
    A("|---|---|---|")
    A("| 输入 | GT 框 top-down | crop 模式同为 GT 框；full 模式为整图 |")
    A("| 参与统计的人体 | 2833 | 2833（一致） |")
    A("| 点位 | 17 点全部 | 仅头肩区 7 点 |")
    A("| 归一化 | 框对角线 5%/10% | 同 |")
    A("")
    A("**不能直接排名**，原因有三：")
    A("")
    A("1. **点位不同**：既有报告是全 17 点汇总；本报告只取头肩 7 点。既有报告里髋点最弱"
      "（左髋 78.9%/右髋 78.1%），头肩属其较好部位，因此**只看头肩会显得既有模型更强**。")
    A("2. **框来源不同**：crop 模式用了 GT 框并补正方形；既有实验是中心扩框 1.25 倍。预处理不完全相同。")
    A("3. **模型族不同**：MediaPipe 是通用工具链（含自带检测与 Landmark 定义），既有实验是纯姿态网络 + 外部框。")
    A("")
    A("若要严格同口径对比，需在 tmy 的 4090D 上用**同一 image id 清单**、同一预处理脚本把"
      "RTMPose/ViTPose++/DWPose/RTMW 也跑一遍头肩 7 点，再用本报告同样的统计脚本比较。")
    A("")

    A("## 七、复现方式")
    A("")
    A("```bash")
    A("# 1) 环境（Windows，Python 3.12）")
    A("python -m venv .venv")
    A(".venv/Scripts/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple mediapipe")
    A("")
    A("# 2) 只取需要的 COCO 标注（用 Range 从 241MB zip 里单抽 ~3MB 的成员）")
    A("python zip_extract_one.py --url http://images.cocodataset.org/annotations/annotations_trainval2017.zip \\")
    A("    --member person_keypoints_val2017.json --out data/person_keypoints_val2017.json")
    A("")
    A("# 3) 按既有协议抽 1000 张并下载图片")
    A("python select_images.py --annotations data/person_keypoints_val2017.json --out-dir data --n 1000 --seed 20261030")
    A("python fetch_images.py --ids data/ids.txt --out data/val2017 --workers 32")
    A("")
    A("# 4) 跑三种口径")
    A("#    主口径：crop + 定位框对齐 IoU>=0.3")
    A("python run_mediapipe.py --images data/val2017 \\")
    A("    --annotations data/person_keypoints_val2017.json \\")
    A("    --model models/pose_landmarker_full.task --out out/crop_iou03 --mode crop --iou 0.3")
    A("#    辅助口径：crop 不筛框（用于 IoU 分层与覆盖分析）")
    A("python run_mediapipe.py --images data/val2017 \\")
    A("    --annotations data/person_keypoints_val2017.json \\")
    A("    --model models/pose_landmarker_full.task --out out/crop_iou0 --mode crop --iou 0")
    A("#    整图（含自带检测）")
    A("python run_mediapipe.py --images data/val2017 \\")
    A("    --annotations data/person_keypoints_val2017.json \\")
    A("    --model models/pose_landmarker_full.task --out out/full_iou0 --mode full --iou 0")
    A("")
    A("# 5) 生成报告")
    A("python make_report.py")
    A("```")
    A("")

    A("## 八、已知限制（老实说）")
    A("")
    A("1. **只跑了 `full` 一个模型档**。MediaPipe 还有 `lite`/`heavy`，本批未跑；三者精度/速度差异未测。")
    A("2. **没有测速度**。`full` 模式 %s 秒/张、`crop` 模式 %s 秒/张，但这是本机 CPU(XNNPACK) 且"
      "含读图，**不能**与既有报告的纯模型延迟（ms/人体）混排。"
      % (fm["sec_per_image"], cm["sec_per_image"]))
    A("3. **点定义仍有系统性差异**：MediaPipe 的 eye/ear/shoulder 是它自己的 landmark 定义，"
      "与 COCO 标注规范接近但不保证完全一致；本报告已用名义映射，未做定义核对。")
    A("4. **只有 7 点，不是 69 点**：面部细节、足部、手部未评估。")
    A("5. **抽样是否与 17 点实验完全同批**：本报告按报告描述复现协议，得到 2833 个人体（与该报告一致），"
      "但未与原 image id 清单逐条核对；严格对比请用原清单重跑。")
    A("6. **单次运行**：未做重复运行波动估计。")
    A("")

    A("## 九、给项目下一步的建议")
    A("")
    A("1. **把 MediaPipe 纳入候选基线**（它已能作为“必要基线”回答“通用工具做到什么程度”）。")
    A("2. **不要用 MediaPipe 的可用率换指标数**：它在“能否对该人体给出可用测量”这一层只有 "
      "%.0f%%–%.0f%% 覆盖，这正是正姿“逐指标可用性/重拍”设计要解决的问题。"
      % (100 * min(cm["match_recall"], fm["match_recall"]), 100 * max(cm["match_recall"], fm["match_recall"])))
    A("3. **若要写进论文**，需在 tmy 机器上补：lite/heavy 两档、与 4 个既有前端的同清单同预处理对照、"
      "以及完整流程的端到端延迟与可用率。")
    A("")

    with open(os.path.join(BASE, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("written:", os.path.join(BASE, "REPORT.md"))
    print("chars:", len("\n".join(lines)))


if __name__ == "__main__":
    main()
