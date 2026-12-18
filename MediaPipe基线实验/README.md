# MediaPipe 基线实验

更新日期：2026-12-12

按《MediaPipe 能力对照与正姿差异化建议》（`output/research/`）第 5、6 节提出的"MediaPipe 应加入必要基线"，本目录是在 COCO 关键点上对 MediaPipe Pose Landmarker 做的定位精度对照实验，只评价头肩区 7 个点。

**结论摘要**（详见 `MediaPipe定位基线实验报告.md`）：

| 口径 | 头肩 7 点 PCK@0.05 | 说明 |
|---|---|---|
| crop（GT 框裁剪，定位框 IoU≥0.3） | **77.99%** | 近似 top-down 纯姿态定位 |
| crop（不筛框） | 59.99% | 含框对不上的匹配 |
| full（整图 + 自带检测） | 77.67%，但**只有 35.1% 的 GT 人体能匹配上** | 完整流程口径掉到 31.82% |

两点值得注意：

1. **两肩是最弱的点**（约 70.5%），鼻/眼约 84%，耳约 78–79%。
2. **MediaPipe 的人体定位框与 COCO GT 框 IoU 中位数只有 0.38**（≥0.5 的仅 39%）。所以"点准不准"和"框/覆盖对不对得上"必须分开报告。

### 三档模型（lite / full / heavy）

三档都按同一协议跑完（同一 1,000 图 / 2,833 人体）：

| 档位 | 模型大小 | crop PCK@0.05 | full PCK@0.05 | crop 匹配率 | full 匹配率 | crop 秒/张 |
|---|---|---|---|---|---|---|
| lite | 5.5 MB | 75.47% | 72.11% | 57.04% | 36.60% | 0.147 |
| full | 9.0 MB | 77.99% | 77.67% | 57.36% | 35.09% | 0.100 |
| **heavy** | 29.2 MB | **83.19%** | **79.81%** | 54.78% | 37.06% | 0.457 |

**关键结论：精度随档位上升（heavy 比 full 高 5.2 个百分点），但身体匹配率三档都停在 55%–57%（整图 35%–37%），几乎不变。** 也就是"约一半人匹配不上"不是模型容量问题，而是 MediaPipe 的人体检测与"人体框怎么算"这条结构性约定造成的。换更大档位买得到点位精度，买不到可用覆盖——这正是本项目"逐指标可评估 + 重拍引导"要解决的问题。

（计时为本机 CPU(XNNPACK) 含读图，不与既有报告的纯模型延迟混排。）

## 数据与口径

- 数据：COCO val2017，按既有 17 点实验的协议抽样（候选 2,346 张 → seed=20261030 抽 1,000 张），共 **2,833 个人体**——与该报告的人体数一致。
- 模型：`pose_landmarker_full.task`（SHA-256 见 `results/*_summary.json`）。
- 点数映射：MP33 → COCO17 的鼻 0、眼 2/5、耳 7/8、肩 11/12。
- 计分：距离 / **原始人体框对角线**，与既有 17/34/133 报告的 PCK@0.05 / 0.10 口径一致。

## 文件

| 文件 | 内容 |
|---|---|
| `MediaPipe定位基线实验报告.md` | 完整报告：结论、设置、结果、IoU 分层、与 17 点实验的比较边界、复现命令、局限 |
| `run_mediapipe.py` | 主程序：推理 + 人体匹配 + PCK 统计，支持 `crop` / `full` 两种模式 |
| `select_images.py` | 按既有协议从 COCO 抽 1,000 张，输出 `ids.txt` |
| `fetch_images.py` | 并发下载 COCO 图片（含缓存与重试） |
| `zip_extract_one.py` | 用 HTTP Range 从 241 MB 的 COCO 标注包里只抽需要的成员（约 3 MB） |
| `make_report.py` | 从结果文件自动生成报告，避免手抄数字 |
| `fast_download.py` | 分块并行下载（慢速网络备用） |
| `results/` | 三种口径的 summary / per_image / 元信息，以及 1,000 张的 image id 清单 |

## 复现

```bash
# 环境（Python 3.12；mediapipe 不支持 3.14）
python -m venv .venv
.venv/Scripts/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple mediapipe

# 只取需要的 COCO 标注（用 Range 从 241MB zip 里单抽 ~3MB 成员）
python zip_extract_one.py \
  --url http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
  --member person_keypoints_val2017.json --out data/person_keypoints_val2017.json

# 按既有协议抽 1000 张并下载
python select_images.py --annotations data/person_keypoints_val2017.json --out-dir data --n 1000 --seed 20261030
python fetch_images.py --ids data/ids.txt --out data/val2017 --workers 32

# 三种口径
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
  --model models/pose_landmarker_full.task --out out/crop_iou03 --mode crop --iou 0.3
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
  --model models/pose_landmarker_full.task --out out/crop_iou0  --mode crop --iou 0
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
  --model models/pose_landmarker_full.task --out out/full_iou0  --mode full --iou 0

# 生成报告
python make_report.py
```

## 局限（与报告第 8 节一致）

1. 三档已全部跑完（见上表与报告附录 A）。三档计时都出自本机 CPU，未与教师同条件比较。
2. **没有与教师同条件测速**：本机 CPU(XNNPACK) 计时不与既有报告的纯模型延迟混排。
3. 点位映射是名义映射，MediaPipe 与 COCO 的 landmark 定义接近但不保证一致，未做定义核对。
4. 只有 7 点，面部细节 / 足部 / 手部未评估。
5. 抽样按报告描述复现（人体数一致），但未与原 image id 清单逐条核对；严格对比需用原清单重跑。
6. 单次运行，未做重复运行波动估计。

## 未做的事

- 与 RTMPose / ViTPose++ / DWPose / RTMW 在同一 image id 清单、同一预处理下的头肩 7 点对照（需要 4090D 与本仓库的教师预测）。
- 完整流程的端到端延迟与可用率（MediaPipe 自带检测与跟踪，需按实际执行范围命名计时）。
