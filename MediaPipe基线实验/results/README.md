# results 说明

本目录是 `MediaPipe定位基线实验报告.md` 里所有数字的原始出处，可直接复算。

## 文件

| 文件 | 内容 |
|---|---|
| `image_ids_1000.txt` | 本次抽样的 1,000 张 COCO val2017 图片 id（每行一个，12 位补零） |
| `sample_pool.json` | 抽样元信息：val 总图数 5,000、标注总数 11,004、有效非 crowd 人体 6,352、候选图片 2,346、抽样 1,000、seed 20261030、协议说明 |
| `crop_iou03_summary.csv` | **主口径**（crop + 定位框 IoU≥0.3）逐点汇总 |
| `crop_iou03_summary.json` | 主口径运行元信息（含模型 SHA-256、版本、匹配率、漏检分解） |
| `crop_iou03_per_image.csv` | 主口径逐图逐人逐点明细 |
| `crop_iou0_summary.csv` / `.json` / `_per_image.csv` | 不筛框口径，用于 IoU 分层与覆盖分析 |
| `full_iou0_summary.csv` / `.json` / `_per_image.csv` | 整图 + MediaPipe 自带检测（完整流程口径） |
| `lite_crop_summary.*` / `lite_full_summary.*` | lite 档，crop（IoU≥0.3）与整图两种口径 |
| `heavy_crop_summary.*` / `heavy_full_summary.*` | heavy 档，crop（IoU≥0.3）与整图两种口径 |
| `tiers.json` | 三档 × 两口径的汇总（PCK、匹配率、秒/张、模型 SHA-256 前 12 位），由上面的 summary 派生 |

## 列定义

`*_summary.csv`：

| 列 | 含义 |
|---|---|
| `point` | 点名（`nose` / `left_eye` / … / `ALL(7点合并)`） |
| `n` | 进入统计的有效参考点数（GT 有标注且匹配到人体） |
| `PCK@0.05` / `PCK@0.10` | 归一化误差 ≤ 5% / 10% 框对角线的比例，**只在匹配到的人体上统计** |
| `EPE_px` | 原图像素平均误差 |
| `median_norm` / `P95_norm` | 归一化误差的中位数与 95 分位 |
| `n_gt_all` | 该点的人工参考总数（含未匹配人体） |
| `PCK@0.05_all` / `PCK@0.10_all` | 把未匹配人体按失败计的 PCK（完整流程口径） |

`*_per_image.csv`：

| 列 | 含义 |
|---|---|
| `image` / `image_id` | 文件名与 COCO image id |
| `gt_index` | 该图内第几个人体（COCO 标注顺序） |
| `matched` | 1 = 匹配到 MediaPipe 人体；0 = 未匹配 |
| `iou` | 该人体 GT 框与 MediaPipe landmark 框的 IoU（未匹配为 0） |
| `point` / `dx_px` / `dy_px` / `dist_px` / `dist_norm` / `presence` | 逐点误差明细 |

## 复算

```bash
# 用 results 里的 image id 复现同一批图片
cp results/image_ids_1000.txt data/ids.txt
python fetch_images.py --ids data/ids.txt --out data/val2017 --workers 32

# 重跑三种口径并重新生成报告
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
  --model models/pose_landmarker_full.task --out out/crop_iou03 --mode crop --iou 0.3
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
  --model models/pose_landmarker_full.task --out out/crop_iou0  --mode crop --iou 0
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
  --model models/pose_landmarker_full.task --out out/full_iou0  --mode full --iou 0
python make_report.py
```

图片与标注不在仓库内（COCO 原图与标注按官方地址获取，`zip_extract_one.py` 只需 3 MB 流量即可取出所需标注）。
