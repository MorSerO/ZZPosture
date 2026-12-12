# MediaPipe 定位基线实验报告（头肩区 7 点 · COCO val2017）

> 日期：2026-12-09 ｜ 执行：czm ｜ 依据：《MediaPipe 能力与差异化》第 5/6 节提出的“MediaPipe 应加入必要基线”
> 本报告只做**定位精度对照**，不涉及体态指标效度、可信度校准或产品流程验收。

## 一、结论摘要

1. **定位精度**：在按 GT 人体框裁剪的条件下（近似 top-down 纯姿态定位），MediaPipe `pose_landmarker_full` 在头肩区 7 点上的 **PCK@0.05 = 77.99%**、**PCK@0.10 = 86.72%**，平均像素误差 10.5–16.3 px。
2. **难点集中在肩**：鼻/眼约 84%–85%，耳约 78%–79%，而**两肩都只有约 70.5%**，且肩的平均像素误差最大（约 16.3 px）。
3. **整图送入（含 MediaPipe 自带检测）时覆盖率骤降**：2833 个 GT 人体中只有 **35.1%** 能匹配到可用的人体，全流程口径 PCK@0.05 掉到 **31.82%**。
4. **与 COCO 标注口径差异明显**：MediaPipe 的人体定位框与 COCO GT 框 IoU 中位数仅 **0.38**，IoU≥0.5 的只占 **38.2%**。因此“点更准”与“框/覆盖对得上”必须分开评价。
5. **对正姿项目的含义**：通用工具 MediaPipe 能给出头肩点，但在“**能否对该人体作出可用测量**”这一层明显不足；这支持项目把“逐指标可用性/重拍引导”作为核心差异，而不是靠更多点位取胜。

## 二、实验设置

| 项 | 值 |
|---|---|
| 数据 | COCO val2017，按既有 17 点协议抽样 |
| 图片 | 1000 张（候选池 2346 张，seed=20261030 无放回抽样） |
| GT 人体 | 2833 个（与 17 点实验报告的 2833 个人体一致） |
| 模型 | MediaPipe Pose Landmarker **full** (`pose_landmarker_full.task`) |
| 模型 SHA256 | `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad` |
| 运行库 | mediapipe 1.3.0 / opencv 5.1.0 / Python 3.12 |
| 点数映射 | MP33 → COCO17：鼻 0、眼 2/5、耳 7/8、肩 11/12 |
| 归一化 | 距离 / **原始人体框对角线**，与既有 17/34/133 报告口径一致 |
| 主口径 | crop 模式且定位框 IoU≥0.3（共 1625/2833 人体进入统计） |
| 两种输入方式 | `crop`：按 GT 框扩 25% 并补正方形后送入；`full`：整图送入 |

## 三、结果（crop 模式，定位框对齐 IoU≥0.3：≈ 纯姿态定位）

| 点 | n | PCK@0.05 | PCK@0.10 | EPE (px) | P95(归一化) |
|---|---|---|---|---|---|
| 鼻 | 1271 | 83.95% | 89.61% | 10.67 | 0.24584 |
| 左眼 | 1106 | 83.82% | 89.69% | 10.46 | 0.24168 |
| 右眼 | 1129 | 84.59% | 89.73% | 10.64 | 0.23013 |
| 左耳 | 924 | 78.35% | 87.77% | 12.68 | 0.26559 |
| 右耳 | 949 | 79.03% | 88.51% | 13.4 | 0.26859 |
| 左肩 | 1528 | 70.55% | 82.53% | 16.32 | 0.34104 |
| 右肩 | 1526 | 70.51% | 82.37% | 15.98 | 0.37166 |
| 7 点合并 | 8433 | 77.99% | 86.72% | — | 0.28188 |

> `n` 是进入统计的**有效参考点数**（只算 GT 有标注且匹配到人体的点）。

## 四、结果（full 模式：整图 + MediaPipe 自带检测，完整流程口径）

| 点 | n | PCK@0.05 | PCK@0.10 | PCK@0.05(全体) | EPE (px) |
|---|---|---|---|---|---|
| 鼻 | 808 | 84.16% | 89.48% | 36.11% | 19.13 |
| 左眼 | 708 | 85.45% | 90.25% | 37.41% | 17.96 |
| 右眼 | 717 | 83.82% | 90.52% | 36.80% | 17.97 |
| 左耳 | 557 | 80.97% | 87.79% | 31.45% | 20.82 |
| 右耳 | 599 | 77.63% | 86.31% | 32.36% | 22.82 |
| 左肩 | 955 | 68.48% | 79.90% | 26.54% | 28.03 |
| 右肩 | 953 | 69.05% | 81.22% | 26.75% | 27.81 |
| 7 点合并 | 5297 | 77.67% | 85.97% | 31.82% | — |

**人体匹配率（检测覆盖）**：crop 模式 57.4%，full 模式 35.1%。

匹配失败分解（为什么没配上）：

| 模式 | 完全没检出人体 | 检出了但框对不上(IoU<0.3) |
|---|---|---|
| crop | 437 | 771 |
| full | 617 | 1222 |

## 五、定位框一致性（关键发现）

把 MediaPipe 由 landmark 推得的人体框与 COCO GT 框比 IoU（crop 模式，n=2735 人体）：

| IoU 区间 | 占比 |
|---|---|
| ≥ 0.50 | 39.1% |
| 0.30 – 0.50 | 19.2% |
| 0 – 0.30 | 17.6% |
| = 0（没检出） | 24.2% |
| 中位数 | 0.39 |

**含义**：即使给了对准目标人物的裁剪窗口，MediaPipe 的人体定位框也只有约四成与 COCO 框IoU≥0.5。二者对“人体范围”的约定不同（COCO 框贴轮廓且含衣物边距，MediaPipe 由关节位置反推）。所以做**框级对照**时必须分开报告，不能把 IoU 当精度分数。

### 分层精度（crop 模式，按 IoU 分层）

| IoU 区间 | 点数 | PCK@0.05 | PCK@0.10 |
|---|---|---|---|
| ≥0.50 | 5697 | 86.57% | 93.56% |
| 0.30–0.50 | 2736 | 60.12% | 72.48% |
| 0–0.30 | 3072 | 10.58% | 16.08% |

## 六、与项目既有 17 点实验的关系（务必按这个边界解读）

| | 17 点实验（既有） | 本实验 |
|---|---|---|
| 输入 | GT 框 top-down | crop 模式同为 GT 框；full 模式为整图 |
| 参与统计的人体 | 2833 | 2833（一致） |
| 点位 | 17 点全部 | 仅头肩区 7 点 |
| 归一化 | 框对角线 5%/10% | 同 |

**不能直接排名**，原因有三：

1. **点位不同**：既有报告是全 17 点汇总；本报告只取头肩 7 点。既有报告里髋点最弱（左髋 78.9%/右髋 78.1%），头肩属其较好部位，因此**只看头肩会显得既有模型更强**。
2. **框来源不同**：crop 模式用了 GT 框并补正方形；既有实验是中心扩框 1.25 倍。预处理不完全相同。
3. **模型族不同**：MediaPipe 是通用工具链（含自带检测与 Landmark 定义），既有实验是纯姿态网络 + 外部框。

若要严格同口径对比，需在 tmy 的 4090D 上用**同一 image id 清单**、同一预处理脚本把RTMPose/ViTPose++/DWPose/RTMW 也跑一遍头肩 7 点，再用本报告同样的统计脚本比较。

## 七、复现方式

```bash
# 1) 环境（Windows，Python 3.12）
python -m venv .venv
.venv/Scripts/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple mediapipe

# 2) 只取需要的 COCO 标注（用 Range 从 241MB zip 里单抽 ~3MB 的成员）
python zip_extract_one.py --url http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
    --member person_keypoints_val2017.json --out data/person_keypoints_val2017.json

# 3) 按既有协议抽 1000 张并下载图片
python select_images.py --annotations data/person_keypoints_val2017.json --out-dir data --n 1000 --seed 20261030
python fetch_images.py --ids data/ids.txt --out data/val2017 --workers 32

# 4) 跑三种口径
#    主口径：crop + 定位框对齐 IoU>=0.3
python run_mediapipe.py --images data/val2017 \
    --annotations data/person_keypoints_val2017.json \
    --model models/pose_landmarker_full.task --out out/crop_iou03 --mode crop --iou 0.3
#    辅助口径：crop 不筛框（用于 IoU 分层与覆盖分析）
python run_mediapipe.py --images data/val2017 \
    --annotations data/person_keypoints_val2017.json \
    --model models/pose_landmarker_full.task --out out/crop_iou0 --mode crop --iou 0
#    整图（含自带检测）
python run_mediapipe.py --images data/val2017 \
    --annotations data/person_keypoints_val2017.json \
    --model models/pose_landmarker_full.task --out out/full_iou0 --mode full --iou 0

# 5) 生成报告
python make_report.py
```

## 八、已知限制（老实说）

1. **三档已全部跑完**（见附录 A）：精度随档位上升（lite 75.47% → full 77.99% → heavy 83.19%，crop 口径），但身体匹配率三档持平在 55%–57%，覆盖率不随模型变大而改善。三档计时都出自本机 CPU，未与教师同条件比较。
2. **没有测速度**。`full` 模式 0.036 秒/张、`crop` 模式 0.1 秒/张，但这是本机 CPU(XNNPACK) 且含读图，**不能**与既有报告的纯模型延迟（ms/人体）混排。
3. **点定义仍有系统性差异**：MediaPipe 的 eye/ear/shoulder 是它自己的 landmark 定义，与 COCO 标注规范接近但不保证完全一致；本报告已用名义映射，未做定义核对。
4. **只有 7 点，不是 69 点**：面部细节、足部、手部未评估。
5. **抽样是否与 17 点实验完全同批**：本报告按报告描述复现协议，得到 2833 个人体（与该报告一致），但未与原 image id 清单逐条核对；严格对比请用原清单重跑。
6. **单次运行**：未做重复运行波动估计。

## 九、给项目下一步的建议

1. **把 MediaPipe 纳入候选基线**（它已能作为“必要基线”回答“通用工具做到什么程度”）。
2. **不要用 MediaPipe 的可用率换指标数**：它在“能否对该人体给出可用测量”这一层只有 35%–57% 覆盖，这正是正姿“逐指标可用性/重拍”设计要解决的问题。
3. **若要写进论文**，需在 tmy 机器上补：lite/heavy 两档、与 4 个既有前端的同清单同预处理对照、以及完整流程的端到端延迟与可用率。

---

## 附录 A：三档模型对比（lite / full / heavy）

MediaPipe Pose Landmarker 提供 lite / full / heavy 三档。三档都按本报告同一协议跑完（同一 1,000 张图、同一 2,833 个人体、同一 PCK 口径）。

| 档位 | 模型大小 | crop PCK@0.05 | crop PCK@0.10 | crop 匹配率 | full PCK@0.05 | full PCK@0.05（全体） | full 匹配率 | crop 秒/张 | full 秒/张 |
|---|---|---|---|---|---|---|---|---|---|
| lite | 5.5 MB | 75.47% | 85.69% | 57.04% | 72.11% | 30.54% | 36.60% | 0.147 | 0.044 |
| full | 9.0 MB | 77.99% | 86.72% | 57.36% | 77.67% | 31.82% | 35.09% | 0.100 | 0.036 |
| **heavy** | 29.2 MB | **83.19%** | **89.77%** | 54.78% | **79.81%** | **34.15%** | 37.06% | 0.457 | 0.121 |

（计时为本机 CPU(XNNPACK) 含读图，**不能**与既有报告的纯模型延迟混排。）

### 三个结论

1. **精度随档位单调上升**：crop 口径上 heavy 比 full 高 5.20 个百分点，full 比 lite 高 2.52；两肩从 67.7%（lite）→ 70.5%（full）→ 75.7%（heavy）。
2. **代价是时间**：heavy 单张耗时是 full 的 4.6 倍（crop）和 3.4 倍（full），而精度只多约 5 个百分点。
3. **覆盖率不随模型变大而改善**：三档的身体匹配率都落在 **54.8%–57.4%**（crop）和 **35.1%–37.1%**（full），几乎持平。也就是说"只有约一半人能被匹配上"不是模型容量问题，而是 MediaPipe 的人体检测与"人体框怎么算"这条结构性约定造成的（见第五节：其 landmark 框与 COCO GT 框 IoU 中位数约 0.38）。

**对项目的含义**：换更大的 MediaPipe 档位能买到点位精度，但买不到"可用覆盖"。要解决覆盖，只能靠自己的检测/框约定与逐指标可用性判断，也就是本项目"逐指标可评估 + 重拍引导"的设计方向，而不是换一个通用工具。

### 复现

```bash
# 下载三档模型
for t in lite full heavy; do
  curl -sSLo models/pose_landmarker_$t.task \
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_$t/float16/latest/pose_landmarker_$t.task
done

# 每档跑 crop（IoU>=0.3）与 full 两种口径
for t in lite full heavy; do
  python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
    --model models/pose_landmarker_$t.task --out out/${t}_crop --mode crop --iou 0.3
  python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json \
    --model models/pose_landmarker_$t.task --out out/${t}_full --mode full --iou 0
done
```
