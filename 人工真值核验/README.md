# 人工真值核验

更新日期：2026-12-15

本目录用来回答一个目前还没有被验证的问题：**五位教师生成的伪标签到底准不准。**

现状与本目录的定位：Flash 的训练标签里约 82% 来自五位教师（见 `Flash训练/实验报告_2026-12-11.md` 的局限部分），而教师合计只做了一次跨家族复核，**没有人工真值作为裁判**。本目录提供一套最小工具，用来抽一小批人体、由真人标头肩区点、再和教师坐标逐点对比，得到"哪个教师哪个点可信"的误差表。

## 为什么值得做

- 报告已明确写下"在主要靠教师覆盖的部位和图片上，学生的上限大致是教师水平，教师的系统性偏差也会被继承"。
- 没有人工真值，就无法区分"模型误差"和"教师一起偏"。
- 一批几百个人体的人工参考，同时还能充当质量头校准和最终独立测试所需的独立参考。

## 与既有材料的关系

`本地教师标注/` 是**用教师生成伪标签**；本目录是**用人工真值核验教师**，方向相反，两者不重复。本目录不训练、不推理任何模型。

## 文件

| 文件 | 作用 |
|---|---|
| `annotator.html` | 单文件网页标注器。双击用 Chrome/Edge 打开即可，**不需要服务器、不需要装任何东西** |
| `make_task.py` | 抽样并生成标注任务包（图片 + `points.json` + 说明 + 标注器 + 训练排除清单） |
| `export_teacher_coords.py` | 从教师标签库（`index.sqlite`）导出 `teacher_coords.json`，自动探测表结构，支持两表 JOIN 和自定义 SQL |
| `eval_vs_teachers.py` | 人工真值 vs 教师坐标 误差统计，输出 CSV 与标注者间一致性 |
| `docs/标注口径规范_头肩区7点.md` | **标注者开标前必读**：7 个点各自标在哪、本人左右、N/A 规则、精度要求、互检方法 |
| `docs/工作流程.md` | 端到端分工与命令 |

## 快速流程

```bash
# 1) 抽样生成任务包（在能访问训练数据与图片的机器上）
python make_task.py --images /path/to/images \
  --coco /path/to/coco_wholebody_train_v1.0.json \
  --limit 300 --seed 20261215 --out ./task_20261215

# 2) 把 task_20261215/ 压缩发给标注者；对方双击 annotator.html 标点、导出 JSON

# 3) 导出教师坐标（先看库结构，再导出）
python export_teacher_coords.py --db work/data/index.sqlite --inspect
python export_teacher_coords.py --db work/data/index.sqlite \
  --points ./task_20261215/points.json --out ./in/teacher_coords.json

# 4) 误差统计
python eval_vs_teachers.py \
  --annotations ./in/annotations_xxx.json \
  --teachers    ./in/teacher_coords.json \
  --manifest    ./task_20261215/task_manifest.json \
  --out         ./out/teacher_human_validation.csv
```

## 输出与判读

`eval_vs_teachers.py` 输出逐教师 × 逐点的 `n / MAE_px / MAE_norm / median_norm / P95_norm / bias_dx / bias_dy / PCK@0.05 / PCK@0.10 / 判决`，并额外输出：

- **全体人体口径**（`PCK@0.05_all`）：把没匹配上的人体按失败计，与"只统计匹配成功"分开报告；
- **标注者间一致性**：给两位以上标注者的结果时，自动算人类互检基线。教师误差若接近人类互检差，说明该点已无改进空间。

判决阈值（建议，可按需修改）：PCK@0.05 ≥ 0.90 记"可信"，0.80–0.90 记"一般"，< 0.80 记"可疑"。

归一化用**原始人体框对角线**，与既有 17/34/133 报告的 PCK@0.05 口径一致。

## 依赖

只用 Python 标准库（含 `sqlite3`），不需要额外安装。

## 已知限制

1. `export_teacher_coords.py` 的表名 / 字段名是**自动猜**的。真实库结构不同可能猜不中——先跑 `--inspect`，必要时用 `--sql` 手写查询。这是唯一需要按实际库调整的地方。
2. 标注器不做坐标越界校验；统计脚本会跳过 `null` 与缺 bbox 的点并打印跳过计数。
3. 人工真值批次必须**与训练/校准物理隔离**：`make_task.py` 会输出 `exclude_from_training.txt`，这些图片名应加入训练排除名单，否则"独立"不成立。
4. 7 个点只是头肩区的最小集；面部细节、足部、GPA 躯干点均未覆盖。GPA 8 点在现有数据里没有人工真值，本流程无法核验。
5. 本目录不训练、不推理，只做数据核验。

## 一次核验大概要多少人力

300 张、每张 7 点，标注者约 1–2 小时；抽样与统计合计不到 30 分钟机器时间。
