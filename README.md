# 正姿 ZZPosture

更新日期：2026-12-13

正姿是辅助体态矫正和健身的工具：拍一张站立照，从头到脚检查哪里不正，再告诉你怎么调整、练什么。它由自己训练的 69 点姿态模型负责测量，用户自己接入的大模型负责看图和讲解。结果只作体态和健身参考，**不是医学诊断**。

> **Flash 模型下载：[huggingface.co/MorSerO/ZZPosture-Flash](https://huggingface.co/MorSerO/ZZPosture-Flash)**
> 69 个关键点，37 个体态量，其中 30 个带误差范围；许可 CC BY-NC 4.0，只能用于非商业用途。

**现在到哪一步**：从照片到报告的单次流程已经走通：Flash 测量 → 大模型看图 → 程序核对 → 给出调整方法和练习。Flash 已训练完成并公开；更大的 Max 训练到约三分之一。按站立照重做的新版还没有用真实大模型跑过，也没有用新照片验证；“照着练、再拍一张对比”这一步还没做。

## 拍摄与端侧

[拍摄指导与端侧部署](正姿Harness/edge/README.md)包含桌面拍摄入口、手机浏览器独立取景和 Flash ONNX 导出流程。当前为开发版，实机验收和其余实验见[实验待办](实验待办.md)。

## 先看哪里

| 想做什么 | 打开 |
|---|---|
| 看整个系统（模型训练、Harness/MCP 工作流、效果和准确率） | [技术报告/正姿技术报告.md](技术报告/正姿技术报告.md) |
| 用自己的大模型检查体态 | [正姿Harness/README.md](正姿Harness/README.md) |
| 下载或单独使用 Flash 模型 | [Hugging Face：MorSerO/ZZPosture-Flash](https://huggingface.co/MorSerO/ZZPosture-Flash) |
| 看 Flash 的完整结果（成绩、与教师对比、置信度、体态量范围） | [Flash训练/实验报告_2026-12-11.md](Flash训练/实验报告_2026-12-11.md) |
| 看 Flash 的方法说明（论文式，含图） | [Flash训练/技术报告/Flash技术报告.md](Flash训练/技术报告/Flash技术报告.md) |
| 在本机训练、评测或预测 | [Flash训练/README.md](Flash训练/README.md)，逐步命令见[训练操作手册](Flash训练/训练操作手册.md) |
| 在 Colab 上继续训练 Max | [Max训练/README.md](Max训练/README.md)、[Colab操作说明](Max训练/Colab操作说明.md) |
| 看下一步规划和各类调研 | [output/research/](output/research/)，总规划是[下一阶段实施规划.md](output/research/下一阶段实施规划.md) |
| 查项目全部历史和约定 | [AGENTS.md](AGENTS.md)（很长，最新进展在第 1 节） |

## 当前进度

### Flash（ViT-B/16，9019 万参数，输入 384×288）

30 轮主训练已完成并收敛，权重和推理代码在 [Hugging Face](https://huggingface.co/MorSerO/ZZPosture-Flash)。PCK@0.05 是预测点与人工标注的距离不超过人体框对角线 5% 的比例。

| 数据 | 总体 | 身体 | 足 | 面部 |
|---|---|---|---|---|
| 验证集（6,202 人） | 94.93% | 89.42% | 94.10% | 99.42% |
| 测试集（3,000 人，训练和选权重都没用过） | **95.05%** | 89.83% | 94.81% | 99.24% |
| 与现成模型对比的固定测试集（2,803 人，不做翻转） | 94.69% | 89.30% | 92.63% | 99.81% |

- **和现成模型比**：在固定测试集上，总体与参数量相近的 ViTPose++-B 没有显著差别。主要短板是身体点，比 ViTPose++-H 低 2.2 个百分点。
- **逐点置信度**：61 个点有校准后的概率和 95% 误差半径，测试集实际覆盖 94.6%。GPA 躯干 8 点没有独立的人工参考，所以不输出。
- **体态量范围**：已实现 37 个体态量，其中 30 个能给出 95% 范围，测试集平均覆盖 95.1%。生活照上范围仍偏宽，肩线倾角中位约 ±11°。
- **体态量误差**：Flash 的综合误差分为 1.230（越低越好），优于 DWPose 和 ViTPose++ 各档，但不如“每个点取最佳教师”的组合（1.128）。
- **体态指标微调**：已试过，不采用。总分只改善约 0.8% 且不稳定，身体点 PCK 却下降 0.3–0.5 个百分点，因此保留原权重。

### Max（ViT-L/16，3.09 亿参数，输入 512×384）

计划 30 轮，在 Colab L4 上分多次训练，2026-12-13 从第 10 轮中途续训（轮次从 0 开始计）。最近一次完整验证是第 10 轮：总体 94.96%、身体 89.55%，略高于 Flash 的 94.93%，足部仍略低。断点保存在 Google Drive，可以续训。

### 接下来

- 正姿 Harness：用真实 LLM 跑站立照检查单；用同一个人重复拍的照片看结果稳不稳定，再做前后对比。
- 采集规范拍摄的站立照，在目标场景重新校准和验证。
- 补 GPA 躯干 8 点的独立人工参考。
- 产品界面。

## 文件夹一览

| 文件夹 | 是什么 | 状态 |
|---|---|---|
| `17点模型测试/` | 第一轮实验：11 个 RTMPose、ViTPose++ 模型在 COCO 1,000 张图上的 17 点对照。程序在 `pose_benchmark/`，报告在 `实验报告/`。 | 已完成，封存 |
| `34点模型测试/` | 第二轮实验：4 个 MeTRAbs 模型在 GPA 1,000 张图上的 34 点对照。 | 已完成，封存 |
| `133点模型测试/` | 第三轮实验：8 个全身模型在 COCO-WholeBody 1,000 张图上的 133 点对照。Flash 与现成模型的对比沿用这套固定测试集。 | 已完成，封存 |
| `Sapiens2教师实验/` | 在云端测试 Sapiens2-5B，与前面的模型比较 69 点中可对齐的部分。 | 已完成，封存 |
| `本地教师标注/` | 用 5 个教师模型给 33 万个人体生成伪标签的程序和协作指南。 | 标注已完成，保留 |
| `Flash训练/` | Flash 的训练程序、离线测试、操作手册和报告。 | **正在使用** |
| `正姿Harness/` | 体态检查和练习建议工具，接用户自己的大模型，支持 API 密钥和 MCP 两种接入；有用于开发和展示的桌面端（`start_desktop.cmd`）。 | **正在使用** |
| `Max训练/` | Max 的训练程序和 Colab 脚本。 | 分多次训练中 |
| `output/` | 调研与规划（`research/`）、隐私清理记录（`privacy/`）、外部资料（`资料/`）。 | 持续更新 |

## 数据与权重在哪里

仓库只跟踪代码、文档、配置、实验报告和小型记录。下面这些内容不在 Git 里，克隆仓库后需要另外准备：

| 内容 | 位置 |
|---|---|
| 标签库 `index.sqlite`（人工真值和 5 位教师的伪标签） | Google Drive 的 `pose69_max/base/index.sqlite` |
| COCO 与 Open Images 图库、3 万张 GPA 图 | Google Drive 的 `pose69_max/images/`（`coco2017.tar`、`openimages.tar`、`local_images_meta.tar`）和 `pose69_max/base/gpa_datasets.tar` |
| MAE ViT-B 预训练权重 | `Flash训练/pretrained/`，下载地址见 [Flash训练/README.md](Flash训练/README.md) |
| Flash 的主权重、质量头、校准和联合不确定度 | 公开下载：[MorSerO/ZZPosture-Flash](https://huggingface.co/MorSerO/ZZPosture-Flash)；训练用的原件在 `Flash训练/work/` |
| Flash 的标签数组 | Google Drive 的 `pose69_max/data/` |
| Max 的图片包、MAE ViT-L 权重、断点和最佳权重 | Google Drive 的 `pose69_max/` |
| 17/34/133 点和 Sapiens2 实验的数据集与模型权重 | 各实验目录内 |
| 教师标注的原始标注文件、清单和教师交换包 | Google Drive 的 `pose69_max/base/`（`annotations/`、`manifests/`、`teacher_exchange/`、`teacher_migrations/`） |

2026-12-16 起，上表中标签库、图库、标签数组和教师标注的数据只存在 Google Drive 上，本机副本已删除。要在本机重新生成 Flash 标签、续训或评测，先按 [Flash训练/训练操作手册.md](Flash训练/训练操作手册.md) 第 2 节下载恢复。Max 在 Colab 上直接读 Drive，不受影响。

## 移动或改名前要注意

- `本地教师标注/.venv` 是 Flash 训练使用的 Python 环境，**不能删**。`run.sh` 按固定路径找它，换位置要设置环境变量 `FLASH_PYTHON`。
- `Flash训练/source/`、`pretrained/` 和 `work/` 由 `config.json` 和程序直接引用，改名后训练和评测会找不到文件。`source/` 目前是空的，从 Drive 恢复时要放回原来的路径。
- 各实验目录里的 `模型/`、`数据/`、`COCO2017/` 等是权重和测试集存放处，后续对比会复用。
- 以 `.` 开头的文件夹是运行环境或缓存，平常不用打开。

## 已删除的旧目录

`本地训练/`（旧版 Flash）和 `69点模型训练/`（旧版方案与训练程序）在 2026-12 重写 Flash 时删除，已提交过的代码和文档可以从 Git 历史找回。`AGENTS.md` 和较早的文档里仍会提到这些路径。
