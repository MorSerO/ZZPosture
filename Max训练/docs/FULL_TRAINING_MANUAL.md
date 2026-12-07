# 正姿69点模型完整训练操作手册

更新日期 2026-11-21。教师配方 v0.3 采用五个家族代表。云端继续使用原 `~/pose69-training` 和已有环境。**Windows 本机从[第22节](#22-本机并行训练)开始**，使用项目根目录下的 `本地训练`；两端的日志、权重和断点各自保存在自己的 `work/`。要把每轮验证缩小到64条，见第20.7节。本机盘内直读图库说明见[第22.7节](#227-本机盘内直读图库)。

已经开训时，可按[第17.4节](#174-下载云端正在训练的-flash-预训练断点)备份云端当前进度，按[第22.5节](#225-安全暂停本机训练并恢复)暂停和恢复本机训练。

**云端五位教师已经完成时，从[第9.1节](#91-用已有五教师结果接上学生训练)开始。** 把 `pose69-training-handoff.zip` 和 `pose69-local-teacher-labels.zip` 上传到原 `~/pose69-training`，与 `train.py` 同层。该路线使用已有数据和标签，验收通过后做第7节的 GPU 检查，再按第10.1节开始 flash 自监督预训练。第2–6节的新环境和全量资料准备适用于从空目录开始的部署。

数据库读取补丁：teacher-db-lock-001。旧包第9.2步若出现database table is locked，按第20.1节单文件补丁处理，保留现有环境、模型与标签。

教师供图加速补丁：teacher-io-speed-001，见第20.2节。模型仍逐个、单人体推理，CPU/网络提前供图。

图片获取容错补丁：teacher-network-001，见第20.3节。当前完整源码包已包含上述三项修复，新安装无需再套用旧版补丁；小补丁只用于升级相应旧版。

大图缓存补丁：large-image-cache-001，见第20.4节。当前完整源码包也已包含此修复；教师及学生遇到PNG超出单条缓存上限时，保留完整RGB供模型使用，绕过该条磁盘缓存。

教师分工、暂停恢复和单教师标签交换见《本地与云端教师标注协作指南》。全部教师合并完整后，固定标签库进入学生训练。

本手册是训练操作的统一入口，覆盖资料上传、环境、全部教师、flash与max完整阶段、校准、测试、续训及归档。按顺序执行，不再穿插预览、缩小网络或缩短轮数的训练路线。教师权重只在云端下载。

## 目录

1. [完整训练的范围与验收标准](#1-完整训练的范围与验收标准)
2. [上传文件](#2-上传文件)
3. [解压到正确位置](#3-解压到正确位置)
4. [建立Python环境](#4-建立python环境)
5. [启用完整训练配置](#5-启用完整训练配置)
6. [校验资料并建立索引](#6-校验资料并建立索引)
7. [检查GPU和完整模型](#7-检查gpu和完整模型)
8. [当前教师配方](#8-当前教师配方v03)
9. [教师标签与学生训练对接](#9-教师标签与学生训练对接)
10. [flash完整训练](#10-flash完整训练)
11. [flash校准、完整测试与导出](#11-flash校准完整测试与导出)
12. [max完整训练](#12-max完整训练)
13. [max校准、完整测试与导出](#13-max校准完整测试与导出)
14. [每阶段如何确认完成](#14-每阶段如何确认完成)
15. [实时日志和后台运行](#15-实时日志和后台运行)
16. [中断后恢复训练](#16-中断后恢复训练)
17. [下载、归档和恢复文件](#17-下载归档和恢复文件)
18. [空间管理](#18-空间管理)
19. [查看自己的照片预测](#19-查看自己的照片预测)
20. [常见问题处理](#20-常见问题处理)
21. [本轮结果能证明什么](#21-本轮结果能证明什么)
22. [本机并行训练](#22-本机并行训练)

## 1. 完整训练的范围与验收标准

### 1.1 两个模型使用完整尺寸

| 模型 | 输入高×宽 | 参数量 | 定位微批次 | 梯度累积 | 等效批次 |
| --- | --- | ---: | ---: | ---: | ---: |
| flash | 384×288 | 59,925,491，约59.93M | 8 | 8 | 64 |
| max | 1024×768 | 1,201,361,907，约1.20B | 1 | 64 | 64 |

两档使用同一家族Transformer、69点语义、热图/局部偏移解码与误差分支。max增加骨干宽度、深度和输入分辨率；本手册使用完整1.20B网络。

定位训练使用BF16混合精度，模型规范权重和Adam状态保留FP32。max将优化器主权重/状态放到主机内存，GPU承担网络前反向；这影响显存与速度，不减少网络参数。max同时启用梯度检查点，以重计算换显存。质量训练冻结定位器，只更新误差分支。

你可以先完整训练flash，再完整训练max；只训练flash也完成flash的全部阶段。单卡上两档顺序运行。

### 1.2 每档执行相同的完整阶段

| 阶段 | 轮数 | 训练/输入数据集与记录数 | 训练/输入原图数 | 监督/标签来源 | 验证数据集与记录数（全量 / 快验64） |
| --- | ---: | --- | ---: | --- | --- |
| 自监督 `pretrain` | 50 | `train` 全部 331,506 条（COCO-WholeBody 128,701 + Open Images V7 172,805 + GPA 30,000） | 120,814 张（COCO 48,656 + Open Images 42,158 + 本地 GPA 30,000） | 无关键点标签（仅人体框裁剪 + 75% MAE 图像块重建） | `val` 全部 13,937 条 / 4,320 图（COCO 6,202 / 2,334 图 + Open Images 7,735 / 1,986 图）；快验 64 条 / 61 图（COCO 34 图 + Open Images 27 图） |
| 真值锚定 `warmup` | 5 | `train` 有 GT 的 158,701 条（COCO-WholeBody 128,701 + GPA 30,000；**不用 Open Images**） | 78,656 张（COCO 48,656 + 本地 GPA 30,000） | 部分真实 GT（COCO 61 点：身17+足6+面38；GPA 8 点：头颈躯干8） | `val` 有 GT 的 6,202 条 / 2,334 图（仅 COCO-WholeBody）；快验 64 条 / 62 图（仅 COCO） |
| 蒸馏 `distill` | 30 | `train` 全部 331,506 条（COCO-WholeBody 128,701 + Open Images V7 172,805 + GPA 30,000） | 120,814 张（COCO 48,656 + Open Images 42,158 + 本地 GPA 30,000） | GT 优先锚定 + 五位教师全图伪标签（5×331,506 = 1,657,530 条，已存于 `work/data/index.sqlite`）＋复核门控 | `val` 有 GT 的 6,202 条 / 2,334 图（仅 COCO-WholeBody）；快验 64 条 / 62 图（仅 COCO） |
| 定位精调 `finetune` | 20 | `train` 有 GT 的 158,701 条（COCO-WholeBody 128,701 + GPA 30,000；**不用 Open Images**） | 78,656 张（COCO 48,656 + 本地 GPA 30,000） | 部分真实 GT（COCO 61 点 + GPA 8 点），不再使用教师伪标签 | `val` 有 GT 的 6,202 条 / 2,334 图（仅 COCO-WholeBody）；快验 64 条 / 62 图（仅 COCO） |
| 质量训练 `quality` | 30 | `quality_train` 有 GT 的 5,974 条（**仅 COCO-WholeBody**；同角色 8,066 条 Open Images 因 `gt=0` 不读取） | 2,193 张（仅 COCO） | 冻结定位器提取点特征 + COCO 61 点真实解码残差（不含 GPA8） | `quality_val` 有 GT 的 1,465 条 / 559 图（仅 COCO；快验 64 条 / 62 图） |
| 概率校准 `calibrate`（probability） | 完整一遍 | `calibration_prob` 有 GT 的 2,229 条（**仅 COCO-WholeBody**；同角色 2,747 条 Open Images 不读取） | 833 张（仅 COCO） | 冻结质量分支 logits + COCO 61 点真实容差事件 | 不更新定位器或质量权重 |
| 误差半径校准 `calibrate`（radius） | 完整一遍 | `calibration_set` 有 GT 的 2,242 条（**仅 COCO-WholeBody**；同角色 2,704 条 Open Images 不读取） | 882 张（仅 COCO） | 冻结质量分支误差尺度 + COCO 61 点真实残差保形校准 | 不更新定位器或质量权重 |
| 最终测试 `evaluate` | 完整一遍 | `test` 有 GT 的 3,000 条（**仅 COCO-WholeBody**；同角色 3,846 条 Open Images 不读取） | 1,142 张（仅 COCO） | 独立测试集 COCO 61 点真实参考（不参与训练、选权重或校准） | 不参与训练或选权重 |

**所有步骤实际用到的不重复原图汇总**：全流程合计 **130,743 张**不重复原图，其中 **30,000 张 GPA 训练裁剪图**已在本地磁盘，需读取的公开原图共 **100,743 张**（COCO-WholeBody `train2017` 全部 7 角色合计 **56,599 张** + Open Images V7 `train` 的 `train` 角色 **42,158 张**与 `val` 角色 **1,986 张**；索引中分入 `quality_*`/`calibration_*`/`test` 的另外 4,814 张 Open Images 因 `gt=0` 在所有步骤中均不会读取）。所有人工参考标注、人框清单与五教师伪标签均已完整保存在本地 `work/data/index.sqlite` 中。

“全部”指本次已准备、已冻结的数据池，不代表公开数据集的全部原始图库。Open Images提供的是关节无标签人框，不能计入有GT样本。现有数据包已经确定，不能把它称作百万有效人体训练集。

MAE自监督按算法遮挡75%的patch，仅编码可见token；后续定位阶段使用完整输入。图像增强和打乱每轮变化，固定样本身份不变。

### 1.3 完整配置的检查点

本手册使用`full_training_config.json`，把训练期间验证上限设为`null`，并固定50/5/30/20/30轮。所有训练命令使用全量清单，不设置样本数或更新次数上限。校准和测试同样遍历全部有效参考。

每完成一个阶段，都执行本手册给出的`full_training_check.py`检查。它检查完整轮数、实际优化器更新数、完整模型参数量/尺寸、必需父阶段、数据身份和权重摘要；失败时先处理问题，再进入下一阶段。

### 1.4 GPA8的定位与可信度要分别看

69点=身体17＋足6＋面部38＋GPA躯干/头颈8。**GPA8有教师、有训练真值，会进入定位训练。** 本批3万GPA训练图都在train；尚未单独准备GPA质量训练、概率校准、半径校准角色。

因此可以完整训练69点定位网络，并完成已有61类点参考上的质量训练/校准；当前资料不能让你宣称69点可信度已经全部验证。GPA8没有独立质量参考时，导出对应可信度字段保持为空。原1000张GPA测试资料仍保留，且已用于先前模型比较/教师选择，不能回填成新训练样本或当作未经使用的盲测证据。

这项数据缺口需要后续按人物/序列分组补齐，不能靠增加教师数量或把教师响应当真值解决。见第21节。

## 2. 上传文件

从本机项目`69点模型训练/release/`取本次最新版四个文件：

| 文件名 | 作用 |
| --- | --- |
| `pose69-training.zip` | v1.2源码、完整配置、统一手册及教师下载/检查工具 |
| `pose69-training.zip.sha256` | 源码包传输校验 |
| `pose69-ready-data.zip` | 约2.74GB资料包，含COCO JSON、Open Images清单、GPA训练子集 |
| `pose69-ready-data.zip.sha256` | 资料包传输校验 |

在服务器文件面板建立一个新的空目录，把四个文件上传到同一目录。不要把ZIP先放到某个旧的`work/`里面。教师权重、整个本机项目、旧实验和本机Python环境都不需要上传。

如果你以前已生成旧教师缓存，本次G1/G6复核策略改变，不能直接混用旧标签继续蒸馏。保留旧目录，按本手册在新的目录建立这次完整实验。正在运行的任务不要通过覆盖源码来更新。

## 3. 解压到正确位置

打开服务器终端，进入刚才四个文件所在目录，然后执行：

```bash
ls -lh pose69-training.zip pose69-ready-data.zip
sha256sum -c pose69-training.zip.sha256
sha256sum -c pose69-ready-data.zip.sha256
unzip -n pose69-training.zip
cd pose69-training
unzip -n ../pose69-ready-data.zip
```

两条摘要检查应显示`OK`。校验失败时重新上传对应文件。`unzip -n`保留已有同名文件，后续逐文件摘要会检查是否与本批资料一致。

解压后应有：

```text
pose69-training/
  train.py
  config.json
  full_training_config.json
  setup_env.sh
  run_stage.sh
  label_full_teachers.sh
  prepare_ready_data.sh
  cloud/
    full_training_check.py
    prepare_ready_data.py
    download_teacher.py
  schemas/
    teacher_plan.json
    teacher_assets.json
  ready_data_manifest.json
  work/
    input/
      coco_wholebody_train_v1.0.json
      oid_train_boxes.csv
      oid_class_descriptions.csv
    manifests/
      openimages_person.jsonl
      gpa_train.jsonl
    datasets/
      gpa_train/
        多个数字文件名.png
```

检查关键文件：

```bash
ls train.py full_training_config.json label_full_teachers.sh
ls work/input/coco_wholebody_train_v1.0.json
ls work/manifests/gpa_train.jsonl work/manifests/openimages_person.jsonl
```

从这一节开始，后续所有命令都在`pose69-training`目录执行。重新连接终端后，先进入这个目录，再继续操作。

## 4. 建立Python环境

### 4.1 先检查设备和空间

```bash
nvidia-smi
free -h
df -h .
conda --version
```

应能识别4090D和显存。max建议主机内存至少64GB，实际可用内存还需看服务器限制。完整训练配置将`work/`上限设为60GiB，系统、环境、上传ZIP和外部归档另计；安排max时建议至少留出约80GB可用磁盘空间。这里是容量规划，不是完整训练峰值实测。

### 4.2 推荐用Conda建立固定环境

在新的程序目录执行：

```bash
conda create -p "$PWD/.venv" --override-channels -c conda-forge python=3.11 pip -y
bash setup_env.sh student
.venv/bin/python --version
.venv/bin/python -m pip check
```

不需要执行`conda activate`；后续始终显式调用`.venv/bin/python`。安装器会在这个环境中安装PyTorch 2.9.1/cu128及训练依赖。

如果服务器没有Conda，但已提供Python3.11，改用以下安装方式；二选一即可：

```bash
PYTHON_BIN=python3.11 bash setup_env.sh student
.venv/bin/python --version
.venv/bin/python -m pip check
```

如果已有本程序的`.venv`，先确认其中Python为3.11，再执行`bash setup_env.sh student`核对依赖。不要向另一个旧实验环境混装这些依赖。

### 4.3 重新连接或服务器重启后激活原环境

先进入原来包含`train.py`的项目目录；默认位置可执行`cd ~/pose69-training`。对于第4.2节创建的Conda前缀环境，直接复制：

```bash
conda activate "$PWD/.venv"
.venv/bin/python --version
```

应显示Python3.11。环境仍在时不需要重建或重装；缺少`.venv/bin/activate`不代表Conda环境丢失。后续命令继续显式使用`.venv/bin/python`，也可以不手动激活。标签续跑选择原教师命令，学生续训按第16节使用原阶段和恢复检查点，不重新建立索引。

## 5. 启用完整训练配置

先检查现有 `config.json`。若已经输出 `"state": "passed"`，沿用原文件。

```bash
.venv/bin/python -B cloud/full_training_check.py config
```

若从未启用完整配置，且 `config.json` 使用本项目默认的 `work` 目录，先备份原配置再启用。

```bash
cp -n config.json config.package.json
cp full_training_config.json config.json
.venv/bin/python cloud/full_training_check.py config
```

应输出`"state": "passed"`。关键设置为：

| 设置 | 完整协议 |
| --- | --- |
| 自监督/锚定/蒸馏/精调/质量轮数 | 50 / 5 / 30 / 20 / 30 |
| `validation_samples` | `null`，遍历全部有效验证记录 |
| flash定位批次/累积 | 8 / 8 |
| max定位批次/累积 | 1 / 64 |
| 质量分支批次 | 128 |
| 容差事件 | 误差≤原始人体框对角线5% |
| 误差圆覆盖目标 | 每点95% |
| 每点校准最低参考数 | 100 |
| `workspace_limit_gib` | 60 |
| 图像/教师/质量特征缓存子限额 | 6 / 24 / 4GiB |

完成后不要再次覆盖配置。特别是训练中途改变验证上限、轮数、批次或教师库，会改变续训身份；需要保持原设置恢复。

## 6. 校验资料并建立索引

```bash
bash prepare_ready_data.sh
.venv/bin/python cloud/full_training_check.py data
.venv/bin/python train.py status
```

这个步骤校验资料包30,006个数据文件、生成COCO清单，并把三组资料一次性合并进固定索引。它不训练模型，也不会下载COCO/Open Images整库图片。

应得到：

| 角色 | 全部人体记录 | 有部分关节GT的记录 | COCO-WholeBody（记录 / 原图） | Open Images V7（记录 / 原图，无GT） | GPA（记录 / 原图） |
| --- | ---: | ---: | --- | --- | --- |
| `train` | 331,506 | 158,701 | 128,701 / 48,656 | 172,805 / 42,158 | 30,000 / 30,000 |
| `val` | 13,937 | 6,202 | 6,202 / 2,334 | 7,735 / 1,986 | 0 / 0 |
| `quality_train` | 14,040 | 5,974 | 5,974 / 2,193 | 8,066 / 1,908（阶段不读） | 0 / 0 |
| `quality_val` | 3,562 | 1,465 | 1,465 / 559 | 2,097 / 473（阶段不读） | 0 / 0 |
| `calibration_prob` | 4,976 | 2,229 | 2,229 / 833 | 2,747 / 735（阶段不读） | 0 / 0 |
| `calibration_set` | 4,946 | 2,242 | 2,242 / 882 | 2,704 / 743（阶段不读） | 0 / 0 |
| `test` | 6,846 | 3,000 | 3,000 / 1,142 | 3,846 / 955（阶段不读） | 0 / 0 |
| 合计 | 379,813 | 179,813 | 149,813 / 56,599 | 200,000 / 48,958（实际用到 44,144） | 30,000 / 30,000 |

train中有GT的158,701条=128,701条COCO＋30,000条GPA；另外172,805条为Open Images无关节点真值人框。无GT记录用于自监督/蒸馏，不参加GT误差拟合或准确率统计。索引中全部不重复原图为 135,557 张，其中全流程实际会读取 **130,743 张**（本地 GPA 30,000 张 + COCO 56,599 张 + Open Images `train`/`val` 44,144 张）。

重复运行准备命令会验证同一索引；如果已有另一份非空索引，程序会拒绝混用。不要先建立一个只含COCO的索引，再尝试往里面追加其他来源。

GPA清单使用相对路径，不需要在服务器保留本机盘符。COCO/Open Images通过公开图片地址逐张读取，缓存超限后按需重新获取；首次读取的原图摘要被记录，之后内容改变会报错。

当前只完成图片ID/分组隔离，跨来源像素重复和近重复审计尚未完成。正式精度/可靠性结论须补做这一审计，见第21节。

## 7. 检查GPU和完整模型

先检查flash完整模型：

```bash
.venv/bin/python train.py check --model flash --backward
```

准备训练max时，执行它自己的检查：

```bash
.venv/bin/python train.py check --model max --backward
```

检查会运行所选完整参数量和完整输入的一次随机数据前反向/更新，验证CUDA卷积、注意力和基本显存可用性，不产生已训练学生权重。flash此检查的单次批次为1；其正式批次8的运行仍应留意实际显存。

出现CUDA或显存错误时先处理设备问题，再启动对应完整阶段。程序不自动改成较小网络。完整max的4090D峰值显存、吞吐和收敛仍需你这次实际验收；已有本地结构检查不能替代它。

## 8. 当前教师配方v0.3

日期：2026-11-15。当前只使用DWPose-L384、RTMW-L384、ViTPose++-H133、Sapiens2-5B、MeTRAbs-XL384，每个家族一个版本。69点语义和原样本划分不变，DWPose面部38点原缓存保留。完整列表与逐模型复制命令见《本地与云端教师标注协作指南》。

MeTRAbs不再跳过无内参图片：有内参用原值，无内参省略API参数并按默认55度视场角推理，保存二维骨架和假设来源。每教师均需为完整331506人体记录生成所分配坐标。原只计算3万GPA、其他写空标记的做法已废弃。

## 9. 教师标签与学生训练对接

### 9.1 用已有五教师结果接上学生训练

本次本地五个教师各有 **331,506 条**训练人体坐标。通常原云端已有 DWPose、RTMW 和 Sapiens2，已有记录会和本地留档的坐标摘要核对。MeTRAbs 和 ViTPose++-H 已从本地库导出，存于 `pose69-local-teacher-labels.zip`。同一训练索引共有 379,813 个人体记录，其中 331,506 条供训练，来自 120,814 张不同的训练图片。

先把 `69点模型训练/release/` 的两个 ZIP 上传到原服务器的 `train.py` 同层。保证原训练 workspace 中没有正在运行的教师或学生任务，进入原工程并激活现有环境。

```bash
cd ~/pose69-training
conda activate "$PWD/.venv"
.venv/bin/python --version
```

首次补齐标签对接工具时运行下面一行。若原工程已有 `cloud/student_handoff.py`，包括已装过对接补丁或使用完整新源码包的情况，直接执行随后的一组命令。

```bash
.venv/bin/python -B pose69-training-handoff.zip
```

按默认 `work` 路径执行以下命令。若另外配置了 workspace，标签包解压到该 workspace 的 `exchange/incoming/`。标签 ZIP 由 `unzip` 解出两个 SQLite 和各自的 JSON 校验单。

```bash
.venv/bin/python -B cloud/full_training_check.py config &&
mkdir -p work/exchange/incoming &&
unzip -n pose69-local-teacher-labels.zip -d work/exchange/incoming &&
.venv/bin/python -u -B cloud/student_handoff.py prepare
```

补丁自动备份涉及的源码，包含学生读图的原图摘要重试修复，并让蒸馏读标签使用已有主键。导入程序检查整份索引的样本身份、五位教师的坐标和原图摘要，复用吻合的完整标签。它从 `incoming` 或原云端 `outgoing` 查找缺少的标签包。若还提示缺 DWPose、RTMW 或 Sapiens2，按提示补传该教师的 `.pose69.sqlite` 与同名 `.pose69.sqlite.json`，本机原件在 `本地教师标注/work/exchange/incoming/`。如果提示坐标或原图版本冲突，保留屏幕上的教师名或样本 ID，核对原工程和来源文件。重新运行同一组命令可继续已验证的部分。

出现 `STUDENT DATA READY | 5 teachers | 331506 coordinate records per teacher` 即完成数据对接。验收记录在 `work/exchange/student_handoff/`，生效标签在 `work/data/index.sqlite`。接下来按第7节检查 flash，然后跳到第10.1节。保留 `config.json`、现有 `work` 和两份上传包，续训按第16节。

### 9.2 从尚无标签的工作区开始

已有环境无需重装。新服务器仍按原setup_env.sh分别准备onnx、sapiens、metrabs运行时，权重只在云端下载。本机5B禁用但可导入云端标签。升级前停止旧任务，按新版协作指南安装小补丁，旧配方不兼容数据先归档，DWPose完整标签原样保留。

顺序补齐当前5教师可执行：

```bash
HF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh
```

按本地/云端分工时，直接使用协作指南第9节单个教师的完整命令，不要启动全量脚本重复另一端已分配的教师。全部合并后检查：

```bash
.venv/bin/python -B cloud/full_training_check.py teachers
```

只有真实非空坐标覆盖全部记录且身份匹配才通过。标签存work/data/index.sqlite，5教师完成后冻结bank再训练学生。已知或估计相机条件均有来源记录，估计条件下的3D不当真实测量。

## 10. flash完整训练

先确认第9节整个标签库已通过检查。以下五个阶段按顺序执行；每段完成检查通过后，先按第17节保存该阶段文件，再继续下一段。

每个代码块用 `&&` 连接训练与验收。请整块复制。训练命令退出成功后，Shell 才会运行阶段验收。若先报工作区被占用，再按[第14节](#14-每阶段如何确认完成)检查当前任务。

### 10.1 自监督：50轮

```bash
bash run_stage.sh flash pretrain --epochs 50 &&
.venv/bin/python cloud/full_training_check.py stage --model flash --stage pretrain
```

**本步使用数据集**：训练用 `train` 全部 **331,506 条**（COCO-WholeBody `train2017` 128,701 条 / 48,656 图 + Open Images V7 `train` 172,805 条 / 42,158 图 + 本地 GPA `train` 30,000 条 / 30,000 图，共 120,814 张原图，仅用人体框与图像，不用关键点标注）；验证用 `val` 全部 **13,937 条 / 4,320 图**（COCO 6,202 / 2,334 图 + Open Images 7,735 / 1,986 图；若启用快验 `quick-val-64-v1` 则为前 64 条 / 61 图，含 COCO 34 图与 Open Images 27 图）。不读取质量拟合/校准/测试图像用于训练。该阶段保存自监督后的骨干及网络状态，姿态头还没有完成定位监督。

完成后保存`stages/pretrain/best.safetensors`、`best.json`、`resume/last.pt`、`last.json`和本轮运行记录。pretrain不是可直接作为姿态产品使用的导出模型，因此这一步直接下载阶段文件，不执行姿态模型export。

### 10.2 真值锚定：5轮

```bash
bash run_stage.sh flash warmup --epochs 5 --init pretrain &&
.venv/bin/python cloud/full_training_check.py stage --model flash --stage warmup
```

**本步使用数据集**：训练仅用 `train` 中有 GT 的 **158,701 条 / 78,656 图**（COCO-WholeBody `train2017` 128,701 条 / 48,656 图监督 61 类点 + 本地 GPA `train` 30,000 条 / 30,000 图监督躯干 8 点；**不使用 Open Images**）；验证用 `val` 有 GT 的 **6,202 条 / 2,334 图**（仅 COCO-WholeBody；快验为前 64 条 / 62 图）。按各图已有点位掩码监督，缺失真值不充当零坐标标签。

### 10.3 逐点蒸馏：30轮

```bash
.venv/bin/python cloud/full_training_check.py teachers &&
bash run_stage.sh flash distill --epochs 30 --init warmup &&
.venv/bin/python cloud/full_training_check.py stage --model flash --stage distill
```

**本步使用数据集**：训练用 `train` 全部 **331,506 条 / 120,814 图**（COCO-WholeBody 128,701 / 48,656 图 + Open Images V7 172,805 / 42,158 图 + 本地 GPA 30,000 / 30,000 图），并从 `work/data/index.sqlite` 读取五位教师全图伪标签（5×331,506 = 1,657,530 条）；已有 GT 保持最高优先级，其他点按主/复核教师缓存形成监督，默认伪标签权重 0.3。验证用 `val` 有 GT 的 **6,202 条 / 2,334 图**（仅 COCO-WholeBody；快验为前 64 条 / 62 图）。

### 10.4 有标注定位精调：20轮

```bash
bash run_stage.sh flash finetune --epochs 20 --init distill &&
.venv/bin/python cloud/full_training_check.py stage --model flash --stage finetune
```

**本步使用数据集**：训练仅用 `train` 中有 GT 的 **158,701 条 / 78,656 图**（COCO-WholeBody 128,701 / 48,656 图 + 本地 GPA 30,000 / 30,000 图；**不使用 Open Images** 与教师伪标签）；验证用 `val` 有 GT 的 **6,202 条 / 2,334 图**（仅 COCO-WholeBody；快验为前 64 条 / 62 图），位置精度以该阶段验证集 PCK 选最佳权重。此前质量/校准/测试角色仍不进入定位训练。

### 10.5 质量分支：30轮

```bash
bash run_stage.sh flash quality --epochs 30 --init finetune &&
.venv/bin/python cloud/full_training_check.py stage --model flash --stage quality
```

**本步使用数据集**：仅用 **COCO-WholeBody** 的 `quality_train` 有 GT 的 **5,974 条 / 2,193 图**与 `quality_val` 有 GT 的 **1,465 条 / 559 图**（快验为前 64 条 / 62 图；同角色中 `gt=0` 的 Open Images 不读取，且当前不含 GPA）。冻结定位器，计算 61 点真实解码误差并缓存冻结点特征后，完整训练误差均值、q50、q95 和容差事件分支 30 轮。

缓存特征绑定定位权重摘要，不能拿另一版定位器的特征继续训练。GPA8没有本角色真值时，对应可靠性输出保持未验收状态。

## 11. flash校准、完整测试与导出

### 11.1 两种校准都运行

```bash
bash run_stage.sh flash calibrate --init quality --kind both --min-reference 100 &&
.venv/bin/python cloud/full_training_check.py calibration --model flash
```

**本步使用数据集**：仅用 **COCO-WholeBody** 的 `calibration_prob` 有 GT 的 **2,229 条 / 833 图**（概率温度校准）和 `calibration_set` 有 GT 的 **2,242 条 / 882 图**（保形误差半径校准）；同角色中 `gt=0` 的 Open Images 不读取，且当前不含 GPA。校准不改变定位权重；不足 100 个有效参考的点保留空值，不能通过降低最低参考数来填满表格。

### 11.2 完整测试

```bash
bash run_stage.sh flash evaluate --init quality --split test &&
.venv/bin/python cloud/full_training_check.py evaluation --model flash
```

**本步使用数据集**：仅用 **COCO-WholeBody** 的 `test` 有 GT 的 **3,000 条 / 1,142 图**（同角色中 `gt=0` 的 Open Images 不读取）；完整计分不按预测响应删困难点。该步骤是本批统一测试池，尚不包含额外的 GPA8 测试角色。

### 11.3 导出

```bash
bash run_stage.sh flash export --init quality
```

固定下载文件：

```text
work/downloads/flash-latest.zip
```

它包含规范FP32权重、模型说明、69点表及可用的匹配校准；不是随机参数，也不是低参数替代模型。完整恢复文件另外保存在`work/artifacts/flash/resume/last.pt`。

## 12. max完整训练

flash不是max的必需前置模型。两档共享教师库和样本身份，分别自监督和训练自己的权重。开始max前确认空间、主机内存及第7节max完整GPU检查通过；flash训练/教师推理已经退出。

以下阶段均使用完整1024×768、1,201,361,907参数的max，微批次1、累积64。按顺序执行，每阶段完成后先归档。

### 12.1 自监督：50轮

```bash
bash run_stage.sh max pretrain --epochs 50 &&
.venv/bin/python cloud/full_training_check.py stage --model max --stage pretrain
```

**本步使用数据集**：与第10.1节相同——训练用 `train` 全部 331,506 条 / 120,814 图（COCO-WholeBody 128,701 + Open Images V7 172,805 + 本地 GPA 30,000），验证用 `val` 全部 13,937 条 / 4,320 图（COCO + Open Images；快验 64 条 / 61 图）。不会默认用 flash 权重替代 max 的自监督。

### 12.2 真值锚定：5轮

```bash
bash run_stage.sh max warmup --epochs 5 --init pretrain &&
.venv/bin/python cloud/full_training_check.py stage --model max --stage warmup
```

**本步使用数据集**：与第10.2节相同——训练仅用 `train` 有 GT 的 158,701 条 / 78,656 图（COCO-WholeBody 128,701 + 本地 GPA 30,000；不用 Open Images），验证用 `val` 有 GT 的 6,202 条 / 2,334 图（仅 COCO-WholeBody；快验 64 条 / 62 图）。

### 12.3 蒸馏：30轮

```bash
.venv/bin/python cloud/full_training_check.py teachers &&
bash run_stage.sh max distill --epochs 30 --init warmup &&
.venv/bin/python cloud/full_training_check.py stage --model max --stage distill
```

**本步使用数据集**：与第10.3节相同——训练用 `train` 全部 331,506 条 / 120,814 图（COCO-WholeBody + Open Images V7 + 本地 GPA）＋ `work/data/index.sqlite` 内五教师冻结坐标（5×331,506 条），验证用 `val` 有 GT 的 6,202 条 / 2,334 图（仅 COCO-WholeBody；快验 64 条 / 62 图）。

### 12.4 定位精调：20轮

```bash
bash run_stage.sh max finetune --epochs 20 --init distill &&
.venv/bin/python cloud/full_training_check.py stage --model max --stage finetune
```

**本步使用数据集**：与第10.4节相同——训练仅用 `train` 有 GT 的 158,701 条 / 78,656 图（COCO-WholeBody + 本地 GPA；不用 Open Images），验证用 `val` 有 GT 的 6,202 条 / 2,334 图（仅 COCO-WholeBody；快验 64 条 / 62 图）。

### 12.5 质量分支：30轮

```bash
bash run_stage.sh max quality --epochs 30 --init finetune &&
.venv/bin/python cloud/full_training_check.py stage --model max --stage quality
```

**本步使用数据集**：与第10.5节相同——仅用 COCO-WholeBody 的 `quality_train` 有 GT 的 5,974 条 / 2,193 图与 `quality_val` 有 GT 的 1,465 条 / 559 图（快验 64 条 / 62 图；不用 Open Images，当前不含 GPA）。冻结 max 定位器，重新提取绑定 max 权重的完整质量特征；不能复用 flash 的冻结特征或校准。

## 13. max校准、完整测试与导出

```bash
bash run_stage.sh max calibrate --init quality --kind both --min-reference 100 &&
.venv/bin/python cloud/full_training_check.py calibration --model max &&
bash run_stage.sh max evaluate --init quality --split test &&
.venv/bin/python cloud/full_training_check.py evaluation --model max &&
bash run_stage.sh max export --init quality
```

**本步使用数据集**：与第11节相同——仅用 COCO-WholeBody 的 `calibration_prob`（2,229 条 / 833 图）、`calibration_set`（2,242 条 / 882 图）和 `test`（3,000 条 / 1,142 图），数值分别为 max 拟合。最终下载：

```text
work/downloads/max-latest.zip
```

max单份FP32权重约4.81GB，下载与校验会比flash久。错误或空间不足时保留日志，不以未完成文件代替完整模型。

## 14. 每阶段如何确认完成

对于本手册固定数据与批次，每档应累计：

| 阶段 | 完成轮数 | 优化器更新总数 |
| --- | ---: | ---: |
| pretrain | 50 | 259,000 |
| warmup | 5 | 12,400 |
| distill | 30 | 155,400 |
| finetune | 20 | 49,600 |
| quality | 30 | 1,410 |

这是程序工作量预期，不是已在4090D实测完成。阶段检查器会核对这些数量、父阶段、参数量、输入尺寸和摘要。该阶段的`summary.json`须为`state=complete`。优化器每累积64个定位人体记录更新一次；日志step不是图片数。

`best.json`的epoch可能小于最后一轮，因为最佳权重可能出现在较早的轮次。是否完整结束，应看阶段summary、当前恢复点和检查器，不把“最佳出现在第几轮”当作实际只训练了几轮。日志epoch通常从0计数。

在当前阶段结束后、下一阶段开始前执行阶段检查。进入下一阶段后滚动恢复点会更新，不能再要求当前last.pt属于上一阶段。

### 14.1 工作区被占用或未找到 `best.json`

`best.safetensors` 和 `best.json` 要等该阶段第一次验证完成才生成。训练最早在第一次优化器更新后保存 `resume/last.pt` 和 `resume/last.json`，所以第一轮训练中断时也可能存在续训点。全阶段验收还需要该阶段的完成记录和匹配的文件摘要。

之前已经部署教师标签对接补丁时，将 `69点模型训练/release/pose69-stage-check-fix.zip` 上传到原 `train.py` 同层，再执行以下命令。完整新源码已包含诊断脚本，可直接运行第二行。将 `flash` 和 `pretrain` 换成实际的模型及阶段。

```bash
.venv/bin/python -B pose69-stage-check-fix.zip &&
.venv/bin/python -B cloud/full_training_check.py progress --model flash --stage pretrain
```

| `state` | 接下来怎么操作 |
| --- | --- |
| `workspace_busy` | 有任务使用同一个工作区。查看 `lock.owner`。如果 `lock.owner.log` 有值，它是当前任务的日志，路径相对于报告中的 `workspace`。等该任务退出后再判断是否需要启动或续训。 |
| `launch_blocked`、`not_started` | 工作区空闲，该阶段没有留下恢复点。若是首次运行 flash，从第10.1节启动完整预训练。 |
| `resume_candidate` | 找到同一阶段的完整恢复文件对。根据 `latest_attempt.failure` 先解决上次中断原因，再用原命令加 `--resume`。续训程序会校验恢复点摘要和原参数。 |
| `ready_for_stage_check` | 有标记完成的最佳权重。运行对应 `stage` 命令核对全阶段记录。 |
| `incomplete_artifacts`、`review_attempt`、`lock_unknown` | 先查看报告里的文件状态和失败记录。若只留下权重或配套 JSON 的一半，保留现有文件，从原归档核对同一份文件对。 |

工作区锁会由系统在持有进程退出后释放。保留 `work/locks/gpu.lock` 原文件，用上述只读检查确认是否空闲。若重复启动生成了一次失败记录，通过 `lock.owner.log` 查看实际仍在运行的任务。

## 15. 实时日志和后台运行

### 15.1 每次只启动一个长任务

例如，把flash完整自监督放到后台：

```bash
nohup bash run_stage.sh flash pretrain --epochs 50 > launch_flash_pretrain_full.log 2>&1 &
```

对应完整max蒸馏：

```bash
nohup bash run_stage.sh max distill --epochs 30 --init warmup > launch_max_distill_full.log 2>&1 &
```

这是对应前台阶段命令的替代启动方式，不能重复启动同一任务。其余阶段照第10/12节的完整参数启动，可使用各自不同的launch文件名。

### 15.2 另开终端看日志

使用 `watch_training.py`。完整源码包在 `train.py` 同层已有该文件。已有服务器从 `69点模型训练/release/watch_training.py` 单独上传到同层即可，训练运行期间可以直接使用。另开终端执行下面一组命令。

```bash
cd "$HOME/pose69-training" &&
.venv/bin/python -u -B watch_training.py --model flash --stage pretrain
```

查看器会随新的启动或续训切换目录，`[过程]` 显示程序启动、读图、速度、检查点和错误，`[逐步]` 显示每次优化器更新的 `global_step`。逐步文件还未创建或一段时间没有新日志时会显示状态。`last.json` 记的是上一次成功写入的恢复点，它只用于续训核对。看 max 时将 `--model flash` 改成 `--model max`。把 `--stage` 改为对应阶段，或省略它以跟随该模型的当前运行。按 `Ctrl+C` 可以退出查看器。

训练日志中的 `people_per_second` 是累计人体处理速率，加速版 `recent_people_per_second` 表示最近一段的速率。当前确切运行状态也可按第14.1节检查。

GPU查看：

```bash
nvidia-smi
```

长期耗时以当前完整模型的实际吞吐计算；此前排期是情景假设，不是本手册完整任务的工期保证。

## 16. 中断后恢复训练

### 16.1 恢复当前同一阶段

flash完整自监督：

```bash
bash run_stage.sh flash pretrain --epochs 50 --resume
```

flash完整蒸馏：

```bash
bash run_stage.sh flash distill --epochs 30 --init warmup --resume
```

max完整精调：

```bash
bash run_stage.sh max finetune --epochs 20 --init distill --resume
```

其余阶段保留原来的model、stage、epochs、init，增加`--resume`。同一阶段恢复会读取优化器、随机状态和已处理位置，不会从第一轮重新算完。

默认在首次更新、每200次优化器更新及轮次/阶段边界保存完整恢复点。意外退出可能损失最近一次保存之后的更新。数据、教师映射、源码、验证上限或关键训练设置变化时，会拒绝续训；先核对身份，不要用覆盖旧输出消除错误。

### 16.2 完整恢复点只有当前阶段一份

```text
work/artifacts/flash/resume/last.pt
work/artifacts/flash/resume/last.json
work/artifacts/max/resume/last.pt
work/artifacts/max/resume/last.json
```

每档独立保存。下一阶段会更新该档last.pt，所以想保留历史阶段的完整续训能力，必须先归档当时的last.pt和last.json。各阶段best会继续保留，但best只有规范模型权重，不包含历史优化器全部状态。

### 16.3 搬到另一台服务器

先按第17.4节下载检查点和当时的源码与配置。更换服务器时，在独立工作目录放入对应阶段的恢复文件对和最佳权重文件对。保留原训练命令、点表、训练配置与验证口径。按第17.3节保存旧服务器的 `work/data/index.sqlite`，同时保留 `work/datasets/gpa_train/` 的原图或现有资料包。完整索引内含五位教师标签及图像摘要。后续阶段还要归档对应的父阶段最佳权重。

恢复时核对原索引记录的绝对图片路径，尤其是 GPA 原图。新服务器须让这些路径指向同一批原图，并确认原图可读，再用原命令加 `--resume`。在不同路径重建索引会改变续训签名。本项目已准备的 `本地训练/work/data/index.sqlite` 使用本机图片路径，原生指纹与云端索引不同。想在本机接着云端同一步训练，先把备份解压到独立目录，核对旧索引、原图路径和快验配置，再决定迁移方式。保持现有本机断点独立保存。

COCO/Open Images缓存被淘汰后仍要联网取得原图。长期严格复现需另行保存合法图像副本或可长期读取的来源；原图地址未来失效不是checkpoint能够补回的内容。

## 17. 下载、归档和恢复文件

### 17.1 每阶段完成后的顺序

1. 等当前进程退出。
2. 运行该阶段完整检查，确认passed。
3. 下载下表文件，按`模型/阶段/运行编号`存放，核对last.json中的SHA。
4. 记录完成状态，再启动下一阶段。

| 要保留的文件 | 用途 |
| --- | --- |
| `work/artifacts/模型/stages/阶段/best.safetensors` | 本阶段最佳规范权重 |
| 同目录`best.json` | 参数、输入、数据身份、选权重依据、完整标记与摘要 |
| `work/artifacts/模型/resume/last.pt` | 当时完整续训状态 |
| 同目录`last.json` | 阶段、更新位置、大小、SHA |
| 对应`work/runs/模型/运行编号/` | 实际执行源码、配置、日志、指标、失败或完成记录 |

预训练阶段也按此表保存，不能省略其恢复文件。其他阶段若需额外导出可读姿态模型，明确选择该阶段，例如`bash run_stage.sh flash export --init warmup`；最终以quality版本及匹配校准为准。

### 17.2 最终交付

| flash | max |
| --- | --- |
| `work/downloads/flash-latest.zip` | `work/downloads/max-latest.zip` |
| `work/artifacts/flash/resume/last.pt`及last.json | max对应路径 |
| `work/artifacts/flash/calibration/` | max对应路径 |
| 完整测试运行目录 | max完整测试运行目录 |

导出目录`work/artifacts/模型/export/`中的model.safetensors、model.json、target69.json，以及可用的probability.json/radius.json应一起保存。导出保持FP32规范权重及其校准身份，不自动转为INT8或另一个较小模型。

### 17.3 还要保存这些复现资料

保留本次源码ZIP及摘要、资料ZIP及摘要、实际config.json、schemas、work/data/index.sqlite、work/ready_data.json、教师来源记录、所有运行目录和后台launch日志。数据库包含教师坐标与固定拆分，非常重要。

复制SQLite数据库时，应先等教师和训练进程全部退出。不要在写入过程中只下载主sqlite文件却遗漏其WAL内容。可以在任务都退出后执行一次检查点合并：

```bash
cd "$HOME/pose69-training" &&
.venv/bin/python -B - <<'PY'
import json, sqlite3
from contextlib import closing
from pathlib import Path

config = json.loads(Path('config.json').read_text(encoding='utf-8-sig'))
index = (Path(config.get('workspace', 'work')) / 'data/index.sqlite').resolve()
with closing(sqlite3.connect(index.as_uri() + '?mode=rw', uri=True)) as db:
    busy, _, _ = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
    if busy:
        raise SystemExit('索引仍有占用。等相关任务退出后再执行。')
print(f'INDEX READY {index}')
PY
```

历史完整优化器状态很大，尤其max。60GiB活动目录不能同时承诺永久保留所有历史恢复点和未来任意轮次文件；按阶段保存到足够容量的归档存储，本机项目仅保留索引/摘要与所需模型。不要因本机容量不足而删掉唯一的可恢复副本。

### 17.4 下载云端正在训练的 flash 预训练断点

下面以 `~/pose69-training` 的 **flash / pretrain** 为例。`work/artifacts/flash/resume/last.pt` 保存最近一次落盘的学生参数、自监督解码器、优化器和随机状态，`last.json` 记录其 SHA-256、轮次和步数。第一轮验证通过后，`work/artifacts/flash/stages/pretrain/` 下还有 `best.safetensors` 和 `best.json`，应一起保留。`best` 对应最佳验证轮次，`last` 对应最新可恢复进度。

另开一个云端终端，整段复制。命令将匹配的检查点、已有的最佳权重和该次保存使用的源码与配置打包到 `~/pose69-backups/`，可以在训练继续运行时执行。磁盘需能再存一份备份，flash 预训练的完整断点加最佳权重约 0.9 GiB，以实际大小为准。

```bash
cd "$HOME/pose69-training" &&
.venv/bin/python -B - <<'PY'
import hashlib, json, os, re, tempfile, zipfile
from pathlib import Path

config = json.loads(Path('config.json').read_text(encoding='utf-8-sig'))
work = Path(config.get('workspace', 'work'))
artifact = work / 'artifacts/flash'
resume = artifact / 'resume'
receipt_bytes = (resume / 'last.json').read_bytes()
receipt = json.loads(receipt_bytes)
run_id = receipt['run']
if (receipt['model'], receipt['stage']) != ('flash', 'pretrain') or not re.fullmatch(r'\d{4}-\d{2}-\d{2}_flash_pretrain_\d+', run_id):
    raise SystemExit('当前 last.json 不属于正式 flash pretrain。请先核对阶段。')
run = work / 'runs/flash' / run_id
run_prefix = 'work/runs/flash/' + run_id
saved_config = json.loads((run / 'request.json').read_bytes())['config']
saved_config['workspace'] = 'work'
hashes = json.loads((run / 'source_hashes.json').read_bytes())
backup = Path.home() / 'pose69-backups'
backup.mkdir(exist_ok=True)
step = receipt['global_step']
target = backup / f'flash-pretrain-step-{step}.zip'
if target.exists():
    raise SystemExit(f'已存在 {target}。先校验原备份，或等新的保存步数。')

with tempfile.NamedTemporaryFile(dir=backup, suffix='.partial', delete=False) as temporary:
    path = Path(temporary.name)
try:
    with zipfile.ZipFile(path, 'w') as archive:
        def add_checked(source, name, expected):
            digest = hashlib.sha256()
            with source.open('rb') as data, archive.open(zipfile.ZipInfo(name), 'w', force_zip64=True) as out:
                for chunk in iter(lambda: data.read(8 * 1024**2), b''):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f'{source.name} 与收据的 SHA-256 不匹配。等下一条 Recovery checkpoint saved 后重试。')

        prefix = 'work/artifacts/flash/'
        add_checked(resume / 'last.pt', prefix + 'resume/last.pt', receipt['sha256'])
        archive.writestr(prefix + 'resume/last.json', receipt_bytes)
        best_dir = artifact / 'stages/pretrain'
        best_record = best_dir / 'best.json'
        if best_record.is_file():
            best_bytes = best_record.read_bytes()
            best = json.loads(best_bytes)
            if best['global_step'] > step:
                raise ValueError('新增了更晚的最佳权重。等这次检查点保存后重试。')
            add_checked(best_dir / 'best.safetensors', prefix + 'stages/pretrain/best.safetensors', best['weights_sha256'])
            archive.writestr(prefix + 'stages/pretrain/best.json', best_bytes)
        else:
            print('当前没有已写完的 best.json，本次归档保留完整续训断点。')

        archive.writestr('config.json', json.dumps(saved_config, indent=2, ensure_ascii=False) + '\n')
        for name, expected in hashes.items():
            add_checked(run / 'code' / name, 'code/' + name, expected)
        for name in ('request.json', 'run.json', 'source_hashes.json', 'execution.json'):
            archive.writestr(run_prefix + '/' + name, (run / name).read_bytes())
        for source in (*Path('schemas').glob('*.json'), *Path('cloud').glob('*_sources.json'),
                       Path('train.py'), Path('run_stage.sh'), Path('requirements.txt')):
            archive.writestr(source.as_posix(), source.read_bytes())
    os.replace(path, target)
finally:
    path.unlink(missing_ok=True)
print(f'BACKUP READY {target}')
print({key: receipt.get(key) for key in ('epoch', 'offset', 'global_step', 'phase', 'sha256')})
PY
```

看到 `BACKUP READY` 后，在云端文件面板进入 `~/pose69-backups/`，下载刚生成的 `flash-pretrain-step-步数.zip`。解压到单独的备份目录，在该解压目录打开 PowerShell，检查下载的恢复文件。

```powershell
$checkpoint = 'work/artifacts/flash/resume/last.pt'
$meta = Get-Content -Raw 'work/artifacts/flash/resume/last.json' | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256 -ErrorAction Stop).Hash -ne $meta.sha256) {
    throw '断点 SHA-256 不一致，请重新下载这个 ZIP。'
}
$meta | Select-Object stage, epoch, offset, global_step, phase
```

`epoch=1` 表示已完成第0轮并到达第1轮，`offset` 是当前轮已保存的人体数。若 `phase=validation_pending`，续训时先补该轮验证。要保留完整迁移能力，停用旧服务器前还需按第16.3节和第17.3节保留索引及其引用的 GPA 原图。COCO 和 Open Images 的临时缓存可以重建。

## 18. 空间管理

```bash
.venv/bin/python train.py storage
```

60GiB是本程序work的逻辑文件预算，环境、系统和放在其他目录的上传包另计。满额时先回收可重建缓存：

```bash
.venv/bin/python train.py storage --evict image
.venv/bin/python train.py storage --evict teacher
.venv/bin/python train.py storage --evict feature
```

当前任务退出后再做手工回收。图像需要时会重新联网获取；已完成的教师坐标继续保留；质量特征需要时按定位权重重新提取。回收不会删除训练模型、GT、固定索引或last.pt。

max约4.81GB规范权重、约14.4GB量级的定位阶段完整Adam恢复文件，原子写入要容纳新旧文件同时存在。程序预留空间后写入，不能预留时会报错保留上一份好文件，不以删训练权重换空间。

恢复点每档只留1份，5阶段最佳各留1份；同路径的新文件成功替换后旧文件释放。缩小网络实际各连续保存32次，数量保持固定。按完整张量估计，仅检查点部分flash保存峰值约2.40GB、max约48.06GB，另加导出ZIP、数据、另一档模型和缓存。60GiB是程序级工作目录预算，不是整盘强制配额；环境、外部备份、异常遗留等仍需单独检查。

为了省空间手动删cache台账、向cache塞未登记的大文件，会破坏缓存管理。需要重做完整实验时使用新的受管理目录并归档旧实验，不能覆盖唯一旧结果。

## 19. 查看自己的照片预测

完成quality、校准和最终导出后，可运行：

```bash
bash run_stage.sh flash predict --init quality --image /data/example.jpg --bbox 100 50 400 700
```

max对应：

```bash
bash run_stage.sh max predict --init quality --image /data/example.jpg --bbox 100 50 400 700
```

把示例图片路径替换为服务器上自己的图片。bbox依次是原图左上角x、y、人体框宽、高；数值应依据自己的照片填写。当前程序是top-down姿态网络，未包含人体检测器。单人已裁好照片可省略bbox，使用整张图。

本轮输出prediction.json及prediction.png。69点字段包含原图坐标、已学习的误差预测、可用的容差概率和误差圆半径；没有监督或校准支持的字段为空。预测误差是估计值，当前照片的真实误差仍需真值才能知道。

## 20. 常见问题处理

| 提示或现象 | 处理方式 |
| --- | --- |
| 找不到train.py/脚本 | 检查当前目录是否为pose69-training，是否错误套了两层目录；核对使用的是本次v1.2源码包 |
| Python版本不符/缺包 | 按第4节建立Python3.11固定环境并重新执行对应setup_env；后续使用明确的解释器路径 |
| CUDA不可用 | 检查nvidia-smi、驱动与运行时、当前解释器；先让完整模型检查通过再开训练 |
| Hugging Face超时/503 | 重试同一锁定模型，必要时换手册中的入口；保留断点，不改成别的checkpoint |
| 资料摘要不匹配 | 对照两个ZIP的SHA，重新上传受损文件；保持原样本身份 |
| 已有其他索引/教师身份改变 | 保留旧work；按本手册新目录重新准备本次资料和v0.2教师库 |
| 另一进程占用工作目录 | 等当前任务退出；不要同时启动标签、训练、回收或阶段检查 |
| 没有可接受的GT/教师标签 | 检查完整教师库是否完成及对应样本质量；保留错误记录，不静默把失败样本记成训练成功 |
| 阶段已有best | 正式恢复用同一阶段原命令加resume；重新训练应单独归档、建立新的实验，避免覆盖唯一旧模型 |
| 恢复签名不一致 | 核对源码、点表、数据、教师、配置和父权重；使用原版本恢复，或按新实验重新开始 |
| 日志epoch从0开始/best出现在早期 | 依据summary、last及完整检查器判断实际轮数，不据best.epoch单独判断 |
| 空间不足 | 按第18节检查、回收可重建缓存或增加明确容量；训练权重和唯一恢复点先归档 |
| GPA8可信度为空 | 本批缺少对应质量/校准角色真值，不能拿教师分数填充；定位训练和教师仍保留 |

### 20.1 第9.2步出现database table is locked

这是已复现的原读取游标与写入后检查点冲突。只把本机release目录中的`pose69-db-lock-fix.zip`上传到服务器`pose69-training`，与train.py同层，执行：

```bash
unzip -o pose69-db-lock-fix.zip
.venv/bin/python -B fix_teacher_db_lock.py
```

看到`PATCH APPLIED; SELF-TEST PASSED`后，重新执行原第9.2步：

```bash
HF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh
```

补丁只替换样本元数据读取代码，会备份原文件并核对原标签数。当前教师阶段可复用已提交标签和已下载权重，不需要重装环境、重建索引或重新上传大资料。不要删除数据库/WAL文件；补丁不会主动停止进程。另有未完成学生训练时须保留当时源码，避免恢复签名混用。

### 20.2 教师GPU利用率低、供图慢：停止、安装加速补丁、续跑

把`pose69-teacher-speed-fix.zip`上传到当前服务器pose69-training，与train.py同层。另开终端进入同一目录；若当前终端在tail看日志，Ctrl+C只退出查看器。先解压工具，再停止本项目当前教师：

```bash
unzip -o pose69-teacher-speed-fix.zip
.venv/bin/python -B stop_teacher_label.py --dry-run
.venv/bin/python -B stop_teacher_label.py --terminate
```

停止工具根据本项目work/runs/shared请求和进程身份定位教师worker，不匹配其他项目或学生训练。看到`TEACHER STOPPED; WORKSPACE LOCK RELEASED`后安装：

```bash
.venv/bin/python -B apply_teacher_speedup.py
```

看到`SPEED PATCH APPLIED; SELF-TEST PASSED`后重启完整标签任务：

```bash
nohup env HF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh >> launch_teachers_speed.log 2>&1 &
tail -n 40 -f launch_teachers_speed.log
```

已提交的1500条或更多标签保留并跳过，旧版最后不足100条未提交计算可能重新处理。新加速版普通终止时会尽量提交已完成标签。停止工具若提示仍在退出，等退出后再安装；它不会改用宽泛的pkill去结束所有Python任务。安装器有工作锁与源码匹配检查，备份到_patch_backups；不重装环境、不改配置/点表/权重/原标签。

加速内容为并行预取、HTTP连接复用、128MiB解码RAM缓存、较快的无损PNG压缩、避免重复解码、缓存SQLite持久连接、分批标签查询及计入台账的写入预留。完整目录扫描不再逐图执行，CPU线程约束恢复为旧基准设置，原模型单人体计算、像素、分辨率、全部样本与点位不变。图片/全局存储限额继续有效，训练checkpoint策略不变。

本地模拟供图测试约6.42秒降至0.82秒，不代表云端GPU倍速保证；已有真实DWPose CPU4人体/133点坐标与响应对照差均0。638MiB可能是DWPose小模型的正常占用，判断是否更快应看新增吞吐和等待时间，不以显存占满为目标。源代码签名会变化，未完成的旧学生阶段须保留当时源码；教师缓存身份不变可续接。

### 20.3 图片获取重试耗尽、任务显示Run failed

这表示该次教师子进程已经退出，通常不需再停止。保留`work`、索引、全部已有标签、旧运行记录及环境；不要重新建索引或重下模型。旧版通用报错没有保留HTTP状态，不能仅凭该行断言是超时、404或限流。

对已安装20.2加速补丁的程序，只上传`release/pose69-teacher-network-fix.zip`到服务器`train.py`同层，进入该目录执行：

```bash
unzip -o pose69-teacher-network-fix.zip
.venv/bin/python -B apply_teacher_network_fix.py
```

看到`NETWORK PATCH APPLIED; SELF-TEST PASSED`或`NETWORK PATCH ALREADY APPLIED; SELF-TEST PASSED`后，再启动：

```bash
nohup env HF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh >> launch_teachers_network_retry.log 2>&1 &
tail -n 40 -f launch_teachers_network_retry.log
```

安装器打印`Preserved label counts`核对原保存量，备份原源码，自检失败自动回滚。它不会更改原数据库、配置、环境或权重；实际运行新增待补记录小表，不改变样本或教师缓存身份。若你已手动重新启动旧任务，应先使用20.2的`stop_teacher_label.py --terminate`并等锁释放，不能运行中安装。

新程序把失败图片记入待补队列，继续处理其余图片，正常遍历后最多再补试两轮；成功则补齐。新日志保留`sample_id`、`http_status`、`error_kind`和源地址摘要。持续20个不同源地址失败时提前退出，避免整体网络故障耗尽时间。下载重试策略区分超时、429/5xx与404等，原图像处理、精度和完整样本要求保持。

若最终仍无法补齐，会保留`summary.json`的`incomplete_source_images`、`pending_sources.jsonl`及`source_failure_events.jsonl`，并返回失败；不会将当前教师标记完整或删除失败样本。再次执行相同启动命令只计算缺少的标签。持续404/403需根据待补文件核对来源或补齐同一原始图片，补丁不能保证永久失效资源恢复。细节见随包`TEACHER_NETWORK_PATCH_README.md`。

已保存约43000条时续跑会先快速扫描并累计`cached_labels`；这里表示已保存的人体记录，并不是已全部下载的图片数。`completed`仅累计有标签记录，`pending_source_images`表示待补记录，`visited`另含失败与补试次数。并发线程下载耗时可重叠，不能把`download_s`与墙钟时间直接相加。

### 20.4 Prepared image exceeds cache item limit

这是原程序把“PNG缓存放不下”当成“图片无法用于推理”的错误边界处理。合法JPEG转为无损PNG后可能大于32MiB；与源文件下载是否成功是两件事。不要删除图片/标签、重建索引，或靠调低图片分辨率绕过。

只上传`release/pose69-large-image-fix.zip`到当前服务器train.py同层，进入该目录执行：

```bash
unzip -o pose69-large-image-fix.zip
.venv/bin/python -B apply_large_image_fix.py
```

看到`LARGE IMAGE PATCH APPLIED; SELF-TEST PASSED`或重复安装的`LARGE IMAGE PATCH ALREADY APPLIED; SELF-TEST PASSED`后，核对输出的`Preserved label counts`。它给出实际已保存条数；本次报错日志进度点为60100，其后可能有额外已提交记录。环境、权重、配置及数据库在安装时保持原样，原源码先备份，自检失败回滚。若已自行重启旧任务，先按20.2停止工具说明等工作锁释放。

先用同一供图代码验证当前教师下一条缺标签的真实图片，不加载模型：

```bash
.venv/bin/python -B check_next_teacher_image.py --teacher dwpose-l-384
```

看到`NEXT IMAGE CHECK PASSED`后续跑：

```bash
nohup env HF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh >> launch_teachers_large_image_retry.log 2>&1 &
tail -n 40 -f launch_teachers_large_image_retry.log
```

新进度的`oversized_cache_bypasses`统计绕过磁盘缓存的次数，相关样本仍完整推理和写标签。快速和标准PNG编码均超过上限时，编码器停止继续积累缓存字节，退还该条预留空间，直接使用完整RGB；教师RAM复用仍受128MiB预算限制。学生训练/评测同类路径同步修复。全局存储预算、源文件读取上限、图像方向/解码与源摘要检查保持。被绕过的图片若未留在RAM，下次可能重新下载，不把它计为永久磁盘缓存。

本机实际4096×3072 JPEG复现了旧报错：源9509584字节，PNG37740279字节；新教师/学生都保留完整尺寸和相同RGB摘要，不产生超限PNG或partial。服务器实际下一条由预检核对，结果另存`work/runs/shared/日期_shared_image_check_编号/summary.json`；预取队列中更后面的图片仍由同一修复处理。预检失败则先依据输出处理，不继续长任务。源码签名变化时，不将已有学生的旧阶段强行跨版本resume。

### 20.5 学生训练取图慢与断点续训

学生供图加速覆盖预训练、真值锚定、蒸馏、精调、质量特征、校准、测试和预测。读取顺序、输入像素、训练轮数和训练参数沿用原方案。蒸馏读取教师标签时每个线程使用一个只读连接。运行日志中的 `recent_people_per_second` 是两次打印之间的吞吐，`input_since_log` 列出等图、下载、缓存和检查空间的计数；一次等图超过15秒会显示样本编号。已完整缓存的质量特征批次可直接复用。

将 `pose69-student-speed-fix.zip` 上传到原训练目录。先查看最近真正保存的更新步数和 `source_supported`。该值为 `false` 时，先核对原程序版本。`last_logged_step` 可能大于 `saved_step`，大出的部分尚未写入恢复点。

```bash
cd ~/pose69-training &&
.venv/bin/python -B pose69-student-speed-fix.zip --checkpoint
```

当前任务退出且工作区空闲后，用已有解释器安装。若在原终端前台运行，使用原终端的 `Ctrl+C` 等待进程退出。安装备份源码并保留已有数据和恢复点。新版本会核对恢复点和原运行源码快照，配置有训练参数差异时会明确拒绝续训。

```bash
.venv/bin/python -B pose69-student-speed-fix.zip &&
bash run_stage.sh flash pretrain --epochs 50 --resume &&
.venv/bin/python -B cloud/full_training_check.py stage --model flash --stage pretrain
```

如果当前阶段已完成，按原手册开始下一阶段。其它阶段需要续训时，使用第16节中的原始命令和 `--resume`。首次使用新版本会报告 `Student input ready`，从旧版恢复时会报告 `Verified input-only upgrade at saved optimizer step`。

安装沿用当前图像缓存上限。如果工作盘有空间，可在工作区空闲时使用下面的命令把图像缓存上限设为24 GiB。总工作区预算和最小可用空间仍由现有配置约束。更大的缓存可在多轮训练中保留更多已读取图片。

```bash
.venv/bin/python -B pose69-student-speed-fix.zip --cache-gib 24
```

### 20.6 训练跑完一轮后停在验证

`samples_in_epoch=331506` 表示完整自监督训练部分已遍历一轮。接下来还要处理 13,937 条 `val` 记录，验证通过才进入下轮。新版先保存该轮训练的优化器状态，再验证。`last.json` 的 `phase=validation_pending` 表示恢复时直接进入该轮验证。训练与验证独立记进度，保留全部验证记录。

新版给每张远端验证图片设置默认120秒总时限。Open Images 请求失败时会尝试同一官方对象的另一入口。普通轮末验证缓存单独限额为2 GiB，仍纳入 `workspace_limit_gib` 和真实磁盘空闲检查。输入不可恢复时退出并标出样本，保留轮末断点。恢复时重做该轮验证，使用本机缓存；没有保存的训练计算按实际断点范围重跑。

已安装学生加速补丁的旧云端工程，上传 `pose69-epoch-validation-fix.zip` 到原 `train.py` 同层。运行还在继续时，可以先查看当前磁盘断点。

```bash
cd "$HOME/pose69-training" &&
.venv/bin/python -B pose69-epoch-validation-fix.zip --checkpoint
```

`saved_step` 为实际已保存的步数。旧版在轮末验证前可能还没有保存第5180步，若验证仍在推进，可以先等保存成功再切换。`saved_epochs=1` 表示第一轮已验证并落盘。若实际只保存到5000步，只重算5000之后的训练，在轮末再次做完整验证。无法从日志重建未落盘的优化器状态。

当前运行退出且工作区空闲后安装、准备已核验的两张验证图并恢复。选项 `--seed-validation` 校验当前样本ID和图像身份后，把逐像素核对的去可选元数据文件写入 `work/verified_validation/`。这些文件可复用而无需重新取同一张原图。其余验证样本继续按全量配置读取。

```bash
.venv/bin/python -B pose69-epoch-validation-fix.zip &&
.venv/bin/python -B pose69-epoch-validation-fix.zip --seed-validation &&
bash run_stage.sh flash pretrain --epochs 50 --resume &&
.venv/bin/python -B cloud/full_training_check.py stage --model flash --stage pretrain
```

查看器会显示 `Validation started` 和 `Validation progress`，其中 `samples` 只计当前轮已完成验证的记录。训练阶段的学习计划、点表及每轮完整验证条件保持原配置。其他云端阶段用第16节的原命令加 `--resume`；本机使用第22.3节的 `run_local.ps1 resume pretrain` 或对应阶段。

### 20.7 将每轮验证缩小到64条人体记录

可选 `quick-val-64-v1` 保留每轮固定小样本验证，最多64条人体记录。自监督使用 `val`，定位阶段从 `val` 的有真值记录取样，质量阶段从 `quality_val` 取样。按当前索引固定顺序选择，训练样本、轮数和优化器沿原配置。校准与最终测试继续按第11节或第13节运行全量。快验分数只用于同一小样本验证口径下的选权重；原全量验证最佳权重在首次迁移续训时另存到 `work/artifacts/<模型>/validation_baselines/`。

将 `pose69-quick-val-fix.zip` 上传到原 `train.py` 同层。旧任务仍在运行时，可先查看最近落盘的实际进度。

```bash
cd "$HOME/pose69-training" &&
.venv/bin/python -B pose69-quick-val-fix.zip --checkpoint
```

在原任务退出、工作区空闲后安装。此处以正在运行的 flash 自监督为例。安装备份原配置和源码，迁移只接受已知旧源码及原训练设置匹配的断点。如果已落盘 `validation_pending`，恢复时会直接验证64条，再进入下一轮。新启动的实验以第10.1节的起始命令运行。其他阶段用原阶段命令加 `--resume`。

```bash
.venv/bin/python -B pose69-quick-val-fix.zip &&
bash run_stage.sh flash pretrain --epochs 50 --resume
```

`Validation started` 中会显示 `expected_people: 64` 和 `validation_profile: quick-val-64-v1`。前文的全量轮末验证数量适用于未启用快验的配置。本机需要启用时，同样将 ZIP 放到 `本地训练` 的 `train.py` 同层，在 WSL 中用已有的 `"../本地教师标注/.venv/bin/python" -B pose69-quick-val-fix.zip` 安装，再用本机正常的续训入口。

## 21. 本轮结果能证明什么

最终测试输出report.md、summary.json、per_part.csv、per_point.csv、quality_per_point.csv、逐人体预测及叠加图。位置指标与旧实验核心定义对齐：PCK按原始人体框对角线5%/10%，另有原图像素EPE、NME和P95；仅参考掩码决定计分，不用低置信度过滤失败点。

部位表覆盖身体17、足6、面部38、GPA8、公共23点和肩/肘/腕/髋/膝/踝/左右足。没有该部位测试真值时应显示未评测。当前69点训练器未把不完整手脸点集伪装成COCO-WholeBody全身AP；旧AP报告仍独立保留。

可靠性指标包括误差预测MAE、容差事件Brier分数、误差圆覆盖率及平均半径。95%是逐点目标，依赖校准参考与未来输入的适用条件，不等于每张照片或69点同时覆盖保证。更换定位权重、裁剪解码或容差后需要重新质量训练/校准。

完成本手册全部命令，表示这套固定数据与完整网络的训练流程完成；是否达到目标精度、是否优于教师、体态量测量是否有效，都需要根据实际结果判断，不能按轮数或参数量直接宣布成功。

后续要补齐69点全部可靠性实验，需要：

1. 在GPA训练来源中准备有核查依据的人物/序列分组，保留GPA8语义与真实投影参考。
2. 单独固定GPA的quality_train、quality_val、calibration_prob、calibration_set与测试角色，防止连续帧/多视角同源内容跨角色泄漏。
3. 与现有61点参考合并为新的、有版本的数据协议；按新协议生成清单和相应检查规则。
4. 用冻结定位器产生实际GPA8残差，再完成质量分支训练、两种校准及独立测试；每点参考数和覆盖率分别留档。

本批尚未提供这份分组资料，不把随机拆连续帧或重复利用旧1000测试集写成已经完成的步骤。跨COCO/Open Images近重复审计也需在正式效果声明前完成。

程序已做本地结构、缩小网络流程及数据准备检查；尚未由助手在4090D完成完整学生训练。本手册保留该实际验收边界，不把代码测试当作模型精度结论。

## 22. 本机并行训练

| 在哪里训练 | 入口 | 支持的完整流程 | 训练输出 |
| --- | --- | --- | --- |
| 云端服务器 | 原 `~/pose69-training` 和第10–13节 | flash、max | 服务器的 `work/` |
| 本机 Windows / WSL | 本机项目根目录 `本地训练` | flash 同规格全流程，max 使用云端入口 | `本地训练/work/` |

两台设备可以同时运行各自的任务。`本地训练` 装有同版学生源码和一份独立标签快照，五位教师各 331,506 条。程序复用 `本地教师标注/.venv` 和索引指向的原图片。新目录实际复制约 1.82 GB 标签数据库，图像缓存独立，默认上限 2 GiB，系统可用空间保留 2 GiB。同一台本机的教师标注和学生 GPU 训练共用显卡锁，按次序启动。

RTX 5060 上已用全尺寸 384×288、59,925,491 参数的 flash 实测定位微批次 8、累积 8，预训练、关键点监督和质量分支各完成两次合成优化器更新。定位检查的 PyTorch 峰值分配约 2.83 GiB。该结果验证这组批次可运行，正式数据吞吐看实际训练日志。

### 22.1 Windows 下准备并启动首轮

打开 PowerShell，整组执行以下命令。看到三个数据检查返回 `passed`，再看到 `LOCAL FLASH GPU CHECK PASSED`，就可以运行第22.2节的 `pretrain`。

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain ready
if ($LASTEXITCODE -eq 0) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain check
}
```

快照已随本机目录准备好。若将来新建实例且显示资料尚未准备，可执行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain prepare`。该命令对现有正常快照只做检查。

### 22.2 本机各阶段命令

在当前 PowerShell 中按顺序**一次执行一行**。每行返回成功并保留对应阶段文件后，再执行下一行。若打开新的终端，先重新设置 `$localTrain`。

| 阶段 | PowerShell 启动命令 | 本步使用的数据集与记录 |
| --- | --- | --- |
| 自监督预训练，50轮 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain pretrain` | `train` 331,506 条 / 120,814 图（COCO + Open Images + GPA）；`val`（快验 64 条 / 61 图，全量 13,937 条 / 4,320 图） |
| 真值锚定，5轮 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain warmup` | `train` 有 GT 158,701 条 / 78,656 图（仅 COCO + GPA）；`val` 有 GT（仅 COCO，快验 64 条 / 62 图，全量 6,202 条 / 2,334 图） |
| 五教师蒸馏，30轮 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain distill` | `train` 331,506 条 / 120,814 图（COCO + Open Images + GPA）＋五教师伪标签；`val` 有 GT（仅 COCO） |
| 定位精调，20轮 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain finetune` | `train` 有 GT 158,701 条 / 78,656 图（仅 COCO + GPA，不用教师）；`val` 有 GT（仅 COCO） |
| 质量训练，30轮 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain quality` | 仅 COCO `quality_train` 有 GT 5,974 条 / 2,193 图；`quality_val` 有 GT（快验 64 条 / 62 图，全量 1,465 条 / 559 图） |
| 两种校准 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain calibrate` | 仅 COCO `calibration_prob` 2,229 条 / 833 图与 `calibration_set` 2,242 条 / 882 图 |
| 独立测试 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain evaluate` | 仅 COCO `test` 3,000 条 / 1,142 图 |
| 导出 | `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain export` | 打包 `quality` 最佳权重、69 点表与校准文件（不读图片） |

本机同样读取第1节规定的完整样本和验证条件。启动器检查前一阶段的完成标记，阶段成功退出后自动运行对应验收。

本机 flash 的四个图像训练阶段支持在命令末尾添加 `-BatchSize`。使用默认命令首次启动时为 8。可选档位、显存实测和续训命令见[第22.6节](#226-本机-flash-批次与显存)。

### 22.3 实时日志和磁盘

**另开一个 PowerShell 窗口**查看预训练实际运行目录和逐步记录。进入其它阶段后，把 `pretrain` 改成阶段名，或省略它跟随 flash。

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain logs pretrain
```

只看一眼状态可用 `progress pretrain`，或给 `logs pretrain` 加 `-Once`。暂停和恢复按第22.5节操作。

本机记录在 `本地训练/work/runs/flash`，滚动恢复点在 `本地训练/work/artifacts/flash/resume/last.pt` 和 `last.json`，导出文件在 `本地训练/work/downloads/flash-latest.zip`。用 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain storage` 查看盘空间。导出后测自己的图片时，可执行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain predict -Image '实际图片路径'`。

两端分别保存优化器状态。在云端中断按第16.1节操作，在本机中断按第22.5节操作。跨设备迁移同一次运行时，按第16.3节核对数据与源码指纹。

### 22.4 直接在 WSL Bash 下操作

也可以在已有 WSL 终端使用同一入口。

```bash
cd '/mnt/d/Personal Documents/2026个人项目/本地训练' &&
bash run_local.sh ready &&
bash run_local.sh check
```

启动相应阶段用 `bash run_local.sh pretrain`、`bash run_local.sh warmup`、`bash run_local.sh distill`、`bash run_local.sh finetune` 或 `bash run_local.sh quality`。后续用 `bash run_local.sh calibrate`、`bash run_local.sh evaluate`、`bash run_local.sh export`。新开终端查看用 `bash run_local.sh logs pretrain`。同阶段恢复用 `bash run_local.sh resume pretrain` 或对应的阶段名。

### 22.5 安全暂停本机训练并恢复

1. 另开日志窗口，等到新的 `Recovery checkpoint saved`，记下它的 `step`。建议在这条保存日志刚出现时暂停，尽量少重算。日志里的 `Training` 可能已经走到更高的 `global_step`，可续训的位置以已写完的检查点为准。现有程序在首次更新、每200步和轮末存盘，按 `Ctrl+C` 会中断训练，之后从上一个完整保存点恢复。
2. 回到**启动训练的那个 PowerShell 或 WSL 窗口**，按一次 `Ctrl+C` 并等它返回提示符。日志窗口可继续观察；在日志窗口按键只会退出日志查看器。如果停止时显示 `KeyboardInterrupt` 或 `Run failed`，继续用下方的进度检查确认保存点和锁状态。
3. 在 PowerShell 运行下面的检查。`lock.busy: false` 表示工作区已释放，`state: resume_candidate` 和 `recovery.optimizer_updates` 显示可尝试恢复的位置。`workspace_busy` 表示工作区仍被占用，稍后再查。

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain progress pretrain
```

工作区空闲后，可以在同一个 PowerShell 窗口校验完整断点。工作区状态检查依据文件对和大小，下面还会读取文件计算 SHA-256。

```powershell
$resumeDir = Join-Path (Split-Path -Parent $localTrain) 'work/artifacts/flash/resume'
$meta = Get-Content -Raw -LiteralPath (Join-Path $resumeDir 'last.json') -ErrorAction Stop | ConvertFrom-Json
$checkpoint = Join-Path $resumeDir 'last.pt'
if ((Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256 -ErrorAction Stop).Hash -ne $meta.sha256) {
    throw '恢复文件与收据不匹配，请保留原文件并检查停机时的日志。'
}
$meta | Select-Object stage, epoch, offset, global_step, phase
```

停稳且校验通过后即可关闭窗口。需要保留一份恢复副本时，把 `last.pt` 和 `last.json` 一起复制到独立目录。两次保存之间已经完成的更新会在续训时重算。如果保存点处于 `validation_pending`，程序会先完成该轮验证。续训还会核对源码、数据和训练签名。

如果启动窗口已断开而任务仍运行，在 WSL 中用 `bash run_local.sh progress pretrain` 查 `lock.owner.pid`，用 `ps -p PID -o args=` 确认该 PID 是本机 `本地训练/work/runs/flash/` 下本阶段的 `_worker`，再对确认的 PID 执行一次 `kill -INT PID` 并检查工作锁。命令中的 `PID` 换为实际数字。

下次打开 PowerShell，整段运行以下命令。已有断点的预训练从原位置继续，默认沿用该断点保存时的微批次。需要换一档时按第22.6节显式指定。

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain resume pretrain
```

已有 WSL Bash 窗口也可使用同一配置和目录。

```bash
cd '/mnt/d/Personal Documents/2026个人项目/本地训练' &&
bash run_local.sh resume pretrain
```

暂停其他学生阶段时，把 `pretrain` 换成当时的 `warmup`、`distill`、`finetune` 或 `quality`。如果进度显示 `ready_for_stage_check`，先按第14节验收当前阶段，通过后再执行下一阶段。

### 22.6 本机 flash 批次与显存

`-BatchSize` 指每次送入 GPU 的**人体裁剪数**。适用于 `pretrain`、`warmup`、`distill`、`finetune`，可选 1、2、4、8、16、32、64。启动器自动设定梯度累积 `64 ÷ BatchSize`，因此每次完整优化器更新仍处理 64 个人体。质量训练继续使用自己的 128 条特征批次。

工作区空闲后，本机 RTX 5060 Laptop GPU 的当前预训练推荐从微批 32 开始。打开 Windows PowerShell，运行这条续训命令。

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain resume pretrain -BatchSize 32
```

WSL Bash 下使用对应的 `--batch-size` 参数。

```bash
cd '/mnt/d/Personal Documents/2026个人项目/本地训练' &&
bash run_local.sh resume pretrain --batch-size 32
```

新阶段同样可以选档。例如完成预训练后，按手册顺序启动真值锚定，可用 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain warmup -BatchSize 16`。之后续训时省略此参数会沿用已保存的微批次，也可以显式换档。切换时校验原训练签名，只允许在同一模型、数据和训练设置下改变微批与累积的组合。优化器状态和已处理位置从断点恢复，学习率日程从保存的步数延续。不同微批的随机掩码、损失归一化和运算顺序可能产生数值差异。`Model ready` 会打印 `batch_size`、`grad_accum`、`effective_batch`，换档续训会另记原档、新档和恢复步数。

下表是在本机约 8 GiB 专用显存上，用完整 flash 384×288、BF16、AdamW 实测的合成 GPU 训练。显存是 PyTorch 预留峰值，耗时取预热一次之后两次优化器更新的中位数，单位分别为 GiB 和秒。定位列用于估计 warmup、distill、finetune。合成测试不计读图和写检查点时间。

| 微批次 | 梯度累积 | 预训练预留显存 | 预训练秒/更新 | 定位预留显存 | 定位秒/更新 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 16 | 1.28 | 0.446 | 2.06 | 0.996 |
| 8 | 8 | 1.56 | 0.294 | 3.03 | 0.905 |
| 16 | 4 | 2.05 | 0.258 | 4.87 | 0.884 |
| 32 | 2 | 3.09 | 0.227 | 8.61 | 11.360 |
| 64 | 1 | 4.90 | 0.231 | 15.68 | 45.650 |

定位的 32 和 64 两档实测峰值都超过本机专用显存，更新明显变慢。预训练从 32 加到 64 时显存继续增加，这次测得的计算时间相近。下面是为同规格 flash 留有余量的起步档位，其他设备需实测确认。

| 专用显存容量 | 自监督 pretrain 微批 | 定位阶段微批 |
| --- | ---: | ---: |
| 4 GiB | 16 | 4 |
| 6 GiB | 32 | 8 |
| 8 GiB | **32** | **16** |
| 12–16 GiB | 32，可对照 64 | 32 |
| 24 GiB 及以上 | 32，可对照 64 | 32，可测试 64 |

其他程序的显存占用会影响可用档位。开训前可以在现有训练暂停时，用下面的命令测该阶段，定位阶段将 `pretrain` 改成对应阶段名。

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain check pretrain -BatchSize 32
```

正式续训后，用同一轮内多条 `recent_people_per_second` 比较吞吐。如果 `input_since_log.input_wait_s` 占日志间隔的大部分，GPU 仍在等供图，增大微批对整轮速度的提升会受限。

### 22.7 本机盘内直读图库

本机 `本地训练/local_images/` 已将全流程（预训练、真值锚定、五教师蒸馏、定位精调、质量训练、两种校准及独立测试，覆盖全量验证与 64 条快验）所需全部公开原图下载到本地并校验完成：

| 来源数据集 | 盘内位置 | 不重复原图数 | 占用空间 | 说明 |
| --- | --- | ---: | ---: | --- |
| COCO-WholeBody `train2017`（全 7 角色） | `本地训练/local_images/coco2017/` | 56,599 | 8.58 GiB | `train`/`val`/`quality_*`/`calibration_*`/`test` 全覆盖 |
| Open Images V7 `train`（`train` + `val`） | `本地训练/local_images/openimages/` | 44,144 | 13.26 GiB | `train` 42,158 张 + `val` 1,986 张；其余角色 `gt=0` 不读取 |
| GPA `train` 裁剪图 | `69点模型训练/训练程序/work/datasets/gpa_train/` | 30,000 | 原本地目录 | 已核验 0 缺失 |
| 全部标注与五教师标签 | `本地训练/work/data/index.sqlite` | 379,813 人体记录 | 1.74 GiB | 含全部人框、179,813 条 GT 与 5×331,506 条教师坐标 |

- **汇总**：公开原图合计 **100,743 张**（**21.83 GiB**，0 失败），其中 **90,877 张**已逐字节核对匹配既有 `teacher_image_sources`/`origins` SHA-256 绑定，全部原图均通过 RGB 解码及尺寸核验，完成清单位于 `本地训练/local_images/manifest.json`。加上本地 30,000 张 GPA 图，全流程所需 **130,743 张**不重复原图与全部标注均已位于本地盘内。
- **读取方式与命令不变**：`local_images/` 位于 `work/` 目录之外，不占用 12 GiB 工作区预算。检测到 `local_images/manifest.json` 标记完整时，`本地训练` 自动启用纯本地盘内直读模式（保留 256 MiB 内存 LRU 复用与逐图 SHA-256 校验，不再发起任何网页请求，也不再向 `work/cache/student_images` 写滚动缓存；若缺图直接报错而非回退联网）。
- **续训与原命令完全不变**：原有 `run_local.ps1` / `run_local.sh` 启动、续训、验收与日志命令格式均未改变；通过 `本地训练/cloud/local_disk_sources.json` 登记本次纯输入层源码升级，现有断点（例如 `pretrain` 第 33,000 步）继续使用第 22.5 节和第 22.6 节原命令续训即可。旧的约 0.41 GiB 远端滚动缓存已通过 `storage --evict image` 回收。
