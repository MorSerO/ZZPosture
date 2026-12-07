# 正姿69点模型完整训练操作手册

日期：2026-11-14。适用程序：v1.2及教师供图、图片容错补丁；教师方案：v0.2。目标设备：单卡4090D。所有终端命令均在云服务器执行。

数据库读取补丁：teacher-db-lock-001。旧包第9.2步若出现database table is locked，按第20.1节单文件补丁处理，保留现有环境、模型与标签。

教师供图加速补丁：teacher-io-speed-001，见第20.2节。模型仍逐个、单人体推理，CPU/网络提前供图。

图片获取容错补丁：teacher-network-001，见第20.3节。当前完整源码包已包含上述三项修复，新安装无需再套用旧版补丁；小补丁只用于升级相应旧版。

大图缓存补丁：large-image-cache-001，见第20.4节。当前完整源码包也已包含此修复；教师及学生遇到PNG超出单条缓存上限时，保留完整RGB供模型使用，绕过该条磁盘缓存。

教师协作补丁：teacher-cooperation-001。本机独立目录、9教师对照表、单教师选择、逐条保存、暂停/恢复、双向导出和严格合并，统一见同目录《本地与云端教师标注协作指南.md》。本地5B禁用但可导入其云端标签；全部教师合并完整后再冻结标签库进入本手册的学生训练。

本手册是训练操作的统一入口，覆盖资料上传、环境、全部教师、flash与max完整阶段、校准、测试、续训及归档。按顺序执行，不再穿插预览、缩小网络或缩短轮数的训练路线。教师权重只在云端下载。

## 目录

1. [完整训练的范围与验收标准](#1-完整训练的范围与验收标准)
2. [上传文件](#2-上传文件)
3. [解压到正确位置](#3-解压到正确位置)
4. [建立Python环境](#4-建立python环境)
5. [启用完整训练配置](#5-启用完整训练配置)
6. [校验资料并建立索引](#6-校验资料并建立索引)
7. [检查GPU和完整模型](#7-检查gpu和完整模型)
8. [教师分工与GPA8点](#8-教师分工与gpa8点)
9. [安装教师环境并生成完整标签库](#9-安装教师环境并生成完整标签库)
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

| 阶段 | 轮数 | 每轮使用的记录 | 每轮验证 |
| --- | ---: | ---: | --- |
| 自监督pretrain | 50 | 全部331,506条train | 全部13,937条val图像记录 |
| 真值锚定warmup | 5 | 全部158,701条有GT的train | 全部6,202条有GT的val |
| 蒸馏distill | 30 | 全部331,506条train，GT＋教师 | 全部6,202条有GT的val |
| 定位精调finetune | 20 | 全部158,701条有GT的train | 全部6,202条有GT的val |
| 质量训练quality | 30 | 全部5,974条有GT的quality_train | 全部1,465条有GT的quality_val |
| 概率校准 | 完整一遍 | 2,229条有GT的calibration_prob | 不更新定位器 |
| 误差半径校准 | 完整一遍 | 2,242条有GT的calibration_set | 不更新定位器 |
| 最终测试 | 完整一遍 | 3,000条有GT的test | 不参与训练或选权重 |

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

## 5. 启用完整训练配置

在任何教师标注或学生训练开始前执行一次：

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

| 角色 | 全部人体记录 | 有部分关节GT的记录 |
| --- | ---: | ---: |
| train | 331,506 | 158,701 |
| val | 13,937 | 6,202 |
| quality_train | 14,040 | 5,974 |
| quality_val | 3,562 | 1,465 |
| calibration_prob | 4,976 | 2,229 |
| calibration_set | 4,946 | 2,242 |
| test | 6,846 | 3,000 |
| 合计 | 379,813 | 179,813 |

train中有GT的158,701条=128,701条COCO＋30,000条GPA；另外172,805条为Open Images无关节点真值人框。无GT记录用于自监督/蒸馏，不参加GT误差拟合或准确率统计。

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

## 8. 教师分工与GPA8点

### 8.1 当前参与9个教师，主教师8个

| 教师ID | 主要职责 |
| --- | --- |
| `vitpose-plus-h-133` | 身体C0/C1/C3/C5/C6/C8/C9/C14主教师及相应复核 |
| `vitpose-plus-l-133` | 身体C4/C7/C11/C12/C15主教师及相应复核 |
| `rtmw-l-256` | 身体C2主教师及相应复核 |
| `sapiens2-5b` | 身体C10/C13/C16及足6点主教师 |
| `dwpose-l-384` | 面部38点主教师 |
| `rtmw-l-384` | 公共点复核教师 |
| `metrabs-xl-384` | GPA G0–G5主教师，G6复核 |
| `metrabs-l-384` | GPA G6主教师及其他GPA点复核 |
| `metrabs-s-384` | GPA G7主教师 |

完整69行分配在程序`schemas/teacher_plan.json`。教师原始输出会映射到同一原图坐标，教师输入分辨率无需与学生一致。Sapiens2原生点表有单独映射，程序不把前23个原生槽位直接当公共23点。

### 8.2 GPA8没有删除

| 点 | 含义 | 主教师 | 当前复核教师 |
| --- | --- | --- | --- |
| G0 | 骨盆中心 | XL384 | L384 |
| G1 | 躯干节点0 | XL384 | L384 |
| G2 | 躯干节点1 | XL384 | L384 |
| G3 | 躯干节点2 | XL384 | L384 |
| G4 | 躯干节点3 | XL384 | L384 |
| G5 | 颈部节点 | XL384 | L384 |
| G6 | 头部节点 | L384 | XL384 |
| G7 | 头顶节点 | S384 | L384 |

按你希望使用更大复核模型的要求，G1复核从S256改为L384，G6复核从S384改为XL384；旧分配已留档。S256退出本次活动教师表，原模型和旧实验仍保留。

旧1000图G1的S256/L384 PCK分别98.4%/98.3%，但平均误差分别约4.49/4.36像素；此前按PCK排序挑第二名，不能据这1个样本的差距认定S更适合复核。G7主教师保留S384：该点旧PCK为97.4%，L384为96.9%。主教师仍遵循实测逐点选择，较大复核组合的收益需要后续验证。

### 8.3 真值、伪标签和复核的作用

有GT的点优先使用GT；缺少GT时才按点位选主教师。复核教师用于检查坐标分歧，超过原始框对角线5%的相应伪标签被屏蔽。当前实现不把两模型坐标自动平均成新真值，也不把教师响应当正确概率。

MeTRAbs标签接口要求真实相机内参。本批GPA训练图有真实内参且有GPA8真值；普通COCO/Open Images没有该内参时，GPA8伪标签保持缺失。完整运行这9个教师不会强行给每张无标签图凑齐69个可信点。

## 9. 安装教师环境并生成完整标签库

### 9.1 安装三个教师运行环境

```bash
bash setup_env.sh onnx
bash setup_env.sh sapiens
bash setup_env.sh metrabs
```

ONNX教师使用`.envs/onnx`；MeTRAbs使用`.envs/metrabs`；Sapiens2使用`.venv`。它们在分开的进程执行。下载工具自动登记正确的解释器和权重路径。

### 9.2 完整处理9个教师

为控制缓存峰值，按“取得一个教师→完成该教师标签→下一个教师”执行。不要先把9份权重全部下载后，假定它们会同时常驻受限缓存。

前台运行：

```bash
HF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh
```

如果你想断开终端后继续，使用下面这条**替代**上面的前台命令，不要同时运行两份：

```bash
nohup env HF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh > launch_teachers_full.log 2>&1 &
```

该脚本包含当前9个教师，无样本上限，不使用少图预检作为正式标签。它会校验已完成教师的标签身份，重跑时跳过已完整完成的教师；当前教师意外中断后，会接着补尚缺记录。

如果官方Hugging Face入口可达，可把入口设为`https://huggingface.co`。所有入口都保持锁定模型版本和SHA；备用入口也取决于服务器网络，不保证始终在线。

Sapiens2只下载一份约20.48GB权重，两份配置从程序包核验复用。ViTPose++-H取得主图及393个外部分片，恢复本项目验证过的文件布局。云端权重在`work/cache/teachers/模型ID/`，路径登记在`work/teacher_locations.json`。

### 9.3 查看进度并确认完成

```bash
tail -n 40 -f launch_teachers_full.log
```

只看教师推理日志，也可以：

```bash
.venv/bin/python train.py logs --model shared --follow
```

第一种日志还能看到下载阶段。退出查看器用Ctrl+C，不会结束后台任务。

加速版会打印`Teacher input pipeline ready`，默认4个供图线程和8条预取队列，`model_batch=1`、`models_parallel=1`。每100条进度新增`new_people_per_second`、`image_wait_ms`、`pose_pipeline_ms`、`space_scans`与缓存命中计数；统计文件是当前运行目录的performance.json。前两个耗时是主线程累计平均/新增人体，模型pipeline包括裁剪和解码；并行下载/解码的工作时间可能重叠，不能直接当墙钟百分比。

全部教师任务退出后执行：

```bash
.venv/bin/python cloud/full_training_check.py teachers
```

应输出`"state": "passed"`，每个教师覆盖331,506条训练记录。三个MeTRAbs教师各有30,000条实际坐标记录，其余无内参记录明确留缺；6个公共点教师各有331,506条坐标记录。检查会核对新教师分配、模型文件身份、数据指纹和CUDA标签模式，不要求所有教师权重仍留在缓存。

坐标标签持久保存在`work/data/index.sqlite`，权重缓存回收不会删除它们。完成后冻结教师库，flash和max共享这一版标签。生成标签与学生训练不要同时占用单卡。

### 9.4 单个教师出错后的命令

例如Sapiens2下载中断：

```bash
.venv/bin/python cloud/download_teacher.py --teacher sapiens2-5b --hf-endpoint https://hf-mirror.com
.venv/bin/python train.py label --teacher sapiens2-5b --label-mode reviewed
.venv/bin/python cloud/full_training_check.py teacher --teacher sapiens2-5b
```

其他教师替换ID即可。最后重跑`label_full_teachers.sh`补齐剩余教师，并检查整个库。文件完整时不会为同一教师另取一个版本。

## 10. flash完整训练

先确认第9节整个标签库已通过检查。以下五个阶段按顺序执行；每段完成检查通过后，先按第17节保存该阶段文件，再继续下一段。

### 10.1 自监督：50轮

```bash
bash run_stage.sh flash pretrain --epochs 50
.venv/bin/python cloud/full_training_check.py stage --model flash --stage pretrain
```

读取全部331,506条train，不读取质量拟合/校准/测试图像用于训练。每轮对完整val角色计算MAE验证损失。该阶段保存自监督后的骨干及网络状态，姿态头还没有完成定位监督。

完成后保存`stages/pretrain/best.safetensors`、`best.json`、`resume/last.pt`、`last.json`和本轮运行记录。pretrain不是可直接作为姿态产品使用的导出模型，因此这一步直接下载阶段文件，不执行姿态模型export。

### 10.2 真值锚定：5轮

```bash
bash run_stage.sh flash warmup --epochs 5 --init pretrain
.venv/bin/python cloud/full_training_check.py stage --model flash --stage warmup
```

完整使用158,701条有GT训练记录，按各图已有点位掩码监督。COCO监督61类点，GPA监督躯干8点，缺失真值不充当零坐标标签。

### 10.3 逐点蒸馏：30轮

```bash
.venv/bin/python cloud/full_training_check.py teachers
bash run_stage.sh flash distill --epochs 30 --init warmup
.venv/bin/python cloud/full_training_check.py stage --model flash --stage distill
```

完整使用331,506条训练记录；已有GT保持最高优先级，其他点按主/复核教师缓存形成监督。默认伪标签权重0.3。教师只需先生成一次坐标，学生训练时不会同时加载9个教师。

### 10.4 有标注定位精调：20轮

```bash
bash run_stage.sh flash finetune --epochs 20 --init distill
.venv/bin/python cloud/full_training_check.py stage --model flash --stage finetune
```

完整使用158,701条有GT训练记录，位置精度以该阶段验证集PCK选最佳权重。此前质量/校准/测试角色仍不进入定位训练。

### 10.5 质量分支：30轮

```bash
bash run_stage.sh flash quality --epochs 30 --init finetune
.venv/bin/python cloud/full_training_check.py stage --model flash --stage quality
```

冻结定位器，用全部5,974条quality_train真值计算真实解码误差；缓存冻结点特征后，完整训练误差均值、q50、q95和容差事件分支30轮。全部1,465条quality_val用于选权重。

缓存特征绑定定位权重摘要，不能拿另一版定位器的特征继续训练。GPA8没有本角色真值时，对应可靠性输出保持未验收状态。

## 11. flash校准、完整测试与导出

### 11.1 两种校准都运行

```bash
bash run_stage.sh flash calibrate --init quality --kind both --min-reference 100
.venv/bin/python cloud/full_training_check.py calibration --model flash
```

完整使用2,229条概率校准参考和2,242条半径校准参考。校准不改变定位权重；不足100个有效参考的点保留空值，不能通过降低最低参考数来填满表格。

### 11.2 完整测试

```bash
bash run_stage.sh flash evaluate --init quality --split test
.venv/bin/python cloud/full_training_check.py evaluation --model flash
```

完整计分3,000条有GT测试记录，不按预测响应删困难点。该步骤是本批统一测试池，尚不包含额外的GPA8测试角色。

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
bash run_stage.sh max pretrain --epochs 50
.venv/bin/python cloud/full_training_check.py stage --model max --stage pretrain
```

全部331,506条训练记录，每轮全部val图像记录。不会默认用flash权重替代max的自监督。

### 12.2 真值锚定：5轮

```bash
bash run_stage.sh max warmup --epochs 5 --init pretrain
.venv/bin/python cloud/full_training_check.py stage --model max --stage warmup
```

全部158,701条有GT训练记录。

### 12.3 蒸馏：30轮

```bash
.venv/bin/python cloud/full_training_check.py teachers
bash run_stage.sh max distill --epochs 30 --init warmup
.venv/bin/python cloud/full_training_check.py stage --model max --stage distill
```

全部331,506条训练记录，复用与flash相同的冻结教师坐标。

### 12.4 定位精调：20轮

```bash
bash run_stage.sh max finetune --epochs 20 --init distill
.venv/bin/python cloud/full_training_check.py stage --model max --stage finetune
```

全部158,701条有GT训练记录。

### 12.5 质量分支：30轮

```bash
bash run_stage.sh max quality --epochs 30 --init finetune
.venv/bin/python cloud/full_training_check.py stage --model max --stage quality
```

冻结max定位器，重新提取绑定max权重的完整质量特征；不能复用flash的冻结特征或校准。全部5,974/1,465条有效质量训练/验证记录参与。

## 13. max校准、完整测试与导出

```bash
bash run_stage.sh max calibrate --init quality --kind both --min-reference 100
.venv/bin/python cloud/full_training_check.py calibration --model max
bash run_stage.sh max evaluate --init quality --split test
.venv/bin/python cloud/full_training_check.py evaluation --model max
bash run_stage.sh max export --init quality
```

校准与测试使用同样的完整角色清单，数值分别为max拟合。最终下载：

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

```bash
.venv/bin/python train.py logs --model flash --follow
```

max使用：

```bash
.venv/bin/python train.py logs --model max --follow
```

或者看某次后台进程的完整输出：

```bash
tail -n 40 -f launch_flash_pretrain_full.log
```

`people_per_second`是当前流程人体处理速率，受读图、缓存、验证及保存影响，不是视频FPS。第一次读取图片或保存大checkpoint时会有等待。先判断进程是否仍运行，不因为一段时间没有新step而重复启动。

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

保持同版源码、配置、点表和样本路径/数据身份，恢复原work中的固定索引、当前last.pt/last.json、父阶段best及匹配教师记录，再使用原命令加`--resume`。重建一个不同索引或改变本地文件地址会改变身份；只上传last.pt并不足以保证无缝恢复。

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
.venv/bin/python - <<'PY'
import sqlite3
db = sqlite3.connect('work/data/index.sqlite')
try:
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
finally:
    db.close()
print('Database is ready for offline copying.')
PY
```

历史完整优化器状态很大，尤其max。60GiB活动目录不能同时承诺永久保留所有历史恢复点和未来任意轮次文件；按阶段保存到足够容量的归档存储，本机项目仅保留索引/摘要与所需模型。不要因本机容量不足而删掉唯一的可恢复副本。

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
