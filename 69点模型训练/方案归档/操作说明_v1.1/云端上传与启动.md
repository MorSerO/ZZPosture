# 已准备资料：上传、放置与启动

日期：2026-11-13。模型权重按你的要求只给云端命令，本次没有下载到本机。

## 1. 上传这两个文件

从本机项目的`69点模型训练/release/`上传：

| 文件 | 内容 | 是否包含模型权重 |
| --- | --- | --- |
| `pose69-training.zip` | 本次更新后的程序、环境脚本、点表、教师下载工具 | 否 |
| `pose69-ready-data.zip` | COCO训练JSON、Open Images人框及清单、GPA训练子集与参考 | 否 |

不需要上传整个项目、旧实验、Python环境或本机已有权重。两个ZIP放到服务器同一目录。使用本次更新的源码包，旧版源码包没有新增的资料准备和云端下载入口。

数据包包含：

| 资料 | 已准备内容 | 图像获取方式 |
| --- | --- | --- |
| COCO-WholeBody v1.0 Train | 118,287图记录、262,465标注的JSON；当前规则149,813有效人体 | 训练时逐图HTTP读取，不下载完整图片包 |
| Open Images训练人框 | 固定20万框，48,958张图片；CSV、Person类别说明、JSONL清单 | 训练时逐图HTTP读取 |
| GPA官方训练部分 | 30,000张256×256 PNG、对应GPA8参考及真实裁剪内参 | 已放入数据包，无需下载原大包 |

COCO JSON已压缩排版并精简图片附加信息，约698MB；人体关节、可见性、框、面积、分割、许可和原ID保留。Open Images按固定seed的图片哈希排序选取20万有效Person框，排除group-of与depiction；没有关节GT。GPA按归档顺序抽取训练记录，全放train，是便利子集，不能声称独立受试者均衡随机采样；与此前1000张GPA测试集分开。

## 2. 解压：目录会自动对齐

在两个ZIP所在目录执行：

```bash
unzip -o pose69-training.zip
cd pose69-training
unzip -n ../pose69-ready-data.zip
```

第一条更新程序文件；源码ZIP不包含`work/`。若已有学生训练正在运行，应等当前进程退出后再更新。第二条不覆盖已有同名资料，后续检查会拒绝混用不一致的数据。首次部署建议在新的空目录解压。

正确结构是：

```text
pose69-training/
  train.py
  config.json
  setup_env.sh
  prepare_ready_data.sh
  label_common_teachers.sh
  cloud/
    prepare_ready_data.py
    download_teacher.py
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
        0000000000.png ...
```

GPA文件名以实际清单为准。数据包的GPA路径已改成相对路径，服务器不需要保留本机盘符或中文目录。不要在`pose69-training`里面再套一层同名程序目录。

## 3. 安装环境并建立固定清单

继续在`pose69-training`目录执行：

```bash
bash setup_env.sh student
bash prepare_ready_data.sh
.venv/bin/python train.py status
.venv/bin/python train.py check --model flash --backward
```

安装器需要Python3.11。如果服务器默认版本不同但有Conda，先执行：

```bash
conda create -p "$PWD/.venv" --override-channels -c conda-forge python=3.11 pip -y
bash setup_env.sh student
```

`prepare_ready_data.sh`会核对资料摘要、生成COCO清单，并一次性对齐三组数据建立索引，不运行训练。重复执行时检查同一索引；已有其他非空索引会拒绝混用。不要在建立这份完整索引前单独只给COCO建立另一份索引。

这批资料应得到379,813条人体记录，train角色331,506条。其中158,701条train记录有部分关节GT，另外172,805条train记录只有人框。Open Images被留出的质量/校准/测试角色仍没有GT，不计入相应误差监督或准确率；不能把人框数当作关节真值数。

当前隔离检查依据图片ID与分组；COCO和Open Images之间的像素重复/近重复审计尚未完成。短程结果用于工程验证，正式精度与可靠性报告前还需排除跨来源重复造成的泄漏。

## 4. 先只训练flash看结果

```bash
bash run_flash_preview.sh
```

它最多用5000个有GT人体、50次更新，完成短程试训、验证和导出，不下载教师，不构建max。原始模型从随机参数试训，这用于检查流程，不是最终收敛实验。

下载预览结果：

```text
work/downloads/flash-latest.zip
work/artifacts/flash/resume/last.pt
work/artifacts/flash/resume/last.json
```

本轮评测表格和叠加图在`work/latest_flash.json`所指向的运行目录。实时日志：

```bash
.venv/bin/python train.py logs --model flash --follow
```

## 5. 蒸馏时再下载教师：只在服务器执行

先装两个需要的教师环境：

```bash
bash setup_env.sh onnx
bash setup_env.sh sapiens
```

本轮公共61点伪标签需要以下6个冻结教师。H是ViTPose++教师，和学生max是不同的模型；单独训练flash仍可使用它。

```bash
.venv/bin/python cloud/download_teacher.py --teacher dwpose-l-384
.venv/bin/python cloud/download_teacher.py --teacher rtmw-l-256
.venv/bin/python cloud/download_teacher.py --teacher rtmw-l-384
.venv/bin/python cloud/download_teacher.py --teacher vitpose-plus-l-133 --hf-endpoint https://hf-mirror.com
.venv/bin/python cloud/download_teacher.py --teacher vitpose-plus-h-133 --hf-endpoint https://hf-mirror.com
.venv/bin/python cloud/download_teacher.py --teacher sapiens2-5b --hf-endpoint https://hf-mirror.com
```

如果官方Hugging Face入口可达，可省略`--hf-endpoint`。备选入口也依赖服务器网络可达性；不保证某个入口始终在线。所有文件固定到原实验版本并校验大小/SHA，不能用另一个版本冒充。工具支持断点重试，只请求需要的文件；H会取得主图及393个外部分片，并恢复本项目已经验证过的同级文件布局。

Sapiens2约20.48GB，只下载一份`model.safetensors`；两配置已随程序提供并校验。模型会自动放到：

```text
work/cache/teachers/模型ID/
```

并登记`work/teacher_locations.json`，你不需要手工编辑路径。ONNX ZIP/MeTRAbs TAR只解出锁定成员，核验后回收下载缓存中的归档；已提取文件仍保留于受限缓存。此流程没有在本机执行真实权重下载。

先单个教师5张预检，再生成其完整标签：

```bash
.venv/bin/python train.py label --teacher dwpose-l-384 --probe 5
.venv/bin/python train.py label --teacher dwpose-l-384
```

其他教师用同样命令替换ID。也可以用下面一条命令**逐个下载、预检、生成标签**，同一时刻只运行一个教师：

```bash
HF_ENDPOINT=https://hf-mirror.com bash label_common_teachers.sh
```

这一步处理完整训练池，可能持续较长时间；重新执行会校验已存在权重并跳过已写入标签。缓存可能依限额回收，用于两个学生的坐标标签保存在索引中，不会跟权重缓存一起删除。教师运行时不要同时开始学生训练。

后台执行与日志：

```bash
nohup env HF_ENDPOINT=https://hf-mirror.com bash label_common_teachers.sh > launch_teachers.log 2>&1 &
.venv/bin/python train.py logs --model shared --follow
```

### 可选的MeTRAbs四教师

本数据包GPA8已有真实投影GT，优先使用GT。普通COCO/Open Images没有真实内参，程序不会为它们伪造GPA8标签。因此上面公共点流程不必先下载这四个教师。如果后续要对有真实内参的新记录做GPA8伪标签或教师消融，再执行：

```bash
bash setup_env.sh metrabs
.venv/bin/python cloud/download_teacher.py --teacher metrabs-s-256
.venv/bin/python cloud/download_teacher.py --teacher metrabs-s-384
.venv/bin/python cloud/download_teacher.py --teacher metrabs-l-384
.venv/bin/python cloud/download_teacher.py --teacher metrabs-xl-384
.venv/bin/python train.py label --teacher all --groups gpa --label-mode reviewed
```

这批GPA训练子集没有已确认的受试者/序列独立拆分，暂不提供GPA8的独立质量拟合、校准和测试真值；即使位置分支学过GPA8，对应可信度字段仍会保持为空。公共61点的质量训练和校准可使用隔离的COCO参考角色。不能宣称全部69点可靠性已经验收。

## 6. 正式flash分阶段命令

教师坐标库准备好后，按需分别启动，不需要一次运行全部阶段：

```bash
bash run_stage.sh flash pretrain --epochs 20
bash run_stage.sh flash warmup --replace-stage
bash run_stage.sh flash distill --epochs 10
bash run_stage.sh flash finetune
bash run_stage.sh flash quality
bash run_stage.sh flash calibrate
bash run_stage.sh flash evaluate --split test
bash run_stage.sh flash export
```

这里20轮自监督/10轮蒸馏是首轮规模示例，可按学习曲线调整。`--replace-stage`用于你已经完成并下载了第4节preview后明确重做warmup；若没有preview，可省略。每阶段执行完再决定下一阶段即可。

恢复时必须保持原轮数和关键参数，例如：

```bash
bash run_stage.sh flash pretrain --epochs 20 --resume
```

如果不做蒸馏，允许直接`finetune --init warmup`。不做自监督也允许`warmup --init scratch`。分阶段默认父权重、评测指标、校准含义和导出见[完整操作指南](OPERATIONS.md)。

## 7. 空间与最终下载

资料本体、解析后清单/索引、环境、权重、图片缓存和checkpoint都会占空间。默认40GiB只管理`work/`，环境另计；建议服务器至少预留60GB可用空间，并在长任务前执行`train.py storage`查看实际占用。这里不是已实测的整机峰值保证。

```bash
.venv/bin/python train.py storage
```

每阶段结束后下载模型ZIP、当时的`last.pt/last.json`和本轮运行记录。完整恢复点每档只有最近一份；下一阶段会更新它，各阶段最佳权重继续保留。只训练flash不会自动创建max模型。

包内不含Python安装依赖的离线镜像，环境依赖仍由安装脚本从其发布源安装。COCO与Open Images图片仍需云端按需联网读取；本次没有声称这些图片已经全部下载，也没有运行云端教师或完整学生训练。
