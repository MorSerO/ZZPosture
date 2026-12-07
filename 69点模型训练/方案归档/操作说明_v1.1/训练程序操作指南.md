# 69点模型训练操作指南

日期：2026-11-13。适用交付：pose69-training-v1。以下命令都在解压得到的`pose69-training`目录执行。

**现成资料已准备：优先按[已准备资料的上传与启动](READY_DATA.md)操作。** 下文手工下载/prepare方式作为替代，使用现成数据包时无需重复下载相同标注。

## 1. 先看这几条

- **你可以始终只训练flash。任何flash命令都不要求先训练、下载或初始化max。**
- 数据、教师标签可以共用；两档权重、续训文件、日志和导出文件分别保存。
- 推荐先走第4节的flash短程验证，看到预测和部位成绩后，再决定正式训练轮数。
- 这是训练程序交付，还没有完整学生模型的实测成绩。缩小网络的测试不代表4090D上完整模型已经训练成功。

| 模型 | 输入高×宽 | 训练实现参数量 | 默认微批次/累积 | 默认优化器 |
| --- | --- | ---: | --- | --- |
| flash | 384×288 | 59,925,491，约59.93M | 8/8 | GPU AdamW |
| max | 1024×768 | 1,201,361,907，约1.20B | 1/64 | CPU保存FP32优化器状态，GPU前反向 |

两档都是自定义Pose69Transformer，patch16、Transformer骨干、四层读出融合、热图＋局部偏移及逐点误差头。相对早期结构原型，误差头从3输出改为4输出，参数各增加129；没有把flash换回CNN。输入的384和1024指高度，宽度保持3:4。

## 2. 上传和安装环境

上传`pose69-training.zip`，不要上传本机整个项目。服务器需要Linux、Python 3.11、NVIDIA驱动和可用的4090D。安装包使用PyTorch 2.9.1/cu128；通常无需另外安装完整CUDA开发工具包，驱动必须支持该运行时。

```bash
unzip pose69-training.zip
cd pose69-training
python3 --version
nvidia-smi
bash setup_env.sh student
.venv/bin/python train.py check --model flash
.venv/bin/python train.py check --model flash --backward
```

如果Python 3.11解释器名不同，例如`python3.11`：

```bash
PYTHON_BIN=python3.11 bash setup_env.sh student
```

如果服务器只有其他Python版本但带Conda，可直接在固定环境目录建立Python 3.11，再运行安装器，不需要复制本机环境：

```bash
conda create -p "$PWD/.venv" --override-channels -c conda-forge python=3.11 pip -y
bash setup_env.sh student
```

后续命令始终显式调用`.venv/bin/python`，不依赖终端当前激活了哪个环境。此环境和额外教师环境都计入实际磁盘占用，但不计入`work/`配额。

学生环境固定在`.venv/`。所有依赖缺失、CUDA不可用、显存不足都会报错，不会偷偷改成CPU训练或缩小正式模型。`check --backward`进行一次所选完整模型的随机数据前反向和更新，不保存学生权重；它检查设备运行，不检查实际准确性。flash的此检查用batch1，实际默认batch8仍应短程验收。

max启用梯度检查点与CPU优化器卸载，建议主机内存至少64GB；单卡24GB是否满足实际峰值仍须用`check --model max --backward`实测。该实现偏重可运行性，CPU卸载可能明显拖慢速度。不要在flash正在占用显卡时同时开启max或教师推理。

## 3. 准备数据：只保存标注，图片按需读取

### 3.1 第一批有标注数据：COCO-WholeBody训练集

先从[作者仓库的Download部分](https://github.com/jin-s13/COCO-WholeBody#download)下载**Train v1.0标注**，解压取得`coco_wholebody_train_v1.0.json`。只需这份JSON，不需要下载完整train2017图片压缩包。把JSON放到`work/input/`；可通过服务器文件面板建立目录、上传。

该数据直接监督本项目的身体17＋足6＋面部38，共61类点。每个人体实际有效点数取决于原始标注。GPA躯干8点暂时缺失，不会编造真值。

```bash
mkdir -p work/input work/manifests
.venv/bin/python train.py prepare coco \
  --annotations work/input/coco_wholebody_train_v1.0.json \
  --image-base https://s3.amazonaws.com/images.cocodataset.org/train2017 \
  --output work/manifests/coco_train.jsonl
```

这里使用COCO公开图片桶的HTTPS路径；已有限读取样例验证，不代表所有图片与服务器网络均已验收。也可以把`--image-base`改为你已有的图片目录。图像在读取时下载，转为不带可选原始元数据的PNG缓存，超出图片缓存限额时淘汰，之后需要会再次获取；缓存转换保留解码后的RGB像素。程序记录首次读取的原图摘要，后续内容改变会报错。不要关闭全部证书校验来绕过错误。

程序按**图片/分组**确定性拆分，默认比例：

| 角色 | 占比 | 用途 |
| --- | ---: | --- |
| train | 86% | 自监督、定位监督、蒸馏 |
| val | 4% | 选定位最佳权重 |
| quality_train | 4% | 冻结定位器后，训练误差分支 |
| quality_val | 1% | 选误差分支最佳权重 |
| calibration_prob | 1.5% | 概率温度校准 |
| calibration_set | 1.5% | 误差半径校准 |
| test | 2% | 最终独立计分 |

这些比例是分组哈希的期望比例，小子集不保证恰好达到比例或涵盖每种点。不要把同一图片的不同人体拆到不同角色。已有17/34/133点及Sapiens2实验的保留测试图片ID也会被拒绝用于这个新训练池。

### 3.2 可选：加入GPA训练部分，补充躯干8点

**不能使用本机此前下载的1000张GPA测试集训练。** 新命令从官方裁剪版的训练标记记录抽取，并流式扫描图片归档；不会把整个大图片包落盘。

```bash
.venv/bin/python train.py prepare gpa-stream \
  --images 30000 --storage-gib 8 --network-gib 128 \
  --output work/manifests/gpa_train.jsonl
```

该命令默认把抽取数据全部放入train，输出8点参考及真实裁剪内参。它按归档顺序取训练记录，**是便利子集，不能当作全局随机、受试者均衡的正式子集**。它解决硬盘不足，不保证网络读取量小；可能需要读取很长的压缩流，网络中断后已保存图片可复用，但压缩流可能需要重新从开头扫描。达到8GiB子集上限或网络读取上限会停止并保留已取得的文件。

正式测量躯干8点泛化与校准，需要另外提供经过核查的受试者/序列分组映射，通过`--group-map groups.json --role auto`采集独立角色；映射是`{"图像ID":"匿名分组ID"}`。没有该映射，程序不会把顺序相邻帧自动当作独立校准/测试样本。默认命令因此不能提供GPA8的独立质量训练、校准或测试成绩。

如果你已取得遵循旧裁剪子集格式的**训练**资料，含`annotations.json`、`sample_manifest.json`以及逐图`split_group`，也可以：

```bash
.venv/bin/python train.py prepare gpa \
  --directory /data/gpa_training_subset \
  --output work/manifests/gpa_train.jsonl
```

### 3.3 可选：Open Images人框，作为大规模无关键点标签池

从[官方页面](https://storage.googleapis.com/openimages/web/download_v7.html)只取得Train的Boxes CSV和Boxable class names CSV，不要下载整库图片压缩包。按下面文件名放到`work/input/`：

```bash
.venv/bin/python train.py prepare openimages \
  --boxes work/input/oid_train_boxes.csv \
  --descriptions work/input/oid_class_descriptions.csv \
  --max-samples 200000 \
  --output work/manifests/openimages_person.jsonl
```

输出按Person类别筛选有效单人框，图片逐张读取；这些只有人体框，没有本项目关节真值。`--max-samples`限制保留的人体数，是文件顺序前缀，不等于全球随机采样。自监督可以使用无标签记录；蒸馏前必须完成其教师标签。无标签记录不会被当作GT加入质量训练或准确率评分。

### 3.4 可选：Halpe补充

取得[作者训练标注](https://github.com/Fang-Haoshu/Halpe-FullBody)和对应HICO训练图像目录，或可达的逐图HTTP根路径：

```bash
.venv/bin/python train.py prepare halpe \
  --annotations work/input/halpe_train.json \
  --image-base /data/hico_train_images \
  --output work/manifests/halpe_train.jsonl
```

映射身体17、足6和指定面部38。其他Halpe点不自动替代GPA躯干语义。不同来源可能含重复或近重复照片；程序防止相同图片ID/分组跨角色，但还没有完成跨数据源像素近重复审计。

### 3.5 建立一次固定索引

**先决定本轮要包含哪些清单，再执行一次index。** 仅训练flash初版时，COCO一项即可：

```bash
.venv/bin/python train.py index --manifest work/manifests/coco_train.jsonl
.venv/bin/python train.py status
```

同时包含已准备的其他来源时，改用下面命令；不要把不存在的清单照抄进去：

```bash
.venv/bin/python train.py index \
  --manifest work/manifests/coco_train.jsonl \
  --manifest work/manifests/gpa_train.jsonl \
  --manifest work/manifests/openimages_person.jsonl
```

索引保存小型标注和图片地址，不会预下载所有图片。建立后不允许静默追加或替换数据，否则会破坏续训和教师标签的一致性。需要换数据时复制`config.json`为新配置，改`workspace`为新的工作目录；所有命令加`--config 新配置.json`。新工作目录额外占用空间，应先下载归档上一轮。索引中途失败也保留记录，修正清单后使用新的工作目录，不要盲删旧实验文件。

## 4. 只训练flash，先看一个短程结果

完成COCO清单和index后：

```bash
bash run_flash_preview.sh
```

它依次检查flash完整前反向，使用最多5000个人体进行最多50次优化器更新，然后验证最多500个人体并导出。首次从随机参数进行短程试训，输出主要用来确认流程和数据对齐，不能据此判断最终模型上限。它不需要Sapiens2或任何其他教师，也不构建max。

等价的分步命令为：

```bash
bash run_stage.sh flash warmup --init scratch --epochs 1 --max-samples 5000 --max-updates 50
bash run_stage.sh flash evaluate --init warmup --split val --max-samples 500
bash run_stage.sh flash export --init warmup
```

完成后固定下载`work/downloads/flash-latest.zip`。日志给出的本轮目录包含`report.md`、`per_part.csv`、`per_point.csv`、`predictions.jsonl`和前8个人体的叠加图。只用COCO时，导出保持69槽位，但GPA8没有受过监督，单图预测的这些点返回`null`，而不是虚构已学会的点。

用自己的人体照片查看预测：

```bash
bash run_stage.sh flash predict --init warmup --image /data/example.jpg --bbox 100 50 400 700
```

`bbox`依次为原图左上角x、y、宽、高。程序是top-down姿态训练/推理，不包含人体检测器；省略bbox时用整张图作为人体框，只适合主体单人已裁好的照片。

短程更新上限会记录为`stopped_at_update_limit`，不会记成完整训练完成。要继续同一次试训，保持原参数，去掉更新上限并加`--resume`，见第8节。

## 5. 按点位教师生成蒸馏标签

本节只在你要做蒸馏时需要。**教师不是学生max；只训练flash也能使用大型冻结教师。** 两个学生复用同一份原图坐标标签，不要求教师和学生输入分辨率相同。

### 5.1 环境和模型目录

```bash
bash setup_env.sh onnx
bash setup_env.sh sapiens
```

只有需要MeTRAbs伪标签时才安装：

```bash
bash setup_env.sh metrabs
```

三个框架分开进程运行。ONNX位于`.envs/onnx`，MeTRAbs位于`.envs/metrabs`，Sapiens2使用学生`.venv`。包内有已锁定的模型文件大小和SHA；上传**原来实验用的解压模型目录**即可，程序只读校验，不修改原件。

| teacher ID | 格式 | 主教师负责点数 | 指定解释器 |
| --- | --- | ---: | --- |
| vitpose-plus-h-133 | ONNX，保留全部外部分片 | 8 | .envs/onnx/bin/python |
| vitpose-plus-l-133 | ONNX | 5 | .envs/onnx/bin/python |
| rtmw-l-256 | ONNX | 1 | .envs/onnx/bin/python |
| sapiens2-5b | HF目录，3个锁定文件 | 9 | .venv/bin/python |
| dwpose-l-384 | ONNX | 38 | .envs/onnx/bin/python |
| metrabs-xl-384 | SavedModel目录 | 6 | .envs/metrabs/bin/python |
| metrabs-l-384 | SavedModel目录 | 1 | .envs/metrabs/bin/python |
| metrabs-s-384 | SavedModel目录 | 1 | .envs/metrabs/bin/python |
| rtmw-l-384 | ONNX，复核教师 | 0 | .envs/onnx/bin/python |
| metrabs-s-256 | SavedModel目录，复核教师 | 0 | .envs/metrabs/bin/python |

具体逐点分配已包含在`schemas/teacher_plan.json`。Sapiens2的原生308点经过明确映射，不直接取前23点。MeTRAbs选用GPA34语义中的8点，不把其他骨架的同名点随意混用。

例如配置一个上传好的教师：

```bash
.venv/bin/python train.py configure-teacher --teacher dwpose-l-384 \
  --root /data/teachers/dwpose-l-384 \
  --python "$PWD/.envs/onnx/bin/python"
```

其他教师用同样的命令，替换表中的ID、模型目录及解释器。路径配置保存到`work/teacher_locations.json`。外部教师文件不在工作目录配额中；硬盘有限时不要把全部模型同时长期放在服务器。

### 5.2 可选：将教师放进受配额管理的缓存

把Sapiens2下载到有大小限制的缓存，并自动登记：

```bash
.venv/bin/python train.py cache-teacher --teacher sapiens2-5b --python "$PWD/.venv/bin/python"
```

它复用包内两份已锁定配置，只下载约20.48GB的锁定权重；支持校验后的断点续传。已有这3个文件时，用`--source /data/existing_sapiens2`从原目录复制到缓存；复制会暂时占两份空间，原目录不会被自动删除。

也支持`--base-url`指向包含相同文件的可达HTTP根路径。不能为了网络问题更换权重版本；字节数或SHA不一致会拒绝。其他教师使用`cache-teacher --teacher 模型ID --source 已解压目录 --python 对应解释器`。

完成该教师的全部标签后可以执行`storage --evict teacher`回收其缓存；教师标签坐标仍保留在索引中。之后需要重跑教师时，重新取得缓存。`label --teacher all`要求所有选中教师的文件同时可读；几十GB限制下，推荐**逐个教师取得、标注、回收**。

### 5.3 先5张预检，再生成全池标签

```bash
.venv/bin/python train.py label --teacher dwpose-l-384 --probe 5
.venv/bin/python train.py label --teacher dwpose-l-384
```

第一条只在本轮目录保存少量预检坐标，不写入正式教师坐标库。第二条生成train角色的正式坐标，意外中断后重跑同一命令会跳过已完成记录。每个教师结束后退出进程释放显存。其余主教师和复核教师照此运行。

当所有需要的模型都配置好并可读时，也可以串行运行公共点所需的全部教师：

```bash
.venv/bin/python train.py label --teacher all --groups body,feet,face --label-mode reviewed
```

默认只对身体、足和面部生成教师标签。GPA8的MeTRAbs伪标签要求每张图提供**真实内参**；普通COCO/Open Images照片没有该信息，会保持这些点缺失。程序不填默认相机参数来冒充可靠GPA8监督。GPA8优先由第3.2节训练数据的真实投影参考监督。

要对有真实相机参数的训练记录额外使用GPA教师，可以配置该组4个模型后运行：

```bash
.venv/bin/python train.py label --teacher all --groups gpa --label-mode reviewed
```

主教师按点位选取；有复核结果时，超过人体框对角线5%的教师分歧会屏蔽相应伪标签。教师响应不被当作已校准概率；真标签总是优先，伪标签默认权重0.3。只有主教师且没有复核坐标时仍允许使用主教师，日志/索引保留来源。正式报告应区分这种消融。

## 6. 正式训练flash：分阶段启动

下表为默认轮数，不是收敛保证。每次只运行所需的一条阶段命令。

| 阶段 | 默认轮数 | 内容 | 默认初始化 |
| --- | ---: | --- | --- |
| pretrain | 50 | 同一无标签/有标签train池的MAE式遮挡图像自监督 | 随机参数 |
| warmup | 5 | 真标签定位锚定，忽略无GT记录 | pretrain |
| distill | 30 | 逐点教师伪标签与真标签混合定位 | warmup |
| finetune | 20 | 只用真标签提高位置精度 | distill |
| quality | 30 | 冻结定位器，拟合真实解码误差、分位数和容差事件 | finetune |
| calibrate | 不训练定位器 | 独立样本拟合概率及误差半径校准 | quality |
| evaluate | 不训练 | 最终测试/部位与逐点成绩 | 自动选最高已存在阶段 |
| export | 不训练 | 导出固定模型文件和下载ZIP | 自动选最高已存在阶段 |

```bash
bash run_stage.sh flash pretrain
bash run_stage.sh flash warmup
bash run_stage.sh flash distill
bash run_stage.sh flash finetune
bash run_stage.sh flash quality
bash run_stage.sh flash calibrate --kind both
bash run_stage.sh flash evaluate --split test
bash run_stage.sh flash export
```

蒸馏前必须完成需要的教师标签；无GT且没有任何可接受主教师点的样本会明确报错，不能算作有效蒸馏数据。标签库一旦用于阶段续训，不能继续修改标签再续同一阶段。

可以覆盖轮数/微批次/累积/学习率，例如：

```bash
bash run_stage.sh flash pretrain --epochs 20
bash run_stage.sh flash distill --epochs 10 --batch-size 4 --grad-accum 16
```

如果不做自监督：`warmup --init scratch`。如果暂时不做蒸馏：`finetune --init warmup`。如果已有合适的定位权重而想直接研究可靠性：`quality --init warmup`或`quality --init finetune`。缺少默认父阶段时会明确报错，需要你显式选择初始化，不会暗中从随机参数重来。

短程preview已经生成warmup最佳权重时，正式重做该阶段会拒绝覆盖。先下载归档预览结果，再用`warmup --replace-stage`明确启动新训练；更严格的独立留档可使用新workspace，保留上一轮全部文件。

## 7. 各部位指标与误差可信度

定位评测输出总体、身体17、足6、面部38、GPA8、公共23点，以及肩、肘、腕、髋、膝、踝、左右足和69行逐点表：

- `PCK_bboxdiag@0.05/@0.10`：误差不超过原始人体框对角线5%/10%的已标注点占比。
- `EPE px`：原图像素欧氏距离的均值；`NME`：该距离除以原始人体框对角线的均值；另有P95像素误差。
- 仅参考掩码决定是否计分，不用低预测响应删除困难点。不同点集的总体分数不混排，优先比较共同点和各部位。
- 训练包目前没有把任意69点包装成COCO全身AP；COCO-WholeBody的完整68面/双手语义不被伪造。旧实验AP报告仍是独立封存基线。

可靠性阶段使用**独立真标签样本上的实际解码误差**，不把教师自报分数当GT。网络输出误差均值、q50、q95及误差≤0.05×框对角线的事件logit；质量阶段先缓存冻结定位器的点特征，以避免每一轮重新运行大骨干。

概率与半径使用不同校准角色。默认每点至少100个有效参考，不足则对应字段为空。单图`predict`中的：

- `xy`：原图像素坐标；没有位置监督记录的点为空。
- `predicted_error_px`：预测误差均值，需要完成质量训练，并且该点实际有质量参考；不是当前照片的真实误差。
- `probability_within_tolerance`：校准后的容差内概率，需要匹配权重版本的逐点校准。
- `calibrated_radius_px`：以该坐标为中心的误差圆半径，默认95%逐点覆盖目标；不是厘米长度或置信椭圆。

没有quality或匹配校准时相应字段为空，不能把热图峰值当正确率。半径依赖校准样本与未来输入具有可交换性等条件；它不保证每张图片、所有69点同时覆盖。GPA8缺少独立分组真值时，不声称它已获得可靠的质量或覆盖校准。

独立测试另外输出`quality_per_point.csv`的误差预测MAE、Brier分数、覆盖率与平均半径。更换定位权重、裁剪/解码协议或容差后需重新进行quality/校准；程序会检查权重摘要，拒绝把旧校准贴到新权重上。

## 8. 中断、续训和实时日志

后台启动一个阶段：

```bash
nohup bash run_stage.sh flash pretrain > launch_flash.log 2>&1 &
```

另一终端查看：

```bash
.venv/bin/python train.py logs --model flash --follow
```

退出日志查看用Ctrl+C，只结束查看器。教师日志用`logs --model shared --follow`。可以通过服务器文件面板查看`work/latest_flash.json`指向的本轮`process.log`和`train.log`；历史运行目录不会被同名覆盖。

同一阶段从最近保存点恢复：

```bash
bash run_stage.sh flash pretrain --resume
```

如果原来改过epochs、batch-size、grad-accum或lr，恢复时必须原样带上。例如：

```bash
bash run_stage.sh flash distill --epochs 10 --batch-size 4 --grad-accum 16 --resume
```

默认首次更新、每200次优化器更新以及阶段/轮次边界保存完整恢复点。恢复点包含模型、优化器、自监督临时解码器、随机状态、已处理位置及数据/源码/教师签名；模型版本、阶段、数据或关键设置不一致会拒绝。意外退出最多损失上次保存之后的更新；不会自动终止你正在运行的其他进程。

**每个模型只有一份滚动的完整`resume/last.pt`。进入下一阶段后它会更新。** 每阶段最佳模型仍保留，但历史优化器状态不会全部长期占盘。如果你要以后完整恢复某个阶段，切换阶段前务必下载该阶段的`last.pt`及`last.json`。`--replace-stage`也不会替你保留被替换的旧最佳权重，先下载或使用新的workspace。

`--max-updates N`限制本次调用新增的优化器更新数，用于短程探测；它不改变总轮数。继续同一阶段时可以去掉上限并使用`--resume`。`--max-samples`是每轮读取的人体数量上限，增强/打乱随轮次变化；正式固定子集对照应事先建立固定清单，不把此选项当作严格固定训练子集。

## 9. 固定下载目录和留档

| 文件/目录 | 作用 |
| --- | --- |
| `work/downloads/flash-latest.zip` | flash最近导出，适合每次下载查看/部署 |
| `work/artifacts/flash/export/model.safetensors` | flash导出FP32权重 |
| `work/artifacts/flash/export/model.json`、`target69.json` | 模型说明、权重摘要、点表 |
| `work/artifacts/flash/export/probability.json`、`radius.json` | 已存在且匹配时导出的校准文件 |
| `work/artifacts/flash/resume/last.pt`、`last.json` | 最近完整恢复点及校验信息 |
| `work/artifacts/flash/stages/阶段名/best.safetensors`、`best.json` | 每阶段最佳模型与评测依据 |
| `work/runs/flash/运行编号/` | 每次请求、执行源码快照、日志、指标、状态或失败记录 |
| `work/data/index.sqlite` | 固定样本元数据、拆分、原图坐标教师库 |
| `work/teacher_receipts/`、`teacher_locations.json` | 已缓存教师的文件身份与路径配置 |

max对应把路径中的flash换为max。运行`export`或`bundle`会刷新固定下载ZIP；导出不降低精度，保证导出权重与校准所绑定的FP32权重一致。

```bash
bash run_stage.sh flash export
bash run_stage.sh flash bundle --include-resume
```

默认ZIP包含推理所需权重、点表、说明、可用校准和阶段摘要；`--include-resume`才附带最近完整恢复文件。打包会临时占额外空间，需提前查看配额。ZIP使用同版本训练程序进行预测，不是ONNX或独立网页应用。

建议每个阶段结束后下载：模型ZIP、当时的last.pt/last.json、本轮runs目录。长期复现还需保留本次训练程序包、配置、清单及`index.sqlite`；停止写入后复制数据库，避免运行中只拷主文件漏掉WAL。公开图片地址未来可能失效，缓存被淘汰后不保证重现原图；有严格长期复现实验需求时，应在其他足够容量的存储中保留合法图像副本。

## 10. 硬盘配额到底限制哪里

默认`config.json`：工作目录40GiB、图片缓存6GiB、教师权重缓存24GiB、冻结质量特征缓存4GiB，另保留文件系统2GiB空闲。GiB按1024³字节计算。

**40GiB限制的是程序管理的`work/`，不包括操作系统、Python环境、安装过程、你放在外部的数据/模型，以及其他目录的原有文件。** 因此它不是整块系统盘的强制磁盘配额。用HTTP图片＋逐个教师缓存，可以避免完整大图像包落盘；外部原件不会被程序自动删除。

```bash
.venv/bin/python train.py storage
.venv/bin/python train.py storage --evict image
.venv/bin/python train.py storage --evict teacher
.venv/bin/python train.py storage --evict feature
```

回收仅针对本程序登记的可重建缓存，不删除原始实验、GT清单、教师坐标、学生最佳模型或续训文件。正在使用的缓存会保护；同一工作目录不允许训练、标注、手工回收等冲突操作同时进行。

较大的模型写入先检查空间并原子替换；空间不足时停止报错，保留上一份恢复文件。程序不会为保持配额删除你训练出来的模型。小型日志/记录随实验数量增长也会占用工作目录，应定期下载归档后再开始新一轮。

max仅FP32导出权重约4.81GB，完整Adam续训文件约14.4GB量级，原子替换还需要同时容纳新旧文件。多阶段最佳模型累积后，40GiB可能不够。**决定运行max时**，可在确认盘上有空间后显式提高到60GiB：

```bash
.venv/bin/python train.py storage --set-limit-gib 60
bash run_stage.sh max check --backward
```

这是仍在几十GiB级的工作目录预算，不是已经实测的全机峰值承诺；还需留出环境及操作系统空间。不要手工向`work/cache`塞入未登记的大文件或删除缓存台账，否则程序不能准确管理这些外来文件。

## 11. 以后再训练max

只有你执行max命令才构建max。阶段用法与flash相同：

```bash
bash run_stage.sh max pretrain
bash run_stage.sh max warmup
bash run_stage.sh max distill
bash run_stage.sh max finetune
bash run_stage.sh max quality
bash run_stage.sh max calibrate
bash run_stage.sh max evaluate --split test
bash run_stage.sh max export
```

不需要已有flash权重，也不默认用flash初始化max。它们共享固定训练清单和教师坐标以便对照。若以后给max额外加数据，那应单列实验。

## 12. 已验证与仍需服务器验证的内容

本地已验证：两档完整结构参数与张量形状；缩小版的自监督→GT锚定→蒸馏→精调→质量→校准→评测→导出；阶段内恢复与错误阶段拒绝；flash不创建max产物；真实HTTP图片缓存回收/重复获取；教师缓存锁定摘要和部分下载重试；官方GPA坐标布局的流式训练子集模拟；GT优先与缺失点掩码；配额不足保留旧checkpoint。

尚未验证：4090D上的完整学生训练显存/吞吐、完整数据下载链路、所有教师在新环境下的GPU运行、学生精度/收敛、体态测量效度。首次上传后先执行设备检查、5图教师预检及flash短程验证，再开长任务。此前时间预算是情景估算，不能替代这里得到的真实吞吐。

数据与方法来源：[COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody)、[Open Images](https://storage.googleapis.com/openimages/web/download_v7.html)、[Halpe](https://github.com/Fang-Haoshu/Halpe-FullBody)、[GPA](https://wangzheallen.github.io/GPA)、[MAE](https://github.com/facebookresearch/mae)。各数据的使用条件沿用发布方，程序包不重新分发原图或教师权重。
