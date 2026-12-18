# Flash 训练（v2，重写版）

训练好的模型：**[huggingface.co/MorSerO/ZZPosture-Flash](https://huggingface.co/MorSerO/ZZPosture-Flash)**（推理代码、主权重、置信度和误差范围；CC BY-NC 4.0）。发布包由 `build_huggingface.py` 生成在 `huggingface/`，权重文件不进 Git。

[单人推理耗时与输出核对](单人推理性能.md) 记录了误差范围求导优化及复现步骤。测速使用本仓库推理代码配合已有权重。

更新日期：2026-12-08

这是重新写过的 flash 训练程序，替代原来的 `本地训练`（已删除）。目标是让 flash 尽量接近教师模型的精度。

## 和旧 flash 的区别

| 项目 | 旧 flash | 新 flash（v2） |
|---|---|---|
| 骨干 | 自定义 512 宽 / 16 层 Transformer | 标准 ViT-B/16：768 宽 / 12 层 / 12 头 |
| 参数量 | 约 6000 万 | 9019 万（90,191,429） |
| 起点 | 只在本项目约 12 万张图上自监督 50 轮 | 直接加载 Meta 官方 MAE ViT-B 预训练权重（ImageNet） |
| 输入 / 热图 | 384×288 / 96×72 | 不变 |
| 输出头 | 多层特征融合 + 偏移头 | ViTPose 式两层反卷积，直接出热图 |
| 解码 | 取最大值 + 偏移 | DARK（对数热图二阶泰勒展开，亚像素） |
| 教师标签权重 | 0.3（真值为 1） | 0.7 |
| 阶段 | 自监督 → 真值锚定 → 蒸馏 → 精调（共 4 段） | 一段训练：真值优先、缺的点用教师补 |
| 学习率 | 各层相同 | 逐层衰减（越靠近输入越小，系数 0.75） |
| 数据增强 | 缩放 ±15%、旋转 ±25°、翻转、亮度 | 缩放 0.7–1.3、旋转（σ=30°，60% 概率）、平移、翻转、半身裁剪、颜色抖动、随机遮挡 |
| 权重平均 | 无 | EMA，选权重和评测都用 EMA 权重 |
| 每轮验证 | 64 人快验，无翻转 | 完整 6,202 人，翻转测试 |
| 轮数 / 批次 | 4 段共 105 轮，微批 16×累积 4 | 30 轮，微批 16×累积 4（有效 64） |
| 速度 | 约 64 人/秒 | 约 79 人/秒（`torch.compile` + fused AdamW） |
| 读图 | 自带缓存层，单张校验 | 直接读本地文件，多进程加载 |
| 置信度 | 质量头 + 校准（四段之后） | 同样的思路重写：定位训完后冻结，质量头用热图特征和诊断量（峰值、分散程度、第二峰、离边缘距离、翻转前后差距、人体大小）预测误差，再分别校准概率和 95% 半径 |

教师标签的使用规则和旧版相同：有人工真值的点用真值；没有的点用该点的主教师预测，若复核教师与主教师相差超过人体框对角线的 5% 就不用。

## 文件

- `config.json`：全部设置。
- `flash/`：程序。`model.py` 模型和 MAE 加载，`build_data.py` 从索引生成标签，`dataset.py` 裁剪和增强，`codec.py` 热图编码与 DARK 解码，`train.py` 训练循环，`evaluate.py` 评测和与教师对比，`quality.py` 逐点置信度的特征、质量头和校准算法，`confidence.py` 质量头训练、校准、带置信度的评测和单张图片预测，`posture.py` 37 个体态量（五官、头肩躯干、腰胯腿、足、上肢五组）的定义、可求导的峰值坐标和指标误差，`metric_tune.py` 体态指标微调（对照组/指标组）和各组比较，`measure_confidence.py` 把点的 95% 半径传到体态量并逐项校准 95% 范围。`run_metric.sh` 是体态指标微调的命令入口，与 `run.sh` 分开，以免影响正在用 `run.sh` 运行的主训练。
- `source/`：数据。`index.sqlite`（人工真值和五位教师的标签，原 `本地训练/work/data`）、`local_images/`（COCO 与 Open Images 本地图库）、`gpa_train/`（3 万张 GPA 图）。2026-12-16 起本机已删除，只保存在 Google Drive 的 `pose69_max/` 下，需要时按[训练操作手册](训练操作手册.md)第 2 节恢复。
- `pretrained/mae_pretrain_vit_base.pth`：MAE ViT-B 权重，来自 https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth （官方仓库 https://github.com/facebookresearch/mae ，CC BY-NC 4.0，仅限非商业用途），343,249,461 字节，SHA-256 写在 `config.json`。
- `work/`：断点、日志和报告。标签数组 `work/data/` 同样只保存在 Drive 的 `pose69_max/data/`。
- `tests/test_flash.py`、`tests/test_confidence.py`、`tests/test_posture.py`：离线测试。

## 实测（RTX 5060 Laptop，8 GB）

- 标签数组：训练 331,506 人（人工真值 3,480,812 点，教师补点 16,020,299 点，没有一个人因无标签被丢弃）；验证 6,202 人、测试 3,000 人（只含有人工真值的人）。生成用时约 6 分钟。
- 训练：微批 16 时约 79 人/秒、显存峰值 4.4 GiB，读图等待不到 1%。一轮约 70 分钟，加完整验证约 2 分钟，30 轮约 36 小时。
- 微批 32 时显存峰值约 6.9 GiB，超出空闲显存后会溢出到共享内存，速度掉到 20 人/秒以下，所以不要用。
- 不加 `torch.compile` 只有约 32 人/秒。
- `compare` 用同一套计分重算各教师，结果与之前报告一致（如 ViTPose++-H 身体 91.50、Sapiens2 足部 93.78）。

## 用法（在 WSL 里）

完整步骤、断点续训和常见问题见 [训练操作手册.md](训练操作手册.md)。

```bash
cd "/mnt/d/Personal Documents/2026个人项目/Flash训练"
bash run.sh build-data          # 第一次：从索引生成标签数组（之后不用再跑）
bash run.sh bench               # 测速度和显存
bash run.sh train               # 开始训练（前台运行，窗口要一直开着）
bash run.sh status              # 看状态和最佳成绩
bash run.sh watch               # 持续看日志（Ctrl+C 只退出查看）
bash run.sh stop                # 让训练保存断点后退出（或在训练窗口按一次 Ctrl+C）
bash run.sh resume              # 从断点继续
bash run.sh quality             # 训练结束后：训练逐点置信度的质量头
bash run.sh calibrate           # 校准概率和 95% 半径
bash run.sh eval                # 用最佳权重在完整验证集上评测（默认翻转测试，校准后附带置信度指标）
bash run.sh eval --role test    # 在测试集上评测
bash run.sh compare             # 在 133 点固定测试集上与各教师对比
bash run.sh measure-calibrate   # 把点置信度传到 37 个体态量，校准各体态量的 95% 范围
bash run.sh measure-eval --role test   # 体态量范围的覆盖率和宽度（与固定范围对比）
bash run.sh joint-train                # 联合不确定度：把一个体态量的所有点放在一起预测误差范围并校准
bash run.sh joint-eval --role test     # 与独立传播、固定范围对比
bash run.sh predict --image 图片 --box x,y,宽,高   # 单张图片：69 点坐标和置信度（校准后附体态量及其 95% 范围）
bash run_metric.sh tune control 0        # 主训练后：体态指标微调的对照组
bash run_metric.sh tune metric 0.001     # 加体态指标误差的一组
bash run_metric.sh eval test             # 比较主训练、对照组和指标组的体态量误差
```

断点在 `work/checkpoints/last.pt`，每 20 分钟和每轮结束各存一次；最佳权重（EMA）在 `work/checkpoints/best.safetensors`。已有断点时 `train` 会拒绝启动，要么 `resume`，要么先删掉断点。续训时会核对设置和数据，不一致就拒绝。

## 测试

```bash
"/mnt/d/Personal Documents/2026个人项目/本地教师标注/.venv/bin/python" -B -m unittest discover -s tests -v
```

共 42 项。`test_flash.py` 12 项，覆盖：热图编码后 DARK 解码的亚像素误差、翻转热图与翻转标签一致、分组损失、模型形状与参数量、位置编码与 MAE 公式一致、MAE 权重加载与形状不符时拒绝、逐层学习率、裁剪矩阵、断点续训的采样顺序、图像中的亮点与变换后的标签位置一致。

`test_confidence.py` 6 项，在 CPU 上用小模型和合成图片运行，不涉及真实训练。覆盖：评测和置信度两条路径解码出的坐标完全一致；质量头能从特征学到误差；95% 半径在新数据上的覆盖率落在 94%–97%；温度校准能修正过度自信的概率；没有足够参考的点（含 GPA 8 点）不输出置信度；质量训练、校准、评测、预测全流程，以及换了定位权重后拒绝沿用旧的质量头和校准。

`test_posture.py` 8 项：体态量的已知值（含镜像、比例、腿长差、躯干侧移、GPA 中线偏移与弯曲度等新类型）；裁剪的旋转、缩放、平移不改变预测与标签之差；角度的周期处理；缺点或线段过短时不计入；可求导峰值坐标的偏差小于 0.02 个热图像素且有梯度；指标误差在预测等于标签时为 0、偏离时梯度方向正确；对照组与指标组的完整流程、同名不覆盖和各组比较。

`test_measure_confidence.py` 7 项：两点连线角度的抖动范围与解析值一致；点半径变大时身体体态量的范围随之变宽；半径为 0 时范围为 0，缺置信度的点（含 GPA）使相关体态量没有范围；同一种子结果相同；conformal 放大系数在新数据上覆盖 93%–97%；未校准的体态量不给范围；校准、评测、单张预测全流程，以及点校准变了以后拒绝沿用旧的体态量范围。
