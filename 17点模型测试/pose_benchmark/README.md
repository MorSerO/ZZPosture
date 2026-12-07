# COCO17 关键点精度与运行速度对照实验

本程序在相同 COCO 图片、相同人工人体框下，比较 RTMPose 与 ViTPose 家族预训练模型的关键点定位和单人推理效率。默认固定抽取 **1,000 张有关键点真值的验证图片，包含 2,833 个有效人体**；随机种子为 20261030，图像清单已经保存在 `samples/coco_1000_seed20261030.json`。

程序不训练模型，不增加坐姿分类器，也不把关键点置信度当准确率。它评估给定人工框后的姿态模块，尚未加入人体检测器。

## 直接运行

在项目根目录双击 `run_pose_benchmark.cmd`，默认使用 `D:\conda_envs\pose-bench\python.exe`，串行运行全部11个模型（包含新加入的H）。权重位于本项目的 `pose_benchmark/weights/`，GPU DLL 与缓存设置由程序处理。

也可在 Miniconda Prompt（cmd）中运行：

```bat
conda activate D:\conda_envs\pose-bench
cd /d "D:\Personal Documents\2026个人项目"
python -m pose_benchmark.benchmark run --images 1000 --offline
```

包含H的完整输出位于 `pose_benchmark/results/benchmark_1000_with_h/`，与旧10模型输出分开保存。建议插电，并关闭占用大量 GPU 的其他任务，使速度结果更容易重复。

## 参加实验的模型

| 系列 | 输入，高×宽 | 预训练来源 |
| --- | --- | --- |
| RTMPose-t/s/m/l | 256×192 | Body7，420 epochs |
| RTMPose-m/l | 384×288 | Body7，420 epochs |
| RTMPose-x | 384×288 | Body7，700 epochs |
| ViTPose++-S/B/L/H | 256×192 | 多数据集预训练，easy_ViTPose 导出 |

共7个 RTMPose 版本和4个 ViTPose++ 版本。**ViTPose++ 是 ViTPose 家族的扩展版本，不能把结果命名为原始 ViTPose。** 本地下载的官方 ViTPose 仓库也包含 ViTPose++ 实现。当前选用与统一 ONNX 环境兼容的预导出权重；若需要原始 ViTPose，可在确认相同 COCO17 热力图输出、UDP 配置后增加单独的模型条目，不能只改显示名称。

各模型训练数据、轮数和参数量并不完全相同，实验比较公开预训练版本的实际表现，不是严格控制训练数据后的架构消融。

最初只纳入S/B/L，随后已找到同一导出模型库的COCO17 H版本。H采用ONNX外部数据格式：约412 KB的主图引用393个参数文件，参数合计2,548,831,232字节（约2.37 GiB）。下载器会按主图引用取得全部分片，检查官方LFS SHA-256、文件长度和本地锁定哈希，并生成包含所有分片的package_sha256用于实验签名。只下载小型model.onnx不能运行H，也不能以该文件大小代表模型规模。H不要求新增PyTorch依赖或自行导出。

来源：[RTMPose 官方模型库](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)、[rtmlib 模型说明](https://github.com/Tau-J/rtmlib)、[easy_ViTPose ONNX 模型库](https://huggingface.co/JunkyByte/easy_ViTPose/tree/main/onnx/coco)。模型 URL、配置保存在 `models.json`；每个权重的来源、文件大小和 SHA-256 保存在对应 `weights/<model_id>/lock.json`，每次复用会检查哈希。

## 如何评判准确性

主指标为 **PCK_bboxdiag@0.05**：对于有人工坐标的关键点，预测点到真值的欧氏距离不超过原始人体框对角线的5%，即视为命中。所有命中点占全部已标注点的比例作为百分比分数；另报告较宽松的 PCK@0.10。

这一定义使用同一人体的未扩框 bbox，对所有模型一致。真值 `v=0` 的点不计入分母，`v=1` 的遮挡已标注点和 `v=2` 的可见点都参加；不因为预测置信度低而删除困难点。这里的自定义 PCK 归一化定义已明确，不能与使用头长等其他归一化的 PCK 混用。

同时输出：

- COCO 官方 `COCOeval` 的关键点 AP、AP50、AP75 等。保留选中图像中的 crowd/零关键点标注，沿用其忽略规则。
- 平均关键点像素距离、按人体框对角线归一化的平均误差、平均逐人体 OKS。
- 各关节的 PCK 与误差、每个人体的详细结果和原图骨架对照。

COCO AP 的预测排序分数统一为17点非负响应的均值，人工框分数视为1，不额外做 NMS。PCK 与定位误差不依赖响应分数排序。各模型原始响应不是同一概率标尺，因此主定位比较同时保留不依赖排序的 PCK。

**这里的 AP 是人工人体框条件下的 AP，不能直接与论文中采用检测器、翻转增强的数字比较。** 也不能把这些定位分数解释为坐姿好坏、健康评估或医学筛查准确率。

## 如何对齐坐标与输入

同一个 COCO annotation ID 对应所有模型的一次预测。先从原图按人工 xywh 框计算中心、保持模型输入纵横比并扩框1.25倍。使用各模型配套的输入像素和 RGB 均值标准差，输出统一还原到原图像素坐标。

- RTMPose：普通仿射裁剪；分别解码 x/y 的 SimCC 峰值，采用实际模型的 split ratio，还原17点。输入颜色优先读取官方部署包 `pipeline.json`，本次官方包要求 `to_rgb=true`，不照搬个别示例中省略的颜色变换。
- ViTPose++：UDP 坐标约定的仿射裁剪；对17通道热力图应用 DARK/UDP 亚像素解码，再还原坐标。

首轮统一 batch=1、FP32、关闭 TF32、关闭 flip test、同一 ORT 后端与线程设置，每次只加载一个模型。程序检查模型输入尺寸和输出通道，不接受错误的动物、25/26/133点权重混入。

## 速度的含义

每个模型先进行一次带 profiling 的真实执行，核查 CUDA 计算节点，随后结束 profiling，再预热50次；这些不计入稳定推理延迟。

输出两个主要速度口径：

1. `mean_inference_ms` / `p95_inference_ms`：同步 `session.run` 的耗时，包括该调用固有的 CPU/GPU 数据传输和输出等待。
2. `mean_pose_pipeline_ms` / `p95_pose_pipeline_ms`：从裁剪归一化到推理、解码和原图坐标还原的单个人体耗时，不含磁盘读图、指标累计或画图。

另保留图片读取、循环总耗时、模型加载、首次 GPU 执行、预热和 COCO 评测耗时。`pose_pipeline_persons_per_second` 是每秒可处理的人体数，不是多人视频 FPS。

GPU 模式必须通过真实卷积测试；模型 profiling 中 Conv/MatMul 等重计算应在 CUDA 上，允许少量 Shape/Gather 等控制节点在 CPU 上。程序关闭 ORT 的运行失败自动回退，出现模型或 GPU 错误会记录并返回非零退出码，不会把 CPU 结果冒充 GPU 结果。

## 输出文件

```text
results/benchmark_1000_with_h/
├─ report.md                    人类可读的说明、汇总与耗时估计
├─ summary.csv                  各模型精度、延迟和运行时间
├─ summary.json                 完整配置、权重信息、样本与结果
├─ accuracy_speed.png           精度与速度散点对照
├─ runtime_estimate.json        全部目标样本的运行时间估计
├─ environment.json             Python、ORT、GPU、真实卷积测试
├─ sample.json                  本次固定图片清单
└─ <model_id>/
   ├─ result.json               模型状态、配置签名、实际后端证明
   ├─ predictions.coco.json     COCO 格式逐人体预测
   ├─ per_instance.csv          每个人体的精度与延迟
   ├─ per_joint.csv             各关节统计
   ├─ coco_eval.txt             官方 COCO 评测日志
   ├─ profile/                  首次执行的 CPU/CUDA 节点记录
   └─ visualizations/           人工点为绿色，预测点为橙色
```

模型失败时写入 `failure.json`，不把部分样本成绩混入完整结果。相同配置再次运行可复用已完成的模型结果；若源代码、样本、权重或协议改变，会要求使用新的输出目录或 `--overwrite`，防止误用旧分数。

## 小样本测速与参数

开发验收使用固定1000张清单中的前50张、共127个人体。旧10模型结果保存在 `results/pilot_50_of_1000/`，当前11模型（含H）的完整验收结果保存在 `results/pilot_50_of_1000_with_h/`。pilot 的准确性分数只用于检查流程，正式对照应运行完整1000张。

2026-10-30 本机实测：10个模型全部完成相同50张图、127个人体，CUDA重计算检查全部通过。根据实际加载、首次执行、预热、处理和评测耗时，1000张/2833个人体的10模型完整运行估计为 **7.1分钟，建议预留5.4–10.7分钟**。权重已准备完毕，约2.10 GiB ONNX文件存放在D盘项目目录，下载时间不再计入后续运行。首次cuDNN调用在本次测量中约50秒，已计入估算。

上面是加入H之前的10模型估计，不包含H。H及11模型的实测记录以新增的输出目录为准；不要把旧pilot报告当成11模型结果。

**加入H后的实际验收已完成。** 同一50张图/127个人体下，全部11模型通过CUDA检查。H保持FP32，在本机8 GB GPU上成功执行，平均推理36.09 ms/人体，含裁剪与解码37.91 ms/人体，pilot的PCK@.05为92.14%、GT-box COCO AP为83.61%。这些是50图小样本成绩，不是1000图最终成绩。H单独处理1000张预计约1.9分钟；11模型合计约8.2分钟，建议预留6.1–12.3分钟，另计下载及其他GPU负载波动。

H的主图与393个分片均已下载，393个分片全部通过官方LFS SHA-256校验；无需额外安装PyTorch。全部权重占用约4.47 GiB（不含RTMPose的压缩包与其他缓存）。

## 单独补充和运行H

根目录 `run_h_benchmark.cmd` 是只运行H的入口，双击即可处理固定1000张样本，输出到 `results/h_only_1000/`；原 `run_pose_benchmark.cmd` 现为全部11模型入口。

从项目根目录执行以下命令，继续使用原D盘环境和原1000张图片清单：

```bat
python -m pose_benchmark.benchmark download --models vitpose-plus-h-256
python -m pose_benchmark.benchmark run --images 1000 --pilot 50 --models vitpose-plus-h-256 --offline --output pose_benchmark/results/pilot_h_50_of_1000
python -m pose_benchmark.benchmark run --images 1000 --models vitpose-plus-h-256 --offline --output pose_benchmark/results/h_only_1000
```

如果下载中断，重跑第一条会复用完整分片并续传未完成的文件。若本机配置的代理端口未启动，下载器会尝试直接连接公开权重站点，不修改系统代理配置。权重位于 `weights/vitpose-plus-h-256/`，model.onnx和它引用的参数文件应保存在同一个目录。

运行所有11个模型仍使用 `python -m pose_benchmark.benchmark run --images 1000 --offline` 或根目录的一键CMD。新版本默认选择独立的 `_with_h` 输出目录，保留旧10模型结果，避免将程序变更前后的签名混用。

```bat
python -m pose_benchmark.benchmark run --images 1000 --pilot 50 --offline
```

pilot 会利用实际目标人体数外推处理时间，计入模型加载、首次 GPU 执行、预热和评测，并给出余量区间；下载权重时间单独计算。首次 CUDA/cuDNN 调用可能明显慢于稳定推理，估算没有简单地用单次前向延迟乘图片数。

其他示例：

```bat
python -m pose_benchmark.benchmark check
python -m pose_benchmark.benchmark prepare --images 1000
python -m pose_benchmark.benchmark run --images 1000 --models rtmpose-m-256 vitpose-plus-b-256 --offline
python -m pose_benchmark.benchmark run --images 1500 --offline
python -m pose_benchmark.benchmark run --images 1000 --device cpu --output pose_benchmark/results/cpu_1000 --offline
python -m pose_benchmark.benchmark download
```

`--images` 是独立图片数，不是人体框数量。换成700或1500张会产生各自的固定采样文件。`--offline` 让缺少权重时直接报错；去掉它后程序可从登记的公开来源下载，支持临时断线重试与下载断点续传。

模型、缓存、结果均在 D 盘项目目录下；程序配置了项目内的 CUDA、Matplotlib 与临时缓存，不要求改变全局环境。

## 开发验证

```bat
python -m unittest discover -s pose_benchmark/tests -v
```

覆盖裁剪坐标、SimCC 原图还原、UDP 亚像素高斯峰、遮挡/未标注点掩码，以及完美关键点预测应取得 COCO AP 满分的独立校验。除此以外，还必须运行真实模型，检查 CUDA profiling、骨架图和小样本分数。

## 完整1000张结果与分析报告

用户已完成全部11模型的1000张运行，原始结果在 `results/benchmark_1000_with_h/`。随后按同一2833个人体、30584个已标注点复算指标并核查计时、权重和CUDA记录，11模型均通过，原始结果未修改。

完整交付报告：[Markdown](../output/pdf/COCO1000_RTMPose_ViTPose实验报告.md) / [PDF](../output/pdf/COCO1000_RTMPose_ViTPose实验报告.pdf)。包含实际部署参数量、输入输出尺寸、6组图、全部指标定义、成对抽样区间和候选分析；不能将上方开发pilot数字当成完整结果。
