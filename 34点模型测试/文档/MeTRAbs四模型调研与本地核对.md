# MeTRAbs四模型调研与本地核对

日期：2026-11-08。范围为本机Metrabs目录中的四个原始包和已采集GPA1000张子集。本文区分原论文方法、作者发布说明、本地静态事实和仍待运行的事项。

## 1. 模型身份与方法

本次对应作者的WACV2023多数据集发布版本，模型名含`28ds`。它在MeTRAbs方法上研究多种骨架定义之间的知识共享，以几何约束的自编码器桥接不同点位布局，输出可选择的目标骨架。四版采用EfficientNetV2骨干，容量和裁剪分辨率不同。

- [WACV2023论文](https://arxiv.org/abs/2212.14474)：Learning 3D Human Pose Estimation from Dozens of Datasets using a Geometry-Aware Autoencoder to Bridge Between Skeleton Formats。
- [作者发布模型列表](https://istvansarandi.com/dozens/)，列出S256、S384、L384、XL384和`gpa_34`等输出方案。
- [MeTRAbs原始方法](https://arxiv.org/abs/2007.07227)：Metric-Scale Truncation-Robust Heatmaps for Absolute 3D Human Pose Estimation。
- [EfficientNetV2骨干研究](https://arxiv.org/abs/2104.00298)。
- [官方代码](https://github.com/isarandi/metrabs)和[导出API](https://github.com/isarandi/metrabs/blob/master/docs/API.md)。

本项目的推理链为RGB图像与相机参数、给定人体框、作者API的几何裁剪与图像处理、姿态网络、目标骨架输出、还原相机空间3D与输入图像2D。模型原始包也包含YOLOv4检测器，但本对照调用`estimate_poses`，由共同参考框替代检测，避免检测差异进入比较。

不能把这四个发布版本直接当作严格控制训练预算的架构消融：S256文件名有1600k，其他是800k；实际训练采样与配比未由本项目重训核实。

## 2. 本地包与规格

| ID | 骨干 | 姿态裁剪输入 | 姿态子树浮点变量M | 其中可训练浮点变量M | 整包浮点变量M，含检测器 | 压缩包字节 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| metrabs-s-256 | EfficientNetV2-S | 256×256 | 26.730 | 26.576 | 91.159 | 344182487 |
| metrabs-s-384 | EfficientNetV2-S | 384×384 | 26.730 | 26.576 | 91.159 | 344181307 |
| metrabs-l-384 | EfficientNetV2-L | 384×384 | 124.145 | 123.633 | 188.575 | 708332780 |
| metrabs-xl-384 | EfficientNetV2-XL | 384×384 | 214.014 | 213.237 | 278.444 | 1042587216 |

M=百万。以上从SavedObjectGraph中变量形状和dtype静态计数，按对象ID去重，分`crop_model`与`detector`可达子树；浮点总量含非训练统计量，不能用文件体积反推。检测器四包均约64.429M浮点元素，本协议不执行检测器，却仍需加载完整包；因此文件和显存成本不能只按姿态子树解释。数字是本项目部署包口径，不宣称等同论文中其他统计口径。

压缩原件约2.27GiB，安全解压文件合计4167926647字节（约3.88GiB），两者均保留。不是重新下载了更大的GPA。

四包本地SHA256锁定值：

| 模型 | SHA256 |
| --- | --- |
| S256 | 9b0fed64d1e121962ebce97ef55a53d8a29567ac7ae3ec3f475f0432763e3164 |
| S384 | a1c5d020911b62598131a42c6a550aaa96abb346b43b4a341d9977942525dc4e |
| L384 | fa31b5b043f227588c3d224e56db89307d021bfbbb52e36028919f90e1f96c89 |
| XL384 | 6777372ced557de4c0cbf2075cbd5047b01e2547338a763aea5d99e38e7823f6 |

这些是本地内容指纹；原文件名和字节数与此前官方入口记录相符，不等于已取得并比对作者额外发布的官方摘要。

## 3. 已核实的导出格式

四包都是扁平TensorFlow SavedModel，包内根目录直接是`saved_model.pb`和`variables/variables.data-00000-of-00001`、`variables.index`。没有另一个以模型名称命名的顶层目录，程序不靠猜测拼接加载路径。

四包记录的导出框架均为TensorFlow2.10.0。完整静态算子扫描没有发现Addons/Resampler等自定义warp算子或外置`.so/.dll`，因此本项目不盲目安装整套旧训练环境。这里的结论仅是静态事实，WSL2中TensorFlow2.21.0的真实加载和执行仍需环境安装后的预检。

`estimate_poses`的输入约定：RGB `uint8[H,W,3]`，框`float32[N,4]`（xywh），真实相机矩阵`float32[3,3]`，以及显式设置的单增强、畸变和外参等参数。API的2D输出位于输入裁剪图片像素空间，3D输出在本协议的相机空间，采用来源协议的毫米单位。

程序运行时读取模型的`per_skeleton_joint_names['gpa_34']`，逐名称映射到GPA顺序。仅显式允许已知`_gpa`别名；未知点、重复别名或缺点会失败，不按索引硬猜。

另对四个解压检查点做只读字符串载荷核对，均发现预期的34个`_gpa`点名；记录在`实验程序/joint_name_payload_probe.json`。这只佐证命名词表，不代替TensorFlow读取原生输出顺序及真实推理验收。

## 4. 精度与增强的特别说明

外部API的RGB输入是uint8、相机矩阵是float32；作者的姿态裁剪调用含float16输入，变量本身主要为float32。因此本次按原包混合精度执行，关闭TF32，但不写成“全链路FP32”。

统一`num_aug=1`、`internal_batch_size=1`、`antialias_factor=1`、`average_aug=true`。按[官方单点linspace实现](https://github.com/isarandi/metrabs/blob/master/metrabs_tf/tfu.py)与[多人物调用路径](https://github.com/isarandi/metrabs/blob/master/metrabs_tf/multiperson/multiperson_model.py)，单增强路径仍保留固定图像变换，源码的gamma区间中点为0.8、scale单点为1.05，旋转中点0、不翻转；不能称完全无增强，也不能与其他后端的纯前向数字直接混排。

## 5. 数据与结论边界

GPA子集1000张源图均256×256，384输入是由作者API再采样，不提供原生384细节。它是相机均衡的便利子集，四模型共享，但不是全局均匀随机标准集。

GPA34含多段躯干、颈、锁骨等动捕骨架点，不是COCO17加17；没有独立精确耳屏、C7等项目目标参考。此轮对齐评定位和计算成本，不把输出坐标当健康分数。

## 6. 实际核查状态

- 原包哈希、逐成员哈希、导出签名和算子静态核对完成，原包未改。
- 四包已安全解压到`模型/tensorflow/<model_id>`，全部成员按静态清单校验，目录含`_prepared.json`锁定记录。
- 数据读取/名称映射/指标/归档的离线测试已实现；实际WSL2 GPU和模型预检尚待安装环境。
- 没有声称已经获得四模型的GPA准确率、GPU速度、显存峰值或实测全量耗时。

完整机器记录为`实验程序/model_inventory.json`和`models.json`；对应准备与静态核查已有独立实验目录，后续所有真实模型执行继续按新run目录留档。

2026-11-08补记：原生运行路线核查曾在临时工具环境用TensorFlow2.15.1加载S256并冻结姿态裁剪图；两个探针均完成，没有GPA推理成绩或GPU验证，也未形成可用的ONNX转换程序。用户最终保留WSL2 GPU，临时环境与可重建图缓存已清理，核查记录保留在对应实验目录。


## 2026-11-08 实际运行后的状态补充

用户已执行正式1000张，以上“未运行”条目为初次调研时的历史状态。四模型预测完整，PCK@0.05依次为93.785%、93.706%、94.803%、95.476%，全部主要数值已独立复算。原整轮仍因GPU逐算子证据为空而failed，不能据此宣称正式GPU性能验收成功。详见[Markdown报告](</D:/Personal Documents/2026个人项目/34点模型测试/实验报告/20261108_full_gpu_001_分析001/GPA1000_MeTRAbs34实验报告.md>)及配套PDF、CSV和核查记录；没有重新运行模型或改原始结果。
