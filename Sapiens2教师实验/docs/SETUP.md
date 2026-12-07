# 环境、模型与数据来源

日期：2026-11-12。

## 1. 选择云镜像

当前按Linux与单卡4090D设计，未确认用户具体发行版；优先使用平台提供的Python3.10—3.12、可见NVIDIA GPU的镜像。4090D实际总显存、空闲显存和计算能力在`check`输出中记录，不以型号名称代替资源检查。

运行前在服务器执行`nvidia-smi`确认设备可见即可，不把整份系统输出上传进实验记录。推荐主机内存32GB以上，可用磁盘50—60GB。环境和缓存、模型及结果默认都放在解压目录；如需数据盘，直接把整个实验目录解压到该盘。

## 2. 安装

根目录`bash setup_env.sh`即为推荐方式。内部使用独立venv与固定核心版本：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
```

脚本还检查依赖兼容和真实CUDA注意力：query头32、kv头32/16、token数3081、head_dim76，以预先检验5B路径。默认BF16与融合SDPA；若显存不足或融合核不支持则明确失败，先根据日志处理，不自动降低模型版本。安装依据：[PyTorch固定版本说明](https://pytorch.org/get-started/previous-versions/)、[Transformers Sapiens2接口](https://huggingface.co/docs/transformers/v5.12.0/en/model_doc/sapiens2)。

不需要额外安装MMPose/MMCV或编译FlashAttention；使用固定版本Transformers的官方Sapiens2实现。GPU驱动由云平台提供，pip安装CUDA版PyTorch自带相应运行库，不要求为本程序另装完整开发工具包。

本机CPU测试环境只用随机初始化的小网络核对同一套接口；其CPU包不在云端ZIP中，不作为5B运行证据。

## 3. 下载模型

入口：[官方Sapiens2-5B姿态仓库](https://huggingface.co/facebook/sapiens2-pose-5b)。使用308点姿态权重，输入1024×768。

固定revision：`ada1f29aa1fd454ca28665c700923a0101b6b24f`。

程序仅获取以下文件：

| 文件 | 大小 | 用途 |
| --- | ---: | --- |
| model.safetensors | 20480899148字节，约20.48GB | HF兼容姿态权重 |
| config.json | 22055字节 | 5B网络/308输出配置 |
| preprocessor_config.json | 476字节 | 原生1K预处理 |

模型文件SHA256：`b4848da8691c72e14d3ff71319f077363107129bf4128019eb39d072129b2a52`。两配置摘要和大小也锁定在`schema/model_download.json`。

先阅读[原许可](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md)。这是自定义许可，包含对生物特征处理、敏感信息推断等用途的具体限制；研究用途不自动免除条件，需按自己的具体用途核对适用范围。程序不代用户接受条款，本交付包不重新分发权重或删改原许可。

推荐在云端运行`bash download_assets.sh`。若服务器无法访问HF，可在能访问的设备上用同一程序下载并校验，将`assets/models/sapiens2-5b`目录上传到服务器相同位置；不要把另一种格式权重改名冒充已锁文件，也不修改摘要来绕过检查。需要账号访问时通过`HF_TOKEN`等库支持方式提供凭据，不写入设置或实验日志。

## 4. 数据怎么取得

推荐ZIP已含固定1000张图片，原图片合计163479265字节，无需完整COCO归档。来自之前133点正式实验，样本ID/顺序、人体ID和参考点都可追溯。准备时逐图核验原哈希、检查元数据清理前后解码像素一致；本次没有修改原图或原实验。

小ZIP不含图片时，`download_assets.sh`按固定文件名访问官方单图服务器，仅获取1000张所需文件，逐一核对源哈希和分发哈希。不会完整下载COCO压缩包；图片下载与5B权重下载分别留有完整性检查。

数据来源：[COCO](https://cocodataset.org/#download)、[WholeBody标注格式](https://github.com/jin-s13/COCO-WholeBody/blob/master/data_format.md)。标注及图片沿用各自使用条件；这份子集并不是Sapiens2作者的308点专有测试集。

## 5. 新增点有哪些其他数据

本节仅为研究入口。用户已决定本轮不使用新数据集，以下数据没有纳入下载脚本或评测流程；当前使用原69目标和已保存的COCO样本。

- [WFLW](https://github.com/wywu/LAB)：98点面部人工标注，作者仓库保留图像和标注入口；旧介绍页本轮失效。
- [LaPa](https://github.com/jd-opensource/lapa-dataset)：106点面部标注及面部分割。
- [iBUG Ears](https://ibug.doc.ic.ac.uk/resources/ibug-ears/)：55点耳部人工标注，包含耳屏；按其访问与再分发条件使用。
- [OpenEDS](https://arxiv.org/abs/1905.03702)：眼部分割参考，需处理分割派生定义与成像差异。
- [Goliath官方资料](https://github.com/facebookresearch/goliath/blob/main/DATASHEET.md)：可申请多视角与关键点资产；尚未核实等于Sapiens2论文的308点新测试集。

上述来源都不直接等于完整308点GT，本次程序不声称已包含其数据适配器。需要专项验证时，先建立严格/近似/分割派生/无对应的逐点映射，再另建实验，不把教师自标或68点插值当作独立真值。
