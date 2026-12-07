# RTMPose 与 ViTPose 对照实验依赖环境

日期：2026-10-30。目标平台：Windows x86-64，NVIDIA GeForce RTX 5060 Laptop GPU，约 8 GB 显存。用户已完成 D 盘环境安装，后续已通过真实 GPU 卷积及11个模型（含ViTPose++-H）的小样本运行验收。本文保留 D 盘创建步骤；当前直接使用 `D:\conda_envs\pose-bench\python.exe` 即可，无需重复安装。助手没有清理 C 盘旧环境。

## 本轮环境方案

使用 Conda 建立 Python 3.11 隔离环境，在其中通过 pip 安装 ONNX Runtime GPU 和 COCO 评测依赖。后续程序将为 RTMPose 和 ViTPose 分别实现输入预处理、输出解码与原图坐标还原，使用对应的 ONNX 权重在同一后端推理，再统一评测 COCO 17 点。

本地源码并非同一代依赖：ViTPose 的 `mmpose/__init__.py` 明确限制 MMCV 1.3.8–1.5.0，README 还使用 PyTorch 1.9.0 和 timm 0.4.9；RTMPose 的示例使用新一代 OpenMMLab 依赖。因此，本轮先建立统一推理环境，不把两份源码的整套训练依赖混装。

ONNX 是保存网络计算图和权重的格式。采用它会改变模型加载与执行方式，不要求改换模型架构；具体 checkpoint、关键点定义及导出配置仍要逐一核对。当前目录没有发现 `.pth`、`.pt` 或 `.onnx` 权重，环境安装后还需要准备权重，不能将“代码目录存在”等同于“模型已就绪”。

尤其需要区分 ViTPose 与 ViTPose++：部分现成 ONNX 模型库提供的是 ViTPose++，后续不能静默当成原始 ViTPose 进行实验。模型准备阶段将明确记录版本、来源与哈希，必要时安排导出和结果校验。

## 安装步骤

以下命令在 **Windows 的 Miniconda Prompt（cmd）** 中逐条执行，使用绝对文件路径，不要求切换工作目录。其中 `set` 和 `if not exist` 是 cmd 写法。若上一条安装命令仍在运行，先按 Ctrl+C 并等待返回提示符，再开始以下步骤。

1. 退出当前环境，并将本次安装的缓存和临时文件放到 D 盘：

```bat
conda deactivate
if not exist "D:\pose_tmp" mkdir "D:\pose_tmp"
set "CONDA_PKGS_DIRS=D:\conda_pkgs"
set "PIP_CACHE_DIR=D:\pip_cache"
set "TEMP=D:\pose_tmp"
set "TMP=D:\pose_tmp"
```

环境目录使用 `D:\conda_envs\pose-bench`，Conda 下载缓存为 `D:\conda_pkgs`，pip 缓存为 `D:\pip_cache`，安装临时目录为 `D:\pose_tmp`。Conda 和 pip 会创建各自所需的缓存目录。

2. 在明确的 D 盘路径创建并激活环境：

```bat
conda create --prefix D:\conda_envs\pose-bench python=3.11 pip -y --override-channels -c conda-forge
conda activate D:\conda_envs\pose-bench
```

这里仅使用 conda-forge 创建该环境。`--override-channels` 使本次命令不读取配置中的其他下载源，可避免当前默认 Anaconda channels 因尚未接受服务条款而触发的 `CondaToSNonInteractiveError`；它不修改全局下载源配置，也不代替用户接受任何条款。参考 [Conda create 参数说明](https://docs.conda.io/projects/conda/en/latest/commands/create.html)。

`--prefix` 指定环境的实际安装位置，之后请按完整路径激活，避免与 C 盘同名环境混淆。环境和 Conda 缓存同在 D 盘，也便于使用硬链接节省空间。[Conda 自定义存储位置说明](https://docs.conda.io/projects/conda/en/latest/user-guide/configuration/custom-env-and-pkg-locations.html)。

3. 将缓存设置保存在这个环境中，使今后每次激活时生效：

```bat
conda env config vars set --prefix D:\conda_envs\pose-bench CONDA_PKGS_DIRS=D:\conda_pkgs PIP_CACHE_DIR=D:\pip_cache TEMP=D:\pose_tmp TMP=D:\pose_tmp
conda deactivate
conda activate D:\conda_envs\pose-bench
```

这些设置关联到 D 盘的实验环境，不更改全局 TEMP 或其他环境的配置。[Conda 环境变量说明](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#setting-environment-variables)。

4. 确认解释器位置并更新安装工具：

```shell
python -c "import sys; print(sys.executable); print(sys.version)"
python -m pip install --upgrade pip setuptools wheel
```

解释器路径应为 `D:\conda_envs\pose-bench\python.exe`，版本应为 Python 3.11.x。

5. 安装实验依赖：

```shell
python -m pip install -r "D:\Personal Documents\2026个人项目\requirements-pose-bench.txt"
```

主要依赖的职责：

| 依赖 | 用途 |
| --- | --- |
| onnxruntime-gpu 1.26.0 | 统一使用 CPU/CUDA 执行 ONNX 模型 |
| cuda、cudnn extras | 随 pip 安装匹配系列的 NVIDIA 运行库 |
| onnx 1.19.1 | 检查模型结构，支持后续执行验证 |
| pycocotools 2.0.11 | 读取 COCO 真值并计算标准关键点指标 |
| NumPy、OpenCV、SciPy | 图像裁剪、仿射变换、数组计算和关键点解码 |
| pandas、matplotlib、tqdm、PyYAML、requests | 汇总表、图表、进度、配置和下载 |

选定的 ONNX Runtime 1.26.0 有 Windows Python 3.11 预编译包。官方兼容表将 1.21–1.26 系列列为 CUDA 12.8 / cuDNN 9.x 构建；本机驱动查询正常，但实际 GPU 执行仍需后续验收。[GPU 兼容与 DLL 加载说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)、[1.26.0 发布包](https://pypi.org/project/onnxruntime-gpu/1.26.0/)。

这里安装的是所需运行库，首轮使用预导出的模型时不要求另行安装完整 CUDA 开发工具链。该环境也不要求先安装 PyTorch、MMCV、MMPose、MMDetection 或 rtmlib。后续若确实需要自行导出模型或训练，再按实际需要单独配置。

不要额外安装 CPU 分发包 `onnxruntime`；它与 `onnxruntime-gpu` 提供同名 Python 模块。也不要在这个环境中直接运行两份源码的完整 requirements 安装命令，以免混入冲突依赖。

## 安装后的检查

先检查依赖一致性：

```shell
python -m pip check
```

正常应输出 `No broken requirements found.`。

再检查图像、COCO 和 ONNX 包能否导入：

```shell
python -c "import sys, numpy, cv2, onnx; from pycocotools.coco import COCO; from pycocotools.cocoeval import COCOeval; print('Python:', sys.version); print('NumPy:', numpy.__version__); print('OpenCV:', cv2.__version__); print('ONNX:', onnx.__version__); print('COCO imports OK')"
```

然后预加载 NVIDIA pip 包中的 DLL，并检查 CUDA 后端是否存在：

```shell
python -c "import onnxruntime as ort; ort.preload_dlls(directory=''); print('ORT:', ort.__version__); print('Providers:', ort.get_available_providers()); assert 'CUDAExecutionProvider' in ort.get_available_providers()"
```

输出应包含 `ORT: 1.26.0` 和 `CUDAExecutionProvider`，并且不应出现缺少 CUDA/cuDNN DLL 的报错。官方支持通过 `preload_dlls(directory='')` 搜索 NVIDIA site-packages 中的运行库，参见上面的 GPU 文档。

列出 CUDA 后端只是初步检查，不能单独证明算子或完整模型已在 GPU 上正确执行。下一阶段将在实际环境中运行 GPU 算子和模型，并检查执行记录，随后再开始计时与精度评测。

确认存储位置：

```bat
python -c "import sys,site,tempfile; print('Python:',sys.executable); print('Packages:',site.getsitepackages()); print('Temp:',tempfile.gettempdir())"
python -m pip cache dir
conda config --show pkgs_dirs
```

Python、site-packages、临时目录、pip 缓存和 Conda 包缓存的上述路径都应指向 D 盘。今后使用本项目时先执行 `conda activate D:\conda_envs\pose-bench`。Conda 管理器本身和少量系统配置仍可留在原位置；本方案把实验的主要新增占用放到 D 盘。

## 原有 C 盘环境

本轮检查到旧环境为 `C:\Users\<USER>\.conda\envs\pose-bench`，已经安装部分依赖，尚未完整。上述步骤创建独立的 D 盘环境，原 C 盘环境和缓存不会因此自动释放。

先完成 D 盘环境安装，并确认解释器位置和依赖检查通过，再清理旧环境；不要直接拖动或复制整个环境目录代替 Conda 创建。若确认旧环境无需保留，可在 D 盘环境激活时，使用明确路径移除旧的实验环境：

```bat
conda env remove --prefix "C:\Users\<USER>\.conda\envs\pose-bench"
```

这条命令仅用于清理上述旧实验环境，不是删除 Miniconda 安装目录。旧的 C 盘下载缓存需另外检查后再清理，本轮没有执行任何清理。

## 环境完成后的工作

用户完成安装后，提供最后几条检查命令的结果。后续再编写完整实验程序，内容包括模型权重准备与登记、COCO 标注驱动的人体裁剪、两类模型解码、原图坐标还原、统一关键点格式、COCO 指标、耗时统计、逐样本结果和骨架可视化。

当前实际数据路径：

```text
图片：D:\Personal Documents\2026个人项目\已有模型测试\COCO2017\val2017\val2017
标注：D:\Personal Documents\2026个人项目\已有模型测试\COCO2017\annotations_trainval2017\annotations\person_keypoints_val2017.json
```

本文仅提供 D 盘环境步骤，没有执行安装、迁移或清理，也没有创建完整实验程序。
