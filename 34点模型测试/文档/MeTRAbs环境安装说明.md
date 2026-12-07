# MeTRAbs虚拟环境与依赖安装说明

日期：2026-11-08。当前方案按用户最终决定统一为 **WSL2 GPU**。

四个本地模型都是TensorFlow SavedModel，直接用作者导出的推理API，采用Python3.11、TensorFlow2.21.0和NumPy1.26.4。Windows侧可以双击项目的CMD入口，由启动器调用WSL2中的独立Conda环境。本次核对已发现WSL中的Python3.11解释器存在，但NumPy、Pillow、Matplotlib、TensorFlow和NVIDIA运行库尚未装入该环境。可直接按[依赖补装与实时日志](</D:/Personal Documents/2026个人项目/34点模型测试/文档/依赖补装与实时日志.md>)补装，不必重建已有环境；之后通过真实卷积和四模型预检。

## 1. 为什么采用这条路线

当前四包无需格式转换或换用其他检查点，即可沿原API进行点序与坐标验收。TensorFlow官方说明原生Windows的CUDA支持止于2.10；WSL2可使用新版TensorFlow CUDA，因此本项目保留这条直接加载路线。[TensorFlow官方安装说明](https://www.tensorflow.org/install/pip)

本方案只安装一套独立的MeTRAbs GPU推理环境，不改已有`pose-bench`。WSL虚拟磁盘、环境、缓存和临时文件均按下文安排在D盘。[TensorFlow2.21.0官方包](https://pypi.org/project/tensorflow/2.21.0/)

## 2. WSL2 GPU准备

先在PowerShell查看：

```powershell
wsl --status
wsl --list --verbose
```

需要使用WSL2。已有安装时保留原配置，不执行删除或重建。如果当前命令因权限或系统访问限制失败，先在普通桌面终端重试；不能据此断言机器没有安装WSL。

若确实尚未安装，可按[Microsoft官方WSL命令说明](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)进行安装。支持`--location`选项的版本可将发行版数据设在D盘，例如在管理员终端执行：

```powershell
wsl --install --distribution Ubuntu --location D:\WSL\MeTRAbs --no-launch
```

如当前WSL不支持该选项，先按官方说明更新，再确认`wsl --help`中的可用参数。安装步骤可能需要重启和首次用户初始化；本轮未执行这些系统操作。

把Python环境放D盘，并不等于WSL自身虚拟磁盘也已放D盘。首次准备时分别核对这两项，避免C盘继续增加大文件。

GPU使用Windows侧已有的NVIDIA驱动。WSL中不安装Linux显示驱动、`cuda-drivers`或`nvidia-open`包；官方说明WSL通过宿主驱动提供CUDA接口。[NVIDIA官方指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

在WSL终端运行：

```bash
nvidia-smi
```

能列出GPU是必要条件，仍需后续真实执行检查。

## 3. 在WSL内部创建Linux Conda环境

Windows Conda与Linux Conda是两套工具。下面命令在WSL终端执行，不能把Windows环境复制给Linux直接使用。

若WSL中已有Linux Conda，直接用该Conda创建新环境。若尚无，可从[Miniconda官方入口](https://www.anaconda.com/docs/getting-started/miniconda/install)取得Linux x86_64安装器。以下为D盘安装示例：

```bash
mkdir -p /mnt/d/pose_tmp_linux /mnt/d/conda_pkgs_linux /mnt/d/pip_cache_linux
curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /mnt/d/pose_tmp_linux/miniconda-linux.sh
bash /mnt/d/pose_tmp_linux/miniconda-linux.sh -b -p /mnt/d/miniconda3-linux
source /mnt/d/miniconda3-linux/etc/profile.d/conda.sh

export CONDA_PKGS_DIRS=/mnt/d/conda_pkgs_linux
export PIP_CACHE_DIR=/mnt/d/pip_cache_linux
export TMPDIR=/mnt/d/pose_tmp_linux
conda create --prefix /mnt/d/conda_envs/metrabs-gpu --override-channels -c conda-forge python=3.11 pip -y
conda activate /mnt/d/conda_envs/metrabs-gpu
cd "/mnt/d/Personal Documents/2026个人项目/34点模型测试"
python -m pip install --no-cache-dir -r 实验程序/requirements-gpu.txt
python -m pip check
```

如`/mnt/d`上的环境安装遇到符号链接或执行权限问题，可改在已经存放于D盘的WSL虚拟磁盘内部创建Linux环境，并把`运行设置.json`中的WSL解释器路径更新为实际路径。不要用Windows的`python.exe`替代Linux环境里的`bin/python`。

GPU依赖使用官方`tensorflow[and-cuda]==2.21.0`方案，由pip安装配套NVIDIA库。不要再把旧环境的Windows DLL路径加入Linux库路径，也不要手工锁到官方依赖范围的最低CUDA/cuDNN版本。[TensorFlow安装说明](https://www.tensorflow.org/install/pip)

## 4. RTX5060的真实执行验收

官方维护记录表明TensorFlow2.21.0已包含原有`sm_120`相关PTX/HANDLE问题的修复；仍有库查找、编译器选择及具体模型运行条件需要检查。这不是本机四模型已通过GPU验收的证据。[官方问题与维护者说明](https://github.com/tensorflow/tensorflow/issues/97387)

安装后先运行项目的`检查环境.cmd`，再运行`预检5张.cmd`。程序应同时检查真实卷积执行、模型输出、点位映射以及重计算节点的设备，不能仅凭`list_physical_devices`的结果记录为GPU。

如果报缺少NVIDIA共享库，可在已激活的WSL环境中临时补充库与编译器查找路径，然后重新预检：

```bash
NVIDIA_PIP_ROOT="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')"
NVIDIA_LIBS="$(python -c 'import glob,sysconfig; print(":".join(glob.glob(sysconfig.get_path("purelib") + "/nvidia/*/lib")))')"
export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${NVIDIA_PIP_ROOT}/cuda_nvcc/bin:${PATH}"
```

首次编译/执行可能明显慢于后续稳定推理，应单独留档；不要用冷启动耗时充当稳定平均速度。GPU预检未通过时，保留失败记录并修正环境，不静默改成CPU继续计为GPU实验。

TensorFlow2.22.0候选版本另有CUDA13构建和`compute_120`支持，但属于另一条版本路线。本项目默认不混装测试版，也不推荐未核实的第三方wheel。[官方候选版本说明](https://github.com/tensorflow/tensorflow/releases/tag/v2.22.0-rc0)

## 5. 本次推理依赖范围

程序使用`tf.saved_model.load`加载本地模型。独立SavedModel推理不要求安装整个MeTRAbs训练仓库的完整环境，也不需要为了加载本地文件再安装TensorFlow Hub或`tf_keras`。

四个本地包的完整静态检查均未发现必须依赖TensorFlow Addons自定义warp算子的证据。静态算子检查不等于完成推理验收。若后续报告缺失算子，应保存具体算子名并核查，不能盲目混装历史训练依赖。

作者的训练环境文件使用Python3.9和TensorFlow2.12，但那是完整训练工程的依赖集合，不是本项目新的四模型推理锁定文件。[作者训练环境](https://github.com/isarandi/metrabs/blob/master/environment.yml)

TF2.16以后默认Keras3；只有另行使用旧式Hub/KerasLayer方案才需要处理对应兼容层。本项目直接SavedModel加载方案不增加该分支。[Keras官方兼容说明](https://keras.io/getting_started/)、[TensorFlow Hub发布说明](https://github.com/tensorflow/hub/releases)

## 6. 安装后的一键入口

确认`运行设置.json`中的WSL解释器路径与实际一致：

```text
WSL2 GPU：/mnt/d/conda_envs/metrabs-gpu/bin/python
```

依次双击`检查环境.cmd` → `预检5张.cmd` → `试跑50张.cmd` → `启动实验.cmd`。各阶段通过后再继续；50张阶段生成1000张耗时估算。启动器会先核对本地模型包和解压文件。

每次实际运行的环境、有效配置、样本清单、模型内容指纹、原始预测、计时和失败状态应保存到独立实验目录。安装依赖完成本身不代表四模型对照已经运行完成。

`静态检查.cmd`、`准备本地模型.cmd`、`离线测试.cmd`仍使用已有Windows解释器，只核对资产或代码，不执行MeTRAbs模型，也不需要另建推理环境。

## 7. 本次缺包与实时查看

2026-11-08两份原检查日志均报NumPy缺失；已只读核对实际WSL解释器，确认另外缺Pillow、Matplotlib、TensorFlow及NVIDIA运行库包。依赖清单原本已包含四个核心包和and-cuda，本次未加装额外框架。用文档中的完整requirements安装命令把依赖装到同一个Linux解释器。

GPU启动已加入纯标准库预检，能一次列出缺包/版本问题并记录；它通过后才进入真实GPU检查。实验开始后可双击项目里的`查看实时日志.cmd`，或看主窗口。详细步骤见补装与日志说明。
