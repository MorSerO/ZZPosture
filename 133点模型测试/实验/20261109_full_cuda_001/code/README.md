# COCO-WholeBody133 benchmark

独立的Windows ONNX Runtime GPU对照实验程序。用户入口及环境步骤见上级`文档/133点环境配置与一键实验.md`，通常直接双击上级`启动实验.cmd`。

## 命令行

Miniconda Prompt / CMD：

```bat
cd /d "D:\Personal Documents\2026个人项目\133点模型测试\实验程序"
D:\conda_envs\pose-bench\python.exe -B -m wholebody_bench.benchmark check
D:\conda_envs\pose-bench\python.exe -B -m wholebody_bench.benchmark static
D:\conda_envs\pose-bench\python.exe -B -m wholebody_bench.benchmark run --stage smoke
D:\conda_envs\pose-bench\python.exe -B -m wholebody_bench.benchmark run --stage pilot
D:\conda_envs\pose-bench\python.exe -B -m wholebody_bench.benchmark run --stage full
D:\conda_envs\pose-bench\python.exe -B -m unittest discover -s tests -v
```

`smoke/pilot/full`分别为固定前5/50/1000张。可加`--models dwpose-m-256 rtmw-l-256`选定模型、`--warmup 50 --threads 4 --visualizations 4`调整运行设置；筛选后的实验仍另建编号。图片清单不依据模型表现改变。

## 代码职责

| 文件 | 职责 |
| --- | --- |
| benchmark.py | 全套依赖和资产核查、真实GPU卷积、运行快照、逐模型子进程、整轮验收 |
| worker.py | 每模型实际推理、逐条预测留存、计时、图示、完整性和AP |
| inference.py | SimCC及标准热图/四分之一格偏移，兼容开发UDP/DARK复算，133点原图还原和GPU验收 |
| data_metrics.py | 封存子集、部位valid与v>0掩码、PCK/EPE/NME/OKS及逐点表 |
| ap_metrics.py、official_cocoeval.py | 作者WholeBody正式AP适配，使用既有pycocotools后端 |
| runtime.py、dependencies.py | D盘DLL/缓存、依赖检查、真实GPU探针和必要环境信息 |
| reporting.py、io_utils.py | 汇总CSV/MD/三类图、粗略估时、唯一编号、快照与SHA256 |
| models.json | 8模型的图身份、输入尺寸、浮点量与明确预处理配置 |

只有全部目标annotation ID、完整133点和GPU重计算证据齐备才完成。失败记录保留；不将缺失部位写成0分，不按预测响应排除难点。无检测器、测试增强或额外NMS；GT框条件下的AP须注明条件。

每次实验保留可执行源码快照和输入/权重摘要，实际运行该快照。输出路径在上级`实验/`。原始预测JSONL和压缩NPZ支持不运行模型的独立复算；原始网络响应只保存首样本，限制空间占用。

测试包含完整参考掩码与实际固定分母、错误/缺失预测拒绝、133点坐标反变换、标准热图与MMPose参考逐坐标核对、开发UDP/DARK、RGB、空/CPU重算子证据拒绝、六组完美预测AP=100、作者参考实现和标准COCO17精度张量对照，以及中文空格路径CMD日志入口。来源与许可见`third_party/`。
