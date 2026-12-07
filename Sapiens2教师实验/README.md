# Sapiens2-5B云端教师实验

日期：2026-11-12。目标设备：单卡4090D。沿用原69点目标表，运行已有5B姿态权重，评测可对齐点并导出69点格式教师缓存；308点原始输出仅作溯源保存。

当前结果：用户已完成云端5/50/1000三阶段，回收归档及独立复算通过。报告入口为[Markdown实验报告](实验报告/2026-11-12_full_001_分析001/Sapiens2-5B_COCO1000实验报告.md)和[PDF实验报告](实验报告/2026-11-12_full_001_分析001/Sapiens2-5B_COCO1000实验报告.pdf)。原始文件在`实验/2026-11-12_云端回收001/runs/`，原压缩包和`launch.log`保留。公共23点PCK91.252%，足PCK93.775%；旧模型速度只作独立硬件上的历史参考。下面的安装与启动说明仍供复用。

## 先看交付内容

- `release/sapiens2-cloud-experiment.zip`：推荐上传包，含程序、固定1000张COCO图片、对应参考和8个旧模型的公共点预测缓存。
- `release/sapiens2-cloud-code-only.zip`：不含图片的小包，云端可按固定清单逐张下载；标签与旧预测仍在包内。
- 两个包都不含20.48GB权重和本机Python环境。模型在云端下载，避免本机大文件占用。
- 精确计分范围为身体17＋足6，共23点、2803人体、37425有效参考点。完整308点保存，但不伪造无真值的308点准确率或133点全身AP。

用户最新决定：**本轮不增加数据集，只使用原69点基线中的点。** 原69定义不改。Sapiens2能按当前保守方案导出其中23个严格公共点和18个面部名义对应锚点；后者单列为候选误差、需看预检图确认。剩余28项保留缺失，其中有GPA8个本模型不提供的骨架节点。不是已实现完整69点模型；没有用新308定义替换原点表。

开发阶段本机仅做离线与随机小网络接口验证；随后用户已在云端完成5B的真实CUDA执行和正式实验。本轮本机只复算保存预测并重解码首样本热图，没有运行5B网络。

## 云端三步

使用Linux镜像，Python3.10—3.12。建议主机内存32GB以上、可用磁盘至少50GB，60GB更方便容纳环境和缓存。实际GPU显存由程序读取，以BF16、batch=1和SDPA为默认；不承诺未实测的峰值。

上传推荐ZIP后，在服务器解压并进入目录：

```bash
unzip sapiens2-cloud-experiment.zip
cd sapiens2-cloud
bash setup_env.sh
bash download_assets.sh
bash run_all.sh
```

`setup_env.sh`创建独立`.venv`，安装PyTorch2.9.1/CUDA12.8、Torchvision0.24.1及固定评测依赖，并先检查真实GPU与5B所需注意力形状。它不更换系统驱动；驱动由云平台提供。若`python3`不是目标解释器，可先设`PYTHON_BIN=/path/to/python3.11`再执行脚本。

`download_assets.sh`校验已有图片并仅补缺失图片，模型只下载`model.safetensors`及两配置。不会请求另一份`sapiens2_5b_pose.safetensors`，也不会整仓下载41GB。

`run_all.sh`依次运行5张预检、50张pilot、1000张正式实验。每阶段分目录归档，发生错误停止后续阶段；不会把部分预测计成完整成功。pilot会输出同设备/精度下的正式模型部分耗时估计，加载、评分和保存另计。

## 保持任务运行与看日志

担心SSH断开，可在进入目录后使用：

```bash
nohup bash run_all.sh > launch.log 2>&1 &
```

重新连接后，在同目录执行：

```bash
bash watch_logs.sh
```

它跟随最新的控制器/阶段日志，覆盖启动检查并自动切换新阶段。也可查看入口输出：

```bash
tail -n 80 -f launch.log
```

程序会明确记录校验、模型加载、GPU证据、预热和图片/人体进度。长时间加载或哈希校验有持续提示；只用日期和相对耗时记录，不采集无关客户端信息。

## 单独运行或恢复

```bash
export PYTHONPATH="$PWD/code"
.venv/bin/python -m sapiens2_bench check
.venv/bin/python -m sapiens2_bench verify-data
.venv/bin/python -m sapiens2_bench run --images 5 --warmup 5 --stage manual_probe
.venv/bin/python -m sapiens2_bench run --images 1000 --warmup 50 --stage full
```

显式使用FP16或允许SDPA自行选核的备选配置：

```bash
.venv/bin/python -m sapiens2_bench check --config settings_fp16.json
bash run_all.sh --config settings_fp16.json
```

若只有融合注意力预检不通过，可用`settings_sdpa_auto.json`单独检查；该设置允许数学注意力，显存/耗时可能更高，不能视为相同计算配置。程序不自动换小模型、量化或CPU，不静默改变协议。

恢复已留档的同配置运行，始终另建目录，示例中的旧编号需替换为实际值：

```bash
.venv/bin/python -m sapiens2_bench run --images 1000 --warmup 50 --stage resumed --resume-from runs/YYYY-MM-DD_full_001
```

来源需有完整性清单，且模型/图片/点表/代码/精度/flip和运行环境签名一致；原目录不改。恢复报告注明复用人体数量，本次墙钟不冒充从头完整运行耗时。

## 结果在哪里

正式阶段路径由末尾日志打印，通常为`runs/YYYY-MM-DD_full_001`一类编号，重复运行自动递增。

- `report.md`、准确性对照图、逐点热力图和延迟图。
- `accuracy_comparison.csv`、`per_part.csv`、`per_joint.csv`、逐人体表及身体/足AP。
- `predictions308.jsonl/.npz`：全部人体的308点坐标和原始响应；`keypoints308.json`提供实际索引。
- `predictions69.jsonl/.npz`、`target69_alignment.json`、69点逐点对照表/热力图：只按原69个ID组织。无可靠对应点为null/NaN并带映射掩码；18个面部候选单列，不混作严格主指标。
- `alignment_checks/`：最多5张已有GT的面部叠加放大图，绿色为原参考，蓝色为候选锚点，用来核查映射；放大不增加实际图像信息。
- `teacher_cache.json`、首样本热图/叠加图、模型和数据身份、实际参数量与峰值显存。
- 真实GPU重计算证据、环境白名单、源码快照、日志、失败记录及SHA256清单。

旧模型只读取已保存坐标重新评分，没有在4090D重跑。准确性可按公共点同图比较；旧GPU/ORT/FP32速度与新GPU/PyTorch/BF16速度不直接排名。308点响应也不是已校准的正确概率或位置范围。

## 数据边界与后续专项数据

本次固定1000图已经用于验证与教师选型，后续学生训练请另用训练划分生成教师标签，保留独立测试。本轮按用户决定不增加新数据。既有COCO可提供69目标中的身体/足/面61点的部分参考；GPA8点在这批图中没有真值，也不由Sapiens2补造。其他专项数据只保留研究入口，未纳入当前实验。

来源、安装细节和指标定义见`docs/SETUP.md`与`docs/PROTOCOL.md`。新专项数据本轮没有自动下载。
