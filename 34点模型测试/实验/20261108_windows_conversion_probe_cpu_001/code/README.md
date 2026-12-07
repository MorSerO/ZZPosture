# MeTRAbs GPA34一键对照程序

日期：2026-11-08。数据和四个模型已在本机；本程序使用本地文件，不自动下载替代权重。默认完整实验为1000张、四模型独立进程串行运行。

## 先看两份说明

- [虚拟环境与依赖安装](</D:/Personal Documents/2026个人项目/34点模型测试/文档/MeTRAbs环境安装说明.md>)。
- [与既有COCO实验的指标对应](</D:/Personal Documents/2026个人项目/34点模型测试/文档/与既有COCO实验的指标对应.md>)，包括主指标和10部位/34关节表。

当前已完成四包哈希与安全解压、数据与签名静态核查，以及19项离线测试。**尚未安装TensorFlow，也未实际加载四模型推理；没有实测GPU分数、速度或全量耗时。**

## 推荐启动顺序

在`34点模型测试`目录内：

1. `静态检查.cmd`：无需TensorFlow，使用现有pose-bench解释器核对数据与原始模型包。
2. 按安装说明创建独立环境，核对`运行设置.json`中的解释器路径。
3. `检查环境.cmd`：默认WSL2 GPU，验证TensorFlow与真实卷积；仅列出GPU不算通过。
4. `预检5张.cmd`：每相机固定1张，四模型验证加载、点序、坐标、输出及GPU卷积节点证据。
5. `试跑50张.cmd`：每相机10张，获得实测小样本时间及全量估计。
6. `启动实验.cmd`：固定1000张四模型完整对照。

Windows原生CPU路线依次用`检查CPU环境.cmd`、`CPU预检5张.cmd`、`启动CPU实验.cmd`。GPU请求失败不会偷偷改CPU；CPU结果另存。

其他入口：`准备本地模型.cmd`只校验与安全解压资产，当前四包已准备；`离线测试.cmd`只运行代码/指标测试，不是模型推理。

## 核心指标

主表按旧实验格式输出`pck_bboxdiag_005_pct`、`pck_bboxdiag_010_pct`、`mean_error_px`、`normalized_mean_error`、`mean_pose_pipeline_ms`、`p95_pose_pipeline_ms`和人体/秒。

GPA没有同类COCO人工框，使用34点紧框作为参考尺度；外部传入框扩1.25倍，归一化仍用未扩框。AP/OKS缺乏可直接继承的GPA34标准参数，明确留空。没有单独暴露的纯网络前向时间也留空，不用整个API耗时冒充。3D根点/绝对/PA指标另外展示。

原包内部混合精度和单增强路径均保留，关闭TF32。源图256×256，384输入是再采样。不同数据集的原始分数不直接排名。

## 每次运行会保存

```text
实验/<run_id>/
├─ status.json、config.json、command.txt
├─ code/、code_hashes.json                  本轮代码与依赖文件快照
├─ inputs/                                数据、模型指纹与实际样本/框/相机
├─ entries/                               各模型有效配置
├─ logs/                                  诊断和实际重计算节点设备证据
├─ models/<model_id>/
│  ├─ environment.json、joint_mapping.json
│  ├─ predictions.jsonl、predictions.npz    原生及GPA对齐后的原始坐标
│  ├─ per_instance.csv、per_joint.csv、per_body_part.csv
│  ├─ result.json、acceptance.json          计算状态与实验验收分开
│  └─ visualizations/                      绿=参考点，橙=预测点
├─ summary.csv、summary.json、report.md
├─ body_parts_comparison.csv、body_parts_pck05_wide.csv
├─ joints_comparison.csv、joints_pck05_wide.csv
├─ accuracy_speed.png、body_part_accuracy.png、joint_accuracy.png
├─ runtime_estimate.json
└─ checksums.json
```

每次双击有单独`启动记录`；每次程序执行自动分配新的run_id，不覆盖旧结果。中断/失败保留已取得预测、有效参数及诊断。只有所有目标模型都完成且通过验收，整轮才标为完成；进行中的部分结果会显示待执行模型。

## 命令行与故障定位

在相应环境中，从本目录运行：

```text
python -m metrabs_bench.benchmark static
python -m metrabs_bench.benchmark prepare
python -m metrabs_bench.benchmark check --device cpu
python -m metrabs_bench.benchmark run --stage smoke --device cpu --models metrabs-s-256
python -m metrabs_bench.benchmark run --stage pilot --device gpu
python -m metrabs_bench.benchmark run --stage full --device gpu
```

WSL命令行可从34点根目录用`bash run_benchmark.sh /mnt/d/conda_envs/metrabs-gpu/bin/python run --stage smoke --device gpu`，脚本会在启动Python前补充环境内的NVIDIA库/编译器查找路径。

若缺环境，先按安装文档完成，不能把静态检查当推理通过。若模型包、解压内容或数据哈希变化，先核对来源，不自动覆盖旧资产。若GPU设备证据不足，保留失败记录，不能直接把该速度写成已验证GPU结果。
