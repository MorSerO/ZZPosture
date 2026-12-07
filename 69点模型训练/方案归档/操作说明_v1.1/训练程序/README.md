# 正姿69点训练程序

日期：2026-11-13。

支持单独训练flash，完全不依赖max。两档共用网络结构、69点语义、数据接口、分阶段训练与可靠性流程。

完整操作步骤在[操作指南](docs/OPERATIONS.md)。先安装环境、准备标注清单并建立索引，再启动阶段；不要直接运行所有长周期任务。

现已另行准备`pose69-ready-data.zip`，按[现成资料上传步骤](docs/READY_DATA.md)上传、解压并执行`bash prepare_ready_data.sh`即可完成资料校验与固定索引。模型权重只提供云端下载命令，不包含在这两个包中。

```bash
bash setup_env.sh student
.venv/bin/python train.py check --model flash --backward
```

数据准备完成后，可用`bash run_flash_preview.sh`完成短程flash试训、验证和导出。正式阶段使用`bash run_stage.sh flash 阶段名`；换成max仅在你主动训练max时执行。

默认工作目录`work/`，管理上限40GiB。固定下载文件为`work/downloads/flash-latest.zip`；完整续训文件为`work/artifacts/flash/resume/last.pt`。环境和外部原始数据不包含在该工作目录配额中。

代码已通过缩小网络的完整流程及流式数据测试。完整尺寸仅完成结构核对，4090D的完整训练、实际显存及收敛效果仍需在服务器验收。包内不含训练数据、教师权重或已训练学生模型。
