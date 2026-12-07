# 正姿69点本机训练

本目录与云端 `~/pose69-training` 平行。学生源码与云端发行版一致，独立使用 `work/`。训练标签已从 `本地教师标注` 建立一致快照；程序复用该目录的 WSL 学生环境和原索引图片。

Windows PowerShell 快速检查命令：

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain ready
if ($LASTEXITCODE -eq 0) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain check
}
```

首次从头训练可用 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain pretrain`。其余阶段的训练、验收、续训和日志命令见[完整手册第22节](../69点模型训练/完整训练操作手册.md#22-本机并行训练)。

`work/local_data_preparation.json` 保存标签快照覆盖信息。运行日志、断点和导出文件分别在 `work/runs/flash/`、`work/artifacts/flash/` 与 `work/downloads/`。

## 接续已导入的云端预训练

当前本机 flash 的滚动断点从云端第 5200 步导入，位于第二轮已落盘的第 1280 个人体。导入收据在 `work/artifacts/flash/cloud_resume_receipt.json`。原本机第 1 步及当时的源码和配置归档在 `_patch_backups/cloud-pretrain-step-5200/`。本次沿用云端每轮固定 64 个人体的验证口径。

先执行 `progress pretrain` 看进度。训练运行期间可以用 `logs pretrain` 查看；工作区空闲后执行 `resume pretrain` 接当前本机的滚动断点。

```powershell
$localTrain = 'D:\Personal Documents\2026个人项目\本地训练\run_local.ps1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain progress pretrain
```

本机保留 2 GiB 剩余磁盘空间，写入新检查点时另需约 0.68 GiB 暂存。本次将训练图片缓存上限设为 0.5 GiB，为滚动保存留出空间。查看实际训练时，以 `Recovery checkpoint saved` 里的 `step` 为已落盘步数。

本机预训练、真值锚定、蒸馏和定位精调支持 `-BatchSize`。本机 8 GiB 显存实测建议预训练用 32、定位阶段用 16。自动调整梯度累积，使每次优化器更新保持 64 人体。工作区空闲时，可用 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File $localTrain resume pretrain -BatchSize 32` 换档续训，省略参数则沿用最近保存的档位。显存实测、WSL 命令和各档推荐见[完整手册第22.6节](../69点模型训练/完整训练操作手册.md#226-本机-flash-批次与显存)。

## 本机盘内直读图库

全流程所需 **100,743 张**公开原图（COCO-WholeBody 56,599 张 + Open Images V7 44,144 张，共 21.83 GiB）已下载校验到本目录 `local_images/`，连同既有 30,000 张本地 GPA 原图及 `work/data/index.sqlite` 内全部 GT 与五教师标签，所有训练、验证、校准与测试步骤均已改为直接从本地盘内读取（0 网页请求，缺图直接报错，不写滚动图片缓存）。所有 `run_local.ps1` / `run_local.sh` 命令格式不变，可通过原有 `resume` 命令直接接续现有断点。详见[完整手册第22.7节](../69点模型训练/完整训练操作手册.md#227-本机盘内直读图库)。
