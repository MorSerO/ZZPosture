# 本地与云端教师标注协作指南

日期：2026-11-15。当前配方v0.3，程序补丁five-teacher-full-labels-001。

2026-11-16供图修复：image-digest-retry-001。暂时摘要错误或HTTP半包会有限重试；原图SHA不变的内容才可继续。持续不匹配会记录样本号/期望和收到的摘要，留待补并继续其余样本，最终未补齐仍不算完整。本机已安装时重开原教师入口即可；云端可单独上传pose69-image-digest-fix.zip，在train.py同层解压并用.venv/bin/python -B apply_image_digest_fix.py安装。无需重装环境或重建索引，不用关闭原图校验。

**本轮改为每个家族一个版本，共5个教师。本机运行其中4个，Sapiens2-5B在云端。你已完成的DWPose-L384面部标签继续复用。**

**直接复制命令：[第9节各教师完整命令](#9-各教师本地与云端完整命令)。** 本地命令在Windows PowerShell执行，云端命令在Bash执行。

## 1. 当前5个教师

| 教师ID | 输入高×宽 | 原生输出 | 主教师点数 | 跨家族复核点数 | 本机 |
| --- | --- | --- | ---: | ---: | --- |
| `dwpose-l-384` | 384×288 | 133点 | 38 | 0 | 可运行 |
| `rtmw-l-384` | 384×288 | 133点 | 0 | 52 | 可运行 |
| `vitpose-plus-h-133` | 256×192 | 133点 | 12 | 5 | 可运行 |
| `sapiens2-5b` | 1024×768 | 308点 | 11 | 4 | 云端运行 |
| `metrabs-xl-384` | 384×384 | 34点 | 8 | 0 | 可运行 |

型号选择限定在本轮已有、核验过的候选：DWPose-L、RTMW-L384、ViTPose++-H、Sapiens2-5B、MeTRAbs-XL。旧RTMW-L256、ViTPose++-L、MeTRAbs-S/L退出活动配方，不再作为必跑模型。原权重/旧实验不删除。

69点=身体17＋足6＋面38＋躯干/头颈8。面部38点保留DWPose及其原点位映射；躯干8点全部交给MeTRAbs-XL，同一家族不再额外跑S/L复核。其他点在保留的模型中使用原逐点结果筛选，跨家族复核可复用同一模型输出。新五教师组合尚未测得整体收益，不宣称超过旧组合。

完整目标点表在`schemas/target69.json`，逐点主/复核分配在`schemas/teacher_plan.json`。没有独立复核来源的GPA8不伪造第二个教师。

## 2. 图片标注不要求已有骨架或相机内参

教师标注的输入由流程读取图片及清单里现成的人体框，不要求输入关键点真值。已有真实相机内参时使用原值；没有时，MeTRAbs调用不传intrinsic_matrix，使用作者API默认55度视场角先验，仍输出二维GPA骨架。这里的骨架名称决定输出点的语义，不是对输入图片原有标注的要求。

这次已删除“无内参就写空记录”的分支。每个在用教师都必须为完整331506个人体训练记录实际生成所分配的坐标；约120814张不同图片，同一图片可有多个人。没有内参不再导致跳过。损坏/不可达输入仍进入待补或真实失败，不用空坐标凑完成。

相机来源另存teacher_camera_sources：provided_intrinsics或default_fov_prior（55度）。这是假设条件下的教师二维预测，不是人工真值，也不把估计相机条件下的3D尺度当真实测量。后续有真值的精调、误差监督与校准仍只使用真实参考。

接口依据：[MeTRAbs API](https://github.com/isarandi/metrabs/blob/master/docs/API.md)。已用真实GPA图片的有/无内参路径和普通COCO图片无内参路径验证输出，不提供关节点真值给模型；这只验证功能，不代表新场景精度已通过。

## 3. 本机目录与直接启动

独立目录：`D:\Personal Documents\2026个人项目\本地教师标注`。已有ONNX和学生环境继续使用，MeTRAbs沿用现有WSL环境。不重新下载模型或图库。模型/GPA图片继续引用原实验目录，正式结果保存本目录work。

助手替换本机程序后，直接双击保留的start_dwpose-l-384.cmd、start_rtmw-l-384.cmd、start_vitpose-plus-h-133.cmd或start_metrabs-xl-384.cmd。只选一个；DWPose已完整时无需重算。也可复制第9节的PowerShell命令。

## 4. 即时保存、暂停、恢复与真实计数

协调入口每完成一次预测立即提交，SQLite FULL同步。pause_teacher.cmd请求安全暂停，等待TEACHER PAUSE CONFIRMED后再关闭；再次启动相同教师自动跳过有效坐标，不需要resume。正在进行的一次预测可能重算。日志查看用view_logs.cmd，退出查看器不会停止后台任务。

completed与valid_coordinate_records只累计已有真实坐标的记录；new_labels是本轮新预测，cached_labels是复用的有效预测。MeTRAbs另列provided_camera_labels与assumed_camera_labels。旧空记录绝不按缓存命中或已完成预测计数。输出有坐标仍是伪标签，不能据此宣称预测正确。

## 5. 云端恢复环境与一次性升级

### 5.1 重新连接或重启后激活原环境

在云服务器终端先进入原来包含`train.py`的`pose69-training`目录。若项目位于自己的主目录，可以复制：

```bash
cd ~/pose69-training
```

然后直接复制这两句，激活原Conda前缀环境并检查解释器版本：

```bash
conda activate "$PWD/.venv"
.venv/bin/python --version
```

应显示Python3.11。`$PWD`代表当前项目目录，因此须先进入原目录。Conda前缀环境可能没有`.venv/bin/activate`，不因缺少该脚本而重建环境。这里仅激活已有环境，不重新安装依赖或重建标签索引。

激活后，从第9节选择关机/暂停前的同一个教师启动块继续，程序会复用已经提交的标签。各启动块仍显式使用`.venv/bin/python`，因此也可以不激活而直接运行。

### 5.2 首次升级五教师程序

先停止正在执行的旧任务。上传`pose69-five-teachers-full-labels.zip`到原train.py同层，在原目录执行：

```bash
unzip -o pose69-five-teachers-full-labels.zip
.venv/bin/python -B apply_five_teacher_fix.py
```

看到FIVE TEACHER PATCH APPLIED; SELF-TEST PASSED或重复安装ALREADY后，按第9节选择教师。Conda前缀环境无需source activate，始终直接用.venv/bin/python；如需手动激活，在原项目目录执行conda activate "$PWD/.venv"。不重新建环境或样本索引。

升级会先将旧配方不兼容/退役的教师结果完整归档到work/migrations/five-teacher-001_编号/legacy_teacher_bank.sqlite，验证行数与DWPose字节摘要后才从活动库移出。DWPose原映射与已有坐标逐字节保留；其他未完成旧配方结果有原件归档，新配方需重新生成完整目标列。不要把旧空行当成可用伪标签导入。

本机已由助手替换时，不要重复安装云端包。原work/data/index.sqlite、原始图像、教师权重、已有学生文件均不清空。旧日志/源码备份留存。若已有学生阶段，教师配方与源码已改变，不强行跨版本resume。

## 6. 本地与云端标签协作

按教师分工，例如云端负责已完成的DWPose和5B，本机完成其他3个教师。两边可同时跑不同教师，各写自己的数据库；同一教师接力时先导入对方已有标签，避免重复计算后浮点数冲突。

每个教师导出/导入命令已在第9节固定好ID和路径。先暂停该侧并确认退出，再导出outgoing里的教师.pose69.sqlite及同名.sqlite.json两个文件；两者一起传到接收端work/exchange/incoming后再导入。

合并核对文件SHA、全部样本/划分/框/真值/内参、原图SHA、点位映射和模型版本；相同坐标去重，冲突整次回滚。新MeTRAbs包必须包含无内参假设来源，不接收旧空标记来凑完整。旧DWPose包在映射/数据身份一致时仍可使用。

转交来源与实际源码快照留档。每个教师的teacher_complete:true只在全部人体记录均有有效坐标时成立，不等同某一次部分导入state:complete。所有5教师完整后再冻结标签库开始学生训练。

**本地任务每条写本机磁盘，云端任务每条写云盘；云端结果导出下载后才是本机备份，不自动实时回传。** 复制数据库前暂停，保留整个data目录及可能存在的WAL，不只热复制主sqlite。

## 7. 保存路径

| 路径 | 内容 |
| --- | --- |
| work/data/index.sqlite | 活动标签、样本与相机假设来源 |
| work/runs/shared | 实际标注/暂停/导入导出的日志和源码快照 |
| work/migrations | 旧配方数据原件与迁移摘要，保留 |
| work/exchange/incoming、outgoing | 接收/发送的标签包及SHA |
| work/artifacts/flash、max | 学生best、滚动last与校准 |

## 8. 学生训练

**五位教师已完成时**，使用《完整训练操作手册》第9.1节。把 `pose69-training-handoff.zip` 与 `pose69-local-teacher-labels.zip` 上传到原训练目录，按手册核验云端已有标签并导入本机的 MeTRAbs 和 ViTPose++-H。看到 `STUDENT DATA READY` 后，按该手册第7节和第10节启动 flash。未完成标签的工作区继续按第9节的单教师命令准备。

仍使用原完整flash/max同族模型、分阶段50/5/30/20/30轮和全量验证。模型参数、输入分辨率及样本清单不因本次修复改变；教师bank改为5个且必须全图真实预测。完整操作见69点模型训练/完整训练操作手册.md。

本机学生环境与完整flash一次合成GPU更新已验收，正式batch8/长程训练仍需实际检查，max优先云端。教师标签逐条保存与学生滚动checkpoint是不同机制。

GPA8伪标签现在可以覆盖无标注图片，但这不会凭空生成误差训练/校准所需的真实参考；此前独立GPA8质量/校准数据尚未补齐的边界继续保留。

## 9. 各教师本地与云端完整命令

以下各块已固定教师ID和文件名。选择要做的那个教师即可，不要把5个启动块同时执行。正式启动均不带probe或样本上限；再次执行相同启动块就是续跑，会复用已保存标签。DWPose已完成则无需再启动，直接保留或导出。

本地代码块使用完整脚本路径并给当前子进程设置执行策略，无需预先切目录或激活环境。云端启动块以`~/pose69-training`为原项目目录；如果实际路径不同，应先按第5.1节定位并修改该块的第一行。

云端一组命令会把“准备当前教师权重→标注”全部放到后台，写同一份追加日志。出现后台PID只表示任务已启动，具体进展看日志。末尾tail按Ctrl+C只退出查看器，不停止后台教师。服务器关机后，需要再次执行相同代码块。

日志里的任务退出提示出现后，tail仍可能停留等待新日志，这是查看器的正常行为。按Ctrl+C退出查看，再执行该教师的完整性检查；确认通过后再导出或切换任务。

导出和导入代码块在该侧任务结束或暂停确认后使用。传输时必须将`.pose69.sqlite`和同名`.pose69.sqlite.json`两个文件一起放到接收端`work/exchange/incoming/`，然后执行接收端导入命令。

| 模型 | 直接跳转 |
| --- | --- |
| DWPose-L384 | [dwpose-l-384](#91-dwpose-l-384) |
| RTMW-L384 | [rtmw-l-384](#92-rtmw-l-384) |
| ViTPose++-H133 | [vitpose-plus-h-133](#93-vitpose-plus-h-133) |
| MeTRAbs-XL384 | [metrabs-xl-384](#94-metrabs-xl-384) |
| Sapiens2-5B | [sapiens2-5b](#95-sapiens2-5b) |

### 9.0 通用暂停与查看

本地暂停（任意PowerShell窗口，等待TEACHER PAUSE CONFIRMED）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action pause
```

本地查看进度和实时日志（日志查看用Ctrl+C退出）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action status
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action logs
```

云端暂停并查看已保存记录：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py pause
  .venv/bin/python -B teacher_coop.py status
fi
```

暂停针对已进入标注的任务；若日志仍在下载权重，等待下载结束进入标注后再使用暂停命令。导入/导出前以实际暂停确认和工作锁释放为准。

云端首次接收标签包前建立目录：

```bash
if cd ~/pose69-training; then
  mkdir -p work/exchange/incoming
fi
```

任一教师完成后，可复制其小节中的完整性检查。若提示尚未完成或teacher_complete:false，继续同一教师；若提示模型/数据身份或文件校验不一致，保留输出并核对，不覆盖旧数据。

### 9.1 dwpose-l-384

模型：DWPose-L384。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher dwpose-l-384
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_dwpose-l-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher dwpose-l-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher dwpose-l-384
' >> launch_dwpose-l-384.log 2>&1 &
  tail -n 40 -f launch_dwpose-l-384.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `dwpose-l-384.pose69.sqlite`
- `dwpose-l-384.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher dwpose-l-384
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher dwpose-l-384 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\dwpose-l-384.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/dwpose-l-384.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher dwpose-l-384
fi
```

### 9.2 rtmw-l-384

模型：RTMW-L384。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher rtmw-l-384
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_rtmw-l-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher rtmw-l-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher rtmw-l-384
' >> launch_rtmw-l-384.log 2>&1 &
  tail -n 40 -f launch_rtmw-l-384.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `rtmw-l-384.pose69.sqlite`
- `rtmw-l-384.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher rtmw-l-384
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher rtmw-l-384 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\rtmw-l-384.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/rtmw-l-384.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher rtmw-l-384
fi
```

### 9.3 vitpose-plus-h-133

模型：ViTPose++-H133。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher vitpose-plus-h-133
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_vitpose-plus-h-133.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher vitpose-plus-h-133 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher vitpose-plus-h-133
' >> launch_vitpose-plus-h-133.log 2>&1 &
  tail -n 40 -f launch_vitpose-plus-h-133.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `vitpose-plus-h-133.pose69.sqlite`
- `vitpose-plus-h-133.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher vitpose-plus-h-133
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher vitpose-plus-h-133 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\vitpose-plus-h-133.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/vitpose-plus-h-133.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher vitpose-plus-h-133
fi
```

### 9.4 metrabs-xl-384

模型：MeTRAbs-XL384。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher metrabs-xl-384
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_metrabs-xl-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher metrabs-xl-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher metrabs-xl-384
' >> launch_metrabs-xl-384.log 2>&1 &
  tail -n 40 -f launch_metrabs-xl-384.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `metrabs-xl-384.pose69.sqlite`
- `metrabs-xl-384.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher metrabs-xl-384
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher metrabs-xl-384 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\metrabs-xl-384.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/metrabs-xl-384.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher metrabs-xl-384
fi
```

### 9.5 sapiens2-5b

模型：Sapiens2-5B。

本机不启动5B。它由云端标注，本机使用本节下方的导入命令接收标签；不提供会触发本机加载5B的启动命令。

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_sapiens2-5b.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher sapiens2-5b --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher sapiens2-5b
' >> launch_sapiens2-5b.log 2>&1 &
  tail -n 40 -f launch_sapiens2-5b.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `sapiens2-5b.pose69.sqlite`
- `sapiens2-5b.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher sapiens2-5b
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher sapiens2-5b --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\sapiens2-5b.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/sapiens2-5b.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher sapiens2-5b
fi
```


5个教师结果合并后，云端检查完整教师库：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teachers
fi
```

本地查看各教师已保存记录（5B导入后也会显示）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action status
```
