# 本地与云端教师标注协作指南

日期：2026-11-14。适用：teacher-cooperation-001，完整69点教师方案v0.2。

本地独立目录：`D:\Personal Documents\2026个人项目\本地教师标注`。它保存独立的配置、索引、标注、日志、传输包及后续学生训练产物；原实验目录和云端成果不覆盖。默认本地worker-a、云端worker-b，这只是任务编号。

本机统一用WSL GPU执行，Windows可以双击CMD入口或在PowerShell选择教师。本机复用现有8份教师权重和GPA训练图片，不重新下载它们；Sapiens2-5B在本机入口禁用，交给云端。

**需要直接复制操作时，跳到[第9节：各教师的完整命令](#9-各教师本地与云端完整命令)。每个模型都已写出本地启动、云端后台启动/续跑，以及双向导出、导入的完整代码块，无需手动替换模型ID。** 本地代码块复制到Windows PowerShell，云端代码块复制到服务器Bash终端；同一台机器一次只启动一个教师。

## 1. 完整教师列表

输入尺寸均按高×宽。原生输出点数与写入本项目的点数不同：程序只保存69点方案里分配给该教师的主/复核点，但仍执行原完整模型。

| 教师ID（启动命令填写这一列） | 输入尺寸 | 原生点数 | 主教师点数 / 复核点数 | 主要职责 | 本机 |
| --- | --- | ---: | ---: | --- | --- |
| `dwpose-l-384` | 384×288 | 133 | 38 / 0 | 面部38点 | 可选 |
| `rtmw-l-256` | 256×192 | 133 | 1 / 0 | 身体C2 | 可选 |
| `rtmw-l-384` | 384×288 | 133 | 0 / 43 | 身体、足和面部的指定复核点 | 可选 |
| `vitpose-plus-l-133` | 256×192 | 133 | 5 / 8 | 身体C4/C7/C11/C12/C15及指定复核 | 可选 |
| `vitpose-plus-h-133` | 256×192 | 133 | 8 / 6 | 身体C0/C1/C3/C5/C6/C8/C9/C14及指定复核 | 可选 |
| `metrabs-s-384` | 384×384 | GPA34 | 1 / 0 | G7头顶 | 可选 |
| `metrabs-l-384` | 384×384 | GPA34 | 1 / 7 | G6头部及GPA指定复核 | 可选 |
| `metrabs-xl-384` | 384×384 | GPA34 | 6 / 1 | G0–G5骨盆/分段躯干/颈部，G6复核 | 可选 |
| `sapiens2-5b` | 1024×768 | 308 | 9 / 4 | C10/C13/C16、足6点及指定复核 | 云端运行 |

主教师点数共69；每个目标点还有指定复核教师。完整逐点关系在`schemas/teacher_plan.json`，目标69点语义在`schemas/target69.json`。所有教师在云端也可以单独选择运行。

这是当前在用的9教师列表；旧基线中的S256等未入选模型不自动加入本轮任务。

公共点教师每次正式覆盖331506个人体训练记录，并不是331506张独立照片；训练池约120814张不同图片。三个MeTRAbs主要对3万条有真实相机内参的GPA记录预测，其他301506条保留缺监督标记，不伪造GPA8点。

可随时查看机器可读列表：

```powershell
.\local_teacher.ps1 -Action list
```

## 2. 本机准备了什么

- 正式输出：本目录`work/`，默认完整配置60GiB，缓存子限额保持原设置；环境和引用的原始资料另计。
- 已有教师权重：引用原项目`133点模型测试/模型/`及`34点模型测试/模型/tensorflow/`，不复制大文件。
- GPA图片：引用`69点模型训练/训练程序/work/datasets/gpa_train/`；每张有固定SHA校验。
- 三份完整清单：`work/manifests/`；COCO和Open Images清单及原始标注优先通过同盘硬链接复用，GPA清单仅重写本机物理路径。
- 本机固定索引：`work/data/index.sqlite`，完整379813条，训练角色331506条。初次构建未完成时不要启动教师。
- ONNX：本目录新建`.envs/onnx`，通过只读基础包复用已有环境；MeTRAbs复用`/mnt/d/conda_envs/metrabs-gpu/bin/python`并补齐动态库搜索路径。
- 学生训练：独立`.venv`和完整flash/max程序。教师标注与学生训练分开启动，不会因为准备目录而自动开始正式训练。

不要移动或修改被引用的原始模型、图片和清单。若另行搬迁，先重新登记文件路径、核对摘要；不要直接改数据库指纹。

运行验收保存在本目录`.qa/`及原项目`69点模型训练/验收记录/teacher_collaboration_001/`。单样本检查不等于33万条完整验收，也不等于本机完整学生训练显存已通过。

本次准备验收：完整379813条本机索引已建立，并与原资料逐项语义摘要一致；8个本机教师各1张真实GPA训练图调用成功，5个ONNX教师重计算GPU检查通过，3个MeTRAbs在GPU可见且指定GPU上下文下输出成功（未补做算子级TF追踪或稳态速度测试）。新学生环境已安装，完整384×288、59925491参数flash通过batch1合成前向/反向/一次更新。未开始正式标签或真实学生训练，也未验收正式batch8的长程显存。5B未加载到本机。

## 3. 本机选择一个教师

最直接：双击本目录相应`start_教师ID.cmd`，例如`start_rtmw-l-256.cmd`。没有5B双击入口。

或打开PowerShell，先执行：

```powershell
Set-Location -LiteralPath 'D:\Personal Documents\2026个人项目\本地教师标注'
Set-ExecutionPolicy -Scope Process Bypass
```

然后选择**一个**教师启动完整标注：

```powershell
.\local_teacher.ps1 -Action run -Teacher rtmw-l-256
```

第9节已逐个列出完整教师命令，可以直接复制对应代码块。下面仅示例不同选择：

```powershell
.\local_teacher.ps1 -Action run -Teacher vitpose-plus-h-133
.\local_teacher.ps1 -Action run -Teacher metrabs-xl-384
```

上面是不同选择的例子，不要同时执行。单卡同一工作目录只允许一个标签/训练/导入导出任务，锁会拒绝并发修改。

需要重建依赖时，使用本目录自己的入口，不向旧环境安装：

```powershell
.\local_teacher.ps1 -Action setup
.\local_teacher.ps1 -Action prepare
```

已准备好的环境、完整索引不需要反复执行。`prepare`只检查或创建索引，不清空已有标签；发现未完成的初次索引会报错而不是当成准备成功。

## 4. 实时保存、暂停和恢复

通过`teacher_coop.py run`或本机上述入口运行时，每完成一次真正的人体预测，就提交一条标签，并启用SQLite `FULL`同步。标签在**执行该任务的机器**的`work/data/index.sqlite`及其WAL中，不等整轮结束才保存。

本机另开PowerShell，在本目录执行，或双击`pause_teacher.cmd`：

```powershell
.\local_teacher.ps1 -Action pause
```

等出现`TEACHER PAUSE CONFIRMED`。它只向本工作目录当前教师发送文件暂停请求，等待当前计算/输入读取收尾，不结束其他Python项目。普通直连下载可以取消，当前模型调用或代理请求可能还需等待；没有确认退出前不要导入/导出或启动另一个教师。

恢复直接执行原命令：

```powershell
.\local_teacher.ps1 -Action run -Teacher rtmw-l-256
```

不需要额外resume参数。`cached_labels`表示已保存而跳过的记录，`new_labels`表示这次新生成的记录。暂停后的运行有新的日志和源码快照，旧记录保留。

关闭窗口或异常退出后，已提交条目仍可恢复；正在进行的一次预测可能重算。无相机内参的廉价缺监督标记可批量提交，恢复时重新登记不涉及重跑GPU预测。单独的`best`或学生checkpoint不是教师标签，不能替代数据库。硬件损坏仍需备份。

查看当前进度：

```powershell
.\local_teacher.ps1 -Action status
.\local_teacher.ps1 -Action logs
```

`logs`退出查看用Ctrl+C，只关闭查看器。真实日志和每次运行的配置/源码快照在`work/runs/shared/`，每100条左右显示进度，但标签提交频率是每次预测一条。FULL同步更注重持久化，可能增加少量写入耗时。

## 5. 云端选择一个教师

### 5.1 进入原目录与确认环境

每次重新连接或服务器重启后，先在Bash中确认：

```bash
cd ~/pose69-training
.venv/bin/python --version
ls -lh work/data/index.sqlite
```

应能看到Python3.11和原数据库。若项目不在该默认目录，先通过文件面板进入原来包含train.py的目录。后续统一显式使用`.venv/bin/python`，无需激活。

若你希望手动激活，原手册的Conda路线使用以下命令：

```bash
conda activate "$PWD/.venv"
```

Conda前缀环境可能没有`.venv/bin/activate`，不因缺少该脚本而重建环境。下面的直接解释器命令适用于原Conda和普通venv两条路线。

### 5.2 首次安装协作补丁

先上传小包`69点模型训练/release/pose69-teacher-cooperation.zip`到云端train.py同层，停止旧任务后安装：

```bash
unzip -o pose69-teacher-cooperation.zip
.venv/bin/python -B stop_teacher_label.py --terminate
.venv/bin/python -B apply_teacher_cooperation.py
```

必须看到`COOPERATION PATCH APPLIED; SELF-TEST PASSED`或重复安装的ALREADY提示。补丁先备份，保留原数据库、配置、权重和环境；实际标签数由`Preserved label counts`核对。前置版本应已装大图缓存补丁，未知源码拒绝覆盖。

本次更新协作文档不需要重新安装已成功安装的补丁或环境。接下来直接使用第9节对应教师的代码块；其中先检查/准备单个权重，再完整标注，下载失败会停止，不继续误启动。

### 5.3 单教师启动、暂停与恢复的规则

不要再让旧`label_full_teachers.sh`自动把已分配本机的教师也跑一遍。改为明确选择一个ID；例如给云端5B：

```bash
.venv/bin/python -u -B cloud/download_teacher.py --teacher sapiens2-5b --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher sapiens2-5b
```

下载工具会校验/复用仍在缓存中的完整文件。缓存已回收时才重新取得所需文件。后台运行可用下面这一条替代前台run：

```bash
nohup .venv/bin/python -u -B teacher_coop.py run --teacher sapiens2-5b >> launch_sapiens2-5b.log 2>&1 &
tail -n 40 -f launch_sapiens2-5b.log
```

云端同样选择其他教师，例如：

```bash
.venv/bin/python -u -B cloud/download_teacher.py --teacher dwpose-l-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher dwpose-l-384
```

云端暂停、查看记录数、恢复：

```bash
.venv/bin/python -B teacher_coop.py pause
.venv/bin/python -B teacher_coop.py status
.venv/bin/python -u -B teacher_coop.py run --teacher sapiens2-5b
```

恢复命令要填刚才暂停的教师。协调入口每条预测提交，已有旧版标签仍复用。暂停返回码130会让串行脚本停下，避免暂停后自动启动下一教师。

## 6. 分工、导出和合并

建议按**教师**分工，例如云端继续已做一部分的DWPose并负责5B，本机负责其余教师；这里只是可调整的分工示例。两边可以同时跑不同教师，各写自己的数据库。

同一教师最好一次只由一边负责。接力同一教师时，先把已有部分标签传给下一边再继续，避免重复预测。同一记录在不同显卡/依赖上可能有小数差异，冲突会拒绝合并，不静默平均或覆盖。

### 6.1 本机 → 云端

先暂停本机任务并确认退出，再导出，例如：

```powershell
.\local_teacher.ps1 -Action export -Teacher rtmw-l-256
```

上传以下**两个文件**到云端`work/exchange/incoming/`；该目录不存在时自行新建：

```text
work/exchange/outgoing/rtmw-l-256.pose69.sqlite
work/exchange/outgoing/rtmw-l-256.pose69.sqlite.json
```

在云端没有标签/训练任务运行时导入：

```bash
.venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/rtmw-l-256.pose69.sqlite
.venv/bin/python -B teacher_coop.py status
```

`teacher_complete: true`表示该教师所需的全部训练记录已覆盖，`false`表示只导入了一部分，仍能继续标注。不要用导入任务的`state: complete`替代教师完整标记。

### 6.2 云端 → 本机

先暂停云端任务并确认退出，再导出，例如：

```bash
.venv/bin/python -B teacher_coop.py export --teacher sapiens2-5b --producer worker-b
```

把云端`work/exchange/outgoing/`里的`.pose69.sqlite`和对应`.sqlite.json`下载到本机本目录的`work/exchange/incoming/`，再执行：

```powershell
.\local_teacher.ps1 -Action import -InputFile '.\work\exchange\incoming\sapiens2-5b.pose69.sqlite'
.\local_teacher.ps1 -Action status
```

本机允许导入5B标签，但不会加载5B模型。其他教师的导出、导入和接力启动都已按ID展开在第9节，直接使用对应模型的代码块即可。

### 6.3 合并检查和来源

- 校验传输SHA、全部样本/划分/真值/人体框/内参、目标点表、原模型文件及点位映射；只有有固定源SHA的本地图片允许物理路径不同。
- 计算过坐标的原图摘要随标签传输；与接收端已见图片内容冲突会拒绝导入。导入后，后续教师和学生读取同一图片也要符合这份摘要，避免网址不变但图片内容变化后混用标签。没有进行模型预测的MeTRAbs缺内参空记录不强求原图下载。
- 对比逐条样本语义摘要，未满整池的标签不会误标完整；GPA未知内参条目只能是空监督。
- 原标签完全一致时去重；同ID内容冲突时整次事务回滚，已有数据保持。不要用旧的`train.py import-labels`替代本工具。
- 接收端为自己的物理数据路径保存等价的教师绑定；原来源签名、传输摘要、源码摘要和累计转交来源另存数据库与`work/runs/shared/日期_shared_label_import_编号/summary.json`，不把导入结果说成本机计算。
- 再次转交时携带扁平来源链，避免来回传递丢失来源；保留原incoming文件和摘要作为审计原件。

每教师导出文件按固定名字更新；新的导出会包含目前已保存的全部记录。下载后要分类保留历史快照，请在**本机归档目录**另存编号，不要把新旧文件分开重命名后丢失对应校验文件。

本方案不在线共享数据库，也不自动持续下载云端标签。**本机计算每条即时落本机磁盘；云端计算即时落云盘，导出并下载后才是本机备份。** 导出/导入都要求暂停该侧任务，用一致的已提交状态；不要在写入中复制主sqlite而遗漏WAL。

## 7. 具体保存路径

| 本目录路径 | 内容 |
| --- | --- |
| `work/data/index.sqlite` | 所有教师已提交的标签、固定样本和转交来源，最重要 |
| `work/runs/shared/` | 每次标注/暂停/导入记录，含实际执行源码和日志 |
| `work/exchange/outgoing/` | 准备发送给另一边的标签包与SHA文件 |
| `work/exchange/incoming/` | 原样接收并留档的标签包与SHA文件 |
| `work/teacher_locations.json` | 本机教师权重及解释器登记 |
| `work/artifacts/flash/` | 后续flash阶段best、滚动last和校准 |
| `work/downloads/flash-latest.zip` | 执行学生导出后生成的模型包 |

暂停确认后备份整个`work/data/`、`work/runs/`、传输目录、实际配置和源码。即使图片缓存回收，已写入的教师标签仍保留。两台机器合并标签不需要传输教师权重或原图库。

## 8. 后续本机学生训练入口

这里保留原完整学生程序和配置，可单独训练flash；不会自动建立max模型。先把本次9教师结果合并完整，再在WSL进入本目录核查：

```bash
.venv/bin/python -B cloud/full_training_check.py teachers
```

PowerShell学生环境/结构验收入口：

```powershell
.\local_teacher.ps1 -Action setup-student
.\local_teacher.ps1 -Action train -Model flash -Stage check
```

若环境已准备，不必重复安装。check会检查完整flash结构及一次反向；实际训练批次显存和长程训练仍需实测。完整阶段分别启动：

```powershell
.\local_teacher.ps1 -Action train -Model flash -Stage pretrain
.\local_teacher.ps1 -Action train -Model flash -Stage warmup
.\local_teacher.ps1 -Action train -Model flash -Stage distill
.\local_teacher.ps1 -Action train -Model flash -Stage finetune
.\local_teacher.ps1 -Action train -Model flash -Stage quality
```

五阶段完整50/5/30/20/30轮，按顺序，每阶段完成后按原完整手册检查/归档，再启动下一条；这里列出可选的分阶段命令，不会自动把整套学生训练跑起来。同一阶段恢复加`-Resume`；教师标签恢复不加它。

最终校准、全测试和导出：

```powershell
.\local_teacher.ps1 -Action train -Model flash -Stage calibrate
.\local_teacher.ps1 -Action train -Model flash -Stage evaluate
.\local_teacher.ps1 -Action train -Model flash -Stage export
```

原`69点模型训练/完整训练操作手册.md`仍是学生训练完整验收、逐阶段归档和可靠性边界的依据。max程序保留，但本机8GiB显存和现有磁盘条件不据此承诺能完成max训练，优先安排云端。

标签逐条提交不等于学生参数逐步即时保存。学生仍按原滚动checkpoint机制保存；暂停/中断后的未保存优化器更新可能重算，不能把教师持久化保证套用到学生训练。

## 9. 各教师本地与云端完整命令

以下各块已固定教师ID和文件名。选择要做的那个教师即可，不要把9个启动块同时执行。正式启动均不带probe或样本上限；再次执行相同启动块就是续跑，会复用已保存标签。

本地代码块使用完整脚本路径并给当前子进程设置执行策略，无需预先切目录或激活环境。云端启动块以`~/pose69-training`为原项目目录；如果实际路径不同，应先按第5.1节定位并修改该块的第一行。

云端一组命令会把“准备当前教师权重→标注”全部放到后台，写同一份追加日志。出现后台PID只表示任务已启动，具体进展看日志。末尾tail按Ctrl+C只退出查看器，不停止后台教师。服务器关机后，需要再次执行相同代码块。

日志里的任务退出提示出现后，tail仍可能停留等待新日志，这是查看器的正常行为。按Ctrl+C退出查看，再执行该教师的完整性检查；确认通过后再导出或切换任务。

导出和导入代码块在该侧任务结束或暂停确认后使用。传输时必须将`.pose69.sqlite`和同名`.pose69.sqlite.json`两个文件一起放到接收端`work/exchange/incoming/`，然后执行接收端导入命令。

| 模型 | 直接跳转 |
| --- | --- |
| DWPose-L384 | [dwpose-l-384](#91-dwpose-l-384) |
| RTMW-L256 | [rtmw-l-256](#92-rtmw-l-256) |
| RTMW-L384 | [rtmw-l-384](#93-rtmw-l-384) |
| ViTPose++-L133 | [vitpose-plus-l-133](#94-vitpose-plus-l-133) |
| ViTPose++-H133 | [vitpose-plus-h-133](#95-vitpose-plus-h-133) |
| MeTRAbs-S384 | [metrabs-s-384](#96-metrabs-s-384) |
| MeTRAbs-L384 | [metrabs-l-384](#97-metrabs-l-384) |
| MeTRAbs-XL384 | [metrabs-xl-384](#98-metrabs-xl-384) |
| Sapiens2-5B | [sapiens2-5b](#99-sapiens2-5b) |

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

### 9.2 rtmw-l-256

模型：RTMW-L256。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher rtmw-l-256
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_rtmw-l-256.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher rtmw-l-256 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher rtmw-l-256
' >> launch_rtmw-l-256.log 2>&1 &
  tail -n 40 -f launch_rtmw-l-256.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `rtmw-l-256.pose69.sqlite`
- `rtmw-l-256.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher rtmw-l-256
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher rtmw-l-256 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\rtmw-l-256.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/rtmw-l-256.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher rtmw-l-256
fi
```

### 9.3 rtmw-l-384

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

### 9.4 vitpose-plus-l-133

模型：ViTPose++-L133。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher vitpose-plus-l-133
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_vitpose-plus-l-133.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher vitpose-plus-l-133 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher vitpose-plus-l-133
' >> launch_vitpose-plus-l-133.log 2>&1 &
  tail -n 40 -f launch_vitpose-plus-l-133.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `vitpose-plus-l-133.pose69.sqlite`
- `vitpose-plus-l-133.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher vitpose-plus-l-133
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher vitpose-plus-l-133 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\vitpose-plus-l-133.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/vitpose-plus-l-133.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher vitpose-plus-l-133
fi
```

### 9.5 vitpose-plus-h-133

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

### 9.6 metrabs-s-384

模型：MeTRAbs-S384。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher metrabs-s-384
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_metrabs-s-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher metrabs-s-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher metrabs-s-384
' >> launch_metrabs-s-384.log 2>&1 &
  tail -n 40 -f launch_metrabs-s-384.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `metrabs-s-384.pose69.sqlite`
- `metrabs-s-384.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher metrabs-s-384
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher metrabs-s-384 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\metrabs-s-384.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/metrabs-s-384.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher metrabs-s-384
fi
```

### 9.7 metrabs-l-384

模型：MeTRAbs-L384。

本地启动 / 暂停后续跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action run -Teacher metrabs-l-384
```

云端准备权重并后台启动 / 关机后续跑：

```bash
if cd ~/pose69-training; then
  touch launch_metrabs-l-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher metrabs-l-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher metrabs-l-384
' >> launch_metrabs-l-384.log 2>&1 &
  tail -n 40 -f launch_metrabs-l-384.log
fi
```

标签文件（导出端outgoing → 接收端incoming，两个一起传）：

- `metrabs-l-384.pose69.sqlite`
- `metrabs-l-384.pose69.sqlite.json`

本地导出（也可将已导入的云端标签再次转交）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action export -Teacher metrabs-l-384
```

云端导出：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher metrabs-l-384 --producer worker-b
fi
```

本地导入（先把两个文件下载到本地incoming）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action import -InputFile 'D:\Personal Documents\2026个人项目\本地教师标注\work\exchange\incoming\metrabs-l-384.pose69.sqlite'
```

云端导入（先把两个文件上传到云端incoming）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/metrabs-l-384.pose69.sqlite
fi
```

云端检查该教师是否完整（退出当前任务后执行）：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher metrabs-l-384
fi
```

### 9.8 metrabs-xl-384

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

### 9.9 sapiens2-5b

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


9个教师结果合并后，云端检查完整教师库：

```bash
if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teachers
fi
```

本地查看各教师已保存记录（5B导入后也会显示）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1' -Action status
```
