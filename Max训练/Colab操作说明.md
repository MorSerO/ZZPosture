# Max 在 Colab 上的训练操作说明

更新日期：2026-12-07

所有命令都在 **WSL 终端**里运行。Colab CLI 官方只支持 Linux 和 macOS，所以用 WSL 里装好的版本（0.8.0），不用 Windows 上的 `colab.exe`。

`colab/colab.sh` 是 CLI 的包装脚本。WSL 里没有桌面密钥环，它让登录凭据保存在 WSL 本地文件 `~/.local/share/python_keyring/` 中，这样不用每条命令都重新登录。这个文件相当于你的 Colab 登录凭据，不要分享给别人。

## 一、一次性准备

> 状态（2026-12-07）：第 1–4 步都已完成。Drive 上已有 `base`、`images` 和 `pretrained` 三个文件夹，全部核对通过。下一步直接从第二部分开 L4 会话。

### 1. 打开 WSL 终端，进入程序目录

```bash
cd "/mnt/d/Personal Documents/2026个人项目/Max训练"
```

之后所有命令都在这个目录下运行。

### 2. 登录 Colab

```bash
bash colab/colab.sh usage
```

第一次运行会打印一个网址：在浏览器里打开，用你的 Google 账号登录并同意授权，再把页面上显示的授权码粘贴回终端。成功后会显示计算单元的余额和消耗速度。

### 3. 从本机把标签库传到 Google Drive

`base` 的 4 个文件只有本机有，必须从本机传。用 rclone 上传：

| 文件 | 大小 | 内容 |
|---|---|---|
| `index.sqlite` | 约 1.8 GB | 训练索引、人工真值和五位教师的标签 |
| `cache.sqlite` | 约 31 MB | 每张训练图片的校验码 |
| `gpa_datasets.tar` | 约 2.4 GB | 3 万张 GPA 图片 |
| `SHA256SUMS.json` | 很小 | 上面三个文件的大小和校验码 |

**(1) 安装 rclone（只需一次）**

已经从 rclone 官网装好了 v1.76.0，在 WSL 的 `~/.local/bin/rclone`。重装时也可以用 `sudo apt install -y rclone`。

**(2) 连接 Google Drive（只需一次，已完成）**

```bash
rclone config create gdrive drive scope drive
```

终端会打印一个 `http://127.0.0.1:53682/auth?...` 开头的网址。在 Windows 浏览器里打开，登录 Google 账号并同意授权，看到 "Success" 即可。

- 授权完成之前，不要用其他方式访问这个地址，否则 rclone 会把那次访问当成授权失败。
- 授权信息保存在 WSL 的 `~/.config/rclone/rclone.conf`，可以访问你整个 Drive，不要分享给别人。

检查是否连上：

```bash
rclone lsd gdrive:
```

**(3) 上传**

```bash
python3 colab/upload_to_drive.py base
```

- 每个文件先用临时名上传，核对 Drive 上的 MD5 和本机一致后才改成正式文件名，不会留下传了一半的文件。
- 中途断了，重新运行同一条命令即可，已经传完的文件会跳过。
- 2026-12-07 实测家里的上传速度平均约 1.6 MiB/s，4.5 GB 要传 45 分钟左右。
- 传完后可以删掉本机的 `Max训练/upload/drive/`，腾出 D 盘空间。`upload/max_code.zip` 要留着，每次开会话都要用。

图片不从本机传：按这个速度，约 22 GB 要传 4 个小时以上，所以改由下面第 4 步的 Colab 会话从官方源下载。如果以后换了上传快的网络，`python3 colab/upload_to_drive.py images` 可以从本机图库边打包边上传，不占本机硬盘空间。

### 4. 用 CPU 会话把图片和 MAE 权重下载到 Drive（只需一次）

这一步只需要下载，不需要 GPU。所以开一个不带 GPU 的会话，扣的计算单元比 L4 少得多。要在第 3 步传完之后做。

```bash
bash colab/colab.sh new -s prep
bash colab/colab.sh drivemount -s prep
bash colab/colab.sh upload -s prep upload/max_code.zip /content/max_code.zip
bash colab/colab.sh exec -s prep --timeout 0 -f colab/prefetch.py
```

`drivemount` 会打开 Drive 授权页面，并在终端里等待：在浏览器里点"允许"之后，回到终端按回车，看到 `Mounted at /content/drive` 就挂载成功了。之后每次开新会话都要这样授权一次。

`exec` 一定要加 `--timeout 0`。CLI 默认 30 秒收不到远端输出就报 `TimeoutError` 并退出；远端程序其实没有停，但本地就看不到后续输出了。

`prefetch.py` 依次完成这些事：

- 解压程序，从 Drive 复制标签库和 GPA 图片并核对校验码；
- 从 COCO 和 Open Images 官方源下载约 22 GB 图片，逐张核对校验码；
- 把图库打成 `coco2017.tar`、`openimages.tar`、`local_images_meta.tar` 存到 Drive 的 `pose69_max/images/`，最后写入 `PACKED.json`；
- 下载 1.13 GB 的 MAE 权重存到 `pose69_max/pretrained/`，并记下校验码。

最后打印 `PREFETCH COMPLETE` 就完成了，预计几十分钟（还没实测）。然后立即释放这台机器：

```bash
bash colab/colab.sh stop -s prep
```

如果中途断了，按上面重新开会话并运行 `prefetch.py`。只要会话还是原来那台机器，已下载的图片会跳过；如果是新机器，就要从头下载。

## 二、每次开新会话

```bash
bash colab/colab.sh new -s max --gpu L4
bash colab/colab.sh drivemount -s max
bash colab/colab.sh upload -s max upload/max_code.zip /content/max_code.zip
bash colab/colab.sh exec -s max --timeout 0 -f colab/setup.py
```

`setup.py` 依次完成这些事：

- 解压程序；
- 从 Drive 复制标签库和 GPA 图片，并逐个核对校验码；
- 从 Drive 恢复上次保存的训练断点；
- 准备训练图片；
- 准备 MAE 权重；
- 试装一次 MAE 权重；
- 跑数据和教师标签检查。

最后打印 `SETUP COMPLETE` 就是准备好了。

**关于时长和计算单元：**会话开着就按 L4 的费率扣计算单元，不管 GPU 在不在算。

- 做完第一部分第 4 步后，每次会话都是直接从 Drive 解压约 22 GB 的图片包，并复制 MAE 权重。
- 解压前会核对图片包大小，和 `PACKED.json` 记录的不一致时停止。
- 万一 Drive 上没有图片包，`setup.py` 会在 L4 会话里从官方源下载并打包存到 Drive。这能跑通，但要多花几十分钟的 L4 时间。

## 三、第一次：先测速度

```bash
bash colab/colab.sh exec -s max --timeout 0 -f colab/bench.py
```

它会实测三种设置的速度和显存：每步 8 张并开启省显存模式、每步 8 张不开、每步 16 张开启。同时测数据读取速度，并按暂定轮数估算各阶段要花几小时。

结果也会存到 Drive 的 `pose69_max/bench/`。**把输出发给我**，我据此确定最终的批次和轮数，再重新打包程序。正式训练开始前一定要先定好，因为程序不允许在一个阶段中途改轮数。

## 四、正式训练

按顺序运行四个阶段，每个阶段一条命令：

```bash
bash colab/colab.sh exec -s max --timeout 0 -f colab/train_warmup.py
bash colab/colab.sh exec -s max --timeout 0 -f colab/train_distill.py
bash colab/colab.sh exec -s max --timeout 0 -f colab/train_finetune.py
bash colab/colab.sh exec -s max --timeout 0 -f colab/train_quality.py
```

- 命令会一直占着远端内核，直到这个阶段结束。远端内核在运行，会话就会保持，所以**终端可以关掉，训练会在 Colab 上继续**。
- 训练期间每 20 分钟把新的断点同步到 Drive 的 `pose69_max/state/`，结束时再同步一次。
- 如果会话断了（例如到了时长上限），按第二部分重新开会话，再运行**同一个阶段**的命令，程序会自动从 Drive 上最近的断点续训。

### 查看进度

实时查看（每分钟刷新，Ctrl+C 只退出查看）：

```bash
bash colab/watch.sh
```

只看一次：

```bash
bash colab/colab.sh download -s max /content/max_status.txt /tmp/max_status.txt && cat /tmp/max_status.txt
```

会显示当前任务、GPU 占用、最近一次同步时间，以及最新的训练或验证记录。

### 本机看门狗

```bash
bash colab/watchdog.sh
```

它每分钟读取一次远端状态：

- **一个阶段正常结束、且阶段检查通过：**在同一会话里自动开始下一阶段，顺序是 warmup → distill → finetune → quality → finish；finish 依次做校准、正式评测和导出。全部完成后关闭所有 L4 会话。
- **遇到任何问题：**停止训练，关闭所有 L4 会话，不重开会话、也不续训。下列情况都算问题：
  - 训练进程非 0 退出，或阶段检查没通过；
  - 连续 5 次读不到状态，比如会话到了时长上限；
  - 状态 10 分钟没有更新；
  - 最新训练记录 40 分钟没有变化；
  - 自动开始下一阶段后 15 分钟内没有运行起来。
- **会话列表读不到时：**报告"无法核实"，不会误报为已关闭。

关机前，它会把最后的状态和会话日志取回到 WSL 的 `~/.cache/pose69/`（`last_status.txt`、`last_session.log`），运行记录在同目录的 `watchdog.log`。看门狗跑在本机，电脑休眠时无法工作。离线测试见 `tests/test_watchdog.sh`（8 项）。

### 主动停止

```bash
bash colab/colab.sh upload -s max colab/stop.request /content/max_stop.request
```

程序会等到下一次保存断点后再停，所以已经算过的进度不会丢。断点每 200 步保存一次，等待时间可能有十几到二十几分钟。

### 不训练时一定要释放机器

```bash
bash colab/colab.sh stop -s max
```

机器开着就一直在消耗计算单元。剩余额度可以随时查看：

```bash
bash colab/colab.sh usage
```

## 五、训练结束后

```bash
bash colab/colab.sh exec -s max --timeout 0 -f colab/finish.py
```

它会依次做概率与误差半径的校准、在 3000 人测试集上的正式评测，以及导出模型。结果同步到 Drive 的 `pose69_max/state/work/artifacts/max/`。

## 注意事项

- **同一个阶段进行期间，不要更换 `max_code.zip`。**续训时程序会核对代码是否一致，代码变了会拒绝续训。要改代码，等当前阶段结束再改。
- 上传到 Drive 的数据里有只能用于研究的图片和标签，`pose69_max` 文件夹**不要共享给别人**。
- L4 偶尔会分配不到，`colab new` 会自动重试。如果长时间失败，可以过一会儿再试。
