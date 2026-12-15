# Max 在 Colab 上的训练操作说明

更新日期：2026-12-08

所有命令都在 **WSL 终端**里、`Max训练` 目录下运行：

```bash
cd "/mnt/d/Personal Documents/2026个人项目/Max训练"
```

Colab CLI 只支持 Linux 和 macOS，所以用 WSL 里装好的版本，经 `colab/colab.sh` 调用。登录凭据保存在 WSL 本地文件 `~/.local/share/python_keyring/` 中，相当于你的 Colab 登录凭据，不要分享给别人。

长时间运行的 `exec` 一律加 `--timeout 0`：CLI 默认 30 秒没有输出就退出本地进程（远端程序不受影响）。

## 一、一次性准备（已完成）

- 登录：`bash colab/colab.sh usage` 能显示余额即可。
- 图片包、GPA 包和 MAE ViT-L 权重已在 Drive `pose69_max/` 下。
- 标签数组：先在本机打包，再上传到 Drive。标签有变化时要重做这两步：

```bash
python3 pack.py
bash upload_data.sh
```

## 二、每次开会话

### 1. 申请 L4

```bash
bash colab/colab.sh new -s max --gpu L4
```

L4 繁忙时会返回 Service Unavailable，过几十秒再试。会话从这一刻开始计费，每小时约 2.73 计算单元。

### 2. 挂载 Drive

```bash
bash colab/colab.sh drivemount -s max
```

它会在浏览器打开授权页面：点"允许"后回到终端按回车，看到 `Mounted at /content/drive` 就成功了。每个新会话都要授权一次。

### 3. 上传程序并准备数据

```bash
python3 pack.py
bash colab/colab.sh upload -s max upload/max_code.zip /content/max_code.zip
bash colab/colab.sh exec -s max --timeout 0 -f colab/setup.py
```

setup 会依次完成：
1. 从 Drive 复制标签数组并核对 SHA-256；
2. 恢复上次的断点和最佳权重（如果有）；
3. 解压图片和 GPA，检查每张图片都在；
4. 复制 MAE 权重，并试载入（应载入 292 个张量）。

新会话大约需要 15 分钟，时间主要花在解压图片上。最后显示 `SETUP COMPLETE` 即完成。

### 4. 测速（只在第一次或改设置时）

```bash
bash colab/colab.sh exec -s max --timeout 0 -f colab/bench.py
```

它会依次测几组设置的速度和显存：微批 8、12，微批 16 开梯度检查点，以及不编译的微批 8。根据结果选定微批和轮数，写进 `config.json`，再重新 `pack.py` 并上传。正式开训后，除轮数外不要再改训练设置。要加轮数时：先停看门狗，上传停止请求，等训练保存断点退出后，把新的 `config.json` 放到 `/content/max/`，再运行 `colab/train.py` 续训，日志会出现 `Epochs changed`。

### 5. 开训或续训

```bash
bash colab/colab.sh exec -s max --timeout 0 -f colab/train.py
```

- 有断点时自动续训，没有时从 MAE 权重开始。
- 这个命令要一直挂着，最好放在一个不关的终端里，或用后台方式运行。
- 训练程序每 20 分钟存一次断点；每存好一次（约 15 秒内发现），就把断点和最佳权重复制到 Drive `pose69_max/state/checkpoints/`，复制约 30 秒。复制完后由 Drive 挂载在后台上传到服务器，约需几分钟。另有每 30 分钟一次的兜底同步，没有新文件时只比对大小和修改时间。

### 6. 看门狗（另开一个 WSL 终端）

```bash
bash colab/watchdog.sh
```

- 训练正常结束，或出现任何问题（进程出错退出、会话消失、状态长时间不更新或步数不动）时，它会关闭所有 L4 会话，不重开。
- 关机前会先等 Drive 上的断点上传完：Drive 在后台上传，3.75 GB 级别的文件需要几分钟，会话关得太早会丢掉最新的断点。
- 日志在 `~/.cache/pose69/watchdog.log`。

### 7. 查看状态

```bash
bash colab/watch.sh
```

每分钟刷新一次远端状态，按 Ctrl+C 只退出查看，不影响训练。

## 三、主动停训

```bash
bash colab/colab.sh upload -s max colab/stop.request /content/max_stop.request
```

训练做完当前一步、保存断点后退出，接着同步到 Drive。

如果看门狗在运行，它会把这次退出当成训练结束，自动关闭 L4。如果没有看门狗，要先确认 Drive 上的断点和收据一致，再关闭会话：

```bash
~/.local/bin/rclone cat gdrive:pose69_max/state/checkpoints/last.json
~/.local/bin/rclone hashsum sha256 gdrive:pose69_max/state/checkpoints/
bash colab/colab.sh stop -s max
```

第一条命令显示的 `sha256`，和第二条命令里 `last.pt` 的值一致时，再执行第三条关闭会话。
