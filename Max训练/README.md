# Max 训练

更新日期：2026-12-08

Max 是 69 点姿态模型的大号版本，在 Colab 的 L4 上训练。训练方法和新 Flash（`../Flash训练`）相同，只是模型更大、输入更高：

| 项目 | Max | 新 Flash |
|---|---|---|
| 骨干 | ViT-L/16：1024 宽 / 24 层 / 16 头 | ViT-B/16：768 宽 / 12 层 / 12 头 |
| 起点 | Meta 官方 MAE ViT-L 权重 | Meta 官方 MAE ViT-B 权重 |
| 参数量 | 309,146,949 | 90,191,429 |
| 输入 / 热图 | 512×384 / 128×96 | 384×288 / 96×72 |
| 逐层学习率衰减 / drop path | 0.8 / 0.5（ViTPose-L 的设置） | 0.75 / 0.2 |
| 微批 × 累积 | 8 × 8（有效 64，L4 实测后再定） | 16 × 4（有效 64） |

其余完全相同：ViTPose 式两层反卷积热图头、DARK 解码，一段训练（有人工真值的点用真值，没有的用主教师补，教师权重 0.7），强数据增强、EMA，每轮在完整 6,202 人验证集上做翻转测试并保存最佳权重。训练后可用同一套质量头和校准输出逐点置信度。

轮数为 30（2026-12-08 以 12 轮开训，第 2 轮结束后改为 30 轮续训）。续训时可以改轮数：余弦学习率按新的总步数重新排定，旧断点按原轮数的签名核对后接受；其他训练设置改了仍会拒绝续训。

## 文件

- `config.json`：全部设置。
- `pose69/`：训练程序（复制自 `Flash训练/flash/`，包名改为 `pose69`，模型类名改为 `PoseViT`）。
- `schemas/`：69 点定义和教师分配表。
- `colab/`：Colab 相关。
  - 在 Colab 虚拟机上运行：`vm.py`，以及入口 `setup.py`、`bench.py`、`train.py`、`status.py`。
  - 在本机 WSL 里运行：`colab.sh`（CLI 包装）、`watchdog.sh`（看门狗）、`watch.sh`（实时查看状态）。
- `pack.py`：打包程序为 `upload/max_code.zip`，并记录标签数组的 SHA-256（`upload/SUMS.json`）。
- `upload_data.sh`：把标签数组传到 Drive。
- `tests/`：离线测试。`python -m unittest discover -s tests`（32 项），`bash tests/test_watchdog.sh`（8 项）。

## 数据

- 标签数组直接用 `Flash训练/work/data/` 里已生成好的（训练 331,506 人，验证 6,202 人），由 `upload_data.sh` 传到 Drive `pose69_max/data/`。
- 图片和 MAE 权重放在 Drive：`pose69_max/images/`（COCO 与 Open Images 三个包）、`pose69_max/base/gpa_datasets.tar`（3 万张 GPA）、`pose69_max/pretrained/`（MAE ViT-L，SHA-256 写在 `config.json`）。
- 训练时断点和最佳权重同步到 `pose69_max/state/checkpoints/`，用于换会话续训。

操作步骤见 [Colab操作说明.md](Colab操作说明.md)。
