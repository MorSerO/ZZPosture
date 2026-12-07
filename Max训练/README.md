# Max 训练代码（v2，约 3.1 亿参数）

更新日期：2026-12-06

本目录是 `本地训练` 学生程序的独立副本，专门用来在 Colab 上训练缩小后的 Max。`本地训练` 里的 Flash 代码、断点和数据都没有改动，两边互不影响。

## 和原来 Max 的区别

| 项目 | 原来的 Max | 现在的 Max（v2） | Flash（不变） |
|---|---|---|---|
| 宽度 / 层数 / 注意力头 | 1536 / 42 / 24 | 1024 / 24 / 16 | 512 / 16 / 8 |
| 输入（高 × 宽） | 1024 × 768 | 512 × 384 | 384 × 288 |
| 参数量 | 12.01 亿 | 3.13 亿（312,748,531） | 0.60 亿 |
| 热图输出 | 256 × 192 | 128 × 96 | 96 × 72 |
| 编码器初始化 | 自己做 50 轮自监督 | 直接加载 MAE ViT-L/16 预训练权重 | 自己做 50 轮自监督 |
| 优化器 | CPU 上的 AdamW | GPU 上的普通 AdamW | GPU 上的普通 AdamW |
| 微批 × 累积 | 1 × 64 | 8 × 8（暂定） | 8 × 8 |

Max v2 的编码器形状和 MAE ViT-L/16 完全一致，所以可以直接加载公开的 MAE 权重，跳过最耗算力的自监督预训练。解码器、热图、偏移和质量头仍然从头训练。

## 训练阶段

| 阶段 | Flash | Max v2（暂定，L4 实测速度后再定） |
|---|---|---|
| 自监督预训练 | 50 轮 | 跳过，用 MAE 权重代替 |
| 真值锚定 `warmup` | 5 轮 | 3 轮 |
| 蒸馏 `distill` | 30 轮 | 16 轮 |
| 定位精调 `finetune` | 20 轮 | 8 轮 |
| 质量训练 `quality` | 30 轮 | 30 轮 |

Max 的轮数写在 `config.json` 和 `full_training_config.json` 的 `stage_overrides.max` 里；完整性检查 `cloud/full_training_check.py` 中的 `MAX_EPOCHS` 也要同步修改。程序不允许在一个阶段中途改轮数续训，所以每个阶段开始前就要定好。

## MAE 权重

- 来源：Meta 发布的 MAE 预训练权重 `mae_pretrain_vit_large.pth`（官方仓库 https://github.com/facebookresearch/mae ），许可为 CC BY-NC 4.0，仅限非商业用途。
- 默认放在本目录的 `pretrained/mae_pretrain_vit_large.pth`，可在配置的 `models.max.mae_checkpoint` 修改。
- 第一次下载后，把文件的 SHA-256 填进 `models.max.mae_checkpoint_sha256`，之后程序会在每次加载前核对。
- `warmup` 阶段使用默认的 `--init auto` 时会自动加载 MAE 权重；也可以用 `--init mae:路径` 指定其他文件。之后的 `distill`、`finetune`、`quality` 仍按原规则接上一阶段的最佳权重。

加载方式：MAE 的图块嵌入、24 个 Transformer 块和最后的 LayerNorm 按名称一一对应，形状逐个核对；每个块的 LayerScale 设为 1，使其和 MAE 的块完全等价。两者的二维正余弦位置编码使用相同的频率和排列。MAE 的 class token、解码器和重建头不使用。MAE 原模型的 LayerNorm epsilon 为 1e-6，本模型沿用 1e-5，数值差异极小，训练中会自行适应。

## 已完成的检查

- `tests/test_mae_init.py`：完整尺寸的参数量、输入尺寸和输出形状；ViT-L/16 全部 292 个权重的名称与形状对应；层数或宽度不符时拒绝；小尺寸模型加载随机 MAE 权重后，编码器输出和按 MAE 定义手写的参考实现一致；未加载的输出头保持原初始化；两份配置的轮数和初始化设置。
- `tests/run_e2e.py`：用合成小数据在 CPU 上跑完 Flash 全部阶段，以及 Max 从 MAE 权重起步的真值锚定、蒸馏、精调、质量、校准、评测、预测和导出；找不到 MAE 文件时拒绝启动。

以上全部使用合成数据和随机权重，只验证代码流程，不代表真实精度。

## 在 Colab 上训练

步骤见 [Colab操作说明.md](Colab操作说明.md)。相关文件：

- `colab/`：Colab 端脚本。`max_colab.py` 是主体，`setup.py`、`prefetch.py`（CPU 会话把图片和 MAE 权重下载到 Drive）、`bench.py`、`train_<阶段>.py`、`finish.py` 等是用 `colab exec -f` 发送的入口；`colab.sh` 是 WSL 里调用 Colab CLI 的包装脚本；`pack_for_drive.py` 在本机生成上传文件（加 `--code-only` 只重打程序包）；`upload_to_drive.py` 在 WSL 里用 rclone 把数据包（以及可选的本机图库）传到 Drive。
- `upload/drive/`：要上传到 Google Drive `pose69_max/base/` 的数据包。上传后可删除。
- `upload/max_code.zip`：每次开会话时用 CLI 上传的程序包。
- `tests/test_colab_sync.py`：断点同步、恢复、损坏拒绝和"保存后再停"的离线测试。
- `tests/test_upload_to_drive.py`：用模拟的 rclone 检查上传后核对、重跑跳过、损坏拒绝、图库不完整时拒绝，以及 Colab 端发现图片包被截断时拒绝。

真实 MAE 权重的加载、L4 上的速度与显存，要等第一次 Colab 会话时才能验证；最终的批次和轮数在测速后确定。
