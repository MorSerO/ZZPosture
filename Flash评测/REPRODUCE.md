# 复现步骤

在本目录运行，使用 Python 3.12。Flash 环境安装发布包 requirements.txt 中的依赖，本次使用 torch 2.9.1+cu128、numpy 2.5.5、Pillow 13.0.0、safetensors 0.8.0。MediaPipe 单独建环境，使用 mediapipe 1.3.0、OpenCV 5.1.0 和 Pillow 13.0.0。切换环境后再执行相应命令。仅限各来源许可允许的用途。

## 准备输入

- 将 [Flash 发布包](https://huggingface.co/MorSerO/ZZPosture-Flash/tree/65968aaf6a25b547b95fe2a4d8caf56502240ddf) 下载到 model/，包含 flash_pose、配置、主权重及 confidence/。也可以用本仓库 Flash训练/huggingface/ 的代码配合该版本三份权重。run_flash.py 校验三份权重的 SHA-256。
- 从 [PR #1 固定版本](https://github.com/user-2026-bye/ZZPosture/tree/0b92f3875a5bcf05a5892943389a0296e1ee7ed4/MediaPipe基线实验) 取 run_mediapipe.py 及 results/image_ids_1000.txt，后者保存为 data/ids.txt。在 data/val2017/ 只放清单中 1000 张同名 COCO val2017 JPG，data/person_keypoints_val2017.json 放原始人体标注。不要重排 annotations。标注文件 SHA-256 为 788e2dae83c86bd547be7fab269d6399df5671063d29a61360cdb2cc370d2b14。
- 将三份 Pose Landmarker task 模型放在 models/，校验值见下表。新建空目录 work/。不要把原图、权重、逐人输出或包含机器路径的原始日志提交到 Git。

| 模型 | SHA-256 |
|---|---|
| Lite | 59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a |
| Full | 4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad |
| Heavy | 64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b |

## MediaPipe 环境

本次精度重用原有三档 per_image.csv 和 summary.json。若缺逐点文件，用下面的命令重建。要求原脚本 Git blob 为 42c0310803f48cd0f275c7bb008f2242678a98d0。该脚本的 delegate 参数只写入元信息，未传给 BaseOptions，不能据此认定使用 GPU。新测速显式指定 CPU。

```sh
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json --model models/pose_landmarker_lite.task --out out/lite_crop --mode crop --iou 0.3 --delegate CPU
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json --model models/pose_landmarker_full.task --out out/crop_iou03 --mode crop --iou 0.3 --delegate CPU
python run_mediapipe.py --images data/val2017 --annotations data/person_keypoints_val2017.json --model models/pose_landmarker_heavy.task --out out/heavy_crop --mode crop --iou 0.3 --delegate CPU
python latency.py mp models data work/mp_time.json
```

## Flash 环境

```sh
python run_flash.py model data work/base.jsonl
python latency.py flash model data work/flash_time.json
python run_flash.py model data work/stress.jsonl --stress
python score.py data out work
python latency.py flash model data work/gpu_time.json --device cuda --compare work/base.jsonl
python -m unittest -v
```

默认 CUDA，推理批量 32，翻转开启。CPU 可加 --device cpu。逐人预测只写新文件，重复运行需使用新路径。清单校验会忽略换行符差异。重算的 MediaPipe 有效点数若偏离存档会给出提示，需复核依赖和模型。score.py 在 work/ 下写 scores.json，缺少 stress.jsonl 时只算主评测。批量宽度使用发布包的联合预测头，每人复用与发布包单张调用相同的随机序列。复测时保持抽样顺序和批量，设备与浮点舍入可能造成微小差异。不同设备上的耗时不可直接外推。

## 试用重拍规则

用发布包 example.py 生成单人 result.json 后运行 `python retake.py result.json`。也可调用 `shoulder_check(result, max_halfwidth=10)`。返回 show_with_range 时展示图像肩线角与半宽，角度周期为 180°。retake 表示本项暂不展示，check_input 表示先核对输入格式。该工具不会自动识别人物、遮挡原因或手机倾斜，也未接入正式用户流程。
