---
license: cc-by-nc-4.0
pipeline_tag: keypoint-detection
language:
- zh
- en
tags:
- pose-estimation
- human-pose
- keypoint-detection
- posture
- uncertainty
- vit
- pytorch
---

# ZZPosture-Flash

**69 human keypoints (body, feet, face, trunk) with calibrated confidence, plus 37 posture measures with 95% ranges.** ViT-B/16 encoder, 90.2 M parameters, 384×288 person crops. Research and non-commercial use only; **not a medical device**. [English summary](#english-summary) below.

Flash 是为体态测量训练的人体关键点模型。输入一张照片和一个人的框，输出：

- **69 个点**：身体 17、足部 6、面部 38、躯干骨架 8；
- **每个点有多可信**：误差落在容差内的概率、95% 误差半径（躯干 8 点没有，因为缺少人工标注）；
- **37 个体态量**：如肩线、髋线倾角，膝角，躯干侧移等，其中 30 个带 95% 误差范围。

训练代码和完整实验报告：[github.com/MorSerO/ZZPosture](https://github.com/MorSerO/ZZPosture)

## 使用

下载整个仓库，然后在这个文件夹里运行：

```bash
pip install -r requirements.txt
python example.py photo.jpg 20,7,220,622
```

`20,7,220,622` 是人体框：左上角 x、y，宽，高，单位像素。会生成 `result.json` 和画好点的 `result.png`。

在 Python 中：

```python
from flash_pose import FlashPose, draw

model = FlashPose.from_pretrained('.')              # 有显卡时自动使用
result = model.predict('photo.jpg', box=(20, 7, 220, 622))
draw('photo.jpg', result, 'result.png')

for m in result['measures']:
    if m['halfwidth95'] is not None:
        print(m['measure'], m['value'], '±', m['halfwidth95'], m['unit'])
```

- **模型不负责找人**。照片里不止一个人，或人只占一小部分时，必须给框，可以用任意人体检测器得到；不给框时把整张图当作一个人。
- 一次处理一个人。多人时对每个框各调用一次。
- 这是自定义结构，不能用 `transformers` 的 `AutoModel` 加载。

### 输出字段

| 字段 | 含义 |
|---|---|
| `points[].x`, `y` | 原图像素坐标 |
| `points[].probability_within_tolerance` | 误差不超过人体框对角线 5% 的概率（已校准） |
| `points[].radius95_px` | 约 95% 的情况下，人工标注位置在这个半径内 |
| `measures[].value` | 体态量的值，`deg` 为度，`ratio` 为比例 |
| `measures[].halfwidth95` | 约 95% 的情况下，与人工标注算出的值相差不超过它 |

线的倾角以 180° 为周期，所以 179° 和 −1° 都表示接近水平。没有依据的字段为 `null`。

## 效果

测试集 3,000 人（COCO-WholeBody，训练和选权重都没有用过），使用人工框和翻转测试：

| | 全部点 | 身体 | 足部 | 面部 |
|---|---|---|---|---|
| PCK@0.05（人体框对角线的 5%） | **95.05%** | 89.83% | 94.81% | 99.24% |

测试集没有躯干 8 点的人工标注，“全部点”实际是 61 点。

与其他模型在同样 1,000 张图、2,803 人上比较（61 点，不翻转，PCK@0.05）：

| 模型 | 参数量 | PCK@0.05 |
|---|---|---|
| ViTPose++-H | 637 M | 95.57 |
| ViTPose++-L | 309 M | 95.48 |
| RTMW-L384 | 57 M | 95.11 |
| ViTPose++-B | 90 M | 94.85 |
| **Flash** | **90 M** | **94.69** |
| RTMW-L256 | 57 M | 94.54 |

Flash 与 ViTPose++-B、RTMW-L256 的差别在抽样误差内。RTMW-L384 参数更少，成绩更高；Flash 的不同之处在于点集里有躯干骨架点，并给出校准过的置信度和体态量范围。

**置信度**（同一测试集）：点的 95% 半径实际覆盖 94.6%；30 个体态量的 95% 范围平均覆盖 95.3%，逐项 93.4%–97.8%。

## 局限

- **生活照上体态量的范围很宽**：肩线倾角中位 ±9°，髋线 ±15°，分辨不出几度的高低肩。规范拍摄的正面站立照上通常更窄，但还没有用这类数据验证过。
- 置信度只在 COCO 照片上校准过。换成差别很大的场景，95% 不再有保证。
- 躯干 8 点没有独立的人工标注可供验证，依赖它们的 6 个体态量只能作参考，也没有误差范围。
- 体态量是照片平面上的几何量，会受拍摄角度影响，不是临床测量。**不能用于诊断脊柱侧弯或其他疾病**。
- 遮挡、侧身、人很小时，身体点容易出错，请看概率和半径，不要只看坐标。

## 训练

- 用 MAE ViT-B 权重初始化，331,506 个人体实例，30 轮。
- 有人工标注的点用人工标注，缺少的点由 ViTPose++-H、Sapiens2-5B、DWPose-L、RTMW-L、MeTRAbs-XL 补充。82% 的训练点来自这些模型。
- 点置信度和体态量范围在定位模型冻结后，用没有参与定位训练的人工标注数据训练和校准。

## 许可

**CC BY-NC 4.0，只能用于非商业用途，并需署名。** 原因是初始化权重、训练标注和部分教师模型限制了商业使用。来源与各自条款见 [NOTICE.md](NOTICE.md)。

## 文件

| 文件 | 内容 |
|---|---|
| `model.safetensors` | 69 点定位模型，SHA-256 `8cec9fd723d7016286016e99a7ce5e93cbc1e70791e57577743874c1725f7fea` |
| `confidence/` | 点置信度和体态量范围的小网络与校准参数，只适用于上面这份权重 |
| `flash_pose/` | 推理代码 |
| `example.py` | 命令行示例 |

## English summary

Flash predicts 69 keypoints for one person: 17 COCO body, 6 foot, 38 face and 8 GPA trunk points. It also returns, for the 61 points with human labels, the calibrated probability that the error is within 5% of the box diagonal and a 95% error radius; and 37 image-plane posture measures, 30 of them with a 95% range.

- **Usage**: download the repository, `pip install -r requirements.txt`, then `python example.py photo.jpg x,y,w,h`. A person box is needed unless the person fills the photo; no detector is included. It does not load through `transformers`.
- **Accuracy**: PCK@0.05 (5% of the box diagonal) 95.05% on 3,000 held-out COCO-WholeBody people with ground-truth boxes and flip test: body 89.83%, feet 94.81%, face 99.24%.
- **Confidence**: the 95% point radii cover 94.6%; the 95% measure ranges cover 95.3% on average.
- **Limits**: ranges are wide on everyday photos (shoulder line median ±9°); calibrated on COCO only; the trunk points are unverified; measures are not clinical and must not be used for diagnosis.
- **Licence**: CC BY-NC 4.0, see [NOTICE.md](NOTICE.md).
