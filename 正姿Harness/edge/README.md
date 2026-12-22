# 正姿拍摄指导与端侧部署

本版提供同一套桌面取景页和手机浏览器页面。取景使用 MediaPipe Pose Landmarker Lite，选定照片后可以手动运行本机 Flash。移动端使用 ONNX Runtime Web 的 WASM 后端，页面与模型资源可由同一个静态站点提供。以下安装、导出和实机操作都留待设备空闲后执行。

## 1. 准备取景资源

在项目根目录打开 PowerShell，使用 Node.js 20 或更高版本。仅开发和检查页面时，可跳过资源准备，用模拟数据运行测试。

```powershell
Set-Location '.\正姿Harness\edge'
node --test tests/capture.test.mjs
```

首次准备取景模型和浏览器运行库时，在 `正姿Harness/edge` 执行以下命令。安装依赖和下载取景模型需要联网。

```powershell
npm.cmd install --ignore-scripts --no-audit --no-fund
npm.cmd run prepare-camera
```

脚本把依赖复制到桌面取景页的 `vendor/`，并单独生成可部署目录 `work/site/`。若网络受限，可把[取景模型](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)保存到 `edge/work/pose_landmarker_lite.task`，或让环境变量 `POSTURE_POSE_TASK` 指向该文件。

**单独使用取景页**时，在上述目录运行以下命令，访问 [本机取景页](http://127.0.0.1:8090/)。此入口只提供网页，打开页面后再按按钮申请相机权限。

```powershell
python -m http.server 8090 --bind 127.0.0.1 --directory work/site
```

**接入桌面端**时，按原方法启动 `正姿Harness/start_desktop.cmd`，在“分析”页选择“拍摄指导”。桌面主程序依旧会预加载分析模型。只想试取景时请使用上面的独立入口。

## 2. 如何拍摄

1. 选择正面、侧面或背面，打开相机。允许相机权限，可选允许设备运动传感器。前后镜头按设备提供的能力切换。
2. 把人置于网格中央，保持自然站姿，头顶和脚下留白。取景页检查单人构图、关键部位可见性、视角、亮度、清晰度及稳定性。水平提示来自重力传感器。没有有效读数时，请对齐网格与门框等竖直物并手动确认。
3. 连续满足条件约 1.8 秒且至少有 6 个有效采样帧时，自动选择这段时间里质量分数最高的一帧。身体移动或画面条件失效会重新计时。允许手动拍照、重选及从相册选择。自动检查仅作提示，遮挡和出框仍可能漏判。
4. 预览帧在浏览器内处理，不写入照片库。拍完、取消、切到后台或退出页面时释放相机。桌面端点“确认并加入分析”才将该照片传给本机服务保存，并加入选择列表。后续可选“只测量”或经原协议进入 LLM 分析。手机端可下载照片后导入桌面。
5. 若取景模型加载失败，仍可手动取景和保存，自动选帧与基于该模型的人体框识别暂停。开发阈值见 [guide.mjs](../posture_harness/desktop/static/capture/guide.mjs)，尚待实拍验证。

## 3. 导出 Flash 并打包手机端

**下列步骤会加载权重并执行模型导出。** 只有需要手机本机定位时才执行。导出读取项目的 `Flash训练/huggingface` 发布目录，先核对权重摘要，再生成静态形状的单人定位网络。建议在 WSL 中使用独立的 Python 3.11 环境，在项目根目录下执行。安装后只需重复导出和打包。

```bash
cd 正姿Harness/edge
python3.11 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.10"
.venv/bin/python -m pip install numpy pillow safetensors onnx onnxruntime
.venv/bin/python export_flash.py --precision fp32
```

再回到 Windows PowerShell 的 `正姿Harness/edge` 执行。需先完成第 1 节的 npm 依赖安装。

```powershell
npm.cmd run build
```

- 首次推荐 `fp32`。可把导出参数换成 `fp16` 或 `int8` 后重新打包。`fp16` 仅将大权重以半精度存储，计算前转回单精度。`int8` 对常量权重的线性层做动态量化。两者都需要后续做设备兼容性、精度和内存对照。
- 每次打包选用最后一次成功导出的版本。文件名含 ONNX 摘要，打包时会重新校验。导出物在 `work/model/`，新版本会保留此前按摘要命名的权重文件。仅将 `work/site/` 内的内容发布到受控 HTTPS 静态站点。手机浏览器访问该站点，允许相机权限。服务器需支持 `.mjs` 的 JavaScript MIME 和 `.wasm` 的 `application/wasm`。请勿对外暴露 Harness 本机服务、工作区或照片库。
- 在取景页拍照或从相册选择照片，再点“在本机运行 Flash”。单人全身照与所选视角须匹配。浏览器按需下载模型，使用 Worker 和 WASM 在设备上定位。默认做翻转复测，关闭可减少一次模型前向。前置取景与 Flash 定位分别计，页面耗时含模型加载。大模型初次加载需要足够的设备内存，具体速度、精度与可用机型待实测。
- 输入为 RGB、固定 384 × 288（高 × 宽），采用现有发布包的 1.25 倍裁剪留白、归一化和 DARK 亚像素解码。输出照片像素坐标、热图峰值、人体框和 37 项**原始二维几何量**，保留发布包定义的有向角或比值。线段过短时对应值为空。角度方向沿用图像坐标，不能直接读成左右侧纠正结论。
- 端侧这版只移植定位网络与几何计算。预览检测器提供的人体框、画布采样和翻转选择可能影响结果。热图峰值没有经过概率校准，JSON 标明 `calibrated: false`，误差半宽为空。完整置信度、头肩二次测量和带建议的报告使用桌面 Harness。端侧精度核对列在[实验待办](../../实验待办.md)。
- 模型使用范围和署名见 [Flash 发布说明](../../Flash训练/huggingface/NOTICE.md)。浏览器依赖见 [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js) 和 [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/deploy.html)。
