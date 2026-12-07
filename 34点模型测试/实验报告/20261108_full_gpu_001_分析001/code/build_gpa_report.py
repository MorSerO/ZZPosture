"""Build matching MD/PDF from independently audited, saved GPA predictions."""
from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from pypdf import PdfReader, PdfWriter


EXPERIMENT = Path(__file__).resolve().parents[1]
OUT = EXPERIMENT/'实验报告/20261108_full_gpu_001_分析001'
FACTS = json.loads((OUT/'audit/checked_results.json').read_text(encoding='utf-8'))
MODELS = FACTS['models']
TITLE = 'MeTRAbs 四模型 GPA34 对照实验报告'
BASE = 'GPA1000_MeTRAbs34实验报告'
GPU_NOTE = '姿态网络逐算子GPU验收未通过，延迟仅为本次运行的条件性观测。'


def number(value, places=2):
    return f'{value:.{places}f}'


def paragraph(text, small=False):
    return {'type': 'paragraph', 'text': text, 'small': small}


def table(headers, rows, widths=None, compact=False):
    return {'type': 'table', 'headers': headers, 'rows': rows, 'widths': widths, 'compact': compact}


def figure(name, caption, height=300):
    return {'type': 'figure', 'name': name, 'caption': caption, 'height': height}


def page(title, *nodes):
    return {'title': title, 'nodes': list(nodes)}


def body_value(part, model, key):
    return next(r[key] for r in FACTS['body_parts'] if r['body_part_id'] == part and r['model'] == model)


def pages():
    s, s384, large, xl = MODELS
    elapsed = FACTS['original_run_state']['elapsed_seconds']
    startup = FACTS['startup_elapsed_seconds']
    wall = sum(m['worker_wall_seconds'] for m in MODELS)
    pair = next(r for r in FACTS['comparisons'] if r['a'] == 'XL384' and r['b'] == 'L384')
    rows = []
    rows.append(page('结论与三层核查状态',
        paragraph('本报告读取用户已结束的正式1000张运行，复算准确性与计时并制作图表，没有重新执行模型推理。必须区分数据计算完成、数值核查通过与GPU设备验收通过。'),
        table(['层次', '本次事实', '判定'], [
            ['预测覆盖', '4模型各1000张、1000个人体、34000个参考点；四模型共享同一清单', '完整'],
            ['数值与文件', 'NPZ/JSONL、逐样本/逐点/逐部位表、PCK/3D误差/计时与内容指纹复核一致', '通过'],
            ['独立GPU卷积探针', '四模型工作进程均记录float16卷积正确，输出设备为GPU:0', '通过'],
            ['姿态网络逐算子证据', '四份heavy_op_placement_counts均为空；未保存可补证的执行追踪', '未通过'],
            ['原整轮状态', 'status=failed，四模型均被验收层拒绝；原始文件未改写为成功', '保留原结论'],
            ['本报告用途', '准确性可作这份固定子集上的定位参照；速度可作条件性观察', '附带设备证据限制'],
        ], [115, 540, 105]),
        paragraph('原主状态中的models_computed=0统计的是通过验收的模型数；四个工作进程均已写出computed结果。由于验收层拒绝，原summary模型列表和并列表为空，本报告直接从各模型原始预测重建分析，不改写原状态。', True),
        paragraph(f"XL384的2D PCK@0.05最高，为{xl['pck_bboxdiag_005_pct']:.2f}%，根点相对3D误差最低，为{xl['root_relative_mpjpe_mm']:.2f}mm；但相机绝对3D误差最低的是S256（{s['absolute_mpjpe_mm']:.2f}mm）。更大的模型没有在所有指标上最优。"),
        paragraph(f"四模型的观测pipeline均值为{min(m['pipeline_mean_ms'] for m in MODELS):.2f}-{max(m['pipeline_mean_ms'] for m in MODELS):.2f}ms/人体；启动器记录总耗时{startup/60:.2f}分钟。{GPU_NOTE}", True)))
    env = s['environment']; packages = env['installed_package_versions']
    rows.append(page('数据、环境与共同实验协议',
        table(['项目', '设置与含义'], [
            ['数据与来源标记', 'GPA官方普通裁剪测试子集1000张，istests=true、istrains=false；PNG均256×256；34点为动捕骨架参考'],
            ['抽样方式', '归档扫描顺序下的便利子集，00-04五相机组各200张；不是全局均匀随机抽样'],
            ['统计单位', '每图一份保留人体参考，共1000个唯一图像/annotation ID；未证明受试者或相邻帧独立'],
            ['条件定位框', '全部34个参考2D点的极值紧框，不裁剪图外点；传入API以中心扩1.25，指标仍用未扩框'],
            ['相机与坐标', '使用裁剪内参c_f/c_c；零畸变、单位外参；2D为输入图像像素，3D为相机坐标毫米'],
            ['点位和输出', 'gpa_34；运行时读取模型原生点名并按名称映射，本次34点顺序一致'],
            ['执行控制', '单人体、internal_batch_size=1、num_aug=1、antialias_factor=1、average_aug=true；检测器不执行'],
            ['数值精度', '保留原包内部混合精度；姿态裁剪输入float16，相机float32；TF32关闭'],
            ['增强与分辨率', '单增强沿用原包固定处理，不等于完全无增强；384输入对256源图再采样'],
            ['框架与硬件', f"WSL2；Python {env['python']}；TensorFlow {env['tensorflow']}；{env['gpu_name']}；显存{env['gpu_driver_query'][0]['memory_mib']}MiB；驱动{env['gpu_driver_query'][0]['driver_version']}"],
            ['软件与CUDA', f"NumPy {env['numpy']}，Pillow {packages['pillow'] if 'pillow' in packages else env['packages']['Pillow']}，Matplotlib {packages.get('matplotlib','3.10.3')}；TF构建CUDA {env['build_cuda_version']}；安装cuDNN {packages.get('nvidia-cudnn-cu12','见environment.json')}"],
            ['线程与预热', 'intra_op=4、inter_op=1；首次调用与设备日志阶段后，单模型20次预热，再逐模型串行计时'],
        ], [130, 630], compact=True),
        paragraph('比较的是四个公开预训练发布版本，不是同训练预算的架构消融。没有审核上游全部训练记录，也没有进行训练或微调。', True)))
    rows.append(page('指标如何定义与解读',
        table(['指标', '定义与单位', '方向'], [
            ['PCK_bboxdiag@0.05 / @0.10', '误差/未扩框对角线≤0.05或0.10的点比例，报告为0-100%', '高'],
            ['EPE / mean_error_px', '34点预测与参考之间的平均2D欧氏距离，像素', '低'],
            ['NME / normalized_mean_error', '先将每点像素误差除以该人体紧框对角线，再平均；无单位', '低'],
            ['相机绝对MPJPE', '相机坐标中预测与参考3D点直接比较，平均距离，mm', '低'],
            ['根点相对MPJPE', '预测与参考各自减去pelv，再比较3D距离；保留34点，根点误差必为0', '低'],
            ['PA-MPJPE', '每个人体进行旋转、平移、统一尺度最小二乘对齐后的3D距离；不允许镜像', '低'],
            ['PCK3D@150mm', '根点相对3D距离≤150mm的点比例，包含根点；不是绝对位置命中率', '高'],
            ['pipeline均值 / P95', '准备RGB数组到同步获得NumPy坐标，含裁剪、传输、网络、还原；ms/人体', '低'],
            ['人体/秒', '1000 / 平均pipeline毫秒，不是含检测器与视频采集的FPS', '高'],
            ['AP / OKS、纯网络计时', '本次均不适用或未单独测量，不记0分，不套用COCO17 sigma', '不排名'],
        ], [166, 545, 49], compact=True),
        paragraph('公式：L=sqrt(w²+h²)，d=预测点与参考点的欧氏距离；PCK(τ)=mean[d/L≤τ]，NME=mean(d/L)。全部34点参与，不按预测分数删除困难点。'),
        paragraph('例如紧框对角线250px时，PCK@0.05允许12.5px误差。PCK不是动作分类正确率，也不能直接换算为厘米、体态角度或健康诊断。相对/PA误差小，不保证绝对3D位置准确。', True)))
    specs = [[m['code'], m['model'], m['backbone'], f"{m['input_hw'][0]}×{m['input_hw'][1]}",
              number(m['pose_float_M'], 3), number(m['pose_trainable_float_M'], 3),
              number(m['whole_float_M'], 3), number(m['archive_bytes']/1024**2, 1)] for m in MODELS]
    rows.append(page('四模型规格、输入与参数量口径',
        table(['编号', '版本', '骨干', '姿态输入', '姿态浮点量\nM', '其中可训练\nM', '整包浮点量\nM', '压缩包\nMiB'], specs,
              [38, 65, 145, 75, 95, 90, 90, 75]),
        paragraph('M=百万元素。数值来自SavedObjectGraph变量形状/dtype静态计数，按对象ID去重；姿态子树浮点量含非训练统计量。整包还包括约64.429M检测器浮点元素，检测器被载入但本协议不执行。不能用文件大小反推参数量、FLOPs或峰值显存。'),
        table(['接口层', '张量与含义'], [
            ['外部API', 'RGB uint8[256,256,3]，人体框float32[1,4]，K float32[3,3]'],
            ['内部姿态输入', 'NHWC float16[1,R,R,3]，R=256或384；外部输入图像大小不等于网络裁剪大小'],
            ['目标输出', 'poses2d float32[1,34,2]像素；poses3d float32[1,34,3]毫米；无逐点置信度输出'],
        ], [140, 620]),
        paragraph('S256文件名为1600k，其余为800k；训练步数和分辨率同时变化，S256/S384不是纯分辨率消融。原包总计约2.27GiB，解压合计约3.88GiB，均继续保留。原17点报告使用ONNX浮点initializer口径，此处是SavedModel变量口径。', True)))
    accuracy = [[m['model'], number(m['pck_bboxdiag_005_pct']),
                 f"{m['pck_bboxdiag_005_pct_ci_low']:.2f} - {m['pck_bboxdiag_005_pct_ci_high']:.2f}",
                 number(m['pck_bboxdiag_010_pct']), number(m['mean_error_px']),
                 number(m['normalized_mean_error'], 5), number(m['p95_error_px'])] for m in MODELS]
    three = [[m['model'], number(m['absolute_mpjpe_mm']), number(m['root_relative_mpjpe_mm']),
              number(m['pa_mpjpe_mm']), number(m['pck3d_150mm_pct']), number(m['p95_root_error_mm'])] for m in MODELS]
    rows.append(page('整体定位准确性结果',
        table(['模型', 'PCK.05\n% ↑', 'PCK.05的95%\n图像重采样区间', 'PCK.10\n% ↑', 'EPE\npx ↓', 'NME ↓', '2D误差P95\npx ↓'], accuracy,
              [65, 80, 170, 80, 80, 95, 110]),
        table(['模型', '绝对MPJPE\nmm ↓', '根点相对MPJPE\nmm ↓', 'PA-MPJPE\nmm ↓', 'PCK3D.150\n% ↑', '相对3D误差P95\nmm ↓'], three,
              [65, 125, 155, 130, 120, 145]),
        paragraph(f"XL384在本子集的2D PCK、EPE、根点相对3D和PA误差均最好；相对L384，PCK增加{pair['delta_pck_pp']:.3f}个百分点、相对3D误差降低{-pair['delta_root_mpjpe_mm']:.2f}mm。绝对3D误差仍以S256最小。"),
        paragraph('每个模型使用完全相同的34000个参考点。每图均34点，因此整体点微平均与本次逐图等权平均数值一致；这不代表1000张图统计独立。AP/OKS没有新标准参数，继续标为不适用。', True)))
    rows.append(page('准确性对照与重采样不确定性',
        figure('01_accuracy.png', '图1：左侧为2D PCK@0.05点估计及95%图像重采样区间，右侧为根点相对3D误差。区间不包括模型训练变化或系统误差。', 295),
        paragraph('采用相机分层的图片级成对bootstrap：每组从原200张中有放回抽200张，共1000张；重复2000次，seed=20261108。四模型共用同一重采样清单，区间为2.5%与97.5%分位。'),
        paragraph('子集是便利抽样，且受试者/连续帧相关性未核查；这些仅是固定子集内的描述性波动区间，可能低估按受试者聚类后的不确定性。不能称总体泛化置信保证；未进行多重比较校正，也没有为速度构造统计区间。', True)))
    rows.append(page('误差容忍阈值与PCK曲线',
        figure('02_pck_curves.png', '图2：左图横轴为2D误差/未扩框对角线，右图为根点相对3D距离阈值。虚线对应0.05/0.10及150mm。', 300),
        paragraph('曲线表示保存预测误差的经验分布，不是训练loss、epoch或视频时序曲线。曲线越靠左上，更多点在更小的容忍距离内命中。不同阈值的排序可能不同。'),
        paragraph('3D曲线包含pelv根点，因此阈值为0时仍有约1/34的结构性命中；不能把它解读为根点被准确预测。右图也不是相机绝对位置准确率。曲线采样数据已保存CSV，完整误差数组另存NPZ，可更换阈值而不重复推理。', True)))
    speed = [[m['model'], number(m['pipeline_mean_ms']), number(m['pipeline_median_ms']),
              number(m['pipeline_p95_ms']), number(m['pipeline_p99_ms']), number(m['api_mean_ms']),
              number(m['read_decode_mean_ms']), number(m['persons_per_second'])] for m in MODELS]
    rows.append(page('运行速度与真实耗时：条件性观测',
        paragraph(GPU_NOTE),
        table(['模型', 'pipeline\n均值ms', '中位数\nms', 'P95\nms', 'P99\nms', 'API均值\nms', '读图均值\nms', '吞吐\n人体/s'], speed,
              [60, 110, 85, 85, 85, 115, 110, 110]),
        table(['耗时范围', '实测相对耗时', '包含范围'], [
            ['Windows启动器', f'{startup:.3f}秒 / {startup/60:.2f}分钟', '启动桥接、依赖预检、主控制器、收尾'],
            ['主控制器', f'{elapsed:.3f}秒 / {elapsed/60:.2f}分钟', '数据/权重核查、四模型进程、聚合等；不等于纯推理'],
            ['四工作进程内部墙钟合计', f'{wall:.3f}秒 / {wall/60:.2f}分钟', '内部统计截止到汇总前，尚未包含该进程最后的全部文件写出'],
            ['四模型1000张循环合计', f"{sum(m['measured_loop_seconds'] for m in MODELS):.3f}秒", '包含读图、评分、记录和少量可视化等循环开销'],
        ], [180, 180, 400]),
        paragraph('pipeline排除磁盘读图/解码、评分、绘图、模型加载与预热；API是更窄的官方调用区间，但同样包含内部裁剪/网络/还原，不能冒充纯CNN前向。不能将本表直接与原17点ORT纯推理列比较。', True)))
    rows.append(page('延迟分布与尾部表现',
        figure('03_latency.png', '图3：均值与P95对照，以及1000次单人体pipeline调用的经验延迟分布。右图仅展示0-150ms的横轴范围，完整尾部由原始数据与P99表保留。', 315),
        paragraph(f"XL384的pipeline均值为{xl['pipeline_mean_ms']:.2f}ms，P95为{xl['pipeline_p95_ms']:.2f}ms。均值描述总体成本，P95/P99描述较慢调用，不能用吞吐倒数替代尾部时延。"),
        paragraph('单次运行可能受到框架调度、共享硬件、编译缓存和控制路径影响。本次没有重复轮次、峰值显存或功耗测量；不把一次计时的细小差异解释为稳定部署优势。', True)))
    rows.append(page('准备、冷启动与稳定循环的区别',
        figure('04_time_components.png', '图4：各模型工作进程内部墙钟构成；剩余部分含TensorFlow导入和未单独隔离的开销，不把它全称为网络时间。', 280),
        table(['阶段', '本次范围', '解释'], [
            ['数据核查', f"{min(m['data_check_seconds'] for m in MODELS):.1f}-{max(m['data_check_seconds'] for m in MODELS):.1f}秒/模型", '逐模型重复核对封存文件，计入启动成本，不计主延迟'],
            ['模型加载', f"{min(m['model_load_seconds'] for m in MODELS):.1f}-{max(m['model_load_seconds'] for m in MODELS):.1f}秒/模型", '载入整包对象和变量，包括未执行检测器'],
            ['首次调用', f"{min(m['first_execute_seconds'] for m in MODELS):.1f}-{max(m['first_execute_seconds'] for m in MODELS):.1f}秒/模型", '可能含图准备和PTX编译；原日志存在即时编译提示'],
        ], [110, 190, 460], compact=True),
        paragraph('上述分量是相对耗时，不能拼成精确的操作系统进程起止。稳定延迟是在第一次调用和20次预热之后取得，不把首次编译数字冒充稳态速度。', True)))
    rows.append(page('精度、规模与延迟的条件性权衡',
        figure('05_accuracy_speed.png', '图5：横轴为本次pipeline观测延迟，纵轴为PCK@0.05，圆面积随姿态浮点变量量变化。虚线仅连接观测点；GPU逐算子验收尚未通过。', 295),
        paragraph(f"在本次观测中，S384比S256的pipeline均值低{100*(1-s384['pipeline_mean_ms']/s['pipeline_mean_ms']):.2f}%，PCK低{abs(s384['pck_bboxdiag_005_pct']-s['pck_bboxdiag_005_pct']):.3f}个百分点。不能据此宣称增大输入会加速：两版训练步数不同，也未隔离纯CNN时间或重复计时。"),
        paragraph(f"XL384相对L384的观测均值约为{pair['pipeline_latency_ratio']:.2f}倍，PCK增加{pair['delta_pck_pp']:.3f}个百分点。按PCK最大化/延迟最小化，本次四个点均非严格支配，但这不是通过设备验收后的GPU性能排名。", True)))
    parts = [r for r in FACTS['body_parts'] if r['model'] == 'S256']
    part_table = [[r['body_part'], r['joints_per_person']]+
                  [f"{body_value(r['body_part_id'], m['model'], 'pck_bboxdiag_005_pct'):.2f} / "
                   f"{body_value(r['body_part_id'], m['model'], 'root_relative_mpjpe_mm'):.1f}" for m in MODELS] for r in parts]
    rows.append(page('10部位准确性并列结果',
        paragraph('每个模型单元格为“2D PCK@0.05百分比 / 根点相对3D误差毫米”。PCK越高、3D误差越低越好。'),
        table(['部位', '每人点数', 'S256\n% / mm', 'S384\n% / mm', 'L384\n% / mm', 'XL384\n% / mm'], part_table,
              [165, 80, 135, 135, 135, 135]),
        paragraph('四模型共同薄弱部位是足部。XL384左足/右足PCK分别为88.85%/89.05%，低于其整体95.48%；其头颈也并非四版最高。不能用整体分数替代每个身体参数所需点的可靠性。'),
        paragraph('分组互斥且覆盖34点：肩臂包含锁骨/肩/肘/腕，手部不重复腕；下肢含髋/膝/踝，足部为foot/toe；躯干组含pelv及四段脊柱。根点相对误差中pelv必为0，会拉低躯干组均值。', True),
        paragraph('配套body_parts_all_metrics.csv还包含PCK@0.10、像素误差、NME、相机绝对3D、PA误差和点数；整体分数按点数加权，不能对10组简单等权平均。', True)))
    rows.append(page('各部位2D与3D误差热力图',
        figure('11_body_comparison.png', '图6：左侧为部位PCK@0.05，右侧为根点相对MPJPE。左侧亮色表示高命中率，右侧亮色表示较低误差；表内同时标出数值。', 335),
        paragraph('点位数量与部位定义决定统计分母。头颈仅含neck/head/htop，不含COCO鼻眼耳，也不自动等于耳屏或C7。躯干骨架点不能直接等同椎体或临床骨性标志。'),
        paragraph('手足末端和细分点会暴露整体平均掩盖的困难样本。更多点增加了可分析内容，但本轮没有验证体态角度、临床筛查、重复测量或健身建议效果。', True)))
    for half in range(2):
        group = [r for r in FACTS['joints'] if r['model'] == 'S256'][half*17:(half+1)*17]
        detail = []
        for item in group:
            values = [next(r for r in FACTS['joints'] if r['model'] == m['model'] and r['joint_index'] == item['joint_index']) for m in MODELS]
            detail.append([item['joint_index'], item['joint_cn'], item['joint_name']]+
                          [f"{r['pck_bboxdiag_005_pct']:.2f} / {r['mean_error_px']:.2f}" for r in values])
        rows.append(page(f'逐关键点比较 {half*17}-{half*17+16}',
            paragraph('各模型单元格为“PCK@0.05百分比 / 平均2D误差像素”。每个点均有1000个参考，无遮挡筛选。', True),
            table(['索引', '参考点', 'GPA点名', 'S256\n% / px', 'S384\n% / px', 'L384\n% / px', 'XL384\n% / px'], detail,
                  [45, 135, 95, 120, 120, 120, 120], compact=True),
            paragraph('这些名称是GPA骨架节点的中文说明，不能将neck改名为C7，或将head解释为精确解剖耳屏。逐点3D误差、PCK@0.10和NME见joints_all_metrics.csv。', True)))
    rows.append(page('34关键点准确率热力图',
        figure('08_joints_pck.png', '图7：全部34点的PCK@0.05并排显示，左右面板对应索引0-16及17-33；同一点在四模型下的分母一致。', 350),
        paragraph('热力图用于定位薄弱点与模型局部差异。它不表示置信度、疾病风险或正常范围；较高点命中率仍可能掩盖角度计算对少量大误差的敏感性。', True)))
    camera_table = [[c]+[number(next(r['pck_bboxdiag_005_pct'] for r in FACTS['camera_rows'] if r['camera_id']==c and r['model']==m['model'])) for m in MODELS] for c in ['00','01','02','03','04']]
    rows.append(page('相机组分层与样本条件',
        figure('09_camera_groups.png', '图8：五相机组各200张，分组展示PCK和根点相对3D误差。各组并非已核实的同人同动作配对视角实验。', 235),
        table(['相机组', 'S256 PCK%', 'S384 PCK%', 'L384 PCK%', 'XL384 PCK%'], camera_table,
              [120, 160, 160, 160, 160], compact=True),
        paragraph('相机04组在四模型下均相对较低。分组差异可能同时包含动作、遮挡、样本构成和拍摄条件，不能单独归因为相机视角或硬件。相机编号只作数据分层标识。', True)))
    rows.append(page('同图预测与高误差案例',
        figure('10_examples.png', '图9：绿色为参考点，橙色为预测点。上排按XL384逐图EPE取最接近中位数的样本，下排取最大EPE样本，四列使用同图同参考。选择规则与ID已留档。', 350),
        paragraph('整体更好的模型不保证每张图片都更好，最大误差图中的局部偏移也不会因高整体PCK而消失。示例不是额外随机测试集，不能凭两张图评定普遍优胜。显示仅限图像范围，计分仍保留图外参考点。', True)))
    paired_rows = [[r['a']+' - '+r['b'], number(r['delta_pck_pp'], 3),
                    f"{r['ci_low_pp']:.3f} - {r['ci_high_pp']:.3f}", number(r['delta_root_mpjpe_mm'], 2),
                    number(r['pipeline_latency_ratio'], 3)] for r in FACTS['comparisons']]
    abs_rows = [[m['model'], number(m['absolute_mpjpe_mm']), number(m['pelvis_absolute_error_mm']),
                 f"{m['depth_bias_mm']:+.2f}", number(m['root_relative_excluding_root_mm'])] for m in MODELS]
    rows.append(page('成对差异与绝对3D位置的限制',
        table(['A相对B', 'PCK差\n百分点', '描述性95%区间\n百分点', '根点相对误差差\nmm，负值更好', '观测延迟\nA/B'], paired_rows,
              [135, 100, 200, 195, 115], compact=True),
        table(['模型', '绝对MPJPE\nmm', 'pelv绝对位置误差\nmm', 'pelv深度平均偏差\n预测-参考，mm', '相对MPJPE\n剔除根点33点，mm'], abs_rows,
              [70, 140, 170, 210, 170], compact=True),
        paragraph('pelv深度平均偏差均为正，说明本子集中预测骨盆深度平均大于参考。根点相对或PA对齐会消除一部分位置/尺度影响；因此相对姿态改善不能证明绝对深度或标定厘米测量已可靠。'),
        paragraph('S384-S256的PCK差区间跨0，XL384-L384为正；由于便利抽样与帧相关性未知，这些描述性区间不构成独立受试者的显著性结论。延迟比也没有重复轮次区间。', True)))
    rows.append(page('字段字典与第一次实验的对应',
        table(['字段或参数', '具体含义与口径'], [
            ['pck_bboxdiag_005_pct / 010_pct', '2D点命中率百分比；与旧COCO程序公式和阈值一致，参考框来源与点集不同'],
            ['mean_error_px / normalized_mean_error', '2D平均像素误差 / 每人体紧框对角线归一化误差，与旧主指标同名'],
            ['absolute / root_relative / pa_mpjpe_mm', '相机绝对 / 各自减pelv / 正常相似变换对齐的3D均值；仅新实验有3D参考'],
            ['pck3d_150mm / *_pct', '原保存值0-1，分析表百分比0-100；采用根点相对距离'],
            ['mean_pose_pipeline_ms / p95_*', '主速度字段，与旧总pipeline目的相近；含同步读取2D/3D，非纯网络计时'],
            ['pose_api_ms / mean_pose_api_ms', '官方estimate_poses完整调用计时，含内部裁剪/网络/还原；不是旧ORT session.run'],
            ['mean_inference_ms / p95_inference_ms', '本次空值；未隔离严格同口径的CNN前向，不能用API均值代填'],
            ['mean_read_decode_ms', '从磁盘打开PNG并解码的均值，排除于主pipeline之外'],
            ['model_load / first_execute / warmup_seconds', '模型加载 / 首次调用 / 20次预热的独立相对耗时，单位秒'],
            ['measured_loop / worker_wall_seconds', '读图处理循环 / 工作进程内部统计到汇总前的墙钟，后者仍非完整进程总时长'],
            ['persons / labelled_keypoints / joint_count', '本次每模型1000 / 34000 / 34；四模型重复使用同一参考，不是四倍独立样本'],
            ['num_aug / box_padding / R / TF32', '1次原包增强 / 1.25倍外部扩框 / 256或384裁剪边长 / 关闭'],
            ['COCO AP / OKS / GPU accepted', 'AP/OKS不适用；GPU accepted本次false。缺失或未验收不是0分'],
        ], [290, 470], compact=True),
        paragraph('COCO17与GPA34的点定义、数据场景、参考框、精度模式和运行后端不同。95.48%的GPA PCK不能与旧COCO约91%的PCK直接作跨数据集优劣比较；34点也不是17点的简单超集。', True)))
    rows.append(page('交付文件、限制与下一步',
        table(['文件类别', '位置与用途'], [
            ['正式原始运行', FACTS['run_directory']+'；原failed状态及验收失败文件完整保留'],
            ['报告与图片', '本目录MD/PDF及figures/；MD与PDF来自同一checked_results.json'],
            ['数字表格', 'tables/：模型规格与结果、10部位、34关节、相机分层、配对差异、PCK曲线'],
            ['核查依据', 'audit/checked_results.json、recalculated_arrays.npz、原始文件哈希及未修改证明'],
            ['复现代码', 'code/audit_gpa_report.py、build_gpa_report.py；不导入TensorFlow或重新调用模型'],
        ], [135, 625]),
        paragraph(f"原始运行{FACTS['original_run_files']}份文件分析前后指纹一致；核对原清单中的{FACTS['original_manifest_verified_files']}份文件，并复算全部4000条人体预测。数据封存的1021项校验通过，四权重原包和解压成员哈希通过。"),
        paragraph('下一步优先补采姿态模型的结构化GPU执行追踪，在新run目录验证卷积/矩阵核算子后再形成正式GPU速度结论；不能把当前失败状态直接改为成功。原预测可继续用于定位与几何误差研究。'),
        paragraph('针对项目，XL384可作本子集精度参照，S256/S384可作较小容量参照；正式选择仍需GPU验收、真实手机拍摄、关键几何参数误差与重复性验证。此次结果不证明颈椎诊断、健康改善或动作建议有效。', True),
        paragraph('主要方法与来源：MeTRAbs多骨架学习论文、GPA作者页、MeTRAbs API、TensorFlow设备日志与Profiler说明。软件资料支持方法定义，实际分数来自本地保存预测。', True),
        {'type': 'links', 'items': [
            ('WACV2023模型论文', 'https://arxiv.org/abs/2212.14474'),
            ('GPA作者页', 'https://wangzheallen.github.io/GPA'),
            ('MeTRAbs API', 'https://github.com/isarandi/metrabs/blob/master/docs/API.md'),
            ('设备日志接口', 'https://www.tensorflow.org/api_docs/python/tf/debugging/set_log_device_placement'),
            ('结构化Profiler', 'https://www.tensorflow.org/guide/profiler'),
        ]},
        paragraph('原summary SHA256：'+FACTS['original_summary_sha256'], True)))
    return rows


def md_table(headers, data):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', '<br>')
    return '\n'.join(['| '+' | '.join(map(cell, headers))+' |',
                      '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(cell, row))+' |' for row in data])


def write_markdown(sections):
    lines = ['# '+TITLE, '', FACTS['date']+' | 1000张GPA裁剪图 | 34点 | 四模型 | 原GPU验收未通过', '',
             '本MD与PDF依据同一份独立复算数据生成，未重跑模型；配套figures、tables、audit和code应一起保留。', '',
             '## 内容导航', '']
    lines += [f"{i+1}. {section['title']}" for i, section in enumerate(sections)]
    for section in sections:
        lines += ['', '## '+section['title'], '']
        for node in section['nodes']:
            if node['type'] == 'paragraph':
                lines += [node['text'], '']
            elif node['type'] == 'table':
                lines += [md_table(node['headers'], node['rows']), '']
            elif node['type'] == 'figure':
                lines += [f"![{node['caption']}](figures/{node['name']})", '', node['caption'], '']
            elif node['type'] == 'links':
                lines += [' · '.join(f'[{label}]({url})' for label, url in node['items']), '']
    (OUT/(BASE+'.md')).write_text('\n'.join(lines), encoding='utf-8')


def write_pdf(sections):
    pdfmetrics.registerFont(TTFont('CN', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))
    pdfmetrics.registerFont(TTFont('CNBold', 'C:/Windows/Fonts/msyhbd.ttc', subfontIndex=0))
    pdfmetrics.registerFontFamily('CN', normal='CN', bold='CNBold', italic='CN', boldItalic='CNBold')
    styles = {
        'title': ParagraphStyle('title', fontName='CNBold', fontSize=22, leading=30, spaceAfter=7, textColor=colors.HexColor('#203e54')),
        'heading': ParagraphStyle('heading', fontName='CNBold', fontSize=16, leading=22, spaceAfter=10, textColor=colors.HexColor('#203e54')),
        'body': ParagraphStyle('body', fontName='CN', fontSize=10, leading=15, wordWrap='CJK', spaceAfter=8),
        'small': ParagraphStyle('small', fontName='CN', fontSize=9, leading=13, wordWrap='CJK', spaceAfter=7, textColor=colors.HexColor('#374c59')),
        'cell': ParagraphStyle('cell', fontName='CN', fontSize=9.2, leading=12.8, wordWrap='CJK'),
        'compact': ParagraphStyle('compact', fontName='CN', fontSize=8.6, leading=11.5, wordWrap='CJK'),
        'header': ParagraphStyle('header', fontName='CNBold', fontSize=9.1, leading=12.5, wordWrap='CJK', textColor=colors.white),
    }
    def para(text, kind='body'):
        text = str(text).replace('\u2011', '-').replace('\u2013', '-').replace('\u2014', '-')
        return Paragraph(escape(text).replace('\n', '<br/>'), styles[kind])
    width, height = landscape(A4)
    margin = 34
    available = width-2*margin
    path = OUT/(BASE+'.pdf')
    doc = SimpleDocTemplate(str(path), pagesize=(width, height), leftMargin=margin, rightMargin=margin,
                           topMargin=30, bottomMargin=32, title=TITLE, author='正姿项目实验分析', pageCompression=1)
    story = []
    for index, section in enumerate(sections):
        if index:
            story.append(PageBreak())
        if index == 0:
            story += [para(TITLE, 'title'), para(FACTS['date']+' | GPA34 | 1000张 | 4模型 | 原GPU验收未通过', 'small')]
        story.append(para(f'{index+1:02d}  '+section['title'], 'heading'))
        for node in section['nodes']:
            if node['type'] == 'paragraph':
                story.append(para(node['text'], 'small' if node['small'] else 'body'))
            elif node['type'] == 'table':
                style = 'compact' if node['compact'] else 'cell'
                cells = [[para(value, 'header') for value in node['headers']]]+[[para(value, style) for value in row] for row in node['rows']]
                weights = node['widths'] or [1]*len(node['headers'])
                widths = [w/sum(weights)*available for w in weights]
                item = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
                padding = 3.2 if node['compact'] else 4.2
                item.setStyle(TableStyle([
                    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#243f55')),
                    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f2f6f8')]),
                    ('GRID', (0,0), (-1,-1), .35, colors.HexColor('#cbd5dd')),
                    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                    ('LEFTPADDING', (0,0), (-1,-1), 6), ('RIGHTPADDING', (0,0), (-1,-1), 6),
                    ('TOPPADDING', (0,0), (-1,-1), padding), ('BOTTOMPADDING', (0,0), (-1,-1), padding),
                ]))
                story += [item, Spacer(1, 8)]
            elif node['type'] == 'figure':
                source = OUT/'figures'/node['name']
                iw, ih = ImageReader(str(source)).getSize()
                scale = min(available/iw, node['height']/ih)
                story += [Image(str(source), width=iw*scale, height=ih*scale), Spacer(1, 5), para(node['caption'], 'small')]
            elif node['type'] == 'links':
                links = '  /  '.join(f'<link href="{escape(url)}" color="#185b86">{escape(label)}</link>' for label, url in node['items'])
                story.append(Paragraph(links, styles['small']))
    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('CN', 8)
        canvas.setFillColor(colors.HexColor('#52616d'))
        canvas.drawString(margin, 16, '正姿项目 | GPA34已保存预测核查 | GPU逐算子验收未通过')
        canvas.drawRightString(width-margin, 16, str(document.page))
        canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    reader = PdfReader(io.BytesIO(path.read_bytes()))
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    clean_metadata = {str(k): str(v) for k, v in (reader.metadata or {}).items()
                      if k not in ('/CreationDate', '/ModDate')}
    writer.metadata = None
    writer.add_metadata(clean_metadata)
    with path.open('wb') as stream:
        writer.write(stream)
    final = PdfReader(path)
    layout = {'planned_sections': len(sections), 'pdf_pages': len(final.pages),
              'page_text_lengths': [len(p.extract_text() or '') for p in final.pages],
              'metadata': {str(k): str(v) for k, v in (final.metadata or {}).items()}}
    (OUT/'audit/pdf_layout.json').write_text(json.dumps(layout, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('PDF pages:', len(final.pages), 'planned sections:', len(sections))
    print('PDF:', path)


if __name__ == '__main__':
    if (OUT/'audit/report_finalized.json').exists():
        raise RuntimeError('This report is finalized; choose another analysis identifier.')
    sections = pages()
    write_markdown(sections)
    write_pdf(sections)
    shutil.copyfile(Path(__file__), OUT/'code'/Path(__file__).name)
