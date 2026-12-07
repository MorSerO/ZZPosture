"""Build matching Markdown/PDF from audited facts; use bundled reportlab runtime."""
from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "17点模型测试/实验报告"
FACTS = json.loads((OUT / "audit/checked_results.json").read_text(encoding="utf-8"))
MODELS = FACTS["models"]
BY_ID = {row["model_id"]: row for row in MODELS}
TITLE = "RTMPose 与 ViTPose++ COCO 对照实验报告"
BASE = "COCO1000_RTMPose_ViTPose实验报告"
SIGMAS = [.026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087, .089, .089]
JOINT_NAMES = ["鼻", "左眼", "右眼", "左耳", "右耳", "左肩", "右肩", "左肘", "右肘", "左腕", "右腕", "左髋", "右髋", "左膝", "右膝", "左踝", "右踝"]


def num(value, places=2):
    return f"{value:.{places}f}"


def p(text, small=False): return {"type":"paragraph", "text":text, "small":small}
def t(headers, rows, widths=None, caption=None): return {"type":"table", "headers":headers, "rows":rows, "widths":widths, "caption":caption}
def fig(name, caption, height=330): return {"type":"figure", "name":name, "caption":caption, "height":height}
def eq(md, pdf): return {"type":"equation", "md":md, "pdf":pdf}
def page(title, *nodes): return {"title":title, "nodes":list(nodes)}


def make_pages():
    h, l = BY_ID["vitpose-plus-h-256"], BY_ID["vitpose-plus-l-256"]
    x, b, rt_l, m = [BY_ID[i] for i in ["rtmpose-x-384", "vitpose-plus-b-256", "rtmpose-l-256", "rtmpose-m-256"]]
    difference = next(v for v in FACTS["comparisons"] if v["a"]==h["model_id"] and v["b"]==l["model_id"])
    source_dir = "pose_benchmark/results/benchmark_1000_with_h/"
    pages = []
    pages.append(page("结论与结果核查",
        p("本报告整理用户已完成的1000张COCO验证图片运行结果，采用人工人体框，比较11个公开预训练姿态模型。核查和绘图没有重新运行模型推理；后续隐私清理删除定位元数据并统一时间记录，预测与指标数值保持不变。"),
        t(["核查项目","结果"], [["覆盖规模","1000张独立图片 / 2833个人体 / 30584个已标注关键点 / 11个模型"],
            ["完成情况","11个模型均为complete；failed_models为空；本次运行目录未发现failure.json"],
            ["数据与计算一致性","图片清单、annotation ID、关键点分母一致；PCK、误差、COCO AP及计时统计复核通过"],
            ["运行后端","RTX 5060 Laptop GPU，约8 GB；真实卷积通过；各模型重计算节点均在CUDA"],
            ["记录覆盖时长","记录区间约8.73分钟（推算）；模型内部墙钟时间合计8.21分钟；省略本地钟点"]], [120,640]),
        p(f"最高点估计来自ViTPose++-H：PCK@0.05为{h['pck_bboxdiag_005_pct']:.2f}%，GT-box COCO AP为{h['coco_AP_pct']:.2f}%。它相对ViTPose++-L仅增加{difference['delta_pck_pp']:.3f}个PCK百分点、{difference['delta_ap_pp']:.3f}个AP百分点，而平均总延迟为{difference['latency_ratio']:.2f}倍。"),
        p(f"速度与精度的折中候选包括RTMPose-m-256（{m['mean_pose_pipeline_ms']:.2f} ms/人体）、RTMPose-l-256（{rt_l['mean_pose_pipeline_ms']:.2f} ms）和ViTPose++-B-256（{b['mean_pose_pipeline_ms']:.2f} ms）。这里是姿态模块候选，尚不能代表完整体态产品的性能。"),
        p("优先关注整体分数以外的部位差异：髋部在所有模型中相对薄弱。后续若计算骨盆或躯干相关指标，应单独验证所需关键点，不能用整体约90%的PCK代替局部可靠性。")))

    pages.append(page("样本 环境与实验控制",
        t(["设置","具体值与含义"], [["样本来源","COCO val2017中的有效人体关键点图像；固定seed=20261030，无放回均匀抽取1000张图片"],
            ["有效人体","category=person，iscrowd=0，num_keypoints>0，bbox宽高与area>0；17点顺序与COCO一致"],
            ["共享输入","所有模型处理同样的2833个annotation ID。图像数不是人体数；一张图可能有多个人"],
            ["人体框与裁剪","使用真值xywh框，校正输入纵横比，再以中心扩框1.25倍；未增加检测器误差"],
            ["RGB归一化","像素按0-255尺度转RGB浮点；均值[123.675,116.28,103.53]，标准差[58.395,57.12,57.375]；逐通道(像素-均值)/标准差"],
            ["输出解码","RTMPose的SimCC split ratio本次均为2，峰值解码；ViTPose++采用UDP/DARK，Gaussian kernel=11"],
            ["精度设置","batch=1，FP32，TF32关闭，flip test关闭；每个模型分别加载，串行运行"],
            ["后端与线程","ONNX Runtime GPU 1.26.0，CUDA；ORT CPU线程4，OpenCV线程1"],
            ["卷积执行选项","cudnn_conv_algo_search=HEURISTIC，cudnn_conv_use_max_workspace=0；控制卷积计划搜索及工作区策略"],
            ["预热与验证","先做真实执行及profiling检查，结束profiling，再预热50次；这些阶段与稳定延迟分开记录"],
            ["硬件","NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB显存，驱动617.14；Windows x86-64"],
            ["软件","Python 3.11.18，NumPy 1.26.4，OpenCV 4.11.0，ONNX 1.19.1，pycocotools 2.0.11"],
            ["图片与标注","本地图片目录有两层val2017；使用person_keypoints_val2017.json，而非仅物体框的instances标注"]], [120,640]),
        p("COCO图片还用于通用检测等任务，因此会包含动物或没有有效人体的画面。本次由标注驱动选择样本，不把5000张原始验证图都当成人体样本。完整COCO AP日志中的IoU字样是通用打印标签，本任务iouType=keypoints，实际匹配度为OKS。", True)))

    pages.append(page("准确性指标如何理解",
        t(["指标","定义与判读"], [["PCK_bboxdiag@0.05","距离不超过原始人体框对角线5%的已标注点比例，越高越好；主指标，非动作分类准确率"],
            ["PCK@0.10","同一定义，但允许距离为对角线10%，容忍度更宽，通常分数更高"],
            ["EPE / mean_error_px","已标注点的平均欧氏像素距离，越低越好；图像和人体尺度会影响它"],
            ["NME","每个点先除以所在人体框对角线，再对全部已标注点平均，越低越好，无单位"],
            ["OKS","按标注面积及各关节容差对距离做指数衰减。mean_person_oks先对每个人体求OKS，再平均"],
            ["COCO AP","在OKS 0.50、0.55至0.95的10个阈值上，对101个召回采样点的精确率平均；越高越好"],
            ["AP50 / AP75","只在OKS=0.50 / 0.75下计算AP；不是有50% / 75%的点预测正确"],
            ["AP_medium / AP_large","按标注area分组：medium为32²至96²像素²，large为96²以上；不是模型输入尺寸"],
            ["AR及分项","在COCO匹配协议下的平均召回率；AR50/75指定OKS阈值，AR_medium/large指定面积组"],
            ["可见性v","v=0无人工位置，忽略；v=1遮挡但有人工位置、v=2可见，均参加。本次不按预测置信度删点"],
            ["百分点与百分比","例如PCK从90%到91%，增加1个百分点；不是增加1%的相对比例"],
            ["95%抽样区间","以图片为簇，成对bootstrap 2000次，取2.5%与97.5%分位。包含一图中全部人体，避免把相邻点当独立样本"]], [133,627]),
        eq(r"L_i=\sqrt{w_i^2+h_i^2},\quad d_{ij}=\|\hat p_{ij}-p_{ij}\|_2,\quad PCK(\tau)=\frac{\sum_{i,j:v_{ij}>0}\mathbf{1}[d_{ij}/L_i\le\tau]}{\sum_{i,j}\mathbf{1}[v_{ij}>0]}",
           "L = sqrt(w²+h²)，d = 预测点到人工点的欧氏距离；PCK(τ) = 命中已标注点数 / 全部已标注点数。"),
        p("PCK使用框对角线；OKS使用标注area和关节容差，两者尺度规则不同。AP还受人体预测的排序与匹配影响，不能把PCK和AP的数字直接互换。", True)))

    specs=[]
    for r in MODELS:
        specs.append([r["code"],r["model"],num(r["params_M"],3),num(r["weight_MiB"],1),
                      f"{r['input_height']}×{r['input_width']}",r["output_signature"],r["architecture_brief"]])
    pages.append(page("模型规格与部署参数量",
        p("输入按NCHW=[批量,通道,高度,宽度]排列，本次为[1,3,H,W]。表中输入显示高×宽；模型名H表示Huge，与张量高度符号H不是同一含义。所有版本均输出同一COCO17人体定义。RTMPose两项输出依次为x/y轴响应；ViTPose三维依次为关节/热图高/热图宽。"),
        t(["编号","模型","部署参数\nM","权重总大小\nMiB","输入\n高×宽","原始输出\n省略batch维","主干区别"],specs,[30,142,63,73,73,128,151]),
        p("部署参数量的口径：逐一读取本次ONNX浮点initializer的shape并累加元素数，外部参数也纳入；非浮点常量不计。M=10⁶元素，FP32通常每元素4字节；MiB=2²⁰字节。文件大小与参数量是不同量，不能直接混用。",True),
        p("此统计是单任务导出图的可复核部署口径，可能包含冻结缓冲量，且受BN融合、常量折叠、专家/任务头选择影响；不声称等于论文中原始训练模型的可训练参数总量。ViTPose++单头导出也不代表整套多任务专家结构。",True),
        p("CSPNeXt的d/w是相对基准的深度/宽度系数；ViT条目给出编码层数、隐藏宽度D及注意力头数。384×288包含的输入像素是256×192的2.25倍。H的完整参数约2.37 GiB，主ONNX图约412 KB，另有393个外部文件，已全部校验。",True)))

    accuracy=[]
    for r in MODELS:
        accuracy.append([r["code"],num(r["pck_bboxdiag_005_pct"]),f"{r['pck05_ci_low']:.2f} - {r['pck05_ci_high']:.2f}",
                         num(r["pck_bboxdiag_010_pct"]),num(r["coco_AP_pct"]),num(r["coco_AP50_pct"]),num(r["coco_AP75_pct"]),
                         num(r["coco_AR_pct"]),num(r["mean_error_px"]),num(r["normalized_mean_error"],4),num(r["mean_oks"],4)])
    pages.append(page("定位精度详细结果",
        t(["编号","PCK.05\n% ↑","PCK.05的95%\n抽样区间","PCK.10\n% ↑","AP\n% ↑","AP50\n% ↑","AP75\n% ↑","AR\n% ↑","EPE\npx ↓","NME\n↓","平均OKS\n↑"],accuracy,[32,66,115,66,62,62,62,62,64,70,99]),
        p(f"H的主指标最高，但并非所有指标都压倒其他模型：RTMPose-x-384的EPE为{x['mean_error_px']:.2f} px，小于H的{h['mean_error_px']:.2f} px；ViTPose++-L的AP={l['coco_AP_pct']:.3f}%，与H的{h['coco_AP_pct']:.3f}%非常接近。指标反映不同侧面，不能只按一列排序。"),
        p("表中PCK是对30584个已标注点进行微平均，而不是先对图片或人体做等权平均。每个模型的样本和分母完全一致。完整AP_medium/large、AR50/75及AR_medium/large保存在配套的模型规格与性能总表CSV中。"),
        p("AP为人工框条件下的官方COCOeval结果：预测排序分数为17点非负响应均值，人工框分数为1，不额外做NMS。它不能直接与包含检测器、flip test或其他数据划分的论文数值对比。",True)))

    pages.append(page("精度对照与抽样不确定性",
        fig("01_accuracy","图1 共同样本上的PCK与COCO AP。左图横向误差条为图片级bootstrap的95%抽样区间，右图AP仅显示点估计，没有把PCK区间套用于AP。"),
        p("不同模型的区间会重叠，但不能只看两条单模型区间是否重叠就判断模型差异；本报告同时计算了同一重采样清单下的成对差异区间。区间只反映这批COCO图片的抽样波动，不包含标注误差、训练重复性或新拍摄场景的偏差。"),
        p("这些是固定预训练权重、一次完整运行的结果。对于非常小的AP差距，本报告不作显著性判断；没有计算AP的bootstrap区间，也没有进行多重比较校正。",True)))

    pages.append(page("误差容忍阈值与PCK曲线",
        fig("04_pck_thresholds","图2 横轴为允许像素距离除以原始人体框对角线，纵轴为30584个已标注点的累计命中比例。0.05和0.10虚线对应两项表格指标。"),
        p("曲线越靠左上，表示更多点在较小容忍范围内命中。不同阈值下排序可能变化，单一PCK阈值无法概括全部误差分布。此曲线是定位误差的经验分布，不是训练loss、epoch学习曲线或视频时序曲线。"),
        p("例：人体框为120×160 px时，对角线为200 px，PCK@0.05允许10 px误差；同样10 px误差落在更小人体上，归一化误差会更大。不能把PCK的5%理解成固定5 px，也不能换算为固定厘米或体态角度。")))

    speeds=[]
    for r in MODELS:
        speeds.append([r["code"],num(r["mean_inference_ms"]),num(r["p95_inference_ms"]),num(r["preprocess_mean_ms"]),
                       num(r["decode_mean_ms"]),num(r["mean_pose_pipeline_ms"]),num(r["p95_pose_pipeline_ms"]),
                       num(r["pose_pipeline_persons_per_second"],1),num(r["measured_model_wall_seconds"],1)])
    pages.append(page("运行速度与实际耗时",
        t(["编号","平均推理\nms","推理P95\nms","预处理\nms","解码\nms","平均总延迟\nms","总延迟P95\nms","处理吞吐\n人体/s","模型墙钟\ns"],speeds,[35,86,86,85,85,100,100,95,96]),
        p("本表延迟均按一个人体实例计。推理为同步session.run，包含该接口的数据传输和等待；总延迟=预处理+推理+解码/坐标还原。吞吐=1000/平均总延迟，不是包含人体检测和多人跟踪的视频FPS。"),
        p(f"单模型墙钟时间合计{FACTS['sum_model_wall_seconds']/60:.2f}分钟，覆盖内部加载、首次执行、预热、循环、输出与评测。从完成时间及首模型墙钟推算的记录时段为{FACTS['timeline_seconds']/60:.2f}分钟，包含模型间校验/报告等间隙。完整终端进程起止没有单独记录，所以不能将其声称为精确命令总耗时。"),
        p(f"H相对ViTPose++-L：纯推理为{h['mean_inference_ms']/l['mean_inference_ms']:.2f}倍，总延迟为{h['mean_pose_pipeline_ms']/l['mean_pose_pipeline_ms']:.2f}倍。速度来自同一次顺序运行；显卡温度、功耗和其他任务可能改变微小差距，本次没有重复运行的速度置信区间。",True)))

    pages.append(page("延迟构成与尾部表现",
        fig("02_speed_distribution","图3 左图拆分平均延迟，并以红线标出总延迟P95；右图为每个人体总延迟的经验累计分布，横轴为对数坐标。M01-M11对应规格表。"),
        p("P95表示本次95%的人体实例耗时不高于该值，不是均值的95%置信区间，也不是最坏耗时。右图在更小延迟处达到较高累计比例的模型，延迟分布通常更靠左。"),
        p("CPU部分也会影响选择。RTMPose-m-384的纯推理比l-256更快，但预处理成本更高，使其总延迟反而更大。ViTPose++的UDP/DARK热图解码也明显高于RTMPose的SimCC解码；不能只比较网络前向而忽略整个姿态模块。")))

    pck_front="、".join(r["code"] for r in MODELS if r["pareto_pck"])
    ap_front="、".join(r["code"] for r in MODELS if r["pareto_ap"])
    pages.append(page("精度与速度的Pareto权衡",
        fig("03_tradeoff","图4 右上并非总是更好：精度希望更高，延迟希望更低，所以优选方向是左上。虚线仅连接离散候选的Pareto边界，不代表可插值获得新模型。"),
        p("Pareto候选定义：没有另一个候选同时在总延迟上不更慢、在对应精度上不更差，并且至少一项严格更优。此结论只使用本次点估计；对非常小的速度差距应重复测量后再判断。"),
        p("PCK边界："+pck_front+"。AP边界："+ap_front+"。",True),
        p("m-384在本次两项边界上均被其他候选覆盖；x-384仍在PCK边界，但在AP/总延迟上被ViTPose++-L覆盖。被覆盖不是模型普遍无价值，结果取决于当前输入、硬件、后端和公开权重。",True)))

    hip_l=next(j for j in FACTS["joints"] if j["model_id"]==h["model_id"] and j["joint_index"]==11)
    hip_r=next(j for j in FACTS["joints"] if j["model_id"]==h["model_id"] and j["joint_index"]==12)
    pages.append(page("关节部位表现与项目启示",
        fig("05_joint_heatmap","图5 每个单元为该关节在相同真值掩码下的PCK@0.05（%）。颜色范围65%-100%，不是从0开始；精确值见单元标签及逐关节CSV。",height=325),
        p(f"髋部是明显弱项：即使整体PCK最高的H，左髋也只有{hip_l['pck05_pct']:.1f}%、右髋{hip_r['pck05_pct']:.1f}%；眼、耳等头部点普遍更高。整体指标会掩盖这种局部差异。"),
        p("对正姿项目，肩高差、躯干角度等指标应先明确依赖哪些点，再检查相应点及下游几何量的误差。COCO17没有独立C7或骨盆前后解剖标志；本次定位实验不能直接证明骨盆倾斜、圆肩等具体体态量已经能可靠测量。",True)))

    resolution=[]
    for a,bid in [("rtmpose-m-384","rtmpose-m-256"),("rtmpose-l-384","rtmpose-l-256")]:
        a0,b0=BY_ID[a],BY_ID[bid]
        resolution.append([a0["model"].split()[0],num(a0["pck_bboxdiag_005_pct"]-b0["pck_bboxdiag_005_pct"],3),
                           num(a0["coco_AP_pct"]-b0["coco_AP_pct"],3),num(a0["mean_pose_pipeline_ms"]/b0["mean_pose_pipeline_ms"],2)+"倍"])
    pages.append(page("模型规模与分辨率版本对照",
        fig("06_scaling_resolution","图6 规模轴为对数坐标；连线只表示同系列已发布版本的次序，不是严格控制所有训练条件后的因果曲线。右图仅对照m/l两档的输入版本。",height=275),
        t(["256×192改为384×288","PCK增量 / 百分点","AP增量 / 百分点","总延迟变化"],resolution,[205,180,180,195]),
        p("输入像素增加到2.25倍，m/l的总延迟分别约增至1.90/2.11倍，但PCK只增加约0.95/0.73个百分点。两个分辨率使用各自发布的checkpoint，不是对同一份权重只改变输入尺寸；同档名称不能消除训练差异。",True)))

    pair_rows=[]
    for c in FACTS["comparisons"]:
        a,b0=BY_ID[c["a"]],BY_ID[c["b"]]
        pair_rows.append([a["code"]+" - "+b0["code"],num(c["delta_pck_pp"],3),
                          f"{c['ci_low_pp']:.3f} - {c['ci_high_pp']:.3f}",num(c["delta_ap_pp"],3),num(c["latency_ratio"],2)])
    pages.append(page("成对差异与候选选择",
        t(["A相对B","PCK差 / 百分点","PCK差的95%区间","AP差 / 百分点","总延迟 A/B"],pair_rows,[130,150,190,145,145]),
        p("成对区间来自相同的2000次图片重采样。H相对L的PCK差区间略高于0，但幅度仍小；H相对x-384的区间包含0，未排除抽样波动。AP列只给点差，没有AP显著性检验；全部比较为探索性，未校正多重比较。"),
        t(["使用偏好","建议进入下一阶段的候选","理由"], [["较低延迟","RTMPose-m-256 / ViTPose++-S-256","总延迟约5-6 ms，精度优于最小档；应继续验证检测器与几何指标"],
            ["均衡定位表现","RTMPose-l-256 / ViTPose++-B-256","约9 ms，总体PCK约89.6%-90.1%；细小速度差不宜过度解读"],
            ["精度上限参照","RTMPose-x-384 / ViTPose++-L/H","PCK/AP较高，但耗时和规模显著增加；H不自动成为产品首选"]],[105,275,380]),
        p("这些是本机COCO姿态模块候选。下一阶段应增加固定检测器和项目拍摄场景，独立验证关键点与体态几何量；本报告没有训练/微调，也没有提供健康建议效果的实验依据。",True)))

    counts={j["joint_index"]:j["count"] for j in FACTS["joints"] if j["model_id"]==MODELS[0]["model_id"]}
    joint_rows=[[i,JOINT_NAMES[i],counts[i],f"{SIGMAS[i]:.3f}"] for i in range(17)]
    pages.append(page("附录 关节编码与OKS参数",
        t(["索引（从0开始）","COCO人体关节","本次已标注点数","COCO sigma"],joint_rows,[170,220,190,180]),
        eq(r"OKS_i=\frac{1}{|V_i|}\sum_{j\in V_i}\exp\left[-\frac{d_{ij}^{2}}{2A_i(2\sigma_j)^2}\right]",
           "OKS_i = mean_j exp[- d_ij² / (2 × A_i × (2σ_j)²)]，只对v>0的关节取平均。"),
        p("A_i为COCO标注中的area（像素²），不是PCK的框对角线；sigma为各关节容差参数。COCOeval的关键点maxDets=20，AR/AP分组遵循其原始协议。各关节计数加总为30584，11模型均一致。",True)))

    pages.append(page("附录 运行字段完整字典",
        t(["结果字段","含义与单位"], [["mean_inference_ms / p95_inference_ms","同步ORT调用的均值 / 95分位，ms/人体，包含调用固有数据传输"],
            ["preprocess_ms / decode_ms","裁剪、RGB归一化与张量构造 / 关键点解码和原图还原，ms/人体"],
            ["mean_pose_pipeline_ms / p95_pose_pipeline_ms","三部分之和的均值 / 95分位；分位数不能由三个分量的分位数直接相加"],
            ["pose_pipeline_persons_per_second","1000 / 平均总延迟(ms)，单位人体/s，不是完整视频FPS"],
            ["mean_image_processing_ms","一张图读入并处理全部已标注人体的平均耗时，包含循环与部分画图操作；与单人体延迟口径不同"],
            ["image_read_seconds / visualization_seconds","累计读图 / 骨架绘图与保存耗时，秒；不属于主延迟"],
            ["loop_seconds","逐图处理循环的实耗时，包含读图、指标累计、进度与输出准备"],
            ["session_load_seconds","创建ORT会话的耗时，秒，可能包含图优化与参数加载"],
            ["provider_probe_seconds","首次真实执行及profiling核查耗时；可能受CUDA/cuDNN冷启动影响"],
            ["warmup_seconds","默认50次预热的总耗时，秒；不计入稳定延迟"],
            ["coco_eval_seconds","从保存预测进行COCOeval的时间，秒"],
            ["measured_model_wall_seconds","单模型内部整体墙钟时间，含上述准备、循环和结果输出；不含调用函数之前的权重哈希校验"],
            ["estimated_full_sample_seconds","按已测处理量外推目标样本的估计；完整运行已有实测，本文不把估计代替实测"],
            ["weight_MiB / params_M","图和外部参数文件总大小 / 浮点initializer元素量，二者单位不同"],
            ["source_sha256 / weight_sha256","实验代码指纹 / 模型内容指纹；H使用覆盖全部分片的package指纹"]],[255,505]),
        p("环境设置中的threads只指ORT CPU线程数；模型在CUDA运行仍可能有少量CPU Shape/Gather控制节点。报告未测峰值显存、能耗、FLOPs/MACs，也没有把权重文件大小当成这些量的替代值。",True)))

    hashes=[[r["code"],r["model_id"],r["weight_sha256"][:20]+"..."] for r in MODELS]
    pages.append(page("可复核文件与分析边界",
        t(["编号","模型ID","权重内容指纹（前20位）"],hashes,[45,300,415]),
        p("原始结果："+source_dir+"；固定采样清单：pose_benchmark/samples/coco_1000_seed20261030.json。报告配套audit/checked_results.json保存完整指纹、核查记录、bootstrap设置和模型规格；tables/保存总表、逐关节表、配对差异与PCK曲线。",True),
        p("参数统计来自本机实际ONNX；架构信息来自本地RTMPose与ViTPose配置。源模型和导出差异、训练数据不一致、GT-box条件、单次硬件计时，以及COCO与项目场景的差别，都限制了结论的外推。本报告没有从少量AP点差推断普遍优胜，也没有改动原始结果。",True),
        p("主要官方参考：COCO Keypoints评测；COCO API的cocoeval.py；OpenMMLab RTMPose项目；ViTPose官方仓库；easy_ViTPose导出模型库。链接与文件入口见MD文末，PDF下方也提供可点击链接。",True),
        {"type":"links", "links":[("COCO评测","https://cocodataset.org/#keypoints-eval"),
           ("COCOeval源码","https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py"),
           ("RTMPose","https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose"),
           ("ViTPose","https://github.com/ViTAE-Transformer/ViTPose"),
           ("导出模型库","https://huggingface.co/JunkyByte/easy_ViTPose/tree/main/onnx/coco")]},
        p("标注SHA-256："+FACTS["annotation_sha256"]+"；原summary.json SHA-256："+FACTS["summary_sha256"],True),
        p("隐私清理说明：历史指纹对应清理前文件，当前文件的新旧校验映射见项目output/privacy/cleanup_manifest.json。原始预测、标注和指标数值未改动。",True)))
    return pages


def md_table(headers, rows):
    def cell(v): return str(v).replace("|", "\\|").replace("\n", "<br>")
    return "\n".join(["| "+" | ".join(map(cell,headers))+" |", "| "+" | ".join(["---"]*len(headers))+" |"]+
                     ["| "+" | ".join(map(cell,row))+" |" for row in rows])


def write_markdown(pages):
    text=["# "+TITLE,"","2026-10-30 | COCO17 | 1000张图片 | 2833个人体 | 11个模型","",
          "本MD与同名PDF依据同一份核查数据生成。配套图表位于同目录figures/，请与MD一起保留。","", "## 内容导航", ""]
    text += [f"{i}. {section['title']}" for i,section in enumerate(pages,1)]
    for section in pages:
        text += ["", "## "+section["title"], ""]
        for node in section["nodes"]:
            if node["type"]=="paragraph": text += [node["text"], ""]
            elif node["type"]=="equation": text += ["$$",node["md"],"$$",""]
            elif node["type"]=="table": text += [md_table(node["headers"],node["rows"]),""]
            elif node["type"]=="figure": text += [f"![{node['caption']}](figures/{node['name']}.png)","",node["caption"],""]
            elif node["type"]=="links":text += [" · ".join(f"[{label}]({url})" for label,url in node["links"]),""]
    text += ["## 配套表格与核查记录","", "- [模型规格与性能总表](tables/模型规格与性能总表.csv)",
             "- [逐关节PCK](tables/逐关节PCK.csv)","- [配对差异及置信区间](tables/配对差异与置信区间.csv)",
             "- [PCK阈值曲线数据](tables/PCK阈值曲线.csv)","- [完整核查与参数统计](audit/checked_results.json)",
             "- [原始1000图运行报告](../../pose_benchmark/results/benchmark_1000_with_h/report.md)",""]
    (OUT/(BASE+".md")).write_text("\n".join(text),encoding="utf-8")


def clean(s):
    return str(s).replace("\u2013","-").replace("\u2014","-").replace("\u2011","-")


def write_pdf(pages):
    pdfmetrics.registerFont(TTFont("CN","C:/Windows/Fonts/msyh.ttc",subfontIndex=0))
    pdfmetrics.registerFont(TTFont("CNBold","C:/Windows/Fonts/msyhbd.ttc",subfontIndex=0))
    pdfmetrics.registerFontFamily("CN",normal="CN",bold="CNBold",italic="CN",boldItalic="CNBold")
    styles={
        "title":ParagraphStyle("title",fontName="CNBold",fontSize=22,leading=30,textColor=colors.black,spaceAfter=10),
        "heading":ParagraphStyle("heading",fontName="CNBold",fontSize=16,leading=22,textColor=colors.black,spaceAfter=12),
        "body":ParagraphStyle("body",fontName="CN",fontSize=10.2,leading=15.2,wordWrap="CJK",spaceAfter=8),
        "small":ParagraphStyle("small",fontName="CN",fontSize=8.9,leading=13.2,wordWrap="CJK",spaceAfter=7,textColor=colors.HexColor("#394857")),
        "cell":ParagraphStyle("cell",fontName="CN",fontSize=9.2,leading=13.0,wordWrap="CJK"),
        "th":ParagraphStyle("th",fontName="CNBold",fontSize=9.2,leading=13.2,wordWrap="CJK",textColor=colors.white),
    }
    def paragraph(text,style="body"):
        return Paragraph(escape(clean(text)).replace("\n","<br/>"),styles[style])
    filename=OUT/(BASE+".pdf")
    width,height=landscape(A4)
    margin=36
    doc=SimpleDocTemplate(str(filename),pagesize=(width,height),rightMargin=margin,leftMargin=margin,
                           topMargin=36,bottomMargin=34,title=TITLE,author="正姿项目实验分析",
                           pageCompression=1)
    available=width-2*margin
    story=[]
    for index,section in enumerate(pages):
        if index:story.append(PageBreak())
        if index==0:
            story += [paragraph(TITLE,"title"),paragraph("2026-10-30  |  COCO17  |  1000张图片  |  RTX 5060 Laptop GPU","small")]
        story.append(paragraph(f"{index+1:02d}  "+section["title"],"heading"))
        for node in section["nodes"]:
            kind=node["type"]
            if kind=="paragraph":story.append(paragraph(node["text"],"small" if node["small"] else "body"))
            elif kind=="equation":story.append(paragraph(node["pdf"],"small"))
            elif kind=="table":
                cells=[[paragraph(x,"th") for x in node["headers"]]]+[[paragraph(x,"cell") for x in row] for row in node["rows"]]
                colw=node["widths"] or [available/len(node["headers"])]*len(node["headers"])
                colw=[v/sum(colw)*available for v in colw]
                table=Table(cells,colWidths=colw,repeatRows=1,hAlign="LEFT")
                table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#243f55")),
                    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f3f6f8")]),
                    ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#cbd3d8")),
                    ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),6),
                    ("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),4.5),
                    ("BOTTOMPADDING",(0,0),(-1,-1),4.5)]))
                story += [table,Spacer(1,9)]
            elif kind=="figure":
                source=OUT/"figures"/(node["name"]+".png")
                iw,ih=ImageReader(str(source)).getSize()
                scale=min(available/iw,node["height"]/ih)
                story += [Image(str(source),width=iw*scale,height=ih*scale),Spacer(1,5),paragraph(node["caption"],"small")]
            elif kind=="links":
                links="  /  ".join(f'<link href="{escape(url)}" color="#185b86">{escape(label)}</link>' for label,url in node["links"])
                story.append(Paragraph(links,styles["small"]))
    def footer(canvas, document):
        canvas.saveState();canvas.setFont("CN",8);canvas.setFillColor(colors.HexColor("#52616d"))
        canvas.drawString(margin,18,"正姿项目  |  COCO17预训练模型对照")
        canvas.drawRightString(width-margin,18,f"{document.page}")
        canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    # Keep export metadata independent of the machine's local clock settings.
    import io
    from pypdf import PdfReader, PdfWriter
    reader = PdfReader(io.BytesIO(filename.read_bytes()))
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    metadata = {str(k): str(v) for k, v in (reader.metadata or {}).items()
                if k not in ("/CreationDate", "/ModDate")}
    writer.metadata = None
    writer.add_metadata(metadata)
    with filename.open("wb") as stream:
        writer.write(stream)
    print('PDF',filename)


if __name__=="__main__":
    sections=make_pages()
    write_markdown(sections)
    write_pdf(sections)
    print('SECTIONS',len(sections))
