"""Build matching Chinese Markdown and PDF from audited WholeBody facts."""
from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import shutil
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from pypdf import PdfReader,PdfWriter

BASE='COCO1000_WholeBody133实验报告'
TITLE='COCO-WholeBody133 八模型对照实验报告'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def n(value,places=2):return '不适用' if value is None else f'{value:.{places}f}'
def p(text,small=False):return {'type':'paragraph','text':text,'small':small}
def t(headers,rows,widths=None,compact=False):return {'type':'table','headers':headers,'rows':rows,'widths':widths,'compact':compact}
def fig(name,caption,height=330):return {'type':'figure','name':name,'caption':caption,'height':height}
def page(title,*nodes):return {'title':title,'nodes':list(nodes)}


def pages(f):
    models=f['models'];codes=[m['code'] for m in models]
    by_id={m['model_id']:m for m in models};by_code={m['code']:m for m in models}
    m,l,r256,r384,s,b,vl,h=models
    def group(model,part,key):return next(v[key] for v in f['body_parts'] if v['model_id']==model['model_id'] and v['body_part_id']==part)
    def ap(model,part,key='AP_pct'):return next(v[key] for v in f['official_ap'] if v['model_id']==model['model_id'] and v['body_part_id']==part)
    pair_h_l=next(v for v in f['selected_comparisons'] if v['code_a']=='M08' and v['code_b']=='M07')
    pair_r=next(v for v in f['selected_comparisons'] if v['code_a']=='M04' and v['code_b']=='M03')
    sections=[]
    sections.append(page('结果摘要与完整性核查',
        p('本报告整理用户已经完成的正式1000张实验，仅读取保存的预测、真值、计时和算子追踪进行独立复算，没有重新执行模型推理。MD与PDF使用同一份核查数据；表格、图、代码和核查文件一并留档。'),
        t(['核查项','本次结果'],[
            ['正式记录',f"{f['run_id']}；协议{f['protocol']}；8/8模型完成，无failure文件"],
            ['共同规模','1000张图片、2803个可评测人体、139400个有效参考点；所选图片4250条原标注保留给AP'],
            ['数值核查','全部133坐标/响应、JSONL与NPZ、逐人体/部位/点表、PCK/EPE/NME/OKS和六组AP一致'],
            ['GPU证据','真实卷积检查通过；8模型均有CUDA重计算事件，CPU重计算事件均为0'],
            ['留档完整性',f"原运行{f['original_run_files']}份文件分析前后SHA256一致；图/外部参数与数据封存摘要通过"],
            ['实测总耗时',f"控制器{n(f['controller_elapsed_seconds'],3)}秒（{n(f['controller_elapsed_seconds']/60)}分钟）；启动器{n(f['startup_elapsed_seconds'],3)}秒"]], [115,645]),
        p(f"按既定主指标PCK@0.05，ViTPose++-H最高：{n(h['pck_bboxdiag_005_pct'])}%；按WholeBody AP，RTMW-L384最高：{n(r384['wholebody_AP_pct'])}%，且平均像素误差最低为{n(r384['mean_error_px'])}px。ViTPose++-S的pipeline最快，为{n(s['mean_pose_pipeline_ms'])}ms/人体。三项描述使用不同衡量标准。"),
        p(f"H相对L仅增加{n(pair_h_l['delta_pck05_pp'],3)}个PCK百分点、{n(pair_h_l['delta_wholebody_ap_pp'],3)}个AP百分点，pipeline延迟为{n(pair_h_l['pipeline_ratio_a_over_b'])}倍。其配对PCK区间包含0，本轮不足以说明H有稳定的整体优势。",True)))
    count_rows=[]
    for r in f['reference_counts']:
        count_rows.append([r['body_part'],r['possible_points_per_person'],r['persons'],r['valid_points'],n(r['share_of_valid_points_pct'])])
    sections.append(page('样本来源、有效掩码与比较范围',
        p('COCO-WholeBody v1.0验证标注与本地COCO val2017图片对齐。先筛选至少有一名非crowd人体、正且有限bbox/area、身体参考点及新增部位参考的图像，得到2076个候选ID，再用固定seed=20261109无放回随机抽1000张。没有依据模型输出选图；这不是从全部5000张不加条件均匀抽样。'),
        t(['点集','每人体最多点数','有该部位参考的人体','有效参考点','占133有效点 %'],count_rows,[150,115,165,165,165]),
        p('身体按v>0；足、脸、左手、右手按各自valid为真且v>0。v可以是浮点数，不能只保留整数1或2。遮挡但有参考位置的点仍计分，预测响应低也不删除困难点。num_keypoints只统计身体17点，不代表133点总数。'),
        p('每模型保留2803×133=372799个关键点预测，其中139400点具有有效GT参与误差评分；其余预测仍留存，不当作错点。五个原生部位互不重叠，无脸65是附加汇总行，与五部位不能相加。脸部63205有效点占45.34%，全局微平均会受到部位数量与可标注性分布影响。',True),
        p('图片ID不同不代表受试者独立。bootstrap以图片为簇，不能消除重复人物、标注误差或候选池条件带来的偏差。',True)))
    env=f['environment']
    sections.append(page('共同控制条件与本机运行环境',
        t(['项目','实际设置与含义'],[
            ['共同输入框','全部模型使用同一人工人体xywh框；不运行检测器。按模型输入宽高比校正，再以中心扩框1.25倍'],
            ['计算精度','单人体batch=1；FP32；TF32关闭；无flip test；无额外NMS；8模型逐个独立工作进程运行'],
            ['颜色与归一化','RGB，0-255尺度；均值[123.675,116.28,103.53]，标准差[58.395,57.12,57.375]；按通道(像素-均值)/标准差'],
            ['SDK任务头','DWPose/RTMW按发布pipeline采用普通仿射及SimCC双轴峰值解码，split ratio=2'],
            ['ViTPose++任务头','133点WholeBody关联头采用普通仿射、标准GaussianHeatmap默认四分之一格偏移、按热图W/H逆变换'],
            ['坐标对齐','统一还原为原图像素[133,2]，依次身体17、足6、脸68、左手21、右手21；不增删neck或重排成绘图骨架'],
            ['正式前预热','首个真实人体执行并完成结构化GPU验收，关闭profiling之后预热50次，再统计稳定延迟'],
            ['线程与后端','ONNX Runtime GPU 1.26.0；ORT CPU线程4、OpenCV线程1；会话调用同步返回NumPy输出'],
            ['卷积选项','cudnn_conv_algo_search=HEURISTIC；cudnn_conv_use_max_workspace=0；关闭运行失败自动回退'],
            ['硬件',f"{env['gpu'][0]['name']}，显存{env['gpu'][0]['memory_mib']}MiB，驱动{env['gpu'][0]['driver']}"],
            ['软件',f"Windows，Python{env['python']}，NumPy{env['numpy']}，ONNX{env['onnx']}，OpenCV{env['opencv']}，pycocotools2.0.11"],
        ],[125,635],True),
        p('这些控制使同一份人体参考被逐模型处理，比较对象仍是不同训练来源和预算的公开检查点。不同输入、训练数据、蒸馏与单任务导出会共同影响结果，不能据本轮归因某一架构因素。',True)))
    family=['CSPNeXt姿态学生；蒸馏/SimCC','CSPNeXt姿态学生；蒸馏/SimCC','RTMW全身模型/SimCC','RTMW全身模型/SimCC',
            'ViT-S；全身关联头导出','ViT-B；全身关联头导出','ViT-L；全身关联头导出','ViT-H；全身关联头导出']
    specs=[]
    for i,model in enumerate(models):
        output='133×'+('384 / 512' if model['input_height']==256 else '576 / 768') if i<4 else '133×64×48'
        specs.append([model['code'],model['model_id'],n(model['params_M'],3),n(model['weight_MiB'],1),
                      f"{model['input_height']}×{model['input_width']}",output,family[i]])
    sections.append(page('模型矩阵、参数量与输入输出差异',
        t(['编号','本次模型ID','浮点量\nM','图与参数\nMiB','输入\n高×宽','原始输出\n省略batch','方法/任务头'],specs,[35,152,58,68,70,115,162],True),
        p('模型输入为NCHW=[1,3,H,W]；SDK两项输出分别为x/y轴SimCC响应，ViTPose++为133通道热图。384×288的输入像素数为256×192的2.25倍；RTMW两版参数略有不同，不能直接视为只改变输入的纯消融。'),
        p('M=10^6个浮点initializer元素，MiB=2^20字节。本报告重新扫描实际ONNX元数据并校验权重摘要，含外部参数和可能的冻结统计/常量，不把它等同于原始训练可训练参数总量。FP32元素通常占4字节，参数M与文件MB/MiB是不同单位。'),
        p('DWPose为发布的ucoco_dw蒸馏版本，RTMW为Cocktail14发布版本；ViTPose++为easy_ViTPose导出的多任务模型WholeBody单任务图，保留++名称。不同家族训练来源不同；H主图另需393个外部参数文件，不能只比较主图文件大小。',True)))
    sections.append(page('准确性指标与计算公式',
        t(['指标','具体定义与判读'],[
            ['PCK_bboxdiag@0.05','每点欧氏像素误差d，除以所属人体未扩bbox对角线L；d/L<=0.05为命中。对全部有效参考点微平均，单位%，越高越好'],
            ['PCK_bboxdiag@0.10','同一分母，容许d/L<=0.10；阈值更宽。不能解释为固定10px，也不能换算成厘米或体态角度'],
            ['EPE / mean_error_px','所有有效点的平均欧氏距离，单位px，越低越好；受到图像/人体尺度影响'],
            ['NME / normalized_mean_error','先对每点计算d/L，再对全部有效点平均，无单位，越低越好；不是人体NME等权平均'],
            ['平均人体OKS','对每人体有效点按area和133点sigma计算OKS，再对人体等权平均；0-1，不是AP，也不是微平均PCK'],
            ['部位和逐点表','五部位、公共17、无脸65、17点细分部位及全部133点分别计算，分母随可用参考变化'],
            ['缺失/遮挡/分数','仅由GT有效性决定分母，不按预测响应删点。无参考点不按错误0分处理；低响应不等于没有预测'],
            ['百分点','从95%到96%为增加1个百分点，不是增加1%的相对比例'],
        ],[150,610]),
        p('公式：L_i = sqrt(w_i²+h_i²)，d_ij = ||预测点-参考点||；PCK(τ) = Σ有效点 1[d_ij/L_i<=τ] / 有效点数。EPE = mean(d)，NME = mean(d/L)。'),
        p('本次OKS采用exp(-d² / [2×area×(2×sigma)²])，先在人体有效点内平均。sigma随关节不同，完整133项值保留在点位定义及逐点CSV中。无脸65是从133预测取出的子集，不是原生65点模型。',True)))
    sections.append(page('官方AP、速度与抽样区间的口径',
        t(['项目','具体口径'],[
            ['WholeBody AP','按正式133点sigma，以OKS 0.50到0.95、间隔0.05的10个阈值与101个召回采样点计算，表中乘100'],
            ['AP50 / AP75 / AR','指定OKS阈值的AP，以及同协议平均召回率；AP50不是50%的关节点预测正确'],
            ['部位AP','身体17、足6、脸68、左右手21分别采用对应sigma和原生字段；全身AP与身体17 AP不能混用'],
            ['面积和数量','按作者实现使用人体area；medium为32²-96²像素²，large为96²及以上；AP/AR最多匹配每图前20个人体预测'],
            ['排序和忽略','对应部位非负原始点响应的均值为分数；GT框分数为1；无NMS。全部4250原标注保留crowd/零点忽略规则'],
            ['纯会话延迟','同步session.run，含ORT接口固有传输和等待；单位ms/人体，排除加载、首跑、profiling、预热'],
            ['Pose pipeline','裁剪/颜色/归一化+会话调用+解码/原图还原。读图、评分、绘图和写结果另计'],
            ['均值/P50/P95/P99','各人体延迟的平均、中位及95/99分位；人体/秒=1000/pipeline均值，不是完整多人视频FPS'],
            ['95%抽样区间','固定seed20261109，图片为簇，配对bootstrap2000次，取2.5/97.5百分位；保留一图全部人体与点'],
        ],[145,615],True),
        p('本次是GT框条件下的AP，不能直接与含检测器、测试增强或其他划分的论文数字对照。SimCC与热图的原始响应含义不同，均值排序保持固定约定，不宣称它们是校准过的正确概率。',True),
        p('区间仅针对PCK@0.05的全身/公共17/无脸65及模型配对差异；没有计算AP或速度区间，也没有多重比较校正。它不覆盖训练重复性、标注误差、人物关联或新拍摄场景偏差。',True)))
    acc=[]
    for model in models:
        acc.append([model['code'],n(model['pck_bboxdiag_005_pct']),f"{n(model['wholebody_pck05_ci_low'])} - {n(model['wholebody_pck05_ci_high'])}",
                    n(model['pck_bboxdiag_010_pct']),n(model['wholebody_AP_pct']),n(model['wholebody_AP50_pct']),n(model['wholebody_AP75_pct']),
                    n(model['mean_error_px']),n(model['normalized_mean_error'],5),n(model['mean_person_oks'],4)])
    sections.append(page('整体定位准确性总表',
        t(['编号','PCK.05\n% ↑','PCK.05的95%\n抽样区间','PCK.10\n% ↑','全身AP\n% ↑','AP50\n% ↑','AP75\n% ↑','EPE\npx ↓','NME\n↓','人体OKS\n↑'],acc,[36,62,118,62,65,62,62,63,78,77],True),
        p(f"PCK主指标由H以{n(h['pck_bboxdiag_005_pct'])}%取得最高点估计；WholeBody AP由RTMW-L384以{n(r384['wholebody_AP_pct'])}%最高，比H高{n(r384['wholebody_AP_pct']-h['wholebody_AP_pct'])}个百分点。RTMW-L384的EPE={n(r384['mean_error_px'])}px，也低于H的{n(h['mean_error_px'])}px。"),
        p('PCK采用统一身体框容忍范围；OKS/AP对不同部位/点位给出不同容差，还包含排序与匹配。它们衡量不同侧面，不能把其中一列叫作唯一正确率，也不能把某项最高扩展成所有用途最优。'),
        p('全部模型分母均为139400点。完整AR/面积分组、误差P95、所有阶段耗时和精度规格见配套CSV；本表的区间只属于PCK.05一列。',True)))
    sections.append(page('整体精度图与抽样波动',
        fig('01_accuracy.png','图1 左侧为PCK@0.05及图片级95%区间，横轴从局部范围起便于观察；右侧为WholeBody AP点估计，未给AP套用PCK区间。',350),
        p('看两条单模型区间是否重叠不能替代配对比较。本报告对同一重采样图片清单同时计算所有模型，再直接计算模型差值区间。小差异的含义见后面的配对表。')))
    sections.append(page('误差容忍阈值与PCK曲线',
        fig('02_pck_curves.png','图2 横轴为误差容忍阈值/原人体框对角线，纵轴为有效参考点累计命中率。展示0-0.10范围；CSV保留0-0.15完整曲线。左为133点，右为无脸65。',345),
        p('曲线越靠左上表示更多点落在较小误差范围内。整体与无脸65的排序和差距可能不同；这类图是定位误差分布，不是训练loss、学习曲线或视频时序图。'),
        p('例如120×160px人体框的对角线为200px，PCK.05允许10px误差。同样10px对小脸可能已经很大，所以还应阅读部位AP和像素误差。',True)))
    speed=[]
    for model in models:
        speed.append([model['code'],n(model['mean_preprocess_ms']),n(model['mean_inference_ms']),n(model['mean_decode_ms']),
                      n(model['mean_pose_pipeline_ms']),n(model['median_pose_pipeline_ms']),n(model['p95_pose_pipeline_ms']),
                      n(model['p99_pose_pipeline_ms']),n(model['pose_pipeline_persons_per_second'])])
    sections.append(page('稳定速度、尾部延迟与实际总耗时',
        t(['编号','预处理\nms','纯会话\nms','解码还原\nms','pipeline均值\nms ↓','P50\nms','P95\nms','P99\nms','人体/秒\n↑'],speed,[40,72,78,82,108,76,76,76,82],True),
        p(f"ViTPose++-S最快：纯会话{n(s['mean_inference_ms'])}ms，pipeline {n(s['mean_pose_pipeline_ms'])}ms，约{n(s['pose_pipeline_persons_per_second'])}人体/秒；H为{n(h['mean_pose_pipeline_ms'])}ms。这里只衡量单人体姿态模块，不包含检测/摄像/网络/界面等产品流程。"),
        t(['耗时层次','实测秒','如何解读'],[
            ['八个工作进程墙钟合计',n(f['worker_wall_seconds_sum'],3),'含数据验证、加载、探针、预热、循环、AP及模型文件收尾'],
            ['控制器整轮',n(f['controller_elapsed_seconds'],3),'含统一检查、子进程、汇总和作图；以perf_counter记录'],
            ['Windows启动器整轮',n(f['startup_elapsed_seconds'],3),'含启动包装；与控制器略有差异'],
        ],[205,115,440]),
        p('首次执行、预热和profiling全部排除在稳定延迟之外；一次运行未形成速度重复实验区间。实测约9.52分钟替代此前基于50张的耗时外推。',True)))
    sections.append(page('模型延迟与时间构成图',
        fig('03_latency.png','图3 每模型纯会话均值、完整pose pipeline均值与P95。图中单位均为毫秒/人体；较大输入及不同任务头的预处理/解码成本有区别。',340),
        p('SDK的SimCC解码成本较低，标准热图解码还要逐点做局部偏移。框裁剪输入384×288的预处理像素量更高；具体差异以拆分计时为准，不能只用参数M预测速度。')))
    sections.append(page('稳定模块耗时与完整工作进程',
        fig('04_time_components.png','图4 左：稳定pose内部三部分相加；右：单模型工作进程总耗时。循环其余包含读图、评分、写预测和示例图等；设置/收尾包含数据验证、加载、探针、预热与文件汇总。',345),
        p('完整工作进程与稳定模块耗时的范围不同。总运行时间还包含控制器核验和逐模型汇总；不能用每人体推理均值乘图像数来得到整轮时间，图像数也不等于人体数。')))
    pck_front='、'.join(m['code'] for m in models if m['pareto_pck_bboxdiag_005_pct'])
    ap_front='、'.join(m['code'] for m in models if m['pareto_wholebody_AP_pct'])
    sections.append(page('速度与准确性的折中边界',
        fig('05_accuracy_speed.png','图5 在本次点估计下，同等或更快且分数更高的模型会支配另一模型。虚线连接未被支配的候选；横轴越左越快，纵轴越高分数越高。',335),
        p(f'以PCK.05为标准的边界：{pck_front}；以WholeBody AP为标准的边界：{ap_front}。边界取决于衡量标准，本次没有给AP/速度建立区间，因此它是观察到的候选集合。'),
        p('例如S比DWPose-M更快且PCK更高，DWPose-M的WholeBody AP却更高；若目标是手脸精细定位，选择依据会与宽容PCK或低延迟目标不同。',True)))
    groups=[('body','身体17'),('foot','足6'),('face','脸68'),('lefthand','左手21'),('righthand','右手21'),('no_face65','无脸65')]
    pck_rows=[]
    for part,label in groups:
        count=next(r['valid_points'] for r in f['reference_counts'] if r['body_part_id']==part)
        pck_rows.append([label,str(count)]+[n(group(model,part,'pck_bboxdiag_005_pct')) for model in models])
    sections.append(page('五部位与无脸65点的PCK比较',
        t(['点集','参考点数']+[model['code'] for model in models],pck_rows,[100,76]+[73]*8,True),
        p(f"公共身体17点，H为{n(group(h,'body','pck_bboxdiag_005_pct'))}%，RTMW-L384为{n(group(r384,'body','pck_bboxdiag_005_pct'))}%；无脸65为{n(group(h,'no_face65','pck_bboxdiag_005_pct'))}%与{n(group(r384,'no_face65','pck_bboxdiag_005_pct'))}%。这些都是在新共同样本上的子集成绩。"),
        p('脸部PCK均接近100%，身体、足、手的PCK差异更明显。身体17中的腕点和手21中的根点按官方定义分别保留，不因为位置近似就自行合并计分。'),
        p('附表还包含各组PCK.10、EPE、NME、误差P95和有参考人体数；分母和完整数据保存在body_parts_all_metrics.csv。',True)))
    ap_table=[];epe_table=[]
    for part,label in groups[:5]:ap_table.append([label]+[n(ap(model,part)) for model in models])
    for part,label in groups:epe_table.append([label]+[n(group(model,part,'mean_error_px')) for model in models])
    sections.append(page('各部位官方AP与像素误差',
        p('上表：官方部位AP（%，越高越好）；下表：平均像素误差EPE（px，越低越好）。两表使用同一批预测与各自有效参考。',True),
        t(['部位']+codes,ap_table,[112]+[81]*8,True),
        t(['部位']+codes,epe_table,[112]+[81]*8,True),
        p(f"DWPose-L的脸部AP最高为{n(ap(l,'face'))}%、脸EPE最低为{n(group(l,'face','mean_error_px'))}px；RTMW-L384的身体、足及左右手AP均为本轮最高。H的脸AP为{n(ap(h,'face'))}%，说明宽容身体框归一化PCK与精细定位能力需要分开阅读。",True)))
    sections.append(page('分部位PCK热力图',
        fig('06_body_pck.png','图6 各部位PCK@0.05，注释为真实百分比；色标80-100用于展示小差异。全局PCK按有效点微平均；无脸65为重叠的附加汇总，不能与五部位相加。',350),
        p('133点的覆盖面更广，躯干主体仍是身体17点。应按实际产品要用的点集看局部定位，再验证依赖它们的几何参数，不能用139400点的总体分数替代所需点的可靠性。')))
    sections.append(page('分部位AP热力图',
        fig('07_body_ap.png','图7 官方部位AP：使用对应sigma、人体area、固定排序分数及匹配规则。脸/手对小误差的要求与PCK.05不同；本图不包含自行定义的无脸65 AP。',350),
        p(f"RTMW-L384与H的脸PCK分别为{n(group(r384,'face','pck_bboxdiag_005_pct'))}%和{n(group(h,'face','pck_bboxdiag_005_pct'))}%，脸AP却分别为{n(ap(r384,'face'))}%与{n(ap(h,'face'))}%。前者不能用于推断后者也接近100%。")))
    sections.append(page('分部位像素误差与细节要求',
        fig('08_body_error.png','图8 平均像素误差，较浅颜色表示更小误差。脸点多但误差尺度通常小，身体/手等少量大误差仍会影响体态几何；需结合NME、P95和AP。',345),
        p('例如两模型某部位PCK都很高，仍可能存在平均偏移或困难点大误差。逐点/逐人体表保留了这些误差，可以后续复算投影角、距离比等量；本轮没有验证健康诊断或训练建议的有效性。')))
    region_ids=[]
    for row in f['body17_regions']:
        if row['region_id'] not in region_ids:region_ids.append(row['region_id'])
    region_table=[]
    for region in region_ids:
        data=[r for r in f['body17_regions'] if r['region_id']==region]
        region_table.append([data[0]['region']]+[n(next(r['pck_bboxdiag_005_pct'] for r in data if r['model_id']==model['model_id'])) for model in models])
    sections.append(page('公共身体17点的局部表现',
        t(['身体部位']+codes,region_table,[142]+[77]*8,True),
        p('头部5点是鼻、双眼与双耳；身体双腕是身体17中的两个腕点。其余为左右一对关节。这里是按既有GT点组成的工程分组，未增加颈椎或骨盆解剖标志。'),
        p('双髋仍是较薄弱部位：本轮范围72.89%-79.98%；双肩约88.01%-92.26%。整体PCK接近96%不能替代这些局部值。头部5点也不能提供独立耳屏、C7或椎体真值。'),
        p('局部PCK/EPE/NME和点数已另存body17_regions.csv；完整133点逐点表在后面的附录，详细误差列在joints_all_metrics.csv。',True)))
    sections.append(page('公共17点部位热力图',
        fig('09_body17_regions.png','图9 公共17点的七组PCK，色标60-100。局部差异直接关系到下游参数对关键点误差的敏感性；本图只衡量原图投影位置。',350),
        p('高低肩等几何代理量还取决于拍摄视角、肩距、点位定义与误差传播。通用关节位置与临床解剖标志之间的差异，需要单独建立参考测量与重复拍摄验证。')))
    comparisons=f['selected_comparisons']
    pair_rows=[[r['code_a']+' - '+r['code_b'],n(r['delta_pck05_pp'],3),f"{n(r['ci_low_pp'],3)} - {n(r['ci_high_pp'],3)}",
                n(r['delta_wholebody_ap_pp'],3),n(r['pipeline_ratio_a_over_b']),n(r['parameter_ratio_a_over_b'])] for r in comparisons]
    sections.append(page('成对差异：收益、成本与不确定性',
        t(['A - B','PCK差异\n百分点','配对PCK差异\n95%区间','全身AP差异\n百分点','pipeline\nA/B','浮点量\nA/B'],pair_rows,[95,105,190,125,122,123],True),
        p(f"H-L的PCK差为{n(pair_h_l['delta_pck05_pp'],3)}个百分点，区间[{n(pair_h_l['ci_low_pp'],3)}, {n(pair_h_l['ci_high_pp'],3)}]包含0；AP仅高{n(pair_h_l['delta_wholebody_ap_pp'],3)}个百分点且没有AP区间。H的参数约为L的{n(pair_h_l['parameter_ratio_a_over_b'])}倍、pipeline约为{n(pair_h_l['pipeline_ratio_a_over_b'])}倍。"),
        p(f"RTMW-L384比256版PCK提高{n(pair_r['delta_pck05_pp'],3)}个百分点、AP提高{n(pair_r['delta_wholebody_ap_pp'],3)}个百分点，延迟为{n(pair_r['pipeline_ratio_a_over_b'])}倍。这是两个发布版本的共同变化，不是严格控制训练的分辨率因果消融。"),
        p('正差表示A分数更高；时间比大于1表示A更慢。配对区间共用同一图片重采样，未做多重比较校正；不能将PCK区间用于AP或速度。完整三点集共84条配对记录在CSV。',True)))
    sections.append(page('配对差异可视化',
        fig('10_paired_differences.png','图10 点为PCK.05差异，误差条为图片级配对95%区间，0线表示点估计无差异。图中的比较未校正多重检验，仍限于本次固定预训练模型与候选池。',345),
        p('不同目标会保留不同候选：低延迟可关注S；精细全身定位可关注RTMW-L384；公共17点/宽容PCK可继续比较L和H。产品最终选择还需要同一手机场景、目标点位和下游量误差的独立验证。')))
    sections.append(page('133点分布总览',
        fig('11_joints_pck.png','图11 133点逐点PCK热图；索引按官方0起始排列，白线划分身体、足、脸和双手。此图用于看整体分布，具体名称、有效点数和模型数值见附录及CSV。',330),
        p('并非每人体都有全部133个参考点；各列的有效点数随遮挡/部位valid变化。热图颜色不能替代分母，样本少的点也不应仅凭高分认定可靠。完整sigma、PCK.10、EPE、NME和误差P95均在逐点CSV中。')))
    example=f.get('example_selection')
    sections.append(page('同图叠加与脸部放大示例',
        fig('12_example.png','图12 绿色为有效参考，橙色为对应预测。按固定顺序选第一例脸/双手valid且人体框宽高至少100px的记录；未按模型分数挑例，不代表总体性能。图来自已保存预测，未重跑模型。',385),
        p('主体位置看起来接近时，放大后仍能看到脸部细节偏移。统一身体框PCK对小脸较宽，AP和像素误差提供补充。可视化仅绘制有GT的对应点，不改变任何计分分母。',True)))
    sections.append(page('对正姿项目的含义与比较边界',
        t(['问题','由本次实验支持的判断'],[
            ['模型选型','可用真实延迟与PCK/AP/局部误差选择下一阶段候选，按任务所需点集复算；不宣布某家族在所有场景优胜'],
            ['更多点的增量','133点新增覆盖主要在脸、手和足；身体主干仍为COCO17。可增加可解释的图像几何量，具体健康意义仍需验证'],
            ['与旧17/34点比较','指标名相近不等于样本/真值/点定义相同。新1000图与旧COCO子集不同，GPA34更是不同任务，不直接按总体分数跨实验排名'],
            ['后续几何验证','按目标量明确点位、视角和误差传播；优先检查局部困难点与大误差尾部，再用独立参考测量验证角度/比例及重复性'],
            ['医学边界','本轮没有C7、耳屏、椎体或骨盆前后标志真值，也没有真实3D参考；不能据这些结果计算真实颈椎曲度或证明诊断/动作建议有效'],
            ['实验局限','不同训练源/预算/输入，单次运行，筛选后的验证子集；无检测器误差、无速度重复区间，预训练污染情况未独立审计'],
        ],[145,615]),
        p('当前更合适的下一阶段是保留少量互补候选，对共同身体17点和项目真正依赖的几何参数建立统一验证；正式训练或产品阈值不由这张模型排行榜直接决定。',True)))
    sections.append(page('复现文件、审计链与资料来源',
        t(['位置','内容与用途'],[
            ['原始实验/20261109_full_cuda_001','8模型原始JSONL/NPZ、逐人体/部位/点表、AP、接口、计时、GPU追踪和实际执行代码；242文件保持不变'],
            ['本报告tables/','8模型规格/速度/准确性、48部位AP、56点集汇总、56身体细组、1064逐点、84配对、PCK曲线及有效分母'],
            ['本报告figures/','12张图：精度、阈值曲线、延迟/时间构成、折中边界、部位/逐点、配对与示例'],
            ['本报告audit/','checked_results、8份AP复算日志、原始242文件摘要、参数重扫、bootstrap数组/设置、示例选择、PDF布局和交付检查'],
            ['本报告code/','audit/plot/build/verify代码及只读ONNX元数据扫描器快照；复算不调用模型'],
            ['图/权重与数据身份','每模型图SHA256和分片大小/哈希重新核对；1000图、标注、清单的封存摘要通过'],
        ],[210,550],True),
        p('主要资料支持模型身份与协议，实际分数来自本地保存预测。作者WholeBody Python评测已保留，采用pycocotools mask后端和日期元数据兼容修改；对应库/引用及源码摘要在原运行code/third_party。',True),
        {'type':'links','items':[
            ('COCO-WholeBody','https://github.com/jin-s13/COCO-WholeBody'),('正式评测源码','https://github.com/jin-s13/xtcocoapi'),
            ('DWPose','https://github.com/IDEA-Research/DWPose'),('RTMPose/RTMW','https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose'),
            ('ViTPose','https://github.com/ViTAE-Transformer/ViTPose'),('第三方ONNX导出','https://github.com/JunkyByte/easy_ViTPose')]},
        p('原summary.json SHA256：'+f['original_summary_sha256'],True)))
    appendix=[('身体17与足6',list(range(23))),('脸68：索引23-47',list(range(23,48))),
              ('脸68：索引48-72',list(range(48,73))),('脸68：索引73-90',list(range(73,91))),
              ('左手21',list(range(91,112))),('右手21',list(range(112,133)))]
    for title,indices in appendix:
        data=[]
        for index in indices:
            records=[r for r in f['joints'] if r['joint_index']==index]
            data.append([index,records[0]['joint_name'],records[0]['labelled_keypoints']]+[
                n(next(r['pck_bboxdiag_005_pct'] for r in records if r['model_id']==model['model_id'])) for model in models])
        sections.append(page('附录：'+title+'逐点PCK@0.05',
            p('单位%；N为该点有效参考数，8模型分母一致。M01-M08对应模型矩阵。完整误差/sigma/阈值0.10见joints_all_metrics.csv。',True),
            t(['索引','官方点名','N']+codes,data,[28,168,43]+[65]*8,True)))
    return sections


def write_md(out,facts,sections):
    text=['# '+TITLE,'',facts['date']+' | 1000张 | 2803人体 | 139400参考点 | 8模型 | GPU验收通过','',
          'MD与PDF来自同一份独立复算数据。配套figures、tables、audit、code应一起保留。未重跑推理，原始运行未改。','',
          '## 内容导航','']+[f"{i+1}. {s['title']}" for i,s in enumerate(sections)]
    def cell(value):return str(value).replace('|','\\|').replace('\n','<br>')
    for section in sections:
        text+=['','## '+section['title'],'']
        for node in section['nodes']:
            if node['type']=='paragraph':text += [node['text'],'']
            elif node['type']=='table':
                text+=['| '+' | '.join(map(cell,node['headers']))+' |','| '+' | '.join(['---']*len(node['headers']))+' |']
                text+=['| '+' | '.join(map(cell,row))+' |' for row in node['rows']]+['']
            elif node['type']=='figure':text += [f"![{node['caption']}](figures/{node['name']})",'',node['caption'],'']
            elif node['type']=='links':text += [' / '.join(f'[{label}]({url})' for label,url in node['items']),'']
    (out/(BASE+'.md')).write_text('\n'.join(text)+'\n',encoding='utf-8')


def write_pdf(out,facts,sections):
    pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('CNBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
    pdfmetrics.registerFontFamily('CN',normal='CN',bold='CNBold',italic='CN',boldItalic='CNBold')
    styles={
        'title':ParagraphStyle('title',fontName='CNBold',fontSize=21,leading=27,spaceAfter=6,textColor=colors.HexColor('#203e54')),
        'heading':ParagraphStyle('heading',fontName='CNBold',fontSize=16,leading=22,spaceAfter=10,textColor=colors.HexColor('#203e54')),
        'body':ParagraphStyle('body',fontName='CN',fontSize=10,leading=14.7,wordWrap='CJK',spaceAfter=8),
        'small':ParagraphStyle('small',fontName='CN',fontSize=9,leading=12.8,wordWrap='CJK',spaceAfter=7,textColor=colors.HexColor('#374c59')),
        'cell':ParagraphStyle('cell',fontName='CN',fontSize=9.1,leading=12.5,wordWrap='CJK'),
        'compact':ParagraphStyle('compact',fontName='CN',fontSize=8.5,leading=11.2,wordWrap='CJK'),
        'header':ParagraphStyle('header',fontName='CNBold',fontSize=9,leading=12,wordWrap='CJK',textColor=colors.white),
    }
    def para(text,kind='body'):
        text=str(text).replace('\u2011','-').replace('\u2013','-').replace('\u2014','-')
        return Paragraph(escape(text).replace('\n','<br/>'),styles[kind])
    width,height=landscape(A4);margin=34;available=width-2*margin;path=out/(BASE+'.pdf')
    doc=SimpleDocTemplate(str(path),pagesize=(width,height),leftMargin=margin,rightMargin=margin,
        topMargin=28,bottomMargin=31,title=TITLE,author='正姿项目实验分析',pageCompression=1)
    story=[]
    for i,section in enumerate(sections):
        if i:story.append(PageBreak())
        if i==0:story += [para(TITLE,'title'),para(facts['date']+' | COCO-WholeBody133 | 1000张 | 8模型 | GPU验收通过','small')]
        story.append(para(f'{i+1:02d}  '+section['title'],'heading'))
        for node in section['nodes']:
            if node['type']=='paragraph':story.append(para(node['text'],'small' if node['small'] else 'body'))
            elif node['type']=='table':
                kind='compact' if node['compact'] else 'cell'
                cells=[[para(v,'header') for v in node['headers']]]+[[para(v,kind) for v in row] for row in node['rows']]
                weights=node['widths'] or [1]*len(node['headers']);columns=[v/sum(weights)*available for v in weights]
                table=Table(cells,colWidths=columns,repeatRows=1,hAlign='LEFT')
                padding=3.0 if node['compact'] else 4.0
                table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#243f55')),
                    ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f6f8')]),
                    ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#cbd5dd')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                    ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
                    ('TOPPADDING',(0,0),(-1,-1),padding),('BOTTOMPADDING',(0,0),(-1,-1),padding)]))
                story += [table,Spacer(1,8)]
            elif node['type']=='figure':
                source=out/'figures'/node['name'];iw,ih=ImageReader(str(source)).getSize();scale=min(available/iw,node['height']/ih)
                story += [Image(str(source),width=iw*scale,height=ih*scale),Spacer(1,5),para(node['caption'],'small')]
            elif node['type']=='links':
                story.append(Paragraph(' / '.join(f'<link href="{escape(url)}" color="#185b86">{escape(label)}</link>' for label,url in node['items']),styles['small']))
    def footer(canvas,document):
        canvas.saveState();canvas.setFont('CN',8);canvas.setFillColor(colors.HexColor('#52616d'))
        canvas.drawString(margin,16,'正姿项目 | COCO-WholeBody133 | GT框 | GPU验收通过')
        canvas.drawRightString(width-margin,16,str(document.page));canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    reader=PdfReader(io.BytesIO(path.read_bytes()));writer=PdfWriter();writer.clone_document_from_reader(reader)
    metadata={str(k):str(v) for k,v in (reader.metadata or {}).items() if k not in ['/CreationDate','/ModDate']}
    writer.metadata=None;writer.add_metadata(metadata)
    if '/Metadata' in writer._root_object:del writer._root_object['/Metadata']
    with path.open('wb') as stream:writer.write(stream)
    final=PdfReader(path)
    save(out/'audit/pdf_layout.json',{'planned_sections':len(sections),'pdf_pages':len(final.pages),
        'page_text_lengths':[len(p.extract_text() or '') for p in final.pages],
        'metadata':{str(k):str(v) for k,v in (final.metadata or {}).items()}})
    print('PDF pages:',len(final.pages),'planned sections:',len(sections),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();out=args.out.resolve()
    if (out/'audit/report_finalized.json').exists():raise RuntimeError('report finalized; choose another analysis ID')
    facts=read(out/'audit/checked_results.json');sections=pages(facts)
    save(out/'audit/report_content.json',sections);write_md(out,facts,sections);write_pdf(out,facts,sections)
    shutil.copyfile(__file__,out/'code'/Path(__file__).name)
    print('Built:',out/(BASE+'.pdf'),flush=True)


if __name__=='__main__':main()
