"""One audited content model for the Chinese Markdown and paginated PDF."""
from __future__ import annotations
import io,json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from pypdf import PdfReader,PdfWriter

OUT=Path(__file__).resolve().parents[1]
TITLE='Sapiens2-5B 教师候选对照实验报告'
BASE='Sapiens2-5B_COCO1000实验报告'
def n(v,d=2):return '不适用' if v is None else f'{v:.{d}f}'
def p(text,small=False):return {'type':'paragraph','text':text,'small':small}
def t(headers,rows,widths=None,compact=False):return {'type':'table','headers':headers,'rows':rows,'widths':widths,'compact':compact}
def fig(name,caption,height=330):return {'type':'figure','name':name,'caption':caption,'height':height}
def page(title,*nodes):return {'title':title,'nodes':list(nodes)}
def save(path,value):Path(path).write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))

def content(f):
    models=f['models'];by={r['model_id']:r for r in models};teacher=models[-1];h=by['vitpose-plus-h-133'];rt=by['rtmw-l-384']
    summary=f['summary'];env=f['environment'];full=f['run_id'];parts={(r['model_id'],r['body_part_id']):r for r in f['parts']}
    pairs={(r['model_b'],r['group']):r for r in f['paired_differences']}
    sections=[]
    sections.append(page('本次结论与核查结果',
        p('本报告基于用户从云端取回的实验归档，独立复算已保存坐标与计时，不重新运行姿态网络。正式范围为同一1000张COCO图片、2803个人体，比较Sapiens2-5B与8个既有模型；原始归档、失败记录及阶段输出均保留。'),
        t(['项目','本次核查结果'],[
          ['正式实验',full+'；1000张 / 2803人体 / 37425个公共有效参考点'],
          ['原始文件','归档内256个文件已安全还原；各阶段校验清单匹配，分析前后SHA256一致'],
          ['GPU执行','4090 D；BF16；batch=1；无flip；真实CUDA算子及3704个内核事件通过'],
          ['公共23点PCK@0.05',n(teacher['pck_public23_pct'],3)+'%，9个检查点中第3；ViTPose++-H为'+n(h['pck_public23_pct'],3)+'%'],
          ['足6点',f"PCK {n(teacher['pck_foot6_pct'],3)}%，足AP {n(teacher['foot6_AP_pct'],3)}%，本组最高"],
          ['速度与总时间',f"pipeline {n(summary['runtime']['pipeline_ms']['mean'],3)}ms/人体；正式阶段{n(summary['wall_seconds']/60)}分钟；三阶段控制器{n(f['series_wall_seconds']/60)}分钟"]],[125,635],True),
        p('结论：保留Sapiens2作为足部及新增标志点的教师候选；当前结果不支持由它统一替换所有既有教师。身体关节点仍需按部位选择，面部候选对应关系尚未通过严格验证。')))
    stage_rows=[]
    for stage in f['stages']:
        stage_rows.append([stage['run_id'],stage['state'],str(stage.get('images','-')),str(stage.get('persons','-')),n(stage['wall_seconds'],3),
                           '配置缺失，未启动推理' if stage['state']=='failed' else ('三阶段成功控制器' if stage['kind']=='series' else '源码快照与CUDA证据通过')])
    sections.append(page('实验留档与完整性审计',
        t(['运行编号','状态','图片','人体','墙钟秒','说明'],stage_rows,[210,65,55,55,100,275],True),
        p('两次早期失败控制器均停在缺少config.json，未产生正式预测；成功控制器为series_003。本报告只以full_001为正式成绩，不将5张或50张结果当作最终结果。正式阶段resumed_persons=0，没有复用中断人体的计时。'),
        p('核查内容：图片与人体ID一一对齐；308点JSONL与NPZ一致；69点投影及缺项一致；PCK/EPE/NME/P95与逐点/部位/人体表一致；9模型身体/足AP重算一致；同步计时统计一致；执行路径与源码快照摘要一致。'),
        p('权重身份以锁定revision、SHA256、云端校验代码和运行记录追溯。20.48GB权重未回传，因此本次没有在本机再次读取大权重计算摘要；不能把记录核查写成本机重新验权或重新推理。',True)))
    sections.append(page('固定样本、真值与评测点集',
        t(['项目','定义与数量'],[
          ['图片来源','复用既有COCO-WholeBody v1.0验证子集；2076张符合人体/新增部位条件的候选中，以seed=20261109无放回选1000张'],
          ['人体及忽略记录','2803个可评测人体；所选图片4250条原标注保留用于COCO忽略规则'],
          ['身体17点','31240个有效参考点；2803个人体有至少一个有效身体点'],
          ['足6点','6185个有效参考点；1316个人体有至少一个有效足点'],
          ['严格共同范围','身体17 + 足6 = 23点；37425个有效点按点数微平均'],
          ['原69点参考','COCO可提供身体17、足6、面38共61种目标点的部分参考，总有效参考72748点；本轮GPA8无真值'],
          ['面部候选评测','18种名义对应锚点，16734个有效参考；单列供映射核查，不并入23点主指标'],
        ],[135,625],True),
        p('身体按GT可见性v>0；足及面部还要求各自valid为真。v=1遮挡但已标位置和v=2可见均参与，浮点可见性也按大于0处理。预测响应低不删点，无真值不算错误；不同部位的分母不能直接相加为新的独立样本数。'),
        p('本轮没有新下载专项数据，也没有308点完整真值。当前1000张已用于验证和选型，后续学生训练需另取训练划分，保留独立验证/测试。',True)))
    sections.append(page('实际环境与推理控制条件',
        t(['设置','实际值与含义'],[
          ['硬件',f"{env['gpu_name']}；总显存{n(env['total_vram_MiB'],1)}MiB；计算能力8.9"],
          ['运行环境',f"Python {env['python']}；PyTorch {env['packages']['torch']}；CUDA {env['torch_cuda']}；Transformers {env['packages']['transformers']}"],
          ['核心依赖','NumPy1.26.4 / Pillow11.3.0 / SciPy1.15.3 / pycocotools2.0.11 / accelerate1.15.0 / HFHub1.5.0'],
          ['计算设置','单人体batch=1，BF16，TF32关闭；不做flip test；内置SDPA，限定融合后端；CPU线程4'],
          ['输入框','共享GT人体xywh框；不运行检测器。原生预处理按输入宽高比校正，中心扩框1.25倍'],
          ['输入与颜色','RGB，NCHW=[1,3,1024,768]；像素/255，均值[0.485,0.456,0.406]，标准差[0.229,0.224,0.225]；逐通道归一化'],
          ['输出与解码','原始热图[1,308,256,192]；原生UDP/DARK，kernel_size=11，threshold=None，返回原图像素坐标'],
          ['点序对齐','COCO左右腕分别取原生62/41；足6取15-20。不能直接把原生前23项截成COCO23'],
          ['预热与留档','预检预热5次，pilot/full各50次；先真实profile，再预热，再计时；实际执行已保存的源码快照'],
        ],[130,630],True),
        p('8个旧模型仅读取原实验保存的坐标与响应，在同一参考点集重评分；没有在4090 D重新执行。它们原为5060 Laptop、ORT、FP32，不能与本轮PyTorch/BF16计时直接排名。')))
    spec_rows=[]
    for i,r in enumerate(models):
        output=('133通道SimCC' if i<4 else '133×64×48热图') if i<8 else '308×256×192热图'
        family=('CSPNeXt/SimCC' if i<2 else 'RTMW/SimCC') if i<4 else ('ViT/全身关联头' if i<8 else 'ViT/原生1K姿态头')
        spec_rows.append([r['code'],r['model_id'],n(r['params_M'],3),f"{r['input_height']}×{r['input_width']}",output,family])
    sections.append(page('模型规格与参数量口径',
        t(['编号','模型ID','浮点量/参数量 M','输入高×宽','原始输出（省略batch）','方法'],spec_rows,[40,195,110,95,175,145],True),
        p('Sapiens2实测完整网络参数为5,120,198,644个，即5120.199M或5.120B，另有19个buffer元素；这是姿态网络整体计数，不能简单把“5B”标签当作精确总数。HF权重文件为20,480,899,148字节；运行时按BF16加载。'),
        p('旧模型M来自已封存的ONNX浮点initializer元素量，可能含融合常量/冻结统计；Sapiens2来自PyTorch parameter.numel求和。两种口径已分别标明，不能当作严格统一的原始训练可训练参数消融。M=10^6，B=10^9，MiB=2^20字节。'),
        p('1024×768的输入像素数为256×192的16倍、384×288的约7.11倍。输入是人体ROI；放大低清原图不能恢复其本来没有的细节。不同检查点训练来源、任务头、精度与输入均不同，差异不能只归因于参数量。',True)))
    sections.append(page('准确性、速度与区间的衡量标准',
        t(['指标','具体定义及解释'],[
          ['PCK_bboxdiag@0.05 / @0.10','每点欧氏误差d，除以所属人体未扩框对角线L；d/L≤0.05或0.10为命中。所有有效点微平均，单位%，越高越好'],
          ['EPE / mean_error_px','有效点欧氏距离的平均值，单位px，越低越好；图像及人体尺度影响数值，不能直接解释成厘米'],
          ['NME','先对每点计算d/L，再对全部有效点平均，无单位；不是先按人体等权平均'],
          ['P95定位误差','95%的有效点像素误差不超过此值；与计时P95的对象不同'],
          ['GT框身体/足AP','各自按OKS=0.50至0.95、步长0.05计算COCO式AP；area和逐点sigma参与OKS；不含检测器误差'],
          ['AP排序响应','身体以17点非负响应均值排序，足以6点非负响应均值排序；人工框分数为1，无额外NMS；PCK不受排序影响'],
          ['AP50 / AP75 / AR','AP50/75只采用指定OKS阈值；AR为召回指标，不是“50%或75%的关键点正确”'],
          ['95%抽样区间','按图片为簇，2000次bootstrap，seed=20261112；各模型共享重采样索引形成配对差异区间；未校正多重比较'],
          ['原始响应','热图峰值，不是已校准正确概率，也不是位置置信范围；本轮未做可信度校准'],
        ],[150,610],True),
        p('公式：L_i=sqrt(w_i²+h_i²)，d_ij=||预测点-参考点||。PCK(τ)=Σ有效点1[d_ij/L_i≤τ] / 有效点数；EPE=mean(d)，NME=mean(d/L)。PCK与AP衡量规则不同，其数值不能互换。',True),
        p('报告里的95%区间是汇总PCK的图片抽样区间，不是每个关节点的位置可信范围。本轮没有训练不确定性分支、校准响应或建立物理测量区间。',True)))
    main_rows=[]
    for r in models:
        main_rows.append([r['code'],n(r['pck_public23_pct'],3),n(r['pck_body17_pct'],3),n(r['pck_foot6_pct'],3),
            n(r['body17_AP_pct'],3),n(r['foot6_AP_pct'],3),n(r['mean_error_public23_px'],3),n(r['normalized_mean_error'],5),
            n(r['pck_public23_010_pct'],3)])
    sections.append(page('九模型同图公共点准确性总表',
        t(['编号','公共23\nPCK.05 %','身体17\nPCK.05 %','足6\nPCK.05 %','身体\nAP %','足\nAP %','公共23\nEPE px','公共23\nNME','公共23\nPCK.10 %'],main_rows,[40,90,90,90,85,85,90,100,90],True),
        p(f"公共23点PCK最高为M08 ViTPose++-H（{n(h['pck_public23_pct'],3)}%），其次M07 ViTPose++-L，再次M09 Sapiens2。Sapiens2的公共23点EPE最低点估计为{n(teacher['mean_error_public23_px'],3)}px，但相对RTMW-L384仅低{n(rt['mean_error_public23_px']-teacher['mean_error_public23_px'],3)}px；NME并非最优。"),
        p(f"身体AP最高点估计为Sapiens2 {n(teacher['body17_AP_pct'],3)}%，比RTMW-L384高{n(teacher['body17_AP_pct']-rt['body17_AP_pct'],3)}个百分点；本轮没有AP置信区间，不将此微小差别宣称为稳定优势。足PCK与足AP均由Sapiens2取得本组最高点估计。"),
        p('此前133点报告中的ViTPose++-H整体PCK为96.012%，包含大量面部参考；本次同一H坐标仅评身体与足23点，得到91.621%。不能把Sapiens2的23点91.252%直接与旧133点96.012%相减。更早17点实验的抽样也不同，不混入这张同图对照表。',True)))
    sections.append(page('PCK点估计与图片级95%区间',
        fig('01_accuracy_intervals.png','图1 各点集使用同一组1000张图片重采样。图中分别显示各模型区间；比较两模型应看配对差异区间，不能只凭两条区间是否相交。',350),
        p(f"Sapiens2公共23点PCK为{n(teacher['pck_public23_pct'],3)}%，95%区间[{n(teacher['pck_ci_low_pct'],3)}, {n(teacher['pck_ci_high_pct'],3)}]。区间描述当前样本的抽样变化，不包含标签偏差、域迁移或未测姿态引入的全部不确定性。",True)))
    sections.append(page('身体AP与足部AP',
        fig('02_body_foot_AP.png','图2 两部位分别按其GT与sigma评测，图中没有AP区间；不能与作者308点基准或本地133点全身AP直接相减。',350),
        p(f"Sapiens2足AP为{n(teacher['foot6_AP_pct'],3)}%，相对RTMW-L384高{n(teacher['foot6_AP_pct']-rt['foot6_AP_pct'],3)}个百分点，相对ViTPose++-H高{n(teacher['foot6_AP_pct']-h['foot6_AP_pct'],3)}个百分点。AP优势还受匹配、area与响应排序共同影响。",True)))
    part_rows=[]
    for part in ['head5','shoulders','elbows','wrists','hips','knees','ankles','left_foot','right_foot']:
        s=parts[('sapiens2-5b',part)];hh=parts[('vitpose-plus-h-133',part)];rr=parts[('rtmw-l-384',part)]
        part_rows.append([s['body_part'],str(s['labelled_keypoints']),n(s['pck_bboxdiag_005_pct']),n(hh['pck_bboxdiag_005_pct']),n(rr['pck_bboxdiag_005_pct']),
             n(s['pck_bboxdiag_005_pct']-hh['pck_bboxdiag_005_pct']),n(s['pck_bboxdiag_005_pct']-rr['pck_bboxdiag_005_pct']),n(s['mean_error_px']),n(s['p95_error_px'])])
    sections.append(page('各部位准确性与主要对照',
        t(['部位','有效点','Sapiens2\nPCK %','ViTPose-H\nPCK %','RTMW384\nPCK %','S-H\n百分点','S-R\n百分点','S EPE\npx','S P95\npx'],part_rows,[95,75,85,85,85,80,80,90,85],True),
        p('双髋仍是主要薄弱部位：Sapiens2双髋PCK@0.05仅76.921%，EPE约9.59px；放宽到0.10后为94.087%。容差放宽后的高分不能代替精确骨盆标志、物理尺度或体态角度效度。'),
        p('表中S-H和S-R是点估计差，不代表每个局部差异均达到统计显著。完整9模型12部位和23个逐点结果均随报告提供CSV。',True)))
    sections.append(page('局部部位热力图',fig('04_body_regions.png','图3 使用70-100色标，格内数字为PCK@0.05百分比。整体分数掩盖的局部差异，需要在教师选择和下游指标误差验证中单独处理。',365)))
    sections.append(page('全部23个严格公共点热力图',fig('05_public23_joints.png','图4 所有模型与关节点使用相同索引和参考掩码。左右髋、足跟、足趾等点的类别必须与后续几何量定义一致。',350),
        p('人体框通常覆盖完整躯体，5%的框对角线容差可能远大于某些精细解剖变化。PCK较高并不自动保证头颈角度、足部轴线或面部对称量的误差足够小。',True)))
    sections.append(page('随误差容差变化的命中曲线',fig('03_pck_threshold_curves.png','图5 公共23点的PCK曲线，横轴为允许误差占原始人体框对角线的百分比；竖线为预设主阈值5%。',350),
        p('曲线展示主阈值以外的误差分布，避免只按一个数字选择教师。本次没有更改正式阈值，也没有根据曲线重新挑选有利样本。',True)))
    pair_rows=[]
    for name in ['vitpose-plus-h-133','vitpose-plus-l-133','rtmw-l-384']:
        for group,cn in [('public23','公共23'),('body17','身体17'),('foot6','足6')]:
            r=pairs[(name,group)];pair_rows.append([name,cn,n(r['delta_pck_pp'],3),f"[{n(r['ci_low_pp'],3)}, {n(r['ci_high_pp'],3)}]"])
    sections.append(page('成对PCK差异与不确定性',
        t(['对照模型B','点集','Sapiens2 - B（百分点）','图片级配对95%区间'],pair_rows,[255,90,180,235],True),
        p('Sapiens2相对H的公共23点差为-0.369个百分点，区间[-0.721,-0.029]；身体17差为-0.752个百分点。相对RTMW-L384，公共23和身体17区间均包含0。'),
        p('足6相对H、L、RTMW-L384的差异区间均为正，支持其在本次样本中的足部定位收益。上述区间未校正多重比较，不能扩大为任意场景、任意模型训练方案或疾病测量上的保证。',True)))
    sections.append(page('成对差异可视化',fig('07_paired_differences.png','图6 点为差异点估计，误差条为配对95%区间；0线右侧表示Sapiens2 PCK更高，左侧更低。',370)))
    timing_rows=[[{'preprocess_ms':'预处理及H2D','forward_ms':'同步前向墙钟','decode_ms':'解码及D2H','pipeline_ms':'完整pose pipeline','cuda_forward_ms':'CUDA事件前向'}[r['component']],
                  n(r['mean'],3),n(r['median'],3),n(r['p95'],3),n(r['p99'],3)] for r in f['runtime']]
    sections.append(page('速度、显存与实际总耗时',
        t(['计时范围','平均 ms/人体','中位 ms/人体','P95 ms/人体','P99 ms/人体'],timing_rows,[220,135,135,135,135],True),
        t(['资源/总耗时','实测值及统计范围'],[
          ['每秒人体数',n(summary['runtime']['persons_per_second'],3)+'人体/秒；不是多人视频FPS'],
          ['模型加载',n(summary['model_details']['load_seconds'],3)+'秒；不含此前权重/图片校验'],
          ['2803人体pipeline合计',n(sum(r['sum_seconds'] for r in f['runtime'] if r['component']=='pipeline_ms'),3)+'秒；不含读图、评分、保存、绘图'],
          ['正式循环 / 正式阶段',n(summary['loop_seconds_this_invocation'],3)+'秒 / '+n(summary['wall_seconds'],3)+'秒'],
          ['成功控制器总耗时',n(f['series_wall_seconds'],3)+'秒，包含5/50/1000阶段及控制器检查，不含先前下载与两次失败尝试'],
          ['PyTorch峰值显存',f"allocated={n(summary['peak_allocated_MiB'],1)}MiB（{n(summary['peak_allocated_MiB']/1024,3)}GiB）；reserved={n(summary['peak_reserved_MiB'],1)}MiB"],
        ],[225,535],True),
        p('显存计数窗口在预热后重置，数值是PyTorch分配/保留统计，不是整个进程或整卡总显存，也不代表模型加载及profiling的全程最大值。旧模型原设备和后端不同，本报告不据此做统一速度排名。',True)))
    sections.append(page('pipeline组成与延迟分布',
        fig('06_runtime_breakdown.png','图7 同步前向占主要耗时。preprocess含裁剪/归一化、H2D及同步；decode含UDP/DARK、D2H及坐标核查。CUDA事件前向与同步前向墙钟单独统计，不能相加。',315),
        p('正式模型循环约18.22分钟，阶段墙钟约25.43分钟。差额包含文件验证、GPU验收、预热、评分、旧预测重评分和报告输出，不能全部解释为“GPU推理慢”或全部归为磁盘读图。',True)))
    history=json.loads((OUT/'audit/historical_runtime.json').read_text(encoding='utf-8'))
    hist={r['model_id']:r for r in history['models']}
    sections.append(page('历史8模型速度参考：另列硬件与后端',
        p('以下为2026-11-09已封存实验的历史速度，不是本次4090 D实测。它们使用RTX 5060 Laptop GPU、ONNX Runtime、FP32、batch=1、无flip；本次只重新评分其坐标。'),
        t(['编号','历史模型','ORT同步推理均值\nms/人体','历史pipeline均值\nms/人体','历史pipeline P95\nms/人体'],
          [[r['code'],r['model_id'],n(hist[r['model_id']]['mean_inference_ms'],3),n(hist[r['model_id']]['mean_pose_pipeline_ms'],3),n(hist[r['model_id']]['p95_pose_pipeline_ms'],3)] for r in models[:-1]],
          [55,250,155,155,145],True),
        p('ORT纯推理为同步session.run，含其固有传输及等待；历史pipeline含裁剪、归一化、解码和坐标还原，排除读图。虽然同样按人体计时，但设备、库、精度、输入和数据流均与本次不同，不能把这张表与Sapiens2延迟合并排序或计算架构加速比。'),
        p('若需要统一部署比较，应在同一目标设备与明确的后端/精度设置下重新计时，同时保持相同人体框、样本、预热与统计范围；本轮没有执行该新增对照。',True)))
    sections.append(page('原69点覆盖与缺项边界',
        t(['原69组成','Sapiens2当前映射','本批GT','报告处理'],[
          ['身体17 + 足6','23项严格公共对应','37425个有效参考','主表、身体/足AP及局部误差'],
          ['面38中的18项','仅名义对应候选','16734个有效参考','单列候选PCK/EPE，不合并主表'],
          ['其余面20项','没有确认对应','仍可能有原面部参考','Sapiens2保持null/NaN，不插值补造'],
          ['GPA头颈躯干8项','模型没有对应GPA链','这批COCO无真值','保持缺项，不计算GPA或完整69分数'],
        ],[140,215,185,220],True),
        fig('08_target69_coverage.png','图8 灰色为未评测，不是0分；横轴隔项显示ID，全部69项见CSV。旧模型的更多面部目标覆盖不等于精度优势。',235),
        p('完整308点原始预测留档仅供溯源；69格式是固定槽位及映射掩码，并不代表69项均有效。当前未产出完整69/308真值准确率、133点全身AP或医学诊断分数。',True)))
    face_rows=[[r['model_id'],str(r['evaluated_points']),n(r['pck_bboxdiag_005_pct'],3),n(r['mean_error_px'],3),n(r['normalized_mean_error'],5)] for r in f['face_candidates']]
    sections.append(page('18个面部候选点：只作对应关系核查',
        t(['模型','有效候选参考数','候选PCK.05 %','候选EPE px','候选NME'],face_rows,[270,140,130,110,110],True),
        p('Sapiens2候选面部PCK约97.843%，但EPE约3.980px；DWPose-L的同18个COCO目标EPE约0.858px。Sapiens2锚点仍未确认与COCO标注严格等价，因此这一差异同时包含潜在语义不一致，不能直接当作原生308脸点精度排名。'),
        p('此处PCK仍使用整个人体框对角线，精细面部误差容易被较宽容差掩盖。不能把接近100%的候选PCK解释为五官测量准确、面部对称诊断有效或已优于密集面部工具。面部严格验证需要确认点名/左右/定义，并采用适合任务的尺度与独立参考。',True)))
    sections.append(page('候选面部PCK与像素误差的不同含义',fig('09_face_candidate_metrics.png','图9 同一组18项候选的两种指标；较高的框归一化PCK可以与明显的局部像素误差并存。',350)))
    sections.append(page('面部候选对应的原始叠加示例',
        fig('10_face_alignment_examples.png','图10 直接使用云端保存的前5份面部核查图。绿色为原69面38中有效参考，蓝色只绘制18个候选锚点；点数不同本身不代表漏检。原始图见alignment_checks。',275),
        p('可见样例包含低细节、侧向与倾斜等情况；蓝色与绿色在部分区域存在偏移，但这些图未逐点标号，也不是随机抽取的独立审阅集。因此仅作定性核查，不在本报告中将候选状态改为“已确认”。',True)))
    sections.append(page('身体与足部的首样本叠加',fig('11_first_person_overlay.png','图11 绿色为已有有效GT，橙色为23点预测。无参考位置的预测仍保存；单个可视化不能代替全量计分或下游测量验证。',360)))
    sections.append(page('教师选型与下一步建议',
        t(['工作项','基于本次证据的建议'],[
          ['教师分工','保留Sapiens2足部教师候选；身体部分继续对照ViTPose++-H/L与RTMW-L384，按目标部位而非总参数量选型'],
          ['面部及新增点','先确认18项候选的逐点语义和参考尺度；额外308点需有独立对应真值才可评价，不能由教师自标证明其准确'],
          ['原69缺项','GPA躯干8点仍需独立教师/数据路线；不要用neck或皮肤表面标志冒充GPA内部骨架链'],
          ['训练准备','另外取训练划分产生伪标签，保留教师坐标、来源、可用掩码与原始响应；本1000图留作选型/验证，不混入新的独立测试承诺'],
          ['可信度与几何量','热图峰值需单独校准；先定义角度/对称量的容许误差并检验误差传播，再提供可读建议'],
          ['部署和成本','5B更适合离线候选教师；实际产品可评估蒸馏或更小学生。本轮没有训练学生或测定移动端部署能力'],
        ],[135,625],True),
        p('本轮测量的是二维关节点定位及运行成本，没有验证侧弯、颈椎、骨盆或腿脚疾病诊断。模型规模、点数和通用定位分数都不能替代特定物理指标的真实测量效度。')))
    joints=[r for r in f['joints'] if r['model_id']=='sapiens2-5b']
    jr=[[str(r['joint_index']),r['joint_cn'],str(r['labelled_keypoints']),n(r['pck_bboxdiag_005_pct']),n(r['pck_bboxdiag_010_pct']),n(r['mean_error_px']),n(r['normalized_mean_error'],5),n(r['p95_error_px'])] for r in joints]
    sections.append(page('附录：Sapiens2全部23点明细',t(['序号','关节点','有效参考','PCK.05 %','PCK.10 %','EPE px','NME','P95 px'],jr,[45,115,100,100,100,90,110,100],True)))
    aps=[r for r in f['official_ap'] if r['model_id']=='sapiens2-5b']
    apr=[[r['body_part_id']]+[n(r[k]) for k in ['AP_pct','AP50_pct','AP75_pct','AP_medium_pct','AP_large_pct','AR_pct']] for r in aps]
    sections.append(page('附录：AP分项、复现与文件索引',
        t(['点集','AP %','AP50 %','AP75 %','AP中等 %','AP大 %','AR %'],apr,[150,100,100,100,110,100,100],True),
        p('AP中等/大按GT标注area分组，COCO默认medium=32²至96²、large≥96²像素²；不是网络输入分辨率。完整AP和AR分项见tables/official_AP.csv及audit/ap_*.txt。'),
        t(['随附文件','用途'],[
          ['audit/checked_results.json','同一份已核验事实，驱动MD、PDF及图表'],
          ['tables/','9模型总表、部位/逐点、69覆盖、面18、AP、PCK曲线、区间、配对差异、计时共10份CSV'],
          ['figures/','11幅可复用PNG图；报告内逐项解释'],
          ['audit/original_files_before.json及after','256个源文件的前后摘要；received_archive.json记录原压缩包及launch.log身份'],
          ['code/','审计、绘图、排版与交付验证源码；本报告未修改或执行归档姿态网络'],
        ],[270,490],True),
        p('复现顺序：使用原评测CPU分析依赖执行code/audit_sapiens2_report.py、code/plot_sapiens2_report.py，再使用含ReportLab和pypdf的文档环境执行code/build_sapiens2_report.py，最后运行code/verify_sapiens2_report.py。报告目录和原始回收目录保留完整相对结构。',True),
        p('原始来源：本项目已封存的WholeBody133模型规格与坐标；COCO-WholeBody v1.0参考；facebook/sapiens2-pose-5b固定revision ada1f29aa1fd454ca28665c700923a0101b6b24f。外部来源与许可链接保留在源码快照和原SETUP说明；本文实测数值以回收归档和复算结果为依据。',True)))
    return sections

def write_md(sections,f):
    text=['# '+TITLE,'',f"日期：{f['date']}。正式运行：`{f['run_id']}`；分析编号：`{f['analysis_id']}`。",'']
    def cell(v):return str(v).replace('|','\\|').replace('\n','<br>')
    for i,section in enumerate(sections,1):
        text+=['## '+str(i)+'. '+section['title'],'']
        for node in section['nodes']:
            if node['type']=='paragraph':text+=[node['text'],'']
            elif node['type']=='table':
                text+=['| '+' | '.join(map(cell,node['headers']))+' |','| '+' | '.join(['---']*len(node['headers']))+' |']
                text+=['| '+' | '.join(map(cell,row))+' |' for row in node['rows']];text+=['']
            elif node['type']=='figure':text+=['!['+node['caption']+'](figures/'+node['name']+')','',node['caption'],'']
    (OUT/(BASE+'.md')).write_bytes(('\n'.join(text)+'\n').encode('utf-8'))

def write_pdf(sections,f):
    pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('CNBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
    pdfmetrics.registerFontFamily('CN',normal='CN',bold='CNBold',italic='CN',boldItalic='CNBold')
    styles={
      'title':ParagraphStyle('title',fontName='CNBold',fontSize=20,leading=26,spaceAfter=6,textColor=colors.HexColor('#223f55')),
      'heading':ParagraphStyle('heading',fontName='CNBold',fontSize=15.5,leading=22,spaceAfter=10,textColor=colors.HexColor('#223f55')),
      'body':ParagraphStyle('body',fontName='CN',fontSize=10,leading=15,wordWrap='CJK',spaceAfter=8),
      'small':ParagraphStyle('small',fontName='CN',fontSize=9,leading=13,wordWrap='CJK',spaceAfter=7,textColor=colors.HexColor('#455762')),
      'cell':ParagraphStyle('cell',fontName='CN',fontSize=9.1,leading=12.5,wordWrap='CJK'),
      'compact':ParagraphStyle('compact',fontName='CN',fontSize=8.5,leading=11.2,wordWrap='CJK'),
      'head':ParagraphStyle('head',fontName='CNBold',fontSize=8.8,leading=12,wordWrap='CJK',textColor=colors.white)}
    def para(text,kind='body'):
        value=str(text).replace('\u2011','-').replace('\u2013','-').replace('\u2014','-')
        return Paragraph(escape(value).replace('\n','<br/>'),styles[kind])
    width,height=landscape(A4);margin=34;available=width-2*margin;path=OUT/(BASE+'.pdf')
    doc=SimpleDocTemplate(str(path),pagesize=(width,height),leftMargin=margin,rightMargin=margin,topMargin=28,bottomMargin=30,
                          title=TITLE,author='正姿项目实验分析',pageCompression=1)
    story=[]
    for i,section in enumerate(sections):
        if i:story.append(PageBreak())
        if i==0:story.extend([para(TITLE,'title'),para(f['date']+' | COCO1000 | 9检查点公共23点对照 | 原始结果独立复算','small')])
        story.append(para(f'{i+1:02d}  '+section['title'],'heading'))
        for node in section['nodes']:
            if node['type']=='paragraph':story.append(para(node['text'],'small' if node['small'] else 'body'))
            elif node['type']=='table':
                kind='compact' if node['compact'] else 'cell'
                cells=[[para(v,'head') for v in node['headers']]]+[[para(v,kind) for v in row] for row in node['rows']]
                weights=node['widths'] or [1]*len(node['headers']);col=[v/sum(weights)*available for v in weights]
                tb=Table(cells,colWidths=col,repeatRows=1,hAlign='LEFT');padding=3 if node['compact'] else 4
                tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#24465d')),
                 ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f0f5f8')]),
                 ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#cad5df')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                 ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
                 ('TOPPADDING',(0,0),(-1,-1),padding),('BOTTOMPADDING',(0,0),(-1,-1),padding)]))
                story.extend([tb,Spacer(1,8)])
            else:
                source=OUT/'figures'/node['name'];iw,ih=ImageReader(str(source)).getSize();scale=min(available/iw,node['height']/ih)
                story.extend([Image(str(source),width=iw*scale,height=ih*scale),Spacer(1,5),para(node['caption'],'small')])
    def footer(canvas,document):
        canvas.saveState();canvas.setFont('CN',8);canvas.setFillColor(colors.HexColor('#52616d'))
        canvas.drawString(margin,16,'正姿项目 | Sapiens2-5B | 共同身体/足23点 | 已保存结果分析')
        canvas.drawRightString(width-margin,16,str(document.page));canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    reader=PdfReader(io.BytesIO(path.read_bytes()));writer=PdfWriter();writer.clone_document_from_reader(reader)
    metadata={str(k):str(v) for k,v in (reader.metadata or {}).items() if k not in ['/CreationDate','/ModDate']}
    writer.metadata=None;writer.add_metadata(metadata)
    if '/Metadata' in writer._root_object:del writer._root_object['/Metadata']
    with path.open('wb') as stream:writer.write(stream)
    final=PdfReader(path)
    save(OUT/'audit/pdf_layout.json',{'planned_sections':len(sections),'pdf_pages':len(final.pages),
       'page_text_lengths':[len(page.extract_text() or '') for page in final.pages],
       'metadata':{str(k):str(v) for k,v in (final.metadata or {}).items()}})
    print('PDF pages:',len(final.pages),'planned sections:',len(sections),flush=True)

def main():
    f=json.loads((OUT/'audit/checked_results.json').read_text(encoding='utf-8'));sections=content(f)
    save(OUT/'audit/report_content.json',sections);write_md(sections,f);write_pdf(sections,f)

if __name__=='__main__':main()
