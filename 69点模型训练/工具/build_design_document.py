"""Write a concrete training design from checked point rankings and model shapes."""
import csv,json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):Path(p).write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def main():
    if (ROOT/'方案归档/v0.1/superseded.json').exists():
        raise RuntimeError('This v0.1 writer is archived; current custom architecture documentation uses revise_custom_design.py')
    plan=read(ROOT/'配置/teacher_plan_v0.1.json');counts=read(ROOT/'验收记录/architecture_counts.json')
    points=plan['points'];maxc=counts['max'];fl=counts['flash'];source=counts['source_config'];rtmw=counts['rtmw_source']
    old=read(ROOT.parent/'133点模型测试/实验报告/20261109_full_cuda_001_分析001/audit/checked_results.json')
    old_models={p['model_id']:p for p in old['models']}
    with (ROOT.parent/'34点模型测试/实验报告/20261108_full_gpu_001_分析001/tables/models_accuracy_speed.csv').open(encoding='utf-8-sig',newline='') as stream:
        gpa_models={p['model_id']:p for p in csv.DictReader(stream)}
    teacher_ids=sorted({p[k] for p in points for k in ['primary_teacher','review_teacher']})
    registry=[]
    for mid in teacher_ids:
        row={'model_id':mid,'primary_point_count':sum(p['primary_teacher']==mid for p in points),
             'review_point_count':sum(p['review_teacher']==mid for p in points),'coordinate_cache':'original_image_xy_float32'}
        if mid in old_models:
            spec=old_models[mid];row.update(input_hw=[spec['input_height'],spec['input_width']],backend='ONNX Runtime',
                output_schema='COCO-WholeBody133',checkpoint_digest=spec['graph_sha256'],hash_role='sealed prior graph digest')
        elif mid.startswith('metrabs'):
            spec=gpa_models[mid];row.update(input_hw=[int(spec['input_height']),int(spec['input_width'])],backend='TensorFlow SavedModel',
                output_schema='GPA34 mapping; select 2D output',checkpoint_digest=spec['archive_sha256'],hash_role='sealed prior package digest',
                prior_heavy_gpu_trace_verified=False)
        else:
            spec=read(ROOT.parent/'Sapiens2教师实验/实验报告/2026-11-12_full_001_分析001/audit/checked_results.json')
            row.update(input_hw=[1024,768],backend='PyTorch / Transformers',output_schema='Sapiens2-308',
                checkpoint_digest=spec['model_lock']['files']['model.safetensors']['sha256'],
                hash_role='cloud pinned checkpoint digest; full file not returned',revision=spec['model_lock']['revision'])
        registry.append(row)
    save(ROOT/'配置/teacher_registry.json',{'date':'2026-11-13','primary_models':8,'primary_and_review_models':len(registry),
         'generation_policy':'separate frozen teacher workers; shared original-image coordinate cache for both students','teachers':registry})
    common={'status':'design_blueprint_not_executable_training_config','version':'0.1','date':'2026-11-13',
        'keypoints':69,'coordinate_dimension':2,'target_schema':'target69_training_schema.json','teacher_plan':'teacher_plan_v0.1.json',
        'teacher_coordinate_cache':'original_image_float32_xy','ground_truth_precedence':True,
        'loss_normalization':'mean over valid points inside each group, then sum groups',
        'missing_points':'masked, never supervised as zero coordinates','calibrated_confidence_available':False,
        'training_started':False,'gpu_training_memory_verified':False}
    flash={**common,'model_name':'flash','input_hw':[384,288],
        'backbone':{'family':'CSPNeXt','variant':'L','depth_factor':1.0,'width_factor':1.0},
        'neck':{'family':'CSPNeXtPAFPN','num_csp_blocks':2},
        'pose_head':{'family':'RTMWHead','out_channels':69,'simcc_split_ratio':2.0,'x_bins':576,'y_bins':768,
                     'target_sigma_bins':None,'target_sigma_note':'Choose in the student codec units on development data'},
        'reliability_head':{'per_point_input_features':256,'point_embedding_dim':32,'hidden_features':128,
                     'outputs':['raw_scale_x','raw_scale_y','raw_quality_logit'],'parameter_budget':fl['reliability_branch_budget_parameters'],
                     'point_features':'69 post-GAU tokens'},
        'parameter_target_M':52,'parameter_reference_elements':fl['reference_elements_including_branch'],
        'parameter_reference_is_not_exact_trainable_count':True,
        'initialization':{'source':'RTMW-L384 133-point training checkpoint; ONNX is only a frozen teacher asset',
                          'reuse_backbone_and_neck':True,'reuse_matching_61_predictor_rows':True,'new_gpa8_rows':True},
        'source_config_url':rtmw['config_url']}
    maxplan={**common,'model_name':'max','input_hw':[1024,768],
        'backbone':{'family':'Sapiens2','variant':'0.8B','hidden_size':1280,'layers':32,'patch_size':16},
        'pose_head':{'family':'native Sapiens2 upsampling heatmap head','out_channels':69,'heatmap_hw':[256,192],
                     'target_codec':'UDP-compatible target encoding; match the native coordinate decode'},
        'reliability_head':{'per_point_input_features':1280,'point_embedding_dim':32,'hidden_features':128,
                     'outputs':['raw_scale_x','raw_scale_y','raw_quality_logit'],'parameter_budget':maxc['reliability_branch_budget_parameters'],
                     'point_features':'downsample predicted point attention to patch grid and pool backbone features'},
        'parameters_base_meta_count':maxc['base_parameters'],'parameters_including_reliability_budget':maxc['planned_parameters_including_branch'],
        'initialization':{'repo_id':source['repo_id'],'revision':source['revision'],
                          'reuse_backbone_and_upsampling_head':True,'reuse_strict_body_foot_23_rows':True,
                          'new_face38_and_gpa8_rows':True,'unconfirmed_sapiens2_face_rows_copied':False},
        'custom_training_wrapper_required':True,'native_labels_argument_supported':False,
        'memory_strategy':['BF16','SDPA','gradient checkpointing','small microbatch and gradient accumulation',
                           'CPU optimizer offload if needed after measured backward smoke test'],
        'license_url':'https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md'}
    save(ROOT/'配置/flash_384_设计.json',flash);save(ROOT/'配置/max_1024_设计.json',maxplan)
    lines=['# 69点教师分配与flash、max训练架构方案','',
      '日期：2026-11-13。版本：0.1。性质：依据已有实测的初始训练设计；未生成训练伪标签、下载学生权重或启动训练。','',
      '用户已确定两个模型名称及分辨率档位。本方案沿用人体ROI高宽比，flash输入高×宽为384×288，max为1024×768；两者输出同一套69点，不把分辨率档位当作正方形尺寸。','',
      '## 1. 教师与学生可以使用不同分辨率','',
      '**可以。第一版采用原图坐标伪标签，两款学生共享同一教师库和坐标缓存。** 教师输入分辨率、网络家族、输出热图或SimCC形式均可不同；只要还原到同一张原图、同一人体、同一点定义的浮点坐标，就能作为对应点的监督来源。','',
      '设教师裁剪/缩放变换为A_T，学生增强变换为A_S，教师输入中的点为p_T，则原图点p=A_T^(-1)p_T，学生训练目标p_S=A_S p。现有实验缓存大多已是原图像素坐标，直接执行学生侧变换；不要再次逆变换或手工乘1024/384。','',
      '| 例子：同一已确定ROI，无旋转 | 数值 |','| --- | --- |',
      '| 原图ROI | x=100，y=200，宽300，高400 |',
      '| 原图中的同一个点 | (175,300) |',
      '| 教师1024×768输入中的点 | (192,256)，按(x,y)排列 |',
      '| flash 384×288输入中的监督点 | (72,96) |','',
      '上例仅示意同ROI的缩放。实际要保存各自仿射矩阵，包含扩框、纵横比校正、padding、旋转和翻转；水平翻转还要按固定69点左右置换表重排。不要只按整张图宽高比例缩放坐标。','',
      '坐标保留浮点精度，按学生自己的SimCC/热图编码器重新生成目标。热图或特征蒸馏需另对齐网格、温度与通道；2D坐标和3D毫米值不能直接混合。不同教师的原始响应不直接平均成概率；仅有坐标无法传递完整的教师位置分布。','',
      '高分辨率教师可以指导低分辨率学生，但学生不能恢复输入中已经丢失的细节，也不保证训练后必然达到教师精度。','',
      '## 2. 选教师的依据与使用范围','',
      '| 目标组 | 候选池与证据 | 第一版筛选规则 |','| --- | --- | --- |',
      '| 身体17、足6 | 9模型，同一1000张COCO图、2803人体的逐点结果 | PCK_bboxdiag@0.05最高；同分取NME较低 |',
      '| 面38 | 8个原生COCO-WholeBody133模型，同图同点 | NME最低；同分取EPE较低。PCK仍保留但不作唯一依据 |',
      '| GPA头颈躯干8 | 四个MeTRAbs，固定1000张裁剪测试子集 | 2D PCK@0.05最高；同分取2D NME较低 |','',
      'PCK为到GT误差不超过未扩人体框对角线5%的比例；NME为逐点误差除以该对角线后平均，越低越好；EPE为平均像素误差。面部PCK在人体框尺度下容易饱和，所以用已有NME区分精细定位。不同数据源的分数不交叉排名。','',
      '这是已有候选池的点估计推荐，不是遍历所有开源模型后的最优证明。原17点专用模型没有在这份共同样本上全部补测，不拿旧抽样总分替代同图逐点证据。当前1000图已用于选型，不能再承诺为新模型完全未接触的盲测。','',
      'Sapiens2的18项面部名义映射尚未严格确认，因此不进入面38主教师竞选。GPA原运行GPU算子证据不足的问题仍保留；本方案只使用已复算的准确性，且仅支持已测GPA域，不保证普通手机照片中内部骨架点同样可靠。','',
      '主教师按现有规则选定；复核教师用于保留另一份独立预测及分歧信息，不意味着直接把两者平均。单点微小领先需在训练开发集复核；原图GT可用时以GT坐标优先，不用教师覆盖GT。','',
      '## 3. 69点逐项分配','',
      '| 目标序号 | ID | 点名 | 主教师 | 主教师原生索引 | 复核教师 | 有效参考数 | 主PCK.05 % | 主NME | 主EPE px |',
      '| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |']
    for p in points:
        lines.append(f"| {p['target_index']} | {p['target_id']} | {p['label']} | {p['primary_teacher']} | {p['primary_source_index']} | {p['review_teacher']} | {p['reference_count']} | {p['primary_pck05_pct']:.3f} | {p['primary_nme']:.6f} | {p['primary_epe_px']:.3f} |")
    lines+=['','完整69行见`教师分配/69点教师逐点分配.csv`，543条候选排序见`教师分配/逐点候选排序.csv`。原生索引均从0开始；Sapiens2用实际308点索引，WholeBody用133点索引，MeTRAbs用GPA34顺序。','',
      '主教师分布：ViTPose++-H 8点、ViTPose++-L 5点、RTMW-L256 1点、Sapiens2-5B 9点、DWPose-L384 38点、MeTRAbs-XL384 6点、L384 1点、S384 1点，共8个主教师。','',
      'GPA的G0-G5由XL指导，G6由L指导，G7由S384指导；这是按2D指标选择的结果。若以后扩展3D，必须按3D参考重新选型，不能将这张2D表直接当作3D最优表。','',
      '### 教师输入尺寸和推理接口','',
      '主教师8个，连同逐点复核候选共10个。原分辨率保留，不为配合学生而把所有教师强改成384或1024。Sapiens2的完整权重未随结果回传；后续生成新训练标签前需核对云端checkpoint是否仍在，不能把测试预测缓存当作训练标签已准备好。','',
      '| 教师 | 输入高×宽 | 作为主教师的点数 | 作为复核教师的点数 | 接口 |','| --- | --- | ---: | ---: | --- |',
      *[f"| {r['model_id']} | {r['input_hw'][0]}×{r['input_hw'][1]} | {r['primary_point_count']} | {r['review_point_count']} | {r['backend']} |" for r in registry],
      '',
      '## 4. 两个学生的默认架构与参数量','',
      '| 项目 | flash | max |','| --- | --- | --- |',
      '| 输入高×宽 | 384×288 | 1024×768 |',
      '| 定位 | 面向部署的效率档69点模型 | 面向精细定位的高分辨率69点模型 |',
      '| 主干 | CSPNeXt-L | Sapiens2-0.8B，1280维、32层、patch16 |',
      '| 融合/定位头 | CSPNeXtPAFPN + RTMWHead69（SimCC） | 原生上采样 + 69通道热图头 |',
      '| 原始定位输出 | x轴[69,576]、y轴[69,768] | 热图[69,256,192] |',
      '| 对外坐标 | 原图[69,2]，附可用性与原始响应 | 原图[69,2]，附可用性与原始响应 |',
      '| 推荐总规模 | 约52M，约5200万参数 | 约849M，约8.49亿参数 |',
      '| 初始化 | 取得RTMW-L384的可训练checkpoint，重排保留61个同义点，新建GPA8行 | 取得Sapiens2-0.8B的可训练权重；保留23严格公共预测行，面38/GPA8输出行重新学习 |',
      '| 可靠性支路 | 69个GAU点token + 点ID，轻量MLP | 按点热图在patch网格池化的特征 + 点ID，轻量MLP |','',
      f"**参数量核对：** flash以已封存RTMW-L384的57,321,208个ONNX浮点元素为参照，两个输出卷积从133行减到69行后为{fl['reference_69_float_elements']:,}；规划可靠性MLP另{fl['reliability_branch_budget_parameters']:,}，因此以52M作为预算。它是部署参照推算，不是已实现训练图的精确numel，BN等差异需在实现后重数。",'',
      f"max已按锁定官方0.8B配置在不分配权重存储的meta设备上构建69通道模型：基础网络{maxc['base_parameters']:,}参数，其中主干{maxc['backbone_parameters']:,}、定位头{maxc['pose_head_parameters']:,}；另预留可靠性支路{maxc['reliability_branch_budget_parameters']:,}，合计{maxc['planned_parameters_including_branch']:,}，约{maxc['planned_parameters_including_branch']/1e6:.3f}M。只核对结构和分支预算，没有加载checkpoint或执行训练。",'',
      '选择这两个规模的理由：flash沿用已熟悉的多尺度CNN定位路线，删去目标以外的手部和面部输出，保留适合足/脸细点的多尺度定位结构；max利用原生1K人体预训练和更大表示容量，避免把5B教师直接当作最终学生。两者共享69语义和教师监督，max精度是否高于flash仍需训练后验证。','',
      'max主干继承Sapiens2预训练不等于所有点都由Sapiens2当教师。面38仍用COCO原生DWPose教师与GT；未确认的308面部对应不拿来复制输出行。flash已测RTMW基线也不等于本次52M学生已经测得速度或精度。','',
      '## 5. 训练监督与可信度的初始设计','',
      '1. 保持一个统一69点定位头，按身体17、足6、面38和GPA8四组掩码分别归一化损失，避免数量多的面部点淹没躯干监督。不同数据源缺失的点不用(0,0)填充监督。',
      '2. 对有可靠GT的槽位优先用GT；对缺GT的槽位才使用经过基本检查的教师坐标。复核模型的分歧可以作为待审/降权信号，不能当成已校准方差。不要逐图用GT挑“本图最准教师”冒充可部署选择规则。',
      '3. flash把原图点变换后编码为自己的SimCC目标；max编码为与其UDP解码一致的热图目标。Gaussian宽度在学生编码单位上选择，不能照搬教师输入像素单位。',
      '4. 规划可靠性支路每点输出两个正误差尺度及一个容差内质量logit；在有可信位置参考的数据上学习，并另留校准集。原始尺度/logit不直接命名为95%可信范围或正确概率。',
      '5. 尺度在学生坐标约定下建模，返回原图时也须随变换传播；存在旋转时应通过协方差与变换Jacobian处理，不能只分别乘宽高比。GPA域外、未验证面部映射及无独立参考的点不承诺概率保证。',
      '6. 第一轮先做GT微调基线，再对照加教师坐标监督，再对照可靠性支路。没有完成这些对照前，不宣称多教师一定提高准确率或max一定全面优于flash。','',
      '现有1000张COCO与1000张GPA测试材料不放进训练池。同一数据源需准备独立训练划分、开发/校准与未参与选型的测试材料；本轮没有新增数据集或下载训练图片。教师按各自原环境、分进程离线生成标签，缓存原图坐标、原始响应、来源、映射与可用掩码；两学生共用缓存，不必为两种分辨率重复生成教师坐标。','',
      '## 6. 4090 D训练实现注意项','',
      f"训练时间可以放宽，显存仍需实际验收。max按每参数16字节估算参数/梯度/优化器状态，示意预算约{maxc['train_memory_16_bytes_per_parameter_GiB']:.2f}GiB，激活与工作区另计；这不是已测显存，也不是24GB必能全参数训练的保证。默认准备BF16、SDPA、梯度检查点、小microbatch及梯度累积，必要时CPU优化器卸载；先做真实单批前反向、保存恢复和显存验收。",'',
      '已检查本地Transformers5.12.0源码：Sapiens2ForPoseEstimation传labels会抛NotImplementedError。训练时应调用pixel_values取得可求导heatmaps，由自定义训练包装计算掩码损失并反向；不能只把推理入口换成Trainer就视为完成。ONNX教师也不能代替学生的可训练checkpoint。','',
      'Sapiens2采用自定义许可。max继承其权重后仍需保留相应许可与用途边界；教师、数据与输出用途也要分别核对。此处只作技术选型，不把公开权重视为任意用途授权。','',
      '## 7. 下一步实施顺序与当前状态','',
      '先锁定训练划分和69点语义/翻转表，再准备可训练初始化权重与独立环境，验收两架构单批前反向，随后生成教师缓存并运行训练对照。训练日志、配置、权重、源清单与失败记录按新编号留档；不覆盖既有17/34/133/Sapiens2实验。','',
      '当前完成：69点主/复核教师逐点表、543条候选排序、原69语义和翻转置换核查、flash参数参照推算、max结构参数计数、两份设计配置。当前未完成：训练环境安装、学生权重下载、训练图片准备、教师伪标签生成、显存前反向验收、模型训练和导出。','',
      '## 8. 官方架构依据与留档','',
      f"- [RTMW-L384原配置]({rtmw['config_url']})；主干、PAFPN、多尺度RTMWHead和SimCC设置。", 
      '- [RTMWHead源码](https://github.com/open-mmlab/mmpose/blob/main/mmpose/models/heads/coord_cls_heads/rtmw_head.py)。',
      '- [Sapiens2-0.8B模型卡](https://huggingface.co/facebook/sapiens2-pose-0.8b)；原生1024×768与主干规模。',
      f"- [锁定0.8B配置]({source['url']})；仅保存约21KB配置，未下载权重。", 
      '- [Transformers5.12.0接口](https://huggingface.co/docs/transformers/v5.12.0/en/model_doc/sapiens2)。',
      '- [Sapiens2原许可](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md)。','',
      '逐点数据来源及SHA在`配置/teacher_plan_v0.1.json`；参数计数方式、版本和来源摘要在`验收记录/architecture_counts.json`。原69候选文件及已有实验均未修改。','']
    (ROOT/'69点教师分配与双模型训练方案.md').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    summary=['# 69点模型训练准备','', '日期：2026-11-13。当前为选型与结构核查阶段，未开训。','',
       '- [完整方案](69点教师分配与双模型训练方案.md)：69点逐项教师、坐标对齐、flash/max架构和训练边界。',
       '- [69点教师逐点CSV](教师分配/69点教师逐点分配.csv)、[543项候选排序](教师分配/逐点候选排序.csv)。',
       '- `配置/teacher_plan_v0.1.json`：主教师、复核教师、各自原生索引和证据身份。',
       '- `配置/target69_training_schema.json`：原69语义、四组索引和左右翻转表。',
       '- `配置/flash_384_设计.json`与`max_1024_设计.json`为设计蓝图，尚非可直接启动的训练配置。',
       '- `验收记录/`与`资料/`保留教师选择校验、模型结构计数和官方来源。','',
       '**默认模型：flash为384×288、约52M；max为1024×768、约849M。两者共享原图坐标教师缓存，教师分辨率无需一致。**','']
    (ROOT/'README.md').write_bytes(('\n'.join(summary)+'\n').encode('utf-8'))
    print('Wrote the full 69-point plan and flash/max design blueprints.')

if __name__=='__main__':main()
