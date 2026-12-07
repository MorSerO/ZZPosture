"""Promote the shared Transformer family and synchronize active planning files."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):Path(p).write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def main():
    counts=read(ROOT/'验收记录/custom_architecture_v0.3.json');models=counts['architectures']
    shared={'date':'2026-11-13','version':'0.3','status':'shared_family_prototype_not_full_training_pipeline',
       'family':'Pose69Transformer','keypoints':69,'coordinate_dimension':2,'patch_size':16,'head_dim':64,'mlp_ratio':4,
       'position_encoding':'2D sine/cosine','feature_readout_rule':'nearest relative quarter, half, three quarters and final layer',
       'decoder':{'type':'shared SpatialDecoder','lateral_channels':256,'fused_channels':512,'output_channels':256,'output_stride':4},
       'heads':{'heatmap_groups':[23,38,8],'offset_channels':138,'quality_output_contract':'raw scales and quality logit placeholder'},
       'target_schema':'target69_training_schema.json','teacher_plan':'teacher_plan_v0.1.json',
       'reliability_mechanism_design':'point_reliability_设计.json','reliability_mechanism_implemented':False,
       'initialization_policy':'same-family visual pretraining; default own MAE-style pretraining on shared training pool',
       'compatible_external_initializer_selected':False,'pretrained_checkpoint_loaded':False,
       'full_scale_gpu_training_verified':False,'coordinate_decoder_completed':False,
       'prototype_file':'结构原型/custom_pose69.py','prototype_sha256':counts['prototype_sha256']}
    for name,filename in [('flash','flash_384_设计.json'),('max','max_1024_设计.json')]:
        m=models[name]
        save(ROOT/'配置'/filename,{**shared,'model_name':name,'class_name':name.title()+'69',
            'input_hw':m['input_nchw'][-2:],'parameters':m['parameters'],'hidden_size':m['hidden_size'],
            'layers':m['layers'],'attention_heads':m['heads'],'readout_layers_zero_based':m['readouts'],'output_shapes':m['output_shapes']})
    save(ROOT/'验收记录/architecture_counts.json',counts)
    marker={'date':'2026-11-13','status':'not_applicable_to_current_transformer_flash',
            'valid_for_architecture_version':'0.2 CNN only','current_version':'0.3',
            'archive':'方案归档/v0.2/配置/flash_initializer_mapping.json','current_initializer_selected':False}
    save(ROOT/'配置/flash_initializer_mapping.json',marker)
    save(ROOT/'验收记录/flash_initialization_compatibility.json',{**marker,'archive':'方案归档/v0.2/验收记录/flash_initialization_compatibility.json'})
    curriculum=read(ROOT/'配置/training_curriculum_v0.1.json')
    curriculum.update(architecture_version='0.3',same_training_protocol_for_controlled_comparison=True,
       shared_training_manifest_for_controlled_comparison=True,same_target_encoder_decoder_family=True,
       model_specific_calibration_required=True,
       initialization_decision={'flash':'same-family MAE-style self-supervised pretraining; external initializer not selected',
                                'max':'same-family MAE-style self-supervised pretraining; external initializer not selected',
                                'archived_cnn_transfer_not_applicable':True,'weights_downloaded':False})
    curriculum['budget_interpretation']='Earlier per-model ranges are pilot/resource guidance. Controlled comparisons use the same image manifest; extra-data runs are separate.'
    save(ROOT/'配置/training_curriculum_v0.1.json',curriculum)
    reliability=read(ROOT/'配置/point_reliability_设计.json');reliability['architecture_reference']='shared Pose69Transformer family v0.3'
    reliability['same_reliability_features_and_head_for_both_models']=True
    save(ROOT/'配置/point_reliability_设计.json',reliability)
    sources=read(ROOT/'资料/training_data_sources.json')
    for item in sources['method_sources']:
        if 'ConvNeXt' in item['title']:item.update(status='archived_v0.2_CNN_only',scope='Historical source; not applicable to the current Transformer flash')
    save(ROOT/'资料/training_data_sources.json',sources)
    old=(ROOT/'方案归档/v0.2/69点教师分配与双模型训练方案.md').read_text(encoding='utf-8')
    teachers=old[old.index('## 1. 教师与学生可以使用不同分辨率'):old.index('## 4. 自定义学生结构与确定的规模')]
    teachers=teachers.replace('按学生自己的SimCC/热图编码器重新生成目标','按共享热图/偏移编码器在各自网格重新生成目标')
    f,m=models['flash'],models['max']
    text=['# 同一家族的flash、max与69点训练方案','',
      '日期：2026-11-13。架构版本：0.3。两模型共享一份实现，尚未正式训练。','',
      '**用户希望的是同一家族的两个规模档位。** 先前flash用CNN/SimCC、max用Transformer/热图的v0.2设计不符合这一要求，现已归档。当前统一为自定义Pose69Transformer，通过深度、宽度和输入分辨率缩放，不再为两者选择不同主干和定位路线。','',
      '## 当前两档对照','',
      '| 设置 | flash | max |','| --- | --- | --- |',
      '| 输入高×宽 | 384×288 | 1024×768 |',
      f"| 实际结构参数量 | {f['parameters']:,}（{f['parameters_M']:.3f}M） | {m['parameters']:,}（{m['parameters_B']:.3f}B） |",
      '| 主干类型 | 同一视觉Transformer | 同一视觉Transformer |',
      '| 深度 / 隐藏宽度 | 16层 / 512维 | 42层 / 1536维 |',
      '| 注意力头数 | 8 | 24 |',
      '| 每头维度 / MLP倍率 | 64 / 4 | 64 / 4 |',
      '| patch / 位置编码 | 16 / 二维正余弦 | 16 / 二维正余弦 |',
      '| 取特征位置 | 相对1/4、1/2、3/4和末层 | 相同相对深度规则 |',
      '| 解码器 | 同一多层特征融合与两次2倍上采样 | 同一实现与通道规则 |',
      '| 定位头 | 身体足23、面38、GPA8热图＋局部偏移 | 完全相同的头部结构 |',
      '| 原始热图 | 69×96×72 | 69×256×192 |',
      '| 误差/可信度机制 | 相同特征与分支设计，分别校准 | 相同特征与分支设计，分别校准 |','',
      '参数量通过层数和宽度形成差异；头数随宽度变化，每头64维不变。解码器入口投影适配不同主干宽度，属于尺寸缩放，模块种类和数据流相同。热图尺寸随输入变化，输出步幅都是4。后续统一坐标解码、损失定义、归一化、蒸馏与校准协议。','',
      '两包装类Flash69和Max69都继承Pose69Transformer，forward为同一个函数；它们仅传入不同dim和layers。验证同时检查了模块种类、输出字段、身体/面/骨架头及偏移/质量头的参数shape一致。','',
      '当前每个质量头都是39,587个参数。原型raw尺度/logit没有正确率含义；拟议误差均值、分位数和容差概率输出仍需训练与校准，见[可靠性机制](点位误差与可信度机制设计.md)。','',
      teachers,
      '## 4. 共享训练流程与初始化规则','',
      '两模型采用同一预训练/蒸馏/GT精调/质量拟合流程。默认用自有无关键点标签池做同类MAE式视觉预训练；若以后使用兼容外部视觉权重，须按相同原则核对两档的适配覆盖与实验身份，不把初始化差异隐藏在模型档位名称中。自监督包装尚未实现。','',
      '**原CNN版flash的ConvNeXt初始化映射已退役，不适用于当前Transformer。** 原检查是真实的历史形状检查，不是当前模型有可直接加载预训练的证明；原始结果保留在方案归档/v0.2。两模型目前都未选定或加载外部checkpoint。','',
      '正式比较使用相同训练图片清单、69点教师缓存、增强规则、定位表示、损失和评测协议。旧文档里的较小flash数据量可作工程先导，不应拿“少数据flash”和“多数据max”的差异直接证明参数收益；额外数据/额外训练预算实验单独编号。数值稳定所需的batch/累积等设置如有差异必须记录。','',
      '按标注掩码分别归一化身体17、足6、面38和GPA8，GT优先；有标注定位精调后，冻结定位器独立拟合误差，再保留数据校准与测试。69点教师分配和数据来源未改变，详见[数据与课程](分阶段训练与数据集方案.md)。','',
      '## 5. 检查结果与边界','',
      '完整尺寸模型只在meta上检查参数量和输出shape，没有分配完整权重。两种缩小随机版本CPU前向、反向和全部可训练参数梯度有限性检查通过；完整4090 D训练、峰值显存、精度和速度仍未测量。','',
      'max参数/梯度/优化器按16字节示意预算约17.90GiB，激活和工作区另计。仍需BF16、SDPA、梯度检查点、小microbatch及必要卸载验收。统一家族不自动保证flash的实际速度，也不保证max精度单调提高。','',
      '## 6. 当前文件','',
      '- `结构原型/custom_pose69.py`：共享模块及两档包装。',
      '- `工具/verify_family_architecture.py`：同一家族、参数量、输出shape及缩小版反向检查。',
      '- `验收记录/custom_architecture_v0.3.json`：计数、接口及原型摘要。',
      '- `配置/flash_384_设计.json`与`max_1024_设计.json`：同一模板下的尺寸配置。',
      '- `教师分配/`及`配置/teacher_plan_v0.1.json`：69点教师证据，保持不变。',
      '- `方案归档/v0.1`、`v0.2`：已被替代的方案和原始检查，不作为当前训练设置。','']
    (ROOT/'69点教师分配与双模型训练方案.md').write_bytes(('\n'.join(text)+'\n').encode('utf-8'))
    (ROOT/'README.md').write_bytes(('\n'.join(['# 69点同一家族模型训练准备','','日期：2026-11-13。当前架构v0.3，未开始正式训练。','',
      '**flash：384×288、59,925,362参数；max：1024×768、1,201,361,778参数。两者共享Pose69Transformer实现，仅缩放深度/宽度和输入分辨率。**','',
      '- [完整家族方案与69点教师分配](69点教师分配与双模型训练方案.md)。',
      '- [点位误差与可信度设计](点位误差与可信度机制设计.md)。',
      '- [训练课程与数据集方案](分阶段训练与数据集方案.md)。',
      '- [单卡4090 D时间预算](资源预算/4090D分阶段时间预算.md)：按样本/轮数和未实测吞吐作预算。',
      '- `结构原型/custom_pose69.py`及`验收记录/custom_architecture_v0.3.json`：结构及检查。',
      '- `配置/flash_384_设计.json`、`max_1024_设计.json`：同族配置。',
      '- `方案归档/v0.2/`保留旧CNN/Transformer双路线及检查；旧ConvNeXt初始化映射不适用。','',
      '两档共享教师、标签语义、热图/偏移定位与可靠性流程；正式对照共用训练清单。尚未完成完整训练管线、坐标解码或独立校准。',''])+'\n').encode('utf-8'))
    save(ROOT/'验收记录/current_design_status.json',{'date':'2026-11-13','architecture_version':'0.3','state':'same_family_prototype_checks_passed',
        'flash_parameters':f['parameters'],'max_parameters':m['parameters'],'same_forward':True,'same_head_parameter_shapes':True,
        'teacher_selection_changed':False,'full_training_started':False,'pretrained_weights_loaded':False,'calibration_completed':False})
    print(json.dumps({'version':'0.3','flash_parameters':f['parameters'],'max_parameters':m['parameters'],'family':'Pose69Transformer'}))
if __name__=='__main__':main()
