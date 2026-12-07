"""Preserve v0.1 and promote the independently defined flash/max v0.2 design."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def main():
    if (ROOT/'验收记录/custom_architecture_v0.3.json').exists():
        raise RuntimeError('The v0.2 writer is archived; use build_family_design.py for the shared family')
    history=ROOT/'方案归档/v0.1';history.mkdir(parents=True,exist_ok=True)
    originals=['README.md','69点教师分配与双模型训练方案.md','配置/flash_384_设计.json','配置/max_1024_设计.json',
               '验收记录/architecture_counts.json','验收记录/design_validation.json']
    for rel in originals:
        source=ROOT/rel;dest=history/rel
        if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    save(history/'superseded.json',{'date':'2026-11-13','status':'superseded_architecture_proposal',
          'superseded_by':'v0.2 custom flash/max','reason':'Clarify independently defined student architectures and increase max capacity',
          'teacher_selection_remains_active':True,'files_sha256':{rel:hashlib.sha256((history/rel).read_bytes()).hexdigest() for rel in originals}})
    counts=read(ROOT/'验收记录/custom_architecture_v0.2.json');f=counts['architectures']['flash'];m=counts['architectures']['max']
    teacher=read(ROOT/'配置/teacher_plan_v0.1.json')
    common={'date':'2026-11-13','version':'0.2','status':'custom_architecture_prototype_not_full_trainer',
       'keypoints':69,'target_schema':'target69_training_schema.json','teacher_plan':'teacher_plan_v0.1.json',
       'initialization_strategy':'see training_curriculum_v0.1.json; policy selected, actual weights or self-supervised stage pending',
       'checkpoint_loaded':False,'full_scale_training_started':False,'training_data_prepared':False,
       'native_coordinate_decoder_completed':False,'calibrated_confidence_available':False,
       'reliability_mechanism_design':'point_reliability_设计.json',
       'reliability_mechanism_implemented':False,
       'prototype_file':'结构原型/custom_pose69.py','parameter_count_method':'Actual custom PyTorch modules constructed on meta device',
       'groups':{'body_and_feet':23,'face':38,'gpa':8}}
    flash={**common,'model_name':'flash','class_name':'Flash69','input_hw':[384,288],'parameters':f['parameters'],
       'initialization_policy':'compatible pretrained visual feature transfer; no weights loaded',
       'backbone':{'type':'four-stage depthwise-residual CNN','widths':[96,192,384,768],'depths':[3,3,27,3]},
       'neck':{'type':'four-level top-down fusion and fine-feature pooling','channels':320},
       'point_head':{'points':69,'tokens_dim':384,'refine_layers':2,'attention_heads':6,'simcc_split_ratio':2},
       'quality_head':{'input_features':384,'point_id_dim':32,'hidden':128,'outputs':3},
       'output_shapes':f['output_shapes'],'source_model_name':None}
    maxplan={**common,'model_name':'max','class_name':'Max69','input_hw':[1024,768],'parameters':m['parameters'],
       'initialization_policy':'MAE-style self-supervised warmup of the custom encoder on the same unlabeled pool; not implemented or trained',
       'backbone':{'type':'custom pre-norm vision Transformer','layers':42,'hidden_size':1536,'attention_heads':24,
                   'mlp_ratio':4,'patch_size':16,'position_encoding':'2D sine/cosine','readout_layers_zero_based':[9,20,31,41]},
       'decoder':{'type':'four-depth feature fusion and two 2x upsampling blocks','lateral_channels':256,'fused_channels':512,'output_channels':256},
       'heads':{'heatmap_channels':[23,38,8],'offset_channels':138,'point_quality_outputs':3},
       'output_shapes':m['output_shapes'],'source_model_name':None,
       'training_resource_plan':['BF16','SDPA','gradient checkpointing','small microbatch','gradient accumulation','optimizer offload if necessary'],
       'full_4090d_training_memory_verified':False,'optimizer_16B_per_parameter_illustration_GiB':m['parameter_gradient_optimizer_16B_GiB']}
    save(ROOT/'配置/flash_384_设计.json',flash);save(ROOT/'配置/max_1024_设计.json',maxplan)
    save(ROOT/'验收记录/architecture_counts.json',counts)
    old=(history/'69点教师分配与双模型训练方案.md').read_text(encoding='utf-8')
    teacher_section=old[old.index('## 2. 选教师的依据与使用范围'):old.index('## 4. 两个学生的默认架构与参数量')]
    coord_section=old[old.index('## 1. 教师与学生可以使用不同分辨率'):old.index('## 2. 选教师的依据与使用范围')]
    text=['# 69点教师分配与flash、max自定义训练方案','',
       '日期：2026-11-13。版本：0.2。当前是结构设计与原型检查，不是正式训练结果。','',
       '逐点可靠性的进一步设计见[点位误差与可信度机制设计](点位误差与可信度机制设计.md)：建议在训练包装中完善误差均值/分位数及容差概率输出，再独立校准。当前参数和raw尺度/logit仍按v0.2记录，机制提案尚未训练或实现。','',
       '**当前学生是我们自行定义结构和训练的flash、max。** v0.1中把学生直接对应到现成模型型号的提案已归档；教师分配不变。借鉴卷积、Transformer、特征融合等通用模块，不等于把现成姿态模型改名，也不宣称这些基础模块是本项目发明。','',
       '“自己训练”与“是否使用预训练初始化”分别决定。用户已将初始化选择交由助手：当前推荐flash迁移兼容视觉预训练特征，max先用同一无标签池做自监督打底；具体权重数值适配和自监督包装尚未执行。详见[分阶段训练与数据集方案](分阶段训练与数据集方案.md)。','',
       coord_section,teacher_section,
       '## 4. 自定义学生结构与确定的规模','',
       '| 项目 | flash | max |','| --- | --- | --- |',
       '| 输入高×宽 | 384×288 | 1024×768 |',
       f"| 结构实际参数量 | {f['parameters']:,}，约{f['parameters_M']:.3f}M | {m['parameters']:,}，约{m['parameters_B']:.3f}B |",
       '| 主干 | 四阶段深度卷积残差网络 | 自定义42层视觉Transformer |',
       '| 主干宽度/深度 | 通道96/192/384/768，块数3/3/27/3 | 隐藏维1536、24个注意力头、MLP扩展4倍、patch16 |',
       '| 特征处理 | 四尺度融合，320通道 | 第10/21/32/42层特征融合，再上采样至输入1/4尺度 |',
       '| 定位输出头 | 69个384维点token，2层细化，SimCC x/y | 身体足23、面38、GPA8热图分组头及局部偏移头 |',
       '| 可靠性结构 | 每点误差尺度与质量logit支路 | 每点误差尺度与质量logit支路 |',
       '| 对外目标 | 原图69×2坐标，配套可用掩码 | 原图69×2坐标，配套可用掩码 |','',
       '原型当前返回SimCC或热图/偏移以及原始尺度、logit，正式坐标解码、损失包装、校准和部署导出仍需实现。参数量来自本项目原型的真实张量shape求和，包含可靠性支路；不是推理速度、已训练模型大小或精度承诺。','',
       '### flash的组成','',
       '| 模块 | 参数量 |','| --- | ---: |',
       *[f"| {k} | {v:,} |" for k,v in f['top_level_module_parameters'].items()],
       f"| 直接注册的点token | {f['direct_root_parameters']:,} |",'',
       'flash采用卷积与多尺度融合，在固定384×288下保持较轻的计算结构。输出头在69点token之间交换信息，按学生自身网格产生坐标监督。这个方案是约60M的精度偏重效率档，不承诺未经测量的手机实时性能。','',
       '### max的组成','',
       '| 模块 | 参数量 |','| --- | ---: |',
       *[f"| {k} | {v:,} |" for k,v in m['top_level_module_parameters'].items()],
       '',
       'max使用42层、1536维、24头的全局注意力主干，取四个深度的特征进行空间解码。输入1024×768、patch16产生64×48=3072个图像token；最终热图为69×256×192，另有69×2的局部偏移通道，支持后续亚像素坐标解码设计。','',
       '## 5. 为什么选择1.2B档，而不是由1024直接规定参数量','',
       '分辨率和参数容量是两个设计维度。提高输入尺寸主要增加token/特征图数量、计算量和激活显存，不能据此推导出必须大于1B；增加层数、隐藏维度和模块宽度才主要增加参数。','',
       '按max的精度优先定位、可接受更长训练时间，推荐采用1.2B档。它比原0.85B提案给出更大表示容量，同时与flash形成明确层级。标准Transformer每层主体参数约为12D²，因此D=1536、L=42的主干自然接近1.2B，完整结构再按实际模块计数。','',
       '| 参数档位 | 每参数16字节的参数/梯度/优化器示意预算 | 评估 |','| --- | ---: | --- |',
       '| 0.85B | 约12.67GiB | 可以处理1K，不能因不足1B就判为容量不够 |',
       f"| 当前max {m['parameters_B']:.3f}B | 约{m['parameter_gradient_optimizer_16B_GiB']:.2f}GiB | 推荐的第一版高精度档；激活和工作区另计 |",
       '| 2B | 约29.80GiB | 仅上述状态已超过单卡24GB；卸载/多卡需求更高 |',
       '| 5B | 约74.51GiB | 不适合作为当前单卡完整训练的默认方案 |','',
       '上述只是示意预算，具体优化器精度、主权重和实现会改变占用。24GB的4090 D上需要先做真实microbatch前反向显存验收；准备BF16、SDPA、梯度检查点、梯度累积，必要时优化器卸载到CPU。长训练时间可接受，不代表显存约束消失。','',
       '容量增加不保证准确率单调提高。当前1000张测试图不能训练，少量训练图也难以发挥1.2B容量；需要足够多样的数据、可靠GT/伪标签、正则化与独立测试。是否做预训练初始化或额外自监督预训练，需要在开训前确定。','',
       '## 6. 监督、可信度和当前验证状态','',
       '两模型共享69点语义与教师原图坐标缓存，教师输入尺寸保留原值。GT可用时GT优先；缺失槽位用掩码，伪标签来源与复核分歧留档。按身体17、足6、面38、GPA8分别归一化损失，不能让点多的脸部完全主导训练。','',
       '分辨率不同不妨碍坐标监督；教师输出点需正确映射到学生增强与目标编码器。低分辨率教师也能指导max，但其系统误差不会因学生输入变大而自动消失。复核教师不直接均值融合为“真值”，教师原始响应也不是共同正确概率。','',
       '原始尺度/logit不是已校准置信范围。训练可靠性支路时需要独立位置参考，校准集上再检查覆盖率和区间大小；GPA域外与未确认语义的点不作概率保证。现有测试/选型数据不进入训练池或冒充新盲测。','',
       '已完成两种完整尺寸结构在meta设备上的参数计数、输出shape检查，以及缩小随机版本的CPU前向/反向和梯度有限性检查。没有加载预训练权重、分配完整规模权重、完成4090 D完整前反向、准备训练集或开始训练。','',
       '结构原型见`结构原型/custom_pose69.py`，核查代码见`工具/verify_custom_architectures.py`，结果见`验收记录/custom_architecture_v0.2.json`。原型不包含完整训练、解码、数据管线和部署程序。教师逐点证据及来源摘要继续使用`配置/teacher_plan_v0.1.json`；这里的教师计划版本与学生架构版本分别追踪。','']
    (ROOT/'69点教师分配与双模型训练方案.md').write_bytes(('\n'.join(text)+'\n').encode('utf-8'))
    (ROOT/'README.md').write_bytes(('\n'.join(['# 69点自定义模型训练准备','','日期：2026-11-13。当前架构版本0.2，未开始正式训练。','',
       '**flash：384×288，60,427,784参数；max：1024×768，1,201,361,778参数。**','',
       '- [完整训练设计与69点教师表](69点教师分配与双模型训练方案.md)。',
       '- `教师分配/`与`配置/teacher_plan_v0.1.json`：69点主/复核教师，选型不变。',
       '- `配置/flash_384_设计.json`与`max_1024_设计.json`：当前自定义结构蓝图。',
       '- `结构原型/custom_pose69.py`：实际可构建的网络结构；尚非完整训练/部署程序。',
       '- `验收记录/custom_architecture_v0.2.json`：完整结构meta计数、shape与缩小版CPU反向检查。',
       '- [点位误差与可信度机制设计](点位误差与可信度机制设计.md)：误差分位数/概率支路、独立校准和指标级可靠性；尚未训练或校准。',
       '- [分阶段训练与数据集方案](分阶段训练与数据集方案.md)：训练顺序评估、初始化路线、样本预算与现成数据覆盖。',
       '- `方案归档/v0.1/`：先前现成模型改头提案，已被当前架构替代。','',
       '初始化默认路线：flash兼容视觉特征迁移，max先自行做自监督打底。当前没有载入学生checkpoint或开训；两模型共享教师原图坐标缓存，不要求教师和学生分辨率一致。',''])+'\n').encode('utf-8'))
    save(ROOT/'验收记录/design_validation.json',{'date':'2026-11-13','version':'0.2','state':'prototype_checks_passed_not_training_results',
       'teacher_points':69,'teacher_candidates':543,'teacher_plan_unchanged':True,
       'flash_parameters':f['parameters'],'max_parameters':m['parameters'],
       'full_network_counts':'meta device','real_cpu_backward':'tiny random variants only',
       'full_4090d_training':False,'pretrained_weights_loaded':False,'initialization_decision':'pending',
       'superseded_architecture_version':'0.1'})
    save(ROOT/'验收记录/prototype_development.json',{'date':'2026-11-13','version':'0.2',
       'first_check':'Tiny backward detected unused smoothing branches in an initial neck draft',
       'correction':'Apply each level smoothing before top-down propagation so every neck branch contributes to the used features',
       'final_check':'Both tiny variants have finite gradients on every trainable parameter',
       'full_network_training_started':False})
    print(json.dumps({'version':'0.2','flash_parameters':f['parameters'],'max_parameters':m['parameters'],'v0.1_archived':True}))
if __name__=='__main__':main()
