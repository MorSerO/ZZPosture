"""Scenario arithmetic only: student rates are assumptions, not GPU benchmarks."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent
OUT=ROOT/'资源预算'
RATES={'flash_ssl':[100,300],'max_ssl':[4,12],'flash_pose':[50,150],'max_pose':[2,5]}

def hours(n,epochs,rates):
    slow,fast=rates
    return [n*epochs/fast/3600,n*epochs/slow/3600]

def scenario(name,u,g,ssl_epochs,kd_epochs,gt_epochs,prep_days):
    rows=[]
    def overhead(stage,days):rows.append({'phase':stage,'model':'shared','instances':None,'epochs':None,
        'samples_per_second_assumed':None,'hours_low':days[0]*24,'hours_high':days[1]*24,'evidence':'planning_allowance'})
    def train(stage,model,n,e,kind):
        low,high=hours(n,e,RATES[model+'_'+kind]);rows.append({'phase':stage,'model':model,'instances':n,'epochs':e,
          'samples_per_second_assumed':RATES[model+'_'+kind],'hours_low':low,'hours_high':high,'evidence':'unmeasured_student_rate_scenario'})
    overhead('data_prepare',prep_days);overhead('runtime_memory_acceptance',[.5,1])
    overhead('teachers_once',[6*u/1e6,15*u/1e6])
    for model in ['flash','max']:train('visual_pretrain',model,u,ssl_epochs,'ssl')
    for model in ['flash','max']:train('labeled_anchor',model,30000,5,'pose')
    for model in ['flash','max']:train('distillation',model,u,kd_epochs,'pose')
    for model in ['flash','max']:train('gt_pose_finetune',model,g,gt_epochs,'pose')
    overhead('quality_fit_calibration_and_final_eval',[.5,2])
    low=sum(r['hours_low'] for r in rows);high=sum(r['hours_high'] for r in rows)
    return {'name':name,'unlabeled_person_instances':u,'labeled_pose_train_instances':g,
            'ssl_epochs':ssl_epochs,'distillation_epochs':kd_epochs,'gt_finetune_epochs':gt_epochs,
            'stages':rows,'total_hours':[low,high],'total_days':[low/24,high/24],
            'total_days_with_15pct_reserve':[low/24*1.15,high/24*1.15]}

def main():
    OUT.mkdir(exist_ok=True)
    source=PROJECT/'Sapiens2教师实验/实验报告/2026-11-12_full_001_分析001/tables/runtime.csv'
    with source.open(encoding='utf-8-sig',newline='') as stream:row=next(r for r in csv.DictReader(stream) if r['component']=='pipeline_ms')
    measured=float(row['mean']);teacher_days=measured/1000*1e6/86400
    full=scenario('million_instance_example',1000000,200000,50,30,20,[1,5])
    pilot=scenario('200k_instance_first_iteration',200000,50000,20,10,10,[1,3])
    assert abs(teacher_days-4.433561317643015)<1e-10
    assert abs(1000000*30/3/86400-115.74074074074075)<1e-9
    flops={}
    for name,(layers,dim,tokens) in {'flash':(16,512,432),'max':(42,1536,3072)}.items():
        work=lambda n:layers*(24*n*dim**2+4*n**2*dim)
        flops[name]={'encoder_forward_flops_approx':work(tokens),'encoder_forward_tflops_approx':work(tokens)/1e12,
                     'visible25pct_encoder_forward_tflops_approx':work(tokens//4)/1e12}
    record={'date':'2026-11-13','status':'planning_scenarios_not_training_measurements','architecture_version':'0.3',
      'gpu':'single RTX 4090 D','models_trained_sequentially':True,'teacher_cache_generated_once_and_shared':True,
      'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
      'measured_anchor':{'model':'sapiens2-5b','batch':1,'pipeline_ms_per_person':measured,
          'million_person_one_pass_pipeline_days':teacher_days,'includes_image_io_and_label_writes':False},
      'student_rate_assumptions_people_per_second':RATES,'student_rates_measured':False,
      'mae_mask_ratio_assumed':.75,'mae_encoder_must_remove_masked_tokens':True,
      'bf16_sdpa_and_data_prefetch_assumed':True,'full_4090d_training_memory_acceptance_completed':False,
      'offload_overhead_uncertain':True,'scenarios':[full,pilot],'flops':flops,
      'time_estimate_is_statistical_confidence_interval':False,'convergence_or_accuracy_guaranteed':False,
      'developer_time_manual_annotation_and_access_wait_excluded':True,'new_training_executed':False}
    (OUT/'4090D训练时间情景.json').write_bytes((json.dumps(record,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    with (OUT/'4090D阶段时间估算.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['scenario','phase','model','instances','epochs','hours_low','hours_high'])
        writer.writeheader()
        for case in [full,pilot]:
            for r in case['stages']:writer.writerow({'scenario':case['name'],**{k:r[k] for k in writer.fieldnames if k!='scenario'}})
    names={'data_prepare':'数据准备/去重','runtime_memory_acceptance':'运行与显存验收','teachers_once':'教师一次性标注',
      'visual_pretrain':'视觉自监督预训练','labeled_anchor':'真标签预热','distillation':'69点蒸馏',
      'gt_pose_finetune':'GT定位后训练','quality_fit_calibration_and_final_eval':'误差拟合/校准/最终评测'}
    lines=['# 单卡4090 D分阶段时间预算','',
      '日期：2026-11-13。架构v0.3；flash约59.93M/384×288，max约1.201B/1024×768。性质：工作量与吞吐情景估算，学生训练没有GPU实测。','',
      '## 1. 先给出量级','',
      f"百万有效人体、50轮自监督＋30轮蒸馏＋20轮GT后训练的示例中，两模型在同一张4090 D上串行完成，算术结果约{full['total_days'][0]:.0f}–{full['total_days'][1]:.0f}天。加15%预留约{full['total_days_with_15pct_reserve'][0]:.0f}–{full['total_days_with_15pct_reserve'][1]:.0f}天。max占主要部分，属于数月级，不是几天的任务。",'',
      f"较小的20万人体初版示例约{pilot['total_days'][0]:.0f}–{pilot['total_days'][1]:.0f}天，加15%预留约{pilot['total_days_with_15pct_reserve'][0]:.0f}–{pilot['total_days_with_15pct_reserve'][1]:.0f}天。它用于建立学习曲线，不保证已达到最终精度。",'',
      '## 2. 本次统一假设','',
      '- 数量单位为有效人体ROI，不是含多人的原始图片；两个学生共用清单和教师标签，但各自训练时间相加。',
      '- 百万方案：无标签池100万人体；GT定位训练20万人体；预热3万×5轮；自监督50轮；蒸馏30轮；GT后训练20轮。',
      '- 小版：无标签池20万人体；GT定位5万人体；自监督20轮；蒸馏10轮；GT后训练10轮；预热仍3万×5轮。',
      '- 轮数仅是预算示例，尚未选定训练超参数，也不代表这些轮数足以收敛。质量/校准/测试仍按独立参考角色预留。',
      '- BF16、SDPA、数据预取和必要的梯度检查点；MAE遮挡75%，编码器实际只编码保留25%的token，重建解码器较轻。',
      '- 误差分支阶段缓存冻结定位器特征，不每个质量训练epoch都重跑整个主干。',
      '- 只估程序跑通后的运行时间，数据准备是占位预算；不包含代码开发、人工标注、数据申请及网络故障等待。','',
      '## 3. 唯一直接实测的吞吐参照','',
      f"同一4090 D上，Sapiens2-5B的batch1 pose pipeline均值为{measured:.3f}ms/人体。按相同协议处理100万人体一次，模型pipeline约{teacher_days*24:.1f}小时，即{teacher_days:.2f}天；尚不含磁盘读图、检测、标签写入和其他教师。此数字不是优化后的硬下限，batch等改变后需重新计时。",'',
      '教师阶段按该实测加其他模型与I/O预留，给6–15天/百万人体的规划范围；其他教师未在同一服务器统一验收，不能把旧5060或MeTRAbs条件性速度冒充4090 D实测。若教师只跑所需点组/子集，或批处理有效，可能缩短；若CPU回退或I/O慢，也可能超出。','',
      '## 4. 学生吞吐只是情景输入','',
      '| 任务 | flash假设 | max假设 |','| --- | ---: | ---: |',
      '| MAE式自监督训练 | 100–300人体/秒 | 4–12人体/秒 |',
      '| 完整姿态前向/反向/更新 | 50–150人体/秒 | 2–5人体/秒 |','',
      '这些值不是本项目实测、不是从参数量直接按比例换算的速度，也不是保证范围。max只做过meta与缩小版CPU检查，完整24GB训练是否需要卸载仍未知；若重度卸载、数据预取差或实现低效，可能显著慢于表中下界。','',
      f"编码器前向工作量按24LND²+4LN²D估算（乘加按2次运算，忽略小项），flash约{flops['flash']['encoder_forward_tflops_approx']:.3f}TFLOP/人体，max约{flops['max']['encoder_forward_tflops_approx']:.2f}TFLOP/人体。此处不含空间解码器；反向、重计算和优化器还要另计，不能用过去千张推理耗时直接当训练耗时。",'',
      '基本公式：小时 = 样本数 × 完整遍历轮数 / 实测人体每秒 / 3600。若吞吐已按人体/秒计，不再额外除以batch size。',
      '例如100万人体×30轮=3000万次训练呈现；若max实际3人体/秒，仅蒸馏就约116天。','',
      '## 5. 百万方案逐阶段','',
      '| 阶段 | 模型 | 样本×轮数 | 天数情景 |','| --- | --- | --- | ---: |']
    for r in full['stages']:
        workload='共享一次/规划预留' if r['instances'] is None else f"{r['instances']:,}×{r['epochs']}"
        lines.append(f"| {names[r['phase']]} | {r['model']} | {workload} | {r['hours_low']/24:.2f}–{r['hours_high']/24:.2f} |")
    lines+=['','## 6. 如何缩小估计误差','',
      '训练程序完成后，先给每个模型/任务做200–500个实际微批次的稳定计时，记录总人体数、前向/反向/优化器/重计算时间、峰值显存、数据等待和存盘频率。梯度累积须覆盖多次真实优化器更新，不能只计空循环。','',
      '将真实吞吐替换本目录JSON/计算器中的情景输入，再排GPU租期。建议先做20万人体初版学习曲线；若希望较短周期完成百万规模，需调整样本呈现次数/初始化策略或增加算力，而不能把参数量与1K输入的成本忽略。','',
      '自监督若最终要200轮，相关行约为本示例的4倍；蒸馏数据100万扩到300万且轮数不变，相关教师/蒸馏工作量约3倍。改变batch会影响实际吞吐，不能预先保证等比例加速。','',
      '## 7. 来源与状态','',
      '- 实测来源：Sapiens2教师实验正式1000图/2803人体报告的runtime.csv及原归档。',
      '- [PyTorch梯度检查点说明](https://docs.pytorch.org/docs/2.9/checkpoint.html)：以重计算换显存，节省显存不等于免费加速。',
      '- [MAE预训练示例](https://github.com/facebookresearch/mae/blob/main/PRETRAIN.md)：其大规模配置与本项目不同，不能将论文多卡耗时直接当成本单卡耗时。',
      '- [MAE编码器遮挡实现](https://github.com/facebookresearch/mae/blob/main/models_mae.py)：先移除遮挡token再编码；本项目该包装尚未实现。','',
      '情景参数与精确小时/天数在4090D训练时间情景.json和4090D阶段时间估算.csv；可用工具/estimate_training_time.py重算。本轮没有进行任何学生GPU吞吐或训练测试。','']
    (OUT/'4090D分阶段时间预算.md').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    print(json.dumps({'measured_teacher_one_pass_days':teacher_days,'full_days':full['total_days'],'full_with_reserve_days':full['total_days_with_15pct_reserve'],
                      'pilot_days':pilot['total_days'],'pilot_with_reserve_days':pilot['total_days_with_15pct_reserve'],'student_training_measured':False}))
if __name__=='__main__':main()
