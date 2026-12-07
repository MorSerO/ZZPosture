from __future__ import annotations
from pathlib import Path
import numpy as np
from .io_utils import ROOT,csv_write,save,read
from .metrics import Metrics
from .ap_metrics import prediction,evaluate
from .target69 import evaluate69

def evaluate_baselines(dataset,image_ids,schema,log):
    expected=dataset.expected(image_ids);all_parts=[];all_joints=[];all_ap=[];summary=[];target_rows=[];target_groups=[]
    alignment=read(ROOT/'schema/target69_alignment.json')
    metadata=__import__('json').loads((dataset.root/'baselines/index.json').read_text(encoding='utf-8'))
    for model in metadata['models']:
        log('Re-scoring saved baseline coordinates: '+model['model_id'])
        with np.load(dataset.root/'baselines'/model['file'],allow_pickle=False) as arrays:
            ids=arrays['annotation_ids'];lookup={int(value):i for i,value in enumerate(ids)}
            if len(lookup)!=len(ids):raise ValueError('Duplicate baseline prediction')
            metrics=Metrics(expected,schema['names']);predictions=[]
            projected={}
            for person in expected:
                if person.annotation_id not in lookup:raise ValueError('Missing saved baseline person')
                i=lookup[person.annotation_id];xy=arrays['keypoints'][i];scores=arrays['responses'][i]
                metrics.add(person,xy);predictions.append(prediction(person,xy,scores))
                projected[person.annotation_id]=arrays['target69'][i]
            rows69,groups69=evaluate69(expected,projected,alignment)
            target_rows.extend({'model_id':model['model_id'],**r} for r in rows69)
            target_groups.extend({'model_id':model['model_id'],**r} for r in groups69)
        aps,_=evaluate(dataset.gt_for(image_ids),predictions,schema['oks_sigmas'])
        parts=[{'model_id':model['model_id'],**r} for r in metrics.parts()]
        all_parts.extend(parts);all_joints.extend({'model_id':model['model_id'],**r} for r in metrics.per_joint())
        all_ap.extend({'model_id':model['model_id'],**r} for r in aps)
        summary.append({'model_id':model['model_id'],'pck_public23_pct':parts[0]['pck_bboxdiag_005_pct'],
                        'pck_body17_pct':parts[1]['pck_bboxdiag_005_pct'],'pck_foot6_pct':parts[2]['pck_bboxdiag_005_pct'],
                        'mean_error_public23_px':parts[0]['mean_error_px'],'body17_AP_pct':aps[0]['AP_pct'],'foot6_AP_pct':aps[1]['AP_pct']})
    return {'parts':all_parts,'joints':all_joints,'ap':all_ap,'summary':summary,'metadata':metadata,'target_rows':target_rows,'target_groups':target_groups}

def write_report(run,metrics,ap_rows,timings,info,baselines,log,target_rows,target_groups):
    from .runtime import configure_cache
    configure_cache()
    import matplotlib
    matplotlib.use('Agg',force=True)
    from matplotlib import pyplot as plt
    run=Path(run);figures=run/'figures';figures.mkdir(exist_ok=True)
    teacher_id='sapiens2-5b';parts=[{'model_id':teacher_id,**r} for r in metrics.parts()]
    fixture=info['protocol'].startswith('SYNTHETIC')
    def mark(fig):
        if fixture:fig.suptitle('SYNTHETIC RENDERING FIXTURE - no Sapiens2 execution',fontsize=10)
    joints=[{'model_id':teacher_id,**r} for r in metrics.per_joint()]
    csv_write(run/'per_part.csv',parts);csv_write(run/'per_joint.csv',joints)
    csv_write(run/'official_AP.csv',[{'model_id':teacher_id,**r} for r in ap_rows])
    summary={'model_id':teacher_id,'pck_public23_pct':parts[0]['pck_bboxdiag_005_pct'],
             'pck_body17_pct':parts[1]['pck_bboxdiag_005_pct'],'pck_foot6_pct':parts[2]['pck_bboxdiag_005_pct'],
             'mean_error_public23_px':parts[0]['mean_error_px'],'body17_AP_pct':ap_rows[0]['AP_pct'],'foot6_AP_pct':ap_rows[1]['AP_pct']}
    comparisons=baselines['summary']+[summary];csv_write(run/'accuracy_comparison.csv',comparisons)
    csv_write(run/'parts_comparison.csv',baselines['parts']+parts)
    csv_write(run/'joints_comparison.csv',baselines['joints']+joints)
    combined_targets=baselines['target_rows']+[{'model_id':teacher_id,**r} for r in target_rows]
    combined_groups=baselines['target_groups']+[{'model_id':teacher_id,**r} for r in target_groups]
    csv_write(run/'target69_comparison.csv',combined_targets);csv_write(run/'target69_group_comparison.csv',combined_groups)
    runtime={}
    for key in ['preprocess_ms','forward_ms','decode_ms','pipeline_ms','cuda_forward_ms']:
        values=np.array([r[key] for r in timings],np.float64)
        runtime[key]={'mean':float(values.mean()),'median':float(np.median(values)),'p95':float(np.percentile(values,95)),'p99':float(np.percentile(values,99))}
    runtime['persons_per_second']=1000/runtime['pipeline_ms']['mean']
    save(run/'runtime_summary.json',runtime)
    labels=[r['model_id'] for r in comparisons];x=np.arange(len(labels));width=.24
    fig,ax=plt.subplots(figsize=(13,5))
    for offset,(key,label) in enumerate([('pck_public23_pct','Public23'),('pck_body17_pct','Body17'),('pck_foot6_pct','Feet6')]):
        ax.bar(x+(offset-1)*width,[r[key] if r[key] is not None else np.nan for r in comparisons],width,label=label)
    ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_ylabel('PCK bbox diagonal @0.05 (%)');ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3);ax.grid(axis='y',alpha=.2)
    mark(fig);fig.tight_layout();fig.savefig(figures/'accuracy_comparison.png',dpi=150);plt.close(fig)
    matrix=np.array([[r['pck_bboxdiag_005_pct'] if r['pck_bboxdiag_005_pct'] is not None else np.nan for r in baselines['joints'] if r['model_id']==label] if label!=teacher_id else [r['pck_bboxdiag_005_pct'] if r['pck_bboxdiag_005_pct'] is not None else np.nan for r in joints] for label in labels])
    fig,ax=plt.subplots(figsize=(15,5));heat=ax.imshow(matrix,vmin=0,vmax=100,cmap='viridis',aspect='auto')
    ax.set_yticks(x,labels);ax.set_xticks(range(23),metrics.joints,rotation=65,ha='right');fig.colorbar(heat,ax=ax,label='PCK @0.05 (%)')
    mark(fig);fig.tight_layout();fig.savefig(figures/'joint_heatmap.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.hist([r['pipeline_ms'] for r in timings],bins=min(40,max(5,len(timings)//5)),color='#336699')
    ax.set_xlabel('Sapiens2 pose pipeline (ms/person)');ax.set_ylabel('Persons');mark(fig);fig.tight_layout();fig.savefig(figures/'latency.png',dpi=150);plt.close(fig)
    def fmt(value):return 'N/A' if value is None else f'{value:.3f}'
    target_ids=[p['target_id'] for p in read(ROOT/'schema/target69_alignment.json')['points']]
    target_matrix=np.array([[r['pck_bboxdiag_005_pct'] if r['pck_bboxdiag_005_pct'] is not None else np.nan for r in combined_targets if r['model_id']==label] for label in labels])
    fig,ax=plt.subplots(figsize=(21,5));cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#cccccc')
    heat=ax.imshow(np.ma.masked_invalid(target_matrix),vmin=0,vmax=100,cmap=cmap,aspect='auto')
    ax.set_yticks(x,labels);ax.set_xticks(range(69),target_ids,rotation=90);ax.set_title('Target69: face mappings are provisional; gray means not evaluated')
    fig.colorbar(heat,ax=ax,label='PCK @0.05 (%)');mark(fig);fig.tight_layout();fig.savefig(figures/'target69_heatmap.png',dpi=150);plt.close(fig)
    lines=['# Sapiens2-5B 原69点目标对齐实验报告','',
           f"图片：{info['images']}；人体：{info['persons']}；有效公共点：{parts[0]['labelled_keypoints']}。",'',
           f"协议：{info['protocol']}；{info['dtype']}；flip={info['flip']}；GPU：{info['environment']['gpu_name']}。",'',
           f"本次复用源运行预测人体数：{info.get('resumed_persons',0)}；恢复时各行保留来源，当前进程耗时不是从头完整运行耗时。",'',
           '目标点表保持原69点。身体17＋足6为23个严格公共点；18个面部锚点是名义映射候选，单列误差供核查；另28项无可靠对应，保留缺项。',
           '全部308点原始预测仅作溯源保留，不以308点替换任务点表。没有完整69/308真值，不输出伪造的全69总分、308总AP或133点全身AP。','',
           '| 模型 | 公共23 PCK.05 % | 身体17 PCK.05 % | 足6 PCK.05 % | 公共23 EPE px | 身体AP | 足AP |','|---|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:lines.append('| '+r['model_id']+' | '+' | '.join(fmt(r[k]) for k in ['pck_public23_pct','pck_body17_pct','pck_foot6_pct','mean_error_public23_px','body17_AP_pct','foot6_AP_pct'])+' |')
    lines+=['','## 69点覆盖与面部候选映射','','面部点的命名不等同于已验证的标注一致性，以下单列结果须结合预检叠加检查；不混入上面的严格23点主指标。',
            '','| 模型 | 候选面部有效点 | 候选PCK.05 % | 候选EPE px |','|---|---:|---:|---:|']
    for r in combined_groups:
        if r['mapping_group']=='candidate':lines.append('| '+r['model_id']+' | '+str(r['evaluated_points'])+' | '+fmt(r['pck_bboxdiag_005_pct'])+' | '+fmt(r['mean_error_px'])+' |')
    lines+=['','![target69](figures/target69_heatmap.png)','',
            '灰色表示缺少预测或参考，不计为错误或正确。原COCO有61个目标点的部分参考；GPA8节点不在这批COCO标签内，Sapiens2亦无对应GPA链。旧133点模型有额外面部目标预测，因此69表中覆盖比新模型的保守映射更多；不把覆盖差异冒充同一指标的精度差异。']
    lines+=['','![accuracy](figures/accuracy_comparison.png)','','![joints](figures/joint_heatmap.png)','',
            '## 各部位定位结果','','| 部位 | 有效点 | PCK.05 % | PCK.10 % | 平均像素误差 | 归一化误差 |','|---|---:|---:|---:|---:|---:|']
    for r in parts:lines.append('| '+r['body_part']+' | '+str(r['labelled_keypoints'])+' | '+' | '.join(fmt(r[k]) for k in ['pck_bboxdiag_005_pct','pck_bboxdiag_010_pct','mean_error_px','normalized_mean_error'])+' |')
    lines+=['','## 本次GPU计时','','| 范围 | 均值 ms/人体 | P95 ms/人体 |','|---|---:|---:|']
    for key in ['preprocess_ms','forward_ms','decode_ms','pipeline_ms','cuda_forward_ms']:lines.append(f"| {key} | {runtime[key]['mean']:.3f} | {runtime[key]['p95']:.3f} |")
    lines+=['','![latency](figures/latency.png)','',
            'PCK.05/.10：原始未扩框人体框对角线的5%/10%为容差，按有效参考点微平均；低预测响应不删点。',
            'EPE：预测与参考的平均像素欧氏距离；归一化误差以原始框对角线相除。AP：沿用已留档的官方COCO扩展评测器，分别计算身体与足，不混作308点正确率。',
            'preprocess_ms包含本次CPU裁剪/归一化、传入GPU及同步；forward_ms为同步前向墙钟；decode_ms包含原生UDP/DARK、传回CPU与坐标核查；pipeline_ms为三者总范围，排除读图、保存、绘图及AP评测。cuda_forward_ms只统计GPU事件之间的前向耗时。',
            '旧模型只有已保存预测的重新评分，未在本云GPU重新执行；原GPU、后端和FP32与本次BF16/FP16可能不同，因此不把旧速度与新速度直接排名。',
            '每秒人体数不等于多人视频FPS。原始响应不当作已校准正确概率，测试集教师输出不作为后续学生训练池。',
            '所有参数、权重/数据摘要、GPU证据、分点表、逐人体预测和代码快照应与本报告共同留档。','']
    (run/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    log('Report, part tables, joint tables and comparison plots saved.')
    return {'accuracy':summary,'runtime':runtime,'reference_points':parts[0]['labelled_keypoints']}
