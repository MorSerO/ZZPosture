from __future__ import annotations

import csv
import os
import numpy as np
from .io_utils import EXPERIMENT,read,save,csv_write


def load_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def aggregate(run,successes,failures,config):
    expected=config['model_ids'];finished={r['model_id'] for r in successes+failures}
    state=('complete' if not failures else 'incomplete') if finished==set(expected) else 'running'
    save(run/'summary.json',{'state':state,'models':successes,'failed_models':failures,'config':config})
    rows=[r['summary'] for r in successes]
    if rows:csv_write(run/'summary.csv',rows)
    bodies=[];joints=[];ap=[]
    for result in successes:
        model=result['model_id'];folder=run/'models'/model
        bodies.extend({'model_id':model,**row} for row in load_csv(folder/'per_body_part.csv'))
        joints.extend({'model_id':model,**row} for row in load_csv(folder/'per_joint.csv'))
        ap.extend({'model_id':model,**row} for row in result['official_ap'])
    for name,records in [('body_parts_comparison.csv',bodies),('joints_comparison.csv',joints),('official_ap_comparison.csv',ap)]:
        if records:csv_write(run/name,records)
    body_ids=config['body_groups'];joint_names=config['joint_names']
    body_wide=[];joint_wide=[]
    for group in body_ids:
        row={'body_part_id':group['id'],'body_part':group['label']}
        for model in expected:
            match=next((r for r in bodies if r['model_id']==model and r['body_part_id']==group['id']),None)
            row[model]=float(match['pck_bboxdiag_005_pct']) if match and match['pck_bboxdiag_005_pct'] else None
        body_wide.append(row)
    for j,name in enumerate(joint_names):
        row={'joint_index':j,'joint_name':name}
        for model in expected:
            match=next((r for r in joints if r['model_id']==model and int(r['joint_index'])==j),None)
            row[model]=float(match['pck_bboxdiag_005_pct']) if match and match['pck_bboxdiag_005_pct'] else None
        joint_wide.append(row)
    csv_write(run/'body_parts_pck05_wide.csv',body_wide);csv_write(run/'joints_pck05_wide.csv',joint_wide)
    text=['# COCO-WholeBody133对照实验','',f"日期：{config['date']}；阶段：{config['stage']}；状态：{state}。",'',
          f"协议：{config.get('protocol','development-udp-v1')}。每个模型按任务头的坐标编码进行裁剪及解码，具体配置见entries。",'',
          f"目标图片{config['images']}；共同人体{len(config['annotation_ids'])}；模型{len(successes)}/{len(expected)}已通过；失败{len(failures)}。",'',
          '采用同一GT框、扩框1.25、FP32、TF32关闭、无flip test、单人体batch1；先真实GPU卷积与结构化模型执行验收，结束profiling后预热并计时。','',
          '| 模型 | 浮点量M | 输入高×宽 | PCK.05 % | PCK.10 % | EPE px | NME | WholeBody AP % | Body17 AP % | pipeline均值ms | P95 ms | 人体/s |',
          '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def value(v,places=2):return '不适用' if v is None else f'{v:.{places}f}'
    for r in rows:
        text.append('| '+' | '.join([r['model_id'],value(r['floating_initializer_M'],3),f"{r['input_height']}×{r['input_width']}",
            value(r['pck_bboxdiag_005_pct']),value(r['pck_bboxdiag_010_pct']),value(r['mean_error_px']),value(r['normalized_mean_error'],5),
            value(r['wholebody_AP_pct']),value(r['body_AP_pct']),value(r['mean_pose_pipeline_ms']),value(r['p95_pose_pipeline_ms']),value(r['pose_pipeline_persons_per_second'])])+' |')
    text+=['','PCK为全部有效点的微平均，EPE为像素误差；NME先除未扩身体框对角线。仅使用GT部位有效且v>0的参考，不按预测置信度删困难点。',
           'WholeBody AP采用官方133点sigma及保留的官方Python评测；Body17 AP另列，两者不能互换，也不能直接与不同样本/点集的旧数字排名。AP单位0-100，缺少有效GT时留空。','',
           '## 各部位PCK@0.05（%）','',
           '| 部位 | '+' | '.join(expected)+' |','| --- | '+' | '.join(['---:']*len(expected))+' |']
    for r in body_wide:text.append('| '+r['body_part']+' | '+' | '.join(value(r[m]) if r[m] is not None else '未完成/无参考' for m in expected)+' |')
    text+=['','## 133关键点PCK@0.05（%）','',
           '| 点名 | '+' | '.join(expected)+' |','| --- | '+' | '.join(['---:']*len(expected))+' |']
    for r in joint_wide:text.append('| '+r['joint_name']+' | '+' | '.join(value(r[m]) if r[m] is not None else '未完成/无参考' for m in expected)+' |')
    text+=['','## 速度与文件','',
           '纯会话调用包括ORT接口固有传输及同步；pipeline还含裁剪/颜色/归一化和解码还原。读图、评分、画图、模型加载、GPU探针、profiling及预热排除于主延迟。人体/秒不是完整视频FPS。',
           '本次为二维定位，不计算3D MPJPE。整体133点容易受脸点占比和身体框尺度影响，应同时看部位、公共17点与无脸65子集。',
           '原始133坐标、响应、仿射参数、逐人体/点/部位表、官方AP日志、原始首样本响应、算子追踪和图示在各模型目录；失败不进入完整排名。']
    if failures:text+=['','失败记录：']+[f"- {f['model_id']}：{f['reason']}" for f in failures]
    (run/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    if not rows:return
    full_persons=config['full_persons'];estimates=[]
    for row in rows:
        setup=max(0.,row['worker_wall_seconds']-row['loop_seconds']-row['official_evaluation_seconds'])
        estimates.append({'model_id':row['model_id'],'estimated_full_seconds':setup+
                          row['loop_seconds']*full_persons/row['persons']+
                          row['official_evaluation_seconds']*1000/config['images']})
    save(run/'runtime_estimate.json',{'basis_images':config['images'],'target_images':1000,'measured_models':len(rows),
          'models':estimates,'sum_estimated_seconds':sum(r['estimated_full_seconds'] for r in estimates),
          'limitation':'rough extrapolation; setup, first execution, filesystem and AP evaluation may differ'})
    os.environ['MPLCONFIGDIR']=str(EXPERIMENT/'.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    for row in rows:
        ax.scatter(row['mean_pose_pipeline_ms'],row['pck_bboxdiag_005_pct'])
        ax.annotate(row['model_id'],(row['mean_pose_pipeline_ms'],row['pck_bboxdiag_005_pct']),fontsize=7)
    ax.set_xlabel('Pose pipeline (ms/person)');ax.set_ylabel('PCK bboxdiag @0.05 (%)');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(run/'accuracy_speed.png',dpi=160,metadata={'Software':None});plt.close(fig)
    values=np.array([[np.nan if r[m] is None else r[m] for m in expected] for r in body_wide])
    fig,ax=plt.subplots(figsize=(max(8,len(expected)*1.2),4.5))
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#ddd')
    plot=ax.imshow(np.ma.masked_invalid(values),vmin=0,vmax=100,aspect='auto',cmap=cmap)
    ax.set_xticks(range(len(expected)),expected,rotation=30,ha='right',fontsize=8)
    ax.set_yticks(range(len(body_wide)),[r['body_part_id'] for r in body_wide]);fig.colorbar(plot,ax=ax,label='PCK@0.05 (%)')
    for i in range(len(body_wide)):
        for j in range(len(expected)):
            ax.text(j,i,'--' if np.isnan(values[i,j]) else f'{values[i,j]:.1f}',ha='center',va='center',fontsize=8)
    fig.tight_layout();fig.savefig(run/'body_part_accuracy.png',dpi=160,metadata={'Software':None});plt.close(fig)
    thresholds=np.linspace(0,.15,151);fig,ax=plt.subplots(figsize=(9,5));curve_rows=[]
    for result in successes:
        with np.load(run/'models'/result['model_id']/'predictions.npz',allow_pickle=False) as z:
            errors=z['normalized_errors'][z['valid_masks']]
        points=[float(np.mean(errors<=t)*100) for t in thresholds]
        ax.plot(thresholds,points,label=result['model_id'])
        curve_rows.extend({'model_id':result['model_id'],'threshold':float(t),'pck_pct':p} for t,p in zip(thresholds,points))
    ax.set_xlabel('2D error / GT bbox diagonal');ax.set_ylabel('PCK (%)');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(run/'pck_curves.png',dpi=160,metadata={'Software':None});plt.close(fig)
    csv_write(run/'pck_curves.csv',curve_rows)
