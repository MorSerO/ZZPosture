from __future__ import annotations

import csv
from datetime import date
import os

import numpy as np

from .data_metrics import GPA_BODY_PARTS, GPA_JOINT_NAMES, GPA_JOINT_LABELS
from .io_utils import EXPERIMENT, save_json, write_csv


def load_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def comparison_tables(run,successes,model_ids):
    by_body={};by_joint={};body_long=[];joint_long=[]
    for result in successes:
        model=result['model_id'];folder=run/'models'/model
        body=load_rows(folder/'per_body_part.csv');joint=load_rows(folder/'per_joint.csv')
        by_body[model]={r['body_part_id']:r for r in body}
        by_joint[model]={r['joint_name']:r for r in joint}
        body_long.extend({'model_id':model,**r} for r in body)
        joint_long.extend({'model_id':model,**r} for r in joint)
    body_wide=[];joint_wide=[]
    for key,label,indices in GPA_BODY_PARTS:
        row={'body_part_id':key,'body_part':label,'joints_per_person':len(indices)}
        for model in model_ids:
            value=by_body.get(model,{}).get(key)
            row[model]=None if value is None else float(value['pck_bboxdiag_005_pct'])
        body_wide.append(row)
    for name,label in zip(GPA_JOINT_NAMES,GPA_JOINT_LABELS):
        row={'joint_name':name,'joint_cn':label}
        for model in model_ids:
            value=by_joint.get(model,{}).get(name)
            row[model]=None if value is None else float(value['pck_bboxdiag_005_pct'])
        joint_wide.append(row)
    if body_long:write_csv(run/'body_parts_comparison.csv',body_long)
    if joint_long:write_csv(run/'joints_comparison.csv',joint_long)
    write_csv(run/'body_parts_pck05_wide.csv',body_wide)
    write_csv(run/'joints_pck05_wide.csv',joint_wide)
    return body_wide,joint_wide


def heatmap(path,rows,model_ids,label_key,title):
    import matplotlib.pyplot as plt
    values=np.array([[np.nan if row[model] is None else row[model] for model in model_ids] for row in rows])
    figure,ax=plt.subplots(figsize=(8,max(4,len(rows)*.28+1.5)))
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dddddd')
    plot=ax.imshow(np.ma.masked_invalid(values),aspect='auto',vmin=0,vmax=100,cmap=cmap)
    ax.set_xticks(range(len(model_ids)),model_ids,rotation=20,ha='right')
    ax.set_yticks(range(len(rows)),[r[label_key] for r in rows]);ax.set_title(title)
    for i in range(len(rows)):
        for j in range(len(model_ids)):
            value=values[i,j]
            ax.text(j,i,'--' if np.isnan(value) else f'{value:.1f}',ha='center',va='center',fontsize=8,
                    color='black' if np.isnan(value) or value>70 else 'white')
    figure.colorbar(plot,ax=ax,label='PCK bboxdiag @0.05 (%)')
    figure.tight_layout();figure.savefig(path,dpi=160,metadata={'Software':None});plt.close(figure)


def aggregate_results(run,successes,failures,config):
    rows=[value['summary'] for value in successes]
    model_ids=config['model_ids']
    finished={x['model_id'] for x in successes+failures}
    complete=finished==set(model_ids)
    state=('complete' if not failures else 'incomplete') if complete else 'running'
    save_json(run/'summary.json',{'state':state,'models':successes,'failed_models':failures,'config':config})
    if rows:write_csv(run/'summary.csv',rows)
    body,joints=comparison_tables(run,successes,model_ids)
    text=['# MeTRAbs GPA34实验记录','',f"日期：{date.today().isoformat()}",
          f"阶段：{config['stage']}；设备：{config['device']}；目标样本数：{config['images']}。",'',
          f"状态：{state}；成功模型{len(successes)}/{len(model_ids)}；失败{len(failures)}；待执行{len(model_ids)-len(finished)}。",'',
          '主表沿用已有COCO17实验的2D指标名称、阈值和百分比单位；GPA的点集和参考框来源不同，不能直接用两套数据的分数给模型跨数据集排名。',
          '输入为固定GPA普通裁剪子集，源图256×256，384模型会再采样。参考34点紧框扩1.25，API使用真实裁剪内参，无检测器。',
          'num_aug=1沿用导出API单增强；保留原包内部混合精度，不能称完全无增强或全链路FP32。','',
          '## 2D准确性与速度主表','',
          '| 模型 | PCK .05 % | PCK .10 % | 像素误差 | 归一化误差 | COCO AP | 总延迟均值 ms | 总延迟P95 ms |',
          '| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |']
    for row in rows:
        text.append(f"| {row['model_id']} | {row['pck_bboxdiag_005_pct']:.3f} | {row['pck_bboxdiag_010_pct']:.3f} | {row['mean_error_px']:.3f} | {row['normalized_mean_error']:.5f} | 不适用 | {row['mean_pose_pipeline_ms']:.3f} | {row['p95_pose_pipeline_ms']:.3f} |")
    text+=['','GPA34没有本项目已核实的标准OKS sigma与COCO17点位/面积参考，AP/OKS留空，不伪造0分或套17点参数。纯网络前向未单独隔离，mean_inference_ms/p95_inference_ms同样留空；可比的速度主列是完整姿态pipeline。','',
           '## 各部位PCK@0.05对照','',
           '| 部位 | 每人点数 | '+' | '.join(model_ids)+' |',
           '| --- | ---: | '+' | '.join(['---:']*len(model_ids))+' |']
    for row in body:
        values=['未完成' if row[m] is None else f"{row[m]:.2f}%" for m in model_ids]
        text.append('| '+row['body_part']+' | '+str(row['joints_per_person'])+' | '+' | '.join(values)+' |')
    text+=['','部位组互不重叠并覆盖全部34点；逐部位的PCK@0.10、像素误差和归一化误差见body_parts_comparison.csv。',
           '34个关节的同类指标见joints_comparison.csv与joints_pck05_wide.csv，热力图见body_part_accuracy.png和joint_accuracy.png。','',
           '## 34个关键点PCK@0.05对照','',
           '| 关键点 | 点名 | '+' | '.join(model_ids)+' |',
           '| --- | --- | '+' | '.join(['---:']*len(model_ids))+' |']
    for row in joints:
        values=['未完成' if row[m] is None else f"{row[m]:.2f}%" for m in model_ids]
        text.append('| '+row['joint_cn']+' | '+row['joint_name']+' | '+' | '.join(values)+' |')
    text+=['',
           '## 3D附加指标','',
           '| 模型 | 相机绝对MPJPE mm | 根点相对MPJPE mm | PA-MPJPE mm | PCK3D@150mm % |',
           '| --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        text.append(f"| {row['model_id']} | {row['absolute_mpjpe_mm']:.3f} | {row['root_relative_mpjpe_mm']:.3f} | {row['pa_mpjpe_mm']:.3f} | {row['pck3d_150mm']*100:.3f} |")
    if failures:
        text+=['','本轮不完整，失败数据已留档，不能把成功部分当完整对照。']
        text+=[f"- {x['model_id']}：{x['reason']}" for x in failures]
    text+=['','## 口径与文件','',
           'PCK使用未扩紧框对角线归一化，0.05/0.10与旧实验公式一致。GPA没有COCO式独立人工人体框，本次参考框是34点极值框；原COCO实验使用其人工框。',
           '总pipeline从RGB数组准备到同步读取2D/3D输出，含官方裁剪、网络、还原与传输，不含磁盘读图、评分或画图；不是视频FPS。',
           '3D根点指标各自减pelv，包含34点；PA允许正常旋转、平移、统一尺度，不允许镜像。',
           '模型原生与GPA点序的原始预测、逐样本/逐点/逐部位CSV、环境、设备证据与失败状态在各模型子目录。']
    (run/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    if not rows:return
    estimates=[]
    for row in rows:
        setup=max(0.,row['worker_wall_seconds']-row['measured_loop_seconds'])
        estimates.append({'model_id':row['model_id'],'estimated_1000_seconds':setup+row['measured_loop_seconds']*1000/config['images']})
    save_json(run/'runtime_estimate.json',{'basis_images':config['images'],'target_images':1000,'run_complete':complete and not failures,
               'measured_inference':True,'models':estimates,'sum_estimated_seconds':sum(x['estimated_1000_seconds'] for x in estimates),
               'limitation':'cold compilation, shared cache and future environment changes can alter elapsed time'})
    os.environ['MPLCONFIGDIR']=str(EXPERIMENT/'.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,ax=plt.subplots(figsize=(8,5))
    for row in rows:
        ax.scatter(row['mean_pose_pipeline_ms'],row['pck_bboxdiag_005_pct'])
        ax.annotate(row['model_id'],(row['mean_pose_pipeline_ms'],row['pck_bboxdiag_005_pct']),fontsize=8)
    ax.set_xlabel('Pose pipeline (ms/person)');ax.set_ylabel('PCK bboxdiag @0.05 (%)')
    ax.grid(alpha=.25);figure.tight_layout();figure.savefig(run/'accuracy_speed.png',dpi=160,metadata={'Software':None});plt.close(figure)
    heatmap(run/'body_part_accuracy.png',body,model_ids,'body_part_id','Body part PCK @0.05')
    heatmap(run/'joint_accuracy.png',joints,model_ids,'joint_name','Joint PCK @0.05')
