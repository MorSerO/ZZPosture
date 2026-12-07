"""Figures and extra audited tables for the retained WholeBody run."""
from __future__ import annotations
import argparse
import copy
import importlib.util
from pathlib import Path
import shutil
import os
import sys

import numpy as np
from PIL import Image

from audit_wholebody_report import ROOT,read,save,sha,rows,write_csv


def pair(facts,a,b,subset='wholebody'):
    for r in facts['comparisons']:
        if r['subset']!=subset:continue
        if (r['a'],r['b'])==(a,b):return r
        if (r['a'],r['b'])==(b,a):
            result=copy.deepcopy(r);result.update(a=a,b=b,code_a=r['code_b'],code_b=r['code_a'],
                delta_pck05_pp=-r['delta_pck05_pp'],ci_low_pp=-r['ci_high_pp'],ci_high_pp=-r['ci_low_pp'],
                delta_wholebody_ap_pp=-r['delta_wholebody_ap_pp'],pipeline_ratio_a_over_b=1/r['pipeline_ratio_a_over_b'],
                parameter_ratio_a_over_b=1/r['parameter_ratio_a_over_b'])
            return result
    raise KeyError((a,b,subset))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True,type=Path);args=parser.parse_args()
    out=args.out.resolve();facts=read(out/'audit/checked_results.json');run=ROOT/'实验'/facts['run_id']
    if (out/'audit/report_finalized.json').exists():raise RuntimeError('report finalized; choose another analysis ID')
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager,FontProperties
    fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
        'axes.unicode_minus':False,'font.size':10,'axes.titlesize':12,'figure.dpi':120,
        'savefig.dpi':190,'axes.spines.top':False,'axes.spines.right':False})
    spec=importlib.util.spec_from_file_location('metadata_scan',ROOT/'工具/onnx_metadata.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rescans=[]
    for model in facts['models']:
        scanned=module.inspect(ROOT/model['graph_file'])
        assert scanned['floating_initializer_elements']/1e6==model['params_M']
        assert not any(k in scanned['initializers_by_dtype'] for k in ['10','11','16'])
        rescans.append({'model_id':model['model_id'],'floating_initializer_elements':scanned['floating_initializer_elements'],
                        'initializers_by_dtype':scanned['initializers_by_dtype'],'external_files':len(scanned['external_tensors']),
                        'graph_sha256':model['graph_sha256'],'state':'passed'})
    save(out/'audit/parameter_recheck.json',rescans)
    shutil.copyfile(ROOT/'工具/onnx_metadata.py',out/'code/onnx_metadata.py')
    models=facts['models'];codes=[m['code'] for m in models];labels=[m['model_id'] for m in models]
    palette=plt.get_cmap('tab10').colors[:8];y=np.arange(8)
    def finish(fig,name):
        fig.tight_layout(pad=1.2);fig.savefig(out/'figures'/name,bbox_inches='tight',metadata={'Software':None});plt.close(fig)
    def header_note(fig):
        fig.text(.5,.005,'  |  '.join(f'{m["code"]} {m["model_id"]}' for m in models),ha='center',fontsize=6.6)
    def heatmap(records,groups,key,name,title,cmap='viridis',vmin=None,vmax=None):
        fig,ax=plt.subplots(figsize=(12.6,4.9))
        values=np.array([[next(r[key] for r in records if r['model_id']==m['model_id'] and r['body_part_id']==g[0]) for m in models] for g in groups])
        im=ax.imshow(values,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
        ax.set_xticks(y,codes);ax.set_yticks(np.arange(len(groups)),[g[1] for g in groups]);ax.set_title(title,pad=12)
        for a in range(values.shape[0]):
            for b in range(values.shape[1]):
                level=(values[a,b]-im.norm.vmin)/max(im.norm.vmax-im.norm.vmin,1e-9)
                dark=(cmap=='viridis' and level<.33) or (cmap in ['Blues','YlOrRd'] and level>.65)
                ax.text(b,a,f'{values[a,b]:.2f}',ha='center',va='center',fontsize=10,color='white' if dark else '#111')
        fig.colorbar(im,ax=ax,shrink=.9);finish(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(12.7,4.8))
    for i,m in enumerate(models):
        p=m['pck_bboxdiag_005_pct'];low=m['wholebody_pck05_ci_low'];high=m['wholebody_pck05_ci_high']
        axes[0].errorbar(p,i,xerr=[[p-low],[high-p]],fmt='o',capsize=4,color=palette[i])
        axes[0].text(high+.03,i,f'{p:.2f}',va='center',fontsize=9)
    axes[0].set_yticks(y,[f'{c}  {l}' for c,l in zip(codes,labels)]);axes[0].invert_yaxis()
    axes[0].set_xlabel('PCK@0.05 (%)，图片级95%抽样区间');axes[0].grid(axis='x',alpha=.2)
    axes[0].set_xlim(min(m['wholebody_pck05_ci_low'] for m in models)-.2,max(m['wholebody_pck05_ci_high'] for m in models)+.6)
    axes[1].barh(y,[m['wholebody_AP_pct'] for m in models],color=palette)
    axes[1].set_yticks(y,codes);axes[1].invert_yaxis();axes[1].set_xlim(0,100);axes[1].set_xlabel('WholeBody AP (%)，GT框条件')
    for i,m in enumerate(models):axes[1].text(m['wholebody_AP_pct']+.8,i,f'{m["wholebody_AP_pct"]:.2f}',va='center')
    fig.suptitle('共同1000张图片的整体定位表现',fontsize=15);finish(fig,'01_accuracy.png')
    curves=rows(out/'tables/pck_curves.csv');fig,axes=plt.subplots(1,2,figsize=(12.3,4.4))
    for ax,subset,title in zip(axes,['wholebody','no_face65'],['全部有效133点','无脸65点子集']):
        for i,m in enumerate(models):
            data=[r for r in curves if r['model_id']==m['model_id'] and r['subset']==subset]
            ax.plot([float(r['threshold']) for r in data],[float(r['pck_pct']) for r in data],color=palette[i],label=m['code'],linewidth=1.6)
        for x in [.05,.10]:ax.axvline(x,color='#777',linestyle='--',linewidth=.8)
        ax.set_xlim(0,.10);ax.set_ylim(0,100);ax.set_title(title);ax.set_xlabel('允许误差 / 未扩人体框对角线');ax.set_ylabel('PCK (%)');ax.grid(alpha=.2)
    axes[1].legend(ncol=4,fontsize=8,loc='lower right');finish(fig,'02_pck_curves.png')
    fig,ax=plt.subplots(figsize=(11.4,4.8))
    for j,(key,label,color) in enumerate([('mean_inference_ms','纯会话均值','#386a8b'),('mean_pose_pipeline_ms','pipeline均值','#dd9b39'),('p95_pose_pipeline_ms','pipeline P95','#9aa8b4')]):
        ax.barh(y+(j-1)*.24,[m[key] for m in models],height=.22,color=color,label=label)
    ax.set_yticks(y,codes);ax.invert_yaxis();ax.set_xlabel('毫秒 / 人体，越小越快');ax.set_title('稳定延迟均值与P95');ax.legend(loc='lower right');ax.grid(axis='x',alpha=.2)
    finish(fig,'03_latency.png')
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.7));left=np.zeros(8)
    for key,label,color in [('mean_preprocess_ms','裁剪/归一化','#6a9fba'),('mean_inference_ms','ORT会话','#345e7b'),('mean_decode_ms','解码/还原','#d8a044')]:
        values=np.array([m[key] for m in models]);axes[0].barh(y,values,left=left,color=color,label=label);left+=values
    left=np.zeros(8)
    stages=[([m['mean_pose_pipeline_ms']*2803/1000 for m in models],'稳定pose','#345e7b'),
            ([m['loop_seconds']-m['mean_pose_pipeline_ms']*2803/1000 for m in models],'循环其余','#6a9fba'),
            ([m['official_evaluation_seconds'] for m in models],'官方AP','#d8a044'),
            ([m['worker_wall_seconds']-m['loop_seconds']-m['official_evaluation_seconds'] for m in models],'设置/收尾','#b7c1c9')]
    for values,label,color in stages:
        assert min(values)>=0;axes[1].barh(y,values,left=left,color=color,label=label);left+=values
    for ax in axes:ax.set_yticks(y,codes);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    axes[0].set_xlabel('毫秒 / 人体');axes[0].set_title('Pose pipeline内部构成');axes[0].legend(fontsize=8)
    axes[1].set_xlabel('秒 / 模型的完整工作进程');axes[1].set_title('模型工作进程耗时构成');axes[1].legend(fontsize=8)
    finish(fig,'04_time_components.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax,key,title in [(axes[0],'pck_bboxdiag_005_pct','PCK@0.05与延迟'),(axes[1],'wholebody_AP_pct','WholeBody AP与延迟')]:
        for i,m in enumerate(models):
            ax.scatter(m['mean_pose_pipeline_ms'],m[key],color=palette[i],s=50,zorder=3)
            ax.annotate(m['code'],(m['mean_pose_pipeline_ms'],m[key]),xytext=(5,5),textcoords='offset points',fontsize=9)
        front=sorted([m for m in models if m['pareto_'+key]],key=lambda m:m['mean_pose_pipeline_ms'])
        ax.plot([m['mean_pose_pipeline_ms'] for m in front],[m[key] for m in front],linestyle='--',color='#777',linewidth=1,label='本次点估计Pareto边界')
        ax.set_title(title);ax.set_xlabel('pipeline均值 (ms/人体)');ax.set_ylabel('分数 (%)');ax.grid(alpha=.2);ax.margins(x=.14,y=.15);ax.legend(fontsize=8)
    finish(fig,'05_accuracy_speed.png')
    groups=[('body','身体17'),('foot','足6'),('face','脸68'),('lefthand','左手21'),('righthand','右手21'),('no_face65','无脸65')]
    heatmap(facts['body_parts'],groups,'pck_bboxdiag_005_pct','06_body_pck.png','各部位PCK@0.05 (%)；颜色范围80-100',vmin=80,vmax=100)
    heatmap(facts['official_ap'],groups[:5],'AP_pct','07_body_ap.png','各部位官方AP (%)；均使用人体area',vmin=0,vmax=100)
    heatmap(facts['body_parts'],groups,'mean_error_px','08_body_error.png','各部位平均像素误差 EPE (px)，越小越好',cmap='YlOrRd',vmin=0)
    region_as_body=[{**r,'body_part_id':r['region_id']} for r in facts['body17_regions']]
    region_groups=[]
    for r in facts['body17_regions']:
        item=(r['region_id'],r['region'])
        if item not in region_groups:region_groups.append(item)
    heatmap(region_as_body,region_groups,'pck_bboxdiag_005_pct','09_body17_regions.png','公共身体17点的部位表现 (%)；颜色范围60-100',cmap='Blues',vmin=60,vmax=100)
    selected=[('vitpose-plus-h-133','vitpose-plus-l-133'),('vitpose-plus-h-133','rtmw-l-384'),
              ('rtmw-l-384','rtmw-l-256'),('dwpose-l-384','dwpose-m-256'),
              ('vitpose-plus-b-133','vitpose-plus-s-133'),('vitpose-plus-l-133','vitpose-plus-b-133'),
              ('vitpose-plus-s-133','dwpose-m-256'),('rtmw-l-256','dwpose-l-384')]
    comparisons=[pair(facts,a,b) for a,b in selected];facts['selected_comparisons']=comparisons
    write_csv(out/'tables/selected_comparisons.csv',comparisons)
    fig,ax=plt.subplots(figsize=(11.8,4.5))
    for i,p in enumerate(comparisons):
        ax.errorbar(p['delta_pck05_pp'],i,xerr=[[p['delta_pck05_pp']-p['ci_low_pp']],[p['ci_high_pp']-p['delta_pck05_pp']]],fmt='o',color='#345e7b',capsize=4)
    ax.axvline(0,color='#777',linestyle='--');ax.set_yticks(range(len(comparisons)),[p['code_a']+' - '+p['code_b'] for p in comparisons]);ax.invert_yaxis()
    ax.set_xlabel('PCK@0.05差异（百分点），图片级配对95%抽样区间');ax.set_title('同一批图片上的配对差异');ax.grid(axis='x',alpha=.2)
    finish(fig,'10_paired_differences.png')
    matrix=np.array([[r['pck_bboxdiag_005_pct'] for r in facts['joints'] if r['model_id']==m['model_id']] for m in models])
    fig,ax=plt.subplots(figsize=(14.2,4.3));im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=100,cmap='viridis')
    ax.set_yticks(y,codes);ax.set_xticks([0,5,10,16,17,22,23,40,60,80,90,91,111,112,132]);ax.set_xlabel('官方133点索引（从0开始）')
    for start,end,label in [(0,17,'身体17'),(17,23,'足6'),(23,91,'脸68'),(91,112,'左手21'),(112,133,'右手21')]:
        ax.text((start+end-1)/2,-1.0,label,ha='center',va='bottom',fontsize=10)
        if start:ax.axvline(start-.5,color='white',linewidth=1)
    fig.colorbar(im,ax=ax,label='PCK@0.05 (%)',shrink=.85);finish(fig,'11_joints_pck.png')
    config=read(run/'config.json');data=Path(config['dataset']);gt=read(data/'annotations.json');anns={a['id']:a for a in gt['annotations']}
    image_info={i['id']:i for i in gt['images']};example=None
    for ann_id in config['annotation_ids']:
        a=anns[ann_id]
        if a['face_valid'] and a['lefthand_valid'] and a['righthand_valid'] and min(a['bbox'][2:])>=100:
            example=a;break
    assert example is not None
    x,y0,w,h=example['bbox'];image=Image.open(data/'images'/image_info[example['image_id']]['file_name']).convert('RGB')
    ref=np.concatenate([np.array(example[p['annotation_field']]).reshape(p['count'],3) for p in read(data/'joint_schema.json')['parts']])
    valid=ref[:,2]>0
    for p in read(data/'joint_schema.json')['parts']:
        if p['validity_field'] and not example[p['validity_field']]:valid[p['start']:p['end_exclusive']]=False
    body_box=[max(0,x-w*.12),max(0,y0-h*.08),min(image.width,x+w*1.12),min(image.height,y0+h*1.08)]
    face=ref[23:91,:2];low=face.min(axis=0);high=face.max(axis=0);span=np.maximum(high-low,8)
    face_box=[max(0,low[0]-span[0]*.3),max(0,low[1]-span[1]*.3),min(image.width,high[0]+span[0]*.3),min(image.height,high[1]+span[1]*.3)]
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.2))
    for column,model_id in enumerate(['rtmw-l-384','vitpose-plus-h-133']):
        with np.load(run/'models'/model_id/'predictions.npz',allow_pickle=False) as z:
            index=np.where(z['annotation_ids']==example['id'])[0][0];pred=z['keypoints'][index]
        for row,box in enumerate([body_box,face_box]):
            ax=axes[row,column];ax.imshow(image);chosen=valid.copy()
            if row:chosen[:23]=False;chosen[91:]=False
            ax.scatter(ref[chosen,0],ref[chosen,1],s=9 if row else 5,c='#53d86b',label='GT有效参考')
            ax.scatter(pred[chosen,0],pred[chosen,1],s=8 if row else 4,c='#ff9d36',label='模型预测',marker='x')
            ax.set_xlim(box[0],box[2]);ax.set_ylim(box[3],box[1]);ax.set_axis_off();ax.set_title(model_id+('：脸部放大' if row else '：人体'))
    axes[0,0].legend(fontsize=8,loc='lower left');finish(fig,'12_example.png')
    save(out/'audit/example_selection.json',{'image_id':example['image_id'],'annotation_id':example['id'],
         'selection':'first annotation in fixed cohort order with valid face and both hands, bbox width/height at least100',
         'selected_using_model_performance':False,'drawn_points':'GT-valid references and corresponding predictions; green GT, orange predicted',
         'model_inference_rerun':False})
    for suffix,key in [('pck05','pck_bboxdiag_005_pct'),('epe','mean_error_px')]:
        wide=[]
        for group_id,label in groups:
            row={'body_part_id':group_id,'body_part':label}
            for m in models:row[m['model_id']]=next(r[key] for r in facts['body_parts'] if r['model_id']==m['model_id'] and r['body_part_id']==group_id)
            wide.append(row)
        write_csv(out/'tables'/f'body_parts_{suffix}_wide.csv',wide)
    wide=[]
    for index,joint in enumerate(facts['joint_schema']):
        row={'joint_index':index,'joint_name':joint['name'],'oks_sigma':joint['oks_sigma']}
        for m in models:
            r=next(r for r in facts['joints'] if r['model_id']==m['model_id'] and r['joint_index']==index)
            row['valid_points']=r['labelled_keypoints'];row[m['model_id']]=r['pck_bboxdiag_005_pct']
        wide.append(row)
    write_csv(out/'tables/joints_pck05_wide.csv',wide)
    facts['parameter_metadata_rechecked']=True;facts['figures']=sorted(p.name for p in (out/'figures').glob('*.png'))
    save(out/'audit/checked_results.json',facts)
    shutil.copyfile(__file__,out/'code'/Path(__file__).name)
    print('Figures and parameter recheck complete:',len(facts['figures']),flush=True)


if __name__=='__main__':main()
