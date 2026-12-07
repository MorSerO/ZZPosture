"""Scientific plots from independently audited saved predictions."""
from pathlib import Path
import csv,json,os
import numpy as np
OUT=Path(__file__).resolve().parents[1];EXP=OUT.parents[1]
os.environ['MPLCONFIGDIR']=str(EXP/'.cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from PIL import Image

def rows(name):
    with (OUT/'tables'/name).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))

def main():
    f=json.loads((OUT/'audit/checked_results.json').read_text(encoding='utf-8'))
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
                        'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                        'savefig.facecolor':'white'})
    models=f['models'];names=[r['model_id'] for r in models];labels=[r['code']+' '+r['model_id'].replace('vitpose-plus','ViTPose++').replace('-133','') for r in models]
    colors=list(plt.get_cmap('tab10').colors[:8])+['#d45b24']
    def finish(fig,name):
        fig.tight_layout();fig.savefig(OUT/'figures'/name,dpi=190,metadata={'Software':'正姿项目实验分析'});plt.close(fig)
    intervals={(r['model_id'],r['group']):r for r in f['confidence_intervals']}
    fig,axes=plt.subplots(1,3,figsize=(15,6),sharey=True)
    for ax,(group,key,title) in zip(axes,[('public23','pck_public23_pct','公共23点'),('body17','pck_body17_pct','身体17点'),('foot6','pck_foot6_pct','足6点')]):
        for i,model in enumerate(models):
            ci=intervals[(model['model_id'],group)];v=model[key]
            ax.errorbar(v,i,xerr=[[v-ci['ci_low_pct']],[ci['ci_high_pct']-v]],fmt='o',color=colors[i],capsize=3,ms=7 if i==8 else 5)
        ax.set_title(title);ax.set_xlim(78,100);ax.set_xlabel('PCK@0.05 (%)');ax.grid(axis='x',alpha=.22)
    axes[0].set_yticks(range(9),labels);axes[0].invert_yaxis()
    finish(fig,'01_accuracy_intervals.png')
    fig,axes=plt.subplots(1,2,figsize=(13,5.8),sharey=True)
    for ax,(key,title) in zip(axes,[('body17_AP_pct','身体17 AP'),('foot6_AP_pct','足6 AP')]):
        for i,r in enumerate(models):ax.scatter(r[key],i,color=colors[i],s=65 if i==8 else 38);ax.text(r[key]+.25,i,f'{r[key]:.2f}',va='center',fontsize=9)
        ax.set_title(title+'：GT框，无flip');ax.set_xlabel('AP (%)，图中无AP区间');ax.set_xlim(68,95);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(9),labels);axes[0].invert_yaxis();finish(fig,'02_body_foot_AP.png')
    curve=rows('pck_curves.csv');fig,ax=plt.subplots(figsize=(12,5.3))
    for i,name in enumerate(names):
        r=[v for v in curve if v['model_id']==name]
        ax.plot([float(v['threshold'])*100 for v in r],[float(v['pck_public23_pct']) for v in r],color=colors[i],lw=2.8 if i==8 else 1.35,label=labels[i])
    ax.axvline(5,color='#777777',ls=':',lw=1);ax.set_xlabel('容许定位误差 / 原始框对角线 (%)');ax.set_ylabel('公共23点命中比例 (%)')
    ax.set_xlim(0,10);ax.set_ylim(0,100);ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=8,ncol=2)
    finish(fig,'03_pck_threshold_curves.png')
    part_ids=['head5','shoulders','elbows','wrists','hips','knees','ankles','left_foot','right_foot']
    cn=['鼻眼耳','双肩','双肘','双腕','双髋','双膝','双踝','左足','右足']
    lookup={(r['model_id'],r['body_part_id']):r for r in f['parts']}
    matrix=np.array([[lookup[(name,p)]['pck_bboxdiag_005_pct'] for p in part_ids] for name in names])
    fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(matrix,vmin=70,vmax=100,cmap='YlGnBu',aspect='auto')
    ax.set_yticks(range(9),labels);ax.set_xticks(range(len(cn)),cn)
    for i in range(9):
        for j in range(len(cn)):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if matrix[i,j]>90 else '#172f42')
    fig.colorbar(im,ax=ax,label='PCK@0.05 (%)');finish(fig,'04_body_regions.png')
    joint_cn=['鼻','左眼','右眼','左耳','右耳','左肩','右肩','左肘','右肘','左腕','右腕','左髋','右髋','左膝','右膝','左踝','右踝','左大趾','左小趾','左足跟','右大趾','右小趾','右足跟']
    lookup={(r['model_id'],r['joint_index']):r for r in f['joints']}
    matrix=np.array([[lookup[(name,j)]['pck_bboxdiag_005_pct'] for j in range(23)] for name in names])
    fig,ax=plt.subplots(figsize=(16,5.6));im=ax.imshow(matrix,vmin=70,vmax=100,cmap='viridis',aspect='auto')
    ax.set_yticks(range(9),labels);ax.set_xticks(range(23),joint_cn,rotation=50,ha='right');fig.colorbar(im,ax=ax,label='PCK@0.05 (%)')
    finish(fig,'05_public23_joints.png')
    raw=EXP/f['raw_directory_relative']/'runs'/f['run_id'];timing=[]
    with (raw/'per_instance.csv').open(encoding='utf-8-sig',newline='') as stream:timing=list(csv.DictReader(stream))
    vals=np.array([float(r['pipeline_ms']) for r in timing]);rt={r['component']:r for r in f['runtime']}
    fig,axes=plt.subplots(1,2,figsize=(13.5,4.5),gridspec_kw={'width_ratios':[.8,1.2]})
    left=0
    for key,label,color in [('preprocess_ms','预处理及H2D','#8bb7cb'),('forward_ms','同步前向','#244c69'),('decode_ms','解码及D2H','#db814e')]:
        v=rt[key]['mean'];axes[0].barh([0],[v],left=left,label=f'{label} {v:.2f}ms',color=color);left+=v
    axes[0].set_yticks([0],['单人体pipeline']);axes[0].set_xlabel('平均耗时 (ms/人体)');axes[0].set_xlim(0,420);axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.18),fontsize=9)
    axes[1].hist(vals,bins=35,color='#577d95',edgecolor='white');axes[1].axvline(rt['pipeline_ms']['p95'],color='#d45b24',label=f"P95={rt['pipeline_ms']['p95']:.2f}ms")
    axes[1].set_xlabel('pipeline (ms/人体)');axes[1].set_ylabel('人体数');axes[1].legend();finish(fig,'06_runtime_breakdown.png')
    selected=['vitpose-plus-h-133','vitpose-plus-l-133','rtmw-l-384'];pairs=[r for r in f['paired_differences'] if r['model_b'] in selected]
    pairs=sorted(pairs,key=lambda r:(selected.index(r['model_b']),['public23','body17','foot6'].index(r['group'])))
    fig,ax=plt.subplots(figsize=(11.8,5.5));colors3={'public23':'#244c69','body17':'#60959a','foot6':'#d45b24'};cn3={'public23':'公共23','body17':'身体17','foot6':'足6'}
    for i,r in enumerate(pairs):
        v=r['delta_pck_pp'];ax.errorbar(v,i,xerr=[[v-r['ci_low_pp']],[r['ci_high_pp']-v]],fmt='o',capsize=4,color=colors3[r['group']])
    ax.set_yticks(range(len(pairs)),[r['model_b'].replace('vitpose-plus','ViTPose++')+' / '+cn3[r['group']] for r in pairs]);ax.invert_yaxis();ax.axvline(0,color='#555555',ls=':')
    ax.set_xlabel('Sapiens2 - 对照模型：PCK差异（百分点），图片级配对95%区间');ax.grid(axis='x',alpha=.2);finish(fig,'07_paired_differences.png')
    target=rows('target69_all_models.csv');lookup={(r['model_id'],int(r['target_index'])):r for r in target}
    matrix=np.array([[float(lookup[(name,j)]['pck_bboxdiag_005_pct']) if lookup[(name,j)]['pck_bboxdiag_005_pct'] else np.nan for j in range(69)] for name in names])
    fig,ax=plt.subplots(figsize=(15.8,4.8));cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#d5d9dd')
    im=ax.imshow(np.ma.masked_invalid(matrix),vmin=70,vmax=100,cmap=cmap,aspect='auto')
    ticks=list(range(0,23,4))+[22]+list(range(23,61,4))+[60]+list(range(61,69))
    ax.set_yticks(range(9),labels);ax.set_xticks(ticks,[f['target_alignment']['points'][j]['target_id'] for j in ticks],rotation=90,fontsize=10)
    ax.axvline(22.5,color='white',lw=2);ax.axvline(60.5,color='white',lw=2);ax.set_title('原69点覆盖：身体/足23；面38（仅18项候选）；GPA8。灰色=未评测',fontsize=11)
    fig.colorbar(im,ax=ax,label='PCK@0.05 (%)，面部仅候选映射');finish(fig,'08_target69_coverage.png')
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.8),sharey=True)
    for ax,key,title in [(axes[0],'pck_bboxdiag_005_pct','18个面部候选点：按人体框归一化的PCK'),(axes[1],'mean_error_px','同18个候选点：平均像素误差')]:
        vals=[r[key] for r in f['face_candidates']];ax.scatter(vals,range(9),c=colors,s=[40]*8+[70]);ax.set_title(title,fontsize=11);ax.grid(axis='x',alpha=.2)
        for i,v in enumerate(vals):ax.text(v+.04,i,f'{v:.2f}',va='center',fontsize=9)
    axes[0].set_xlim(96.8,100.6);axes[1].set_xlim(0,4.7);axes[0].set_xlabel('PCK@0.05 (%)，对细小面部误差不敏感');axes[1].set_xlabel('EPE (px)，尚未确认语义等价')
    axes[0].set_yticks(range(9),labels);axes[0].invert_yaxis();finish(fig,'09_face_candidate_metrics.png')
    fig,axes=plt.subplots(1,5,figsize=(15,4.1))
    for i,ax in enumerate(axes,1):
        with Image.open(raw/'alignment_checks'/f'face_{i:03d}.png') as image:ax.imshow(image)
        ax.axis('off');ax.set_title(f'样例{i}：已有放大图',fontsize=10)
    fig.suptitle('绿色：原面部参考；蓝色：Sapiens2候选锚点。仅供对应关系核查，未确认严格映射',fontsize=12)
    fig.subplots_adjust(top=.83);fig.savefig(OUT/'figures/10_face_alignment_examples.png',dpi=190,metadata={'Software':'正姿项目实验分析'});plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6.5))
    with Image.open(raw/'first_sample_overlay.png') as image:ax.imshow(image)
    ax.axis('off');ax.set_title('首样本叠加：绿色GT，橙色公共23点预测',fontsize=12);finish(fig,'11_first_person_overlay.png')
    print('Saved 11 report figures.',flush=True)

if __name__=='__main__':main()
