"""Audit a completed 133-point run without executing a pose model."""
from __future__ import annotations
import argparse
from collections import Counter
import contextlib
import copy
import csv
from datetime import date
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
from pycocotools.coco import COCO

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'实验程序/wholebody_bench').is_dir() and (p/'模型').is_dir())
BASE='COCO1000_WholeBody133实验报告'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):value.update(block)
    return value.hexdigest()
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,data):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def equal(a,b):np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-12)
def tree_hashes(path):return {p.relative_to(path).as_posix():sha(p) for p in sorted(path.rglob('*')) if p.is_file()}
def group_stats(error,normalized,mask,indices):
    e=error[:,indices];n=normalized[:,indices];v=mask[:,indices];count=int(v.sum())
    return {'labelled_keypoints':count,'persons':int(v.any(axis=1).sum()),
            'pck_bboxdiag_005_pct':float(np.mean(n[v]<=.05)*100) if count else None,
            'pck_bboxdiag_010_pct':float(np.mean(n[v]<=.10)*100) if count else None,
            'mean_error_px':float(e[v].mean()) if count else None,
            'normalized_mean_error':float(n[v].mean()) if count else None,
            'p95_error_px':float(np.percentile(e[v],95)) if count else None}


def audit(run,out):
    started=perf_counter();original=tree_hashes(run);save(out/'audit/original_run_hashes.json',original)
    for relative,expected in read(run/'checksums.json').items():
        path=(run/relative).resolve()
        if not path.is_relative_to(run) or sha(path)!=expected:raise ValueError('sealed run file differs: '+relative)
    for relative,expected in read(run/'code_hashes.json').items():
        if sha(run/'code'/relative)!=expected:raise ValueError('executed code differs: '+relative)
    state=read(run/'status.json');config=read(run/'config.json');summary=read(run/'summary.json')
    assert state['state']=='complete' and not state['failures'] and config['stage']=='full'
    assert config['images']==1000 and config['protocol']=='coco133-native-head-v2'
    assert len(config['model_ids'])==8 and len(set(config['model_ids']))==8
    assert not list(run.rglob('failure.json'))
    dataset=Path(config['dataset']);manifest=read(dataset/'sample_manifest.json');schema=read(dataset/'joint_schema.json')
    assert sha(dataset/'sample_manifest.json')==config['dataset_fingerprint']
    for relative,expected in read(dataset/'checksums.json').items():
        path=(dataset/relative).resolve()
        if not path.is_relative_to(dataset.resolve()) or sha(path)!=expected:raise ValueError('sealed dataset differs')
    gt=read(dataset/'annotations.json');parts=schema['parts'];joints=schema['keypoints']
    sigma=np.array([j['oks_sigma'] for j in joints],float)
    ids=config['image_ids'];assert ids==manifest['image_ids'] and len(set(ids))==1000
    images={r['id']:r for r in gt['images']};assert set(images)==set(ids)
    by_image={i:[] for i in ids};annotations={};mask_by_id={};reference_by_id={};conflicts=0
    for ann in gt['annotations']:
        box=np.array(ann['bbox'],float)
        if ann.get('iscrowd',0) or box.shape!=(4,) or not np.isfinite(box).all() or (box[2:]<=0).any() or ann.get('area',0)<=0:continue
        chunks=[];masks=[]
        for part in parts:
            points=np.array(ann[part['annotation_field']],float).reshape(part['count'],3)
            valid=points[:,2]>0
            if part['validity_field'] and not ann[part['validity_field']]:conflicts+=int(valid.sum());valid[:]=False
            chunks.append(points[:,:2]);masks.append(valid)
        mask=np.concatenate(masks)
        if not mask.any():continue
        assert ann['id'] not in annotations
        annotations[ann['id']]=ann;mask_by_id[ann['id']]=mask;reference_by_id[ann['id']]=np.concatenate(chunks)
        by_image[ann['image_id']].append(ann['id'])
    expected=[a for i in ids for a in sorted(by_image[i])]
    assert expected==config['annotation_ids'] and len(expected)==2803 and conflicts==0
    mask=np.stack([mask_by_id[a] for a in expected]);reference=np.stack([reference_by_id[a] for a in expected])
    boxes=np.array([annotations[a]['bbox'] for a in expected]);area=np.array([annotations[a]['area'] for a in expected])
    diagonal=np.sqrt(np.sum(boxes[:,2:]**2,axis=1));assert int(mask.sum())==139400
    image_positions={i:n for n,i in enumerate(ids)}
    cluster=np.array([image_positions[annotations[a]['image_id']] for a in expected])
    group_definitions=[{'id':'wholebody','label':'全身133点','indices':list(range(133))}]
    group_definitions += [{'id':p['id'],'label':p['label'],'indices':list(range(p['start'],p['end_exclusive']))} for p in parts]
    group_definitions += [{'id':'no_face65','label':'无脸65点','indices':list(range(23))+list(range(91,133))}]
    body_groups=[('head5','头部5点（鼻眼耳）',range(5)),('shoulders','双肩',[5,6]),('elbows','双肘',[7,8]),
                 ('wrists','身体双腕',[9,10]),('hips','双髋',[11,12]),('knees','双膝',[13,14]),('ankles','双踝',[15,16])]
    counts=[{'body_part_id':p['id'],'body_part':p['label'],'possible_points_per_person':len(p['indices']),
             'persons':int(mask[:,p['indices']].any(axis=1).sum()),'valid_points':int(mask[:,p['indices']].sum()),
             'share_of_valid_points_pct':float(mask[:,p['indices']].sum()/mask.sum()*100)} for p in group_definitions]
    sys.path.insert(0,str(run/'code'))
    from wholebody_bench.official_cocoeval import COCOeval
    ap_types={'wholebody':'keypoints_wholebody','body':'keypoints_body','foot':'keypoints_foot','face':'keypoints_face',
              'lefthand':'keypoints_lefthand','righthand':'keypoints_righthand'}
    models=[];bodies=[];joint_rows=[];region_rows=[];ap_rows=[];curves=[];gpu_rows=[];model_checks=[]
    cluster_denoms={g['id']:np.bincount(cluster,weights=mask[:,g['indices']].sum(axis=1),minlength=1000) for g in group_definitions}
    cluster_hits={g['id']:[] for g in group_definitions};curve_thresholds=np.linspace(0,.15,151)
    for model_index,model_id in enumerate(config['model_ids']):
        print('Auditing saved predictions:',model_id,flush=True)
        folder=run/'models'/model_id;entry=read(run/'entries'/f'{model_id}.json');result=read(folder/'result.json')
        assert result['state']=='complete' and result['annotation_ids']==expected
        assert result['dataset_fingerprint']==config['dataset_fingerprint']
        assert read(folder/'acceptance.json')['state']=='passed'
        raw=[json.loads(s) for s in (folder/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        assert [p['annotation_id'] for p in raw]==expected
        assert [p['image_id'] for p in raw]==[annotations[a]['image_id'] for a in expected]
        xy=np.array([r['keypoints_2d'] for r in raw]);responses=np.array([r['keypoint_responses'] for r in raw])
        assert xy.shape==(2803,133,2) and responses.shape==(2803,133) and np.isfinite(xy).all() and np.isfinite(responses).all()
        equal(np.array([r['bbox_xywh'] for r in raw]),boxes)
        error=np.sqrt(np.sum((xy-reference)**2,axis=-1));norm=error/diagonal[:,None]
        stat=group_stats(error,norm,mask,list(range(133)))
        oks=np.exp(-error**2/((sigma*2)**2)/(area[:,None]+np.spacing(1))/2)
        person_oks=np.sum(oks*mask,axis=1)/mask.sum(axis=1);stat['mean_person_oks']=float(person_oks.mean())
        original_summary=result['summary']
        for key in stat:equal(stat[key],original_summary[key])
        source_table=rows(folder/'per_instance.csv');assert [int(r['annotation_id']) for r in source_table]==expected
        for k in ['pck_bboxdiag_005_pct','pck_bboxdiag_010_pct','mean_error_px','normalized_mean_error']:
            values=(np.sum((norm<=.05)*mask,axis=1)/mask.sum(axis=1)*100 if k=='pck_bboxdiag_005_pct' else
                    np.sum((norm<=.10)*mask,axis=1)/mask.sum(axis=1)*100 if k=='pck_bboxdiag_010_pct' else
                    np.sum(error*mask,axis=1)/mask.sum(axis=1) if k=='mean_error_px' else
                    np.sum(norm*mask,axis=1)/mask.sum(axis=1))
            equal(np.array([float(r[k]) for r in source_table]),values)
        timing={key:np.array([r[key+'_ms'] for r in raw]) for key in ['preprocess','inference','decode','total']}
        for key,values in timing.items():
            assert np.isfinite(values).all() and (values>=0).all()
            prefix='pose_pipeline' if key=='total' else key
            for label,value in [('mean',values.mean()),('median',np.median(values)),('p95',np.percentile(values,95)),('p99',np.percentile(values,99))]:
                equal(value,original_summary[label+'_'+prefix+'_ms'])
        equal(timing['total'],timing['preprocess']+timing['inference']+timing['decode'])
        with np.load(folder/'predictions.npz',allow_pickle=False) as z:
            equal(z['annotation_ids'],expected);equal(z['keypoints'],xy);equal(z['responses'],responses)
            equal(z['errors_px'],error);equal(z['normalized_errors'],norm);assert np.array_equal(z['valid_masks'],mask)
            for key,values in timing.items():equal(z[key+'_ms'],values)
        for group in group_definitions:
            body_stat=group_stats(error,norm,mask,group['indices'])
            bodies.append({'model_id':model_id,'code':f'M{model_index+1:02d}','body_part_id':group['id'],'body_part':group['label'],**body_stat})
            hits=np.sum((norm[:,group['indices']]<=.05)*mask[:,group['indices']],axis=1)
            cluster_hits[group['id']].append(np.bincount(cluster,weights=hits,minlength=1000))
            if group['id'] in ['wholebody','no_face65']:
                sorted_errors=np.sort(norm[:,group['indices']][mask[:,group['indices']]])
                for threshold in curve_thresholds:
                    curves.append({'model_id':model_id,'subset':group['id'],'threshold':float(threshold),
                                   'pck_pct':float(np.searchsorted(sorted_errors,threshold,side='right')/len(sorted_errors)*100)})
        source_bodies={r['body_part_id']:r for r in rows(folder/'per_body_part.csv')}
        for record in [r for r in bodies if r['model_id']==model_id and r['body_part_id']!='wholebody']:
            for k,v in record.items():
                if k in source_bodies[record['body_part_id']] and isinstance(v,(int,float)):equal(v,float(source_bodies[record['body_part_id']][k]))
        for g,label,indices in body_groups:
            region_rows.append({'model_id':model_id,'code':f'M{model_index+1:02d}','region_id':g,'region':label,
                                **group_stats(error,norm,mask,list(indices))})
        source_joints=rows(folder/'per_joint.csv')
        for index,joint in enumerate(joints):
            record={'model_id':model_id,'code':f'M{model_index+1:02d}','joint_index':index,'joint_name':joint['name'],
                    'body_part_id':joint['part'],'oks_sigma':float(sigma[index]),**group_stats(error,norm,mask,[index])}
            for key in ['labelled_keypoints','pck_bboxdiag_005_pct','pck_bboxdiag_010_pct','mean_error_px','normalized_mean_error','p95_error_px']:
                equal(record[key],float(source_joints[index][key]))
            joint_rows.append(record)
        ap_prediction=[]
        for i,ann_id in enumerate(expected):
            score=np.maximum(responses[i],0);triples=np.column_stack([xy[i],score])
            p={'image_id':annotations[ann_id]['image_id'],'category_id':1,'wholebody_score':float(score.mean())}
            for part in parts:
                a,b=part['start'],part['end_exclusive'];p[part['annotation_field']]=triples[a:b].ravel().tolist()
                p['score' if part['id']=='body' else part['id']+'_score']=float(score[a:b].mean())
            ap_prediction.append(p)
        assert read(folder/'predictions.wholebody.json')==ap_prediction
        stream=io.StringIO();source_ap={r['body_part_id']:r for r in rows(folder/'official_ap.csv')}
        with contextlib.redirect_stdout(stream):
            coco=COCO();coco.dataset={'info':{},'images':copy.deepcopy(gt['images']),
                                      'annotations':copy.deepcopy(gt['annotations']),'categories':copy.deepcopy(gt['categories'])};coco.createIndex()
            detected=coco.loadRes(copy.deepcopy(ap_prediction))
            for group_id,iou_type in ap_types.items():
                part=next((p for p in parts if p['id']==group_id),None)
                selected=sigma if part is None else sigma[part['start']:part['end_exclusive']]
                evaluator=COCOeval(coco,detected,iou_type,sigmas=selected,use_area=True)
                evaluator.params.imgIds=ids;evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
                labels=['AP','AP50','AP75','AP_medium','AP_large','AR','AR50','AR75','AR_medium','AR_large']
                row={'model_id':model_id,'code':f'M{model_index+1:02d}','body_part_id':group_id}
                for key,value in zip(labels,evaluator.stats):
                    row[key+'_pct']=float(value*100) if value>=0 else None
                    if value>=0:equal(row[key+'_pct'],float(source_ap[group_id][key+'_pct']))
                ap_rows.append(row)
        (out/'audit'/f'{model_id}_ap_recheck.txt').write_text(stream.getvalue(),encoding='utf-8')
        trace=read(folder/'profile/trace.json');providers=Counter();heavy_gpu=0;heavy_cpu=[]
        heavy={'Conv','FusedConv','NhwcConv','ConvTranspose','MatMul','FusedMatMul','Gemm','Attention','MultiHeadAttention'}
        for event in trace:
            args=event.get('args',{});provider=args.get('provider')
            if provider:providers[provider]+=1
            if args.get('op_name') in heavy:
                if provider=='CUDAExecutionProvider':heavy_gpu+=1
                elif provider=='CPUExecutionProvider':heavy_cpu.append(event.get('name'))
        acceptance=read(folder/'profile/acceptance.json')
        assert heavy_gpu>0 and not heavy_cpu and acceptance['state']=='passed'
        assert dict(providers)==acceptance['node_execution_counts'] and heavy_gpu==acceptance['cuda_heavy_events']
        gpu_rows.append({'model_id':model_id,'code':f'M{model_index+1:02d}','cuda_heavy_events':heavy_gpu,'cpu_heavy_events':0,
                         'cuda_events':providers['CUDAExecutionProvider'],'cpu_control_events':providers['CPUExecutionProvider'],'state':'passed'})
        lock=read(ROOT/'模型'/model_id/'asset_lock.json');assert lock['graph_sha256']==entry['graph_sha256']
        weight_bytes=0
        for f in lock['prepared_files']:
            path=(ROOT/'模型'/model_id/f['path']).resolve();assert path.is_relative_to((ROOT/'模型'/model_id).resolve())
            assert path.stat().st_size==f['bytes'] and sha(path)==f['sha256']
            if Path(f['path']).suffix not in {'.json','.md','.txt'}:weight_bytes+=f['bytes']
        static=lock['static'];equal(entry['floating_initializer_M'],static['floating_initializer_elements']/1e6)
        interface=read(folder/'interface.json');assert interface['input_shape']==[1,3,entry['input_size_wh'][1],entry['input_size_wh'][0]]
        assert interface['decoded_shape']==[133,2] and all(s[1]==133 for s in interface['output_shapes'])
        model={**original_summary,'code':f'M{model_index+1:02d}','params_M':entry['floating_initializer_M'],
               'weight_MiB':weight_bytes/1024**2,'weight_bytes':weight_bytes,'output_shapes':interface['output_shapes'],
               'decoder':entry['decoder'],'graph_sha256':entry['graph_sha256'],'cuda_heavy_events':heavy_gpu,
               'external_files':len(static['external_tensors']),'graph_file':entry['model_file']}
        models.append(model);model_checks.append({'model_id':model_id,'predictions':len(raw),'all_numeric_checks':'passed',
            'ap_groups_recomputed':6,'weight_files_verified':len(lock['prepared_files']),'gpu_verified':True})
    print('Bootstrapping paired image clusters...',flush=True)
    seed=20261109;repeats=2000;rng=np.random.default_rng(seed)
    weights=rng.multinomial(1000,np.ones(1000)/1000,size=repeats)
    bootstrap={};pairs=[]
    for group_id in ['wholebody','body','no_face65']:
        denominator=weights@cluster_denoms[group_id]
        values=(weights@np.stack(cluster_hits[group_id]).T)/denominator[:,None]*100
        bootstrap[group_id]=values
        for m,model in enumerate(models):
            low,high=np.percentile(values[:,m],[2.5,97.5]);model[group_id+'_pck05_ci_low']=float(low);model[group_id+'_pck05_ci_high']=float(high)
        for a in range(8):
            for b in range(a):
                delta=values[:,a]-values[:,b];low,high=np.percentile(delta,[2.5,97.5])
                ra=next(r for r in bodies if r['model_id']==models[a]['model_id'] and r['body_part_id']==group_id)
                rb=next(r for r in bodies if r['model_id']==models[b]['model_id'] and r['body_part_id']==group_id)
                pairs.append({'a':models[a]['model_id'],'b':models[b]['model_id'],'code_a':models[a]['code'],'code_b':models[b]['code'],
                    'subset':group_id,'delta_pck05_pp':ra['pck_bboxdiag_005_pct']-rb['pck_bboxdiag_005_pct'],
                    'ci_low_pp':float(low),'ci_high_pp':float(high),'delta_wholebody_ap_pp':models[a]['wholebody_AP_pct']-models[b]['wholebody_AP_pct'],
                    'pipeline_ratio_a_over_b':models[a]['mean_pose_pipeline_ms']/models[b]['mean_pose_pipeline_ms'],
                    'parameter_ratio_a_over_b':models[a]['params_M']/models[b]['params_M']})
    np.savez_compressed(out/'audit/bootstrap_arrays.npz',image_ids=np.array(ids),
            **{k+'_hits':np.stack(v) for k,v in cluster_hits.items()},**{k+'_denominator':v for k,v in cluster_denoms.items()},
            **{k+'_replicate_pck05':v for k,v in bootstrap.items()})
    for metric in ['pck_bboxdiag_005_pct','wholebody_AP_pct']:
        for model in models:model['pareto_'+metric]=not any(other['mean_pose_pipeline_ms']<=model['mean_pose_pipeline_ms'] and other[metric]>=model[metric]
              and (other['mean_pose_pipeline_ms']<model['mean_pose_pipeline_ms'] or other[metric]>model[metric]) for other in models)
    outputs={'models_accuracy_speed.csv':models,'body_parts_all_metrics.csv':bodies,'joints_all_metrics.csv':joint_rows,
             'body17_regions.csv':region_rows,'official_ap.csv':ap_rows,'paired_comparisons.csv':pairs,
             'pck_curves.csv':curves,'reference_counts.csv':counts,'gpu_evidence.csv':gpu_rows}
    for name,data in outputs.items():
        if name=='models_accuracy_speed.csv':data=[{k:v for k,v in m.items() if not isinstance(v,(list,dict))} for m in data]
        write_csv(out/'tables'/name,data)
    startup=next((read(p) for p in (ROOT/'启动记录').glob('*full*/startup.json') if read(p).get('state')=='complete'),None)
    facts={'date':date.today().isoformat(),'run_id':run.name,'analysis_id':out.name,'protocol':config['protocol'],
           'data_complete':True,'numeric_audit_passed':True,'gpu_verified':True,'model_inference_rerun':False,
           'images':1000,'persons':2803,'valid_points':139400,'all_annotations':len(gt['annotations']),
           'dataset_seed':manifest.get('seed',20261109),'candidate_images':2076,'dataset_fingerprint':sha(dataset/'sample_manifest.json'),
           'original_run_files':len(original),'original_summary_sha256':sha(run/'summary.json'),
           'controller_elapsed_seconds':state['elapsed_seconds'],'startup_elapsed_seconds':startup['elapsed_seconds'] if startup else None,
           'worker_wall_seconds_sum':sum(m['worker_wall_seconds'] for m in models),'environment':read(run/'environment.json'),
           'models':models,'body_parts':bodies,'body17_regions':region_rows,'joints':joint_rows,'official_ap':ap_rows,
           'reference_counts':counts,'gpu_evidence':gpu_rows,'comparisons':pairs,'joint_schema':joints,
           'bootstrap':{'unit':'image cluster with all its persons and GT-valid points','repetitions':repeats,'seed':seed,
                        'method':'multinomial image counts; paired resamples across models; percentile 95% intervals',
                        'scope':['wholebody PCK05','body17 PCK05','no_face65 PCK05'],'ap_or_speed_ci':False,'multiple_comparison_adjustment':False}}
    save(out/'audit/checked_results.json',facts);save(out/'audit/numeric_checks.json',model_checks)
    save(out/'audit/bootstrap_settings.json',facts['bootstrap'])
    assert original==tree_hashes(run)
    save(out/'audit/original_unchanged.json',{'state':'passed','files':len(original),'original_files_changed':0,'model_inference_rerun':False})
    save(out/'audit/audit_status.json',{'state':'complete','elapsed_seconds':perf_counter()-started})
    return facts


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='20261109_full_cuda_001');parser.add_argument('--out',required=True)
    args=parser.parse_args();run=(ROOT/'实验'/args.run).resolve();out=Path(args.out).resolve()
    assert run.is_relative_to(ROOT/'实验') and out.is_relative_to(ROOT/'实验报告')
    out.mkdir(parents=True,exist_ok=False)
    for name in ['audit','tables','figures','code']:(out/name).mkdir()
    shutil.copyfile(__file__,out/'code'/Path(__file__).name)
    try:audit(run,out)
    except Exception as exc:
        save(out/'audit/audit_status.json',{'state':'failed','error_type':type(exc).__name__,'message':str(exc)})
        raise
    print('Audited report facts:',out,flush=True)


if __name__=='__main__':main()
