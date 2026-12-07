"""Audit archived coordinates and timings without executing the pose network."""
from __future__ import annotations
import contextlib,csv,hashlib,io,json,math,os,re,sys,tarfile
from pathlib import Path,PurePosixPath
import numpy as np

OUT=Path(__file__).resolve().parents[1]
EXP=OUT.parents[1]
PROJECT=EXP.parent
sys.path.insert(0,str(EXP/'code'))
os.environ['MPLCONFIGDIR']=str(EXP/'.cache/matplotlib')
from sapiens2_bench.ap_metrics import evaluate

RUN_ID='2026-11-12_full_001'
DATE='2026-11-12'
PARTS={'public23':list(range(23)),'body17':list(range(17)),'foot6':list(range(17,23)),
       'head5':list(range(5)),'shoulders':[5,6],'elbows':[7,8],'wrists':[9,10],'hips':[11,12],
       'knees':[13,14],'ankles':[15,16],'left_foot':[17,18,19],'right_foot':[20,21,22]}
PART_NAMES=['公共23点','身体17点','足6点','头部鼻眼耳','双肩','双肘','双腕','双髋','双膝','双踝','左足','右足']
JOINT_CN=['鼻','左眼','右眼','左耳','右耳','左肩','右肩','左肘','右肘','左腕','右腕','左髋','右髋','左膝','右膝','左踝','右踝','左大趾','左小趾','左足跟','右大趾','右小趾','右足跟']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def table(path,rows):
    rows=list(rows)
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def csv_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def check_close(actual,expected,label,tol=2e-7):
    if expected is None:assert actual is None,label;return
    assert np.isclose(actual,float(expected),rtol=tol,atol=tol),(label,actual,expected)

def extract_archive():
    archive=EXP/'sapiens2-results.tar.gz';launch=EXP/'launch.log'
    identity={'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'launch_sha256':sha(launch)}
    dest=EXP/'实验/2026-11-12_云端回收001'
    with tarfile.open(archive) as stream:
        members=stream.getmembers()
        for m in members:
            rel=PurePosixPath(m.name)
            assert not rel.is_absolute() and rel.parts[0]=='runs' and '..' not in rel.parts,m.name
            assert m.isfile() or m.isdir(),m.name
            target=dest.joinpath(*rel.parts).resolve();assert target.is_relative_to(dest.resolve())
        for m in members:
            target=dest.joinpath(*PurePosixPath(m.name).parts)
            if m.isdir():target.mkdir(parents=True,exist_ok=True);continue
            raw=stream.extractfile(m).read()
            if target.exists():assert target.read_bytes()==raw,'Existing archive extraction differs'
            else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    identities={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()}
    failures=[];seal_counts={}
    for folder in sorted((dest/'runs').iterdir()):
        if not folder.is_dir():continue
        seal=read(folder/'checksums.json');seal_counts[folder.name]=len(seal)
        for name,expected in seal.items():
            path=(folder/name).resolve();assert path.is_relative_to(folder.resolve())
            if not path.is_file() or sha(path)!=expected:failures.append(folder.name+'/'+name)
    assert not failures,failures
    save(OUT/'audit/original_files_before.json',identities)
    save(OUT/'audit/received_archive.json',{**identity,'files':len(identities),'seal_counts':seal_counts,'seal_failures':failures})
    return dest,identity,identities

def prepare_reference(cohort):
    manifest=read(cohort/'manifest.json');gt=read(cohort/'annotations.json')
    for name,digest in manifest['file_sha256'].items():assert sha(cohort/name)==digest,name
    anns={int(a['id']):a for a in gt['annotations']}
    by_image={int(i):[] for i in manifest['image_ids']}
    for i in manifest['annotation_ids']:by_image[anns[i]['image_id']].append(i)
    ids=np.array([i for im in manifest['image_ids'] for i in sorted(by_image[im])])
    selected=[anns[int(i)] for i in ids];n=len(ids)
    ref=np.zeros((n,23,2),np.float64);mask=np.zeros((n,23),bool)
    ref69=np.full((n,69,2),np.nan);mask69=np.zeros((n,69),bool)
    point_schema=read(cohort/'target69.json')['points']
    for i,a in enumerate(selected):
        points=np.concatenate([np.asarray(a['keypoints']).reshape(17,3),np.asarray(a['foot_kpts']).reshape(6,3)])
        ref[i]=points[:,:2];mask[i]=points[:,2]>0;mask[i,17:] &= bool(a['foot_valid'])
        face=np.asarray(a['face_kpts']).reshape(68,3);whole=np.concatenate([points,face])
        valid=np.r_[mask[i],(face[:,2]>0)&bool(a['face_valid'])]
        for p in point_schema:
            src=p.get('source_index_wholebody133')
            if src is not None:
                j=p['target_index'];ref69[i,j]=whole[src,:2];mask69[i,j]=valid[src]
    diag=np.array([math.hypot(a['bbox'][2],a['bbox'][3]) for a in selected])
    image_ids=np.array([a['image_id'] for a in selected])
    assert (n,int(mask.sum()),int(mask[:,:17].sum()),int(mask[:,17:].sum()),int(mask69.sum()))==(2803,37425,31240,6185,72748)
    assert len(set(image_ids))==1000
    return manifest,gt,selected,ids,image_ids,ref,mask,ref69,mask69,diag

def stats(dist,norm,mask):
    d=dist[mask];r=norm[mask]
    return {'labelled_keypoints':len(d),'pck_bboxdiag_005_pct':float((r<=.05).mean()*100),
      'pck_bboxdiag_010_pct':float((r<=.10).mean()*100),'mean_error_px':float(d.mean()),
      'normalized_mean_error':float(r.mean()),'p95_error_px':float(np.percentile(d,95))}

def main():
    for folder in ['audit','tables','figures']: (OUT/folder).mkdir(parents=True,exist_ok=True)
    dest,identity,before=extract_archive();full=dest/'runs'/RUN_ID
    stages=[]
    for folder in sorted((dest/'runs').iterdir()):
        if not folder.is_dir():continue
        if (folder/'series.json').exists():
            s=read(folder/'series.json');stages.append({'run_id':folder.name,'kind':'series','state':s['state'],
                'wall_seconds':s['wall_seconds'],'error_type':s.get('error_type'),'message':s.get('message')})
        else:
            s=read(folder/'summary.json');r=read(folder/'run.json');g=read(folder/'gpu_evidence.json')
            assert s['state']=='complete' and g['state']=='passed' and g['cuda_kernel_count']>0
            assert g['model_tensor_devices']==['cuda:0'] and g['heatmap_shape']==[1,308,256,192]
            assert all(v['device_time_us']>0 for v in g['cuda_heavy_ops'])
            sources=read(folder/'source_hashes.json')
            for name,digest in sources.items():assert sha(folder/'code'/name)==digest
            for name,digest in sources.items():
                if name.startswith('code/') or name.startswith('schema/'):
                    assert sha(EXP/name)==digest,('source differs',name)
            ex=read(folder/'execution.json');assert ex['source_is_archived_snapshot']
            assert ex['worker_sha256']==sha(folder/'code/code/sapiens2_bench/worker.py')
            stages.append({'run_id':folder.name,'kind':'worker','state':s['state'],'images':s['images'],'persons':s['persons'],
                'wall_seconds':s['wall_seconds'],'cuda_kernel_count':g['cuda_kernel_count'],'cuda_heavy_ops':len(g['cuda_heavy_ops']),
                'source_snapshot_matches_delivery':True})
    record=read(full/'run.json');summary=read(full/'summary.json');assert record['resumed_persons']==0
    series=read(dest/'runs/2026-11-12_series_003/series.json');assert series['state']=='complete' and len(series['stages'])==3
    manifest,gt,selected,ids,image_ids,ref,mask,ref69,mask69,diag=prepare_reference(EXP/'data/cohort')
    schema=record['public_mapping'];align=read(full/'target69_alignment.json');target_schema=read(full/'target69.json')
    assert align==read(EXP/'schema/target69_alignment.json')
    assert record['model_lock']==read(EXP/'schema/model_download.json')
    for name,digest in record['model_lock']['files'].items():assert digest['sha256']
    with np.load(full/'predictions308.npz',allow_pickle=False) as arrays:
        assert np.array_equal(arrays['annotation_ids'],ids) and np.array_equal(arrays['image_ids'],image_ids)
        native=arrays['keypoints'].copy();native_scores=arrays['responses'].copy()
    assert native.shape==(2803,308,2) and native_scores.shape==(2803,308)
    assert np.isfinite(native).all() and np.isfinite(native_scores).all()
    journal=[json.loads(s) for s in (full/'predictions308.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(journal)==2803 and len({r['annotation_id'] for r in journal})==2803
    timings=[]
    for i,row in enumerate(journal):
        assert row['annotation_id']==int(ids[i]) and row['image_id']==int(image_ids[i])
        assert np.array_equal(np.asarray(row['keypoints_2d'],np.float32),native[i])
        assert np.array_equal(np.asarray(row['responses'],np.float32),native_scores[i])
        assert row['prediction_source']==RUN_ID
        timing=row['timing'];assert np.isclose(sum(timing[k] for k in ['preprocess_ms','forward_ms','decode_ms']),timing['pipeline_ms'])
        assert all(np.isfinite(v) and v>=0 for v in timing.values());timings.append(timing)
    with np.load(full/'predictions69.npz',allow_pickle=False) as arrays:
        assert np.array_equal(arrays['annotation_ids'],ids)
        projected=arrays['keypoints'].copy();projected_scores=arrays['responses'].copy();available=arrays['mapping_available'].copy()
    j69=[json.loads(s) for s in (full/'predictions69.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(j69)==2803
    for i,row in enumerate(j69):
        assert row['annotation_id']==int(ids[i]) and row['image_id']==int(image_ids[i])
        journal_xy=np.asarray([p if p is not None else [np.nan,np.nan] for p in row['keypoints_2d']],dtype=float)
        assert np.allclose(journal_xy,projected[i],equal_nan=True)
        assert np.allclose(np.asarray(row['responses'],dtype=float),projected_scores[i],equal_nan=True)
        assert np.array_equal(row['mapping_available'],available[i])
    for point in align['points']:
        j=point['target_index'];idx=point['model_index']
        if idx is None:
            assert not available[:,j].any() and np.isnan(projected[:,j]).all() and np.isnan(projected_scores[:,j]).all()
        else:
            assert available[:,j].all() and np.array_equal(projected[:,j],native[:,idx])
            assert np.array_equal(projected_scores[:,j],native_scores[:,idx])
    all_models=[];baseline_index=read(EXP/'data/cohort/baselines/index.json')
    old_facts=read(PROJECT/'133点模型测试/实验报告/20261109_full_cuda_001_分析001/audit/checked_results.json')
    old_specs={r['model_id']:r for r in old_facts['models']}
    save(OUT/'audit/historical_runtime.json',{'source_run':'20261109_full_cuda_001',
         'device':'RTX 5060 Laptop GPU','backend':'ONNX Runtime','precision':'FP32',
         'models':[{'model_id':r['model_id'],'mean_inference_ms':r['mean_inference_ms'],
                    'mean_pose_pipeline_ms':r['mean_pose_pipeline_ms'],'p95_pose_pipeline_ms':r['p95_pose_pipeline_ms']}
                   for r in old_facts['models']]})
    order=['dwpose-m-256','dwpose-l-384','rtmw-l-256','rtmw-l-384','vitpose-plus-s-133','vitpose-plus-b-133','vitpose-plus-l-133','vitpose-plus-h-133']
    index={m['model_id']:m for m in baseline_index['models']}
    for name in order:
        meta=index[name]
        with np.load(EXP/'data/cohort/baselines'/meta['file'],allow_pickle=False) as arrays:
            lookup={int(v):i for i,v in enumerate(arrays['annotation_ids'])};reorder=[lookup[int(v)] for v in ids]
            assert len(lookup)==2803
            xy=arrays['keypoints'][reorder].copy();scores=arrays['responses'][reorder].copy();p69=arrays['target69'][reorder].copy()
        source=PROJECT/'133点模型测试/实验/20261109_full_cuda_001/models'/name/'predictions.npz'
        assert sha(source)==meta['source_prediction_sha256']
        with np.load(source,allow_pickle=False) as arrays:
            lookup2={int(v):i for i,v in enumerate(arrays['annotation_ids'])};order2=[lookup2[int(v)] for v in ids]
            assert np.array_equal(xy,arrays['keypoints'][order2,:23])
        all_models.append({'model_id':name,'xy':xy,'scores':scores,'p69':p69,'spec':old_specs[name]})
    all_models.append({'model_id':'sapiens2-5b','xy':native[:,schema['model_indices']],'scores':native_scores[:,schema['model_indices']],
       'p69':projected,'spec':{'params_M':summary['model_details']['parameter_elements']/1e6,'input_height':1024,'input_width':768}})
    saved_parts={(r['model_id'],r['body_part_id']):r for r in csv_read(full/'parts_comparison.csv')}
    saved_joints={(r['model_id'],int(r['joint_index'])):r for r in csv_read(full/'joints_comparison.csv')}
    saved_compare={r['model_id']:r for r in csv_read(full/'accuracy_comparison.csv')}
    saved_target={(r['model_id'],int(r['target_index'])):r for r in csv_read(full/'target69_comparison.csv')}
    saved_groups={(r['model_id'],r['mapping_group']):r for r in csv_read(full/'target69_group_comparison.csv')}
    model_rows=[];part_rows=[];joint_rows=[];target_rows=[];face_rows=[];ap_rows=[];curve_rows=[];distances={};bootstrap_hits=[]
    unique_images=list(manifest['image_ids']);image_lookup={v:i for i,v in enumerate(unique_images)};image_index=np.array([image_lookup[int(v)] for v in image_ids])
    denom=np.stack([np.bincount(image_index,weights=mask[:,PARTS[p]].sum(axis=1),minlength=1000) for p in ['public23','body17','foot6']])
    for k,model in enumerate(all_models):
        name=model['model_id'];xy=model['xy'].astype(np.float64);scores=model['scores'].astype(np.float64)
        assert xy.shape==(2803,23,2) and np.isfinite(xy).all() and np.isfinite(scores).all()
        d=np.linalg.norm(xy-ref,axis=2);ratio=d/diag[:,None];distances[name]=(d,ratio)
        model['d']=d;model['ratio']=ratio
        for part,cn in zip(PARTS,PART_NAMES):
            indices=PARTS[part];row={'model_id':name,'code':f'M{k+1:02d}','body_part_id':part,'body_part':cn,
                 'persons':int(mask[:,indices].any(axis=1).sum()),**stats(d[:,indices],ratio[:,indices],mask[:,indices])}
            saved=saved_parts[(name,part)]
            for key,value in stats(d[:,indices],ratio[:,indices],mask[:,indices]).items():check_close(value,saved[key],name+'/'+part+'/'+key)
            part_rows.append(row)
        for j in range(23):
            row={'model_id':name,'joint_index':j,'joint_name':schema['names'][j],'joint_cn':JOINT_CN[j],**stats(d[:,j],ratio[:,j],mask[:,j])}
            for key,value in stats(d[:,j],ratio[:,j],mask[:,j]).items():check_close(value,saved_joints[(name,j)][key],name+'/joint/'+str(j)+'/'+key)
            joint_rows.append(row)
        p69=model['p69'];d69=np.linalg.norm(p69.astype(float)-ref69,axis=2);r69=d69/diag[:,None]
        for point in align['points']:
            j=point['target_index'];valid=mask69[:,j]&np.isfinite(p69[:,j]).all(axis=1)
            row={'model_id':name,'target_index':j,'target_id':point['target_id'],'mapping_status':point['mapping_status'],
                 'valid_reference_points':int(mask69[:,j].sum()),'evaluated_points':int(valid.sum()),
                 'pck_bboxdiag_005_pct':float((r69[valid,j]<=.05).mean()*100) if valid.any() else None,
                 'mean_error_px':float(d69[valid,j].mean()) if valid.any() else None,
                 'normalized_mean_error':float(r69[valid,j].mean()) if valid.any() else None}
            for key in ['evaluated_points','pck_bboxdiag_005_pct','mean_error_px','normalized_mean_error']:
                check_close(row[key],None if saved_target[(name,j)][key]=='' else saved_target[(name,j)][key],name+'/target/'+str(j)+'/'+key)
            target_rows.append(row)
        face_indices=[p['target_index'] for p in align['points'] if p['mapping_status']=='candidate']
        fm=mask69[:,face_indices]&np.isfinite(p69[:,face_indices]).all(axis=2)
        fs=stats(d69[:,face_indices],r69[:,face_indices],fm)
        face={'model_id':name,'points_defined':18,'evaluated_points':int(fm.sum()),**{k:fs[k] for k in ['pck_bboxdiag_005_pct','mean_error_px','normalized_mean_error']}}
        for key in ['evaluated_points','pck_bboxdiag_005_pct','mean_error_px','normalized_mean_error']:check_close(face[key],saved_groups[(name,'candidate')][key],name+'/face/'+key)
        face_rows.append(face)
        public=next(r for r in part_rows if r['model_id']==name and r['body_part_id']=='public23')
        body=next(r for r in part_rows if r['model_id']==name and r['body_part_id']=='body17')
        foot=next(r for r in part_rows if r['model_id']==name and r['body_part_id']=='foot6')
        predictions=[]
        for i,a in enumerate(selected):
            response=np.maximum(scores[i],0);points=np.column_stack([xy[i],response])
            predictions.append({'image_id':a['image_id'],'category_id':1,'keypoints':points[:17].reshape(-1).tolist(),
             'foot_kpts':points[17:].reshape(-1).tolist(),'score':float(response[:17].mean()),'foot_score':float(response[17:].mean())})
        print('Recomputing body/foot AP: '+name,flush=True)
        aps,txt=evaluate(gt,predictions,schema['oks_sigmas'])
        (OUT/'audit'/('ap_'+name+'.txt')).write_text(txt,encoding='utf-8')
        ap_rows.extend({'model_id':name,**r} for r in aps)
        row={'model_id':name,'code':f'M{k+1:02d}','pck_public23_pct':public['pck_bboxdiag_005_pct'],
            'pck_body17_pct':body['pck_bboxdiag_005_pct'],'pck_foot6_pct':foot['pck_bboxdiag_005_pct'],
            'mean_error_public23_px':public['mean_error_px'],'normalized_mean_error':public['normalized_mean_error'],
            'pck_public23_010_pct':public['pck_bboxdiag_010_pct'],'body17_AP_pct':aps[0]['AP_pct'],'foot6_AP_pct':aps[1]['AP_pct'],
            'params_M':model['spec']['params_M'],'input_height':model['spec']['input_height'],'input_width':model['spec']['input_width']}
        for key in saved_compare[name]:
            if key!='model_id':check_close(row[key],saved_compare[name][key],name+'/comparison/'+key)
        model_rows.append(row)
        hit_groups=[]
        for group in ['public23','body17','foot6']:
            ix=PARTS[group]
            hit_groups.append(np.bincount(image_index,weights=((ratio[:,ix]<=.05)&mask[:,ix]).sum(axis=1),minlength=1000))
        bootstrap_hits.append(hit_groups)
        for threshold in np.linspace(0,.10,101):
            curve_rows.append({'model_id':name,'threshold':float(threshold),'pck_public23_pct':float((ratio[mask]<=threshold).mean()*100)})
    print('Coordinates, tables and AP verified. Computing image-level paired intervals.',flush=True)
    rng=np.random.default_rng(20261112);indices=rng.integers(0,1000,(2000,1000))
    hits=np.asarray(bootstrap_hits);boot=np.stack([hits[:,:,sample].sum(axis=2)/denom[:,sample].sum(axis=1)[None,:]*100 for sample in indices])
    ci_rows=[];pair_rows=[];teacher=len(model_rows)-1
    for i,row in enumerate(model_rows):
        for j,group in enumerate(['public23','body17','foot6']):
            low,high=np.percentile(boot[:,i,j],[2.5,97.5]);ci_rows.append({'model_id':row['model_id'],'group':group,'ci_low_pct':float(low),'ci_high_pct':float(high)})
        row['pck_ci_low_pct'],row['pck_ci_high_pct']=map(float,np.percentile(boot[:,i,0],[2.5,97.5]))
    for i,model in enumerate(model_rows[:-1]):
        for j,(group,key) in enumerate([('public23','pck_public23_pct'),('body17','pck_body17_pct'),('foot6','pck_foot6_pct')]):
            low,high=np.percentile(boot[:,teacher,j]-boot[:,i,j],[2.5,97.5])
            pair_rows.append({'model_a':'sapiens2-5b','model_b':model['model_id'],'group':group,
              'delta_pck_pp':model_rows[-1][key]-model[key],'ci_low_pp':float(low),'ci_high_pp':float(high)})
    timing_rows=[]
    for key in ['preprocess_ms','forward_ms','decode_ms','pipeline_ms','cuda_forward_ms']:
        a=np.array([r[key] for r in timings]);row={'component':key,'mean':float(a.mean()),'median':float(np.median(a)),
           'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'sum_seconds':float(a.sum()/1000)}
        for stat in ['mean','median','p95','p99']:check_close(row[stat],summary['runtime'][key][stat],'timing/'+key+'/'+stat)
        timing_rows.append(row)
    check_close(1000/summary['runtime']['pipeline_ms']['mean'],summary['runtime']['persons_per_second'],'throughput')
    saved_instances={int(r['annotation_id']):r for r in csv_read(full/'per_instance.csv')}
    td,tr=distances['sapiens2-5b']
    for i,row in enumerate(journal):
        saved=saved_instances[int(ids[i])]
        for key,value in row['timing'].items():check_close(value,saved[key],'instance/timing/'+key)
        for key,value in stats(td[i],tr[i],mask[i]).items():
            if key in saved:check_close(value,saved[key],'instance/metric/'+key)
    # The saved CPU/GPU output is retained; no real model is loaded here.
    with np.load(full/'first_sample_heatmaps.npz',allow_pickle=False) as first:
        heat_info={k:{'shape':list(first[k].shape),'dtype':str(first[k].dtype),'finite':bool(np.isfinite(first[k]).all())} for k in first.files}
    table(OUT/'tables/models_accuracy.csv',model_rows);table(OUT/'tables/parts_all_metrics.csv',part_rows)
    table(OUT/'tables/joints_all_metrics.csv',joint_rows);table(OUT/'tables/target69_all_models.csv',target_rows)
    table(OUT/'tables/face18_candidates.csv',face_rows);table(OUT/'tables/official_AP.csv',ap_rows)
    table(OUT/'tables/pck_curves.csv',curve_rows);table(OUT/'tables/image_bootstrap_intervals.csv',ci_rows)
    table(OUT/'tables/paired_differences.csv',pair_rows);table(OUT/'tables/runtime.csv',timing_rows)
    save(OUT/'audit/first_heatmap_check.json',heat_info)
    after={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()}
    assert before==after and identity['archive_sha256']==sha(EXP/'sapiens2-results.tar.gz') and identity['launch_sha256']==sha(EXP/'launch.log')
    save(OUT/'audit/original_files_after.json',after)
    facts={'date':DATE,'run_id':RUN_ID,'analysis_id':OUT.name,'protocol':record['protocol'],'images':1000,'persons':2803,
      'valid_public23_points':37425,'valid_body17_points':31240,'valid_foot6_points':6185,'valid_target69_reference_points':72748,
      'valid_face18_candidate_points':16734,'all_annotations':len(gt['annotations']),'dataset_seed':manifest['seed'],
      'dataset_manifest_sha256':sha(EXP/'data/cohort/manifest.json'),'raw_directory_relative':dest.relative_to(EXP).as_posix(),
      'original_files':len(before),'original_files_unchanged':True,'source_archive':identity,'model_inference_rerun':False,
      'numeric_audit_passed':True,'gpu_verified':True,'cloud_weight_file_returned':False,'stages':stages,
      'series_wall_seconds':series['wall_seconds'],'summary':summary,'environment':record['environment'],'model_lock':record['model_lock'],
      'models':model_rows,'parts':part_rows,'joints':joint_rows,'face_candidates':face_rows,'official_ap':ap_rows,
      'confidence_intervals':ci_rows,'paired_differences':pair_rows,'runtime':timing_rows,
      'gpu_evidence':{'cuda_kernel_count':read(full/'gpu_evidence.json')['cuda_kernel_count'],
                      'cuda_heavy_ops':len(read(full/'gpu_evidence.json')['cuda_heavy_ops'])},
      'target_alignment':align,'target_points':target_schema['points'],'bootstrap':{'unit':'image','repetitions':2000,'seed':20261112,'paired':True,'multiple_comparison_adjustment':False},
      'old_spec_source':'133点模型测试/实验报告/20261109_full_cuda_001_分析001/audit/checked_results.json'}
    save(OUT/'audit/checked_results.json',facts)
    print(json.dumps({'audit':'passed','run_id':RUN_ID,'models':len(model_rows),'original_files_unchanged':True,'teacher':model_rows[-1]},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
