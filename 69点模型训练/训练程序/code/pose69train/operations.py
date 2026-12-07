from __future__ import annotations
import io,json,os,shutil,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .common import ROOT,read,save,sha,Log,artifact_root,workspace
from .storage import Budget,ImageStore,atomic_file

def select(config,args):
    from .checkpoints import resolve_weights
    choice=args.get('init') or 'auto'
    if choice=='auto':
        base=artifact_root(config,args['model'],bool(args.get('tiny')))
        choice=next((s for s in ['quality','finetune','distill','warmup'] if (base/'stages'/s/'best.safetensors').is_file()),None)
        if choice is None:raise ValueError('No pose-trained weights. Train flash warmup/finetune first, or provide --init')
    path,info=resolve_weights(config,args['model'],choice,None,bool(args.get('tiny')))
    if not path or not info.get('pose_trained'):raise ValueError('A pose-trained checkpoint is required')
    return path,info

def loaded(config,args):
    from .engine import device_for,hw_for,protocol
    from .models import build_model
    from .checkpoints import load_weights
    path,info=select(config,args);device=device_for(args,config)
    if info['protocol']!=protocol(config,args['model'],bool(args.get('tiny'))):raise ValueError('Checkpoint decoder/schema/protocol differs')
    model=build_model(args['model'],bool(args.get('tiny')));load_weights(model,path);model.to(device).eval().requires_grad_(False)
    return model,device,path,info

def calibration_for(config,args,info):
    from .calibration import assert_calibration
    folder=artifact_root(config,args['model'],bool(args.get('tiny')))/'calibration'
    values=[]
    for name in ['probability.json','radius.json']:
        path=folder/name
        if not info.get('quality_trained') or not path.exists():values.append(None);continue
        value=read(path);assert_calibration(value,info['weights_sha256'],config['quality_tolerance'],info['protocol']);values.append(value)
    return values

def calibrate(request,run_dir,store=None):
    from .engine import infer_stream
    from .data import Index
    from .calibration import fit_temperatures,fit_point_temperatures,fit_radii
    config=request['config'];args=request['args'];log=Log(run_dir/'calibrate.log')
    model,device,path,info=loaded(config,args)
    if not info.get('quality_trained'):raise ValueError('Train the error/quality branch on independent references before calibration')
    index=Index(config);folder=artifact_root(config,args['model'],bool(args.get('tiny')))/'calibration';folder.mkdir(parents=True,exist_ok=True)
    kind=args.get('kind','both');summaries={}
    for name,role in [('probability','calibration_prob'),('radius','calibration_set')]:
        if kind not in (name,'both'):continue
        if not index.count(role,True):raise ValueError('Calibration role has no trusted references: '+role)
        errors=[];masks=[];logits=[];scales=[];ids=[]
        for batch,t,xy,peak,error,quality in infer_stream(model,index,config,args['model'],device,role,bool(args.get('tiny')),args.get('max_samples'),store=store):
            errors.extend(error);masks.extend([p['original_gt_mask'] for p in batch]);logits.extend(quality['quality_logits']);scales.extend(quality['error_q95_norm']);ids.extend(p['row']['sample_id'] for p in batch)
        error=np.asarray(errors);mask=np.asarray(masks,bool);z=np.asarray(logits);scale=np.asarray(scales)
        quality_supported=np.asarray(info.get('quality_reference_counts',[0]*69))>0
        position_supported=np.asarray(info.get('supervised_counts',[0]*69))>0
        mask&=quality_supported&position_supported
        minimum=int(args.get('min_reference') or config.get('calibration_min_reference',100))
        value={'model':args['model'],'weights_sha256':info['weights_sha256'],'data_protocol':info['protocol'],
             'tolerance':config['quality_tolerance'],'dataset_fingerprint':index.fingerprint,'role':role,'samples':len(ids),
             'joint_69_coverage_guarantee':False,'conditional_per_image_coverage_guarantee':False}
        if name=='probability':
            value['groups']=fit_temperatures(z,error,mask,config['quality_tolerance'],minimum)
            value['points']=fit_point_temperatures(z,error,mask,config['quality_tolerance'],minimum)
            value['calibration_method']='point_temperature_v1'
        else:value.update(coverage_target=config.get('coverage_target',.95),points=fit_radii(error,scale,mask,config.get('coverage_target',.95),minimum),
                          assumption='Calibration and future reference population require exchangeability; accepted subsets need separate checking')
        destination=folder/(name+'.json')
        if destination.exists():save(run_dir/('previous_'+name+'.json'),read(destination))
        save(destination,value);save(run_dir/(name+'.json'),value)
        np.savez_compressed(run_dir/(name+'_reference_arrays.npz'),sample_ids=np.asarray(ids),errors_norm=error,mask=mask,logits=z,predicted_scale=scale)
        summaries[name]={'samples':len(ids),'file':str(destination)};log('Calibration saved',kind=name,samples=len(ids))
    (store.budget if store is not None else Budget(config)).ensure(0)
    save(run_dir/'summary.json',{'state':'complete','calibration':summaries})

def evaluate(request,run_dir,store=None):
    from .engine import infer_stream
    from .data import Index
    from .calibration import calibrated
    from .metrics import Metrics,write_csv
    config=request['config'];args=request['args'];role=args.get('split') or 'test';log=Log(run_dir/'evaluate.log')
    model,device,path,info=loaded(config,args);index=Index(config)
    probability,radius=calibration_for(config,args,info);metrics=Metrics();people=0;point_stats=[[] for _ in range(69)]
    quality_supported=(np.asarray(info.get('quality_reference_counts',[0]*69))>0)&bool(info.get('quality_trained'))
    budget=store.budget if store is not None else Budget(config)
    images=store if store is not None else ImageStore(budget)
    with (run_dir/'predictions.jsonl').open('w',encoding='utf-8') as stream:
        for batch,t,xy,peak,error,quality in infer_stream(model,index,config,args['model'],device,role,bool(args.get('tiny')),args.get('max_samples'),store=store):
            boxes=np.stack([s['bbox'] for s in batch]);p,r=calibrated(quality,boxes,probability,radius)
            for i,sample in enumerate(batch):
                mask=sample['original_gt_mask'];metrics.add(xy[i],sample['original_points'],mask,sample['bbox'])
                row={'sample_id':sample['row']['sample_id'],'image_id':sample['row'].get('image_id'),'annotation_id':sample['row'].get('annotation_id'),
                   'xy':xy[i].tolist(),'raw_heatmap_response':peak[i].tolist(),
                   'error_mean_norm':[float(v) if quality_supported[j] else None for j,v in enumerate(quality['error_mean_norm'][i])],
                   'probability_within_tolerance':[float(v) if np.isfinite(v) else None for v in p[i]],
                   'calibrated_radius_px':[float(v) if np.isfinite(v) else None for v in r[i]]}
                if people%100==0:budget.ensure(2*1024**2)
                stream.write(json.dumps(row,allow_nan=False)+'\n');people+=1
                diag=np.linalg.norm(sample['bbox'][2:])
                for j in np.flatnonzero(mask):point_stats[j].append((error[i,j],p[i,j],r[i,j],quality['error_mean_norm'][i,j],diag))
                if people<=8:
                    image=images.get(sample['row']['image_uri'],sample['row'].get('image_sha256'));draw=ImageDraw.Draw(image)
                    for j in np.flatnonzero(mask):
                        a,b=sample['original_points'][j];draw.ellipse([a-2,b-2,a+2,b+2],fill='lime')
                    for a,b in xy[i]:draw.ellipse([float(a)-2,float(b)-2,float(a)+2,float(b)+2],outline='orange',width=2)
                    image.save(run_dir/f'overlay_{people:03d}.png')
    summary=metrics.write(run_dir,{'model':args['model'],'split':role,'weights_sha256':info['weights_sha256'],
       'quality_trained':info.get('quality_trained',False),'tolerance':config['quality_tolerance']})
    quality_rows=[]
    for j,items in enumerate(point_stats):
        a=np.asarray(items,float).reshape(-1,5);prob_valid=np.isfinite(a[:,1]);radius_valid=np.isfinite(a[:,2])
        quality_rows.append({'point_index':j,'reference_count':len(a),
            'error_prediction_mae_norm':float(np.abs(a[:,3]-a[:,0]).mean()) if len(a) and quality_supported[j] else None,
            'probability_reference_count':int(prob_valid.sum()),
            'brier':float(((a[prob_valid,1]-(a[prob_valid,0]<=config['quality_tolerance']))**2).mean()) if prob_valid.any() else None,
            'radius_reference_count':int(radius_valid.sum()),
            'coverage_pct':float((a[radius_valid,0]*a[radius_valid,4]<=a[radius_valid,2]).mean()*100) if radius_valid.any() else None,
            'mean_radius_px':float(a[radius_valid,2].mean()) if radius_valid.any() else None})
    write_csv(run_dir/'quality_per_point.csv',quality_rows)
    save(run_dir/'summary.json',{'state':'complete',**read(run_dir/'summary.json'),'evaluated_people':people,
           'coverage_scope':'per-point reference population, not simultaneous 69-point coverage'})
    log('Evaluation complete',people=people,pck05_pct=summary['pck05_pct'])

def predict(request,run_dir,store=None):
    import torch
    from .data import transform
    from .engine import hw_for,amp
    from .losses import decode
    from .calibration import calibrated
    config=request['config'];args=request['args'];model,device,path,info=loaded(config,args)
    images=store if store is not None else ImageStore(Budget(config))
    image=images.get(args['image']);box=args.get('bbox') or [0.,0.,float(image.width),float(image.height)]
    schema=read(ROOT/'schemas/target69.json');hw=hw_for(args['model'],bool(args.get('tiny')))
    data,_,_,matrix,_=transform(image,box,hw,np.zeros((69,2),np.float32),np.zeros(69,bool),None,schema['flip_indices'])
    with torch.no_grad(),amp(device):out=model(torch.from_numpy(data[None]).to(device))
    xy,peak=decode(out,hw,torch.from_numpy(matrix[None]).to(device));xy=xy.cpu().numpy()[0]
    quality={k:v.detach().float().cpu().numpy() for k,v in out.items() if k not in ('heatmaps','offsets')}
    probability,radius=calibration_for(config,args,info);p,r=calibrated(quality,np.asarray(box)[None],probability,radius)
    diag=np.linalg.norm(np.asarray(box)[2:]);points=[];draw=ImageDraw.Draw(image)
    for j,(a,b) in enumerate(xy):
        supported=info.get('supervised_counts',[0]*69)[j]>0
        quality_supported=supported and info.get('quality_trained') and info.get('quality_reference_counts',[0]*69)[j]>0
        points.append({'id':schema['points'][j]['id'],'xy':[float(a),float(b)] if supported else None,'position_supervised':supported,
            'predicted_error_px':float(quality['error_mean_norm'][0,j]*diag) if quality_supported else None,
            'probability_within_tolerance':float(p[0,j]) if supported and np.isfinite(p[0,j]) else None,
            'calibrated_radius_px':float(r[0,j]) if supported and np.isfinite(r[0,j]) else None})
        if supported:draw.ellipse([float(a)-2,float(b)-2,float(a)+2,float(b)+2],fill='orange')
    image.save(run_dir/'prediction.png')
    save(run_dir/'prediction.json',{'model':args['model'],'weights_sha256':info['weights_sha256'],'bbox':box,'points':points,
         'tolerance_normalized_by_bbox_diagonal':config['quality_tolerance'],'quality_trained':info.get('quality_trained',False),
         'uncalibrated_fields_are_null':True,'this_image_true_error_is_unknown':True})
    save(run_dir/'summary.json',{'state':'complete','prediction':'prediction.json','overlay':'prediction.png'})

def export(request,run_dir):
    config=request['config'];args=request['args'];path,info=select(config,args);budget=Budget(config)
    if info['tiny']:base=artifact_root(config,args['model'],True)
    else:base=artifact_root(config,args['model'],False)
    target=base/'export';target.mkdir(parents=True,exist_ok=True);out=target/'model.safetensors';tmp=target/'model.safetensors.writing'
    if tmp.exists():tmp.unlink()
    try:os.link(path,tmp);os.replace(tmp,out)
    except OSError:
        if tmp.exists():tmp.unlink()
        atomic_file(budget,out,path.stat().st_size+1024,lambda p:shutil.copyfile(path,p))
    save(target/'model.json',info);save(target/'target69.json',read(ROOT/'schemas/target69.json'))
    probability,radius=calibration_for(config,args,info)
    for name,value in [('probability.json',probability),('radius.json',radius)]:
        p=target/name
        if value:save(p,value)
        elif p.exists():p.unlink()
    save(target/'usage.json',{'model':args['model'],'input_hw':info.get('input_hw'),'format':'safetensors FP32; same canonical weights as calibration',
         'load_with':'the matching pose69 training package predict command','pose_trained':True,'quality_trained':info.get('quality_trained',False),
         'calibration_available':bool(probability or radius),'model_sha256':sha(out),'decoder':'heatmap-argmax-local-offset-v1'})
    destination=workspace(config,'downloads','_test' if info['tiny'] else '',args['model']+'-latest.zip');destination.parent.mkdir(parents=True,exist_ok=True)
    files=list(target.iterdir())
    for stage in ('pretrain','warmup','distill','finetune','quality'):
        receipt=base/'stages'/stage/'best.json'
        if receipt.exists():files.append(receipt)
    if args.get('include_resume'):
        resume=base/'resume/last.pt'
        if not resume.exists():raise ValueError('No recovery checkpoint exists')
        files.extend([resume,resume.with_suffix('.json')])
    estimate=sum(p.stat().st_size for p in files)+1024**2
    def writer(p):
        with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_STORED) as z:
            for source in files:
                rel=source.relative_to(base)
                name=str(rel).replace('\\','/')
                zi=zipfile.ZipInfo(args['model']+'/'+name,(1980,1,1,0,0,0));zi.external_attr=0o100644<<16
                with source.open('rb') as src,z.open(zi,'w',force_zip64=True) as dst:shutil.copyfileobj(src,dst,8*1024**2)
    atomic_file(budget,destination,estimate,writer)
    with zipfile.ZipFile(destination) as z:
        if z.testzip() is not None:raise ValueError('Export ZIP verification failed')
    save(run_dir/'summary.json',{'state':'complete','model':args['model'],'download':str(destination),'sha256':sha(destination),
         'resume_included':bool(args.get('include_resume')),'canonical_weight_sha256':info['weights_sha256']})
    print('Download:',destination,flush=True)
