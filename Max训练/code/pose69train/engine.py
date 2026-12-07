from __future__ import annotations
from contextlib import nullcontext
import json,math,random,time,sqlite3
from pathlib import Path
import numpy as np
import torch
from . import VERSION,ARCHITECTURE
from .common import ROOT,read,save,sha,digest,Log,artifact_root,workspace,exclusive
from .data import Index,Loader
from .storage import Budget
from .models import build_model,MAE,optimizer_for
from .losses import batch_tensors,pose_loss,decode,quality_targets,quality_loss
from .metrics import Metrics
from .checkpoints import paths,resolve_weights,load_weights,save_best,save_resume,load_resume,restore_rng,preserve_validation_baseline
from .input_upgrade import resume_input_upgrade
from . import mae_init
from .val_profile import QUICK_LIMIT,quick_validation,validation_profile

def device_for(args,config):
    tiny=bool(args.get('tiny'));requested=args.get('device','cuda')
    if requested=='cpu':
        if not tiny:raise RuntimeError('Production training requires CUDA; CPU is limited to isolated tiny validation')
        return torch.device('cpu')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no automatic CPU training fallback')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('The production profile requires BF16')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch.device('cuda:0')
def amp(device):return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()
def hardware(device):
    import platform
    value={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'device':str(device)}
    if device.type=='cuda':value.update(gpu_name=torch.cuda.get_device_name(0),vram_bytes=torch.cuda.get_device_properties(0).total_memory,bf16=True,tf32=False)
    return value
def hw_for(variant,tiny):return [64,48] if tiny else [384,288] if variant=='flash' else [512,384]
def protocol(config,variant,tiny):
    return digest({'arch':ARCHITECTURE,'model':variant,'tiny':tiny,'hw':hw_for(variant,tiny),
       'schema':sha(ROOT/'schemas/target69.json'),'decoder':'heatmap-argmax-local-offset-v1','padding':1.25,
       'normalization':'RGB /255 then ImageNet mean/std','offset_radius':2})
def infer_stream(model,index,config,variant,device,role,tiny=False,limit=None,store=None,cached_rows=None):
    loader=Loader(index,config,hw_for(variant,tiny),False,False,store=store)
    model.eval()
    with torch.no_grad():
        for batch in loader.batches(role,int(config['models'][variant]['eval_batch']),gt=True,limit=limit,cached_rows=cached_rows):
            t=batch_tensors(batch,device)
            with amp(device):out=model(t['pixels'])
            xy,peak=decode(out,hw_for(variant,tiny),t['matrix'])
            err,event=quality_targets(xy,t['original_points'],t['bbox'],config['quality_tolerance'])
            result={k:v.detach().float().cpu().numpy() for k,v in out.items() if k not in ('heatmaps','offsets')}
            yield batch,t,xy.detach().cpu().numpy(),peak.detach().cpu().numpy(),err.cpu().numpy(),result

def mae_pixels(batch,device):
    return torch.from_numpy(np.stack([row['pixels'] for row in batch])).to(device)


def validation(model,mae,index,config,variant,device,stage,tiny,limit,store=None,log=None):
    expected=index.count('val',stage!='pretrain')
    if limit is not None:expected=min(expected,limit)
    people=0;last_log=time.perf_counter()
    def progress(count):
        nonlocal people,last_log
        people+=count
        now=time.perf_counter()
        if log is not None and (now-last_log>=30 or people==expected):
            log('Validation progress',samples=people,expected_samples=expected)
            last_log=now
    if stage=='pretrain':
        loader=Loader(index,config,hw_for(variant,tiny),False,False,store=store);values=[];mae.eval()
        devices=[0] if device.type=='cuda' else []
        with torch.no_grad(),torch.random.fork_rng(devices=devices):
            torch.manual_seed(20261113)
            for batch in loader.batches('val',config['models'][variant]['eval_batch'],limit=limit):
                with amp(device):loss=mae(mae_pixels(batch,device))
                values.append(float(loss));progress(len(batch))
        if not values:raise ValueError('Validation role is empty')
        if people!=expected:raise RuntimeError(f'Incomplete validation: {people}/{expected} samples')
        return {'val_loss':float(np.mean(values)),'validation_people':people},-float(np.mean(values))
    metrics=Metrics()
    for batch,t,xy,peak,error,quality in infer_stream(model,index,config,variant,device,'val',tiny,limit,store=store):
        for i,sample in enumerate(batch):metrics.add(xy[i],sample['original_points'],sample['original_gt_mask'],sample['bbox'])
        progress(len(batch))
    if people!=expected:raise RuntimeError(f'Incomplete validation: {people}/{expected} samples')
    total,_,_=metrics.summary();total['validation_people']=people;return total,float(total['pck05_pct'])

class QualityFeatures:
    def __init__(self,model,index,config,variant,device,base_sha,tiny,log,store=None):
        self.config=config;self.budget=store.budget if store is not None else Budget(config);self.variant=variant;self.device=device
        signature=digest({'locator':base_sha,'dataset':index.fingerprint,'protocol':protocol(config,variant,tiny)})
        self.key='quality:'+variant+':'+signature;self.path=self.budget.cache/'features'/(variant+'_'+signature+'.sqlite')
        self.path.parent.mkdir(exist_ok=True)
        width=32 if tiny else 256
        self.validation_rows=None
        if quick_validation(config):
            self.validation_rows=tuple(row['sample_id'] for row in index.rows('quality_val',gt=True,limit=QUICK_LIMIT,shuffle=False))
        val_count=index.count('quality_val',True) if self.validation_rows is None else len(self.validation_rows)
        n=index.count('quality_train',True)+val_count
        estimate=int(n*(69*width*4+69*5+1200)*1.2)+16*1024**2
        if self.path.is_file():estimate=max(estimate,self.path.stat().st_size)
        self.budget.reserve_cache(self.key,self.path,'feature',estimate);self.budget.pinned.add(self.key)
        self.db=sqlite3.connect(self.path);self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA wal_autocheckpoint=100')
        self.db.execute('CREATE TABLE IF NOT EXISTS features (id TEXT PRIMARY KEY,role TEXT,x BLOB,error BLOB,mask BLOB)')
        for role in ['quality_train','quality_val']:
            if not index.count(role,True):raise ValueError(role+' needs independent trusted references')
            where,args=self.feature_selection(role)
            done={r[0] for r in self.db.execute('SELECT id FROM features WHERE '+where,args)}
            log('Extracting frozen point features',role=role,already_cached=len(done))
            limit=val_count if role=='quality_val' and self.validation_rows is not None else None
            stream=infer_stream(model,index,config,variant,device,role,tiny,limit=limit,store=store,cached_rows=done)
            for number,(batch,t,xy,peak,error,quality) in enumerate(stream,1):
                features=model.quality.last_features.detach().float().cpu().numpy()
                for i,sample in enumerate(batch):
                    sid=sample['row']['sample_id']
                    if sid in done:continue
                    mask=sample['original_gt_mask'].astype(np.uint8)
                    self.db.execute('INSERT INTO features VALUES (?,?,?,?,?)',(sid,role,features[i].tobytes(),error[i].astype(np.float32).tobytes(),mask.tobytes()))
                self.db.commit()
                if number%32==0:
                    self.db.execute('PRAGMA wal_checkpoint(PASSIVE)');self.budget.ensure(0,exclude=self.key)
            self.db.commit()
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        self.budget.reserve_cache(self.key,self.path,'feature',self.path.stat().st_size);self.budget.touch(self.key)
        if self.count('quality_val')!=val_count:raise RuntimeError('Quality validation feature count differs.')
    def feature_selection(self,role):
        if role!='quality_val' or self.validation_rows is None:return 'role=?',(role,)
        placeholders=','.join('?' for _ in self.validation_rows)
        return f'role=? AND id IN ({placeholders})',(role,*self.validation_rows)
    def count(self,role):
        where,args=self.feature_selection(role)
        return self.db.execute('SELECT COUNT(*) FROM features WHERE '+where,args).fetchone()[0]
    def batches(self,role,batch,epoch,seed,limit=None,skip=0):
        rng=random.Random(seed+epoch*104729);buffer=[];emitted=0;pending=[]
        def drain(final=False):
            nonlocal emitted
            while buffer and (final or len(buffer)>=256):
                row=buffer.pop(rng.randrange(len(buffer)))
                if emitted>=skip and (limit is None or emitted<limit):yield row
                emitted+=1
        def rows():
            where,args=self.feature_selection(role)
            for row in self.db.execute('SELECT id,x,error,mask FROM features WHERE '+where+' ORDER BY id',args):
                buffer.append(row);yield from drain()
            yield from drain(True)
        for row in rows():
            pending.append(row)
            if len(pending)==batch:yield self._convert(pending);pending=[]
        if pending:yield self._convert(pending)
    def _convert(self,rows):
        arrays=[]
        for column,dtype,shape in [(1,np.float32,(69,-1)),(2,np.float32,(69,)),(3,np.uint8,(69,))]:
            arrays.append(torch.from_numpy(np.stack([np.frombuffer(r[column],dtype=dtype).copy().reshape(shape) for r in rows])).to(self.device))
        return arrays
    def close(self):self.db.close();self.budget.pinned.discard(self.key)

def train(request,run_dir,source_signature,store=None):
    config=request['config'];args=request['args'];variant=args['model'];stage=args['command'];tiny=bool(args.get('tiny'))
    log=Log(run_dir/'train.log');budget=store.budget if store is not None else Budget(config);device=device_for(args,config)
    val_profile=validation_profile(config)
    torch.set_num_threads(config.get('cpu_threads',4));torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    index=Index(config);data_fp=index.fingerprint
    test_only=index.db.execute('SELECT value FROM metadata WHERE key=?',('test_only',)).fetchone()
    if test_only and test_only[0]=='1' and not tiny:raise ValueError('Synthetic fixture data cannot produce production flash/max artifacts; use isolated --tiny tests')
    params={**config['stages'][stage],**config.get('stage_overrides',{}).get(variant,{}).get(stage,{})}
    for key in ['epochs','batch_size','grad_accum','lr','max_samples']:
        if args.get(key) is not None:params[key]=args[key]
    params.setdefault('batch_size',config['models'][variant]['batch_size']);params.setdefault('grad_accum',config['models'][variant]['grad_accum'])
    if stage=='quality':params['batch_size']=args.get('batch_size') or config.get('quality_batch',128);params['grad_accum']=1
    if params['epochs']<1 or params['batch_size']<1 or params['grad_accum']<1:raise ValueError('Positive epochs/batch/accumulation required')
    gt=stage in ('warmup','finetune');n=index.count('train',gt)
    if stage=='quality':n=index.count('quality_train',True)
    if params.get('max_samples'):n=min(n,params['max_samples'])
    if not n:raise ValueError('Required training role has no samples')
    if stage!='quality' and not index.count('val',stage!='pretrain'):raise ValueError('An independent validation role is required')
    if stage=='distill' and not args.get('allow_gt_only'):
        if not index.db.execute('SELECT 1 FROM teacher_runs WHERE completed=1 LIMIT 1').fetchone():raise ValueError('No completed teacher labels; run label/import-labels first or explicitly use --allow-gt-only')
    best_path,best_meta,_=paths(config,variant,stage,tiny)
    if best_path.exists() and not args.get('resume') and not args.get('replace_stage'):
        raise ValueError('This stage already has a best model. Download it, then use --resume or explicitly --replace-stage')
    if best_meta.exists():save(run_dir/'previous_stage_best.json',read(best_meta))
    restored=load_resume(config,variant,stage,tiny,None) if args.get('resume') else None
    mae_source=None;init_choice=args.get('init') or 'auto'
    if restored:init_info=restored.get('init_info') or {};initialization=None
    elif mae_init.wanted(config,variant,stage,init_choice):
        initialization=None;mae_source,init_info=mae_init.resolve(config,variant,init_choice,stage,tiny,protocol(config,variant,tiny))
    else:initialization,init_info=resolve_weights(config,variant,init_choice,stage,tiny);init_info=init_info or {}
    if init_info and init_info.get('protocol')!=protocol(config,variant,tiny):raise ValueError('Initialization decoder/schema/protocol differs')
    if stage=='quality' and not init_info.get('pose_trained'):raise ValueError('Quality training requires a completed pose-trained initialization')
    signature_values={'source':source_signature,'variant':variant,'stage':stage,'tiny':tiny,'params':params,'data':data_fp,
      'pseudo':index.teacher_signature() if stage=='distill' else None,'protocol':protocol(config,variant,tiny),
      'init_sha':init_info.get('weights_sha256'),'tolerance':config['quality_tolerance'],'resource_profile':config['models'][variant],
      'pseudo_weight':config.get('pseudo_weight',.3),'review_gating':config.get('use_review_gating',True),
      'disagreement_norm':config.get('pseudo_disagreement_norm',.05),'seed':config['seed'],
      'optimizer':'adamw' if stage=='quality' else args.get('optimizer') or config['models'][variant].get('optimizer','adamw'),
      'validation_samples':config.get('validation_samples',1024)}
    if quick_validation(config):signature_values['epoch_validation_profile']=val_profile
    signature=digest(signature_values)
    validation_changed=False
    if restored and restored['signature']!=signature:
        upgrade=resume_input_upgrade(restored,signature_values,config,run_dir,
                                     allow_batch_change=args.get('batch_size') is not None and args.get('grad_accum') is not None)
        if not upgrade:
            raise ValueError('Resume signature differs in code/data/settings/parent weights')
        if upgrade['previous_source']!=source_signature:
            log('Verified compatible source upgrade at saved optimizer step',step=restored['global_step'])
        if 'batch_change' in upgrade:
            log('Verified microbatch change at saved optimizer step',step=restored['global_step'],**upgrade['batch_change'])
        validation_changed=upgrade['validation_profile_changed']
        if validation_changed:
            if restored['epoch']>=params['epochs']:
                raise ValueError('This stage already completed under the previous validation profile. Keep its results and start the next stage.')
            if not best_meta.is_file() or read(best_meta).get('validation_profile')!=val_profile:
                archived=preserve_validation_baseline(config,variant,stage,budget,tiny)
                if archived:
                    log('Previous validation best archived',path=str(archived.relative_to(Path(config['workspace']))))
            log('Changed epoch validation profile; starting a separate best-score comparison',profile=val_profile)
    log('Constructing only the selected model',model=variant,stage=stage,tiny=tiny)
    model=build_model(variant,tiny)
    if restored:model.load_state_dict(restored['student'],strict=True)
    elif initialization:load_weights(model,initialization)
    elif mae_source is not None:
        loaded=mae_init.load_encoder(model,mae_source);init_info['mae_load']=loaded
        log('Encoder initialised from MAE checkpoint',file=mae_source.name,sha256=init_info['weights_sha256'],**loaded)
    model.to(device);model.use_gradient_checkpointing=bool(config['models'][variant].get('checkpointing',variant=='max'))
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('quality.') if stage=='quality' else not name.startswith('quality.'))
    mae=MAE(model,tiny).to(device) if stage=='pretrain' else None
    module=mae if mae is not None else model
    if restored and mae is not None:mae.load_state_dict({**mae.state_dict(),**restored['extra']},strict=True)
    mode='adamw' if stage=='quality' else args.get('optimizer') or config['models'][variant].get('optimizer','adamw')
    opt=optimizer_for(module,mode,params['lr'],params.get('weight_decay',.05))
    epoch=restored['epoch'] if restored else 0;offset=restored['offset'] if restored else 0;step=restored['global_step'] if restored else 0
    if not 0<=offset<=n:raise ValueError('Recovery offset falls outside the current epoch')
    boundary_saved=bool(restored and restored.get('phase')=='validation_pending' and offset==n)
    best=restored['best_score'] if restored and not validation_changed else -1e300
    if restored:opt.load_state_dict(restored['optimizer']);restore_rng(restored['rng'])
    supervised=np.asarray(restored.get('supervised_counts',init_info.get('supervised_counts',[0]*69)) if restored else init_info.get('supervised_counts',[0]*69),dtype=np.int64)
    quality_counts=np.asarray(restored.get('quality_reference_counts',[0]*69) if restored else [0]*69,dtype=np.int64)
    initial_step=step;del restored
    qfeatures=None;locator_sha=init_info.get('locator_base_sha') or init_info.get('weights_sha256')
    if stage=='quality':qfeatures=QualityFeatures(model,index,config,variant,device,locator_sha,tiny,log,store=store)
    env=hardware(device);save(run_dir/'environment.json',env)
    parameters=sum(p.numel() for p in model.parameters());log('Model ready',parameters=parameters,optimizer=mode,train_samples=n,
         batch_size=params['batch_size'],grad_accum=params['grad_accum'],effective_batch=params['batch_size']*params['grad_accum'])
    save(run_dir/'run.json',{'model':variant,'stage':stage,'parameters':parameters,'tiny':tiny,'signature':signature,
       'dataset_fingerprint':data_fp,'params':params,'protocol':protocol(config,variant,tiny),'initialization':init_info,
       'source_signature':source_signature,'validation_profile':val_profile,
       'checkpoint_retention':'per-stage best and one current full resume per model'})
    loader=Loader(index,config,hw_for(variant,tiny),True,stage=='distill',store=store)
    total_updates=max(1,math.ceil(n/(params['batch_size']*params['grad_accum']))*params['epochs'])
    trainable=[p for p in module.parameters() if p.requires_grad];stopped=False;started=time.perf_counter();seen=0
    history=(run_dir/'history.jsonl').open('a',encoding='utf-8')
    last_report=started;last_report_people=0;last_input={}
    def state(phase):return {'signature':signature,'run_id':run_dir.name,'epoch':epoch,'offset':offset,'global_step':step,'phase':phase,
                       'best_score':best,'init_info':init_info,'source_signature':source_signature,
                       'supervised_counts':supervised.tolist(),'quality_reference_counts':quality_counts.tolist()}
    def recover(phase='training'):
        target=save_resume(model,opt,module,state(phase),config,variant,stage,budget,tiny)
        log('Recovery checkpoint saved',file=str(target.relative_to(Path(config['workspace']))),step=step,phase=phase)
    try:
        while epoch<params['epochs']:
            module.train()
            if stage=='quality':model.eval();model.quality.train()
            if offset==n:
                stream=(batch for batch in ())
                log('Resuming pending validation without replaying training',epoch=epoch,step=step)
            else:
                stream=qfeatures.batches('quality_train',params['batch_size'],epoch,config['seed'],params.get('max_samples'),offset) if qfeatures else loader.batches('train',params['batch_size'],epoch,gt,params.get('max_samples'),offset)
            opt.zero_grad();accum=0;losses=[]
            for batch in stream:
                size=len(batch[0]) if qfeatures else len(batch)
                with amp(device):
                    if qfeatures:
                        features,error,mask=batch;prediction=model.quality(features);loss=quality_loss(prediction,error,mask,config['quality_tolerance'])
                        quality_counts+=mask.detach().cpu().numpy().astype(bool).sum(0)
                    elif mae is not None:
                        loss=mae(mae_pixels(batch,device))
                    else:
                        t=batch_tensors(batch,device)
                        loss=pose_loss(model(t['pixels']),t,hw_for(variant,tiny))
                        ih,iw=hw_for(variant,tiny);p=t['points']
                        valid=(t['weights']>0)&(p[...,0]>=0)&(p[...,0]<=iw-1)&(p[...,1]>=0)&(p[...,1]<=ih-1)
                        supervised+=valid.detach().cpu().numpy().sum(0)
                if not torch.isfinite(loss):raise RuntimeError('Non-finite loss; the last good recovery checkpoint was retained')
                (loss/params['grad_accum']).backward();accum+=1;offset+=size;seen+=size;losses.append(float(loss.detach()))
                if accum==params['grad_accum'] or offset>=n:
                    if accum!=params['grad_accum']:
                        factor=params['grad_accum']/accum
                        for p in trainable:
                            if p.grad is not None:p.grad.mul_(factor)
                    torch.nn.utils.clip_grad_norm_(trainable,params.get('grad_clip',1.),error_if_nonfinite=True)
                    progress=step/total_updates;warm=min(1.,(step+1)/max(1,min(1000,total_updates//10)))
                    lr=params['lr']*warm*(.05+.95*.5*(1+math.cos(math.pi*min(1,progress))))
                    for group in opt.param_groups:group['lr']=lr
                    opt.step();opt.zero_grad();accum=0;step+=1
                    record={'epoch':epoch,'samples_in_epoch':offset,'global_step':step,'loss':float(np.mean(losses[-params['grad_accum']:])),
                            'lr':lr,'elapsed_seconds':time.perf_counter()-started}
                    history.write(json.dumps(record,allow_nan=False)+'\n');history.flush()
                    now=time.perf_counter()
                    if step%config.get('log_every_steps',10)==0 or step==initial_step+1 or (store is not None and now-last_report>=30):
                        stats=store.snapshot() if store is not None else {}
                        recent={key:round(value-last_input.get(key,0),3) for key,value in stats.items()}
                        log('Training',**record,people_per_second=seen/max(now-started,1e-6),
                            recent_people_per_second=(seen-last_report_people)/max(now-last_report,1e-6),input_since_log=recent)
                        last_report,last_report_people,last_input=now,seen,stats
                    if offset<n and (step%config.get('save_every_steps',200)==0 or step==initial_step+1):recover()
                    if args.get('max_updates') and step-initial_step>=args['max_updates']:stopped=True;break
            stream.close()
            if offset==n and not boundary_saved:
                recover('validation_pending')
            boundary_saved=False
            limit=config.get('validation_samples',1024)
            validation_role='quality_val' if qfeatures else 'val'
            n_val=qfeatures.count('quality_val') if qfeatures else index.count('val',stage!='pretrain')
            expected_val=n_val if limit is None else min(n_val,limit)
            log('Validation started',epoch=epoch,step=step,role=validation_role,
                expected_people=expected_val,validation_profile=val_profile)
            if qfeatures:
                vals=[];val_people=0;model.eval()
                with torch.no_grad():
                    for features,error,mask in qfeatures.batches('quality_val',config.get('quality_batch',128),0,0,config.get('validation_samples',1024)):
                        with amp(device):values=quality_loss(model.quality(features),error,mask,config['quality_tolerance'])
                        vals.append(float(values));val_people+=len(error)
                if not vals:raise ValueError('Quality validation is empty')
                if val_people!=expected_val:raise RuntimeError(f'Incomplete validation: {val_people}/{expected_val} samples')
                val={'quality_loss':float(np.mean(vals)),'validation_people':val_people};score=-val['quality_loss']
            else:val,score=validation(model,mae,index,config,variant,device,stage,tiny,limit,store=store,log=log)
            log('Validation',**val,validation_profile=val_profile)
            save(run_dir/'latest_validation.json',{**val,'validation_profile':val_profile})
            info={'run_id':run_dir.name,'params':params,'dataset_fingerprint':data_fp,'source_signature':source_signature,
                  'protocol':protocol(config,variant,tiny),'architecture':ARCHITECTURE,'pose_trained':stage!='pretrain',
                  'quality_trained':stage=='quality','locator_base_sha':locator_sha if stage=='quality' else None,
                  'tolerance':config['quality_tolerance'],'epoch':epoch,'global_step':step,'validation':val,'validation_profile':val_profile,
                  'training_complete':False,'model_parameters':parameters,'input_hw':hw_for(variant,tiny),
                  'supervised_counts':supervised.tolist(),'quality_reference_counts':quality_counts.tolist()}
            if score>best or not best_path.exists():best=score;save_best(model,config,variant,stage,info,budget,tiny)
            if offset>=n:epoch+=1;offset=0
            recover()
            if stopped:break
        completed=epoch>=params['epochs']
        current=read(best_meta);current['training_complete']=completed;save(best_meta,current)
        save(run_dir/'summary.json',{'state':'complete' if completed else 'stopped_at_update_limit','model':variant,'stage':stage,
              'epoch':epoch,'step':step,'best_score':best,'samples_seen_this_invocation':seen,'elapsed_seconds':time.perf_counter()-started,
              'best_weights':str(best_path.relative_to(Path(config['workspace']))),'weights_sha256':current['weights_sha256'],
              'validation_profile':val_profile})
        log('Stage finished',model=variant,stage=stage,complete=completed,best=str(best_path))
    finally:
        history.close()
        if qfeatures:qfeatures.close()
