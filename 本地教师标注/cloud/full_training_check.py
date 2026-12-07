"""Read-only checks for the complete prepared-data training protocol."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,save,sha,digest,configuration,workspace,artifact_root,exclusive,clean
from pose69train.data import Index
from pose69train.teacher_protocol import active_teachers,binding,CAMERA_POLICY

EPOCHS={'pretrain':50,'warmup':5,'distill':30,'finetune':20,'quality':30}
PARAMETERS={'flash':59925491,'max':1201361907}
INPUTS={'flash':[384,288],'max':[1024,768]}
GT_COUNTS={'train':158701,'val':6202,'quality_train':5974,'quality_val':1465,'calibration_prob':2229,'calibration_set':2242,'test':3000}
ROLE_COUNTS={'train':331506,'val':13937,'quality_train':14040,'quality_val':3562,'calibration_prob':4976,'calibration_set':4946,'test':6846}

def require(condition,message):
    if not condition:raise ValueError(message)

def check_config(config):
    require(config.get('protocol_name')=='full-prepared-data-v1','Copy full_training_config.json to config.json before starting this protocol')
    require(config.get('validation_samples','missing') is None,'Epoch validation is capped; use validation_samples=null')
    for stage,epochs in EPOCHS.items():
        p=config['stages'][stage]
        require(p['epochs']==epochs,'Wrong full epoch count: '+stage)
        require(not p.get('max_samples') and not p.get('max_updates'),'Sample/update limit in stage '+stage)
    for model,batch,accum in [('flash',8,8),('max',1,64)]:
        p=config['models'][model]
        require(p['batch_size']==batch and p['grad_accum']==accum,'Batch/accumulation differ from the full profile: '+model)
    require(config.get('quality_batch')==128,'Quality batch differs from the documented protocol')
    require(config.get('quality_tolerance')==.05 and config.get('coverage_target')==.95,'Quality/calibration targets differ')
    require(config.get('calibration_min_reference')==100 and config.get('use_review_gating') is True,'Reference threshold or teacher review gating differs')
    return {'epochs':EPOCHS,'validation':'all eligible references','effective_pose_batch':64}

def check_data(config):
    index=Index(config)
    try:
        actual={r:index.count(r) for r in ROLE_COUNTS};gt={r:index.count(r,True) for r in GT_COUNTS}
        require(actual==ROLE_COUNTS,'Prepared-data role counts differ; do not mix another index with this protocol')
        require(gt==GT_COUNTS,'Prepared-data trusted-reference counts differ')
        return {'people_by_role':actual,'trusted_people_by_role':gt,'dataset_fingerprint':index.fingerprint,
                'gpa8_quality_reference_available':False}
    finally:index.close()

def check_teachers(config,only=None):
    index=Index(config);plan=read(ROOT/'schemas/teacher_plan.json')['points']
    expected=active_teachers();result={}
    assets=read(ROOT/'schemas/teacher_assets.json')['teachers']
    if only is not None:require(only in expected,'Teacher is outside the current full plan');expected={only}
    try:
        n=index.count('train');finished={r['teacher']:dict(r) for r in index.db.execute('SELECT * FROM teacher_runs')}
        for teacher in sorted(expected):
            require(finished.get(teacher,{}).get('completed')==1,'Teacher labels are incomplete: '+teacher)
            mapping=[(p['target_index'],p['primary_source_index'] if p['primary_teacher']==teacher else p['review_source_index']) for p in plan if teacher in (p['primary_teacher'],p['review_teacher'])]
            identity=binding(teacher,assets[teacher]['files'],index.fingerprint,mapping)
            require(finished[teacher]['signature']==identity,'Teacher labels use different data, mapping, files or device: '+teacher)
            row=index.db.execute('SELECT COUNT(*),COALESCE(SUM(length(indices)>0),0) FROM pseudo WHERE teacher=?',(teacher,)).fetchone()
            require(row[0]==n,'Teacher does not cover the indexed training records: '+teacher)
            wanted=n
            require(row[1]==wanted,'Teacher valid/missing-camera record counts differ: '+teacher)
            if teacher.startswith('metrabs-'):
                count=index.db.execute('SELECT COUNT(*) FROM teacher_camera_sources WHERE teacher=?',(teacher,)).fetchone()[0]
                require(count==n,'Camera-assumption provenance is incomplete: '+teacher)
            result[teacher]={'records':row[0],'coordinate_records':row[1]}
        return {'teachers':result,'weights_need_not_all_remain_in_cache':True}
    finally:index.close()

def check_stage(config,model,stage):
    base=artifact_root(config,model);meta=read(base/'stages'/stage/'best.json');last=read(base/'resume/last.json')
    require(meta.get('training_complete') is True,'Stage best is not marked training complete')
    require(meta.get('model')==model and meta.get('stage')==stage and not meta.get('tiny'),'Wrong model/stage or a test-size artifact')
    require(meta.get('model_parameters')==PARAMETERS[model] and meta.get('input_hw')==INPUTS[model],'Model parameter count or input resolution is reduced/different')
    require(last['model']==model and last['stage']==stage,'Current recovery checkpoint belongs to another stage; check before moving to the next stage')
    run=workspace(config,'runs',model,last['run']);request=read(run/'request.json');summary=read(run/'summary.json');settings=read(run/'run.json')
    require(summary.get('state')=='complete' and summary.get('epoch')==EPOCHS[stage],'Run stopped before all configured epochs were completed')
    require(request['config'].get('validation_samples','missing') is None,'Executed run used capped validation')
    require(request['args'].get('device','cuda')=='cuda' and not request['args'].get('tiny'),'Executed run was not the full CUDA model')
    p=settings['params'];batch=128 if stage=='quality' else config['models'][model]['batch_size'];accum=1 if stage=='quality' else config['models'][model]['grad_accum']
    require(p['epochs']==EPOCHS[stage] and p['batch_size']==batch and p['grad_accum']==accum and not p.get('max_samples'),'Executed training parameters do not match the full protocol')
    if stage!='pretrain':
        parent={'warmup':'pretrain','distill':'warmup','finetune':'distill','quality':'finetune'}[stage];initial=settings['initialization']
        require(initial.get('stage')==parent and initial.get('training_complete') is True,'Run did not initialize from the complete required parent stage')
    index=Index(config)
    try:
        require(index.fingerprint==meta['dataset_fingerprint']==settings['dataset_fingerprint'],'Training data identity changed')
        n=index.count('quality_train',True) if stage=='quality' else index.count('train',stage in ('warmup','finetune'))
    finally:index.close()
    steps=math.ceil(n/(batch*accum))*EPOCHS[stage]
    require(summary['step']==steps and last['global_step']==steps and last['epoch']==EPOCHS[stage],'Complete optimizer-update count differs')
    require(sha(base/'stages'/stage/'best.safetensors')==meta['weights_sha256'],'Best weight checksum failed')
    require(sha(base/'resume/last.pt')==last['sha256'],'Recovery checkpoint checksum failed')
    return {'model':model,'stage':stage,'epochs_completed':EPOCHS[stage],'optimizer_updates':steps,'run':last['run'],'state':'complete'}

def check_calibration(config,model):
    base=artifact_root(config,model);meta=read(base/'stages/quality/best.json');index=Index(config);result={}
    try:
        for name,role in [('probability','calibration_prob'),('radius','calibration_set')]:
            info=read(base/'calibration'/(name+'.json'))
            require(info['weights_sha256']==meta['weights_sha256'] and info['data_protocol']==meta['protocol'],'Calibration belongs to different weights/protocol')
            require(info['tolerance']==config['quality_tolerance'] and info['samples']==index.count(role,True),'Calibration reference count or tolerance differs')
            require(info['dataset_fingerprint']==index.fingerprint and info['role']==role,'Calibration data identity differs')
            result[name]={'trusted_people':info['samples'],'fitted_points':sum(p['state']=='fitted' for p in info['points']),
                          'insufficient_points':[p['point'] for p in info['points'] if p['state']!='fitted']}
    finally:index.close()
    return {'model':model,'calibration':result,'all_69_reliability_verified':False}

def check_evaluation(config,model):
    runs=workspace(config,'runs',model);candidates=list(runs.glob('*_'+model+'_evaluate_*'))
    require(bool(candidates),'No evaluation run exists')
    run=max(candidates,key=lambda p:(p.name[:10],int(p.name.rsplit('_',1)[1])));summary=read(run/'summary.json')
    require(summary.get('state')=='complete' and summary.get('split')=='test','Latest evaluation is not a completed test run')
    index=Index(config)
    try:
        require(summary['evaluated_people']==index.count('test',True),'Test set was truncated or mixed')
        points=index.db.execute('SELECT SUM(gt) FROM samples WHERE role=?',('test',)).fetchone()[0]
        require(summary['points']==points,'Test reference point count differs')
    finally:index.close()
    meta=read(artifact_root(config,model)/'stages/quality/best.json');require(summary['weights_sha256']==meta['weights_sha256'],'Evaluation did not use the final quality-stage weights')
    return {'model':model,'test_people':summary['evaluated_people'],'test_points':points,'run':run.name,'gpa8_independent_test_in_this_pool':False}

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['config','data','teachers','teacher','stage','calibration','evaluation']);p.add_argument('--model',choices=['flash','max']);p.add_argument('--stage',choices=list(EPOCHS));p.add_argument('--teacher');args=p.parse_args(argv)
    try:
        config=configuration(ROOT/'config.json')
        with exclusive(workspace(config,'locks/gpu.lock')):
            check_config(config)
            if args.kind in ('stage','calibration','evaluation'):require(args.model is not None,'Provide --model')
            if args.kind=='stage':require(args.stage is not None,'Provide --stage')
            if args.kind=='teacher':require(args.teacher is not None,'Provide --teacher')
            value=check_config(config) if args.kind=='config' else check_data(config) if args.kind=='data' else check_teachers(config,args.teacher if args.kind=='teacher' else None) if args.kind in ('teachers','teacher') else check_stage(config,args.model,args.stage) if args.kind=='stage' else check_calibration(config,args.model) if args.kind=='calibration' else check_evaluation(config,args.model)
        print(json.dumps({'state':'passed','check':args.kind,**value},ensure_ascii=False,allow_nan=False),flush=True);return 0
    except Exception as error:print('FULL CHECK FAILED:',clean(error),file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())
