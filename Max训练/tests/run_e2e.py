"""Isolated synthetic tiny end-to-end validation; never produces real model claims."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'.cache';base.mkdir(parents=True,exist_ok=True)
for number in range(1,100000):
    QA=base/f'trainer_e2e_{number:03d}'
    try:QA.mkdir();break
    except FileExistsError:continue
def save(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
config=json.loads((ROOT/'config.json').read_text());config.update(workspace=str((QA/'work').resolve()),workspace_limit_gib=1,minimum_free_gib=0,
    image_workers=2,validation_samples=4,quality_batch=2,save_every_steps=2,log_every_steps=1,coverage_target=.8,calibration_min_reference=2,test_mode=True)
for item in config['models'].values():item.update(batch_size=2,grad_accum=2,eval_batch=2,checkpointing=False,optimizer='adamw')
for stage in config['stages'].values():stage.update(epochs=1)
for stage in config.get('stage_overrides',{}).get('max',{}).values():stage.update(epochs=1)
QA_MAE=QA/'mae_tiny.pth'
config['models']['max'].update(mae_checkpoint=str(QA_MAE.resolve()),mae_checkpoint_sha256=None)
cfg=QA/'config.json';save(cfg,config)
rows=[];n=0
for role,count in [('train',8),('val',4),('quality_train',4),('quality_val',4),('calibration_prob',4),('calibration_set',4),('test',4)]:
    for i in range(count):
        image=Image.new('RGB',(96,128),(30+i*12,80,140));draw=ImageDraw.Draw(image);draw.line([20,20,60,100],fill='white',width=3)
        path=QA/f'{n:04d}.png';image.save(path)
        xy=[[20+(j%7)*7,20+(j//7)*8] for j in range(69)]
        mask=[True]*69
        if role=='train':mask=[j<(17 if i%2==0 else 61) for j in range(69)]
        if role in ('quality_train','quality_val'):mask=[j<61 for j in range(69)]
        rows.append({'sample_id':str(n),'image_key':str(n),'group_id':str(n),'source_family':'synthetic','role':role,
             'image_uri':str(path.resolve()),'width':96,'height':128,'bbox':[8,8,76,112],'keypoints':xy,'reference_mask':mask,'reference_type':'synthetic_reference'})
        n+=1
manifest=QA/'manifest.jsonl';manifest.write_bytes(('\n'.join(json.dumps(r) for r in rows)+'\n').encode())
events=[]
def run(*args,expected=0):
    cmd=[sys.executable,'-B',str(ROOT/'train.py'),'--config',str(cfg),*args]
    result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=180)
    events.append({'args':list(args),'exit':result.returncode});print('E2E',args[0],args[args.index('--model')+1] if '--model' in args else '',result.returncode,flush=True)
    (QA/f'command_{len(events):02d}.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode!=expected:raise AssertionError(result.stdout+result.stderr)
    return result
if not (QA/'work/data/index.sqlite').exists():run('index','--manifest',str(manifest))
sys.path.insert(0,str(ROOT/'code'))
from pose69train.data import Index
index=Index(config);fp=index.fingerprint;plan=json.loads((ROOT/'schemas/teacher_plan.json').read_text())['points']
label_file=QA/'teacher_fixture.jsonl'
with label_file.open('w',encoding='utf-8') as f:
    for sample in rows:
        if sample['role']!='train':continue
        for teacher in sorted({p['primary_teacher'] for p in plan}):
            indices=[p['target_index'] for p in plan if p['primary_teacher']==teacher]
            f.write(json.dumps({'dataset_fingerprint':fp,'teacher':teacher,'sample_id':sample['sample_id'],'target_indices':indices,
                 'xy':[sample['keypoints'][j] for j in indices],'synthetic_fixture':True})+'\n')
run('import-labels','--input',str(label_file))
sys.path.insert(0,str(ROOT/'tests'))
import torch
from test_mae_init import fake_mae_state
from pose69train.models import build_model as _build
_tiny=_build('max',tiny=True);torch.save(fake_mae_state(_tiny.dim,_tiny.layers),QA_MAE);del _tiny
for variant in ['flash','max']:
    common=['--model',variant,'--tiny','--device','cpu']
    if variant=='max':run('warmup',*common,'--init','mae:'+str(QA/'missing_mae.pth'),expected=1)
    for stage in (['pretrain'] if variant=='flash' else [])+['warmup','distill','finetune','quality']:
        if stage=='finetune':
            run(stage,*common,'--replace-stage','--max-updates','1')
            run(stage,*common,'--resume')
        else:run(stage,*common,'--replace-stage')
        current=json.loads((QA/f'work/latest_{variant}.json').read_text())
        if variant=='max' and stage=='warmup':
            init=json.loads((QA/'work'/current['run']/'run.json').read_text())['initialization']
            assert init['source']=='mae' and init['mae_load']['loaded_tensors']==2+2+4*12,init
        assert (QA/'work'/current['run']/'input_performance.json').is_file(),stage
        if stage=='warmup':
            run('predict',*common,'--init','warmup','--image',str(QA/'0000.png'))
            pointer=json.loads((QA/f'work/latest_{variant}.json').read_text());prediction=json.loads((QA/'work'/pointer['run']/'prediction.json').read_text())
            assert all(p['xy'] is None for p in prediction['points'][61:])
            assert all(p['predicted_error_px'] is None for p in prediction['points'])
        if stage=='quality':
            root=QA/'work/artifacts/_test'/variant/'stages'
            quality_info=json.loads((root/'quality/best.json').read_text());locator=json.loads((root/'finetune/best.json').read_text())
            assert quality_info['locator_base_sha']==locator['weights_sha256'],'Feature cache must be bound to actual locator weights'
            run(stage,*common,'--replace-stage')
            repeated=json.loads((QA/f'work/latest_{variant}.json').read_text())
            perf=json.loads((QA/'work'/repeated['run']/'input_performance.json').read_text())
            assert perf['feature_rows_reused']==8 and not perf.get('local_reads',0),'A complete quality feature cache should skip all image reads'
    run('calibrate',*common,'--min-reference','2')
    run('evaluate',*common)
    run('predict',*common,'--image',str(QA/'0000.png'),'--bbox','8','8','76','112')
    pointer=json.loads((QA/f'work/latest_{variant}.json').read_text());prediction=json.loads((QA/'work'/pointer['run']/'prediction.json').read_text())
    for point in prediction['points'][61:]:
        assert point['xy'] is not None and point['predicted_error_px'] is None
        assert point['probability_within_tolerance'] is None and point['calibrated_radius_px'] is None
    run('export',*common)
    if variant=='flash':assert not (QA/'work/artifacts/_test/max').exists(),'Flash run touched max artifacts'
    run('finetune',*common,'--resume',expected=1)
    # Resume must reject a checkpoint belonging to another phase rather than silently changing it.
save(QA/'e2e_result.json',{'state':'passed','commands':events,'synthetic_only':True,'real_4090d_training_verified':False,'production_artifacts_created':False})
print('ALL TINY E2E COMMANDS PASSED',flush=True)
