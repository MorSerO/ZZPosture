"""Measure rolling saves on tiny networks and estimate full-size tensor storage."""
import hashlib,json,math,os,sys
from pathlib import Path
from unittest.mock import patch
import torch
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';sys.path.insert(0,str(TRAIN/'code'))
from pose69train.models import build_model,MAE,optimizer_for
from pose69train.checkpoints import save_best,save_resume,load_resume,paths,tensor_bytes
from pose69train.storage import Budget,atomic_file
from pose69train.common import read,save,sha,artifact_root
import pose69train.checkpoints as checkpoint_module

STAGES=('pretrain','warmup','distill','finetune','quality')
def set_stage(model,stage):
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('quality.') if stage=='quality' else not name.startswith('quality.'))
    return MAE(model,True) if stage=='pretrain' else model

def estimate_full(variant):
    with torch.device('meta'):
        model=build_model(variant);weight=tensor_bytes(model.state_dict());phases={};best_count=0;previous_resume=0
        for stage in STAGES:
            for name,p in model.named_parameters():p.requires_grad_(name.startswith('quality.') if stage=='quality' else not name.startswith('quality.'))
            module=MAE(model) if stage=='pretrain' else model
            extra=tensor_bytes({k:v for k,v in module.state_dict().items() if not k.startswith('student.')}) if stage=='pretrain' else 0
            trainable=[p for p in module.parameters() if p.requires_grad]
            # Canonical weights + optional MAE decoder + two FP32 Adam moments + step scalars.
            resume=weight+extra+sum(p.numel() for p in trainable)*8+len(trainable)*4+1024**2
            best_count+=1
            same_stage_peak=best_count*weight+2*resume
            transition_peak=(best_count-1)*weight+previous_resume+resume
            peak=max(same_stage_peak,transition_peak,best_count*weight+resume+weight)
            phases[stage]={'best_weights_retained':best_count,'canonical_weight_bytes':weight,'resume_bytes_estimate':resume,
                'steady_checkpoint_bytes_estimate':best_count*weight+resume,'two_resume_versions_peak_bytes_estimate':peak,
                'same_stage_resume_replacement_peak_bytes_estimate':same_stage_peak,'stage_transition_peak_bytes_estimate':transition_peak,
                'write_reservation_bytes_estimate':int(resume*1.03)+16*1024**2,
                'not_a_measured_full_gpu_checkpoint':True}
            previous_resume=resume
    return {'weight_bytes':weight,'phases':phases,'max_checkpoint_only_peak_bytes_estimate':max(p['two_resume_versions_peak_bytes_estimate'] for p in phases.values()),
        'final_five_best_plus_quality_resume_bytes_estimate':phases['quality']['steady_checkpoint_bytes_estimate'],
        'one_export_zip_additional_bytes_estimate':weight,'optimizer_master_copy_not_duplicated_in_serialized_cpu_adam_state':True}

def probe(variant,folder):
    config=read(TRAIN/'full_training_config.json');config.update(workspace=str(folder/'work'),workspace_limit_gib=1,minimum_free_gib=0)
    Path(config['workspace']).mkdir(parents=True);budget=Budget(config);model=build_model(variant,True);torch.set_num_threads(2)
    observations=[];peak={'bytes':0,'weight_files':0};step=0
    def observed_atomic(b,path,estimate,writer):
        def wrapped(temp):
            writer(temp)
            files=[p for p in artifact_root(config,variant,True).rglob('*') if p.is_file()]
            n=sum(p.stat().st_size for p in files);k=sum(p.name.endswith(('.pt','.safetensors','.pt.writing','.safetensors.writing')) for p in files)
            peak['bytes']=max(peak['bytes'],n);peak['weight_files']=max(peak['weight_files'],k)
        return atomic_file(b,path,estimate,wrapped)
    with patch.object(checkpoint_module,'atomic_file',observed_atomic):
        for stage in STAGES:
            module=set_stage(model,stage);optimizer=optimizer_for(module,'adamw',.001,.01)
            repeats=20 if stage=='distill' else 3
            for repeat in range(repeats):
                for p in module.parameters():
                    if p.requires_grad:p.grad=torch.full_like(p,.01)
                optimizer.step();optimizer.zero_grad();step+=1
                info={'fixture_only':True,'pose_trained':False,'training_complete':False,'probe_updates':repeat+1}
                save_best(model,config,variant,stage,info,budget,True)
                state={'signature':'isolated-retention-probe','run_id':'retention_probe','epoch':0,'offset':repeat+1,
                       'global_step':step,'best_score':0.,'fixture_only':True}
                save_resume(model,optimizer,module,state,config,variant,stage,budget,True)
                files=list(artifact_root(config,variant,True).rglob('*'))
                observations.append({'stage':stage,'save_number':repeat+1,'best_weight_files':sum(p.name=='best.safetensors' for p in files),
                    'full_resume_files':sum(p.name=='last.pt' for p in files),'temporary_files_after_save':sum(p.name.endswith('.writing') for p in files),
                    'artifact_bytes':sum(p.stat().st_size for p in files if p.is_file())})
                assert observations[-1]['full_resume_files']==1 and observations[-1]['temporary_files_after_save']==0
            assert observations[-1]['best_weight_files']==STAGES.index(stage)+1
    data=load_resume(config,variant,'quality',True,'isolated-retention-probe');assert data['global_step']==step
    _,_,last=paths(config,variant,'quality',True);before=sha(last)
    def failing_writer(path):path.write_bytes(b'incomplete');raise OSError('Synthetic interrupted write')
    try:atomic_file(budget,last,1024**2,failing_writer)
    except OSError:pass
    else:raise AssertionError('Failure injection did not occur')
    assert sha(last)==before and not last.with_name(last.name+'.writing').exists()
    return {'model':variant,'tiny_only':True,'successful_save_cycles':len(observations),'recovery_checkpoint_loadable':True,
       'one_full_resume_after_each_save':True,'five_stage_best_weights_retained':observations[-1]['best_weight_files'],
       'temporary_peak_artifact_bytes':peak['bytes'],'temporary_peak_weight_file_count':peak['weight_files'],
       'writer_failure_preserved_last_checkpoint':True,'observations':observations}

def main():
    for number in range(1,10000):
        folder=BASE/'.cache'/f'checkpoint_retention_{number:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    tests=[]
    for variant in ('flash','max'):
        target=folder/variant;target.mkdir();tests.append(probe(variant,target))
    result={'date':'2026-11-13','state':'passed','scope':'tiny real serialization plus full-size meta tensor-byte estimates',
      'full_gpu_training_executed':False,'previous_user_checkpoints_modified':False,'retention':'one full resume per model and one best weight per stage',
      'atomic_old_and_new_temporarily_coexist':True,'full_size_estimates':{m:estimate_full(m) for m in ('flash','max')},'probes':tests}
    out=BASE/'验收记录/checkpoint_retention_2026-11-13.json';save(out,result)
    print(json.dumps({'state':result['state'],'save_cycles_per_model':[p['successful_save_cycles'] for p in tests],
       'full_size_estimates':result['full_size_estimates'],'gpu_training_run':False},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
