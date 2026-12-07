from __future__ import annotations
import os,random,shutil
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from .common import artifact_root,digest,read,save,sha,workspace
from .storage import atomic_file

POSE_STAGES=('warmup','distill','finetune')
PARENTS={'pretrain':None,'warmup':'pretrain','distill':'warmup','finetune':'distill','quality':'finetune'}
def cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(cpu_tree(v) for v in value)
    return value
def tensor_bytes(value):
    if torch.is_tensor(value):return value.numel()*value.element_size()
    if isinstance(value,dict):return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value,(list,tuple)):return sum(tensor_bytes(v) for v in value)
    return 0
def paths(config,variant,stage,tiny=False):
    base=artifact_root(config,variant,tiny)
    return base/'stages'/stage/'best.safetensors',base/'stages'/stage/'best.json',base/'resume/last.pt'
def resolve_weights(config,variant,choice,stage=None,tiny=False):
    if choice=='scratch':return None,None
    if choice in ('auto',None):
        choice=PARENTS.get(stage)
        if choice is None:return None,None
    source=Path(choice)
    if choice in ('pretrain','warmup','distill','finetune','quality'):source,_,_=paths(config,variant,choice,tiny)
    elif not source.is_absolute():source=Path(config['workspace'])/source
    metadata=source.with_suffix('.json')
    if source.name=='best.safetensors':metadata=source.with_name('best.json')
    if not source.is_file() or not metadata.is_file():raise ValueError('Initialization missing: '+str(source)+'; use an explicit completed stage/path or --init scratch')
    info=read(metadata)
    if info['weights_sha256']!=sha(source):raise ValueError('Initialization weight digest differs')
    if info['model']!=variant or bool(info.get('tiny'))!=tiny:raise ValueError('Weight version/test profile mismatch')
    return source,info
def load_weights(model,path):model.load_state_dict(load_file(str(path),device='cpu'),strict=True)

def save_best(model,config,variant,stage,info,budget,tiny=False):
    weight,metadata,_=paths(config,variant,stage,tiny)
    state={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    atomic_file(budget,weight,int(tensor_bytes(state)*1.02)+8*1024**2,
                lambda p:save_file(state,str(p),metadata={'model':variant,'stage':stage,'format':'pose69train-v1'}))
    data={**info,'model':variant,'stage':stage,'tiny':tiny,'weights_sha256':sha(weight)}
    save(metadata,data);return data


def preserve_validation_baseline(config,variant,stage,budget,tiny=False):
    weight,metadata,_=paths(config,variant,stage,tiny)
    if not (weight.exists() or metadata.exists()):
        return None
    if not (weight.is_file() and metadata.is_file()):
        raise ValueError('The previous best weights and metadata must be a complete pair before changing validation.')
    original=read(metadata)
    if sha(weight)!=original.get('weights_sha256'):
        raise ValueError('The previous best weight digest failed. Keep the existing files for recovery.')
    folder=artifact_root(config,variant,tiny)/'validation_baselines'/stage/digest(original)[:20]
    folder.mkdir(parents=True,exist_ok=True)
    archived_weight,archived_meta=folder/weight.name,folder/metadata.name
    if not archived_weight.is_file():
        try:os.link(weight,archived_weight)
        except OSError:
            atomic_file(budget,archived_weight,weight.stat().st_size+4096,lambda tmp:shutil.copyfile(weight,tmp))
    if sha(archived_weight)!=original['weights_sha256']:
        raise ValueError('Archived validation baseline weight digest differs.')
    if archived_meta.is_file() and read(archived_meta)!=original:
        raise ValueError('Archived validation baseline metadata differs.')
    save(archived_meta,original)
    return folder

def rng_state():
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])],
            'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(state):
    random.setstate(state['python']);n=state['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda'])
def save_resume(model,optimizer,training_module,state,config,variant,stage,budget,tiny=False):
    _,_,target=paths(config,variant,stage,tiny)
    opt=optimizer.state_dict();extra={}
    if stage=='pretrain':extra={k:v for k,v in training_module.state_dict().items() if not k.startswith('student.')}
    payload={**state,'model':variant,'stage':stage,'tiny':tiny,'student':model.state_dict(),
             'extra':extra,'optimizer':opt,'rng':rng_state()}
    estimate=int(tensor_bytes(payload)*1.03)+16*1024**2
    def writer(path):torch.save(cpu_tree(payload),path)
    atomic_file(budget,target,estimate,writer)
    save(target.with_suffix('.json'),{'model':variant,'stage':stage,'run':state['run_id'],'epoch':state['epoch'],
          'offset':state['offset'],'global_step':state['global_step'],'phase':state.get('phase','training'),
          'bytes':target.stat().st_size,'sha256':sha(target)})
    return target

def load_resume(config,variant,stage,tiny,signature):
    _,_,path=paths(config,variant,stage,tiny);receipt=path.with_suffix('.json')
    if not path.exists() or not receipt.exists():raise ValueError('No complete recovery checkpoint')
    if sha(path)!=read(receipt)['sha256']:raise ValueError('Recovery checkpoint integrity failed')
    state=torch.load(path,map_location='cpu',weights_only=True,mmap=False)
    if state['model']!=variant or state['stage']!=stage or state['tiny']!=tiny or (signature is not None and state['signature']!=signature):
        raise ValueError('Recovery model/stage/data/code/settings differ; keep the old checkpoint and start a new run explicitly')
    return state
