from __future__ import annotations
from contextlib import nullcontext
import importlib
from importlib import metadata
import os
import platform
import sys
from .io_utils import ROOT

VERSIONS={'numpy':'1.26.4','Pillow':'11.3.0','scipy':'1.15.3','matplotlib':'3.10.3','pycocotools':'2.0.11',
          'torch':'2.9.1','torchvision':'0.24.1','transformers':'5.12.0','accelerate':'1.15.0',
          'huggingface-hub':'1.5.0','safetensors':'0.8.0','tokenizers':'0.22.2'}

def configure_cache():
    base=ROOT/'.cache';base.mkdir(exist_ok=True)
    for key,child in [('HF_HOME','huggingface'),('MPLCONFIGDIR','matplotlib'),('TORCH_HOME','torch'),('TMPDIR','tmp')]:
        folder=base/child;folder.mkdir(exist_ok=True);os.environ[key]=str(folder)
    for key,value in {'HF_HUB_DISABLE_TELEMETRY':'1','DO_NOT_TRACK':'1','HF_HUB_DISABLE_XET':'1',
                      'HF_XET_CHUNK_CACHE_SIZE_BYTES':'0','TOKENIZERS_PARALLELISM':'false','PYTHONUTF8':'1'}.items():os.environ[key]=value

def dependencies(check_imports=True):
    problems=[];versions={}
    for name,expected in VERSIONS.items():
        try:
            actual=metadata.version(name);versions[name]=actual
            if actual.split('+')[0]!=expected:problems.append(f'{name}: expected {expected}, found {actual}')
        except metadata.PackageNotFoundError:problems.append(name+': not installed')
    if not (3,10)<=sys.version_info[:2]<=(3,12):problems.append('Use Python 3.10, 3.11 or 3.12')
    if not problems and check_imports:
        for name in ['numpy','PIL','scipy','matplotlib','pycocotools.coco','torch','torchvision','transformers','accelerate','safetensors','huggingface_hub']:
            try:importlib.import_module(name)
            except Exception as error:problems.append(name+': '+type(error).__name__+' '+str(error))
    if problems:raise RuntimeError('Dependency check failed:\n'+'\n'.join(problems)+'\nRun bash setup_env.sh in this experiment folder.')
    return versions

def attention_context(torch,fused_only=True):
    if not fused_only:return nullcontext()
    from torch.nn.attention import sdpa_kernel,SDPBackend
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.CUDNN_ATTENTION])

def gpu_check(config,probe=True):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable; this experiment does not fall back to CPU')
    if torch.version.cuda!='12.8':raise RuntimeError('Expected the CUDA12.8 PyTorch wheel from setup_env.sh; found '+str(torch.version.cuda))
    if config['dtype']=='bfloat16' and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported; explicitly choose float16 in a separate configuration')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(config.get('cpu_threads',4))
    device=torch.cuda.current_device();properties=torch.cuda.get_device_properties(device)
    free,total=torch.cuda.mem_get_info(device)
    result={'python':platform.python_version(),'packages':dependencies(False),'torch_cuda':torch.version.cuda,
            'gpu_name':properties.name,'compute_capability':list(torch.cuda.get_device_capability(device)),
            'total_vram_MiB':total/1024**2,'free_vram_MiB':free/1024**2,'tf32':False,
            'sdpa_fused_only':config.get('sdpa_fused_only',True),'dtype':config['dtype']}
    if probe:
        dtype=getattr(torch,config['dtype']);times=[]
        try:
            with torch.inference_mode(),attention_context(torch,config.get('sdpa_fused_only',True)):
                for kv_heads in [32,16]:
                    q=torch.randn(1,32,3081,76,device='cuda',dtype=dtype)
                    k=torch.randn(1,kv_heads,3081,76,device='cuda',dtype=dtype);v=torch.randn_like(k)
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    start.record();out=torch.nn.functional.scaled_dot_product_attention(q,k,v,enable_gqa=kv_heads!=32)
                    end.record();torch.cuda.synchronize()
                    if not torch.isfinite(out).all().item():raise RuntimeError('Non-finite CUDA attention result')
                    times.append({'query_heads':32,'kv_heads':kv_heads,'tokens':3081,'head_dim':76,'cuda_ms':start.elapsed_time(end)})
                    del q,k,v,out
        except Exception as error:
            raise RuntimeError('The exact 5B SDPA probe failed before loading weights. Check the CUDA PyTorch installation; no model-size/CPU fallback was used. '+str(error)) from error
        if any(v['cuda_ms']<=0 for v in times):raise RuntimeError('Empty CUDA execution evidence')
        result['attention_probe']=times
        torch.cuda.empty_cache()
    return result

def summarize_profile(events):
    heavy=[];kernels=[]
    for event in events:
        name=str(getattr(event,'name',getattr(event,'key','')))
        duration=getattr(event,'device_time_total',None)
        if duration is None:duration=getattr(event,'cuda_time_total',0)
        duration=float(duration or 0)
        kind=str(getattr(event,'device_type',''))
        if any(token in name.lower() for token in ['aten::linear','aten::mm','aten::matmul','aten::convolution','scaled_dot_product']) and duration>0:
            heavy.append({'op':name,'device_time_us':duration})
        if 'CUDA' in kind and getattr(event,'time_range',None):
            kernels.append({'kernel':name,'duration_us':float(event.time_range.elapsed_us())})
    if not heavy or not kernels:raise RuntimeError('CUDA profiling is empty or has no heavy operations; run cannot be accepted as a GPU benchmark')
    return {'state':'passed','cuda_heavy_ops':heavy,'cuda_kernel_count':len(kernels),'cuda_kernel_examples':kernels[:30],
            'trace_format':'sanitized operation durations only'}
