"""Read small official configs and count a 69-channel network on the meta device."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent
def get(url):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request=urllib.request.Request(url,headers={'User-Agent':'pose-training-design-inspection'})
    with opener.open(request,timeout=30) as response:raw=response.read(512*1024+1)
    if len(raw)>512*1024:raise ValueError('Only small metadata is permitted')
    return raw
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def main():
    if (ROOT/'方案归档/v0.1/superseded.json').exists():
        raise RuntimeError('This source-specific v0.1 probe is archived; current custom structure counts use verify_custom_architectures.py')
    repo='facebook/sapiens2-pose-0.8b';info=json.loads(get('https://huggingface.co/api/models/'+repo))
    revision=info['sha'];url='https://huggingface.co/'+repo+'/resolve/'+revision+'/config.json';raw=get(url);cfg=json.loads(raw)
    path=ROOT/'资料/sapiens2_pose_08b_config.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    commit=json.loads(get('https://api.github.com/repos/open-mmlab/mmpose/commits/main'))['sha']
    rtmw_url='https://raw.githubusercontent.com/open-mmlab/mmpose/'+commit+'/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py'
    rtmw_config=get(rtmw_url)
    import torch
    from torch import nn
    from transformers import Sapiens2Config,Sapiens2ForPoseEstimation
    config=Sapiens2Config.from_dict(cfg)
    config.num_labels=69
    target=json.loads((ROOT/'配置/target69_training_schema.json').read_text(encoding='utf-8'))
    config.id2label={i:p['id'] for i,p in enumerate(target['points'])};config.label2id={v:k for k,v in config.id2label.items()}
    config.flip_pairs=[[i,j] for i,j in enumerate(target['flip_indices']) if i<j]
    with torch.device('meta'):
        model=Sapiens2ForPoseEstimation(config)
        max_reliability=nn.Sequential(nn.Linear(1280+32,128),nn.SiLU(),nn.Linear(128,3))
        max_point_id=nn.Embedding(69,32)
        flash_reliability=nn.Sequential(nn.Linear(256+32,128),nn.SiLU(),nn.Linear(128,3))
        flash_point_id=nn.Embedding(69,32)
    count=sum(p.numel() for p in model.parameters());backbone=sum(p.numel() for p in model.model.parameters())
    quality_max=sum(p.numel() for module in [max_reliability,max_point_id] for p in module.parameters())
    quality_flash=sum(p.numel() for module in [flash_reliability,flash_point_id] for p in module.parameters())
    assert all(p.device.type=='meta' for p in model.parameters())
    original=57321208;reduction=(133-69)*(1024*7*7+768*7*7+2)
    flash_reference=original-reduction
    result={'date':'2026-11-13','status':'architecture_count_not_trained_model','weight_downloaded':False,'forward_or_backward_executed':False,
      'max':{'architecture':'Sapiens2-0.8B backbone and native upsampling head with 69 channels',
             'input_hw':[1024,768],'base_parameters':count,'backbone_parameters':backbone,'pose_head_parameters':count-backbone,
             'reliability_branch_budget_parameters':quality_max,'planned_parameters_including_branch':count+quality_max,
             'count_method':'Instantiated fixed-config PyTorch graph on meta; no storage or checkpoint loaded',
             'train_memory_16_bytes_per_parameter_GiB':(count+quality_max)*16/1024**3,
             'memory_note':'Illustrative parameter/gradient/optimizer budget; activations and workspace are extra; not a measured VRAM peak'},
      'flash':{'architecture':'CSPNeXt-L + CSPNeXtPAFPN + RTMWHead69','input_hw':[384,288],
               'reference_133_float_elements':original,'per_removed_output_channel_elements':87810,
               'reference_69_float_elements':flash_reference,'reliability_branch_budget_parameters':quality_flash,
               'reference_elements_including_branch':flash_reference+quality_flash,
               'count_method':'Analytical replacement of the two output convolutions in the sealed RTMW-L384 ONNX; training graph not instantiated',
               'target_parameters_M':52,'exact_trainable_parameter_count_pending':True},
      'source_config':{'repo_id':repo,'revision':revision,'url':url,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)},
      'rtmw_source':{'repository':'open-mmlab/mmpose','commit':commit,'config_url':rtmw_url,'config_sha256':hashlib.sha256(rtmw_config).hexdigest()},
      'transformers_version':'5.12.0','training_adapter_required':True,
      'max_loss_note':'The installed native labels argument raises NotImplementedError; compute masked loss on outputs.heatmaps in a custom wrapper'}
    save(ROOT/'验收记录/architecture_counts.json',result)
    save(ROOT/'资料/architecture_sources.json',{'date':'2026-11-13','max_config':result['source_config'],'rtmw':result['rtmw_source'],
       'max_reference_model_card':'https://huggingface.co/facebook/sapiens2-pose-0.8b',
       'sapiens2_api':'https://huggingface.co/docs/transformers/v5.12.0/en/model_doc/sapiens2',
       'sapiens2_license':'https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md',
       'weights_downloaded':False,'new_dataset_downloaded':False})
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
