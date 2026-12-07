"""Check semantic tensor-shape mapping without fetching pretrained weights."""
import hashlib,json,sys
from pathlib import Path
import torch
from torchvision.models import convnext_small

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'结构原型'))
from custom_pose69 import Flash69

def main():
    if (ROOT/'验收记录/custom_architecture_v0.3.json').exists():
        raise RuntimeError('This CNN initialization probe applies only to archived v0.2; current flash is a Transformer')
    with torch.device('meta'):
        source=convnext_small(weights=None).features
        target=Flash69().backbone
    src=source.state_dict();dst=target.state_dict();mapping=[]
    def pair(s,t):
        a,b=src[s],dst[t]
        assert a.numel()==b.numel(),(s,t)
        assert a.shape==b.shape or a.squeeze().shape==b.squeeze().shape,(s,t)
        mapping.append({'source_features_key':s,'target_backbone_key':t,'source_shape':list(a.shape),
                        'target_shape':list(b.shape),'reshape_required':a.shape!=b.shape})
    for suffix in ['weight','bias']:
        pair('0.0.'+suffix,'stem.0.'+suffix);pair('0.1.'+suffix,'stem.1.norm.'+suffix)
    for stage,depth in enumerate([3,3,27,3]):
        feature_stage=stage*2+1
        for j in range(depth):
            s=f'{feature_stage}.{j}.';t=f'stages.{stage}.{j}.'
            pair(s+'layer_scale',t+'scale')
            for block_name,module_name in [('block.0','spatial'),('block.2','norm.norm'),('block.3','expand'),('block.5','reduce')]:
                for suffix in ['weight','bias']:pair(s+block_name+'.'+suffix,t+module_name+'.'+suffix)
        if stage:
            for suffix in ['weight','bias']:
                pair(f'{stage*2}.0.'+suffix,f'down.{stage-1}.0.norm.'+suffix)
                pair(f'{stage*2}.1.'+suffix,f'down.{stage-1}.1.'+suffix)
    assert {m['target_backbone_key'] for m in mapping}==set(dst)
    assert {m['source_features_key'] for m in mapping}==set(src)
    elements=sum(v.numel() for v in dst.values())
    result={'date':'2026-11-13','state':'tensor_shape_mapping_passed','candidate':'Torchvision ConvNeXt-Small ImageNet feature weights',
       'target':'custom Flash69.backbone','mapped_tensors':len(mapping),'mapped_elements':elements,
       'target_backbone_elements':sum(p.numel() for p in target.parameters()),'backbone_coverage_pct':100,
       'pretrained_weights_downloaded':False,'pretrained_values_loaded':False,'numeric_equivalence_test_performed':False,
       'remaining_work':'Load real checkpoint, apply documented reshapes, and check feature outputs before training',
       'prototype_sha256':hashlib.sha256((ROOT/'结构原型/custom_pose69.py').read_bytes()).hexdigest()}
    for name,obj in [('验收记录/flash_initialization_compatibility.json',result),('配置/flash_initializer_mapping.json',mapping)]:
        path=ROOT/name;path.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
