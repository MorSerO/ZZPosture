"""Verify one architecture family at two scales without full weight storage."""
import hashlib,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'结构原型'))
from custom_pose69 import Flash69,Max69,Pose69Transformer,MODEL_FAMILY_VERSION

def main():
    report={'date':'2026-11-13','version':MODEL_FAMILY_VERSION,'family':'Pose69Transformer','architectures':{},
      'full_weight_allocated':False,'pretrained_checkpoint_loaded':False,'full_model_forward_backward_executed':False,
      'full_model_shape_checks_use_meta':True}
    interface=None;module_classes=None;head_shapes=None
    for name,cls,shape in [('flash',Flash69,(1,3,384,288)),('max',Max69,(1,3,1024,768))]:
        with torch.device('meta'):
            model=cls();output=model(torch.empty(shape))
        assert isinstance(model,Pose69Transformer) and cls.forward is Pose69Transformer.forward
        assert all(p.device.type=='meta' for p in model.parameters()) and model.dim//model.heads==64
        classes={n:type(m).__name__ for n,m in model.named_children()}
        shapes={prefix+'.'+n:list(v.shape) for prefix,m in [('pose_groups',model.pose_groups),('offsets',model.offsets),('quality',model.quality)] for n,v in m.state_dict().items()}
        if interface is None:interface=set(output);module_classes=classes;head_shapes=shapes
        else:assert set(output)==interface and classes==module_classes and shapes==head_shapes
        params=sum(p.numel() for p in model.parameters())
        report['architectures'][name]={'input_nchw':list(shape),'parameters':params,'parameters_M':params/1e6,'parameters_B':params/1e9,
          'hidden_size':model.dim,'layers':model.layers,'heads':model.heads,'head_dim':model.dim//model.heads,
          'patch_size':model.patch,'readouts':list(model.readouts),
          'top_level_module_parameters':{n:sum(p.numel() for p in m.parameters()) for n,m in model.named_children()},
          'output_shapes':{k:list(v.shape) for k,v in output.items()},'parameter_gradient_optimizer_16B_GiB':params*16/1024**3}
        h,w=shape[-2:];assert output['heatmaps'].shape==(1,69,h//4,w//4)
        assert output['offsets'].shape==(1,69,2,h//4,w//4) and output['quality_logits'].shape==(1,69)
        del model,output
    torch.manual_seed(20261113);torch.set_num_threads(2)
    for name,cls in [('flash',Flash69),('max',Max69)]:
        tiny=cls(dim=64,layers=4,heads=1,lateral=32,fused=64,feature_dim=32)
        output=tiny(torch.randn(2,3,64,48));sum(v.square().mean() for v in output.values()).backward()
        grads=[p.grad for p in tiny.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        report['architectures'][name]['tiny_random_cpu_backward']='passed'
    report.update(same_forward_implementation=True,same_top_level_module_types=True,same_pose_offset_quality_head_shapes=True,
      prototype_sha256=hashlib.sha256((ROOT/'结构原型/custom_pose69.py').read_bytes()).hexdigest())
    path=ROOT/f'验收记录/custom_architecture_v{MODEL_FAMILY_VERSION}.json'
    path.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'));print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
