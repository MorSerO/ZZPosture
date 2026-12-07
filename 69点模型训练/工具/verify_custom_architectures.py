"""Count the actual custom prototypes on meta and sanity-check tiny variants."""
import hashlib,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'结构原型'))
from custom_pose69 import Flash69,Max69

def main():
    if (ROOT/'验收记录/custom_architecture_v0.3.json').exists():
        from verify_family_architecture import main as verify_family
        return verify_family()
    report={'date':'2026-11-13','version':'0.2','architectures':{},'full_weight_allocated':False,'pretrained_checkpoint_loaded':False,
            'full_model_forward_backward_executed':False,'full_model_shape_checks_use_meta':True}
    for name,cls,shape in [('flash',Flash69,(1,3,384,288)),('max',Max69,(1,3,1024,768))]:
        with torch.device('meta'):
            model=cls();output=model(torch.empty(shape))
        assert all(p.device.type=='meta' for p in model.parameters())
        params=sum(p.numel() for p in model.parameters())
        components={child:sum(p.numel() for p in module.parameters()) for child,module in model.named_children()}
        report['architectures'][name]={'input_nchw':list(shape),'parameters':params,'parameters_M':params/1e6,
            'parameters_B':params/1e9,'top_level_module_parameters':components,
            'direct_root_parameters':sum(p.numel() for p in model.parameters(recurse=False)),
            'output_shapes':{k:list(v.shape) for k,v in output.items()},
            'parameter_gradient_optimizer_16B_GiB':params*16/1024**3}
        if name=='flash':assert output['simcc_x'].shape==(1,69,576) and output['simcc_y'].shape==(1,69,768)
        else:assert output['heatmaps'].shape==(1,69,256,192) and output['offsets'].shape==(1,69,2,256,192)
        del model,output
    # These variants only verify differentiable wiring, not the full-size training budget.
    torch.manual_seed(20261113);torch.set_num_threads(2)
    tiny=[('flash',Flash69(input_hw=(64,48),widths=(16,32,64,128),depths=(1,1,1,1),neck_dim=32,token_dim=64,token_heads=4)),
          ('max',Max69(dim=64,layers=4,heads=4,readouts=(0,1,2,3),lateral=32,fused=64,feature_dim=32))]
    for name,model in tiny:
        out=model(torch.randn(2,3,64,48))
        loss=sum(v.float().square().mean() for v in out.values());loss.backward()
        gradients=[p.grad for p in model.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert any(g.abs().sum()>0 for g in gradients)
        report['architectures'][name]['tiny_random_cpu_backward']='passed'
    report['prototype_sha256']=hashlib.sha256((ROOT/'结构原型/custom_pose69.py').read_bytes()).hexdigest()
    path=ROOT/'验收记录/custom_architecture_v0.2.json';path.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
