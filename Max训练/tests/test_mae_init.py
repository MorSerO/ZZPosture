"""Checks for max v2 shape and MAE ViT encoder initialisation; uses synthetic weights only."""
import sys,tempfile,unittest
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.models import build_model
from pose69train.backbone import position_embedding
from pose69train.engine import hw_for
from pose69train import mae_init

def fake_mae_state(dim,layers,mlp=4,patch=16,extra_blocks=0,generator=None):
    """timm/MAE key names with random values, plus keys MAE checkpoints carry but we ignore."""
    r=lambda *s:torch.randn(*s,generator=generator)*.05
    s={'patch_embed.proj.weight':r(dim,3,patch,patch),'patch_embed.proj.bias':r(dim),'cls_token':r(1,1,dim),
       'pos_embed':r(1,197,dim),'norm.weight':1+r(dim),'norm.bias':r(dim),'decoder_embed.weight':r(8,dim)}
    for i in range(layers+extra_blocks):
        p=f'blocks.{i}.'
        s.update({p+'norm1.weight':1+r(dim),p+'norm1.bias':r(dim),p+'attn.qkv.weight':r(3*dim,dim),p+'attn.qkv.bias':r(3*dim),
                  p+'attn.proj.weight':r(dim,dim),p+'attn.proj.bias':r(dim),p+'norm2.weight':1+r(dim),p+'norm2.bias':r(dim),
                  p+'mlp.fc1.weight':r(mlp*dim,dim),p+'mlp.fc1.bias':r(mlp*dim),p+'mlp.fc2.weight':r(dim,mlp*dim),p+'mlp.fc2.bias':r(dim)})
    return {'model':s}

def reference_encoder(state,x,heads,eps):
    """Plain pre-norm ViT forward written from the MAE/timm block definition."""
    s=state['model'];tok=F.conv2d(x,s['patch_embed.proj.weight'],s['patch_embed.proj.bias'],stride=16)
    b,d,h,w=tok.shape;tok=tok.flatten(2).transpose(1,2)+position_embedding(h,w,d,tok.device,tok.dtype)[None]
    i=0
    while f'blocks.{i}.norm1.weight' in s:
        p=f'blocks.{i}.';y=F.layer_norm(tok,(d,),s[p+'norm1.weight'],s[p+'norm1.bias'],eps)
        qkv=F.linear(y,s[p+'attn.qkv.weight'],s[p+'attn.qkv.bias']).reshape(b,-1,3,heads,d//heads).permute(2,0,3,1,4)
        att=(qkv[0]@qkv[1].transpose(-2,-1))*(d//heads)**-.5
        y=(att.softmax(-1)@qkv[2]).transpose(1,2).reshape(b,-1,d)
        tok=tok+F.linear(y,s[p+'attn.proj.weight'],s[p+'attn.proj.bias'])
        y=F.layer_norm(tok,(d,),s[p+'norm2.weight'],s[p+'norm2.bias'],eps)
        tok=tok+F.linear(F.gelu(F.linear(y,s[p+'mlp.fc1.weight'],s[p+'mlp.fc1.bias'])),s[p+'mlp.fc2.weight'],s[p+'mlp.fc2.bias'])
        i+=1
    return tok

class MaxV2(unittest.TestCase):
    def test_full_size_shape(self):
        with torch.device('meta'):
            model=build_model('max');h,w=hw_for('max',False);out=model(torch.zeros(1,3,h,w))
        self.assertEqual(sum(p.numel() for p in model.parameters()),312748531)
        self.assertEqual((h,w),(512,384))
        self.assertEqual((model.dim,model.layers,model.blocks[0].heads),(1024,24,16))
        self.assertEqual(tuple(out['heatmaps'].shape),(1,69,128,96))
        self.assertEqual(tuple(out['offsets'].shape),(1,69,2,128,96))

    def test_full_size_mae_vit_large_keys_map(self):
        with torch.device('meta'):
            model=build_model('max');state=fake_mae_state(1024,24)
        mapped=mae_init.mapped_state(model,state)
        self.assertEqual(len(mapped),2+2+24*12)
        self.assertEqual(sum(v.numel() for v in mapped.values()),sum(p.numel() for n,p in model.named_parameters()
                         if n.startswith(('patch_embedding.','readout_norm.')) or (n.startswith('blocks.') and not n.endswith(('scale1','scale2')))))

    def test_wrong_depth_and_width_rejected(self):
        with torch.device('meta'):
            model=build_model('max')
            deeper=fake_mae_state(1024,24,extra_blocks=1);wider=fake_mae_state(1280,24)
        with self.assertRaises(ValueError):mae_init.mapped_state(model,deeper)
        with self.assertRaises(ValueError):mae_init.mapped_state(model,wider)

    def test_tiny_encoder_matches_reference_vit(self):
        g=torch.Generator().manual_seed(7);model=build_model('max',tiny=True).eval()
        state=fake_mae_state(model.dim,model.layers,generator=g)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mae.pth';torch.save(state,path)
            info=mae_init.load_encoder(model,path)
        self.assertEqual(info['loaded_tensors'],2+2+model.layers*12)
        for block in model.blocks:
            self.assertTrue(torch.all(block.scale1==1) and torch.all(block.scale2==1))
        x=torch.randn(2,3,64,48,generator=g)
        with torch.no_grad():
            fmap=model.patch_embedding(x);b,d,h,w=fmap.shape
            tok=fmap.flatten(2).transpose(1,2)+position_embedding(h,w,d,fmap.device,fmap.dtype)[None]
            for block in model.blocks:tok=block(tok)
            ref=reference_encoder(state,x,model.blocks[0].heads,model.blocks[0].norm1.eps)
        torch.testing.assert_close(tok,ref,rtol=1e-4,atol=1e-5)

    def test_unloaded_heads_keep_fresh_init(self):
        torch.manual_seed(3);model=build_model('max',tiny=True);before=model.pose_groups[0].weight.clone()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mae.pth';torch.save(fake_mae_state(model.dim,model.layers),path)
            mae_init.load_encoder(model,path)
        torch.testing.assert_close(model.pose_groups[0].weight,before)

    def test_init_choice_and_config(self):
        import json
        for name in ('config.json','full_training_config.json'):
            config=json.loads((ROOT/name).read_text(encoding='utf-8-sig'))
            self.assertTrue(mae_init.wanted(config,'max','warmup','auto'))
            self.assertFalse(mae_init.wanted(config,'max','distill','auto'))
            self.assertFalse(mae_init.wanted(config,'flash','warmup','auto'))
            self.assertTrue(mae_init.wanted(config,'flash','warmup','mae:x.pth'))
            self.assertEqual(config['models']['max']['optimizer'],'adamw')
            self.assertEqual({k:v['epochs'] for k,v in config['stage_overrides']['max'].items()},{'warmup':3,'distill':16,'finetune':8})

if __name__=='__main__':unittest.main(verbosity=2)
