"""Initialise the max encoder from a public MAE ViT checkpoint (timm-style key names).

The max v2 backbone has the ViT-L/16 shape (1024 wide, 24 layers, 16 heads, patch 16).
Each AttentionBlock matches a pre-norm timm ViT block once its two LayerScale vectors are
set to 1, and the fixed 2D sine-cosine position embedding uses the same frequencies and
[sin x, cos x, sin y, cos y] layout as MAE. The MAE class token, learned decoder and
reconstruction head are not used. Pose decoder, heatmap/offset heads and the quality head
keep their fresh initialisation.
"""
from __future__ import annotations
from pathlib import Path
import torch
from .common import ROOT,sha

BLOCK_KEYS=(('norm1.weight','norm1.weight'),('norm1.bias','norm1.bias'),
            ('attn.qkv.weight','qkv.weight'),('attn.qkv.bias','qkv.bias'),
            ('attn.proj.weight','project.weight'),('attn.proj.bias','project.bias'),
            ('norm2.weight','norm2.weight'),('norm2.bias','norm2.bias'),
            ('mlp.fc1.weight','ffn.0.weight'),('mlp.fc1.bias','ffn.0.bias'),
            ('mlp.fc2.weight','ffn.2.weight'),('mlp.fc2.bias','ffn.2.bias'))

def wanted(config,variant,stage,choice):
    """True when this launch should start from MAE encoder weights."""
    choice=choice or 'auto'
    if choice=='mae' or choice.startswith('mae:'):return True
    return choice=='auto' and config['models'][variant].get(stage+'_init')=='mae'

def checkpoint_path(config,variant,choice):
    choice=choice or 'auto'
    raw=choice[4:] if choice.startswith('mae:') else config['models'][variant].get('mae_checkpoint')
    if not raw:raise ValueError('No MAE checkpoint configured; set models.'+variant+'.mae_checkpoint or pass --init mae:PATH')
    path=Path(raw)
    if not path.is_absolute():path=ROOT/path
    if not path.is_file():raise ValueError('MAE checkpoint missing: '+str(path)+' (download it before starting this stage)')
    return path

def resolve(config,variant,choice,stage,tiny,protocol):
    path=checkpoint_path(config,variant,choice);digest=sha(path)
    expected=config['models'][variant].get('mae_checkpoint_sha256')
    if expected and not choice.startswith('mae:') and digest!=expected:
        raise ValueError('MAE checkpoint SHA-256 differs from models.'+variant+'.mae_checkpoint_sha256')
    info={'model':variant,'tiny':tiny,'stage':'mae-pretrained','source':'mae','file':path.name,'weights_sha256':digest,
          'protocol':protocol,'pose_trained':False,'training_complete':True,'supervised_counts':[0]*69,'initialized_for':stage}
    return path,info

def mapped_state(model,raw):
    """Translate a timm/MAE state dict into Pose69Transformer encoder keys with shape checks."""
    state=raw.get('model',raw) if isinstance(raw,dict) else raw
    pairs=[('patch_embed.proj.weight','patch_embedding.weight'),('patch_embed.proj.bias','patch_embedding.bias'),
           ('norm.weight','readout_norm.weight'),('norm.bias','readout_norm.bias')]
    for i in range(len(model.blocks)):
        pairs+=[(f'blocks.{i}.{src}',f'blocks.{i}.{dst}') for src,dst in BLOCK_KEYS]
    extra=sorted({k.split('.')[1] for k in state if k.startswith('blocks.')}-{str(i) for i in range(len(model.blocks))})
    if extra:raise ValueError(f'MAE checkpoint has {len(model.blocks)+len(extra)} or more blocks; model has {len(model.blocks)}')
    own=model.state_dict();mapped={}
    for src,dst in pairs:
        if src not in state:raise ValueError('MAE checkpoint lacks '+src)
        value=state[src]
        if tuple(value.shape)!=tuple(own[dst].shape):
            raise ValueError(f'Shape mismatch {src} {tuple(value.shape)} -> {dst} {tuple(own[dst].shape)}')
        mapped[dst]=value.detach().to(own[dst].dtype)
    return mapped

def load_encoder(model,path):
    raw=torch.load(str(path),map_location='cpu',weights_only=True)
    mapped=mapped_state(model,raw)
    missing,unexpected=model.load_state_dict(mapped,strict=False)
    if unexpected:raise ValueError('Unexpected MAE keys: '+', '.join(unexpected[:5]))
    encoder=[k for k in missing if k.startswith(('patch_embedding.','readout_norm.')) or
             (k.startswith('blocks.') and not k.endswith(('scale1','scale2')))]
    if encoder:raise ValueError('Encoder weights left unloaded: '+', '.join(encoder[:5]))
    with torch.no_grad():
        for block in model.blocks:block.scale1.fill_(1.);block.scale2.fill_(1.)
    return {'loaded_tensors':len(mapped),'loaded_parameters':int(sum(v.numel() for v in mapped.values())),
            'layer_scale':'set to 1 to match MAE blocks'}
