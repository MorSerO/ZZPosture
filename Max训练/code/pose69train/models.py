from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .backbone import Pose69Transformer,AttentionBlock,position_embedding

# max v2: ViT-L/16 shape (1024 wide, 24 layers, 16 heads) so MAE ViT-L/16 encoder weights load directly.
PRESETS={'flash':{'dim':512,'layers':16},'max':{'dim':1024,'layers':24}}

class ResidualQualityHead(nn.Module):
    def __init__(self,dim=256):
        super().__init__();self.point_id=nn.Parameter(torch.zeros(1,69,32))
        self.mlp=nn.Sequential(nn.Linear(dim+32,128),nn.SiLU(),nn.Linear(128,4))
        self.last_features=None
    def forward(self,tokens):
        self.last_features=tokens.detach()
        z=self.mlp(torch.cat([tokens,self.point_id.expand(tokens.shape[0],-1,-1)],dim=-1))
        mean=F.softplus(z[...,0])+1e-6;q50=F.softplus(z[...,1])+1e-6
        return {'error_mean_norm':mean,'error_q50_norm':q50,'error_q95_norm':q50+F.softplus(z[...,2]),'quality_logits':z[...,3]}

def build_model(name,tiny=False):
    if name not in PRESETS:raise ValueError('Choose flash or max')
    args={'dim':64,'layers':4,'lateral':32,'fused':64,'feature_dim':32} if tiny else PRESETS[name]
    model=Pose69Transformer(**args);model.quality=ResidualQualityHead(32 if tiny else 256)
    return model

class MAE(nn.Module):
    """Rectangular masked-image pretraining; encode only visible patch tokens."""
    def __init__(self,student,tiny=False):
        super().__init__();self.student=student
        d=64 if tiny else 256;layers=1 if tiny else 4
        self.to_decoder=nn.Linear(student.dim,d);self.mask_token=nn.Parameter(torch.zeros(1,1,d))
        self.decoder=nn.ModuleList([AttentionBlock(d,max(1,d//64)) for _ in range(layers)])
        self.decoder_norm=nn.LayerNorm(d);self.reconstruct=nn.Linear(d,student.patch**2*3)
        self.mask_ratio=.75
        for n,p in student.named_parameters():
            p.requires_grad_(n.startswith(('patch_embedding.','blocks.','readout_norm.')))
    def patchify(self,x):
        b,c,h,w=x.shape;p=self.student.patch
        return x.reshape(b,c,h//p,p,w//p,p).permute(0,2,4,3,5,1).reshape(b,(h//p)*(w//p),p*p*c)
    def forward(self,x):
        fmap=self.student.patch_embedding(x);b,d,h,w=fmap.shape;n=h*w
        tokens=fmap.flatten(2).transpose(1,2)+position_embedding(h,w,d,fmap.device,fmap.dtype)[None]
        keep=max(1,int(n*(1-self.mask_ratio)))
        order=torch.rand(b,n,device=x.device).argsort(dim=1);restore=order.argsort(dim=1)
        visible=torch.gather(tokens,1,order[:,:keep,None].expand(-1,-1,d))
        for block in self.student.blocks:
            visible=checkpoint(block,visible,use_reentrant=False) if self.training and self.student.use_gradient_checkpointing else block(visible)
        visible=self.to_decoder(self.student.readout_norm(visible));dd=visible.shape[-1]
        decoded=torch.cat([visible,self.mask_token.expand(b,n-keep,-1)],dim=1)
        decoded=torch.gather(decoded,1,restore[...,None].expand(-1,-1,dd))
        decoded=decoded+position_embedding(h,w,dd,decoded.device,decoded.dtype)[None]
        for block in self.decoder:decoded=block(decoded)
        predicted=self.reconstruct(self.decoder_norm(decoded)).float()
        target=self.patchify(x).float();target=(target-target.mean(-1,keepdim=True))/torch.sqrt(target.var(-1,keepdim=True,unbiased=False)+1e-6)
        mask=torch.ones(b,n,device=x.device);mask[:,:keep]=0;mask=torch.gather(mask,1,restore)
        loss=(((predicted-target)**2).mean(-1)*mask).sum()/mask.sum().clamp_min(1)
        return loss

class CPUAdamW:
    """Explicit FP32 CPU master/Adam state, with GPU gradients copied on updates."""
    def __init__(self,parameters,lr,weight_decay=.01):
        self.original=[p for p in parameters if p.requires_grad]
        self.master=[nn.Parameter(p.detach().float().cpu().clone()) for p in self.original]
        self.optimizer=torch.optim.AdamW(self.master,lr=lr,weight_decay=weight_decay,foreach=False)
    @property
    def param_groups(self):return self.optimizer.param_groups
    def zero_grad(self,set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.original:p.grad=None
    def step(self):
        for p,m in zip(self.original,self.master):m.grad=p.grad.detach().float().cpu() if p.grad is not None else None
        self.optimizer.step()
        with torch.no_grad():
            for p,m in zip(self.original,self.master):p.copy_(m.to(p.device,dtype=p.dtype))
        for m in self.master:m.grad=None
    def state_dict(self):return {'mode':'cpu-adam','optimizer':self.optimizer.state_dict()}
    def load_state_dict(self,state):
        if state.get('mode')!='cpu-adam':raise ValueError('Optimizer mode differs')
        self.optimizer.load_state_dict(state['optimizer'])
        with torch.no_grad():
            for p,m in zip(self.original,self.master):m.copy_(p.detach().float().cpu())

def optimizer_for(model,mode,lr,weight_decay):
    params=[p for p in model.parameters() if p.requires_grad]
    if mode=='cpu-adam':return CPUAdamW(params,lr,weight_decay)
    if mode!='adamw':raise ValueError('Choose adamw or cpu-adam')
    return torch.optim.AdamW(params,lr=lr,weight_decay=weight_decay,foreach=False)
