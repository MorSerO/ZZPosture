"""One custom Transformer family scaled into flash and max prototypes."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

MODEL_FAMILY_VERSION='0.3'

def conv_gn(cin,cout,kernel=3):
    return nn.Sequential(nn.Conv2d(cin,cout,kernel,padding=kernel//2),nn.GroupNorm(32,cout),nn.GELU())

class AttentionBlock(nn.Module):
    def __init__(self,dim,heads,ratio=4):
        super().__init__();assert dim%heads==0
        self.dim=dim;self.heads=heads;self.head_dim=dim//heads
        self.norm1=nn.LayerNorm(dim);self.qkv=nn.Linear(dim,dim*3);self.project=nn.Linear(dim,dim)
        self.norm2=nn.LayerNorm(dim);self.ffn=nn.Sequential(nn.Linear(dim,dim*ratio),nn.GELU(),nn.Linear(dim*ratio,dim))
        self.scale1=nn.Parameter(torch.ones(dim)*1e-6);self.scale2=nn.Parameter(torch.ones(dim)*1e-6)
    def forward(self,x):
        b,n,d=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(b,n,3,self.heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=0).transpose(1,2).reshape(b,n,d)
        x=x+self.project(y)*self.scale1
        return x+self.ffn(self.norm2(x))*self.scale2

class QualityHead(nn.Module):
    def __init__(self,dim,points=69):
        super().__init__();self.point_id=nn.Parameter(torch.zeros(1,points,32))
        self.mlp=nn.Sequential(nn.Linear(dim+32,128),nn.SiLU(),nn.Linear(128,3))
    def forward(self,tokens):
        z=self.mlp(torch.cat([tokens,self.point_id.expand(tokens.shape[0],-1,-1)],dim=-1))
        return {'raw_scales':F.softplus(z[...,:2])+1e-6,'quality_logits':z[...,2]}

def position_embedding(h,w,dim,device,dtype):
    assert dim%4==0
    freq=torch.arange(dim//4,device=device,dtype=torch.float32)/(dim//4)
    freq=torch.pow(10000.,-freq)
    yy,xx=torch.meshgrid(torch.arange(h,device=device,dtype=torch.float32),torch.arange(w,device=device,dtype=torch.float32),indexing='ij')
    ax=xx.flatten()[:,None]*freq;ay=yy.flatten()[:,None]*freq
    return torch.cat([ax.sin(),ax.cos(),ay.sin(),ay.cos()],dim=-1).to(dtype)

class SpatialDecoder(nn.Module):
    def __init__(self,dim,lateral=256,fused=512,out=256):
        super().__init__();self.laterals=nn.ModuleList([nn.Conv2d(dim,lateral,1) for _ in range(4)])
        self.fusion=conv_gn(lateral*4,fused)
        self.up=nn.Sequential(nn.ConvTranspose2d(fused,out,4,stride=2,padding=1),nn.GroupNorm(32,out),nn.GELU(),
                nn.ConvTranspose2d(out,out,4,stride=2,padding=1),nn.GroupNorm(32,out),nn.GELU(),conv_gn(out,out))
    def forward(self,features):return self.up(self.fusion(torch.cat([m(x) for m,x in zip(self.laterals,features)],dim=1)))

class Pose69Transformer(nn.Module):
    """Shared blocks, decoder, heads, positional encoding and output contract."""
    def __init__(self,dim=512,layers=16,heads=None,patch=16,readouts=None,lateral=256,fused=512,feature_dim=256):
        super().__init__();heads=dim//64 if heads is None else heads
        if readouts is None:readouts=tuple(round(layers*f)-1 for f in [.25,.5,.75,1.])
        assert layers>=4 and len(set(readouts))==4 and max(readouts)<layers and min(readouts)>=0
        assert dim%heads==0
        self.dim=dim;self.layers=layers;self.heads=heads;self.patch=patch;self.readouts=tuple(readouts)
        self.patch_embedding=nn.Conv2d(3,dim,patch,stride=patch)
        self.blocks=nn.ModuleList([AttentionBlock(dim,heads) for _ in range(layers)])
        self.readout_norm=nn.LayerNorm(dim)
        self.decoder=SpatialDecoder(dim,lateral,fused,feature_dim)
        self.pose_groups=nn.ModuleList([nn.Conv2d(feature_dim,k,1) for k in [23,38,8]])
        self.offsets=nn.Conv2d(feature_dim,69*2,1)
        self.quality=QualityHead(feature_dim)
        self.use_gradient_checkpointing=False
    def forward(self,x):
        fmap=self.patch_embedding(x);b,d,h,w=fmap.shape
        tokens=fmap.flatten(2).transpose(1,2)+position_embedding(h,w,d,fmap.device,fmap.dtype)[None]
        features=[]
        for i,block in enumerate(self.blocks):
            if self.training and self.use_gradient_checkpointing:
                from torch.utils.checkpoint import checkpoint
                tokens=checkpoint(block,tokens,use_reentrant=False)
            else:tokens=block(tokens)
            if i in self.readouts:features.append(self.readout_norm(tokens).transpose(1,2).reshape(b,d,h,w))
        decoded=self.decoder(features)
        heatmaps=torch.cat([m(decoded) for m in self.pose_groups],dim=1)
        attention=heatmaps.flatten(2).softmax(dim=-1)
        point_features=attention@decoded.flatten(2).transpose(1,2)
        return {'heatmaps':heatmaps,'offsets':self.offsets(decoded).reshape(b,69,2,*decoded.shape[-2:]),**self.quality(point_features)}

class Flash69(Pose69Transformer):
    def __init__(self,**kwargs):super().__init__(**({'dim':512,'layers':16}|kwargs))

class Max69(Pose69Transformer):
    def __init__(self,**kwargs):super().__init__(**({'dim':1536,'layers':42}|kwargs))
