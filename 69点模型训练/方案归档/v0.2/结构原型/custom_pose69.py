"""Custom flash/max architecture prototypes; not a completed training pipeline."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class ChannelNorm(nn.Module):
    def __init__(self,channels):
        super().__init__();self.norm=nn.LayerNorm(channels,eps=1e-6)
    def forward(self,x):return self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)

class ConvBlock(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.spatial=nn.Conv2d(channels,channels,7,padding=3,groups=channels)
        self.norm=ChannelNorm(channels)
        self.expand=nn.Conv2d(channels,channels*4,1)
        self.reduce=nn.Conv2d(channels*4,channels,1)
        self.scale=nn.Parameter(torch.ones(channels)*1e-6)
    def forward(self,x):
        y=self.reduce(F.gelu(self.expand(self.norm(self.spatial(x)))))
        return x+y*self.scale[None,:,None,None]

class ConvBackbone(nn.Module):
    def __init__(self,widths,depths):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,widths[0],4,stride=4),ChannelNorm(widths[0]))
        self.down=nn.ModuleList([nn.Sequential(ChannelNorm(widths[i-1]),nn.Conv2d(widths[i-1],widths[i],2,stride=2)) for i in range(1,4)])
        self.stages=nn.ModuleList([nn.Sequential(*[ConvBlock(c) for _ in range(d)]) for c,d in zip(widths,depths)])
    def forward(self,x):
        x=self.stem(x);out=[]
        for i,stage in enumerate(self.stages):
            if i:x=self.down[i-1](x)
            x=stage(x);out.append(x)
        return out

def conv_gn(cin,cout,kernel=3):
    return nn.Sequential(nn.Conv2d(cin,cout,kernel,padding=kernel//2),nn.GroupNorm(32,cout),nn.GELU())

class Pyramid(nn.Module):
    def __init__(self,widths,channels):
        super().__init__();self.lateral=nn.ModuleList([nn.Conv2d(c,channels,1) for c in widths])
        self.smooth=nn.ModuleList([conv_gn(channels,channels) for _ in widths]);self.fuse=conv_gn(channels,channels)
    def forward(self,features):
        levels=[smooth(lateral(x)) for lateral,smooth,x in zip(self.lateral,self.smooth,features)]
        for i in range(2,-1,-1):levels[i]=levels[i]+F.interpolate(levels[i+1],size=levels[i].shape[-2:],mode='bilinear',align_corners=False)
        return self.fuse(levels[1]+F.adaptive_avg_pool2d(levels[0],levels[1].shape[-2:]))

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

class Flash69(nn.Module):
    def __init__(self,input_hw=(384,288),widths=(96,192,384,768),depths=(3,3,27,3),neck_dim=320,token_dim=384,token_heads=6):
        super().__init__();self.input_hw=tuple(input_hw)
        self.backbone=ConvBackbone(widths,depths);self.neck=Pyramid(widths,neck_dim)
        self.spatial_points=nn.Conv2d(neck_dim,69,7,padding=3)
        flatten=(input_hw[0]//8)*(input_hw[1]//8)
        self.token_projection=nn.Sequential(nn.LayerNorm(flatten),nn.Linear(flatten,token_dim))
        self.point_tokens=nn.Parameter(torch.zeros(1,69,token_dim))
        self.refine=nn.Sequential(AttentionBlock(token_dim,token_heads),AttentionBlock(token_dim,token_heads))
        self.x_logits=nn.Linear(token_dim,input_hw[1]*2);self.y_logits=nn.Linear(token_dim,input_hw[0]*2)
        self.quality=QualityHead(token_dim)
    def forward(self,x):
        features=self.neck(self.backbone(x))
        tokens=self.refine(self.token_projection(self.spatial_points(features).flatten(2))+self.point_tokens)
        return {'simcc_x':self.x_logits(tokens),'simcc_y':self.y_logits(tokens),**self.quality(tokens)}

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

class Max69(nn.Module):
    def __init__(self,dim=1536,layers=42,heads=24,patch=16,readouts=(9,20,31,41),lateral=256,fused=512,feature_dim=256):
        super().__init__();assert len(readouts)==4 and readouts[-1]<layers
        self.dim=dim;self.patch=patch;self.readouts=tuple(readouts)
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
