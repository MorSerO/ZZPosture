import torch
from torch.nn import functional as F
from .data import GROUPS

def batch_tensors(batch,device):
    import numpy as np
    names=['pixels','points','weights','gt_mask','matrix','bbox','original_points','original_gt_mask']
    return {k:torch.from_numpy(np.stack([r[k] for r in batch])).to(device) for k in names}

def grouped_mean(values,weights):
    result=values.sum()*0;groups=0
    for indices in GROUPS.values():
        w=weights[:,indices];den=w.sum()
        if den.detach().item()>0:
            result=result+(values[:,indices]*w).sum()/den;groups+=1
    if not groups:raise ValueError('No supervised points in batch; prepare GT or teacher labels first')
    return result/groups

def pose_loss(output,targets,input_hw,sigma=2.,offset_radius=2.):
    heat=output['heatmaps'].float();b,k,h,w=heat.shape;ih,iw=input_hw
    xy=targets['points'].float()*heat.new_tensor([(w-1)/(iw-1),(h-1)/(ih-1)])
    valid=targets['weights'].float()*((xy[...,0]>=0)&(xy[...,0]<=w-1)&(xy[...,1]>=0)&(xy[...,1]<=h-1))
    yy,xx=torch.meshgrid(torch.arange(h,device=heat.device),torch.arange(w,device=heat.device),indexing='ij')
    dx=xy[...,0,None,None]-xx;dy=xy[...,1,None,None]-yy
    gaussian=torch.exp(-(dx.square()+dy.square())/(2*sigma**2))
    hm=(heat-gaussian).square().mean((-2,-1))
    near=(dx.square()+dy.square()<=offset_radius**2).float()
    desired=torch.stack([dx,dy],2)
    offset=F.smooth_l1_loss(output['offsets'].float(),desired,reduction='none').mean(2)
    offset=(offset*near).sum((-2,-1))/near.sum((-2,-1)).clamp_min(1)
    return grouped_mean(hm,valid)+.05*grouped_mean(offset,valid)

def decode(output,input_hw,matrices):
    heat=output['heatmaps'].float();b,k,h,w=heat.shape
    ix=heat.flatten(2).argmax(-1)
    xy=torch.stack([ix%w,ix//w],-1).float()
    offsets=output['offsets'].float().flatten(3).gather(3,ix[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1).clamp(-2,2)
    xy=xy+offsets;ih,iw=input_hw
    xy=xy*xy.new_tensor([(iw-1)/(w-1),(ih-1)/(h-1)])
    homogeneous=torch.cat([xy,torch.ones(b,k,1,device=xy.device)],-1)
    original=homogeneous@torch.linalg.inv(matrices.float()).transpose(1,2)
    return original[...,:2],heat.flatten(2).max(-1).values

def quality_targets(xy,truth,boxes,tolerance):
    diag=torch.linalg.vector_norm(boxes[:,2:].float(),dim=-1).clamp_min(1)
    error=torch.linalg.vector_norm(xy.float()-truth.float(),dim=-1)/diag[:,None]
    event=(error<=tolerance).float()
    return error.detach(),event.detach()

def quality_loss(output,error,mask,tolerance):
    event=(error<=tolerance).float();weight=mask.float()
    mean=(output['error_mean_norm'].float()-error).square()
    def pinball(pred,q):
        r=error-pred.float();return torch.maximum(q*r,(q-1)*r)
    logits=F.binary_cross_entropy_with_logits(output['quality_logits'].float(),event,reduction='none')
    total=mean+pinball(output['error_q50_norm'],.5)+pinball(output['error_q95_norm'],.95)+logits
    return grouped_mean(total,weight)
