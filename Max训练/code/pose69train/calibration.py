from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F
from .data import GROUPS
from .common import read,save

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-60,60)))
def fit_temperatures(logits,error,mask,tolerance,min_count=100):
    result={}
    target=(error<=tolerance).astype(np.float64)
    for group,ix in GROUPS.items():
        valid=mask[:,ix];z=logits[:,ix][valid];y=target[:,ix][valid]
        if len(z)<min_count:
            result[group]={'temperature':None,'count':len(z),'state':'insufficient_reference'};continue
        zt=torch.as_tensor(z,dtype=torch.float64);yt=torch.as_tensor(y,dtype=torch.float64)
        # A bounded grid is stable even for a group containing only successes/failures.
        grid=np.exp(np.linspace(math.log(.05),math.log(20),161))
        losses=[float(F.binary_cross_entropy_with_logits(zt/t,yt)) for t in grid]
        t=float(grid[int(np.argmin(losses))]);p=sigmoid(z/t)
        result[group]={'temperature':t,'count':len(z),'state':'fitted',
                       'brier_raw':float(((sigmoid(z)-y)**2).mean()),'brier_calibrated':float(((p-y)**2).mean())}
    return result

def fit_radii(error,scale,mask,coverage=.95,min_count=100):
    result=[]
    for j in range(69):
        valid=mask[:,j];scores=error[valid,j]/np.maximum(scale[valid,j],1e-6);n=len(scores)
        k=math.ceil((n+1)*coverage)
        if n<min_count or k>n:
            result.append({'point':j,'count':n,'multiplier':None,'state':'insufficient_reference'});continue
        value=float(np.partition(scores,k-1)[k-1]);result.append({'point':j,'count':n,'multiplier':value,'state':'fitted'})
    return result

def fit_point_temperatures(logits,error,mask,tolerance,min_count=100):
    result=[];grid=np.exp(np.linspace(math.log(.05),math.log(20),161))
    for j in range(69):
        valid=mask[:,j];z=np.asarray(logits)[valid,j];y=(np.asarray(error)[valid,j]<=tolerance).astype(np.float64)
        if len(z)<min_count:result.append({'point':j,'temperature':None,'count':len(z),'state':'insufficient_reference'});continue
        zt=torch.as_tensor(z,dtype=torch.float64);yt=torch.as_tensor(y,dtype=torch.float64)
        losses=[float(F.binary_cross_entropy_with_logits(zt/t,yt)) for t in grid]
        t=float(grid[int(np.argmin(losses))]);result.append({'point':j,'temperature':t,'count':len(z),'state':'fitted',
             'brier_raw':float(((sigmoid(z)-y)**2).mean()),'brier_calibrated':float(((sigmoid(z/t)-y)**2).mean())})
    return result

def calibrated(output,boxes,probability=None,radius=None):
    logits=np.asarray(output['quality_logits']);q95=np.asarray(output['error_q95_norm'])
    batch=logits.shape[0];p=np.full((batch,69),np.nan);r=np.full((batch,69),np.nan)
    if probability:
        for j,entry in enumerate(probability.get('points',[])):
            if entry['temperature'] is not None:p[:,j]=sigmoid(logits[:,j]/entry['temperature'])
    if radius:
        diag=np.linalg.norm(np.asarray(boxes)[:,2:],axis=-1)
        for j,entry in enumerate(radius['points']):
            if entry['multiplier'] is not None:r[:,j]=diag*q95[:,j]*entry['multiplier']
    return p,r

def assert_calibration(info,model_sha,tolerance,data_protocol):
    if info['weights_sha256']!=model_sha or info['tolerance']!=tolerance or info['data_protocol']!=data_protocol:
        raise ValueError('Calibration does not match weights, decoder or tolerance')
