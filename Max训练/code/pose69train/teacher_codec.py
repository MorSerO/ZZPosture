"""Per-head RGB/affine and SimCC, standard heatmap, or UDP decoding.

Geometry follows the verified COCO17 baseline and MMPose deployment conventions.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from .common import read,save

MEAN=np.array([123.675,116.28,103.53],np.float32)
STD=np.array([58.395,57.12,57.375],np.float32)


def crop_transform(bbox,size,udp=False,padding=1.25):
    x,y,w,h=map(float,bbox)
    if w<=0 or h<=0:raise ValueError('invalid GT box')
    center=np.array([x+w/2,y+h/2],np.float32)
    aspect=size[0]/size[1]
    w,h=max(w,h*aspect),max(h,w/aspect)
    scale=np.array([w,h],np.float32)*padding
    extent=np.array(size,np.float32)-(1 if udp else 0)
    factor=extent/scale
    matrix=np.array([[factor[0],0,extent[0]/2-center[0]*factor[0]],
                     [0,factor[1],extent[1]/2-center[1]*factor[1]]],np.float32)
    return matrix,center,scale


def prepare_input(image,bbox,spec):
    size=spec['input_size_wh']
    matrix,center,scale=crop_transform(bbox,size,udp=spec.get('affine_udp',spec['decoder']=='heatmap'),padding=spec['padding'])
    crop=cv2.warpAffine(image,matrix,tuple(size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    if spec['color']=='rgb':crop=crop[:,:,::-1]
    mean=np.asarray(spec['mean'],np.float32);std=np.asarray(spec['std'],np.float32)
    tensor=np.ascontiguousarray(((crop.astype(np.float32)-mean)/std).transpose(2,0,1)[None])
    return tensor,matrix,center,scale


def dark_udp(heatmaps,kernel=11):
    n,k,h,w=heatmaps.shape
    flat=heatmaps.reshape(n,k,-1);indices=flat.argmax(axis=2);scores=flat.max(axis=2)
    coords=np.stack([indices%w,indices//w],axis=-1).astype(np.float32)
    coords[scores<=0]=-1
    for i in range(n):
        for j in range(k):
            if scores[i,j]<=0:continue
            logmap=np.log(np.clip(cv2.GaussianBlur(heatmaps[i,j],(kernel,kernel),0),.001,50))
            p=np.pad(logmap,1,mode='edge');x,y=coords[i,j].astype(int)+1;c=p[y,x]
            dx=.5*(p[y,x+1]-p[y,x-1]);dy=.5*(p[y+1,x]-p[y-1,x])
            dxx=p[y,x+1]-2*c+p[y,x-1];dyy=p[y+1,x]-2*c+p[y-1,x]
            dxy=.5*(p[y+1,x+1]-p[y,x+1]-p[y+1,x]+2*c-p[y,x-1]-p[y-1,x]+p[y-1,x-1])
            hessian=np.array([[dxx,dxy],[dxy,dyy]],np.float64)+np.eye(2)*np.finfo(np.float32).eps
            try:coords[i,j]-=np.linalg.solve(hessian,[dx,dy]).astype(np.float32)
            except np.linalg.LinAlgError:pass
    return coords,scores


def standard_heatmap(heatmaps):
    n,k,h,w=heatmaps.shape
    flat=heatmaps.reshape(n,k,-1);indices=flat.argmax(axis=2);scores=flat.max(axis=2)
    xy=np.stack([indices%w,indices//w],axis=-1).astype(np.float32)
    xy[scores<=0]=-1
    for i in range(n):
        for j in range(k):
            x,y=xy[i,j].astype(int)
            if 1<x<w-1 and 1<y<h-1:
                difference=np.array([heatmaps[i,j,y,x+1]-heatmaps[i,j,y,x-1],
                                     heatmaps[i,j,y+1,x]-heatmaps[i,j,y-1,x]])
                xy[i,j]+=np.sign(difference)*.25
    return xy,scores


def decode(outputs,spec,center,scale):
    if spec['decoder']=='simcc':
        if len(outputs)!=2 or any(v.ndim!=3 or v.shape[:2]!=(1,133) for v in outputs):
            raise ValueError('expected two SimCC responses[1,133,L]')
        sx,sy=outputs;ratio=spec['simcc_split_ratio']
        if sx.shape[-1]!=spec['input_size_wh'][0]*ratio or sy.shape[-1]!=spec['input_size_wh'][1]*ratio:
            raise ValueError('SimCC split ratio differs from export metadata')
        xy=np.stack([sx.argmax(-1),sy.argmax(-1)],axis=-1).astype(np.float32)
        scores=np.minimum(sx.max(-1),sy.max(-1));xy[scores<=0]=-1
        xy=xy/ratio/np.array(spec['input_size_wh'])*scale+center-scale/2
    else:
        if len(outputs)!=1 or outputs[0].ndim!=4 or outputs[0].shape[:2]!=(1,133):
            raise ValueError('expected one heatmap[1,133,H,W]')
        h,w=outputs[0].shape[-2:]
        if min(h,w)<=1:raise ValueError('degenerate heatmap resolution')
        if spec['decoder']=='heatmap_standard':
            xy,scores=standard_heatmap(outputs[0]);denominator=[w,h]
        elif spec['decoder'] in {'heatmap','heatmap_udp'}:
            xy,scores=dark_udp(outputs[0],spec['dark_kernel']);denominator=[w-1,h-1]
        else:raise ValueError('unknown heatmap decoder')
        xy=xy/np.array(denominator)*scale+center-scale/2
    xy=xy[0].astype(np.float32);scores=scores[0].astype(np.float32)
    if not np.isfinite(xy).all() or not np.isfinite(scores).all():raise ValueError('non-finite decoded prediction')
    return xy,scores


def inspect_profile(events):
    counts={};heavy=[];cuda_heavy=0
    heavy_ops={'Conv','FusedConv','NhwcConv','ConvTranspose','MatMul','FusedMatMul','Gemm','Attention','MultiHeadAttention'}
    for event in events:
        args=event.get('args',{});provider=args.get('provider');op=args.get('op_name')
        if provider:
            counts[provider]=counts.get(provider,0)+1
            if op in heavy_ops:
                if provider=='CPUExecutionProvider':heavy.append({'name':event.get('name'),'op':op})
                elif provider=='CUDAExecutionProvider':cuda_heavy+=1
    return {'node_execution_counts':counts,'cuda_heavy_events':cuda_heavy,'heavy_cpu_nodes':heavy,
            'state':'passed' if cuda_heavy>0 and not heavy else 'failed',
            'trace_file':'trace.json','trace_timestamps':'relative microseconds from first event'}


