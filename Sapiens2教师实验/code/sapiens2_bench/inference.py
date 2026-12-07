from __future__ import annotations
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .runtime import attention_context,summarize_profile
from .io_utils import Heartbeat

class NativeSession:
    """Use the pinned Transformers native crop, UDP/DARK decode and flip mapping."""
    def __init__(self,model,processor,torch,config):
        self.model=model;self.processor=processor;self.torch=torch;self.config=config
        self.device=next(model.parameters()).device;self.dtype=next(model.parameters()).dtype
        self.cuda=self.device.type=='cuda'
        self.flip_pairs=torch.tensor(model.config.flip_pairs,device=self.device,dtype=torch.long)
        self.last_heatmap_shape=None
    def synchronize(self):
        if self.cuda:self.torch.cuda.synchronize()
    def _context(self):return attention_context(self.torch,self.cuda and self.config.get('sdpa_fused_only',True)) if self.cuda else __import__('contextlib').nullcontext()
    def prepare(self,image,bbox):
        boxes=[[list(map(float,bbox))]]
        batch=self.processor(images=image,boxes=boxes,return_tensors='pt')
        tensor=batch['pixel_values']
        expected=(1,3,self.processor.size['height'],self.processor.size['width'])
        if tuple(tensor.shape)!=expected:raise ValueError('Native image processor produced the wrong input shape')
        return tensor.to(self.device,dtype=self.dtype),boxes
    def forward(self,tensor):
        with self.torch.inference_mode(),self._context():
            outputs=self.model(pixel_values=tensor)
            flipped=self.model(pixel_values=self.torch.flip(tensor,dims=[-1]),flip_pairs=self.flip_pairs) if self.config.get('flip',False) else None
        shape=tuple(outputs.heatmaps.shape);self.last_heatmap_shape=shape
        if len(shape)!=4 or shape[:2]!=(1,308):raise ValueError('Expected native Sapiens2 heatmaps[1,308,H,W]')
        return outputs,flipped
    def decode(self,outputs,flipped,boxes):
        with self.torch.inference_mode():
            item=self.processor.post_process_pose_estimation(outputs,boxes=boxes,outputs_flipped=flipped,
                kernel_size=11,threshold=None)[0][0]
            labels=item['labels'].detach().cpu().numpy()
            xy=item['keypoints'].detach().float().cpu().numpy()
            scores=item['scores'].detach().float().cpu().numpy()
        if not np.array_equal(labels,np.arange(308)) or xy.shape!=(308,2) or scores.shape!=(308,):raise ValueError('Incomplete or reordered native keypoints')
        if not np.isfinite(xy).all() or not np.isfinite(scores).all():raise ValueError('Non-finite native prediction')
        return xy,scores
    def infer(self,image,bbox,retain_heatmap=False):
        self.synchronize();start=perf_counter();tensor,boxes=self.prepare(image,bbox);self.synchronize();prepared=perf_counter()
        cuda_start=cuda_end=None
        if self.cuda:
            cuda_start=self.torch.cuda.Event(enable_timing=True);cuda_end=self.torch.cuda.Event(enable_timing=True);cuda_start.record()
        outputs,flipped=self.forward(tensor)
        if self.cuda:cuda_end.record()
        self.synchronize();forwarded=perf_counter()
        xy,scores=self.decode(outputs,flipped,boxes);self.synchronize();finished=perf_counter()
        raw=None
        if retain_heatmap:
            raw={'original':outputs.heatmaps.detach().float().cpu().numpy()}
            if flipped is not None:raw['flipped_aligned']=flipped.heatmaps.detach().float().cpu().numpy()
        timing={'preprocess_ms':(prepared-start)*1000,'forward_ms':(forwarded-prepared)*1000,
                'decode_ms':(finished-forwarded)*1000,'pipeline_ms':(finished-start)*1000,
                'cuda_forward_ms':cuda_start.elapsed_time(cuda_end) if self.cuda else None}
        return xy,scores,timing,raw
    def probe(self,image,bbox):
        if not self.cuda:raise RuntimeError('A CPU session cannot pass the production GPU probe')
        locations={str(p.device) for p in self.model.parameters()}|{str(v.device) for v in self.model.buffers()}
        if any(not value.startswith('cuda') for value in locations):raise RuntimeError('CPU or offloaded model tensor found')
        tensor,boxes=self.prepare(image,bbox)
        with self.torch.profiler.profile(activities=[self.torch.profiler.ProfilerActivity.CPU,self.torch.profiler.ProfilerActivity.CUDA]) as profile:
            outputs,flipped=self.forward(tensor);self.synchronize()
        result=summarize_profile(profile.events())
        self.decode(outputs,flipped,boxes)
        return {**result,'model_tensor_devices':sorted(locations),'heatmap_shape':list(self.last_heatmap_shape)}

def load_session(model_dir,config,log):
    import torch
    from transformers import Sapiens2ForPoseEstimation,Sapiens2ImageProcessor
    log('Loading the pinned 5B checkpoint on CUDA; this phase can take several minutes.')
    started=perf_counter()
    with Heartbeat(log,'5B checkpoint loading'):
        model=Sapiens2ForPoseEstimation.from_pretrained(str(model_dir),local_files_only=True,use_safetensors=True,
            dtype=getattr(torch,config['dtype']),device_map={'':'cuda:0'},attn_implementation='sdpa')
    model.eval().requires_grad_(False)
    processor=Sapiens2ImageProcessor.from_pretrained(str(model_dir),local_files_only=True)
    if processor.size!={'height':1024,'width':768}:raise ValueError('Wrong native 1K processor size')
    session=NativeSession(model,processor,torch,config)
    details={'load_seconds':perf_counter()-started,'parameter_elements':sum(p.numel() for p in model.parameters()),
             'buffer_elements':sum(p.numel() for p in model.buffers()),'input_hw':[1024,768],
             'model_class':type(model).__name__,'processor_class':type(processor).__name__}
    log('Checkpoint loaded; beginning real CUDA profiling and warmup.')
    return session,details
