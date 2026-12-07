import json,time
from .common import save,workspace,Log
from .storage import Budget

def check(request,run_dir):
    import torch
    from .engine import device_for,hardware,amp,hw_for
    from .models import build_model,optimizer_for,MAE
    from .losses import pose_loss
    config=request['config'];args=request['args'];device=device_for(args,config);log=Log(run_dir/'check.log')
    info=hardware(device);budget=Budget(config);info['storage']=budget.usage()
    torch.set_num_threads(config.get('cpu_threads',4));torch.manual_seed(config['seed'])
    if device.type=='cuda':
        x=torch.ones(1,3,16,16,device=device,dtype=torch.bfloat16);w=torch.ones(4,3,3,3,device=device,dtype=torch.bfloat16)
        y=torch.nn.functional.conv2d(x,w)
        if not torch.all(y==27):raise RuntimeError('CUDA convolution check failed')
        q=torch.randn(1,8,432,64,device=device,dtype=torch.bfloat16)
        y=torch.nn.functional.scaled_dot_product_attention(q,q,q);torch.cuda.synchronize()
        if y.device.type!='cuda' or not torch.isfinite(y).all():raise RuntimeError('CUDA SDPA check failed')
        info['real_cuda_convolution_and_sdpa']='passed'
    if args.get('backward'):
        model=build_model(args['model'],bool(args.get('tiny'))).to(device)
        model.use_gradient_checkpointing=bool(config['models'][args['model']]['checkpointing'])
        h,w=hw_for(args['model'],bool(args.get('tiny')))
        opt=optimizer_for(model,config['models'][args['model']]['optimizer'],1e-5,.01)
        batch=torch.randn(1,3,h,w,device=device);points=torch.rand(1,69,2,device=device)*batch.new_tensor([w-1,h-1])
        targets={'points':points,'weights':torch.ones(1,69,device=device)}
        start=time.perf_counter()
        with amp(device):out=model(batch);loss=pose_loss(out,targets,[h,w])
        loss.backward();opt.step()
        if device.type=='cuda':torch.cuda.synchronize()
        info['synthetic_full_size_gradient_update']={'passed':True,'seconds':time.perf_counter()-start,
             'parameters':sum(p.numel() for p in model.parameters()),'not_a_real_data_accuracy_result':True}
    save(run_dir/'summary.json',{'state':'complete','check':info});log('Runtime checks passed',**info)
