from __future__ import annotations
import argparse
from datetime import date
import os
from pathlib import Path
import subprocess
import sys
import time
from .io_utils import ROOT,read,save,new_run,source_snapshot,seal,clean_line,Log

def configuration(path):
    config=read(path)
    if config.get('model_id')!='sapiens2-5b':raise ValueError('This experiment is locked to Sapiens2-5B')
    if config.get('dtype') not in {'bfloat16','float16','float32'}:raise ValueError('Invalid dtype')
    if type(config.get('flip')) is not bool:raise ValueError('flip must be a boolean')
    for key in ['data_dir','model_dir']:
        target=(ROOT/config[key]).resolve()
        if not target.is_relative_to(ROOT):raise ValueError('Configured assets must stay in the experiment directory')
    return config

def start_run(config,images,warmup,stage,resume_from=None):
    run_dir=new_run(stage);save(run_dir/'settings.json',config)
    hashes=source_snapshot(run_dir/'code');save(run_dir/'source_hashes.json',hashes)
    env={**os.environ,'SAPIENS2_EXPERIMENT_ROOT':str(ROOT),'PYTHONPATH':str(run_dir/'code/code'),
         'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1'}
    command=[sys.executable,'-B','-m','sapiens2_bench','_worker','--run-dir',str(run_dir),'--config',str(run_dir/'settings.json'),
             '--images',str(images),'--warmup',str(warmup)]
    if resume_from:command+=['--resume-from',str(Path(resume_from).resolve())]
    save(ROOT/'runs/latest.json',{'run':run_dir.name,'log':'console.log','stage':stage})
    with (run_dir/'process_output.log').open('w',encoding='utf-8') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in process.stdout:
                line=clean_line(line);print(line,flush=True);stream.write(line+'\n');stream.flush()
            code=process.wait()
        except KeyboardInterrupt:
            # The controller and its child belong to this run; other experiments are untouched.
            process.terminate();process.wait(timeout=30);raise
    seal(run_dir)
    if code:
        if not (run_dir/'failure.json').exists():save(run_dir/'failure.json',{'state':'failed','exit_code':code,'message':'Worker exited before a complete summary'})
        save(run_dir/'state.json',{'state':'failed','date':date.today().isoformat()})
        seal(run_dir);raise RuntimeError('Run failed; retained files: '+str(run_dir))
    summary=read(run_dir/'summary.json')
    if summary.get('state')!='complete':raise RuntimeError('Worker did not produce a complete result')
    return run_dir,summary

def run_all(config):
    from .runtime import configure_cache,dependencies,gpu_check
    from .dataset import Dataset
    from .assets import verify_model
    controller=new_run('series');log=Log(controller/'controller.log')
    save(ROOT/'runs/latest_series.json',{'run':controller.name,'log':'controller.log'})
    started=time.perf_counter();record={'date':date.today().isoformat(),'state':'running','stages':[]}
    save(controller/'series.json',record)
    try:
        configure_cache();dependencies();log('Checking the GPU attention path before loading the 5B model.')
        save(controller/'gpu_attention_check.json',gpu_check(config))
        data=Dataset(ROOT/config['data_dir']);verify_model(ROOT/config['model_dir'],log)
        if len(data.image_ids)!=1000:raise ValueError('The default complete series requires the fixed 1000-image cohort')
        for stage,images,warmup in [('probe',5,5),('pilot',50,50),('full',1000,50)]:
            log('Starting '+stage+': '+str(images)+' images')
            folder,result=start_run(config,images,warmup,stage)
            record['stages'].append({'stage':stage,'run':folder.name,'state':'complete','persons':result['persons']})
            save(controller/'series.json',record)
            if stage=='pilot':
                estimate=read(folder/'runtime_estimate.json')
                log(f"Pilot model-only estimate for 1000 images: {estimate['projected_pipeline_seconds']/60:.1f} minutes; loading/scoring/output are additional.")
        record.update(state='complete',wall_seconds=time.perf_counter()-started);save(controller/'series.json',record)
        log('All stages complete. Formal report: '+record['stages'][-1]['run']+'/report.md');seal(controller)
        return 0
    except BaseException as error:
        record.update(state='failed',error_type=type(error).__name__,message=clean_line(str(error)),wall_seconds=time.perf_counter()-started)
        save(controller/'series.json',record);log('Series failed: '+clean_line(str(error))+'; completed and partial stages remain archived.');seal(controller)
        raise

def logs(follow):
    last_pointer=None;offset=0
    try:
        while True:
            candidates=[p for p in [ROOT/'runs/latest.json',ROOT/'runs/latest_series.json'] if p.exists()]
            pointer=max(candidates,key=lambda p:p.stat().st_mtime_ns) if candidates else None
            if pointer is not None:
                item=read(pointer);path=(ROOT/'runs'/item['run']/item['log']).resolve()
                if not path.is_relative_to(ROOT/'runs'):raise ValueError('Invalid log pointer')
                if str(path)!=last_pointer:
                    last_pointer=str(path);offset=0;print('Reading '+item['run']+'/'+item['log'],flush=True)
                if path.exists():
                    with path.open(encoding='utf-8',errors='replace') as stream:
                        stream.seek(offset);text=stream.read();offset=stream.tell()
                    if text:print(text,end='',flush=True)
            elif not follow:
                print('No experiment log yet. Start bash run_all.sh first.');return 0
            if not follow:return 0
            time.sleep(.5)
    except KeyboardInterrupt:return 0

def main(argv=None):
    parser=argparse.ArgumentParser(description='Sapiens2-5B teacher benchmark for one CUDA GPU')
    parser.add_argument('--config',default=str(ROOT/'settings.json'))
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['download','check','verify-data','all']:
        p=sub.add_parser(name);p.add_argument('--config',dest='sub_config')
    p=sub.add_parser('run');p.add_argument('--config',dest='sub_config');p.add_argument('--images',type=int,default=1000);p.add_argument('--warmup',type=int,default=50);p.add_argument('--stage',default='manual');p.add_argument('--resume-from')
    p=sub.add_parser('logs');p.add_argument('--follow',action='store_true')
    p=sub.add_parser('_worker');p.add_argument('--run-dir',required=True);p.add_argument('--config',dest='worker_config',required=True);p.add_argument('--images',type=int,required=True);p.add_argument('--warmup',type=int,required=True);p.add_argument('--resume-from')
    args=parser.parse_args(argv)
    if args.command=='logs':return logs(args.follow)
    try:
        config=configuration(args.worker_config if args.command=='_worker' else getattr(args,'sub_config',None) or args.config)
        from .runtime import configure_cache,dependencies,gpu_check
        configure_cache()
        if args.command=='download':
            from .assets import download_model,download_missing_images
            dependencies();log=Log();download_missing_images(ROOT/config['data_dir'],log);download_model(ROOT/config['model_dir'],log)
            print('Model and cohort assets are verified.');return 0
        if args.command=='verify-data':
            from .dataset import Dataset
            dataset=Dataset(ROOT/config['data_dir']);print(f'PASS: {len(dataset.image_ids)} images; {len(dataset.persons)} persons; '+str(dataset.manifest['public23_reference_points'])+' public reference points.');return 0
        if args.command=='check':
            dependencies();print(__import__('json').dumps(gpu_check(config),ensure_ascii=False,indent=2));return 0
        if args.command=='_worker':
            from .worker import run
            run(args.run_dir,config,args.images,args.warmup,args.resume_from);return 0
        if args.command=='all':return run_all(config)
        if args.warmup<0 or args.images<1:raise ValueError('Invalid image/warmup count')
        folder,_=start_run(config,args.images,args.warmup,args.stage,args.resume_from)
        print('Result: '+str(folder));return 0
    except Exception as error:
        print('ERROR: '+type(error).__name__+' '+clean_line(str(error)),file=sys.stderr,flush=True)
        return 1
