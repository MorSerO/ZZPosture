from pathlib import Path
import sys,traceback
from .common import ROOT,read,save,sha,clean,workspace,exclusive,Log

def run(request_path,run_dir):
    run_dir=Path(run_dir).resolve();request=read(request_path);config=request['config'];args=request['args']
    if not Path(__file__).resolve().is_relative_to(run_dir/'code'):raise RuntimeError('Worker must execute its archived source snapshot')
    save(run_dir/'execution.json',{'source_is_archived':True,'worker_sha256':sha(__file__),'source_signature':request['source_signature']})
    save(run_dir/'state.json',{'state':'running'})
    try:
        with exclusive(workspace(config,'locks/gpu.lock')):
            command=args['command']
            student_stages=('pretrain','warmup','distill','finetune','quality')
            if command in (*student_stages,'calibrate','evaluate','predict'):
                from .student_io import StudentImageStore
                log=Log(run_dir/'input.log')
                with StudentImageStore(config,log) as store:
                    log('Student input ready',image_workers=store.workers,ram_cache_mib=store.ram_limit//1024**2)
                    try:
                        if command in student_stages:
                            from .engine import train
                            train(request,run_dir,request['source_signature'],store=store)
                        else:
                            from . import operations
                            getattr(operations,command)(request,run_dir,store=store)
                    finally:
                        save(run_dir/'input_performance.json',store.snapshot())
            elif command=='label':
                from .teachers import label
                label(request,run_dir)
            elif command in ('export','bundle'):
                from . import operations
                getattr(operations,'export' if command=='bundle' else command)(request,run_dir)
            elif command=='check':
                from .runtime import check
                check(request,run_dir)
            else:raise ValueError('Unknown worker command')
        summary=read(run_dir/'summary.json');save(run_dir/'state.json',{'state':summary['state']})
        return 0
    except BaseException as error:
        save(run_dir/'failure.json',{'state':'failed','type':type(error).__name__,'message':clean(error),'partial_outputs_are_not_complete_results':True})
        save(run_dir/'state.json',{'state':'failed'})
        print('ERROR:',type(error).__name__,clean(error),file=sys.stderr,flush=True)
        return 1
