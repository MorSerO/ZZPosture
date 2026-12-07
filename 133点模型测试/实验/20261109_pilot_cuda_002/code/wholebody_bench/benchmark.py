"""Native Windows GPU controller with unique, immutable-source run records."""
from __future__ import annotations
import argparse
from datetime import date
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback

from .io_utils import EXPERIMENT,PROGRAM,read,save,sha,snapshot,create_run,clean_line,seal


def validate_models(specs):
    checks=[]
    for spec in specs:
        folder=EXPERIMENT/'模型'/spec['id']
        lock=read(folder/'asset_lock.json')
        if lock['graph_sha256']!=spec['graph_sha256']:raise ValueError('model identity differs from catalog')
        for entry in lock['prepared_files']:
            path=(folder/entry['path']).resolve()
            if not path.is_relative_to(folder) or path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
                raise ValueError('model package integrity failed: '+spec['id'])
        checks.append({'model_id':spec['id'],'graph_sha256':spec['graph_sha256'],'verified_files':len(lock['prepared_files'])})
        print('Verified model files',spec['id'],flush=True)
    return checks


def child(command,path,cwd):
    env=os.environ.copy();env.update(PYTHONUNBUFFERED='1',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
                                     PYTHONDONTWRITEBYTECODE='1',POSE133_ROOT=str(EXPERIMENT))
    process=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,encoding='utf-8',errors='replace',env=env,bufsize=1)
    try:
        with path.open('x',encoding='utf-8') as log:
            for line in process.stdout:
                line=clean_line(line);log.write(line+'\n');log.flush();print(line,flush=True)
        return process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        raise
    finally:process.stdout.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['check','static','run'],nargs='?',default='run')
    parser.add_argument('--stage',choices=['smoke','pilot','full'],default='full')
    parser.add_argument('--models',nargs='+',default=['all'])
    parser.add_argument('--warmup',type=int,default=50);parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--visualizations',type=int,default=4);parser.add_argument('--date',default=date.today().isoformat())
    args=parser.parse_args()
    if args.warmup<1 or args.threads<1 or args.visualizations<0:parser.error('invalid runtime counts')
    run=create_run(args.command if args.command!='run' else args.stage,'cuda' if args.command!='static' else 'offline',args.date)
    (run/'logs').mkdir();(run/'inputs').mkdir();(run/'entries').mkdir();started=perf_counter()
    save(run/'status.json',{'state':'running','date':args.date,'command':args.command})
    save(run/'code_hashes.json',snapshot(run/'code'))
    (run/'command.txt').write_text(json.dumps(sys.argv,ensure_ascii=False)+'\n',encoding='utf-8')
    try:
        from .dependencies import check
        packages=check();save(run/'dependency_versions.json',packages)
        if args.command=='check':
            from .runtime import environment
            save(run/'environment.json',environment())
            save(run/'status.json',{'state':'complete','kind':'real_cuda_environment_check','elapsed_seconds':perf_counter()-started})
            print('Environment check passed:',run,flush=True);return 0
        from .data_metrics import Dataset
        data=Dataset(EXPERIMENT/'数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001',verify=True)
        specs=read(PROGRAM/'models.json')['models']
        if args.models!=['all']:
            if len(set(args.models))!=len(args.models) or set(args.models)-{s['id'] for s in specs}:raise ValueError('unknown or duplicate model IDs')
            specs=[s for s in specs if s['id'] in args.models]
        validation=validate_models(specs)
        save(run/'inputs/asset_checks.json',validation)
        save(run/'inputs/joint_schema.json',data.schema)
        save(run/'inputs/dataset_identity.json',{'fingerprint':data.fingerprint,'images':len(data.images),
             'persons':len(data.persons),'points':sum(int(p.mask.sum()) for p in data.persons.values()),
             'validity_conflicts':data.validity_conflicts,'source_annotation_sha256':sha(data.root/'annotations.json')})
        if args.command=='static':
            save(run/'status.json',{'state':'complete','kind':'static_assets_only','elapsed_seconds':perf_counter()-started})
            print('Static checks passed:',run,flush=True);return 0
        from .runtime import environment
        from .reporting import aggregate
        save(run/'environment.json',environment())
        count={'smoke':5,'pilot':50,'full':1000}[args.stage]
        ids=data.select(count);persons=data.expected(ids)
        config={'date':args.date,'stage':args.stage,'device':'cuda','images':count,'image_ids':ids,
                'protocol':'coco133-native-head-v2',
                'annotation_ids':[p.annotation_id for p in persons],'dataset':str(data.root),
                'dataset_fingerprint':data.fingerprint,'full_persons':len(data.persons),
                'model_ids':[s['id'] for s in specs],'warmup':args.warmup,'threads':args.threads,
                'visualizations':args.visualizations,'fp32':True,'tf32':False,'flip_test':False,
                'box_padding':1.25,'detector_used':False,'batch_size':1,
                'body_groups':data.parts+[{'id':'no_face65','label':'无脸65点子集'}],
                'joint_names':[j['name'] for j in data.joints],
                'ap_score':'mean nonnegative raw point response per evaluated part; GT box score=1; no NMS',
                'pck':'GT valid part AND v>0; error divided by unexpanded body bbox diagonal'}
        save(run/'config.json',config);save(run/'inputs/selected_annotation_ids.json',config['annotation_ids'])
        (run/'models').mkdir();successes=[];failures=[]
        for spec in specs:
            model=spec['id'];entry=run/'entries'/f'{model}.json';save(entry,spec)
            target=run/'models'/model
            print('Running model',model,flush=True)
            code=child([sys.executable,'-u','-m','wholebody_bench.worker','--config',str(run/'config.json'),
                        '--spec',str(entry),'--output',str(target)],run/'logs'/f'{model}.log',run/'code')
            if code or not (target/'result.json').is_file():
                target.mkdir(exist_ok=True)
                failures.append({'model_id':model,'reason':'worker_or_gpu_acceptance_failed','exit_code':code})
                save(target/'acceptance.json',{'state':'failed','exit_code':code})
            else:
                result=read(target/'result.json')
                if result['annotation_ids']!=config['annotation_ids'] or result['state']!='complete':raise ValueError('worker completeness failed')
                successes.append(result)
            aggregate(run,successes,failures,config)
        save(run/'status.json',{'state':'complete' if not failures else 'incomplete','date':args.date,
            'models_complete':len(successes),'target_models':len(specs),'failures':failures,'elapsed_seconds':perf_counter()-started})
        print('Saved experiment:',run,flush=True)
        return 1 if failures else 0
    except BaseException as exc:
        save(run/'failure.json',{'error_type':type(exc).__name__,'message':clean_line(str(exc)),'elapsed_seconds':perf_counter()-started})
        save(run/'status.json',{'state':'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed','error_type':type(exc).__name__})
        traceback.print_exc();print('Failure preserved:',run,flush=True);return 1
    finally:seal(run)


if __name__=='__main__':raise SystemExit(main())
