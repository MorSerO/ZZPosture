"""Controller: immutable inputs, separate worker processes, complete output records."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np

from .data_metrics import GPADataset
from .io_utils import EXPERIMENT, PROGRAM, checked_model_path, ensure_model, new_run, read_json, save_json, sha256, source_snapshot, safe_log_line, write_csv

DEFAULT_DATASET=EXPERIMENT/'数据/GPA/subsets/gpa_cropped_test_1000_20261108_001'
PLACEMENT=re.compile(r'\((_?FusedConv2D|_?FusedDepthwiseConv2dNative|_MklNativeFusedConv2D|Conv2D|DepthwiseConv2dNative|MatMul|BatchMatMulV2|Einsum)\).*?device:(GPU|CPU):(\d+)')


def child_process(command, log_path, cwd=PROGRAM):
    proof=Counter();examples=[];capturing=False
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['PYTHONDONTWRITEBYTECODE']='1';env['PYTHONUTF8']='1';env['PYTHONIOENCODING']='utf-8'
    process=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,encoding='utf-8',errors='replace',env=env,bufsize=1)
    try:
        with Path(log_path).open('x',encoding='utf-8') as log:
            for raw in process.stdout:
                line=safe_log_line(raw)
                if line.startswith('@@METRABS_EVENT@@'):
                    payload=json.loads(line.removeprefix('@@METRABS_EVENT@@'))
                    if payload['event']=='placement_start':capturing=True
                    if payload['event']=='placement_end':capturing=False
                    log.write(line+'\n');log.flush()
                    if payload['event'] in {'stage','progress','computed','placement_start','placement_end'}:
                        print(payload,flush=True)
                    continue
                match=PLACEMENT.search(line)
                if match and capturing:
                    op,device,index=match.groups();proof[f'{op}:{device}:{index}']+=1
                    if len(examples)<60:examples.append({'op':op,'device':f'{device}:{index}'})
                    continue
                # Keep diagnostics, but not millions of placement-only control nodes.
                if re.search(r': \([A-Za-z0-9_]+\).*device:(?:CPU|GPU):',line):continue
                log.write(line+'\n');log.flush()
                if any(token in line for token in ['Traceback','Error','missing','failed','RuntimeError']):
                    print(line[:800],flush=True)
            code=process.wait()
    except BaseException:
        # Only terminate the worker created by this controller on interruption.
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
        raise
    finally:
        if process.stdout is not None:
            process.stdout.close()
    return code,{'heavy_op_placement_counts':dict(proof),'examples':examples,
                 'evidence_scope':'model load and first actual pose call; detector not invoked',
                 'control_ops_may_use_cpu':True}


def accept_gpu_proof(proof):
    counts=proof['heavy_op_placement_counts']
    gpu_conv=sum(v for k,v in counts.items() if 'conv2d' in k.split(':')[0].lower() and ':GPU:' in k)
    cpu_conv=sum(v for k,v in counts.items() if 'conv2d' in k.split(':')[0].lower() and ':CPU:' in k)
    return gpu_conv>0 and cpu_conv==0


def model_catalog(ids):
    data=read_json(PROGRAM/'models.json')
    all_entries=data['models']
    if ids==['all']:return all_entries
    requested=set(ids)
    if len(requested)!=len(ids) or requested-{x['id'] for x in all_entries}:
        raise ValueError('duplicate or unknown model IDs')
    return [x for x in all_entries if x['id'] in requested]


def static_inputs(dataset, entries):
    source=GPADataset(dataset,verify_hashes=True)
    archives=[]
    for entry in entries:
        path=checked_model_path(entry['archive'])
        if path.stat().st_size!=entry['archive_bytes'] or sha256(path)!=entry['archive_sha256']:
            raise ValueError(f"model archive changed: {entry['id']}")
        archives.append({'model_id':entry['id'],'sha256':entry['archive_sha256'],
                         'archive_bytes':entry['archive_bytes'],'unpacked_bytes':entry['unpacked_bytes'],
                         'custom_op_candidates':entry['custom_op_candidates']})
    return source,{'dataset':source.audit,'archives':archives,'static_only':True,
                   'tensorflow_load_tested':False,'model_inference_tested':False}


def aggregate(run, successes, failures, config):
    from .reporting import aggregate_results
    return aggregate_results(run, successes, failures, config)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['static','prepare','check','run'],nargs='?',default='run')
    parser.add_argument('--stage',choices=['smoke','pilot','full'],default='full')
    parser.add_argument('--device',choices=['gpu','cpu'],default='gpu')
    parser.add_argument('--models',nargs='+',default=['all'])
    parser.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if args.warmup<1 or args.threads<1:parser.error('warmup and threads must be positive')
    entries=model_catalog(args.models)
    stage=args.command if args.command!='run' else args.stage
    run=new_run(stage,args.device if args.command!='static' else 'offline')
    started=perf_counter()
    save_json(run/'status.json',{'state':'running','date':date.today().isoformat(),'command':args.command})
    (run/'logs').mkdir();(run/'inputs').mkdir();(run/'entries').mkdir()
    code_hashes=source_snapshot(run/'code')
    save_json(run/'code_hashes.json',code_hashes)
    (run/'command.txt').write_text(json.dumps(sys.argv,ensure_ascii=False)+'\n',encoding='utf-8')
    try:
        dataset_path=args.dataset.resolve() if args.dataset.is_absolute() else (EXPERIMENT/args.dataset).resolve()
        dataset,audit=static_inputs(dataset_path,entries)
        save_json(run/'inputs/static_audit.json',audit)
        save_json(run/'inputs/models.json',{'models':entries})
        if args.command=='static':
            save_json(run/'status.json',{'state':'complete','kind':'static_checks_only','elapsed_seconds':perf_counter()-started})
            print('Static integrity checks passed:',run,flush=True)
            return 0
        if args.command=='check':
            code,_=child_process([sys.executable,'-u','-m','metrabs_bench.check_runtime','--device',args.device,
                    '--output',str(run/'environment.json'),'--cache',str(EXPERIMENT/'.cache'),
                    '--threads',str(args.threads)],run/'logs/runtime.log')
            if code:raise RuntimeError('environment check failed; inspect the saved runtime log')
            save_json(run/'status.json',{'state':'complete','kind':'runtime_convolution_check','elapsed_seconds':perf_counter()-started})
            print('Environment check passed:',run,flush=True)
            return 0
        prepared={}
        for entry in entries:
            print('Checking/preparing local model',entry['id'],flush=True)
            prepared[entry['id']]=ensure_model(entry)
        save_json(run/'prepared_models.json',{k:str(v) for k,v in prepared.items()})
        if args.command=='prepare':
            save_json(run/'status.json',{'state':'complete','kind':'safe_asset_extraction_only','elapsed_seconds':perf_counter()-started})
            print('Model assets prepared:',run,flush=True)
            return 0
        count={'smoke':5,'pilot':50,'full':1000}[args.stage]
        selected=dataset.select_samples(count)
        config={'stage':args.stage,'device':args.device,'model_ids':[entry['id'] for entry in entries],'dataset':str(dataset_path),'images':count,
                'dataset_fingerprint':dataset.fingerprint,'selected_annotation_ids':[x.annotation_id for x in selected],
                'warmup':args.warmup,'threads':args.threads,'box_padding':1.25,'num_aug':1,
                'skeleton':'gpa_34','runtime_cache':str(EXPERIMENT/'.cache'),'framework_seed':20261108,'deterministic_ops':True,
                'source_resolution_wh':[256,256],'frame':'camera','units_3d':'millimeters',
                'distortion_coefficients':[0.,0.,0.,0.,0.],'detector_used':False,'tf32_enabled':False,
                'exported_precision':'mixed; no forced recast of saved weights'}
        save_json(run/'config.json',config)
        save_json(run/'inputs/selected_samples.json',[{'image_id':s.image_id,'annotation_id':s.annotation_id,
                   'file_name':s.image_path.relative_to(dataset.root).as_posix(),'camera_id':s.camera_id,
                   'image_sha256':s.image_sha256,'tight_bbox_xywh':s.bbox_xywh.tolist(),'bbox_diagonal':s.bbox_diag,
                   'intrinsic_matrix':s.intrinsic.tolist()} for s in selected])
        (run/'models').mkdir()
        successes=[];failures=[]
        for entry in entries:
            model_id=entry['id'];entry_path=run/'entries'/f'{model_id}.json'
            save_json(entry_path,entry)
            worker_config={**config,'model_path':str(prepared[model_id])}
            worker_path=run/'entries'/f'{model_id}_config.json'
            save_json(worker_path,worker_config)
            target=run/'models'/model_id
            print('Running',model_id,flush=True)
            code,proof=child_process([sys.executable,'-u','-m','metrabs_bench.worker','--config',str(worker_path),
                    '--entry',str(entry_path),'--output',str(target)],run/'logs'/f'{model_id}.log')
            save_json(run/'logs'/f'{model_id}_placement.json',proof)
            reason=None
            if code or not (target/'result.json').exists():reason='worker_failed'
            elif args.device=='gpu' and not accept_gpu_proof(proof):reason='gpu_convolution_placement_not_verified'
            if reason:
                failures.append({'model_id':model_id,'reason':reason,'exit_code':code})
                save_json(target/'acceptance.json',{'state':'failed','reason':reason})
            else:
                result=read_json(target/'result.json')
                if result['annotation_ids']!=config['selected_annotation_ids']:
                    raise ValueError('worker output sample set changed')
                successes.append(result)
                save_json(target/'acceptance.json',{'state':'passed','gpu_proof_required':args.device=='gpu'})
            aggregate(run,successes,failures,config)
        save_json(run/'status.json',{'state':'complete' if not failures else 'failed','models_computed':len(successes),
                  'failed_models':failures,'elapsed_seconds':perf_counter()-started})
        print('Saved experiment:',run,flush=True)
        return 1 if failures else 0
    except BaseException as exc:
        save_json(run/'failure.json',{'state':'failed','error_type':type(exc).__name__,'message':str(exc),
                                      'elapsed_seconds':perf_counter()-started})
        save_json(run/'status.json',{'state':'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed','error_type':type(exc).__name__})
        traceback.print_exc()
        print('Failure record preserved:',run,flush=True)
        return 1
    finally:
        checksums={p.relative_to(run).as_posix():sha256(p) for p in run.rglob('*')
                   if p.is_file() and p != run/'checksums.json' and '__pycache__' not in p.parts}
        save_json(run/'checksums.json',checksums)


if __name__=='__main__':raise SystemExit(main())
