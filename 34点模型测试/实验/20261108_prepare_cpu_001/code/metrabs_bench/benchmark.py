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
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['PYTHONDONTWRITEBYTECODE']='1'
    process=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,encoding='utf-8',errors='replace',env=env,bufsize=1)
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
    return code,{'heavy_op_placement_counts':dict(proof),'examples':examples,
                 'evidence_scope':'first actual model call; detector bypassed',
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
    rows=[value['summary'] for value in successes]
    save_json(run/'summary.json',{'state':'complete' if not failures else 'incomplete',
              'models':successes,'failed_models':failures,'config':config})
    if rows:write_csv(run/'summary.csv',rows)
    text=['# MeTRAbs GPA34实验记录','',f"日期：{date.today().isoformat()}",
          f"阶段：{config['stage']}；设备：{config['device']}；目标样本数：{config['images']}。",'',
          f"成功模型：{len(successes)}；失败或未通过验收：{len(failures)}。",'',
          '输入是固定GPA裁剪子集，源图256×256，五个相机组均衡；不是全局随机标准测试集。',
          '调用estimate_poses并提供共同参考点紧框扩1.25及真实裁剪内参；无检测器。',
          'num_aug=1沿用导出API的单增强路径，不能称完全无增强；图内采用原包混合精度。','',
          '| 模型 | PCK .05 % | root MPJPE mm | PA MPJPE mm | API均值 ms | API P95 ms |',
          '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        text.append(f"| {row['model_id']} | {row['pck_bboxdiag_005']*100:.3f} | {row['root_relative_mpjpe_mm']:.3f} | {row['pa_mpjpe_mm']:.3f} | {row['mean_pose_api_ms']:.3f} | {row['p95_pose_api_ms']:.3f} |")
    if failures:
        text+=['','本轮不完整，失败记录保留，不能把成功部分冒充完整四模型结果。']
        text+=[f"- {x['model_id']}：{x['reason']}" for x in failures]
    text+=['','PCK归一化为未扩紧框对角线；3D root指标减各自pelv根点；PA只允许正常旋转、尺度和平移，不允许镜像。',
           'API计时同步读取2D/3D输出，包含框内裁剪、网络、解码与还原，不含磁盘读图和评分；不是纯骨干前向时间。',
           '精度、模型加载/首次执行/预热、逐样本计时及原始预测见各模型子目录。']
    (run/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    if rows:
        estimates=[]
        for row in rows:
            setup=max(0.,row['worker_wall_seconds']-row['measured_loop_seconds'])
            estimate=setup+row['measured_loop_seconds']*1000/config['images']
            estimates.append({'model_id':row['model_id'],'estimated_1000_seconds':estimate})
        save_json(run/'runtime_estimate.json',{'basis_images':config['images'],'target_images':1000,
                   'measured_inference':True,'models':estimates,'sum_estimated_seconds':sum(x['estimated_1000_seconds'] for x in estimates),
                   'limitation':'excludes future environment changes; cold compilation and shared cache can vary'})
        os.environ['MPLCONFIGDIR']=str(EXPERIMENT/'.cache/matplotlib')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure,ax=plt.subplots(figsize=(8,5))
        for row in rows:
            ax.scatter(row['mean_pose_api_ms'],row['root_relative_mpjpe_mm'])
            ax.annotate(row['model_id'],(row['mean_pose_api_ms'],row['root_relative_mpjpe_mm']),fontsize=8)
        ax.set_xlabel('Pose API latency (ms/person)');ax.set_ylabel('Root-relative MPJPE (mm; lower is better)')
        ax.grid(alpha=.25);figure.tight_layout()
        figure.savefig(run/'accuracy_speed.png',dpi=160,metadata={'Software':None});plt.close(figure)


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
        config={'stage':args.stage,'device':args.device,'dataset':str(dataset_path),'images':count,
                'dataset_fingerprint':dataset.fingerprint,'selected_annotation_ids':[x.annotation_id for x in selected],
                'warmup':args.warmup,'threads':args.threads,'box_padding':1.25,'num_aug':1,
                'skeleton':'gpa_34','runtime_cache':str(EXPERIMENT/'.cache'),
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
        checksums={p.relative_to(run).as_posix():sha256(p) for p in run.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        save_json(run/'checksums.json',checksums)
        print('Saved experiment:',run,flush=True)
        return 1 if failures else 0
    except BaseException as exc:
        save_json(run/'failure.json',{'state':'failed','error_type':type(exc).__name__,'message':str(exc),
                                      'elapsed_seconds':perf_counter()-started})
        save_json(run/'status.json',{'state':'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed','error_type':type(exc).__name__})
        traceback.print_exc()
        print('Failure record preserved:',run,flush=True)
        return 1


if __name__=='__main__':raise SystemExit(main())
