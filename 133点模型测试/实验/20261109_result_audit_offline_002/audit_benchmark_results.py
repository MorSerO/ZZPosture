"""Recompute saved 133-point coordinates without executing a model."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'实验程序'))
from wholebody_bench.io_utils import read,save,sha,create_run,seal
from wholebody_bench.data_metrics import Dataset
import numpy as np


def audit(run,data):
    config=read(run/'config.json');status=read(run/'status.json')
    if status['state']!='complete':raise ValueError('target is not a complete benchmark')
    if data.fingerprint!=config['dataset_fingerprint']:raise ValueError('cohort identity differs')
    ids=config['annotation_ids'];expected=data.expected(config['image_ids'])
    if ids!=[p.annotation_id for p in expected]:raise ValueError('annotation order differs')
    rows=[]
    for model in config['model_ids']:
        folder=run/'models'/model;result=read(folder/'result.json');summary=result['summary']
        if result['annotation_ids']!=ids:raise ValueError('incomplete or differently ordered model')
        predictions=[json.loads(s) for s in (folder/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        if [r['annotation_id'] for r in predictions]!=ids:raise ValueError('raw prediction IDs differ')
        if [r['image_id'] for r in predictions]!=[p.image_id for p in expected]:raise ValueError('image correspondence differs')
        xy=np.array([r['keypoints_2d'] for r in predictions],np.float64)
        scores=np.array([r['keypoint_responses'] for r in predictions],np.float64)
        reference=np.stack([p.reference for p in expected]);mask=np.stack([p.mask for p in expected])
        errors=np.sqrt(np.sum((xy-reference)**2,axis=-1))
        normalized=errors/np.array([np.hypot(*p.bbox[2:]) for p in expected])[:,None]
        if xy.shape!=(len(ids),133,2) or not np.isfinite(xy).all():raise ValueError('invalid saved coordinates')
        with np.load(folder/'predictions.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['annotation_ids'],ids)
            np.testing.assert_array_equal(z['valid_masks'],mask)
            np.testing.assert_allclose(z['keypoints'],xy,atol=0,rtol=0)
            np.testing.assert_allclose(z['responses'],scores,atol=0,rtol=0)
            np.testing.assert_allclose(z['errors_px'],errors,atol=1e-12)
            np.testing.assert_allclose(z['normalized_errors'],normalized,atol=1e-12)
        values={'pck_bboxdiag_005_pct':float(np.mean(normalized[mask]<=.05)*100),
                'pck_bboxdiag_010_pct':float(np.mean(normalized[mask]<=.10)*100),
                'mean_error_px':float(errors[mask].mean()),'normalized_mean_error':float(normalized[mask].mean())}
        for key,value in values.items():np.testing.assert_allclose(value,summary[key],atol=1e-12)
        for key in ['preprocess','inference','decode','total']:
            prefix='pose_pipeline' if key=='total' else key
            timings=np.array([r[key+'_ms'] for r in predictions])
            np.testing.assert_allclose(timings.mean(),summary['mean_'+prefix+'_ms'],atol=1e-12)
            np.testing.assert_allclose(np.percentile(timings,95),summary['p95_'+prefix+'_ms'],atol=1e-12)
        with (folder/'per_body_part.csv').open(encoding='utf-8-sig',newline='') as f:
            groups={r['body_part_id']:r for r in csv.DictReader(f)}
        for group in data.parts:
            selected=slice(group['start'],group['end_exclusive']);valid=mask[:,selected]
            row=groups[group['id']]
            if int(row['labelled_keypoints'])!=int(valid.sum()):raise ValueError('part denominator differs')
            if valid.any():
                np.testing.assert_allclose(float(row['pck_bboxdiag_005_pct']),np.mean(normalized[:,selected][valid]<=.05)*100,atol=1e-12)
        trace=read(folder/'profile/trace.json');gpu=0;cpu_heavy=[]
        heavy={'Conv','FusedConv','NhwcConv','ConvTranspose','MatMul','FusedMatMul','Gemm','Attention','MultiHeadAttention'}
        for event in trace:
            args=event.get('args',{})
            if args.get('op_name') in heavy:
                if args.get('provider')=='CUDAExecutionProvider':gpu+=1
                elif args.get('provider')=='CPUExecutionProvider':cpu_heavy.append(args['op_name'])
        if not gpu or cpu_heavy:raise ValueError('independent GPU audit failed')
        acceptance=read(folder/'profile/acceptance.json')
        if acceptance['cuda_heavy_events']!=gpu or acceptance['state']!='passed':raise ValueError('provider report differs')
        if min(e['ts'] for e in trace if 'ts' in e)!=0:raise ValueError('trace is not relative')
        rows.append({'model_id':model,'persons':len(ids),'valid_points':int(mask.sum()),
                     'cuda_heavy_events':gpu,'cpu_heavy_events':0,'recomputed_metrics':values,'state':'passed'})
    for relative,digest in read(run/'checksums.json').items():
        target=(run/relative).resolve()
        if not target.is_relative_to(run.resolve()) or sha(target)!=digest:raise ValueError('run file changed: '+relative)
    return {'run_id':run.name,'state':'passed','models':rows,'original_run_files_changed':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args();record=create_run('result_audit','offline');started=perf_counter()
    shutil.copyfile(__file__,record/'audit_benchmark_results.py')
    save(record/'status.json',{'state':'running'})
    try:
        data=Dataset(ROOT/'数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001',verify=True)
        results=[audit(p.resolve(),data) for p in args.runs]
        save(record/'audit.json',results)
        save(record/'status.json',{'state':'complete','elapsed_seconds':perf_counter()-started})
        print('Independent audit passed:',record)
    except Exception as exc:
        save(record/'status.json',{'state':'failed','error_type':type(exc).__name__,'message':str(exc)})
        raise
    finally:seal(record)


if __name__=='__main__':main()
