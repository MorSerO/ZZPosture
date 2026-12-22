"""Analyze paired decisions from visual.py without contacting a provider."""
import argparse
import json
from pathlib import Path

import numpy as np

from ablate import SEED, label, score

KEYS = ('shoulders', 'hips')


def paired_summary(records):
    """Use the photo as bootstrap unit, retaining its two correlated observations."""
    truth = np.asarray([[r['case']['truth'][k] for k in KEYS] for r in records])
    arms = {arm: np.array([[(r['arms'][arm]['answer'] or {}).get(k) for k in KEYS]
                           for r in records], float) for arm in 'ABCDEF'}
    arms['policy'] = np.asarray([[r['case']['allowed'][k] for k in KEYS] for r in records],float)
    arms['geometry'] = np.asarray([[label(r['case']['evidence'][1][k],1.5) for k in KEYS]
                                   for r in records], float)
    boot = np.random.default_rng(SEED).integers(len(records), size=(5000,len(records)))
    results = {}
    for arm, pred in arms.items():
        metrics = score(truth.ravel(),pred.ravel())
        metrics['correct'] = int((pred==truth).sum())
        metrics['wrong'] = metrics['answered'] - metrics['correct']
        metrics['parts'] = {k:score(truth[:,i],pred[:,i]) for i,k in enumerate(KEYS)}
        results[arm] = metrics

    changes = {}
    for a,b in [('A','B'),('B','C'),('C','D'),('D','E'),('E','F'),('D','F'),('C','geometry')]:
        measures={}
        for name, mask in [('wrong',lambda x: np.isfinite(x) & (x!=truth)),
                           ('correct',lambda x: x==truth), ('coverage',np.isfinite)]:
            diff = mask(arms[b]).astype(float)-mask(arms[a]).astype(float)
            distribution = diff.mean(1)[boot].mean(1)
            measures[name]=dict(change_pp=round(diff.mean()*100,2),
                                ci95_pp=np.round(np.quantile(distribution,[.025,.975])*100,2).tolist())
        changes[f'{b}-{a}']=measures
    return {'scores':results,'deltas':changes}


def analyze(folder, count):
    records=[json.loads(p.read_text(encoding='utf8')) for p in sorted(folder.glob('[0-9]*.json'))]
    if len(records)!=count or any('F' not in r['arms'] for r in records):
        raise ValueError(f'Expected {count} completed cases in {folder.name}')
    hashes={r['case']['image_sha256'] for r in records}
    if len(hashes)!=count or len({r['case']['runner_sha256'] for r in records})!=1:
        raise ValueError('Duplicate photo or mixed runner versions')
    result=paired_summary(records)
    result['count']=count
    result['model']=records[0]['case']['model']
    result['runner_sha256']=records[0]['case']['runner_sha256']
    usage={}
    for arm in 'ABCDF':
        requests=[r['arms'][arm] for r in records]
        if arm=='F':
            requests=[r['retry'] for r in requests if 'retry' in r]
        seconds=[r['seconds'] for r in requests]
        usage[arm]={'calls':len(requests), 'invalid':sum(r['answer'] is None for r in requests),
                    'tokens':sum(r['tokens'] or 0 for r in requests),
                    'median_s':round(float(np.median(seconds)),3) if seconds else None,
                    'p95_s':round(float(np.quantile(seconds,.95)),3) if seconds else None}
    result['usage']=usage
    # Publish only class codes on the public cases, excluding pixels and API messages.
    result['rows']=[{'annotation':r['case']['id'],
                     'truth':[r['case']['truth'][k] for k in KEYS],
                     **{a:[(r['arms'][a]['answer'] or {}).get(k) for k in KEYS] for a in 'ABCDEF'}}
                    for r in records]
    return result, hashes


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    dev,first=analyze(args.root/'visual-json',30)
    held,second=analyze(args.root/'holdout-200',200)
    if first & second:
        raise ValueError('Overlap between pilot and holdout')
    output={'development':dev,'held_out':held}
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')
    for arm,metrics in held['scores'].items():
        print(arm,metrics['correct'],metrics['wrong'],metrics['answered'],metrics['coverage'],metrics['accuracy_given_answer'])
    print(json.dumps(held['usage']))


if __name__=='__main__':
    main()
