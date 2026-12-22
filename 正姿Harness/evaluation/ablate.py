"""Paired offline experiments using archived predictions, annotations and tool traces."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))
from posture_harness import checkup, knowledge

LINES = {'shoulders': (5, 6), 'hips': (11, 12)}
SEED = 69437


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def angle(points, pair):
    # Signed angle in image coordinates. Reversing the endpoint order must not change it.
    x, y = points[pair[1]] - points[pair[0]]
    return float((np.degrees(np.arctan2(y, x)) + 90) % 180 - 90)


def label(value, threshold):
    if abs(value) < threshold:
        return 0
    return 1 if value > 0 else -1


def samples(project):
    folder = project / '133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001'
    pred = project / 'Flash训练/work/reports/flash_test133_predictions.npz'
    annotations = folder / 'annotations.json'
    masks = folder / 'validity_masks.jsonl'
    ann = {a['id']: a for a in json.loads(annotations.read_text(encoding='utf8'))['annotations']}
    valid = {r['annotation_id']: r['valid_mask'] for r in map(json.loads, masks.read_text(encoding='utf8').splitlines())}
    rows = []
    with np.load(pred, allow_pickle=False) as a:
        images = np.unique(a['image'])
        calibrate = set(np.random.default_rng(SEED).permutation(images)[:len(images)//3])
        ids = a['people']
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate prediction IDs')
        for aid, image, pixels in zip(ids, a['image'], a['flash_flip'], strict=True):
            ref = ann[int(aid)]
            if ref['image_id'] != image:
                raise ValueError('Image ID mismatch')
            points = np.asarray(ref['keypoints']).reshape(17, 3)[:, :2]
            for key, pair in LINES.items():
                i, j = pair
                if not valid[int(aid)][i] or not valid[int(aid)][j]:
                    continue
                if np.linalg.norm(points[j] - points[i]) < 15:
                    continue
                if not np.isfinite(pixels[[i, j]]).all():
                    raise ValueError('Invalid cached prediction')
                rows.append(dict(item=key, image=int(image), person=int(aid), calibration=image in calibrate,
                                 truth=angle(points, pair), predicted=angle(pixels, pair)))
    return rows, {f.name: sha(f) for f in (pred, annotations, masks)}


def widths(rows):
    errors = [abs((r['predicted'] - r['truth'] + 90) % 180 - 90) for r in rows if r['calibration']]
    return {f'range{q}': round(float(np.quantile(errors, q/100, method='higher')), 2) for q in (50,80,95)}


def decisions(key, value, ranges):
    item = knowledge.table('checkup')['items'][key]
    threshold = item['grades'][0]
    v = round(abs(value), 2)
    sign = 1 if value > 0 else -1
    # The legacy zero-reference rule in 084f6c6. Its None was rendered as 'ok'.
    legacy = sign if v >= threshold and v > ranges['range50'] else 0
    out = dict(point=label(value, threshold), legacy=legacy)
    if hasattr(checkup, 'classify'):
        m = dict(value=v, measure=item['measure'], raw_direction='本人左侧较低', **ranges)
        decision = checkup.classify(item, m, dict(posture='standing',view='front'))
        state = decision['state']
        out['new'] = 0 if state == 'ok' else sign if state == 'off' else None
        out['with_possible'] = sign if state == 'possible' else out['new']
    return out


def score(truth, output):
    n = len(truth)
    answered = np.isfinite(output)
    positive = answered & (output != 0)
    correct = output == truth
    tp = int((positive & correct).sum())
    positives = int((truth != 0).sum())
    def ratio(num, den):
        return round(float(num / den), 5) if den else None
    return dict(n=n, answered=int(answered.sum()), coverage=ratio(answered.sum(),n),
                accuracy_given_answer=ratio(correct.sum(),answered.sum()),
                wrong_per_case=ratio((answered & ~correct).sum(),n),
                false_normal=int(((output == 0) & (truth != 0)).sum()),
                reversed=int((positive & (output == -truth)).sum()),
                precision=ratio(tp,positive.sum()), recall=ratio(tp,positives),
                f1=ratio(2*tp,positive.sum()+positives))


def paired_ci(rows, y, old, new):
    _, images = np.unique([r['image'] for r in rows], return_inverse=True)
    errors = lambda a: (np.isfinite(a) & (a != y)).astype(float)
    diff = np.bincount(images, weights=errors(new)-errors(old))
    sizes = np.bincount(images)
    draw = np.random.default_rng(SEED).integers(len(sizes),size=(2000,len(sizes)))
    delta = diff[draw].sum(1) / sizes[draw].sum(1)
    return np.quantile(delta, [0.025,0.975]).round(5).tolist()


def trace_ablation(folder):
    # Paired intervention on logged trajectories: disable all retries after first submission.
    traces = []
    for i in range(1,25):
        path = folder / f'2026-12-13_{i:03d}' / 'log.jsonl'
        if not path.exists():
            continue
        log = list(map(json.loads, path.read_text(encoding='utf8').splitlines()))
        attempts = [r for r in log if r.get('event')=='tool' and r.get('name')=='submit_report']
        accepted = [not r.get('failed') and r['result'].get('accepted') is True for r in attempts]
        traces.append(dict(run=path.parent.name, sha256=sha(path), attempts=len(attempts),
                           first=bool(accepted and accepted[0]), final=any(accepted),
                           turns=sum(r['event']=='llm' for r in log)))
    return traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=HARNESS.parent)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    rows, sources = samples(args.project)
    output = {'seed':SEED,'source_sha256':sources,'metrics':{}}
    args.out.mkdir(parents=True,exist_ok=True)
    traces = trace_ablation(args.project/'正姿Harness/runs')
    output['replay'] = traces
    if hasattr(checkup, 'classify'):
        from views import study
        pairs = study()
        output['paired_fixtures'] = {}
        for name in sorted({r['case'] for r in pairs}):
            group = [r for r in pairs if r['case'] == name]
            output['paired_fixtures'][name] = {'n':len(group),'passed':sum(r['passed'] for r in group)}
        (args.out/'views.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        if not all(r['passed'] for r in pairs):
            raise ValueError('Cross-view regression; inspect views.json')
    for key in LINES:
        subset = [r for r in rows if r['item']==key]
        ranges = widths(subset)
        test = [r for r in subset if not r['calibration']]
        threshold = knowledge.table('checkup')['items'][key]['grades'][0]
        labels = np.array([label(r['truth'], threshold) for r in test])
        result = [decisions(key, r['predicted'], ranges) for r in test]
        arms = {arm:np.array([r[arm] for r in result],float) for arm in result[0]}
        metrics = {arm:score(labels,pred) for arm,pred in arms.items()}
        if 'new' in arms:
            metrics['delta_wrong_ci'] = paired_ci(test,labels,arms['legacy'],arms['new'])
        output['metrics'][key] = dict(calibration_n=len(subset)-len(test), threshold=threshold, **ranges, **metrics)
        for r, choice in zip(test,result):
            r['choices']=choice
    output['fusion_sha256'] = sha(HARNESS/'posture_harness/fusion.py')
    output['rules_sha256'] = sha(Path(checkup.__file__))
    output['thresholds_sha256'] = sha(knowledge.FOLDER/'checkup.yaml')
    for name, data in [('summary',output),('cases',rows)]:
        (args.out/f'{name}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(output['metrics'],indent=2))
    print('Logged runs / first / eventual',len(traces),sum(t['first'] for t in traces),sum(t['final'] for t in traces))


if __name__=='__main__':
    main()
