"""用 Flash 的测试集统计：不同视角、不同人物大小下，各体态量的误差和 95% 范围的实际覆盖率。

只做推理，不训练。需要本项目的训练程序和测试数据（Flash训练/），普通使用者不用运行；结果已存进 knowledge/evidence.json。
用法：python tools/view_statistics.py [--limit N]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent; TRAIN = HERE.parent / 'Flash训练'
sys.path[:0] = [str(HERE), str(TRAIN)]
os.chdir(TRAIN)
import torch
from flash import confidence, measure_head, posture
from flash.build_data import load_role
from flash.common import load_config
from flash.train import device_for
from flash.quality import apply_calibration
from posture_harness.engine import geometry_hint

args = argparse.ArgumentParser(); args.add_argument('--limit', type=int); args = args.parse_args()
config = load_config(); device = device_for(config)
loaded = confidence.load_all(config, device); members, info = measure_head.load(config, device, loaded)
data = load_role(config, 'test')
if args.limit:
    data = {k: v[:args.limit] for k, v in data.items()}
model, head, meta, cal = loaded
ext = confidence.extract(model, config, 'test', device, data)
raw = confidence.head_outputs(head, ext['features'], device)
prob, radius, _ = apply_calibration(raw, ext['bbox'], cal, meta['tolerance'])
x = measure_head.build_inputs(config, ext['xy'], ext['bbox'], ext['features'], raw, cal, meta['tolerance'])
err, mask = measure_head.targets(config, ext, x['halfwidth'])
hw = measure_head.calibrated(measure_head.predict_raw(members, x, device), [r['multiplier'] for r in info['measures']])
mask = mask & np.isfinite(hw)
ids = [p['id'] for p in json.loads((TRAIN / 'huggingface/flash_pose/schemas/target69.json').read_text(encoding='utf-8'))['points']]


def hints(points, p):
    return [geometry_hint({'points': [{'id': i, 'x': a, 'y': b, 'probability_within_tolerance': float(q)} for i, (a, b), q in zip(ids, xy, pr)]})
            for xy, pr in zip(points, p)]


pred = hints(ext['xy'], prob); truth = hints(ext['truth'], np.ones_like(prob)); core = [ids.index(i) for i in ('C5', 'C6', 'C11', 'C12')]
labelled = ext['gt'][:, core].all(1)
view = np.array([h['view'] if h['reliable'] else 'unclear' for h in pred]); height = ext['bbox'][:, 3]
unit = np.array([180 / np.pi if posture.report_units(n) == 'deg' else 1.0 for n in posture.NAMES])
groups = {'all': np.ones(len(view), bool)} | {f'view:{v}': view == v for v in ('front', 'back', 'side', 'oblique', 'unclear')}
groups |= {'height:<150': height < 150, 'height:150-300': (height >= 150) & (height < 300), 'height:>=300': height >= 300,
           'view:front_back,height>=300': np.isin(view, ['front', 'back']) & (height >= 300), 'view:side,height>=300': (view == 'side') & (height >= 300),
           'legs_straight,front_back': np.isin(view, ['front', 'back']) & np.array([h['posture'] == 'legs_straight' for h in pred])}
out = {'date': __import__('datetime').date.today().isoformat(), 'people': len(view), 'note': '测试集为 COCO 生活照，使用人工框。视角按预测点的几何比例划分。',
       'weights_sha256': json.loads((TRAIN / 'huggingface/config.json').read_text(encoding='utf-8'))['weights_sha256'],
       'group_people': {g: int(m.sum()) for g, m in groups.items()},
       'view_agreement': {}, 'measures': {}}
names = ('front', 'back', 'side', 'oblique'); t = np.array([h['view'] for h in truth]); ok = labelled & (view != 'unclear')
out['view_agreement'] = {a: {b: int((ok & (t == a) & (view == b)).sum()) for b in names} for a in names}
for k, name in enumerate(posture.NAMES):
    rows = {}
    for g, m in groups.items():
        sel = m & mask[:, k]
        if sel.sum() < 30:
            continue
        e, w = err[sel, k] * unit[k], hw[sel, k] * unit[k]
        rows[g] = {'n': int(sel.sum()), 'coverage': round(float((e <= w).mean()), 3), 'error_median': round(float(np.median(e)), 4),
                   'error_p90': round(float(np.quantile(e, .9)), 4), 'halfwidth_quantiles': [round(float(q), 4) for q in np.quantile(w, [.1, .25, .5, .75, .9])]}
    out['measures'][name] = {'unit': posture.report_units(name), 'groups': rows}
target = HERE / ('knowledge/evidence.json' if not args.limit else 'runs/evidence_try.json'); target.parent.mkdir(exist_ok=True)
target.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps({k: out[k] for k in ('group_people', 'view_agreement')}, ensure_ascii=False))
for name, r in out['measures'].items():
    print(f'{name:<27}', ' '.join(f"{g.split(':')[-1][:14]}:{v['n']}/{v['coverage']:.2f}/{v['error_median']:.3g}/{v['halfwidth_quantiles'][2]:.3g}" for g, v in r['groups'].items() if g in ('all', 'view:front', 'view:back', 'view:side', 'view:oblique', 'view:unclear', 'view:front_back,height>=300', 'legs_straight,front_back')))
