"""95% 范围之外，再求 80% 和 50% 范围，并检查“说某一侧低”时方向对不对。

缩放系数在 calibration_prob 上求，在 test 上检验，两批人不重叠。只做推理，不训练。
需要本项目的训练程序和数据（Flash训练/），普通使用者不用运行；结果已存进 knowledge/levels.json。
"""
import datetime, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent; TRAIN = HERE.parent / 'Flash训练'
sys.path[:0] = [str(HERE), str(TRAIN)]; os.chdir(TRAIN)
import torch
from flash import confidence, measure_head, posture
from flash.build_data import load_role
from flash.common import load_config
from flash.quality import apply_calibration
from flash.train import device_for
from posture_harness.engine import geometry_hint

config = load_config(); device = device_for(config); loaded = confidence.load_all(config, device); members, info = measure_head.load(config, device, loaded)
model, head, meta, cal = loaded; ids = [p['id'] for p in json.loads((TRAIN / 'huggingface/flash_pose/schemas/target69.json').read_text(encoding='utf-8'))['points']]
SYMMETRIC = ['shoulder_line', 'hip_line', 'shoulder_vs_hip_line', 'trunk_axis', 'trunk_shift', 'head_offset', 'head_over_pelvis', 'leg_length_diff']


def run(role):
    data = load_role(config, role); ext = confidence.extract(model, config, role, device, data); raw = confidence.head_outputs(head, ext['features'], device)
    prob, _, _ = apply_calibration(raw, ext['bbox'], cal, meta['tolerance']); x = measure_head.build_inputs(config, ext['xy'], ext['bbox'], ext['features'], raw, cal, meta['tolerance'])
    err, mask = measure_head.targets(config, ext, x['halfwidth']); hw = measure_head.calibrated(measure_head.predict_raw(members, x, device), [r['multiplier'] for r in info['measures']])
    hint = [geometry_hint({'points': [{'id': i, 'x': a, 'y': b, 'probability_within_tolerance': float(q)} for i, (a, b), q in zip(ids, xy, pr)]}) for xy, pr in zip(ext['xy'], prob)]
    value = lambda v: posture.compute(torch.as_tensor(v, dtype=torch.float64)).numpy()
    return {'err': err, 'hw': hw, 'mask': mask & np.isfinite(hw), 'pred': value(ext['xy']), 'truth': value(ext['truth']), 'height': ext['bbox'][:, 3],
            'view': np.array([h['view'] if h['reliable'] else 'unclear' for h in hint]), 'straight': np.array([h['posture'] == 'legs_straight' for h in hint])}


def signed(name, v):
    """参照值为 0 的有符号数。"""
    m = next(m for m in posture.MEASURES if m['name'] == name); wrap = lambda x, p: (x + p / 2) % p - p / 2
    return wrap(v, np.pi) if m['kind'] in ('line', 'relline') else wrap(v + np.pi / 2, 2 * np.pi) if m['kind'] == 'vector' else v


fit, test = run('calibration_prob'), run('test'); out = {'date': datetime.date.today().isoformat(), 'note': '系数乘以 95% 范围得到 80% 和 50% 范围；在 calibration_prob 上求，在 test 上检验', 'measures': {}, 'direction': {}}
for k, name in enumerate(posture.NAMES):
    m = fit['mask'][:, k]
    if m.sum() < 100:
        continue
    r = np.sort(fit['err'][m, k] / fit['hw'][m, k]); q = lambda c: float(r[min(len(r) - 1, int(np.ceil((len(r) + 1) * c)) - 1)]); t = test['mask'][:, k]; rt = test['err'][t, k] / test['hw'][t, k]
    row = {'f80': round(q(.8), 4), 'f50': round(q(.5), 4)}
    if t.sum() >= 100:
        row['test'] = {'n': int(t.sum()), 'coverage80': round(float((rt <= row['f80']).mean()), 3), 'coverage50': round(float((rt <= row['f50']).mean()), 3)}
        for v in ('front', 'back', 'side', 'oblique'):
            s = t & (test['view'] == v)
            if s.sum() >= 60:
                z = test['err'][s, k] / test['hw'][s, k]; row['test'][f'coverage80_{v}'] = round(float((z <= row['f80']).mean()), 3)
    out['measures'][name] = row
frontal = np.isin(test['view'], ['front', 'back'])
for name in SYMMETRIC:
    k = posture.NAMES.index(name); s = test['mask'][:, k] & frontal & (test['straight'] if name == 'leg_length_diff' else True); p, g, hw = signed(name, test['pred'][s, k]), signed(name, test['truth'][s, k]), test['hw'][s, k]; row = {'people': int(s.sum())}
    f = out['measures'][name]
    for label, lo, hi in (('95', 1.0, 1e9), ('80_to_95', f['f80'], 1.0), ('50_to_80', f['f50'], f['f80']), ('below_50', 0.0, f['f50'])):
        z = (np.abs(p) > lo * hw) & (np.abs(p) <= hi * hw); row[label] = {'share': round(float(z.mean()), 3), 'n': int(z.sum()), 'same_direction': round(float((np.sign(p[z]) == np.sign(g[z])).mean()), 3) if z.sum() else None}
    out['direction'][name] = row
(HERE / 'knowledge/levels.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
for n, r in out['measures'].items():
    print(n, r)
print()
for n, r in out['direction'].items():
    print(n, r)
deg = 180 / np.pi
for name in ('shoulder_line', 'hip_line', 'trunk_axis', 'shoulder_vs_hip_line'):
    k = posture.NAMES.index(name); print(name, '正背面站直 按人物高度：', [(f'{a}-{b}', int(s.sum()), '误差中位', round(float(np.median(test['err'][s, k]) * deg), 2), '95%范围中位', round(float(np.median(test['hw'][s, k]) * deg), 2))
        for a, b in ((0, 150), (150, 300), (300, 2000)) for s in [test['mask'][:, k] & frontal & test['straight'] & (test['height'] >= a) & (test['height'] < b)] if s.sum() > 15])
