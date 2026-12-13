"""为“从头到脚检查”准备数据：放大头肩后脸部指标的范围、补充两项的范围，以及站立照里别人的数值分布。

范围系数在 calibration_prob 上求，在 test 上检验；站立照来自 POLAR 公开照片。只做推理，不训练。
需要本项目的训练程序和数据，普通使用者不用运行；结果写进 knowledge/levels.json 和 knowledge/reference.json。
先运行 confidence_levels.py 和 reference_people.py，再运行这一个。
"""
import datetime, json, os, random, sys, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore'); HERE = Path(__file__).resolve().parent.parent; TRAIN = HERE.parent / 'Flash训练'; KNOW = HERE / 'knowledge'
sys.path[:0] = [str(HERE), str(TRAIN)]; os.chdir(TRAIN)
import torch
from flash import confidence, measure_head, posture
from flash.build_data import load_role
from flash.common import load_config
from flash.quality import apply_calibration
from flash.train import device_for
from posture_harness import config as settings, engine, extra, knowledge, measures

config = load_config(); device = device_for(config); loaded = confidence.load_all(config, device); members, info = measure_head.load(config, device, loaded); model, head, meta, cal = loaded
ids = sorted(posture._IDS, key=posture._IDS.get)


def run(role, data):
    ext = confidence.extract(model, config, role, device, data); raw = confidence.head_outputs(head, ext['features'], device); prob, radius, _ = apply_calibration(raw, ext['bbox'], cal, meta['tolerance'])
    x = measure_head.build_inputs(config, ext['xy'], ext['bbox'], ext['features'], raw, cal, meta['tolerance']); err, mask = measure_head.targets(config, ext, x['halfwidth'])
    hw = measure_head.calibrated(measure_head.predict_raw(members, x, device), [r['multiplier'] for r in info['measures']]); return {**ext, 'prob': prob, 'radius': radius, 'err': err, 'hw': hw, 'mask': mask & np.isfinite(hw)}


def both(role):
    data = load_role(config, role); full = run(role, data); near = dict(data)
    near['bbox'] = np.array([extra.head_box([{'id': i, 'x': a, 'y': b} for i, (a, b) in zip(ids, xy)], tuple(size)) for xy, size in zip(full['xy'], data['size'])], data['bbox'].dtype)
    hint = [engine.geometry_hint({'points': [{'id': i, 'x': a, 'y': b, 'probability_within_tolerance': float(q)} for i, (a, b), q in zip(ids, xy, pr)]}) for xy, pr in zip(full['xy'], full['prob'])]
    return full, run(role, near), np.array([h['view'] if h['reliable'] else 'unclear' for h in hint]), np.array([h['posture'] == 'legs_straight' for h in hint])


def ratio(sorted_, c):
    return round(float(sorted_[min(len(sorted_) - 1, int(np.ceil((len(sorted_) + 1) * c)) - 1)]), 4)


def extras(full, name):
    """(误差, 传播出的范围, 预测值, 参考值)；只算用到的点都有人工标注的人。"""
    rows = []
    for k in range(len(full['xy'])):
        if not all(full['gt'][k][posture._IDS[i]] for i in extra.POINTS[name]):
            rows.append((np.nan,) * 4); continue
        xy, true = ({i: v[k][posture._IDS[i]] for i in extra.POINTS[name]} for v in (full['xy'], full['truth'])); r = {i: float(full['radius'][k][posture._IDS[i]]) for i in extra.POINTS[name]}
        p, g = extra.value(name, xy), extra.value(name, true); d = p - g; d = (d + 180) % 360 - 180 if name == 'body_lean' else d; zero = (lambda v: (v + 90 + 180) % 360 - 180) if name == 'body_lean' else (lambda v: v); rows.append((abs(d), extra.spread(name, xy, r), zero(p), zero(g)))
    return np.array(rows).T


fit, test = both('calibration_prob'), both('test'); levels = json.loads((KNOW / 'levels.json').read_text(encoding='utf-8')); levels['extra'] = {}; levels['face_note'] = '脸部指标的系数按“放大头肩再测一遍”求得'
wrap = lambda v, p: (v + p / 2) % p - p / 2
for name in extra.FACE:
    k = posture.NAMES.index(name); m = fit[1]['mask'][:, k]
    if m.sum() < 100:
        continue
    r = np.sort(fit[1]['err'][m, k] / fit[1]['hw'][m, k]); t = test[1]['mask'][:, k] & (test[2] != 'side'); z = test[1]['err'][t, k] / test[1]['hw'][t, k]; f80, f50 = ratio(r, .8), ratio(r, .5)
    levels['measures'][name] = {'f80': f80, 'f50': f50, 'test': {'n': int(t.sum()), 'coverage95': round(float((z <= 1).mean()), 3), 'coverage80': round(float((z <= f80).mean()), 3), 'coverage50': round(float((z <= f50).mean()), 3),
        'error_median': round(float(np.median(test[1]['err'][t, k])), 4), 'error_median_without_zoom': round(float(np.median(test[0]['err'][t, k])), 4)}}; print(name, levels['measures'][name])
for name in extra.POINTS:
    e, s, _, _ = extras(fit[0], name); ok = np.isfinite(e) & fit[3]; r = np.sort(e[ok] / s[ok]); f95 = ratio(r, .95); row = {'f95': f95, 'people': int(ok.sum())}; aside = ok & (fit[2] == 'side'); rs = np.sort(e[aside] / s[aside])
    row['side_view'] = {'people': int(aside.sum()), 'f95': ratio(rs, .95), 'f80': round(ratio(rs, .8) / ratio(rs, .95), 4), 'f50': round(ratio(rs, .5) / ratio(rs, .95), 4)}; e, s, p, g = extras(test[0], name)
    for label, views in (('front_back', ('front', 'back')), ('side', ('side',))):
        ok = np.isfinite(e) & test[3] & np.isin(test[2], views); z = e[ok] / s[ok]; wide = row['side_view']['f95'] if label == 'side' else f95; row[label] = {'n': int(ok.sum()), 'coverage95': round(float((z <= wide).mean()), 3), 'error_median': round(float(np.median(e[ok])), 4), 'halfwidth95_median': round(float(np.median(s[ok]) * wide), 4)}
    levels['extra'][name] = row; levels['measures'][name] = {'f80': round(ratio(r, .8) / f95, 4), 'f50': round(ratio(r, .5) / f95, 4)}; print(name, row, levels['measures'][name])
levels['direction_by_confidence'] = {}; frontal = np.isin(test[2], ['front', 'back']) & test[3]
for name in ('eye_line', 'mouth_vs_eye_line', 'nose_offset', 'chin_offset', 'shoulder_line', 'hip_line', 'trunk_axis', 'trunk_shift', 'head_offset', 'knee_offset_left', 'knee_offset_right', 'body_lean'):
    f = levels['measures'][name]
    if name in extra.POINTS:
        e, s, p, g = extras(test[0], name); w = s * levels['extra'][name]['f95']; ok = np.isfinite(e) & frontal
    else:
        face = name in extra.FACE; d = test[1] if face else test[0]; k = posture.NAMES.index(name); kind = next(m for m in posture.MEASURES if m['name'] == name)['kind']; val = lambda v: posture.compute(torch.as_tensor(v, dtype=torch.float64)).numpy()[:, k]
        zero = (lambda v: wrap(v, np.pi)) if kind in ('line', 'relline') else (lambda v: wrap(v + np.pi / 2, 2 * np.pi)) if kind == 'vector' else (lambda v: v); p, g, w, ok = zero(val(d['xy'])), zero(val(d['truth'])), d['hw'][:, k], d['mask'][:, k] & ((test[2] == 'front') if face else frontal)
    z = np.abs(p) / w; row = {}
    for label, lo, hi in (('sure', 1, 1e9), ('likely', f['f80'], 1), ('possible', f['f50'], f['f80'])):
        s_ = ok & (z > lo) & (z <= hi); row[label] = {'n': int(s_.sum()), 'same_direction': round(float((np.sign(p[s_]) == np.sign(g[s_])).mean()), 3) if s_.any() else None}
    levels['direction_by_confidence'][name] = row; print(name, row)
(KNOW / 'levels.json').write_text(json.dumps(levels, ensure_ascii=False, indent=1), encoding='utf-8'); knowledge.numbers.cache_clear()

# 站立照里别人的数值
del model, head, members; torch.cuda.empty_cache(); E = engine.Engine(settings.load()); P = HERE.parent / '17点模型测试/POLAR'; limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1500; random.seed(20261213); items = []
for split in ('train', 'val', 'test'):
    for f in sorted((P / 'labels' / split).glob('*.txt')):
        row = f.read_text().split()
        if int(row[0]) == 7 and float(row[4]) > .5:
            items.append((split, f.stem, [float(v) for v in row[1:5]]))
random.shuffle(items); values = defaultdict(lambda: defaultdict(list)); people = defaultdict(int)
for split, stem, (x, y, w, h) in items[:limit]:
    path = P / 'images' / split / f'{stem}.jpg'
    if not path.is_file():
        continue
    image = engine.open_photo(path); W, H = image.size; r = E.measure(image, [(x - w / 2) * W, (y - h / 2) * H, w * W, h * H]); hint = engine.geometry_hint(r)
    if not hint['reliable'] or hint['posture'] == 'hips_and_knees_bent' or hint['view'] == 'side' and hint['nose_points_to'] not in ('image_left', 'image_right'):
        continue
    scene = {'posture': 'standing', 'view': hint['view'], 'facing': hint['nose_points_to'], 'clear_side': measures.clearer_side(r)}; key = measures.scene_key(scene); plan = measures.plan(scene); people[key] += 1; q = {p['id']: p for p in r['points']}
    for name in dict.fromkeys(plan['primary'] + plan['optional']):
        used = [i for _, i in measures.points_of(E.posture, name)]
        if any((q[i]['probability_within_tolerance'] or 0) < .7 or min(q[i]['x'], q[i]['y'], W - q[i]['x'], H - q[i]['y']) < .02 * max(W, H) for i in used):
            continue
        m = measures.evaluate(name, scene, r, image.size, E.posture)
        if 'signed' in m:
            values[key][measures.one_side(name)].append(m['signed'])
ref = json.loads((KNOW / 'reference.json').read_text(encoding='utf-8')); ref['date'] = datetime.date.today().isoformat(); ref['people'].update(people)
for key, table in values.items():
    ref['scenes'][key] = {n: {'n': len(v), 'quantiles': [round(float(q), 2) for q in np.quantile(v, [.05, .1, .25, .5, .75, .9, .95])]} for n, v in table.items() if len(v) >= 60}; print(key, people[key])
    for n, r in ref['scenes'][key].items():
        print('   ', n, r['n'], r['quantiles'])
(KNOW / 'reference.json').write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding='utf-8')
