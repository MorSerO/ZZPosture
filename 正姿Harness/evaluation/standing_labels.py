"""用带人工标注的站立照检验检查单各档的判断：把握说得准不准，程度说得准不准。

照片是 133 点实验固定的 1,000 张公开 COCO-WholeBody 图，没有参与 Flash 训练，也没有用来定误差范围。
只推理，不训练，不联网。需要本机的照片和标注；结果说明见 分级检验.md。

    python -B evaluation/standing_labels.py measure 临时文件夹 [第几份 共几份]   # 可以分几份同时跑
    python -B evaluation/standing_labels.py score 临时文件夹 [--out 结果.json]
"""
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))
from posture_harness import checkup, config, engine, extra, knowledge, measures

DATA = HARNESS.parent / '133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001'
SEED = 20261224
ITEMS = knowledge.table('checkup')['items']


def bend(a, b, c):
    u, v = a - b, c - b
    return np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1)))


def standing():
    """人工标注里两腿伸直、上身大致竖直、人高至少 150 像素的人。"""
    table = json.loads((DATA / 'annotations.json').read_text(encoding='utf-8')); names = {i['id']: i['file_name'] for i in table['images']}
    masks = {r['annotation_id']: r['valid_mask'] for r in map(json.loads, (DATA / 'validity_masks.jsonl').read_text(encoding='utf-8').splitlines())}
    for a in table['annotations']:
        ok = masks.get(a['id'])
        if not ok or a.get('iscrowd') or a['bbox'][3] < 150 or not all(ok[i] for i in (5, 6, 11, 12, 13, 14, 15, 16)):
            continue
        k = np.array(a['keypoints'], float).reshape(-1, 3)[:, :2]; s, h = (k[5] + k[6]) / 2, (k[11] + k[12]) / 2
        if min(bend(k[11], k[13], k[15]), bend(k[12], k[14], k[16])) >= 155 and abs(np.degrees(np.arctan2(s[0] - h[0], h[1] - s[1]))) <= 25:
            yield a, ok, DATA / 'images' / names[a['image_id']]


def labelled(result, a, ok, posture, to_report):
    """把预测点换成人工点，用同样的公式重算每个量；返回新结果和有人工标注的点。"""
    import torch
    full = np.vstack([np.array(a[k], float).reshape(-1, 3)[:, :2] for k in ('keypoints', 'foot_kpts', 'face_kpts')]); out = copy.deepcopy(result); good = set(); xy = np.zeros((1, len(posture._IDS), 2))
    for q in out['points']:
        i = int(q['id'][1:]) + (23 if q['id'][0] == 'F' else 0)
        if q['id'][0] != 'G' and ok[i]:
            q['x'], q['y'] = map(float, full[i]); good.add(q['id'])
        xy[0, posture._IDS[q['id']]] = q['x'], q['y']
    values = posture.compute(torch.as_tensor(xy)).numpy()[0]; at = {q['id']: (q['x'], q['y']) for q in out['points']}; names = list(posture.NAMES)
    for m in out['measures']:
        n = m['measure']; m['value'] = extra.value(n, at) if n in extra.POINTS else float(to_report(n, values[names.index(n)]))
    return out, good


def measure(folder, part=0, parts=1):
    E = engine.Engine(config.load()); P = E.posture; rows = []
    from flash_pose.pipeline import to_report
    for a, ok, path in list(standing())[part::parts]:
        image = engine.open_photo(path); r = E.measure(image, a['bbox']); hint = engine.geometry_hint(r)
        if not hint['reliable']:
            continue
        facing = hint['body_faces'] or (hint['nose_points_to'] if hint['nose_points_to'] in ('image_left', 'image_right') else 'unclear')
        if hint['view'] == 'side' and facing not in ('image_left', 'image_right'):
            continue
        truth, good = labelled(r, a, ok, P, to_report); turned = abs(checkup.face_turn(r)) > 0.2
        scene = dict(posture='standing', view=hint['view'], facing=facing, mirrored=False, camera='unknown', confounders=[], not_visible=[], rejected={}, clear_side=measures.clearer_side(r)); plan = measures.plan(scene)
        for key, item in ITEMS.items():
            n = item['measure'].replace('_near', f'_{measures.near_side(scene)}')
            if not checkup._fits(item, scene) or n not in plan['primary'] + plan['optional'] or item.get('face') and turned or not {i for _, i in measures.points_of(P, n)} <= good:
                continue
            p, g = (measures.evaluate(n, scene, x, image.size, P) for x in (r, truth))
            if 'unusable' in (p['status'], g['status']) or p.get('range95') is None or p['askew']:
                continue
            rows.append(dict(image=a['image_id'], person=a['id'], view=scene['view'], item=key, **{who: {k: m.get(k) for k in ('measure', 'value', 'signed', 'raw_direction', 'range95', 'range80', 'range50', 'status')} for who, m in (('predicted', p), ('labelled', g))}))
    (folder / f'people_{part}.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8'); print(f'第 {part} 份：{len(rows)} 项')


def strict(item, m, scene):
    """提交 14589ee 的规则：整个范围越过分界才算。只用于对照，正背面项目。"""
    v, least = abs(m['value']), item['grades'][0]
    return 'ok' if v + m['range95'] < least else 'sure' if v - m['range95'] > least else 'likely' if v - m['range80'] > least else 'uncertain'


def score(rows):
    """人工值也用同一套规则判断（误差记 0），再和预测值的判断比。"""
    out = {}
    for r in rows:
        item, scene = ITEMS[r['item']], dict(posture='standing', view=r['view']); p, g = r['predicted'], r['labelled']; exact = {**g, 'range95': 0, 'range80': 0, 'range50': 0}
        t = checkup.classify(item, exact, scene); d = checkup.classify(item, p, scene); level = t.get('amount', 0)
        same = p['raw_direction'] == g['raw_direction'] if item['mode'] == 'zero' else t.get('way') == d.get('way')
        r |= dict(now=d.get('sure') or d['state'], said=d.get('amount', 0), level=level, same=bool(same), mode=item['mode'])
        if item['mode'] == 'zero':
            r['strict'] = strict(item, p, scene)
    share = lambda s: round(float(np.mean(s)), 3) if len(s) else None
    for mode, label in (('zero', '正背面'), ('others', '侧面')):
        for rule in ('now', 'strict') if mode == 'zero' else ('now',):
            use = [r for r in rows if r['mode'] == mode]; table = out[f'{label}.{rule}'] = {}
            for tier in ('sure', 'likely', 'possible', 'ok', 'fine', 'uncertain'):
                s = [r for r in use if r[rule] == tier]
                if s:
                    table[tier] = dict(n=len(s), share=round(len(s) / len(use), 3), off_same_way=share([r['same'] and r['level'] > 0 for r in s]), below_some=share([r['level'] < (2 if mode == 'zero' else 3) for r in s]),
                                       **({'same_way': share([r['same'] for r in s])} if mode == 'zero' else {}), **({'amount_reached': share([r['same'] and r['level'] >= r['said'] for r in s])} if rule == 'now' and tier in ('sure', 'likely') else {}))
    return out


if __name__ == '__main__':
    folder = Path(sys.argv[2])
    if sys.argv[1] == 'measure':
        folder.mkdir(parents=True, exist_ok=True); measure(folder, *map(int, sys.argv[3:5]))
    else:
        rows = [r for f in sorted(folder.glob('people_*.json')) for r in json.loads(f.read_text(encoding='utf-8'))]; images = np.unique([r['image'] for r in rows]); first = set(np.random.default_rng(SEED).permutation(images)[:len(images) // 2].tolist())
        people = {r['person']: r['view'] for r in rows}; result = {'people': len(people), 'views': dict(Counter(people.values())), 'items': len(rows), 'all': score(rows)}
        for name, keep in (('chosen_on', True), ('checked_on', False)):
            result[name] = score([r for r in rows if (r['image'] in first) == keep])
        text = json.dumps(result, ensure_ascii=False, indent=1); print(text)
        if '--out' in sys.argv:
            Path(sys.argv[sys.argv.index('--out') + 1]).write_text(text + '\n', encoding='utf-8')
