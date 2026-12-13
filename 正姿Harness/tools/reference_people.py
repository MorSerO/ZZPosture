"""同类照片里别人的数值分布，给“没有公认正常值”的指标一个参照。

用 POLAR 公开照片的站、坐、走、跑标签，加上 Flash 自己测出的视角分组；只统计可信的点。
这是图库和生活照里的常见情况，不是健康标准。只做推理，不训练。结果存进 knowledge/reference.json。
用法：python tools/reference_people.py [每类最多照片数]
"""
import datetime, json, random, sys, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore'); HERE = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(HERE))
from posture_harness import config, engine, knowledge, measures

E = engine.Engine(config.load()); P = HERE.parent / '17点模型测试/POLAR'; limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
KIND = {7: 'standing', 2: 'sitting', 1: 'running', 4: 'walking'}; files = defaultdict(list); random.seed(20261213)
for split in ('train', 'val', 'test'):
    for f in sorted((P / 'labels' / split).glob('*.txt')):
        row = f.read_text().split(); c = int(row[0])
        if c in KIND and float(row[4]) > .5:
            files[KIND[c]].append((split, f.stem, [float(v) for v in row[1:5]]))
values = defaultdict(lambda: defaultdict(list)); people = defaultdict(int)
for posture, items in files.items():
    random.shuffle(items)
    for split, stem, (x, y, w, h) in items[:limit]:
        path = P / 'images' / split / f'{stem}.jpg'
        if not path.is_file():
            continue
        image = engine.open_photo(path); W, H = image.size; r = E.predict(image, [(x - w / 2) * W, (y - h / 2) * H, w * W, h * H]); hint = engine.geometry_hint(r)
        if not hint['reliable']:
            continue
        scene = {'posture': posture, 'view': hint['view'], 'facing': hint['nose_points_to'], 'clear_side': measures.clearer_side(r)}
        if scene['view'] == 'side' and scene['facing'] not in ('image_left', 'image_right'):
            continue
        key = measures.scene_key(scene); plan = measures.plan(scene); people[key] += 1; q = {p['id']: p for p in r['points']}
        for name in dict.fromkeys(plan['primary'] + plan['optional']):
            used = [i for _, i in measures.points_of(E.posture, name)]
            if any((q[i]['probability_within_tolerance'] or 0) < .7 or min(q[i]['x'], q[i]['y'], W - q[i]['x'], H - q[i]['y']) < .02 * max(W, H) for i in used):
                continue
            m = measures.evaluate(name, scene, r, image.size, E.posture)
            if 'signed' in m:
                values[key][measures.one_side(name)].append(m['signed'])
    print(posture, len(items), {k: v for k, v in people.items() if k.startswith(posture)}, flush=True)
out = {'date': datetime.date.today().isoformat(), 'note': 'POLAR 公开照片，Flash 测量；quantiles 为第 5、10、25、50、75、90、95 百分位。正负号含义见 measures.signed_meaning', 'people': dict(people), 'scenes': {}}
for key, table in values.items():
    out['scenes'][key] = {n: {'n': len(v), 'quantiles': [round(float(q), 2) for q in np.quantile(v, [.05, .1, .25, .5, .75, .9, .95])]} for n, v in table.items() if len(v) >= 60}
(HERE / 'knowledge/reference.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
for key, table in out['scenes'].items():
    print(key, people[key])
    for n, r in table.items():
        print('   ', n, r['n'], r['quantiles'])
