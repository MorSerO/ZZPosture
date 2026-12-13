"""测试用的假人体和假 LLM：不载入模型，不联网。"""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch

from posture_harness import advice, config as settings, consent, knowledge, tools
from posture_harness.engine import Engine
from posture_harness.session import Session

FRONT = {'C0': (200, 80), 'C1': (210, 70), 'C2': (190, 70), 'C3': (222, 75), 'C4': (178, 75), 'C5': (250, 130), 'C6': (150, 130),
         'C7': (262, 190), 'C8': (138, 190), 'C9': (265, 245), 'C10': (135, 245), 'C11': (228, 260), 'C12': (172, 260),
         'C13': (230, 360), 'C14': (170, 360), 'C15': (230, 455), 'C16': (170, 455),
         'W17': (238, 475), 'W18': (246, 472), 'W19': (228, 465), 'W20': (162, 475), 'W21': (154, 472), 'W22': (172, 465),
         'G0': (200, 260), 'G1': (200, 235), 'G2': (200, 205), 'G3': (200, 175), 'G4': (200, 150), 'G5': (200, 115), 'G6': (200, 80), 'G7': (200, 45)}


# 固定的参照数据，测试不随真实统计结果变化
REFERENCE = {'scenes': {'standing.front': {'head_offset': {'n': 100, 'quantiles': [0.5, 1, 2, 5, 9, 13, 16]}}, 'standing.side': {'ear_shoulder': {'n': 100, 'quantiles': [-15, -10, 0, 8, 15, 25, 30]}}}}
_numbers = knowledge.numbers
knowledge.numbers = lambda name: REFERENCE if name == 'reference' else _numbers(name)


class FakeEngine(Engine):
    """用给定坐标代替模型；体态量仍由真正的 flash_pose 公式计算。"""

    def __init__(self, cfg, points=None, halfwidth=3.0, radius=6.0, people=1):
        super().__init__(cfg)
        self.points = {**FRONT, **(points or {})}; self.halfwidth = halfwidth; self.radius = radius; self.count = people

    def find_people(self, image, threshold=0.6):
        return [{'box': [110.0, 30.0, 180.0, 455.0], 'score': 0.99}, {'box': [10.0, 200.0, 60.0, 150.0], 'score': 0.9}][:self.count]

    def predict(self, image, box):
        P = self.posture; ids = sorted(P._IDS, key=P._IDS.get); xy = []
        for i in ids:
            n = int(i[1:]); xy.append(self.points.get(i, (200 + (n % 9 - 4) * 2.0, 75 + n % 7)))
        points = []
        for k, (i, (a, b)) in enumerate(zip(ids, xy)):
            blind = i[0] == 'G'
            points.append({'index': k, 'id': i, 'label': i, 'x': float(a), 'y': float(b), 'heatmap_peak': 0.9, 'probability_within_tolerance': None if blind else 0.95,
                           'radius95_px': None if blind else self.radius, 'expected_error_px': None})
        v = P.compute(torch.tensor(xy, dtype=torch.float64)[None])[0].numpy(); measures = []
        for k, name in enumerate(P.NAMES):
            deg = P.report_units(name) == 'deg'; hw = None if name.startswith('gpa') else self.halfwidth if deg else self.halfwidth / 100
            measures.append({'measure': name, 'group': P.group_of(name), 'unit': P.report_units(name), 'value': float(np.degrees(v[k]) if deg else v[k]), 'halfwidth95': hw})
        return {'box_xywh': list(map(float, box)), 'points': points, 'measures': measures}


def config():
    cfg = copy.deepcopy(settings.DEFAULTS); cfg['runs'] = tempfile.mkdtemp(prefix='posture_test_')
    return cfg


def photo(folder, name='a.jpg', size=(400, 500), exif=None):
    path = Path(folder) / name; noise = np.random.default_rng(0).integers(60, 200, (size[1], size[0], 3), np.uint8)
    Image.fromarray(noise).save(path, **({'exif': exif} if exif else {}))
    return path


def session(photos=1, same_person=False, question='', **engine):
    """已经同意协议的会话。"""
    consent.require = lambda: None; cfg = config(); folder = tempfile.mkdtemp(prefix='posture_photo_')
    return Session(cfg, FakeEngine(cfg, **engine), [photo(folder, f'p{i}.jpg') for i in range(photos)], same_person, question)


ABOUT = {'doing': '在室内自然地站着，没有在忙别的', 'activity': 'other', 'looking': 'ahead', 'hands': '两只手自然垂着', 'legs': 'unclear', 'contact': ['none'], 'moment': 'unclear'}


def read(s, key='photo1', **kw):
    return tools.call(s, 'describe_photo', {'photo': key, **ABOUT, **kw})[0].data


def do(s, name, **arguments):
    if name == 'set_scene' and s.photos[arguments['photo']].about is None and s.photos[arguments['photo']].result:
        read(s, arguments['photo'])   # 多数测试不关心读图这一步
    result, failed = tools.call(s, name, arguments)
    return result.data, failed


def prepare(s, key='photo1', measures=('shoulder_line', 'shoulder_vs_hip_line'), **scene):
    do(s, 'inspect_photo', photo=key); args = {'posture': 'standing', 'view': 'front', 'evidence': '脸和胸口朝向镜头', 'facing': 'camera', **scene}
    do(s, 'set_scene', photo=key, **args)
    if s.photos[key].conflict:   # 假人体固定为站立，换姿势或视角时需要再确认一次
        do(s, 'set_scene', photo=key, **args)
    out = do(s, 'measure', photo=key, measures=list(measures))[0]['results']
    return [s.photos[key].measured.get(r['measure'], r) for r in out]   # 完整结论；给 LLM 的是精简版


def empty(s=None, **kw):
    """一份最简单的合格报告；给出会话时自动补上必须说到的指标和一条合适的建议。"""
    out = {'summary': '站得比较放松。', 'findings': [], 'observations': [], 'uncertain': [], 'advice': []}
    if s is not None:
        from posture_harness import report
        pick = advice.options(s); one = (pick['supported_by_measurements'] + pick['general'])[:1]
        out['advice'] = [{'advice': o['advice'], 'based_on': 'measurement' if pick['supported_by_measurements'] else 'general', 'why': '平时可以多留意。'} for o in one]
        out['findings'] = [{'measure': m, 'text': '平时可以多留意。'} for m in report.must_mention(s)]
    out.update(kw); used = {a['advice'] for a in out['advice'] if isinstance(a, dict) and a.get('based_on') == 'seen'}
    from posture_harness import checkup
    done = checkup.checked(s) if s is not None else []; out.setdefault('look', [{'photo': k, 'item': i, 'answer': 'no'} for k in done for i in checkup.to_look(s.photos[k].scene)])
    out.setdefault('training', [{'exercise': e, 'why': '针对这次的偏差。'} for e in checkup.suggest(s, out)] if done else [])
    out.setdefault('seen_check', [{'advice': k, 'seen': 'yes' if k in used else 'no'} for k, v in knowledge.table('advice').items() if v.get('see')])
    return out
