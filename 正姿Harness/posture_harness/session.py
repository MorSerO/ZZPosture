"""一次分析的全部状态：照片、场景、测过什么、看过哪里。"""
from __future__ import annotations
import datetime
import json
import time
from pathlib import Path

from . import consent, images
from .config import resolve
from .engine import geometry_hint, open_photo, photo_quality, widen_box


class ToolError(ValueError):
    """返回给 LLM 的可修正错误。"""


LISTENERS = []   # 桌面端用来实时显示过程：每条日志都会传给 listener(session, event, data)；监听出错不影响分析


def _overlap(a, b):
    """两个 [左, 上, 宽, 高] 框的交并比。"""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]); both = max(w, 0) * max(h, 0)
    return both / (a[2] * a[3] + b[2] * b[3] - both)


class Photo:
    def __init__(self, key, path):
        self.key = key; self.path = Path(path); self.image = open_photo(path)
        self.people = None; self.box = None; self.result = None; self.quality = None; self.hint = None
        self.about = None   # 先读图得到的内容：在做什么、看哪里、手脚怎么放
        self.checkup = None   # 从头到脚的检查结果
        self.scene = None; self.conflict = None; self.measured = {}; self.viewed = set(); self.rejected = {}


class Session:
    def __init__(self, config, engine, photos, same_person=False, question=''):
        consent.require()
        if not 1 <= len(photos) <= 8:
            raise ToolError('一次可以分析 1 到 8 张照片')
        self.config = config; self.engine = engine; self.same_person = bool(same_person); self.question = question
        self.photos = {f'photo{i + 1}': Photo(f'photo{i + 1}', p) for i, p in enumerate(photos)}
        self.report = None; self.report_attempts = 0; self.started = time.monotonic()
        root = resolve(config['runs']); root.mkdir(parents=True, exist_ok=True); day = datetime.date.today().isoformat(); n = 1
        while True:
            self.folder = root / f'{day}_{n:03d}'
            try:
                self.folder.mkdir(); break
            except FileExistsError:
                n += 1

    def log(self, event, **data):
        row = {'elapsed_s': round(time.monotonic() - self.started, 1), 'event': event, **data}
        with open(self.folder / 'log.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        for listener in list(LISTENERS):
            try:
                listener(self, event, row)
            except Exception:
                pass

    def photo(self, key):
        if key not in self.photos:
            raise ToolError(f"没有照片 {key}；可用的是 {', '.join(self.photos)}")
        return self.photos[key]

    def find_people(self, p):
        if p.people is None:
            p.people = self.engine.find_people(p.image)
        return p.people

    def choose(self, p, box):
        """选定人体框并测量；之前的场景和测量作废。"""
        if p.box and _overlap(p.box, box) < 0.5:   # 换了一个人，读图内容也作废
            p.about = None
        p.box = [float(v) for v in box]; p.result = self.engine.predict(p.image, p.box); wider = widen_box(p.result, p.image.size, p.box)
        if wider:
            p.box = wider
        p.result = self.engine.measure(p.image, p.box)
        p.quality = photo_quality(p.image, p.box); p.hint = geometry_hint(p.result); p.scene = p.conflict = p.checkup = None; p.measured = {}; p.viewed = set(); p.rejected = {}

    def ready(self, key, scene=True):
        p = self.photo(key)
        if p.result is None:
            raise ToolError(f'请先用 inspect_photo 看 {key}')
        if scene and p.about is None:
            raise ToolError(f'请先用 describe_photo 读 {key}：这个人在做什么、手脚怎么放')
        if scene and p.scene is None:
            raise ToolError(f'请先用 set_scene 说明 {key} 的姿势和视角')
        if scene and p.conflict:
            raise ToolError(f'{key} 的场景判断需要再核对一次：{p.conflict}。请对照叠加图重新判断，再调用一次 set_scene（维持原判断也可以）')
        return p

    def save_overlay(self, p):
        ids = [q['id'] for q in p.result['points'] if q['id'][0] in 'CW' and q['id'] not in p.rejected]
        path = self.folder / f'{p.key}.jpg'
        path.write_bytes(images.jpeg(images.shrink(images.annotate(p.image, p.result, ids, skeleton=True, labels=False), 1200)))
        return path
