"""桌面端的全部逻辑，不依赖网页框架，方便测试。

- 模型只载入一次，桌面端和 MCP 共用；用一把锁保证同一时间只有一处在用显卡。
- 每次分析的每一步（会话日志）都转成事件，网页实时显示。
- API 密钥只放在这个进程的内存里，不写盘、不进日志、不返回给网页。
"""
from __future__ import annotations
import collections
import hashlib
import io
import json
import os
import re
import threading
from pathlib import Path

from .. import __version__, config as settings, consent, images, knowledge, measures, providers, session as session_module
from ..agent import Agent
from ..checkup import AMOUNT, SURE, found, run as run_checkup
from ..engine import Engine, geometry_hint, open_photo, photo_quality, widen_box
from ..session import Photo, Session, ToolError

SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
MAX_UPLOAD = 40 * 1024 * 1024
POSTURES = ('standing', 'sitting', 'walking', 'running', 'other')
VIEWS = ('front', 'back', 'side', 'oblique')
SHOW = ('measure', 'name', 'what', 'status', 'status_text', 'verdict', 'text', 'direction', 'value', 'unit', 'range95', 'range80', 'range50', 'reason', 'caveats', 'meaning', 'common')


class Busy(RuntimeError):
    pass


class SharedEngine(Engine):
    """和普通 Engine 一样，只是同一时间只让一处用模型（桌面端和 MCP 可能同时在用）。"""

    def __init__(self, config):
        super().__init__(config); self.gate = threading.RLock()

    def find_people(self, image, threshold=0.6):
        with self.gate:
            return super().find_people(image, threshold)

    def predict(self, image, box):
        with self.gate:
            return super().predict(image, box)


class Hub:
    """事件中心：工作线程发出，网页通过 SSE 收到。保留最近一段，网页断线重连后可以补上。"""

    def __init__(self, keep=4000):
        self.lock = threading.Lock(); self.items = collections.deque(maxlen=keep); self.seq = 0; self.subscribers = set()

    def publish(self, kind, **data):
        with self.lock:
            self.seq += 1; item = {'seq': self.seq, 'kind': kind, **data}; self.items.append(item); targets = list(self.subscribers)
        for loop, queue in targets:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:   # 网页已经断开
                self.subscribers.discard((loop, queue))
        return item

    def since(self, seq):
        with self.lock:
            return [i for i in self.items if i['seq'] > seq]

    def subscribe(self, loop, queue):
        with self.lock:
            self.subscribers.add((loop, queue))

    def unsubscribe(self, loop, queue):
        with self.lock:
            self.subscribers.discard((loop, queue))


def _side(pid):
    color = images._color(pid)
    return 'L' if color == images.LEFT else 'R' if color == images.RIGHT else 'C'


def _plain(value):
    """转成能放进 JSON 的值（numpy 数字等）。"""
    return json.loads(json.dumps(value, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))


class Desktop:
    def __init__(self, config, engine=None):
        self.config = config; self.engine = engine or SharedEngine(config); self.hub = Hub()
        self.key = None; self.state = 'loading'; self.device = None; self.problem = None
        self.live = {}; self.sources = {}; self.agents = {}; self.measured = collections.OrderedDict(); self.counter = 0
        self.job = None; self.job_run = None; self.lock = threading.Lock(); self.config_path = settings.ROOT / 'config.json'
        session_module.LISTENERS.append(self._on_log)

    # ---------- 启动和状态 ----------
    def warm(self):
        """后台载入模型，界面先显示“载入中”。"""
        def work():
            try:
                import torch
                self.engine.flash, self.engine.detector
                self.device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'; self.state = 'ready'
            except Exception as e:   # 缺模型等：界面显示原因，其余功能照常
                self.state = 'error'; self.problem = str(e)[:300]
            self.hub.publish('status', state=self.state, device=self.device, problem=self.problem)
        threading.Thread(target=work, daemon=True).start()

    def close(self):
        if self._on_log in session_module.LISTENERS:
            session_module.LISTENERS.remove(self._on_log)

    def needs_key(self):
        return providers.needs_key(self.config)

    def status(self):
        llm = self.config['llm']; busy = bool(self.job and self.job.is_alive())
        return {'version': __version__, 'state': self.state, 'device': self.device, 'problem': self.problem, 'consent': consent.given(),
                'llm': {k: llm[k] for k in ('provider', 'model', 'base_url', 'api_key_env', 'effort')}, 'needs_key': self.needs_key(),
                'has_key': bool(self.key), 'env_key': bool(os.environ.get(llm['api_key_env'] or '', '').strip()),
                'busy': busy, 'busy_run': self.job_run if busy else None, 'photos_folder': str(self.folder())}

    # ---------- 照片 ----------
    def folder(self):
        return settings.resolve(self.config['photos'])

    def photos(self):
        root = self.folder()
        if not root.is_dir():
            return []
        return sorted((p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES), key=str.lower)

    def path_of(self, name):
        """只接受照片文件夹里的文件。"""
        root = self.folder().resolve(); path = (root / str(name)).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in SUFFIXES:
            raise ToolError(f'照片文件夹里没有：{name}')
        return path

    def thumbnail(self, name, long_side=240):
        path = self.path_of(name); stamp = (str(path), path.stat().st_mtime_ns)
        cache = self.__dict__.setdefault('_thumbs', collections.OrderedDict())
        if stamp not in cache:
            buffer = io.BytesIO(); images.shrink(open_photo(path), long_side).save(buffer, 'JPEG', quality=80); cache[stamp] = buffer.getvalue()
            while len(cache) > 300:
                cache.popitem(last=False)
        return cache[stamp]

    def upload(self, filename, data):
        """只保存像素（PNG，无损），拍摄时间、定位等附加信息全部丢掉。同一张图只存一份。"""
        if not data:
            raise ToolError('文件是空的')
        if len(data) > MAX_UPLOAD:
            raise ToolError('照片太大，请小于 40 MB')
        try:
            image = open_photo(io.BytesIO(data))
        except Exception:
            raise ToolError('读不出这张图片，请用 JPG、PNG、WebP 或 BMP') from None
        stem = re.sub(r'[^\w\-]+', '_', Path(str(filename)).stem)[:40].strip('_') or 'photo'
        digest = hashlib.sha256(image.tobytes()).hexdigest()[:10]; target = self.folder() / 'uploads' / f'{stem}_{digest}.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            image.save(target, 'PNG')
        return target.relative_to(self.folder()).as_posix()

    # ---------- 只测量（不用 LLM） ----------
    def measure_only(self, name, posture='standing', view=None, facing=None):
        if posture not in POSTURES or (view and view not in VIEWS) or (facing and facing not in ('image_left', 'image_right')):
            raise ToolError('姿势或视角不对')
        self.counter += 1; key = f'm{self.counter}'; p = Photo('photo1', self.path_of(name)); e = self.engine
        people = e.find_people(p.image); W, H = p.image.size
        p.people = people; box = people[0]['box'] if people else [0.0, 0.0, float(W), float(H)]
        first = e.predict(p.image, box); box = widen_box(first, p.image.size, box) or box
        p.box = box; p.result = e.measure(p.image, box); p.quality = photo_quality(p.image, box); p.hint = hint = geometry_hint(p.result)
        guess_view = hint['view'] if hint['reliable'] else 'oblique'
        guess_facing = hint['body_faces'] or (hint['nose_points_to'] if hint['nose_points_to'] in ('image_left', 'image_right') else 'unclear')
        p.scene = {'posture': posture, 'view': view or guess_view, 'facing': facing or guess_facing, 'evidence': '只测量：视角和朝向由程序按点的位置推断',
                   'not_visible': [], 'mirrored': False, 'camera': 'unknown', 'confounders': [], 'rejected': {}, 'clear_side': measures.clearer_side(p.result)}
        if p.scene['view'] == 'side' and p.scene['facing'] not in ('image_left', 'image_right'):
            p.scene['facing'] = 'image_right'
        rows = run_checkup(p, p.image.size, e.posture); plan = measures.plan(p.scene)
        for m in plan['primary'] + plan['optional']:
            if m not in p.measured:
                p.measured[m] = measures.evaluate(m, p.scene, p.result, p.image.size, e.posture)
        self.measured[key] = {'name': name, 'photo': p}
        while len(self.measured) > 12:
            self.measured.popitem(last=False)
        view_ = self.photo_view(p, key); view_['plan_note'] = plan['note']; view_['checked_items'] = len(rows)
        view_['guessed'] = {'view': not view, 'facing': not facing}
        return view_

    def photo_view(self, p, owner):
        """一张照片的全部可视数据：点、骨架、框、指标、检查结果。坐标都是原图像素。"""
        if p.result is None:
            return {'owner': owner, 'photo': p.key, 'file': p.path.name, 'size': list(p.image.size), 'ready': False}
        points = [{'id': q['id'], 'name': knowledge.point_name(q['id']), 'x': round(q['x'], 1), 'y': round(q['y'], 1), 'r': q['radius95_px'] and round(q['radius95_px'], 1),
                   'p': q['probability_within_tolerance'] and round(q['probability_within_tolerance'], 3), 'side': _side(q['id']), 'rejected': q['id'] in p.rejected}
                  for q in p.result['points']]
        shown = [{k: m[k] for k in SHOW if k in m and m[k] not in (None, '', [])} for m in p.measured.values()]
        rows = p.checkup or []
        session = self.live.get(owner)
        if session and len(session.photos) > 1:
            conflicts = {ref: row for row in found(session) if row['state'] == 'conflict' for ref in row['refs']}
            rows = [conflicts.get(p.key + '.' + row['measure'], row) for row in rows]
        decisions = {row['measure']: row for row in rows}
        for m in shown:
            row = decisions.get(m['measure'])
            if row and row['state'] in ('uncertain', 'possible', 'fine', 'lost', 'conflict'):
                m.update(direction='', verdict=row['says'], status='descriptive')
        checks = [{**c, 'amount_text': AMOUNT.get(c.get('amount')), 'sure_text': SURE.get(c.get('sure'))}
                  for c in rows if c['state'] != 'merged']
        return _plain({'owner': owner, 'photo': p.key, 'file': p.path.name, 'size': list(p.image.size), 'ready': True, 'box': p.box, 'points': points,
                       'skeleton': images.SKELETON, 'people': p.people or [], 'quality': p.quality, 'hint': p.hint, 'scene': p.scene, 'about': p.about,
                       'measures': shown, 'checkup': checks, 'rejected': p.rejected})

    def find_photo(self, owner, key):
        if owner in self.measured:
            return self.measured[owner]['photo']
        s = self.live.get(owner)
        if s is None or key not in s.photos:
            raise ToolError('没有这张照片')
        return s.photos[key]

    def image(self, owner, key, long_side=1600):
        p = self.find_photo(owner, key); buffer = io.BytesIO()
        images.shrink(p.image, long_side).save(buffer, 'JPEG', quality=88)
        return buffer.getvalue()

    # ---------- LLM 分析 ----------
    def _on_log(self, s, event, row):
        run = s.folder.name
        if run not in self.live:
            self.live[run] = s; self.sources.setdefault(run, 'mcp')
            self.hub.publish('run', run=run, source=self.sources[run], photos={k: p.path.name for k, p in s.photos.items()}, question=s.question)
        self.hub.publish('log', run=run, source=self.sources[run], row=_plain(row))
        if event == 'tool' and row.get('name') in ('inspect_photo', 'set_scene', 'check_posture', 'measure', 'reject_points') and row.get('arguments', {}).get('photo'):
            for key in s.photos:
                self.hub.publish('photo', run=run, photo=key)
        if event == 'tool' and row.get('name') == 'submit_report' and (row.get('result') or {}).get('accepted'):
            self.hub.publish('report', run=run)

    def _start(self, run, work):
        with self.lock:
            if self.job and self.job.is_alive():
                raise Busy('上一个任务还没结束')
            self.job_run = run; self.job = threading.Thread(target=work, daemon=True); self.job.start()

    def _key(self):
        if not self.needs_key():
            return None
        key = self.key or os.environ.get(self.config['llm']['api_key_env'] or '', '').strip()
        if not key:
            raise providers.ProviderError('还没有 API 密钥：请在“设置”里输入，或先设好环境变量 ' + str(self.config['llm']['api_key_env']))
        return key

    def analyse(self, names, same_person=False, question=''):
        consent.require()
        if self.job and self.job.is_alive():
            raise Busy('上一个任务还没结束')
        if len(names) > 1 and not same_person:
            raise ToolError('多张照片请确认同一人同次拍摄，或每次只选一张')
        paths = [self.path_of(n) for n in names]; provider = providers.create(self.config, self._key())
        s = Session(self.config, self.engine, paths, same_person, str(question or '')[:500]); run = s.folder.name
        self.sources[run] = 'desktop'; self.live[run] = s
        self.hub.publish('run', run=run, source='desktop', photos={k: p.path.name for k, p in s.photos.items()}, question=s.question)
        agent = Agent(s, provider, lambda text: None); self.agents[run] = agent

        def work():
            self.hub.publish('job', run=run, state='started', what='analyse')
            try:
                agent.analyse()
                self.hub.publish('job', run=run, state='done', what='analyse', turns=agent.turns, usage=agent.usage, report=(s.folder / 'report.html').is_file())
            except Exception as e:
                self.hub.publish('job', run=run, state='failed', what='analyse', error=str(e)[:400])
        self._start(run, work)
        return run

    def ask(self, run, question):
        agent = self.agents.get(run); question = str(question or '').strip()[:500]
        if agent is None:
            raise ToolError('这次分析不是在本窗口里做的，或者窗口重开过，不能继续追问')
        if not question:
            raise ToolError('问题是空的')

        def work():
            self.hub.publish('job', run=run, state='started', what='ask', question=question)
            try:
                answer = agent.ask(question); self.hub.publish('job', run=run, state='done', what='ask', answer=answer, turns=agent.turns, usage=agent.usage)
            except Exception as e:
                self.hub.publish('job', run=run, state='failed', what='ask', error=str(e)[:400])
        self._start(run, work)

    # ---------- 历史 ----------
    def runs_folder(self):
        return settings.resolve(self.config['runs'])

    def run_path(self, run):
        root = self.runs_folder().resolve(); path = (root / str(run)).resolve()
        if path.parent != root or not path.is_dir():
            raise ToolError('没有这次记录')
        return path

    def runs(self):
        root = self.runs_folder(); out = []
        if not root.is_dir():
            return out
        for d in sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True):
            log = d / 'log.jsonl'; usage = {}; turns = 0; rejected = 0; first = None
            if log.is_file():
                for line in log.read_text(encoding='utf-8').splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row['event'] == 'llm':
                        turns += 1
                    elif row['event'] == 'usage':
                        usage = {k: row.get(k) for k in ('input', 'cached', 'output')}
                    elif row['event'] == 'rejected' or (row['event'] == 'tool' and (row.get('failed') or (row.get('result') or {}).get('accepted') is False)):
                        rejected += 1
                    if first is None and row['event'] == 'tool' and row.get('name') == 'describe_photo':
                        first = (row.get('arguments') or {}).get('doing')
            out.append({'run': d.name, 'report': (d / 'report.html').is_file(), 'overlays': sorted(f.name for f in d.glob('photo*.jpg')), 'turns': turns, 'rejected': rejected,
                        'usage': usage, 'doing': first, 'live': d.name in self.live, 'source': self.sources.get(d.name)})
        return out

    def run_detail(self, run):
        d = self.run_path(run); rows = []
        if (d / 'log.jsonl').is_file():
            for line in (d / 'log.jsonl').read_text(encoding='utf-8').splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        s = self.live.get(run)
        return {'run': run, 'rows': rows, 'report': (d / 'report.html').is_file(), 'overlays': sorted(f.name for f in d.glob('photo*.jpg')), 'live': s is not None,
                'photos': {k: p.path.name for k, p in s.photos.items()} if s else {}, 'can_ask': run in self.agents, 'source': self.sources.get(run)}

    def run_file(self, run, name):
        d = self.run_path(run)
        if name not in ('report.html', 'report.md') and not re.fullmatch(r'photo\d+\.jpg', name):
            raise ToolError('不能读这个文件')
        path = d / name
        if not path.is_file():
            raise ToolError('文件不存在')
        return path

    # ---------- 设置、密钥、协议 ----------
    def settings(self):
        return {k: self.config['llm'][k] for k in ('provider', 'model', 'base_url', 'api_key_env', 'effort')}

    def save_settings(self, values):
        allowed = {'provider', 'model', 'base_url', 'api_key_env', 'effort'}; values = {k: v for k, v in dict(values).items() if k in allowed}
        if values.get('provider') not in (None, 'anthropic', 'openai_compatible'):
            raise ToolError('provider 只能是 anthropic 或 openai_compatible')
        for k in ('base_url', 'effort'):
            if values.get(k) == '':
                values[k] = None
        if values.get('model') is not None and not str(values['model']).strip():
            raise ToolError('模型名不能为空')
        path = self.config_path; raw = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
        raw['llm'] = {**raw.get('llm', {}), **values}; text = json.dumps(raw, ensure_ascii=False, indent=2) + '\n'
        trial = path.with_suffix('.trial.json'); trial.write_text(text, encoding='utf-8')
        try:
            fresh = settings.load(trial)   # 先检查能不能用，再替换（设置里不允许出现密钥）
        except SystemExit as e:
            raise ToolError(str(e)) from None
        finally:
            trial.unlink(missing_ok=True)
        path.write_text(text, encoding='utf-8'); self.config['llm'] = fresh['llm']
        return self.settings()

    def set_key(self, key):
        key = str(key or '').strip()
        if len(key) > 400 or any(c.isspace() for c in key):
            raise ToolError('密钥格式不对')
        self.key = key or None

    @staticmethod
    def terms():
        return {'text': consent.TERMS.read_text(encoding='utf-8'), 'given': consent.given()}

    @staticmethod
    def agree(typed):
        if not consent.record(typed):
            raise ToolError('需要本人在输入框里打出“同意”两个字')
        return consent.given()
