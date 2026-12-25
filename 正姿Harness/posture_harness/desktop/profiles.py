"""Local desktop profiles. Only an explicit save persists a photo and its measured values."""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from contextlib import contextmanager
from datetime import date
from uuid import uuid4

from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response
from starlette.routing import Route

from .. import __version__, images
from ..session import ToolError


def text_field(data, name, limit, required=False):
    value = data.get(name, '')
    if not isinstance(value, str) or len(value.strip()) > limit or (required and not value.strip()):
        raise ToolError(f'请检查输入，{name} 限 {limit} 个字符')
    return value.strip()


def capture_date(data):
    value = text_field(data, 'date', 10, required=True)
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise ToolError('请填写正确的拍摄日期') from None
    if day > date.today() or day.isoformat() != value:
        raise ToolError('拍摄日期应为今天或之前的日期')
    return value


def snapshot(desk, data):
    owner = text_field(data, 'owner', 120, required=True)
    key = text_field(data, 'photo', 30, required=True)
    photo = desk.find_photo(owner, key)
    session = desk.live.get(owner)
    if session and not session.report:
        raise ToolError('请等报告生成后再保存')
    if photo.key != key or not photo.scene or photo.conflict or not photo.measured:
        raise ToolError('请先完成这张照片的测量')
    view = desk.photo_view(photo, owner)
    # Only keep display data and the original numeric result, never provider/config data.
    scene = {k: photo.scene.get(k) for k in ('posture', 'view', 'facing', 'mirrored', 'camera')}
    loaded = getattr(desk.engine, '_flash', None)
    model = getattr(loaded, 'config', {}).get('weights_sha256') or desk.config.get('flash_revision')
    details = {k: view[k] for k in ('size', 'box', 'points', 'skeleton', 'quality', 'measures', 'checkup')}
    details.update(scene=scene, model=model, version=__version__, raw=photo.result.get('measures', []),
                   source=owner if session else None, photo=key, schema=1)
    for m in details['measures']:
        source = photo.measured[m['measure']]
        m['blocked'] = bool(source.get('askew') or source.get('tilted_camera'))
    # Rebuild RGB from pixels so even embedded metadata on a small image is removed.
    preview = images.shrink(photo.image, 1600).convert('RGB')
    pixels = preview.tobytes()
    buf = io.BytesIO()
    Image.frombytes('RGB', preview.size, pixels).save(buf, 'JPEG', quality=91)
    identity = hashlib.sha256(pixels)
    identity.update(json.dumps([preview.size, view['box'], scene, model, details['measures']],
                               sort_keys=True, ensure_ascii=False).encode())
    return identity.hexdigest(), json.dumps(details, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()), buf.getvalue()


class Profiles:
    def __init__(self, desk):
        self.desk = desk
        self.path = desk.runs_folder() / 'profiles.sqlite3'

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(exist_ok=True, parents=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA secure_delete=ON')
            db.executescript("""
                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, goal TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS visits (
                    seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
                    profile TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    day TEXT NOT NULL, note TEXT NOT NULL, identity TEXT NOT NULL,
                    snapshot TEXT NOT NULL, image BLOB NOT NULL,
                    UNIQUE(profile, identity)
                );
                CREATE INDEX IF NOT EXISTS by_day ON visits(profile, day, seq);
            """)
            with db:
                yield db
        except sqlite3.IntegrityError as error:
            if 'profiles.name' in str(error):
                raise ToolError('这个档案名已经使用，请换一个名字') from None
            raise ToolError('档案已变化，请刷新后重试') from None
        finally:
            db.close()

    def list_profiles(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute("""
                SELECT p.id,p.name,p.goal,count(v.id) AS count,max(v.day) AS latest
                FROM profiles p LEFT JOIN visits v ON p.id=v.profile
                GROUP BY p.id ORDER BY latest DESC,p.name
            """)]

    @staticmethod
    def new_person(db, data):
        profile = uuid4().hex
        db.execute('INSERT INTO profiles VALUES(?,?,?)',
                   (profile, text_field(data, 'name', 40, required=True), text_field(data, 'goal', 240)))
        return profile

    def profiles(self, method, profile, data):
        if method in ('GET','HEAD'):
            return {'profiles': self.list_profiles(), 'today': date.today().isoformat()}
        with self.connection() as db:
            if method == 'DELETE':
                deleted = db.execute('DELETE FROM profiles WHERE id=?', (profile,))
                if not deleted.rowcount:
                    raise ToolError('档案不存在')
                return {'deleted': True}
            if profile is None:
                return {'id': self.new_person(db, data)}
            name = text_field(data, 'name', 40, required=True)
            goal = text_field(data, 'goal', 240)
            if not db.execute('UPDATE profiles SET name=?,goal=? WHERE id=?', (name, goal, profile)).rowcount:
                raise ToolError('档案不存在')
            return {'id': profile}

    def visits(self, method, profile, visit, data, image=False):
        if method == 'POST':
            day = capture_date(data)
            note = text_field(data, 'note', 240)
            identity, detail, preview = snapshot(self.desk, data)
        with self.connection() as db:
            if method == 'POST' and profile == 'new':
                profile = self.new_person(db, data)
            elif not db.execute('SELECT 1 FROM profiles WHERE id=?', (profile,)).fetchone():
                raise ToolError('档案不存在')
            if method == 'POST':
                result = db.execute("""INSERT INTO visits (id,profile,day,note,identity,snapshot,image)
                    VALUES (?,?,?,?,?,?,?) ON CONFLICT(profile,identity) DO NOTHING""",
                    (uuid4().hex, profile, day, note, identity, detail, preview))
                saved = db.execute('SELECT id FROM visits WHERE profile=? AND identity=?', (profile,identity)).fetchone()
                return {'id': saved['id'], 'profile': profile, 'duplicate': not result.rowcount}
            if visit is None:
                rows = db.execute('SELECT id,day,note,snapshot FROM visits WHERE profile=? ORDER BY day,seq', (profile,))
                items = []
                for row in rows:
                    detail = json.loads(row['snapshot'])
                    items.append({'id':row['id'], 'date':row['day'], 'note':row['note'],
                                  **{k:detail[k] for k in ('scene','model','version','measures','source')},
                                  'flags':{c['measure']:c['state'] for c in detail['checkup']}})
                return {'records':items}
            args = (profile, visit)
            if method == 'DELETE':
                result = db.execute('DELETE FROM visits WHERE profile=? AND id=?', args)
            elif method == 'PUT':
                result = db.execute('UPDATE visits SET day=?,note=? WHERE profile=? AND id=?',
                                    (capture_date(data), text_field(data,'note',240), *args))
            else:
                col = 'image' if image else 'snapshot'
                row = db.execute(f'SELECT {col} FROM visits WHERE profile=? AND id=?', args).fetchone()
                if row:
                    return row[col] if image else json.loads(row[col])
                raise ToolError('找不到该档案下的测量记录')
            if not result.rowcount:
                raise ToolError('找不到该档案下的测量记录')
            return {'ok':True}


def routes(desk, handler, response, no_cache):
    store = Profiles(desk)

    async def parse_body(request):
        method = request.method
        body = await request.json() if method in ('POST','PUT') else {}
        if not isinstance(body, dict):
            raise ToolError('提交内容应为对象')
        return body

    async def profile_endpoint(request):
        data = await run_in_threadpool(store.profiles, request.method, request.path_params.get('profile'),
                                       await parse_body(request))
        return response(data)

    async def record_endpoint(request):
        image = request.url.path.endswith('/image')
        data = await run_in_threadpool(store.visits, request.method, request.path_params['profile'],
                                       request.path_params.get('visit'), await parse_body(request), image)
        if image:
            return Response(data, media_type='image/jpeg', headers=no_cache)
        return response(data)

    base = '/api/profiles'
    records = base + '/{profile}/records'
    item = records + '/{visit}'
    return [
        Route(base, handler(profile_endpoint), methods=['GET', 'POST']),
        Route(base+'/{profile}', handler(profile_endpoint), methods=['PUT', 'DELETE']),
        Route(records, handler(record_endpoint), methods=['GET', 'POST']),
        Route(item, handler(record_endpoint), methods=['GET', 'PUT', 'DELETE']),
        Route(item+'/image', handler(record_endpoint), methods=['GET']),
    ]
