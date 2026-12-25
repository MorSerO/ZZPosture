"""桌面端的本机网页服务：界面用的接口、实时事件、MCP（Streamable HTTP）。只监听 127.0.0.1。"""
from __future__ import annotations
import asyncio
import contextlib
import json
import secrets
from pathlib import Path
from urllib.parse import unquote

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import consent, providers
from ..session import ToolError
from .core import Busy, Desktop
from . import profiles

STATIC = Path(__file__).resolve().parent / 'static'
NO_CACHE = {'Cache-Control': 'no-store'}


def _json(data, status=200):
    return JSONResponse(json.loads(json.dumps(data, ensure_ascii=False, default=str)), status_code=status, headers=NO_CACHE)


def _fail(e):
    """给界面看的错误；不包含密钥（密钥从不进入异常文字）。"""
    if isinstance(e, Busy):
        return _json({'error': str(e)}, 409)
    if isinstance(e, consent.ConsentRequired):
        return _json({'error': str(e), 'consent': False}, 403)
    if isinstance(e, (ToolError, providers.ProviderError, ValueError, KeyError)):
        return _json({'error': str(e)}, 400)
    return _json({'error': f'程序出错：{type(e).__name__}'}, 500)


class Guard:
    """防止别的网页或程序调用：Host 只能是本机地址，Origin 只能是本服务，/api 和 /events 必须带令牌。"""

    def __init__(self, app, token, port):
        self.app = app; self.token = token.encode(); self.hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        self.origins = {f'http://{h}' for h in self.hosts}

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        request = Request(scope); refuse = None
        if request.headers.get('host') not in self.hosts:
            refuse = Response('Host 不对', 421)
        elif request.headers.get('origin') and request.headers['origin'] not in self.origins:
            refuse = Response('Origin 不对', 403)
        elif request.url.path.startswith('/api/') or request.url.path == '/events':
            given = (request.headers.get('x-token') or request.query_params.get('t') or '').encode()
            if not secrets.compare_digest(given, self.token):
                refuse = Response('需要令牌', 401)
        if refuse is not None:
            return await refuse(scope, receive, send)
        return await self.app(scope, receive, send)


def create_app(desk: Desktop, token: str, port: int, mcp=True):
    async def body(request):
        try:
            return await request.json()
        except ValueError:
            raise ToolError('请求内容不是 JSON') from None

    def handler(work):
        async def endpoint(request):
            try:
                return await work(request)
            except Exception as e:   # noqa: BLE001 —— 全部转成给界面看的错误
                return _fail(e)
        return endpoint

    async def index(request):
        return FileResponse(STATIC / 'index.html', headers=NO_CACHE)

    async def status(request):
        return _json(desk.status())

    async def photos(request):
        if request.method == 'POST':
            data = await request.body(); name = unquote(request.headers.get('x-filename', 'photo'))
            return _json({'file': await asyncio.to_thread(desk.upload, name, data)})
        return _json({'files': desk.photos()})

    async def thumb(request):
        data = await asyncio.to_thread(desk.thumbnail, request.query_params.get('file', ''))
        return Response(data, media_type='image/jpeg', headers={'Cache-Control': 'max-age=600'})

    async def measure(request):
        b = await body(request)
        return _json(await asyncio.to_thread(desk.measure_only, b.get('file'), b.get('posture') or 'standing', b.get('view') or None, b.get('facing') or None))

    async def analyse(request):
        b = await body(request); files = b.get('files') or []
        if not isinstance(files, list) or not 1 <= len(files) <= 8:
            raise ToolError('一次选 1 到 8 张照片')
        return _json({'run': await asyncio.to_thread(desk.analyse, files, b.get('same_person') is True, b.get('question') or '')})

    async def ask(request):
        b = await body(request); await asyncio.to_thread(desk.ask, b.get('run'), b.get('question'))
        return _json({'ok': True})

    async def view(request):
        p = desk.find_photo(request.path_params['owner'], request.path_params['photo'])
        return _json(desk.photo_view(p, request.path_params['owner']))

    async def image(request):
        data = await asyncio.to_thread(desk.image, request.path_params['owner'], request.path_params['photo'])
        return Response(data, media_type='image/jpeg', headers=NO_CACHE)

    async def runs(request):
        return _json({'runs': await asyncio.to_thread(desk.runs)})

    async def run(request):
        return _json(await asyncio.to_thread(desk.run_detail, request.path_params['run']))

    async def run_file(request):
        path = desk.run_file(request.path_params['run'], request.path_params['name'])
        return FileResponse(path, headers=NO_CACHE)

    async def settings_(request):
        if request.method == 'PUT':
            return _json(await asyncio.to_thread(desk.save_settings, await body(request)))
        return _json(desk.settings())

    async def key(request):
        if request.method == 'DELETE':
            desk.set_key('')
        else:
            desk.set_key((await body(request)).get('key'))
        return _json({'has_key': bool(desk.key)})

    async def terms(request):
        if request.method == 'POST':
            return _json({'given': desk.agree((await body(request)).get('typed'))})
        return _json(desk.terms())

    async def shutdown(request):
        getattr(desk, 'stop', lambda: None)()
        return _json({'ok': True})

    async def events(request):
        """SSE：先补发 since 之后的事件，再实时推送。"""
        from sse_starlette.sse import EventSourceResponse
        loop = asyncio.get_running_loop(); queue = asyncio.Queue(); desk.hub.subscribe(loop, queue)
        try:
            since = int(request.query_params.get('since') or 0)
        except ValueError:
            since = 0
        since = min(since, desk.hub.seq)   # 服务重启过、编号变小时，不要把新事件也过滤掉

        async def stream():
            try:
                for item in desk.hub.since(since):
                    yield {'id': str(item['seq']), 'data': json.dumps(item, ensure_ascii=False, default=str)}
                while True:
                    item = await queue.get()
                    if item['seq'] > since:
                        yield {'id': str(item['seq']), 'data': json.dumps(item, ensure_ascii=False, default=str)}
            finally:
                desk.hub.unsubscribe(loop, queue)
        return EventSourceResponse(stream(), ping=15, headers=NO_CACHE)

    routes = [
        Route('/', index),
        *profiles.routes(desk, handler, _json, NO_CACHE),
        Route('/api/status', handler(status)),
        Route('/api/photos', handler(photos), methods=['GET', 'POST']),
        Route('/api/thumb', handler(thumb)),
        Route('/api/measure', handler(measure), methods=['POST']),
        Route('/api/analyse', handler(analyse), methods=['POST']),
        Route('/api/ask', handler(ask), methods=['POST']),
        Route('/api/view/{owner}/{photo}', handler(view)),
        Route('/api/image/{owner}/{photo}', handler(image)),
        Route('/api/runs', handler(runs)),
        Route('/api/runs/{run}', handler(run)),
        Route('/api/runs/{run}/files/{name}', handler(run_file)),
        Route('/api/settings', handler(settings_), methods=['GET', 'PUT']),
        Route('/api/key', handler(key), methods=['POST', 'DELETE']),
        Route('/api/consent', handler(terms), methods=['GET', 'POST']),
        Route('/api/shutdown', handler(shutdown), methods=['POST']),
        Route('/events', events),
        Mount('/static', StaticFiles(directory=STATIC)),
    ]

    manager = None
    if mcp:
        from mcp.server.streamable_http_manager import StreamableHTTPASGIApp, StreamableHTTPSessionManager
        from mcp.server.transport_security import TransportSecuritySettings
        from ..mcp_server import build
        hosts = [f'127.0.0.1:{port}', f'localhost:{port}']
        manager = StreamableHTTPSessionManager(build(desk.config, desk.engine), security_settings=TransportSecuritySettings(
            allowed_hosts=hosts, allowed_origins=[f'http://{h}' for h in hosts]))
        routes.append(Route('/mcp', StreamableHTTPASGIApp(manager), methods=['GET', 'POST', 'DELETE']))

    @contextlib.asynccontextmanager
    async def lifespan(app):
        desk.warm()
        if manager is None:
            yield
        else:
            async with manager.run():
                yield
        desk.close()

    return Starlette(routes=routes, middleware=[Middleware(Guard, token=token, port=port)], lifespan=lifespan)


def serve(config, port=8765, token=None):
    import uvicorn
    token = token or secrets.token_urlsafe(24); desk = Desktop(config); app = create_app(desk, token, port)
    runner = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning', access_log=False))
    desk.stop = lambda: setattr(runner, 'should_exit', True)   # 窗口关闭时调用 /api/shutdown
    print(f'正姿桌面端服务：http://127.0.0.1:{port}/?t={token}', flush=True)
    print(f'MCP 地址：http://127.0.0.1:{port}/mcp', flush=True)
    runner.run()
