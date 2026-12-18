"""桌面端：核心逻辑、HTTP 接口的防护、实时事件、MCP 的 HTTP 接入。不载入模型，不联网。"""
import asyncio
import io
import json
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

import test_interfaces as ti
from helpers import FakeEngine, config, photo
from posture_harness import consent, providers
from posture_harness.desktop import core, server
from posture_harness.providers import Turn
from posture_harness.session import ToolError

KEY = 'test-key-DO-NOT-LOG'


def require():
    """真正检查协议记录（别的测试可能把 consent.require 换成了空函数）。"""
    if not consent.given():
        raise consent.ConsentRequired('用户还没有同意用户协议')


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); root = Path(self.tmp.name)
        self.saved = (consent.require, consent.RECORD, providers.create)
        consent.require = require; consent.RECORD = root / 'consent.json'; consent.record('同意')
        self.cfg = config(); self.cfg['photos'] = str(root / 'photos'); (root / 'photos').mkdir(); photo(root / 'photos', 'a.jpg')
        self.desk = core.Desktop(self.cfg, FakeEngine(self.cfg, points=ti.LOWER_LEFT)); self.desk.config_path = root / 'config.json'

    def tearDown(self):
        self.desk.close(); consent.require, consent.RECORD, providers.create = self.saved; self.tmp.cleanup()

    def script(self, *turns):
        providers.create = lambda cfg, key=None: ti.Script(*turns)

    def wait(self):
        for _ in range(200):
            if not (self.desk.job and self.desk.job.is_alive()):
                return
            time.sleep(0.05)
        self.fail('任务没有结束')

    def kinds(self):
        return [i['kind'] for i in self.desk.hub.since(0)]


class Core(Base):
    def test_measure_only_gives_points_checks_and_ranges(self):
        v = self.desk.measure_only('a.jpg')
        self.assertTrue(v['ready']); self.assertEqual(len(v['points']), 69); self.assertEqual(v['scene']['posture'], 'standing')
        self.assertTrue(any(c['state'] == 'off' for c in v['checkup'])); self.assertTrue(all('amount_text' in c for c in v['checkup']))
        shoulder = next(m for m in v['measures'] if m['measure'] == 'shoulder_line'); self.assertIn('range95', shoulder)
        self.assertEqual(self.desk.image(v['owner'], 'photo1')[:2], b'\xff\xd8')
        with self.assertRaises(ToolError):
            self.desk.measure_only('../secret.jpg')
        with self.assertRaises(ToolError):
            self.desk.measure_only('a.jpg', posture='flying')

    def test_measure_only_reuses_body_including_whole_image_fallback(self):
        engine = self.desk.engine
        for count in (1, 0):
            engine.count = count
            with patch.object(engine, 'predict', wraps=engine.predict) as predict:
                view = self.desk.measure_only('a.jpg')
            self.assertEqual(predict.call_count, 2)
            self.assertEqual(predict.call_args_list[0].args[1], view['box'])
            self.assertLess(predict.call_args_list[1].args[1][3], 200)

    def test_upload_keeps_only_pixels(self):
        image = Image.new('RGB', (64, 48), (120, 80, 40)); exif = Image.Exif(); exif[0x0110] = 'TestCamera'; buffer = io.BytesIO(); image.save(buffer, 'JPEG', exif=exif)
        name = self.desk.upload('我的 照片.jpg', buffer.getvalue()); again = self.desk.upload('别的名字.jpg', buffer.getvalue())
        saved = Path(self.cfg['photos']) / name
        self.assertTrue(name.startswith('uploads/') and name.endswith('.png')); self.assertIn(name, self.desk.photos())
        self.assertNotIn(b'TestCamera', saved.read_bytes()); self.assertEqual(len(list(saved.parent.glob('*.png'))), 2 if again != name else 1)
        with self.assertRaises(ToolError):
            self.desk.upload('x.jpg', b'not an image')

    def test_analysis_events_follow_up_and_history(self):
        self.script(*ti.GOOD, ti.FINAL); self.desk.set_key(KEY)
        run = self.desk.analyse(['a.jpg'], question='看看肩膀'); self.wait()
        kinds = self.kinds()
        for k in ('run', 'log', 'photo', 'report', 'job'):
            self.assertIn(k, kinds)
        done = [i for i in self.desk.hub.since(0) if i['kind'] == 'job' and i['state'] == 'done'][-1]; self.assertTrue(done['report']); self.assertEqual(done['turns'], 5)
        view = self.desk.photo_view(self.desk.live[run].photos['photo1'], run); self.assertTrue(view['checkup']); self.assertEqual(view['about']['activity'], 'other')
        agent = self.desk.agents[run]; agent.provider.turns += [Turn('倾斜了 11 度', []), Turn('是 {photo1.shoulder_line}。', [])]
        self.desk.ask(run, '差多少？'); self.wait()
        rows = self.desk.run_detail(run)['rows']; events = [r['event'] for r in rows]
        self.assertIn('rejected', events); self.assertIn('11.3°', next(r for r in rows if r['event'] == 'answer')['text'])
        listed = next(r for r in self.desk.runs() if r['run'] == run); self.assertTrue(listed['report']); self.assertGreaterEqual(listed['rejected'], 1)
        self.assertEqual(self.desk.run_file(run, 'report.html').name, 'report.html')
        for bad in ('../config.json', 'log.jsonl', 'photo1.png'):
            with self.assertRaises(ToolError):
                self.desk.run_file(run, bad)
        with self.assertRaises(ToolError):
            self.desk.run_path('..')

    def test_one_job_at_a_time_and_needs_key(self):
        self.script(*ti.GOOD, ti.FINAL)
        with self.assertRaises(providers.ProviderError):
            self.desk.analyse(['a.jpg'])
        self.desk.set_key(KEY); gate = threading.Event(); self.desk._start('x', gate.wait)
        with self.assertRaises(core.Busy):
            self.desk.analyse(['a.jpg'])
        gate.set(); self.wait()

    def test_consent_must_be_typed(self):
        consent.RECORD.unlink(); self.script(*ti.GOOD, ti.FINAL); self.desk.set_key(KEY)
        with self.assertRaises(consent.ConsentRequired):
            self.desk.analyse(['a.jpg'])
        with self.assertRaises(ToolError):
            self.desk.agree('好的')
        self.assertFalse(consent.given()); self.assertTrue(self.desk.agree('同意'))

    def test_key_stays_in_memory(self):
        self.script(*ti.GOOD, ti.FINAL); self.desk.set_key(KEY); run = self.desk.analyse(['a.jpg']); self.wait()
        seen = json.dumps([self.desk.status(), self.desk.settings(), self.desk.runs(), self.desk.run_detail(run), self.desk.hub.since(0)], ensure_ascii=False, default=str)
        files = ''.join(p.read_text(encoding='utf-8', errors='ignore') for p in Path(self.cfg['runs']).rglob('*') if p.is_file() and p.suffix in ('.jsonl', '.md', '.html'))
        self.assertNotIn(KEY, seen); self.assertNotIn(KEY, files); self.assertTrue(self.desk.status()['has_key'])
        with self.assertRaises(ToolError):
            self.desk.set_key('two words')

    def test_settings_refuse_secrets_and_keep_other_items(self):
        self.desk.config_path.write_text(json.dumps({'photos': 'photos', 'llm': {'model': 'old'}}), encoding='utf-8')
        out = self.desk.save_settings({'provider': 'openai_compatible', 'model': 'deepseek-flash', 'base_url': 'https://api.deepseek.com', 'effort': ''})
        self.assertEqual(out['model'], 'deepseek-flash'); self.assertIsNone(out['effort']); saved = json.loads(self.desk.config_path.read_text(encoding='utf-8'))
        self.assertEqual(saved['photos'], 'photos')
        with self.assertRaises(ToolError):
            self.desk.save_settings({'api_key_env': 'sk-abcdef ghijk'})
        with self.assertRaises(ToolError):
            self.desk.save_settings({'provider': 'other'})


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]


class Http(Base):
    """真正启动服务，用 HTTP 访问。"""

    def setUp(self):
        super().setUp(); import uvicorn
        self.desk.warm = lambda: None   # 不在后台载入真正的模型
        self.port = free_port(); self.token = 'tok-' + str(self.port)
        app = server.create_app(self.desk, self.token, self.port); self.server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=self.port, log_level='warning'))
        self.thread = threading.Thread(target=self.server.run, daemon=True); self.thread.start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)

    def tearDown(self):
        self.server.should_exit = True; self.thread.join(5); super().tearDown()

    def get(self, path, data=None, headers=None, method=None):
        h = {'X-Token': self.token, **(headers or {})}; body = None
        if data is not None:
            body = json.dumps(data).encode(); h['Content-Type'] = 'application/json'
        request = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', body, h, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_guard(self):
        self.assertEqual(self.get('/api/status')[0], 200)
        self.assertEqual(self.get('/api/status', headers={'X-Token': 'wrong'})[0], 401)
        self.assertEqual(self.get(f'/api/status?t={self.token}', headers={'X-Token': ''})[0], 200)
        self.assertEqual(self.get('/api/status', headers={'Host': f'evil.example:{self.port}'})[0], 421)
        self.assertEqual(self.get('/api/status', headers={'Origin': 'http://evil.example'})[0], 403)
        self.assertEqual(self.get('/', headers={'X-Token': ''})[0], 200)

    def test_measure_and_events(self):
        code, body = self.get('/api/measure', {'file': 'a.jpg'}); self.assertEqual(code, 200); owner = json.loads(body)['owner']
        self.assertEqual(self.get(f'/api/image/{owner}/photo1')[0], 200)
        code, body = self.get('/api/measure', {'file': '../a.jpg'}); self.assertEqual(code, 400); self.assertIn('照片文件夹', json.loads(body)['error'])
        self.desk.hub.publish('status', state='ready')
        with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{self.port}/events?since=0&t={self.token}'), timeout=10) as r:
            line = b''
            while not line.startswith(b'data:'):
                line = r.readline()
        self.assertEqual(json.loads(line[5:])['kind'], 'status')

    def test_analyse_needs_consent_over_http(self):
        consent.RECORD.unlink(); self.script(*ti.GOOD, ti.FINAL); self.desk.set_key(KEY)
        code, body = self.get('/api/analyse', {'files': ['a.jpg']}); self.assertEqual(code, 403); self.assertFalse(json.loads(body)['consent'])
        self.assertEqual(self.get('/api/consent', {'typed': '同意'})[0], 200)
        code, body = self.get('/api/analyse', {'files': ['a.jpg']}); self.assertEqual(code, 200); self.wait()
        self.assertEqual(self.get('/api/runs/' + json.loads(body)['run'] + '/files/report.html')[0], 200)

    def test_mcp_over_http_shows_up_live(self):
        async def drive():
            from mcp import Client
            from mcp.client.streamable_http import streamable_http_client
            out = {}
            async with Client(streamable_http_client(f'http://127.0.0.1:{self.port}/mcp')) as c:
                async def call(name, **a):
                    r = await c.call_tool(name, a); return json.loads(r.content[0].text)
                out['tools'] = [t.name for t in (await c.list_tools()).tools]; await call('start_analysis', files=['a.jpg'])
                for turn in (*ti.GOOD, ti.FINAL):
                    for name, a in turn:
                        out[name] = await call(name, **a)
            return out
        out = asyncio.run(drive())
        self.assertIn('submit_report', out['tools']); self.assertTrue(out['submit_report']['accepted'])
        runs = [i for i in self.desk.hub.since(0) if i['kind'] == 'run']; self.assertEqual(runs[0]['source'], 'mcp'); self.assertIn('report', self.kinds())


if __name__ == '__main__':
    unittest.main()
