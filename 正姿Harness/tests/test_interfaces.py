"""循环、两种 API 接口和 MCP 服务。接口请求只发到本机的假服务。"""
import asyncio
import io
import itertools
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from helpers import ABOUT, empty, photo, session
from posture_harness import agent, providers, tools
from posture_harness.providers import Call, ProviderError, Turn

LOWER_LEFT = {'C5': (250, 150)}
GOOD = ([('inspect_photo', {'photo': 'photo1'})], [('describe_photo', {'photo': 'photo1', **ABOUT})], [('set_scene', {'photo': 'photo1', 'posture': 'standing', 'view': 'front', 'evidence': '脸和胸口朝向镜头'})],
        [('check_posture', {'photo': 'photo1'})])
FINAL = [('submit_report', empty(findings=[{'measure': 'photo1.shoulder_line', 'text': '左肩低一些。'}], look=[{'photo': 'photo1', 'item': i, 'answer': 'no'} for i in ('rounded_shoulders', 'one_leg', 'toes_out', 'toes_in', 'high_heels')],
                                training=[{'exercise': e, 'why': '左肩低一些。'} for e in ('neck_side_stretch', 'standing_row', 'shoulder_blades')]))]
KEY = 'test-key-DO-NOT-LOG'


class Script:
    """按顺序给出预先写好的回合；超出后重复最后一个。"""

    def __init__(self, *turns):
        self.turns = list(turns); self.seen = []; self.n = 0

    def start(self, system, specs):
        self.system = system

    def add_user(self, text):
        self.seen.append(text)

    def add_results(self, results):
        self.seen.append(results)

    def turn(self):
        t = self.turns[min(self.n, len(self.turns) - 1)]; self.n += 1
        if isinstance(t, Exception):
            raise t
        return t if isinstance(t, Turn) else Turn('', [Call(f'c{self.n}_{i}', n, a) for i, (n, a) in enumerate(t)], {'input': 10, 'cached': 0, 'output': 5})


class Loop(unittest.TestCase):
    def go(self, *turns):
        s = session(points=LOWER_LEFT); p = Script(*turns); a = agent.Agent(s, p)
        return s, p, a, a.analyse()

    def test_full_run_and_follow_up(self):
        s, p, a, text = self.go(*GOOD, FINAL)
        self.assertIn('左肩低一些', text); self.assertNotIn('固定模板', text); self.assertEqual(a.usage['input'], 50); self.assertIn('submit_report', p.system)
        p.turns += [Turn('倾斜了 11 度', []), Turn('是 {photo1.shoulder_line}。', [])]
        self.assertIn('11.3°', a.ask('差多少？')); self.assertTrue(any('没有通过检查' in x for x in p.seen if isinstance(x, str)))

    def test_endless_calls_stop_and_fall_back(self):
        s, p, a, text = self.go([('lookup', {'topic': '髋'})])
        self.assertEqual(p.n, s.config['limits']['turns']); self.assertIn('固定模板', text)

    def test_bad_reports_fall_back_to_program_results(self):
        s, p, a, text = self.go(*GOOD, [('submit_report', empty(summary='有侧弯，倾斜 11 度'))])
        self.assertEqual(s.report_attempts, s.config['limits']['report_attempts'])
        self.assertIn('固定模板', text); self.assertIn('11.3°', text); self.assertNotIn('有侧弯，', text); self.assertIn('两只脚平均受力' if 'shoulder_vs' in text else '弹力带划船', text)

    def test_silent_model_is_reminded_twice(self):
        s, p, a, text = self.go(Turn('好的', [])); self.assertEqual(p.n, 3); self.assertIn('固定模板', text)

    def test_cut_or_broken_arguments_are_not_run(self):
        s, p, a, _ = self.go(Turn('', [Call('x', 'inspect_photo', {'photo': 'photo1'})], note='cut'), Turn('', [Call('y', 'inspect_photo', None)]), *GOOD, FINAL)
        self.assertTrue(p.seen[1][0][3] and p.seen[2][0][3])

    def test_interface_error_reaches_the_user(self):
        with self.assertRaises(ProviderError):
            self.go(ProviderError('连不上'))


class FakeAPI:
    """本机假接口，记录收到的请求。"""

    def __init__(self, *replies):
        api = self; self.requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                api.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                code, reply = replies[min(len(api.requests), len(replies)) - 1]; data = json.dumps(reply).encode()
                self.send_response(code); self.send_header('content-type', 'application/json'); self.send_header('content-length', str(len(data))); self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass
        self.server = HTTPServer(('127.0.0.1', 0), Handler); self.url = f'http://127.0.0.1:{self.server.server_port}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.server.shutdown(); self.server.server_close()


def claude(*blocks, stop='tool_use'):
    return 200, {'id': 'm', 'type': 'message', 'role': 'assistant', 'model': 'x', 'content': list(blocks), 'stop_reason': stop, 'stop_sequence': None,
                 'usage': {'input_tokens': 7, 'output_tokens': 3}}


class Interfaces(unittest.TestCase):
    def setUp(self):
        self.env = dict(os.environ); os.environ['POSTURE_API_KEY'] = KEY
        os.environ['ANTHROPIC_AUTH_TOKEN'] = 'someone-elses-token'; os.environ['ANTHROPIC_BASE_URL'] = 'http://127.0.0.1:9'

    def tearDown(self):
        os.environ.clear(); os.environ.update(self.env)

    def no_secret(self, s):
        for f in s.folder.rglob('*'):
            self.assertNotIn(KEY.encode(), f.read_bytes(), f.name)

    def analyse(self, provider, url, points=LOWER_LEFT):
        s = session(points=points); s.config['llm'].update(provider=provider, base_url=url, model='some-model')
        return s, agent.Agent(s, providers.create(s.config)).analyse()

    def test_anthropic(self):
        think = {'type': 'thinking', 'thinking': '', 'signature': 'sig'}; n = itertools.count()
        replies = [claude(think, *[{'type': 'tool_use', 'id': f't{next(n)}', 'name': name, 'input': a} for name, a in turn]) for turn in (*GOOD, FINAL)]
        with FakeAPI(*replies) as api:
            s, text = self.analyse('anthropic', api.url)
        self.assertIn('左肩低一些', text); path, headers, body = api.requests[-1]
        self.assertTrue(path.startswith('/v1/messages')); self.assertEqual((headers['x-api-key'], headers['authorization']), (KEY, f'Bearer {KEY}'))
        self.assertEqual(body['output_config'], {'effort': 'medium'}); self.assertNotIn('fallbacks', body)
        self.assertEqual([m['role'] for m in body['messages']], ['user', 'assistant'] * 4 + ['user'])
        self.assertEqual(body['messages'][1]['content'][0], think)
        result = body['messages'][2]['content'][0]; self.assertEqual((result['type'], result['tool_use_id']), ('tool_result', 't0'))
        self.assertEqual(result['content'][2]['source']['media_type'], 'image/jpeg')
        for (_, _, a), (_, _, b) in zip(api.requests, api.requests[1:]):   # 历史只追加
            self.assertEqual(b['messages'][:len(a['messages'])], a['messages']); self.assertEqual((a['system'], a['tools']), (b['system'], b['tools']))
        self.no_secret(s)

    def test_openai_compatible(self):
        n = itertools.count()

        def reply(turn):
            calls = [{'id': f't{next(n)}', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(a, ensure_ascii=False)}} for name, a in turn]
            return 200, {'id': 'c', 'object': 'chat.completion', 'created': 0, 'model': 'x', 'usage': {'prompt_tokens': 7, 'completion_tokens': 3, 'total_tokens': 10},
                         'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': {'role': 'assistant', 'content': None, 'reasoning_content': 'r', 'tool_calls': calls}}]}
        with FakeAPI(*[reply(t) for t in (GOOD[0] + [('lookup', {'topic': 'hips'})], *GOOD[1:], FINAL)]) as api:
            s, text = self.analyse('openai_compatible', api.url + '/v1')
        self.assertIn('左肩低一些', text); path, headers, body = api.requests[-1]
        self.assertEqual(path, '/v1/chat/completions'); self.assertEqual(headers['authorization'], f'Bearer {KEY}')
        self.assertEqual([m['role'] for m in body['messages']][:6], ['system', 'user', 'assistant', 'tool', 'tool', 'user'])
        self.assertEqual(body['messages'][2]['reasoning_content'], 'r'); self.assertNotIn('max_tokens', body)
        self.assertTrue(body['messages'][5]['content'][1]['image_url']['url'].startswith('data:image/jpeg;base64,')); self.no_secret(s)

    def test_errors_are_plain_and_hide_the_key(self):
        for code, word in ((401, '密钥无效'), (404, '找不到模型'), (400, '错误 400')):
            with FakeAPI((code, {'type': 'error', 'error': {'type': 'x', 'message': 'bad'}})) as api:
                for provider in ('anthropic', 'openai_compatible'):
                    with self.assertRaises(ProviderError) as e:
                        self.analyse(provider, api.url)
                    self.assertIn(word, str(e.exception)); self.assertNotIn(KEY, str(e.exception))

    def test_refusal(self):
        with FakeAPI(claude(stop='refusal')) as api, self.assertRaises(ProviderError):
            self.analyse('anthropic', api.url)

    def test_missing_key(self):
        del os.environ['POSTURE_API_KEY']; old = sys.stdin; sys.stdin = io.StringIO()
        try:
            with self.assertRaises(ProviderError):
                self.analyse('anthropic', None)
        finally:
            sys.stdin = old


class MCP(unittest.TestCase):
    """真正启动服务进程，用 MCP 客户端走完流程。"""

    async def drive(self, folder, agreed):
        from mcp import Client, StdioServerParameters
        from mcp.client.stdio import stdio_client
        env = {**os.environ, 'TEST_PHOTOS': str(folder), 'TEST_AGREED': '1' if agreed else ''}; out = {}
        server = StdioServerParameters(command=sys.executable, args=['-B', str(Path(__file__).parent / 'fake_mcp_server.py')], env=env)
        async with Client(stdio_client(server)) as c:
            async def call(name, **a):
                r = await c.call_tool(name, a); return json.loads(r.content[0].text), r
            out['tools'] = [t.name for t in (await c.list_tools()).tools]; out['list'], r = await call('list_photos'); out['refused'] = r.is_error
            if not agreed:
                return out
            out['outside'] = (await call('start_analysis', files=['../secret.jpg']))[1].is_error
            out['early'] = (await call('measure', photo='photo1', measures=['knee_left']))[1].is_error
            out['start'], _ = await call('start_analysis', files=['a.jpg'], question='看看肩膀')
            for turn in (*GOOD, FINAL):
                for name, a in turn:
                    out[name], r = await call(name, **a); out[name + '_types'] = [b.type for b in r.content]
        return out

    def test_stdio_server_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t) / 'photos'; folder.mkdir(); photo(folder, 'a.jpg'); photo(t, 'secret.jpg')
            out = asyncio.run(self.drive(folder, True)); refused = asyncio.run(self.drive(folder, False))
        self.assertEqual(out['tools'], ['list_photos', 'start_analysis'] + [s['name'] for s in tools.SPECS])
        self.assertEqual(out['list']['files'], ['a.jpg']); self.assertTrue(out['outside'] and out['early'])
        self.assertIn('submit_report', out['start']['instructions']); self.assertIn('image', out['inspect_photo_types'])
        self.assertTrue(out['submit_report']['accepted']); self.assertIn('11.3°', out['submit_report']['report_markdown'])
        self.assertTrue(refused['refused']); self.assertIn('协议', refused['list']['error'])


if __name__ == '__main__':
    unittest.main()
