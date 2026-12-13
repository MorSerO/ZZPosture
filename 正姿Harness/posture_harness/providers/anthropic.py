"""Claude 接口。"""
from __future__ import annotations
import base64

from . import Call, ProviderError, Turn

OFFICIAL = 'https://api.anthropic.com'
FALLBACK_MODELS = ('claude-opus-5-5', 'claude-opus-5', 'claude-sonnet-5-5', 'claude-fable-5')


def _image(data):
    return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': base64.b64encode(data).decode()}}


class AnthropicProvider:
    def __init__(self, llm, key):
        import anthropic
        self.sdk = anthropic; self.llm = llm
        headers = {'x-api-key': key} if llm['base_url'] else None   # 有些兼容服务只认这个旧写法
        self.client = anthropic.Anthropic(api_key=key, base_url=llm['base_url'] or OFFICIAL, default_headers=headers)   # 显式传入，不读取环境里的其他凭据或地址
        self.messages = []; self.system = ''; self.tools = []

    def start(self, system, specs):
        self.system = system; self.tools = [{'name': s['name'], 'description': s['description'], 'input_schema': s['schema']} for s in specs]

    def add_user(self, text):
        self._append([{'type': 'text', 'text': text}])

    def add_results(self, results):
        """results：[(Call, 文字, [(JPEG, 说明)], 是否失败)]，同一轮的结果放进同一条消息。"""
        blocks = []
        for call, text, pictures, failed in results:
            content = [{'type': 'text', 'text': text}]
            for data, caption in pictures:
                content += [{'type': 'text', 'text': caption}, _image(data)]
            blocks.append({'type': 'tool_result', 'tool_use_id': call.id, 'content': content, 'is_error': failed})
        self._append(blocks)

    def _append(self, blocks):
        if self.messages and self.messages[-1]['role'] == 'user':
            self.messages[-1]['content'] += blocks   # 只会发生在还没发送过的消息上
        else:
            self.messages.append({'role': 'user', 'content': blocks})

    def turn(self):
        a = self.sdk; extra = {}
        if self.llm['effort']:
            extra['output_config'] = {'effort': self.llm['effort']}
        if not self.llm['base_url'] and self.llm['model'].startswith(FALLBACK_MODELS):
            extra |= {'betas': ['server-side-fallback-2026-07-01'], 'fallbacks': 'default'}   # 模型因安全策略拒答时，由官方换一个模型续答
        try:
            r = self.client.beta.messages.create(model=self.llm['model'], max_tokens=self.llm['max_tokens'], system=self.system, tools=self.tools,
                                                 messages=self.messages, cache_control={'type': 'ephemeral'}, **extra)
        except a.AuthenticationError:
            raise ProviderError('API 密钥无效。') from None
        except a.PermissionDeniedError:
            raise ProviderError('这个密钥没有权限使用所选模型。') from None
        except a.NotFoundError:
            raise ProviderError(f"找不到模型 {self.llm['model']}，请检查 config.json 里的 model 和 base_url。") from None
        except a.RateLimitError:
            raise ProviderError('请求太频繁，或额度已用完。请稍后再试。') from None
        except a.APIStatusError as e:
            raise ProviderError(f'接口返回错误 {e.status_code}：{str(getattr(e, "message", ""))[:400]}') from None
        except a.APIConnectionError:
            raise ProviderError('连不上接口，请检查网络、代理和 base_url。') from None
        if r.stop_reason == 'refusal':
            raise ProviderError('模型拒绝了这次请求。可以换一张照片或换一个模型再试。')
        self.messages.append({'role': 'assistant', 'content': r.content}); u = r.usage
        usage = {'input': u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0), 'cached': u.cache_read_input_tokens or 0, 'output': u.output_tokens}
        calls = [Call(b.id, b.name, b.input if isinstance(b.input, dict) else None) for b in r.content if b.type == 'tool_use']
        return Turn('\n'.join(b.text for b in r.content if b.type == 'text'), calls, usage, 'cut' if r.stop_reason == 'max_tokens' else '')
