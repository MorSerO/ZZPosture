"""兼容 OpenAI 聊天接口的服务，包括本机模型。模型必须能看图、能调用工具。"""
from __future__ import annotations
import base64
import json

from . import Call, ProviderError, Turn


class OpenAICompatibleProvider:
    def __init__(self, llm, key):
        import openai
        self.sdk = openai; self.llm = llm; self.client = openai.OpenAI(api_key=key, base_url=llm['base_url']); self.messages = []; self.tools = []

    def start(self, system, specs):
        self.messages = [{'role': 'system', 'content': system}]
        self.tools = [{'type': 'function', 'function': {'name': s['name'], 'description': s['description'], 'parameters': s['schema']}} for s in specs]

    def add_user(self, text):
        self.messages.append({'role': 'user', 'content': text})

    def add_results(self, results):
        """这类接口的工具结果只能放文字，所以图片紧跟着用一条用户消息发送。"""
        pictures = []
        for call, text, images, failed in results:
            self.messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': text})
            for data, caption in images:
                pictures += [{'type': 'text', 'text': f'{call.name} 返回的图片：{caption}'},
                             {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(data).decode()}}]
        if pictures:
            self.messages.append({'role': 'user', 'content': pictures})

    def turn(self):
        o = self.sdk
        try:
            r = self.client.chat.completions.create(model=self.llm['model'], messages=self.messages, tools=self.tools, extra_body=self.llm['extra_body'] or None)
        except o.AuthenticationError:
            raise ProviderError('API 密钥无效。') from None
        except o.NotFoundError:
            raise ProviderError(f"找不到模型 {self.llm['model']}，请检查 config.json 里的 model 和 base_url。") from None
        except o.RateLimitError:
            raise ProviderError('请求太频繁，或额度已用完。请稍后再试。') from None
        except o.APIStatusError as e:
            raise ProviderError(f'接口返回错误 {e.status_code}：{str(getattr(e, "message", ""))[:400]}。如果提到 image 或 tools，说明这个模型不能看图或不能调用工具。') from None
        except o.APIConnectionError:
            raise ProviderError('连不上接口，请检查网络、代理和 base_url。') from None
        if not r.choices:
            raise ProviderError('接口返回了空结果。')
        choice = r.choices[0]; m = choice.message
        if getattr(m, 'refusal', None):
            raise ProviderError('模型拒绝了这次请求。可以换一张照片或换一个模型再试。')
        sent = m.model_dump(exclude_none=True, exclude={'annotations', 'audio', 'function_call'}); sent.setdefault('content', '')   # 思考内容（reasoning_content）要原样带回
        self.messages.append(sent); calls = []
        for c in m.tool_calls or []:
            if c.type != 'function':
                continue
            try:
                arguments = json.loads(c.function.arguments or '{}')
            except json.JSONDecodeError:
                arguments = None
            calls.append(Call(c.id, c.function.name, arguments if isinstance(arguments, dict) else None))
        u = r.usage; usage = {'input': u.prompt_tokens, 'cached': getattr(u.prompt_tokens_details, 'cached_tokens', 0) or 0 if u.prompt_tokens_details else 0, 'output': u.completion_tokens} if u else {}
        return Turn(m.content or '', calls, usage, 'cut' if choice.finish_reason == 'length' else '')
