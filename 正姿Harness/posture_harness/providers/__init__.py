"""把不同家的接口变成同一种样子。历史只追加，不改写。"""
from __future__ import annotations
import getpass
import os
import sys
from dataclasses import dataclass, field


class ProviderError(RuntimeError):
    """给用户看的接口错误，不含密钥。"""


@dataclass
class Call:
    id: str
    name: str
    arguments: object   # 解析好的 dict；解析失败时为 None


@dataclass
class Turn:
    text: str
    calls: list
    usage: dict = field(default_factory=dict)
    note: str = ''      # 'cut'：输出被长度上限截断


def api_key(llm):
    name = llm['api_key_env']; key = os.environ.get(name, '').strip()
    if not key and sys.stdin.isatty():
        key = getpass.getpass(f'请输入 API 密钥（不会显示，也不会保存；以后可以先设好环境变量 {name}）：').strip()
    if not key:
        raise ProviderError(f'没有找到 API 密钥。请先设置环境变量 {name}，或在终端里直接运行并按提示输入。')
    return key


def needs_key(config):
    """本机运行的模型不需要密钥。"""
    url = config['llm']['base_url'] or ''
    return not (config['llm']['provider'] == 'openai_compatible' and any(h in url for h in ('//localhost', '//127.0.0.1', '//[::1]')))


def create(config, key=None):
    llm = config['llm']
    if llm['provider'] == 'anthropic':
        from .anthropic import AnthropicProvider
        return AnthropicProvider(llm, key or api_key(llm))
    if llm['provider'] == 'openai_compatible':
        from .openai_compatible import OpenAICompatibleProvider
        if not llm['base_url']:
            raise ProviderError('openai_compatible 需要在 config.json 里填 base_url。')
        return OpenAICompatibleProvider(llm, key or (api_key(llm) if needs_key(config) else os.environ.get(llm['api_key_env'], '') or 'local'))
    raise ProviderError("provider 只能是 anthropic 或 openai_compatible")
