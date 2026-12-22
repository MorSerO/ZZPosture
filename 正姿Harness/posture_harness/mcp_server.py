"""MCP 接口（stdio）。用户用自己的客户端（Claude Code、Claude 桌面版、Cursor 等）连接，LLM 由客户端提供。"""
from __future__ import annotations
import asyncio
import base64
import json

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from . import __version__, consent, knowledge, tools
from .config import resolve
from .engine import Engine
from .session import Session, ToolError

SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
EXTRA = [
    {'name': 'list_photos', 'description': '列出照片文件夹里可以分析的照片。', 'schema': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
    {'name': 'start_analysis', 'description': '开始一次新的分析，返回工作说明和照片编号。之后的工具都针对这次分析。先调用它。',
     'schema': {'type': 'object', 'additionalProperties': False, 'required': ['files'], 'properties': {
         'files': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 8, 'description': 'list_photos 返回的文件名'},
         'same_person': {'type': 'boolean', 'description': '用户是否明确确认同一人同次拍摄'},
         'question': {'type': 'string', 'description': '用户想知道什么，用原话'}}}},
]


class PostureServer:
    def __init__(self, config, engine=None):
        self.config = config; self.folder = resolve(config['photos']); self.engine = engine or Engine(config); self.session = None

    def photos(self):
        return sorted(p.relative_to(self.folder).as_posix() for p in self.folder.rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES) if self.folder.is_dir() else []

    def run(self, name, arguments):
        """返回 (数据, 图片, 是否失败)。"""
        try:
            consent.require()
            if name == 'list_photos':
                return {'folder': str(self.folder), 'files': self.photos()}, [], False
            if name == 'start_analysis':
                files = arguments.get('files') or []; missing = [f for f in files if f not in self.photos()]   # 只接受列表里的文件，不能读文件夹以外的内容
                if missing:
                    raise ToolError(f"照片文件夹里没有：{', '.join(map(str, missing))}")
                if len(files) > 1 and arguments.get('same_person') is not True:
                    raise ToolError('多张照片请确认同一人同次拍摄，否则逐张调用 start_analysis')
                self.session = Session(self.config, self.engine, [self.folder / f for f in files], arguments.get('same_person', False), str(arguments.get('question', '')))
                return {'instructions': knowledge.text('system_prompt.md'), 'photos': {k: p.path.name for k, p in self.session.photos.items()},
                        'same_person': self.session.same_person, 'question': self.session.question}, [], False
            if self.session is None:
                raise ToolError('请先调用 start_analysis')
            result, failed = tools.call(self.session, name, arguments)
            return result.data, result.images, failed
        except (ToolError, consent.ConsentRequired) as e:
            return {'error': str(e)}, [], True


def build(config, engine=None):
    """engine：桌面端传入已载入的模型，和桌面端共用；不传时自己载入。"""
    state = PostureServer(config, engine); lock = asyncio.Lock()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(name=s['name'], description=s['description'], input_schema=s['schema']) for s in EXTRA + tools.SPECS])

    async def call_tool(ctx, params):
        async with lock:   # 一次只跑一个，模型和会话状态不并发使用
            data, pictures, failed = await asyncio.to_thread(state.run, params.name, params.arguments or {})
        content = [types.TextContent(text=json.dumps(data, ensure_ascii=False))]
        for picture, caption in pictures:
            content += [types.TextContent(text=caption), types.ImageContent(data=base64.b64encode(picture).decode(), mime_type='image/jpeg')]
        return types.CallToolResult(content=content, is_error=failed)
    return Server('zzposture', version=__version__, instructions='分析体态照片。先调用 list_photos 和 start_analysis，并遵守 start_analysis 返回的工作说明。',
                  on_list_tools=list_tools, on_call_tool=call_tool)


def serve(config):
    async def main():
        server = build(config)
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    asyncio.run(main())
