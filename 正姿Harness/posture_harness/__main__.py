"""命令入口：python -m posture_harness <命令>"""
from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path

from . import __version__, config as settings, consent


def setup(cfg):
    """下载人体检测模型；本机没有 Flash 时一并下载。"""
    import urllib.request
    from .engine import DETECTOR_SHA, DETECTOR_URL, sha256
    target = settings.resolve(cfg['detector']); target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        print('下载人体检测模型（约 78 MB）……'); part = target.with_suffix('.part'); urllib.request.urlretrieve(DETECTOR_URL, part)
        if sha256(part) != DETECTOR_SHA:
            part.unlink(); raise SystemExit('下载的文件校验值不对，已删除。请重试。')
        part.rename(target)
    if not any((settings.resolve(p) / 'model.safetensors').is_file() for p in (cfg['flash_model'], 'models/flash')):
        from huggingface_hub import snapshot_download
        print('下载 Flash 模型（约 348 MB）……'); snapshot_download(cfg['flash_repo'], revision=cfg['flash_revision'], local_dir=settings.resolve('models/flash'))
    print('模型齐全。')


def check(cfg):
    import importlib.metadata as meta
    from .engine import Engine
    import torch
    print('版本', __version__, '| PyTorch', torch.__version__, '| 显卡', '可用' if torch.cuda.is_available() else '不可用，将用 CPU')
    print('组件', {p: meta.version(p) for p in ('mcp', 'anthropic', 'openai')})
    print('用户协议', '已同意' if consent.given() else '未同意，请运行 consent')
    llm = cfg['llm']; print('LLM', llm['provider'], llm['model'], llm['base_url'] or '官方地址')
    e = Engine(cfg); e.flash, e.detector; print('模型载入正常')


def measure(cfg, args):
    """不用 LLM，只看程序的输出；场景由你在命令里指定。"""
    from . import images, measures
    from .engine import Engine, geometry_hint, open_photo, photo_quality, widen_box
    e = Engine(cfg); image = open_photo(args.photo); box = args.box
    if box is None:
        people = e.find_people(image)
        if not people:
            raise SystemExit('没有检测到人，请用 --box 指定。')
        box = people[0]['box']; result = e.predict(image, box); wider = widen_box(result, image.size, box)
        box = wider or box
    result = e.measure(image, box); quality = photo_quality(image, box); hint = geometry_hint(result)
    print('人体框', [round(float(v), 1) for v in box], '| 画质提醒', quality['notes'] or '无'); print('几何线索', json.dumps(hint, ensure_ascii=False))
    scene = {'posture': args.posture, 'view': args.view or (hint['view'] if hint['reliable'] else 'oblique'), 'facing': args.facing or hint['nose_points_to']}
    plan = measures.plan(scene); print('场景', scene['posture'], scene['view'], '|', plan['note'])
    for name in plan['primary'] + (plan['optional'] if args.all else []):
        m = measures.evaluate(name, scene, result, image.size, e.posture)
        print(f"- {m['name']}：{m.get('text', '')} {m.get('direction', '')}【{m.get('reason') or m['verdict']}】")
        if args.why and m['status'] not in ('not_applicable', 'unusable'):
            print('    误差主要来自：' + '、'.join(f"{s['name']} {s['share']:.0%}" for s in measures.error_sources(name, result, e.posture) if (s['share'] or 0) >= .1))
    if args.output:
        ids = [q['id'] for q in result['points'] if q['id'][0] in 'CWG']; Path(args.output).write_bytes(images.jpeg(images.annotate(image, result, ids, skeleton=True))); print('叠加图', args.output)


def run(cfg, args):
    from . import providers
    from .agent import Agent
    from .engine import Engine
    from .session import Session
    consent.require()
    photos = []
    for p in map(Path, args.photos):
        photos += sorted(f for f in p.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp', '.bmp')) if p.is_dir() else [p]
    missing = [str(p) for p in photos if not p.is_file()]
    if missing or not photos:
        raise SystemExit('找不到照片：' + '、'.join(missing or args.photos))
    key = providers.needs_key(cfg) and providers.api_key(cfg['llm']); llm = cfg['llm']; engine = Engine(cfg)
    print(f"原图将发给 {llm['base_url'] or 'Anthropic 官方接口'} 的 {llm['model']}。")
    for group in [[p] for p in photos] if args.separate or not args.same_person else [photos]:
        print('\n=== ' + '、'.join(p.name for p in group))
        session = Session(cfg, engine, group, args.same_person, args.question or ''); agent = Agent(session, providers.create(cfg, key), print)
        print('\n' + agent.analyse()); print(f"报告：{session.folder / 'report.html'}")
        print(f"用量：{agent.turns} 轮，输入 {agent.usage['input']:,} token（其中缓存 {agent.usage['cached']:,}），输出 {agent.usage['output']:,} token")
    while args.chat and sys.stdin.isatty():
        try:
            question = input('\n继续提问（直接回车结束）：').strip()
        except EOFError:
            break
        if not question:
            break
        print(agent.ask(question))


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8', errors='replace')
    warnings.filterwarnings('ignore', message='index_reduce')
    top = argparse.ArgumentParser(prog='posture_harness', description='体态照片分析工具，LLM 由你自己接入。'); top.add_argument('--config', help='设置文件，默认 config.json')
    sub = top.add_subparsers(dest='command', required=True)
    for name, text in (('setup', '下载需要的模型'), ('check', '检查环境'), ('consent', '阅读并同意用户协议'), ('serve', '启动 MCP 服务，供 AI 客户端连接')):
        sub.add_parser(name, help=text)
    p = sub.add_parser('run', help='用自己的 API 密钥分析照片；可以给照片或文件夹'); p.add_argument('photos', nargs='+'); p.add_argument('--same-person', action='store_true', help='确认同一人同次拍摄，允许合并判断')
    p.add_argument('--question', help='想知道什么'); p.add_argument('--chat', action='store_true', help='报告之后继续提问')
    p.add_argument('--separate', action='store_true', help='每张照片单独分析、单独出报告')
    p = sub.add_parser('desktop', help='启动桌面端的本机服务（界面、实时过程、MCP 的 HTTP 接入）'); p.add_argument('--port', type=int, default=8765)
    p = sub.add_parser('measure', help='不用 LLM，只看测量结果'); p.add_argument('photo'); p.add_argument('--posture', default='standing', choices=['standing', 'sitting', 'walking', 'running', 'other'])
    p.add_argument('--view', choices=['front', 'back', 'side', 'oblique']); p.add_argument('--facing', choices=['image_left', 'image_right']); p.add_argument('--box', type=lambda s: [float(v) for v in s.split(',')], help='x,y,宽,高（像素）')
    p.add_argument('--all', action='store_true', help='同时列出可选指标'); p.add_argument('--why', action='store_true', help='列出误差来源'); p.add_argument('--output', help='保存叠加图')
    args = top.parse_args(argv); cfg = settings.load(args.config)
    from .providers import ProviderError
    from .session import ToolError
    try:
        if args.command == 'consent':
            return 0 if consent.ask() else 1
        if args.command == 'serve':
            from .mcp_server import serve
            return serve(cfg)
        if args.command == 'desktop':   # 令牌由启动它的窗口通过环境变量传入；没有时随机生成并打印
            import os
            from .desktop.server import serve as desktop
            return desktop(cfg, args.port, os.environ.get('POSTURE_DESKTOP_TOKEN') or None)
        {'setup': lambda: setup(cfg), 'check': lambda: check(cfg), 'run': lambda: run(cfg, args), 'measure': lambda: measure(cfg, args)}[args.command]()
    except (consent.ConsentRequired, ProviderError, ToolError, RuntimeError) as e:
        raise SystemExit(f'错误：{e}') from None


if __name__ == '__main__':
    sys.exit(main())
