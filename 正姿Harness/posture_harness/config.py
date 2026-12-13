"""设置。只保存路径、模型名和环境变量名，不保存任何密钥。"""
from __future__ import annotations
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = {
    'flash_model': '../Flash训练/huggingface',          # 本地文件夹；没有时用 setup 从 flash_repo 下载
    'flash_repo': 'MorSerO/ZZPosture-Flash',
    'flash_revision': '65968aaf6a25b547b95fe2a4d8caf56502240ddf',
    'detector': 'models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth',
    'device': None,                                       # null：有显卡就用显卡
    'photos': 'photos',                                   # MCP 模式只能读取这个文件夹里的照片
    'runs': 'runs',
    'llm': {
        'provider': 'anthropic',                          # anthropic 或 openai_compatible
        'model': 'claude-opus-5-5',
        'base_url': None,
        'api_key_env': 'POSTURE_API_KEY',                 # 环境变量的名字，不是密钥本身
        'effort': 'medium',                               # 只用于 anthropic；旧模型不支持时设为 null
        'max_tokens': 16000,                              # 只用于 anthropic
        'extra_body': {},                                 # 只用于 openai_compatible 的额外请求字段
    },
    'limits': {'turns': 40, 'report_attempts': 5, 'image_long_side': 1568, 'region_long_side': 768},
}


def load(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    path = Path(path) if path else ROOT / 'config.json'
    if path.is_file():
        user = json.loads(path.read_text(encoding='utf-8-sig'))
        for key, value in user.items():
            if key not in cfg:
                raise SystemExit(f'设置里有不认识的项：{key}')
            if isinstance(cfg[key], dict):
                unknown = set(value) - set(cfg[key])
                if unknown:
                    raise SystemExit(f'设置 {key} 里有不认识的项：{", ".join(sorted(unknown))}')
                cfg[key].update(value)
            else:
                cfg[key] = value
    name = cfg['llm']['api_key_env']
    if name and not str(name).replace('_', '').isalnum() or name and len(name) > 60:
        raise SystemExit('api_key_env 应该填环境变量的名字，不要把密钥写进设置文件。')
    return cfg


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else (ROOT / path).resolve()
