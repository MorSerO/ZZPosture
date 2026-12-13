"""读取 knowledge/ 下的资料。LLM 只能通过这里查到内容，不会读到别的文件。"""
from __future__ import annotations
import functools
import json
import yaml

from .config import ROOT

FOLDER = ROOT / 'knowledge'
BASIS = {'measured': '本项目实测', 'geometry': '由几何关系推出', 'experience': '经验，未在本项目验证'}


@functools.lru_cache(None)
def table(name):
    return yaml.safe_load((FOLDER / f'{name}.yaml').read_text(encoding='utf-8'))


@functools.lru_cache(None)
def numbers(name):
    """evidence：各视角的误差；levels：80% 和 50% 范围；reference：同类照片里别人的数值。"""
    path = FOLDER / f'{name}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'measures': {}, 'scenes': {}}


def evidence():
    return numbers('evidence')


def text(name):
    return (FOLDER / name).read_text(encoding='utf-8')


def part_of(point_id):
    return next(({'part': k, **v} for k, v in table('points')['parts'].items() if point_id in v['ids']), None)


def point_name(point_id):
    """本人的左右，例如 C11 → 左髋。"""
    part = part_of(point_id); i = part['ids'].index(point_id)
    if point_id[0] in 'CW' and len(part['ids']) == 2:
        return ('左', '右')[i] + part['name']
    return part['name'] if len(part['ids']) == 1 else f"{part['name']} {point_id}"


def cause(key):
    c = table('causes')[key]
    return {'cause': key, **c, 'basis': BASIS[c['basis']]}


def lookup(topic):
    """topic：指标、场景（standing.front）、原因、身体部位或点的编号；也支持中文名。"""
    topic = str(topic).strip(); measures, scenes, causes, parts = table('measures'), table('scenes'), table('causes'), table('points')['parts']
    if topic in measures:
        return {'measure': topic, **measures[topic], 'test_set': evidence()['measures'].get(topic)}
    if topic in scenes['postures'] or topic in scenes['views']:
        return {'topic': topic, **(scenes['postures'].get(topic) or scenes['views'][topic]), 'scenes': [k for k in scenes['scenes'] if topic in k.split('.')]}
    if topic in scenes['scenes']:
        return {'scene': topic, **scenes['scenes'][topic], 'retake': scenes['retake']}
    if topic in causes:
        return cause(topic)
    if topic in table('activities'):
        return {'activity': topic, **table('activities')[topic]}
    if topic in table('advice'):
        return {'advice': topic, **table('advice')[topic]}
    if topic in parts:
        return {'part': topic, **parts[topic]}
    if part_of(topic):
        return {'point': topic, 'point_name': point_name(topic), **part_of(topic)}
    found = {'measures': [k for k, v in measures.items() if topic and topic in v['name'] + v['what']],
             'causes': [k for k, v in causes.items() if topic and topic in v['name'] + v['look']],
             'parts': [k for k, v in parts.items() if topic and topic in v['name'] + v['where']]}
    if any(found.values()):
        return {'matches': found}
    return {'error': f'没有“{topic}”这个条目', 'available': {'measures': list(measures), 'scenes': list(scenes['scenes']), 'causes': list(causes), 'parts': list(parts)}}
