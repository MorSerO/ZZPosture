"""从头到脚的体态检查：把测量结果变成“哪里歪、往哪边、多明显、怎么练”。

说法、调整和练习都来自 knowledge/checkup.yaml 和 exercises.yaml；这里决定每一项的结论和排序。
"""
from __future__ import annotations
import re

import numpy as np

from . import fusion, knowledge, measures

AMOUNT = {3: '明显', 2: '有些', 1: '轻微'}
SURE = {'sure': '很有把握', 'likely': '八成以上把握', 'possible': '约七成把握', 'seen': '看图判断'}
WEIGHT = {'sure': 1.0, 'likely': 0.85, 'possible': 0.7, 'seen': 0.8}
LIMIT = 5   # 一次最多安排几个练习，多了坚持不下来


def _fits(item, scene):
    return scene['view'] in item['views'] and scene['posture'] in item.get('postures', ['standing'])


def to_look(scene):
    """这个场景里要 LLM 看图回答的项目。"""
    return {k: v for k, v in knowledge.table('checkup')['look'].items() if _fits(v, scene)}


def face_turn(result):
    """脸转向哪边：鼻尖到两侧耳前轮廓的距离差，除以脸宽。0 为正对镜头。"""
    p = {q['id']: np.array([q['x'], q['y']]) for q in result['points']}; u = p['F45'] - p['F36']; u = u / (np.linalg.norm(u) or 1.0)
    a, b = float((p['F30'] - p['F0']) @ u), float((p['F16'] - p['F30']) @ u)
    return (a - b) / (a + b) if a + b > 0 else 1.0


def _head_really_off(result, scene, side, least):
    """head_offset 沿肩线量，肩膀一高一低时会把高低肩算成头偏；这里改沿水平方向再量一次，同一边而且够大才算。"""
    p = {q['id']: np.array([q['x'], q['y']]) for q in result['points']}; mid = lambda a, b: (p[a] + p[b]) / 2; trunk = float(np.linalg.norm(mid('C5', 'C6') - mid('C11', 'C12'))) or 1.0
    v = float((mid('C1', 'C2') - mid('C5', 'C6'))[0]) / trunk * 100
    return abs(v) >= least and measures._screen_side(v > 0, scene) == f'本人{side}侧'


def _row(name, scene):
    """同类照片里别人的数值；背面照的人少，左右对称类借用正面的。"""
    table = knowledge.numbers('reference')['scenes']; one = measures.one_side(name)
    return table.get(measures.scene_key(scene), {}).get(one) or (table.get(f"{scene['posture']}.front", {}).get(one) if scene['view'] == 'back' else None) or (table.get('standing.front', {}).get(one) if scene['view'] in ('front', 'back') else None)


def classify(item, m, scene):
    """一项测量说明什么。各档的界线用带人工标注的站立照检验过，见 evaluation/分级检验.md。

    off：偏差大于 95%（很有把握）或 80%（八成以上）范围；possible：只大于 50% 范围（约七成），只说可能，不分程度。
    ok：整个 95% 范围都在分界以内，可以说端正；fine：80% 范围到不了“有些”，只能说没看出明显偏差；其余 uncertain。
    """
    unknown = {'state': 'uncertain', 'says': '证据不足，暂时无法分辨'}
    if m.get('status') == 'unusable':
        return {'state': 'lost', 'says': m['reason']}
    r95, r80, r50 = m.get('range95'), m.get('range80'), m.get('range50')
    if r95 is None or r80 is None or not np.isfinite(r95) or not 0 <= r80 <= r95:
        return unknown
    r50 = r80 if r50 is None else r50
    if item['mode'] == 'zero':
        value = gap = abs(m['value'])
        least, some = item['grades'][:2]
        ok, fine = value + r95 < least, value + r80 < some
        words = m['raw_direction']
        way = None if value < least else 'inward' if '内侧' in words else 'outward' if '外侧' in words else 'side'
        amount = sum(value >= limit for limit in item['grades'])
    else:
        row = _row(m['measure'], scene)
        value = m.get('signed')
        if not row or value is None or not np.isfinite(value):
            return unknown
        # 和同类站立照比：最靠外的两成算偏，最靠外的一成算明显；把握看离中间值多远
        q = row['quantiles']
        lo, hi = np.interp([20, 80], [5, 10, 25, 50, 75, 90, 95], q)
        low, high = q[1], q[5]
        if item['min']:
            lo, hi, low, high = min(lo, -item['min']), max(hi, item['min']), min(low, -item['min']), max(high, item['min'])
        ok, fine = lo < value - r95 and value + r95 < hi, low < value - r80 and value + r80 < high
        way = 'forward' if value >= hi else 'backward' if value <= lo else None
        gap = abs(value - q[3])
        amount = 3 if value >= q[5] or value <= q[1] else 2
    if way in item['outcomes'] and gap > r50:
        if gap > r80:
            sure = 'sure' if gap > r95 else 'likely'
            # 八成把握时说“明显”，对照人工标注只有四成真的到明显，所以最多说“有些”
            return {'state': 'off', 'way': way, 'amount': amount if sure == 'sure' else min(amount, 2), 'sure': sure}
        return {'state': 'possible', 'way': way, 'amount': 1, 'sure': 'possible'}
    if ok:
        return {'state': 'ok', 'says': item['ok']}
    return {'state': 'fine', 'says': '没看出明显偏差'} if fine else unknown


def _words(text, side):
    other = {'左': '右', '右': '左'}.get(side, '')
    return (text or '').replace('<side>', side).replace('<other>', other)


def run(photo, size, posture):
    """检查一张照片，结果存进 photo.checkup，用到的指标也记进 photo.measured。"""
    scene, result = photo.scene, photo.result; near = measures.near_side(scene); plan = measures.plan(scene); allowed = plan['primary'] + plan['optional']; turned = abs(face_turn(result)) > 0.2; out = []
    for key, item in knowledge.table('checkup')['items'].items():
        name = item['measure'].replace('_near', f'_{near}')
        if key in ('knee_left','knee_right') and scene.get('mirrored'):
            # Keep the anatomical label, read its counterpart on the reflected image.
            name = 'knee_offset_right' if key == 'knee_left' else 'knee_offset_left'
        if not _fits(item, scene) or name not in allowed:
            continue
        m = measures.evaluate(name, scene, result, size, posture); photo.measured[name] = m; entry = {'item': key, 'part': item['part'], 'name': item['name'], 'measure': name}
        if m['status'] == 'unusable':
            out.append({**entry, 'state': 'lost', 'says': m['reason']}); continue
        if m.get('tilted_camera'):
            out.append({**entry, 'state': 'lost', 'says': '手机拍歪了，这一项说不准'}); continue
        if item.get('face') and turned:
            out.append({**entry, 'state': 'lost', 'says': '脸转向一侧，这一项不算'}); continue
        if m.get('askew'):
            out.append({**entry, 'state': 'lost', 'says': '身体朝镜头转了一些，头的前后位置说不准'}); continue
        decision = classify(item, m, scene)
        if decision['state'] in ('ok', 'fine', 'uncertain'):
            out.append({**entry, **decision})
            continue
        way, amount, sure = decision['way'], decision['amount'], decision['sure']
        side = re.search('本人([左右])', m['raw_direction'])
        side = side[1] if side else ''
        if key == 'head_shift' and not _head_really_off(result, scene, side, item['grades'][0]):
            out.append({**entry, 'state': 'uncertain', 'says': '水平与肩线参照不一致，暂不判断头部偏移'})
            continue
        if (way == 'side' and not side) or (scene.get('mirrored') is None and way in ('side', 'inward', 'outward')):
            out.append({**entry, 'state': 'uncertain', 'says': '请确认照片是否镜像，暂不判断左右'})
            continue
        o = item['outcomes'][way]
        if decision['state'] == 'possible':   # 只作参考：可以选练两侧都练的动作，不指定重点练哪一侧
            out.append({**entry, **decision, 'side': side, 'says': '可能' + _words(o['says'], side), 'train': o['train'], 'rank': WEIGHT[sure]})
            continue
        out.append({**entry, 'state': 'off', 'way': way, 'side': side, 'says': _words(o['says'], side), 'amount': amount, 'sure': sure, 'value': f"约 {m['value']:.1f}°" if m['unit'] == '°' else '',
                    'fix': _words(o['fix'], side), 'often': o['often'], 'train': o['train'], 'focus': _words(o.get('focus'), side), 'rank': amount * WEIGHT[sure]})
    for c in out:   # 说的是同一件事时只留更明显的一项
        twin = knowledge.table('checkup')['items'][c['item']].get('same_as'); other = next((x for x in out if x['item'] == twin and x['state'] in ('off', 'possible')), None)
        if c['state'] in ('off', 'possible') and other and (other['way'], other['side']) == (c['way'], c['side']):
            min(c, other, key=lambda x: (x['state'] == 'off', x['rank']))['state'] = 'merged'
    photo.checkup = out
    return out


def same_way(photo):
    """眼、肩、胯往同一边斜、而且斜得差不多，更像手机没拿平。"""
    lines = [(c['side'], photo.measured[c['measure']]['value']) for c in photo.checkup or [] if c['state'] == 'off' and c['item'] in ('head_tilt', 'shoulders', 'hips')]
    return len(lines) == 3 and len({s for s, _ in lines}) == 1 and max(v for _, v in lines) - min(v for _, v in lines) < 1.5


def seen(session, report, skipped=()):
    """LLM 看图回答“有”的项目，按检查单的格式。"""
    out = []
    for a in report.get('look', []):
        item = knowledge.table('checkup')['look'].get(a['item'])
        if item and a['answer'] == 'yes' and a['photo'] in session.photos and a['photo'] not in skipped:
            out.append({'photo': a['photo'], 'item': a['item'], 'part': item['part'], 'name': item['says'], 'measure': None, 'state': 'off', 'says': item['says'], 'amount': 2, 'sure': 'seen', 'value': '', 'fix': item['fix'],
                        'often': item['often'], 'train': item['train'], 'focus': '', 'rank': 2 * WEIGHT['seen'], 'where': a.get('where', '')})
    return out


def found(session, skipped=()):
    """所有照片里的检查结果，带上照片编号。"""
    rows = [{'photo': k, **c} for k, p in session.photos.items()
            if k not in skipped and p.scene and not p.conflict for c in p.checkup or []]
    return fusion.combine(session, rows)


def off(session, report=None, skipped=()):
    """有偏差的项目，从最该管的排起。"""
    if len(set(session.photos) - set(skipped)) > 1 and not session.same_person:
        return []
    rows = [c for c in found(session, skipped) if c['state'] == 'off'] + (seen(session, report, skipped) if report else [])
    return sorted(rows, key=lambda c: -c['rank'])


def maybe(session, skipped=()):
    """约七成把握的项目，只作参考。"""
    if len(set(session.photos) - set(skipped)) > 1 and not session.same_person:
        return []
    return [c for c in found(session, skipped) if c['state'] == 'possible']


def checked(session, skipped=()):
    return [k for k, p in session.photos.items() if k not in skipped and p.checkup]


def main(session, skipped=()):
    """报告必须说到的：有些或明显、而且至少八九成把握的。"""
    return [c for c in off(session, None, skipped) if c['amount'] >= 2 and c['sure'] in ('sure', 'likely')]


def choices(session, report=None, skipped=()):
    """可以安排的练习：{练习: 针对哪些偏差}；没有偏差的用基础练习。"""
    out = {}
    for c in off(session, report, skipped) + maybe(session, skipped):
        for e in c['train']:
            out.setdefault(e, []).append(c['says'])
    for e in knowledge.table('checkup')['base']:
        out.setdefault(e, [])
    return out


def suggest(session, report=None, skipped=()):
    """默认安排：先照顾最明显的偏差，每项轮流取；不到四个时先用可能有的项目补，再用基础练习补。"""
    rows = [c['train'] for c in off(session, report, skipped)]; out = []
    for depth in range(4):
        for train in rows:
            if depth < len(train) and train[depth] not in out and len(out) < LIMIT:
                out.append(train[depth])
    for e in [e for c in maybe(session, skipped) for e in c['train'][:1]] + knowledge.table('checkup')['base']:
        if len(out) < 4 and e not in out:
            out.append(e)
    return out


def headline(session, report=None, skipped=()):
    """一句话总评，由程序写，免得说重或说轻。"""
    rows = off(session, report, skipped); body = [c for c in rows if c['part'] != '五官']; face = [c for c in rows if c['part'] == '五官']; big = [c for c in body if c['amount'] >= 2]; small = [c for c in body if c['amount'] == 1]; names = lambda cs: '；'.join(dict.fromkeys(c['says'] for c in cs)); total = len([c for c in found(session, skipped) if c['state'] != 'lost']); short = lambda cs: names(cs[:4]) + ('等' if len(cs) > 4 else '')
    parts = [f'从头到脚查了 {total} 项。']
    unsure = len([c for c in found(session, skipped) if c['state'] in ('uncertain', 'conflict', 'separate')]); likely = maybe(session, skipped)
    if big:
        parts.append(f'最该管的：{short(big)}。')
    elif unsure:
        parts.append(f'能分清的项目里没看出明显的歪斜，另有 {unsure} 项分不清。')
    else:
        parts.append('没有比较明显的歪斜。')
    if small:
        parts.append(f'轻微的：{short(small)}。')
    if likely:
        parts.append(f"可能有的（约七成把握）：{'；'.join(dict.fromkeys(c['says'].removeprefix('可能') for c in likely))}。")
    if face:
        parts.append(f'五官：{names(face)}。')
    return ''.join(parts)


def brief(c):
    """给 LLM 看的一项。"""
    if c['state'] == 'possible':
        return {'item': c['name'], 'state': 'possible', 'measure': c['measure'], 'result': c['says'], 'sureness': SURE['possible'], 'train': c['train'], 'support': c.get('support')}
    if c['state'] != 'off':
        return {'item': c['name'], 'state': c['state'], 'result': c['says'],
                'unknown': c['state'] not in ('ok', 'fine'), 'support': c.get('support')}
    return {'item': c['name'], 'measure': c['measure'], 'result': c['says'], 'how_much': AMOUNT[c['amount']], 'sureness': SURE[c['sure']], 'often': c['often'], 'train': c['train']}


def check(session, report, skipped=()):
    """检查看图回答和练习安排。"""
    problems = []; table = knowledge.table('checkup')['look']; photos = checked(session, skipped); told = {(a['photo'], a['item']): a for a in report.get('look', [])}
    if len(set(session.photos) - set(skipped)) > 1 and not session.same_person:
        problems.append('多张照片未确认同人同次，请分开分析')
    for k in photos:
        need = to_look(session.photos[k].scene); gone = [i for i in need if (k, i) not in told]
        if gone:
            problems.append(f"look 还没有回答 {k} 的：" + '；'.join(f"{i}（{need[i]['ask']}）" for i in gone))
        legs = (session.photos[k].about or {}).get('legs')
        if told.get((k, 'one_leg'), {}).get('answer') == 'yes' and legs not in ('weight_on_one_leg', 'unclear', 'not_visible'):
            problems.append(f'look：你读图时没有说 {k} 重心压在一条腿上，这里却说有，请看清后统一')
    for a in report.get('look', []):
        if a['item'] not in table:
            problems.append(f"look：没有 {a['item']} 这一项")
        elif a['answer'] == 'yes' and len(a.get('where', '').strip()) < 4:
            problems.append(f"look（{a['item']}）：回答有的时候，要在 where 里写清在照片哪里看到的")
    if {a['answer'] for k in photos for a in [told.get((k, 'toes_in'), {'answer': ''}), told.get((k, 'toes_out'), {'answer': ''})]} == {'yes'}:
        problems.append('look：脚尖不能又朝里又朝外')
    if not photos:
        return problems
    allowed = choices(session, report, skipped); chosen = [t['exercise'] for t in report.get('training', [])]
    if not 3 <= len(chosen) <= LIMIT:
        problems.append(f"training 要安排 3 到 {LIMIT} 个练习；可选：{', '.join(allowed)}")
    if len(set(chosen)) < len(chosen):
        problems.append('training 里有重复的练习')
    for e in chosen:
        if e not in allowed:
            problems.append(f"training：{e} 和这次的检查结果对不上；可选：{', '.join(allowed)}")
    for c in main(session, skipped):
        if c['train'] and not set(c['train']) & set(chosen):
            problems.append(f"training 里还没有针对“{c['says']}”的练习；可选：{', '.join(c['train'])}")
    return problems
