"""建议库的挑选和核对。建议的文字和出处都在 knowledge/advice.yaml，LLM 只选编号、写理由。"""
from __future__ import annotations

from . import knowledge, measures

ACTIVE = ('sitting', 'running', 'walking')   # 站立照由检查单给调整和练习，这里不强求


def _scenes(session, skipped=()):
    return [(k, p) for k, p in session.photos.items() if p.scene and not p.conflict and k not in skipped]


def because(session, key, skipped=()):
    """哪些测量结果支持这条建议：[(photo1, 指标, 结论)]。"""
    item = knowledge.table('advice')[key]; out = []
    for photo, p in _scenes(session, skipped):
        if p.scene['posture'] not in item['postures'] or not _fits(item, key, p.about):
            continue
        for name, m in p.measured.items():
            if m.get('fact') and any(w['measure'] in (name, measures.one_side(name)) and w['is'] == m['fact'] for w in item.get('when', [])):
                out.append((photo, name, m['verdict']))
    return out


def _fits(item, key, about):
    """这条建议合不合当时在做的事。"""
    return key not in knowledge.table('activities')[about['activity']].get('skip', []) and (not item.get('activities') or about['activity'] in item['activities'] + ['other'])


def told(session, key, skipped=(), lasting=False):
    """读图内容直接说到了这条建议对应的情况。lasting：只算不是临时摆出来的。"""
    item = knowledge.table('advice')[key]; want = item.get('described', {})
    return any(p.scene['posture'] in item['postures'] and _fits(item, key, p.about) and not (lasting and p.about['moment'] == 'temporary') and any(p.about[k] == v or (k == 'contact' and v in p.about[k]) for k, v in want.items()) for _, p in _scenes(session, skipped))


def unfit(session, key, skipped=()):
    """没有一张照片适合这条建议时为真。"""
    item = knowledge.table('advice')[key]
    return not any(p.scene['posture'] in item['postures'] and _fits(item, key, p.about) for _, p in _scenes(session, skipped))


def ruled_out(session, key, skipped=()):
    """测量或坐标已经否定了这种“看到的情况”时，返回理由。"""
    item = knowledge.table('advice')[key]
    for _, p in _scenes(session, skipped):
        if p.scene['posture'] not in item['postures']:
            continue
        for name, m in p.measured.items():
            if measures.one_side(name) in item.get('unless', []) and m['status'] == 'within_range':
                return f"{m['name']}的结论是“{m['verdict']}”"
        want = item.get('described', {}).get('legs')
        if want and p.about['legs'] not in (want, 'unclear', 'not_visible'):
            return '读图时你说的腿的姿势和这条不一样'
        leg = item.get('leg') and measures.front_leg(p.scene, p.result)
        if leg and not leg[item['leg']]:
            return leg['text']
    return None


def to_check(session, skipped=()):
    """报告里必须逐条回答“照片里有没有”的建议编号。"""
    return [o['advice'] for o in options(session, skipped)['only_if_you_see_it']]


def options(session, skipped=()):
    """给 LLM 的选单：测量支持的排在前面；see 类要在照片里看到才能用。"""
    postures = {p.scene['posture'] for _, p in _scenes(session, skipped)}; out = {'supported_by_measurements': [], 'from_your_reading': [], 'only_if_you_see_it': [], 'general': []}
    for key, item in knowledge.table('advice').items():
        if not postures & set(item['postures']) or unfit(session, key, skipped):
            continue
        why = because(session, key, skipped)
        if why:
            out['supported_by_measurements'].append({'advice': key, 'name': item['name'], 'because': [f"{knowledge.table('measures')[n]['name']}：{v}" for _, n, v in why]})
        elif told(session, key, skipped) and not ruled_out(session, key, skipped):
            out['from_your_reading'].append({'advice': key, 'name': item['name'], 'see': item['see']})
        elif item.get('see') and not ruled_out(session, key, skipped):
            out['only_if_you_see_it'].append({'advice': key, 'name': item['name'], 'see': item['see']})
        elif item.get('general'):
            out['general'].append({'advice': key, 'name': item['name']})
    return out


def check(session, chosen, skipped=()):
    table, problems = knowledge.table('advice'), []; scenes = [p.scene for _, p in _scenes(session, skipped)]; postures = {s['posture'] for s in scenes}
    for i, a in enumerate(chosen):
        item = table[a['advice']]; where = f"advice[{i}]（{a['advice']}）"
        if not postures & set(item['postures']):
            problems.append(f'{where}：这条建议不适合照片里的姿势')
        elif unfit(session, a['advice'], skipped):
            problems.append(f'{where}：这条建议不适合他当时在做的事')
        elif not because(session, a['advice'], skipped) and not item.get('general') and a['based_on'] != 'seen':
            problems.append(f"{where}：测量结果不支持这条建议；只有在照片里看到“{item.get('see', '相应情况')}”时才能用，并把 based_on 写成 seen")
        elif a['based_on'] == 'seen' and not item.get('see'):
            problems.append(f'{where}：这条建议要有测量依据，不能只凭看图')
        elif a['based_on'] == 'seen' and not because(session, a['advice'], skipped) and ruled_out(session, a['advice'], skipped):
            problems.append(f"{where}：和测量不符，{ruled_out(session, a['advice'], skipped)}。请换一条")
    if len({a['advice'] for a in chosen}) < len(chosen):
        problems.append('advice 里有重复的建议')
    if postures & set(ACTIVE) and not chosen:
        problems.append('至少给一条具体的体态建议，从 measure 返回的 advice_options 里选')
    supported = [o['advice'] for o in options(session, skipped)['supported_by_measurements']]
    if supported and chosen and not {a['advice'] for a in chosen} & set(supported):
        problems.append(f"测量发现了值得注意的地方，建议里至少选一条对应的：{', '.join(supported)}")
    read = [o['advice'] for o in options(session, skipped)['from_your_reading'] if told(session, o['advice'], skipped, lasting=True)]; chosen_ids = {a['advice'] for a in chosen}
    if set(read) - chosen_ids and len(chosen_ids) < 4:
        problems.append(f"你读图时说到了对应的情况，建议里请选上：{', '.join(k for k in read if k not in chosen_ids)}")
    return problems
