"""报告：检查 LLM 写的文字，把数字填进去，输出 Markdown 和网页。

顺序是：总体 → 从头到脚 → 这样练 → 平时这样做 → 复查 → 量不了什么 → 全部测量。体态和练习在前，照片的问题在后。
"""
from __future__ import annotations
import base64
import html
import re

from . import advice, checkup, fusion, knowledge, measures

PLACEHOLDER = re.compile(r'\{(photo\d+)\.([a-z_]+)\}')
NUMBER = re.compile(r'(?:[0-9０-９]+(?:[.．][0-9０-９]+)?|[一二三四五六七八九十]+(?:点[一二三四五六七八九十零]+)?)\s*(?:°|度(?!过|假)|%|％|厘米|公分|毫米|cm\b|mm\b|像素|px\b|倍)|百分之')
DIAGNOSIS = re.compile(r'侧弯|脊柱弯曲|颈椎病|颈椎反弓|富贵包|骨盆前倾|骨盆后倾|骨盆侧倾|骨盆旋转|长短腿|高低肩症|[XO]\s*型腿|扁平足|椎间盘|关节炎|肌无力|神经压迫|面瘫|鼻中隔|scoliosis|kyphosis|lordosis|pelvic tilt|herniat', re.I)
NEGATION = re.compile(r'不能|无法|不是|不代表|不等于|不说明|并非|不足以|cannot|not ')
NO = re.compile(r'不|没|未|无|难以')
USABLE = ('clear_difference', 'likely_difference', 'outside_range', 'possible_difference', 'within_range', 'not_distinguishable', 'descriptive')
LEAN = {'向前': re.compile(r'前倾|前趴|往前|向前|前探|前伸|靠前'), '向后': re.compile(r'后倾|后靠|往后|向后|后仰|靠后')}
SUBJECT = {'trunk_axis': re.compile(r'躯干|上身|身体'), 'ear_shoulder': re.compile(r'头|耳')}
TILTED = re.compile(r'(手机|相机|镜头|照片)[^，。；]{0,6}歪')
MOTION = re.compile(r'摆臂幅度|摆动(幅度|不明显|很小|偏小|太小|不大)|步频(偏|太|比较|有点|过)?[快慢高低]')
ABOUT_PHOTO = re.compile(r'重拍|补拍|误差|拍摄|没拍|画质|清晰度|量不了|测不准|分辨不出')
DISCLAIMER = ('这是体态和健身的参考，不是医疗诊断，也不能判断有没有脊柱侧弯等疾病。结果来自一张照片：“八成以上把握”“约七成把握”说的是偏向哪一边说对的可能，来自测试用的生活照；手机拍歪、站得随意、转头都会影响结果。'
              '每个人都有一点不对称，“轻微、有些、明显”按肉眼能不能看出来分（侧面按和公开照片里的其他人比），不是健康标准。练习的做法和组数来自公开的健康资料，哪种偏差练哪个动作是健身里的常见思路，没有经过医生或康复师针对你个人的审核；'
              '有伤病、怀孕或做动作时疼，请先问医生。')


def schema():
    ref = {'type': 'string', 'description': '写成 photo1.shoulder_line'}; causes = list(knowledge.table('causes')); short = lambda n, text: {'type': 'string', 'maxLength': n, 'description': text}
    group = lambda required, **properties: {'type': 'object', 'additionalProperties': False, 'required': required, 'properties': properties}
    return group(['look', 'summary', 'findings', 'training'],
        look={'type': 'array', 'description': '先做这一步：对着照片逐条回答 check_posture 返回的 look_at_the_photo。没有这个列表就给空数组', 'items': group(['photo', 'item', 'answer'], photo={'type': 'string'}, item={'type': 'string'},
              answer={'type': 'string', 'enum': ['yes', 'no', 'unclear']}, where=short(40, '回答 yes 时必填：在照片哪里看到的'))},
        training={'type': 'array', 'maxItems': 5, 'description': '练习安排，3 到 5 个，最该练的放前面。只能从 check_posture 返回的 exercises 里选；做法、组数由程序写。没有用 check_posture 时给空数组',
                  'items': group(['exercise', 'why'], exercise={'type': 'string', 'enum': list(knowledge.table('exercises'))}, why=short(60, '针对这个人的哪个问题'))},
        seen_check={'type': 'array', 'description': 'advice_options 里有 only_if_you_see_it 时才需要：把 advice_options.only_if_you_see_it 的每一条都对着照片看一遍，回答有没有（from_your_reading 里的不用再答）。只用来核对，不写进报告',
                    'items': group(['advice', 'seen'], advice={'type': 'string'}, seen={'type': 'string', 'enum': ['yes', 'no', 'unclear']})},
        summary=short(160, '两三句话，直接说：站得直不直，最该改的一两处是什么，从哪个练习开始。只说体态，不说照片质量、误差和重拍'),
        findings={'type': 'array', 'maxItems': 6, 'description': '先写 must_mention 的指标，再写用户关心的。端正的项目不用写，程序会自动列出', 'items': group(['measure', 'text'],
            measure=ref, text=short(90, '用普通人能懂的话补充：这样站会怎样，和照片里的什么有关。不重复数字，也不重复程序已经写好的结论和调整方法'))},
        observations={'type': 'array', 'maxItems': 3, 'description': '你从照片里直接看到、但没有指标的体态情况，例如跷腿、弯腰看手机、重心压在一条腿上、靠墙站。没有就给空数组',
                      'items': group(['photo', 'text'], photo={'type': 'string'}, text=short(70, '看到了什么，在身体哪个部位'))},
        advice={'type': 'array', 'minItems': 0, 'maxItems': 4, 'description': '坐、走、跑时的日常做法，从 measure 返回的 advice_options 里选；站立照一般不用写。做法和出处由程序写', 'items': group(['advice', 'based_on', 'why'],
            advice={'type': 'string', 'enum': list(knowledge.table('advice'))}, based_on={'type': 'string', 'enum': ['measurement', 'seen', 'general'], 'description': 'measurement=测量结果支持；seen=照片里看到；general=通用建议'},
            why=short(80, '结合这张照片说明原因'))},
        uncertain={'type': 'array', 'maxItems': 2, 'description': '只写会影响主要结论的问题，例如关键部位被挡住。没有就给空数组', 'items': group(['measure', 'causes', 'text'],
            measure=ref, text=short(70, '对结论有什么影响'), causes={'type': 'array', 'maxItems': 1, 'items': group(['cause', 'certainty', 'evidence'],
                cause={'type': 'string', 'enum': causes}, certainty={'type': 'string', 'enum': ['seen', 'possible'], 'description': 'seen=照片里直接看到；possible=推测'},
                evidence=short(70, '照片里看到了什么、在哪里。只写放大图里确实看得到的，拿不准的细节不写'))})},
        retake={'type': 'array', 'maxItems': 2, 'items': {'type': 'string', 'enum': list(knowledge.table('scenes')['retake']) + causes}, 'description': '可选。只有重拍能解决主要问题时才写；文字由程序给出'},
        skipped={'type': 'array', 'description': '无法分析的照片', 'items': group(['photo', 'reason'], photo={'type': 'string'}, reason={'type': 'string'})})


def lookup_measure(session, ref):
    """'photo1.shoulder_line' → 已测得的结论；没有就返回 None。"""
    key, _, name = str(ref).partition('.'); photo = session.photos.get(key)
    return photo.measured.get(name) if photo else None


# Limit text checks to the disputed item; an unrelated clear finding can still be explained.
CLAIM_PATTERNS = {
    'shoulders': r'高低肩|[左右双两]肩.{0,5}(高|低|平|齐)|肩膀?.{0,5}(一样高|不平|偏高|偏低)',
    'hips': r'[左右双两]胯.{0,5}(高|低|平|齐)|[髋胯].{0,4}(一样高|不平|偏高|偏低)',
    'head_tilt': r'头.{0,5}(左右歪|左歪|右歪|歪向|是正的)|歪头',
    'trunk_lean': r'(上身|躯干).{0,6}(左斜|右斜|左倾|右倾|竖直)',
    'head_forward': r'头.{0,5}(前伸|前探|后仰)',
}


CROOKED = re.compile(r'高低肩|偏高|偏低|高一|低一|肩高|肩低|胯高|胯低|不平|不一样高|歪|斜|倾|前伸|前探|后仰')


def _unsupported_claims(rows, text, where):
    problems = []
    for row in rows:
        if row['state'] not in ('conflict', 'uncertain', 'lost', 'possible', 'fine'):
            continue
        pattern = CLAIM_PATTERNS.get(row['item'])
        for clause in re.split(r'[，,。；;！!？?\n]', text):
            if re.search('无法|说不准|不确定|待复核|冲突|分辨不出|不判断', clause):
                continue
            if row['state']=='possible' and re.search('可能|疑似', clause):
                continue
            claim = pattern and re.search(pattern, clause)
            if row['state'] == 'fine' and claim and (NO.search(re.sub('不平|不一样高', '歪', clause)) or not CROOKED.search(clause)):   # 说端正或没看出偏差都可以，不能说歪
                continue
            side_tip = row['state']=='conflict' and re.search(r'(多拉|加强|重点练|多练).{0,6}[左右]', clause)
            if claim or side_tip:
                problems.append(f"{where}：{row['name']}缺少一致证据，不能写成明确结论或单侧练习")
                break
    return problems


def check_text(session, text, where, evidence=False):
    problems = []
    for key, name in PLACEHOLDER.findall(text):
        m = lookup_measure(session, f'{key}.{name}')
        if m is None:
            problems.append(f'{where}：{{{key}.{name}}} 没有测过')
        elif m['status'] not in USABLE:
            problems.append(f"{where}：{{{key}.{name}}} 的状态是“{m['status_text']}”，不能引用数值")
    issues = checkup.found(session)
    unavailable = fusion.blocked_refs(session, issues)
    if any(f'{key}.{name}' in unavailable for key, name in PLACEHOLDER.findall(text)):
        problems.append(f'{where}：该指标待复核，不能引用为确定依据')
    if not evidence or where.startswith(('training', 'advice', 'observations')):
        problems.extend(_unsupported_claims(issues, text, where))
    plain = PLACEHOLDER.sub('', text); photos = [p for p in session.photos.values() if p.scene]
    if re.search(r'\{[^}]*\}', plain):
        problems.append(f'{where}：有写错的占位符，格式是 {{photo1.shoulder_line}}')
    given = ''.join(m['verdict'] for p in photos for m in p.measured.values() if m.get('verdict')).replace(' ', '')
    for hit in [h for h in NUMBER.findall(plain) if h.replace(' ', '') not in given][:3]:   # 程序自己给出的建议范围可以照抄
        problems.append(f'{where}：不要自己写数值（“{hit}”），请改用占位符')
    for clause in re.split(r'[，,。；;！!？?\n]', plain):
        if TILTED.search(clause) and not re.search(r'可能|是否|如果|没|不|无法', clause) and photos and all(p.scene['camera'] != 'tilted' for p in photos):
            problems.append(f'{where}：你在 set_scene 里没有说手机拍歪，这里不能说拍歪了')
        for measure, subject in SUBJECT.items():
            if evidence or not subject.search(clause) or NO.search(clause) or re.search(r'程度|前后', clause):   # evidence 是看图描述，不是测量结论
                continue
            known = [m for p in photos if p.scene['view'] == 'side' for n, m in p.measured.items() if n.startswith(measure) and m['status'] in USABLE]
            for word, pattern in LEAN.items():
                if known and pattern.search(clause) and not any(word in m['direction'] for m in known):
                    problems.append(f"{where}：“{clause.strip()}”和测量不符，{known[0]['name']}的方向是“{known[0]['direction'] or '没有结论'}”")
    legs = [x for x in (measures.front_leg(p.scene, p.result) for p in photos) if x] if len(photos) == 1 else []; moving = photos and all(p.scene['posture'] in ('running', 'walking') for p in photos)
    for clause in re.split(r'[，,。；;！!？?\n]', plain) if legs else []:
        if re.search(r'后腿|后膝|后脚|支撑', clause):
            continue
        if (re.search(r'小腿.{0,4}(往前|向前|前伸|前探)', clause) and not legs[0]['shin_forward'] and not NO.search(clause)) or (re.search(r'膝.{0,5}(不太弯|没弯|没怎么弯|伸直|绷直)', clause) and not legs[0]['straight']):
            problems.append(f"{where}：“{clause.strip()}”和坐标不符，{legs[0]['text']}")
    if moving and MOTION.search(plain):
        problems.append(f"{where}：一张照片只是一个瞬间，看不出“{MOTION.search(plain).group()}”，请只描述这一刻的位置")
    for sentence in re.split(r'[。；;！!？?\n]', plain):
        hit = DIAGNOSIS.search(sentence)
        if hit and not NEGATION.search(sentence):
            problems.append(f'{where}：不能出现疾病或结构性诊断（“{hit.group()}”），只能描述外观')
    return problems


def must_mention(session, skipped=()):
    """优先指标里值得注意的结果，报告必须说到。"""
    return [f'{k}.{n}' for k, p in session.photos.items() if p.scene and k not in skipped for n, m in p.measured.items()
            if m['status'] in measures.NOTABLE and not m['common'] and n in measures.plan(p.scene)['primary'] and not p.checkup] + [f"{c['photo']}.{c['measure']}" for c in checkup.main(session, skipped)]


def check(session, report):
    """返回问题列表；空列表表示通过。"""
    for k in ('seen_check', 'observations', 'advice', 'uncertain'):
        report.setdefault(k, [])
    problems = []; skipped = {s['photo'] for s in report.get('skipped', [])}
    for key, p in session.photos.items():
        if key not in skipped and (p.scene is None or not p.measured):
            problems.append(f'{key} 还没有说明场景或没有测量；如果确实无法分析，请写进 skipped')
        for i, why in p.rejected.items():
            problems += check_text(session, why, f'{key} 作废 {i} 的理由（请重新调用 reject_points 改写）', evidence=True)
    for i, s in enumerate(report.get('skipped', [])):
        if s['photo'] not in session.photos:
            problems.append(f"skipped[{i}]：没有照片 {s['photo']}")
        problems += check_text(session, s['reason'], f'skipped[{i}]')
    problems += check_text(session, report['summary'], 'summary'); hit = ABOUT_PHOTO.search(report['summary'])
    if hit and len(skipped) < len(session.photos):
        problems.append(f'summary：这里只说体态和最值得改的地方，不要谈照片和测量的问题（“{hit.group()}”）')
    blocked = fusion.blocked_refs(session, checkup.found(session, skipped)); likely = {ref for c in checkup.maybe(session, skipped) for ref in c.get('refs', [f"{c['photo']}.{c['measure']}"])}
    for i, f in enumerate(report['findings']):
        if f['measure'] in blocked or f['measure'].partition('.')[0] in skipped:
            problems.append(f"{f['measure']} 缺乏一致证据，不能作为确定发现")
        if f['measure'] in likely and not re.search('可能|疑似', f['text']):
            problems.append(f"{f['measure']} 只有约七成把握，文字里要写“可能”")
        where = f"findings[{i}]（{f['measure']}）"; m = lookup_measure(session, f['measure']); problems += check_text(session, f['text'], where)
        if m is None:
            problems.append(f'{where}：这个指标没有测过'); continue
        if m['status'] not in USABLE:
            problems.append(f"{where}：{m['status_text']}，不能写成发现"); continue
        big = any(c['state'] == 'off' and c['measure'] == f['measure'].partition('.')[2] and c['amount'] == 3 for c in session.photos[f['measure'].partition('.')[0]].checkup or [])
        if not big and (m['status'] not in measures.NOTABLE or m['common']) and any('明显' in c and not NO.search(c[:c.index('明显')]) for c in re.split(r'[，,。；;]', f['text'])):
            problems.append(f"{where}：程序判断的程度是“{_verdict(session, f['measure'], m)}”，不要说“明显”")
    problems += checkup.check(session, report, skipped)
    for i, t in enumerate(report['training']):
        problems += check_text(session, t['why'], f"training[{i}]（{t['exercise']}）", evidence=True)
    for i, a in enumerate(report['look']):
        problems += check_text(session, a.get('where', ''), f"look（{a['item']}）", evidence=True)
    for i, o in enumerate(report['observations']):
        if o['photo'] not in session.photos:
            problems.append(f"observations[{i}]：没有照片 {o['photo']}")
        problems += check_text(session, o['text'], f'observations[{i}]', evidence=True)
    for i, a in enumerate(report['advice']):
        problems += check_text(session, a['why'], f"advice[{i}]（{a['advice']}）", evidence=a['based_on'] == 'seen')
    problems += advice.check(session, report['advice'], skipped); asked = set(advice.to_check(session, skipped)); told = {c['advice']: c['seen'] for c in report.get('seen_check', [])}
    if asked - set(told):
        problems.append(f"seen_check 还没有回答：{'、'.join(sorted(asked - set(told)))}。请对着照片逐条看有没有这种情况")
    for a in report['advice']:
        if a['based_on'] == 'seen' and told.get(a['advice']) in ('no', 'unclear'):
            problems.append(f"advice（{a['advice']}）：seen_check 里说没看到或看不清，不能用 based_on=seen")
    chosen = {a['advice'] for a in report['advice']}; missed = [k for k in asked if told.get(k) == 'yes' and k not in chosen]
    if missed and len(chosen) < 3:
        problems.append(f"你在照片里看到了 {'、'.join(sorted(missed))} 对应的情况，建议里请选上")
    for i, u in enumerate(report['uncertain']):
        where = f"uncertain[{i}]（{u['measure']}）"; key, _, name = u['measure'].partition('.'); m = lookup_measure(session, u['measure']); problems += check_text(session, u['text'], where)
        if m is None:
            problems.append(f'{where}：这个指标没有测过'); continue
        photo = session.photos[key]
        for c in u['causes']:
            problems += check_text(session, c['evidence'], where, evidence=True)
            if c['cause'] == 'short_distance' and not measures.overlapping_pair(name, photo.result, session.engine.posture):
                problems.append(f'{where}：short_distance 不适用，这个指标不是靠画面里几乎重合的两个点定方向的')
            if c['cause'] == 'camera_tilted' and c['certainty'] == 'seen' and photo.scene['camera'] != 'tilted':
                problems.append(f'{where}：你在 set_scene 里没有说手机拍歪，camera_tilted 不能写 seen')
            if len(c['evidence'].strip()) < 6:
                problems.append(f'{where}：请写清楚在照片哪里看到了什么')
        if u['causes'] and m['status'] != 'not_applicable':
            main = {s['point'] for s in measures.error_sources(name, photo.result, session.engine.posture) if (s['share'] or 0) >= 0.2}
            used = main or {pid for _, pid in measures.points_of(session.engine.posture, name)}
            if not used & photo.viewed:
                problems.append(f"{where}：还没有放大看过造成误差的部位，请先用 diagnose 或 view_region 看 {'、'.join(sorted(used))}")
    missing = [r for r in must_mention(session, skipped) if r not in {f['measure'] for f in report['findings']}]
    if missing:
        problems.append(f"findings 里必须说到：{', '.join(missing)}")
    return problems


def fill(session, text):
    """把占位符换成程序的数字。"""
    def value(match):
        m = lookup_measure(session, f'{match[1]}.{match[2]}'); return m['text'] + (f"，{m['direction']}" if m['direction'] else '')
    return PLACEHOLDER.sub(value, text)


def scene_line(photo):
    t = knowledge.table('scenes'); s = photo.scene
    return f"{t['postures'][s['posture']]['name']}，{t['views'][s['view']]['name']}" + ('，镜像照片' if s.get('mirrored') else '')


def label(session, ref):
    m = lookup_measure(session, ref); return f"{m['name']}（{ref.split('.')[0]}）" if len(session.photos) > 1 else m['name']


def _value(m):
    if m['status'] not in USABLE:
        return '—'
    return m['text'] + (f"，{m['direction']}" if m['direction'] else '') + (f"（占{m['percent_of']}）" if m.get('percent_of') else '')


def _finding(session, ref, text=''):
    m = lookup_measure(session, ref); side = f"，{m['direction']}" if m['status'] in ('clear_difference', 'likely_difference') and m['direction'] else ''
    lead = m['verdict'] if m['status'] == 'outside_range' else f"{label(session, ref)}：{m['verdict']}{side}"   # “头更靠前”本身就看得懂，指标名放到后面
    why = measures.from_activity(m, session.photos[ref.split('.')[0]].about)
    return f"- **{lead}。**{fill(session, text)}" + (f'\n  - 可能和当时在做的事有关：{why}。' if why else '') + f"\n  - 测量：{label(session, ref)} {m['text']}"


def _advice(session, a, skipped):
    item = knowledge.table('advice')[a['advice']]; source = item.get('source'); out = [f"- **{item['name']}。**{item['do']}"]
    if a.get('why'):
        out.append(f"  - 为什么：{fill(session, a['why'])}")
    if item.get('note'):
        out.append(f"  - 注意：{item['note']}")
    if item.get('evidence'):
        out.append(f"  - 研究依据：{item['evidence']}")
    out.append(f"  - 出处：[{source['name']}]({source['url']})" if source else '  - 这是常识性的提醒，没有单独的资料出处。')
    return out


def _verdict(session, ref, m):
    """检查单里有的指标，用检查单的说法，免得同一个数有两种结论。"""
    key, _, name = ref.partition('.'); c = next((c for c in session.photos[key].checkup or [] if c['measure'] == name), None)
    return m['verdict'] if not c else f"{c['says']}，{checkup.AMOUNT[c['amount']]}" if c['state'] in ('off', 'merged') else c['says']


def _checkup(session, report, skipped):
    """从头到脚：先列有偏差的，再列端正的和说不准的。"""
    rows = checkup.off(session, report, skipped); said = {f['measure']: f['text'] for f in report['findings']}; several = len(checkup.checked(session, skipped)) > 1; L = []; full = [c for n, c in enumerate(rows) if c['amount'] >= 2 or n < 3]; mild = [c for c in rows if c not in full]
    for part in knowledge.table('checkup')['parts']:
        for c in [c for c in full if c['part'] == part]:
            L.append(f"- **{part}：{c['says']}。**" + ('，'.join(x for x in (checkup.AMOUNT[c['amount']] if c['sure'] != 'seen' else '', c['value'], checkup.SURE[c['sure']]) if x)) + (f"（{c['photo']}）" if several else ''))
            text = fill(session, said.get(f"{c['photo']}.{c['measure']}", '') if c['measure'] else c.get('where', '')).strip()
            if text:
                L.append(f"  - {'看到的：' if not c['measure'] else ''}{text}")
            L += [f"  - 这样调整：{c['fix']}。", f"  - 常见情况：{c['often'].removeprefix('常见于')}。"]
    rest = checkup.found(session, skipped); fine = list(dict.fromkeys(c['says'] for c in rest if c['state'] == 'ok')); lost = {}
    for c in rest:
        if c['state'] in ('lost', 'uncertain'):
            lost.setdefault(c['says'], []).append(c['name'])
        elif c['state'] in ('conflict', 'separate'):
            L.append(f"- **{c['name']}**：{c['says']}。")
        if c.get('support'):
            L.append(f"  - {c['name']} · {c['support']}（{'、'.join(r.split('.')[0] for r in c['refs'])}）")
    if mild:
        L.append('- **还有轻微的：**' + '；'.join(f"{c['says']}（{checkup.SURE[c['sure']]}）" for c in mild) + '。先练上面几项，复查时再看这些。')
    likely = checkup.maybe(session, skipped); clear = list(dict.fromkeys(c['name'] for c in rest if c['state'] == 'fine'))
    if likely:
        L.append(f"- **可能有的（约七成把握）：**{'；'.join(dict.fromkeys(c['says'].removeprefix('可能') for c in likely))}。先当参考，换一天按同样站法再拍一张；两次都往同一边偏，再当回事。")
    if clear:
        L.append(f"- **没看出明显偏差的：**{'、'.join(clear)}。很小的偏差这张照片分不出来。")
    if fine:
        L.append(f"- **端正的：**{'；'.join(fine)}。")
    L += [f"- **说不准的：**{'、'.join(dict.fromkeys(names))}（{why}）。" for why, names in lost.items()]
    return L


def _training(session, report, skipped):
    table = knowledge.table('exercises'); rows = checkup.off(session, report, skipped) + checkup.maybe(session, skipped); L = []
    for n, t in enumerate(report['training'], 1):
        e = table[t['exercise']]; aims = list(dict.fromkeys(c['says'] for c in rows if t['exercise'] in c['train'])); source = e.get('source')
        # “重点”说的是练哪一侧。几个偏差可能指向相反的两侧（例如头往右歪要多拉右侧，左肩高要多拉左侧），
        # 合在一起会自相矛盾，所以只用最该管的那一项（rows 已按该管的程度排好）
        focus = next((c['focus'] for c in rows if c.get('focus') and t['exercise'] in c['train'] and e['name'] in c['focus']), '')
        L += [f"- **{n}. {e['name']}**（{e['dose']}，{e['days']}）", f"  - 做法：{e['do']}"] + ([f"  - 重点：{focus}。"] if focus else []) + [f"  - 练哪里：{e['works']}" + (f"。针对：{'；'.join(aims)}" if aims else '')]
        if t.get('why'):
            L.append(f"  - 为什么：{fill(session, t['why'])}")
        if e.get('evidence'):
            L.append(f"  - 研究依据：{e['evidence']}")
        L.append(f"  - 出处：[{source['name']}]({source['url']})" if source else '  - 常识性的练习，没有单独的资料出处。')
    return L


def _review(session, report, skipped):
    """怎么复查，什么时候该去看医生。"""
    photos = [p for k, p in session.photos.items() if k not in skipped and p.scene and p.scene['posture'] == 'standing']; views = {p.scene['view'] for p in photos}; off = checkup.off(session, report, skipped); L = []
    L.append('- 练之前先走几分钟热身，动作慢一点；哪里疼就停。坚持 4～6 周，再用同样的衣服、站位和手机位置拍一张，和这次对比。')
    retake = knowledge.table('scenes')['retake']
    if photos and 'side' not in views:
        L.append(f"- 正面看不出头前探、圆肩、驼背和挺肚子，再拍一张侧面：{retake['side']}")
    elif photos and not views & {'front', 'back'}:
        L.append(f"- 侧面看不出歪头、高低肩和胯高低，再拍一张正面：{retake['front']}")
    if any(c['item'] in ('shoulders', 'trunk_lean', 'trunk_shift', 'hips') for c in off):
        L.append('- 如果每次拍都是同一边偏，而且比较明显，找医生或康复师当面看一下；未成年人更应该去。出处：[AAOS·脊柱健康（就医提示部分）](https://www.orthoinfo.org/en/diseases--conditions/introduction-to-scoliosis/)')
    if any(c['item'] == 'eyes_mouth' for c in off):
        L.append('- 如果嘴歪是最近突然出现的，或者同时一边手脚没力气、说话不清，马上就医，不要等。出处：[MedlinePlus·中风](https://medlineplus.gov/stroke.html)')
    return L


def markdown(session, report, by='LLM'):
    for k in ('look', 'training', 'observations', 'advice', 'uncertain'):
        report.setdefault(k, [])
    skipped = {s['photo']: s['reason'] for s in report.get('skipped', [])}; rank = {s: i for i, s in enumerate(USABLE)}; done = checkup.checked(session, skipped)
    L = ['# 体态检查报告', '']
    if by != 'LLM':
        L += ['> 这份报告由固定模板生成：LLM 没有交出通过检查的文字，所以只有程序的检查结果和默认练习。', '']
    L += ['## 总体', '', fill(session, report['summary'])] + (['', checkup.headline(session, report, skipped)] if done else []) + ['', '## 照片', '']
    for key, p in session.photos.items():
        L.append(f'- **{key}**（{p.path.name}）：' + (f'没有分析。{skipped[key]}' if key in skipped else scene_line(p)))
    if done:
        L += ['', '## 从头到脚', ''] + _checkup(session, report, skipped)
    covered = {ref for c in checkup.found(session, skipped)
               for ref in c.get('refs', [f"{c['photo']}.{c['measure']}"])}; other = [f for f in report['findings'] if f['measure'] not in covered]; L += ['', '## 其他发现' if done else '## 你的体态', '']; start = len(L)
    for f in sorted(other, key=lambda f: rank[lookup_measure(session, f['measure'])['status']]):
        L.append(_finding(session, f['measure'], f['text']))
    for o in report['observations']:
        L.append(f"- 从照片看到：{fill(session, o['text'])}")
    said = covered | {f['measure'] for f in other}
    rest = [f'{k}.{n}' for k, p in session.photos.items() if k not in skipped and k not in done for n, m in p.measured.items() if f'{k}.{n}' not in said and (m['status'] in ('within_range', 'not_distinguishable') or m.get('common'))]
    if rest:
        L.append(f"- 没有发现需要注意的地方：{'、'.join(label(session, r) for r in rest)}。")
    if len(L) == start:
        L = L[:-3] if done else L + ['没有可以写出的结论。']
    if report['training']:
        L += ['', '## 这样练', ''] + _training(session, report, skipped)
    if report['advice']:
        L += ['', '## 平时这样做', '']
        for a in report['advice']:
            L += _advice(session, a, skipped)
    if done:
        L += ['', '## 复查', ''] + _review(session, report, skipped)
    lost = [(f'{k}.{n}', m) for k, p in session.photos.items() if k not in skipped for n, m in p.measured.items() if m['status'] == 'unusable' and f'{k}.{n}' not in covered]; doubt = {u['measure'] for u in report['uncertain']}
    notes = []
    for u in report['uncertain']:
        m = lookup_measure(session, u['measure']); why = '；'.join(f"{'照片中看到' if c['certainty'] == 'seen' else '可能'}{fill(session, c['evidence'])}" for c in u['causes'])
        notes.append(f"- **{label(session, u['measure'])}**：{m['reason'] + '。' if m.get('reason') else ''}{fill(session, u['text'])}{f'（{why}）' if why else ''}")
    notes += [f"- **{label(session, r)}**：{m['reason']}。" for r, m in lost if r not in doubt]
    retake = knowledge.table('scenes')['retake']; tip = lambda a: {'front': '补拍正面：', 'side': '补拍侧面：'}.get(a, '') + retake[a] if a in retake else knowledge.table('causes')[a]['fix'] + '。'
    notes += [f'- 下次拍照：{t}' for t in dict.fromkeys(tip(a) for a in report.get('retake', []) if not (done and a in ('front', 'side')))]
    if notes:
        L += ['', '## 这张照片量不了什么', ''] + notes
    L += ['', '## 全部测量', '', '| 照片 | 指标 | 数值 | 判断 |', '|---|---|---|---|']
    combined = {ref: c for c in checkup.found(session, skipped) for ref in c.get('refs', [])}
    held = {f'{k}.{c["measure"]}' for k,p in session.photos.items() for c in p.checkup or []
            if c['state'] in ('uncertain','possible','lost')}
    for key, p in session.photos.items():
        if key in skipped:
            continue
        for m in p.measured.values():
            match = combined.get(key + '.' + m['measure'])
            if match and match['state'] == 'conflict':
                L.append(f"| {key} | {m['name']} | {m.get('text', '—')} | 多视角冲突，暂不判断 |")
                continue
            reading = m.get('text', '—') if key + '.' + m['measure'] in held else _value(m)
            L.append(f"| {key} | {m['name']} | {reading} | {m.get('reason') or _verdict(session, key + '.' + m['measure'], m)} |")
    return '\n'.join(L + ['', '## 怎样理解这些结果', '', DISCLAIMER, ''])


def _inline(text):
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', html.escape(text))
    return re.sub(r'\[([^\]]+)\]\((https://[^)\s]+)\)', r'<a href="\2" target="_blank" rel="noopener">\1</a>', text)


def webpage(session, text):
    """把上面的 Markdown 变成一个自带图片的网页，双击就能看。全部测量默认收起。"""
    body, table, depth, folded = [], [], 0, False

    def close_list(to=0):
        nonlocal depth
        while depth > to:
            body.append('</ul>'); depth -= 1
    for line in text.split('\n') + ['']:
        if line.startswith('|'):
            table.append([c.strip() for c in line.strip('|').split('|')]); continue
        if table:
            body.append('<div class="scroll"><table><tr>' + ''.join(f'<th>{_inline(c)}</th>' for c in table[0]) + '</tr>' +
                        ''.join('<tr>' + ''.join(f'<td>{_inline(c)}</td>' for c in r) + '</tr>' for r in table[2:]) + '</table></div>'); table = []
        item = re.match(r'( *)- (.*)', line)
        if item:
            want = 2 if item[1] else 1
            while depth < want:
                body.append('<ul>'); depth += 1
            close_list(want); body.append(f'<li>{_inline(item[2])}</li>'); continue
        if line.strip() or not depth:
            close_list()
        if line.startswith('#'):
            if folded:
                body.append('</details>'); folded = False
            n = len(line) - len(line.lstrip('#'))
            if line == '## 全部测量':
                body.append('<details><summary>全部测量</summary>'); folded = True; continue
            body.append(f'<h{n}>{_inline(line[n + 1:])}</h{n}>')
            if line == '## 照片':
                body.append('<div class="photos">' + ''.join(
                    f'<figure><img alt="{k} 的关键点叠加图" src="data:image/jpeg;base64,{base64.b64encode(session.save_overlay(p).read_bytes()).decode()}"><figcaption>{k}：蓝色为本人左侧，橙色为右侧；圆圈是 95% 误差范围</figcaption></figure>'
                    for k, p in session.photos.items() if p.result) + '</div>')
        elif line.startswith('>'):
            body.append(f'<blockquote>{_inline(line[1:].strip())}</blockquote>')
        elif line.strip():
            body.append(f'<p>{_inline(line)}</p>')
    css = ('body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1d2329;background:#fff}h1{font-size:1.6rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #dde2e7}'
           '.photos{display:flex;flex-wrap:wrap;gap:1rem}figure{margin:0;flex:1 1 260px;max-width:400px}img{width:100%;border-radius:6px}figcaption{font-size:.8rem;color:#5a6570}.scroll{overflow-x:auto}li{margin:.35rem 0}li ul,ul ul{font-size:.92rem;color:#4a5560}a{color:#1769aa}'
           'details{margin-top:2rem}summary{cursor:pointer;font-weight:600}table{border-collapse:collapse;font-size:.9rem;width:100%}td,th{border:1px solid #dde2e7;padding:.35rem .6rem;text-align:left}blockquote{margin:0;padding:.6rem 1rem;background:#fff6e0}'
           '@media(prefers-color-scheme:dark){body{background:#14181c;color:#e4e8ec}h2,td,th{border-color:#39424b}figcaption,li ul,ul ul{color:#9aa5b0}a{color:#7ab8ef}blockquote{background:#3a3115}}')
    return f'<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>体态检查报告</title><style>{css}</style><body>{"".join(body)}</body></html>'


def save(session, report, by='LLM'):
    text = markdown(session, report, by)
    (session.folder / 'report.md').write_text(text, encoding='utf-8'); (session.folder / 'report.html').write_text(webpage(session, text), encoding='utf-8')
    session.report = text
    return text


def fallback(session):
    """LLM 没交出合格报告时用：只说程序知道的事。"""
    skipped = []
    for key, p in session.photos.items():
        if p.scene is None or p.conflict or not p.measured:
            p.measured = {}; skipped.append({'photo': key, 'reason': '没有得到可用的场景判断。'})
    gone = {s['photo'] for s in skipped}; pick = advice.options(session, gone); chosen = [o['advice'] for o in pick['supported_by_measurements'] + pick['general']][:4]; done = checkup.checked(session, gone)
    findings = [{'measure': f'{k}.{n}', 'text': ''} for k, p in session.photos.items() if k not in gone and not p.checkup for n, m in p.measured.items() if m['status'] in measures.NOTABLE and not m['common']]
    return save(session, {'summary': '下面是程序的检查结果和默认的练习安排，没有附加解读。', 'findings': findings, 'training': [{'exercise': e, 'why': ''} for e in checkup.suggest(session, None, gone)] if done else [],
                          'advice': [{'advice': a, 'based_on': 'measurement', 'why': ''} for a in chosen], 'skipped': skipped}, by='template')
