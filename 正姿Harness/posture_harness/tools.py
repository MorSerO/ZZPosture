"""LLM 能用的全部工具。API 模式和 MCP 模式共用这一份定义。"""
from __future__ import annotations
from dataclasses import dataclass, field
import jsonschema

from . import advice, checkup, images, knowledge, measures, report
from .session import ToolError

PHOTO = {'type': 'string', 'description': '照片编号，例如 photo1'}
POINT = {'type': 'string', 'description': '点的编号，例如 C5'}


@dataclass
class Result:
    data: dict
    images: list = field(default_factory=list)   # [(JPEG 字节, 说明)]


def _schema(properties, required):
    return {'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False}


def inspect_photo(session, photo, person=None, box=None):
    p = session.photo(photo); W, H = p.image.size; long_side = session.config['limits']['image_long_side']
    people = session.find_people(p)
    if box is not None:
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ToolError('box 是 [左, 上, 右, 下]，都是 0 到 1 之间的比例，而且左<右、上<下')
        session.choose(p, [x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H])
    elif person is not None:
        if not 1 <= person <= len(people):
            raise ToolError(f'这张照片检测到 {len(people)} 个人，编号从 1 开始')
        session.choose(p, people[person - 1]['box'])
    elif people and p.result is None:
        session.choose(p, people[0]['box'])
    view = [(images.jpeg(images.shrink(p.image, long_side)), f'{photo} 原图')]
    listed = [{'person': i + 1, 'box_left_top_right_bottom': [round(v, 3) for v in (a / W, b / H, (a + w) / W, (b + h) / H)], 'score': q['score']}
              for i, q in enumerate(people) for a, b, w, h in [q['box']]]
    if not p.result:
        return Result({'photo': photo, 'people': [], 'next': '没有检测到人。如果照片里确实有人，请用 box 参数框出他；没有人就在报告的 skipped 里说明。'}, view)
    if len(people) > 1:
        from PIL import ImageDraw
        marked = images.shrink(p.image, long_side).copy(); pen = ImageDraw.Draw(marked); k = marked.width / W
        for i, q in enumerate(people):
            a, b, w, h = [v * k for v in q['box']]; pen.rectangle([a, b, a + w, b + h], outline=(255, 40, 40), width=3); pen.text((a + 5, b + 3), str(i + 1), fill=(255, 40, 40), font=images.ImageFont.load_default(size=22), stroke_width=2, stroke_fill='white')
        view.append((images.jpeg(marked), '检测到的人和编号'))
    x, y, w, h = p.box
    return Result({'photo': photo, 'people': listed, 'measured_person_box': [round(v, 3) for v in (x / W, y / H, (x + w) / W, (y + h) / H)], 'quality': p.quality,
                   'next': ('有多个人：默认选了最大的，如果不是要分析的人，用 person 重新选。' if len(people) > 1 else '') + '先看懂照片，用 describe_photo 说明这个人在做什么，再判断姿势和视角。'}, view)


LEGS = {'both_down': '两脚都踩着地', 'crossed_knee': '一条腿架在另一条腿的膝盖上', 'crossed_ankle': '脚踝处交叉', 'weight_on_one_leg': '重心压在一条腿上', 'mid_step': '一前一后正在迈步',
        'one_lifted': '一只脚离地或抬着', 'not_visible': '没拍到', 'unclear': '看不清'}
LOOKING = {'ahead': '前方', 'down': '下方', 'up': '上方', 'side': '旁边', 'screen': '屏幕', 'person': '另一个人', 'camera': '镜头', 'unclear': '看不清'}
CONTACT = {'backrest': '背靠着椅背', 'no_back_support': '坐着但背后没有靠', 'armrest': '手臂搭在扶手上', 'table': '手或手臂放在桌上', 'wall_or_post': '靠着墙或柱子', 'cane': '拄着手杖或拐杖',
           'load_on_one_side': '包、重物或大件东西在身体一侧', 'none': '没有靠着、撑着或背着东西'}


def describe_photo(session, photo, doing, activity, looking, hands, legs, contact, moment):
    """先读图：不看任何点和数值，只说照片里的人在做什么。后面的判断和建议都会参考它。"""
    p = session.ready(photo, scene=False); item = knowledge.table('activities')[activity]
    problems = [w for text, where in ((doing, 'doing'), (hands, 'hands')) for w in report.check_text(session, text, where, evidence=True)]
    if 'none' in contact and len(contact) > 1:
        problems.append('contact 选了 none 就不要再选别的')
    if {'backrest', 'no_back_support'} <= set(contact):
        problems.append('contact：背后有靠和没有靠只能选一个')
    if problems:
        raise ToolError('；'.join(problems))
    p.about = {'doing': doing.strip().rstrip('。'), 'activity': activity, 'looking': looking, 'hands': hands, 'legs': legs, 'contact': list(contact), 'moment': moment}
    return Result({'photo': photo, 'how_to_judge': item['note'],
                   'may_come_from_the_activity': [{'measure': k, 'because': v} for k, v in item.get('explains', {}).items()],
                   'next': '接着用 set_scene 判断姿势和视角，要和刚才读到的内容一致。读错了可以再调用一次 describe_photo。'})


def _mismatch(scene, about):
    """读图内容和姿势对不上时，请 LLM 再看一次。"""
    names = knowledge.table('scenes')['postures']; item = knowledge.table('activities')[about['activity']]; now = names[scene['posture']]['name']
    if scene['posture'] not in item['postures']:
        return f"你读图时说他在“{item['name']}”，这里却判断为{now}，两者对不上；请再看一次，读错的一边要改（describe_photo 可以重新调用）"
    if about['legs'] == 'mid_step' and scene['posture'] in ('standing', 'sitting'):
        return f'你读图时说他正在迈步，这里却判断为{now}'
    if about['legs'] == 'crossed_knee' and scene['posture'] in ('walking', 'running'):
        return f'你读图时说他跷着腿，这里却判断为{now}'
    return None


def _conflict(scene, hint):
    if not hint['reliable']:
        return None
    a, b, width = scene['view'], hint['view'], hint['shoulder_width_over_trunk']; names = knowledge.table('scenes')['views']
    if hint.get('body_faces') and scene['facing'] in ('image_left', 'image_right') and scene['facing'] != hint['body_faces']:
        side = {'image_left': '左', 'image_right': '右'}; return f"你说人朝画面{side[scene['facing']]}边，但鼻子和脚尖都指向画面{side[hint['body_faces']]}边。朝向错了，前后左右就全反了，请看清脸朝哪边"
    if a == 'oblique' and width < 0.28:
        return f'你判断为斜侧，但两肩在画面里几乎重合（肩宽只有躯干长的 {width} 倍），更像侧面。身体稍微转一点仍算侧面；选侧面才能看头有没有前伸'
    if a != 'oblique' and a != b and ('oblique' != b or (a == 'side') == (width > 0.38)):
        return f"你判断为{names[a]['name']}，但按点的位置更像{names[b]['name']}（肩宽是躯干长的 {width} 倍）"
    if scene['posture'] == 'standing' and hint['posture'] == 'hips_and_knees_bent':
        return f"你判断为站立，但髋和膝都明显弯曲（膝角 {hint['knee_angles_deg']}）"
    if scene['posture'] == 'sitting' and hint['posture'] == 'legs_straight':
        return f"你判断为坐姿，但两腿和躯干接近一条直线（膝角 {hint['knee_angles_deg']}）"
    return None


def set_scene(session, photo, posture, view, evidence, facing='unclear', not_visible=(), mirrored=False, camera='unknown', confounders=()):
    p = session.ready(photo, scene=False)
    if p.about is None:
        raise ToolError(f'请先用 describe_photo 读 {photo}：这个人在做什么、手脚怎么放。先看懂照片，再判断姿势和视角')
    scene = {'posture': posture, 'view': view, 'evidence': evidence, 'facing': facing, 'not_visible': list(not_visible),
                                                   'mirrored': mirrored, 'camera': camera, 'confounders': list(confounders)}
    if view == 'side' and facing not in ('image_left', 'image_right'):
        raise ToolError('侧面照要说明人朝画面哪一边：facing 用 image_left 或 image_right')
    unknown = [c for c in confounders if c not in knowledge.table('causes')]
    if unknown:
        raise ToolError(f"没有这些原因编号：{', '.join(unknown)}；可用的是 {', '.join(knowledge.table('causes'))}")
    scene['rejected'] = p.rejected; scene['clear_side'] = measures.clearer_side(p.result); again = p.conflict is not None; p.scene = scene; p.measured = {}; p.checkup = p.conflict = None
    if not again:
        edge = measures.edge_points(scene, p.result, p.image.size); asks = [_mismatch(scene, p.about), _conflict(scene, p.hint)]; doubt = measures.doubtful_hidden(scene, p.result, p.image.size)
        if doubt:
            asks.append(f"你说看不见{'、'.join(doubt)}，但模型很有把握地标出了它们。请看叠加图：如果其实看得见，就从 not_visible 去掉；只有一侧看不见时用 left_ankle 这样的写法")
        if edge:
            asks.append(f"{'、'.join(n for names in edge.values() for n in names)}的点紧贴画面边缘，真实位置可能在画面外；如果这些部位没拍进来，请把 {'、'.join(edge)} 写进 not_visible")
        p.conflict = '；另外，'.join(a for a in asks if a) or None
    ids = [q['id'] for q in p.result['points'] if q['id'][0] in 'CWG']
    shown = [(images.jpeg(images.shrink(images.annotate(p.image, p.result, ids, skeleton=True, labels=False), session.config['limits']['image_long_side'])),
              f'{photo} 的关键点：蓝色为本人左侧，橙色为右侧，圆圈是 95% 误差范围')]
    if p.conflict:
        return Result({'photo': photo, 'accepted': False, 'conflict': p.conflict, 'next': '请对照叠加图重新判断，再调用一次 set_scene。点本身也可能标错，所以维持原判断也可以；如果框错了人或框不全，用 inspect_photo 的 box 重新框。'}, shown)
    plan = measures.plan(scene); info = knowledge.table('measures'); brief = lambda names: [{'measure': n, 'name': info[n]['name']} for n in names]
    return Result({'photo': photo, 'accepted': True, 'scene_note': plan['note'], 'activity_note': knowledge.table('activities')[p.about['activity']]['note'], 'primary': brief(plan['primary']), 'optional': brief(plan['optional']),
                   'experimental': brief(plan['experimental']), 'left_right_can_be_judged': plan['symmetry'], 'position_facts': measures.position_facts(scene, p.result), 'next': ('接着用 check_posture 从头到脚检查。' if posture in ('standing', 'sitting', 'walking') else '先测 primary；optional 只在和用户的问题有关时测。') + '描述四肢前后和左右时，以 position_facts 为准。'}, shown)


def check_posture(session, photo):
    """一次查完这张照片能查的所有项目。"""
    p = session.ready(photo); rows = checkup.run(p, p.image.size, session.engine.posture); table = knowledge.table('exercises'); notes = []
    if checkup.same_way(p):
        notes.append('眼、肩、胯往同一边斜而且斜得差不多，可能是手机没拿平。看看门框、墙角、地平线正不正；如果是歪的，重新调用 set_scene，camera 选 tilted')
    more = {}
    if p.scene['posture'] != 'standing' and rows:   # 坐着、走路：其余主要指标和日常做法一次给全
        rest = [m for m in measures.plan(p.scene)['primary'] if m not in p.measured]; got = measure(session, photo, rest).data; more = {'other_results': got['results'], 'advice_options': got['advice_options']}
    if not rows:
        return Result({'photo': photo, 'results': [], 'next': '这个视角没有能直接检查的项目，请用 measure 测 set_scene 列出的 primary 指标。'})
    combined = checkup.found(session)
    conflicts = [c for c in combined if c['state'] == 'conflict']
    if conflicts:
        notes.append('同一指标的证据有冲突。核对镜像、视角和遮挡，仍冲突时不判断方向、不安排专项练习。')
    by_ref = {ref: c for c in conflicts for ref in c['refs']}
    rows = [by_ref.get(photo + '.' + c['measure'], c) for c in rows]
    return Result({'photo': photo, 'cross_view': [checkup.brief(c) | {'refs': c['refs']} for c in combined if 'refs' in c],
                   'results': [checkup.brief(c) for c in sorted(rows, key=lambda c: -c.get('rank', 0)) if c['state'] != 'merged'], **({'notes': notes} if notes else {}),
                   'look_at_the_photo': [{'item': k, 'ask': v['ask']} for k, v in checkup.to_look(p.scene).items()], 'must_mention': report.must_mention(session),
                   'exercises': [{'exercise': e, 'name': table[e]['name'], 'works': table[e]['works'], 'for': why} for e, why in checkup.choices(session).items()], 'suggested_training': checkup.suggest(session), **more,
                   'next': 'results 已按该管的程度排好。对着照片回答 look_at_the_photo 的每一条，再从 exercises 里安排 3 到 5 个练习，然后 submit_report。' + ('advice 从 advice_options 里选。' if more else '') + '点明显标错时才用 diagnose 或 view_region。'})


BRIEF = ('measure', 'name', 'what', 'status', 'verdict', 'text', 'direction', 'reason', 'can_also_change_it', 'limits', 'caveats')


def measure(session, photo, measures_=None):
    p = session.ready(photo); known = knowledge.table('measures'); out = []
    for name in dict.fromkeys(measures_ or []):
        if name not in known:
            out.append({'measure': name, 'error': '没有这个指标'}); continue
        m = measures.evaluate(name, p.scene, p.result, p.image.size, session.engine.posture); why = measures.from_activity(m, p.about)
        out.append({k: v for k, v in m.items() if k in BRIEF and v not in (None, '', [])} | ({'may_come_from_the_activity': why} if why else {}))
        if m['status'] != 'not_applicable':
            p.measured[name] = m
    return Result({'photo': photo, 'results': out, 'must_mention': report.must_mention(session), 'advice_options': advice.options(session),
                   'next': '结论看 verdict。有 may_come_from_the_activity 的，说明是当时在做的事带来的，不要说成平时的习惯。关键指标用不了或点标错时才用 diagnose；否则直接写报告：先说体态，再给建议。'})


def _look(session, p, ids, title):
    p.viewed |= set(ids); plain, marked, _ = images.region(p.image, p.result, ids, session.config['limits']['region_long_side'])
    return [(images.jpeg(plain), f'{title}：原样放大'), (images.jpeg(marked), f'{title}：带点和 95% 误差圈')]


def diagnose(session, photo, measure):
    p = session.ready(photo)
    if measure not in knowledge.table('measures'):
        raise ToolError('没有这个指标')
    blocked = measures.block_reason(measure, p.scene, p.result, p.image.size, session.engine.posture)
    if blocked and blocked[0] == 'not_applicable':
        raise ToolError(blocked[1])
    posture = session.engine.posture; sources = measures.error_sources(measure, p.result, posture); m = measures.evaluate(measure, p.scene, p.result, p.image.size, posture)
    p.measured[measure] = m
    main = [s['point'] for s in sources if (s['share'] or 0) >= 0.2] or [s['point'] for s in sources[:2]]
    return Result({'photo': photo, 'measure': measure, 'result': m, 'error_sources': [s for s in sources if s['share'] is None or s['share'] >= 0.03],
                   'explain': 'share 是这个点占指标误差的比例；probability_within_tolerance 是点的误差不超过人体框对角线 5% 的概率', 'look_at': main,
                   'candidate_causes': measures.candidate_causes(measure, p.scene, p.result, p.quality, sources, posture),
                   'next': '候选只是常见原因，大多数不会发生在这张照片上。对照放大图逐条排除，最多留下两条：确实看到了写 seen，拿不准写 possible，都不像就给空数组。'},
                  _look(session, p, main, '、'.join(knowledge.point_name(i) for i in main)))


def reject_points(session, photo, points, reason):
    p = session.ready(photo); unknown = [i for i in points if knowledge.part_of(i) is None]
    if unknown:
        raise ToolError(f"没有这些点：{', '.join(unknown)}")
    unseen = [i for i in points if i not in p.viewed]
    if unseen:
        raise ToolError(f"请先用 view_region 或 diagnose 放大看过再作废：{', '.join(unseen)}")
    p.rejected.update({i: reason.strip().rstrip('。') for i in points}); changed = []
    for name in p.measured:
        if {pid for _, pid in measures.points_of(session.engine.posture, name)} & set(points):
            p.measured[name] = measures.evaluate(name, p.scene, p.result, p.image.size, session.engine.posture); changed.append(name)
    if p.checkup is not None:
        checkup.run(p, p.image.size, session.engine.posture)
    return Result({'photo': photo, 'rejected': p.rejected, 'no_longer_usable': changed, 'next': '这些指标请写进 uncertain。'})


def view_region(session, photo, points=None, part=None):
    p = session.ready(photo, scene=False); parts = knowledge.table('points')['parts']
    if part is not None and part not in parts and part not in measures.BODY_PARTS:
        raise ToolError(f"part 可用：{', '.join(measures.BODY_PARTS + [k for k in parts if k not in measures.PARTS])}")
    ids = list(dict.fromkeys((points or []) + ((parts[part]['ids'] if part in parts else measures.part_ids(part)) if part else [])))
    bad = [i for i in ids if knowledge.part_of(i) is None]
    if bad or not ids:
        raise ToolError(f"没有这些点：{', '.join(bad)}" if bad else '请给出 points 或 part')
    info = {q['id']: q for q in p.result['points']}
    return Result({'photo': photo, 'points': [{'point': i, 'name': knowledge.point_name(i), 'probability_within_tolerance': info[i]['probability_within_tolerance'] and round(info[i]['probability_within_tolerance'], 2),
                                               'radius95_px': info[i]['radius95_px'] and round(info[i]['radius95_px'], 1)} for i in ids]},
                  _look(session, p, ids, parts[part]['name'] if part in parts else '、'.join(knowledge.point_name(i) for i in ids[:4])))


def lookup(session, topic):
    return Result(knowledge.lookup(topic))


def submit_report(session, **content):
    session.report_attempts += 1; problems = report.check(session, content)
    if problems:
        return Result({'accepted': False, 'problems': problems, 'next': '请逐条修改后重新提交完整报告。'})
    report.save(session, content)
    return Result({'accepted': True, 'report_file': str(session.folder / 'report.html'), 'report_markdown': session.report,
                   'next': '报告已保存。告诉用户报告位置和最重要的一两点即可；提到数字时照抄报告里的，不要改写或换算。'})


_PARTS = measures.BODY_PARTS
_CAUSES = list(knowledge.table('causes'))
TOOLS = [
    ('inspect_photo', inspect_photo, '看一张照片，并选定要分析的人。返回原图、画质和检测到的人。每张照片都从这里开始。',
     _schema({'photo': PHOTO, 'person': {'type': 'integer', 'minimum': 1, 'description': '多人时选第几个人'},
              'box': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4, 'description': '检测框不对时自己框人：[左, 上, 右, 下]，0 到 1 的比例'}}, ['photo'])),
    ('describe_photo', describe_photo, '读图：看懂照片里被分析的这个人在做什么、看哪里、手脚怎么放、靠着或拿着什么。每张照片在 set_scene 之前先做这一步，只写真正看到的。',
     _schema({'photo': PHOTO, 'doing': {'type': 'string', 'minLength': 8, 'maxLength': 60, 'description': '一句话：在哪里、正在做什么、和什么人或东西有关。例如“坐在台上的椅子里，拿着稿纸和旁边的人对谈”。会写进报告，不写数值，不猜身份、年龄和健康状况'},
              'activity': {'type': 'string', 'enum': list(knowledge.table('activities')), 'description': '最接近的一种：' + '；'.join(f"{k}={v['name']}" for k, v in knowledge.table('activities').items())},
              'looking': {'type': 'string', 'enum': list(LOOKING), 'description': '眼睛看着哪里：' + '；'.join(f'{k}={v}' for k, v in LOOKING.items())},
              'hands': {'type': 'string', 'minLength': 4, 'maxLength': 40, 'description': '两只手在做什么、拿着什么；看不见就说看不见'},
              'legs': {'type': 'string', 'enum': list(LEGS), 'description': '腿怎么放，坐着时特别看有没有跷腿：' + '；'.join(f'{k}={v}' for k, v in LEGS.items())},
              'contact': {'type': 'array', 'minItems': 1, 'maxItems': 4, 'items': {'type': 'string', 'enum': list(CONTACT)}, 'description': '身体靠着、撑着或背着什么：' + '；'.join(f'{k}={v}' for k, v in CONTACT.items())},
              'moment': {'type': 'string', 'enum': ['temporary', 'lasting', 'unclear'], 'description': 'temporary=为了手上的事临时这样，例如拍照、比手势、比赛、看路；lasting=这种姿势通常会保持很久，例如办公、看手机、等车；unclear=看不出'}},
             ['photo', 'doing', 'activity', 'looking', 'hands', 'legs', 'contact', 'moment'])),
    ('set_scene', set_scene, '说明你从照片里看到的姿势、视角和干扰。程序会和点的几何位置核对，然后告诉你这个场景该看哪些指标。',
     _schema({'photo': PHOTO, 'posture': {'type': 'string', 'enum': list(knowledge.table('scenes')['postures'])},
              'view': {'type': 'string', 'enum': ['front', 'back', 'side', 'oblique']},
              'evidence': {'type': 'string', 'minLength': 6, 'description': '你凭照片里的什么这样判断'},
              'facing': {'type': 'string', 'enum': ['image_left', 'image_right', 'camera', 'away', 'unclear'], 'description': '脸和胸口朝哪边；侧面照必填 image_left 或 image_right'},
              'not_visible': {'type': 'array', 'items': {'type': 'string', 'enum': _PARTS}, 'description': '画面里完全看不见的部位（在画面外，或被完全挡住）。只有一侧看不见时写 left_ankle 这样的一侧。只是衣服宽松不要写在这里'},
              'mirrored': {'type': ['boolean', 'null'], 'description': '无法确认请传 null。是否为镜像照片，例如对着镜子拍、文字左右相反'},
              'camera': {'type': 'string', 'enum': ['level', 'tilted', 'unknown'], 'description': '画面里本该竖直或水平的东西（门框、墙角、地平线）是否正；没有参照就写 unknown'},
              'confounders': {'type': 'array', 'items': {'type': 'string', 'enum': _CAUSES}, 'description': '已经看到的干扰；列表里没有的写进 evidence'}}, ['photo', 'posture', 'view', 'evidence'])),
    ('check_posture', check_posture, '从头到脚检查体态：头颈、五官、肩、躯干、腰胯、腿膝。返回哪里歪、往哪边、多明显、可以练什么。站立照必用；坐着和走路的照片会查其中能查的部分。', _schema({'photo': PHOTO}, ['photo'])),
    ('measure', measure, '单独测某个指标，返回结论、数值、误差范围，以及可选的体态建议。不适合当前场景的指标会被拒绝并说明理由。',
     _schema({'photo': PHOTO, 'measures': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 12, 'description': '指标编号，取自 set_scene 返回的列表'}}, ['photo', 'measures'])),
    ('diagnose', diagnose, '查一个指标为什么不准：误差主要来自哪些点、候选原因，并返回这些部位的放大图。',
     _schema({'photo': PHOTO, 'measure': {'type': 'string', 'description': '指标编号'}}, ['photo', 'measure'])),
    ('reject_points', reject_points, '放大图里看到某个点明显标错位置时，作废它；用到它的指标会变成不可用。只是误差圈大、但位置大致正确时不要用。',
     _schema({'photo': PHOTO, 'points': {'type': 'array', 'items': POINT, 'minItems': 1, 'maxItems': 12}, 'reason': {'type': 'string', 'minLength': 6, 'description': '点落在了哪里，真正的部位在哪里或为什么看不见；不要写数值'}}, ['photo', 'points', 'reason'])),
    ('view_region', view_region, '从原图放大看某个部位或某几个点。',
     _schema({'photo': PHOTO, 'points': {'type': 'array', 'items': POINT, 'maxItems': 12}, 'part': {'type': 'string', 'description': '部位编号，例如 hips、shoulders、ears、knees'}}, ['photo'])),
    ('lookup', lookup, '查资料：指标的含义和局限、场景规则、测不准的原因、关键点的位置和难点。',
     _schema({'topic': {'type': 'string', 'description': '编号或中文名，例如 trunk_shift、standing.side、loose_clothing、hips、C11、耳'}}, ['topic'])),
    ('submit_report', submit_report, '提交最终报告。重点是体态和具体建议。程序会检查并填入数字和做法；没通过会列出问题，改好后重新提交。', report.schema()),
]
SPECS = [{'name': n, 'description': d, 'schema': s} for n, _, d, s in TOOLS]
_HANDLERS = {n: (f, s) for n, f, _, s in TOOLS}


def call(session, name, arguments):
    """运行一个工具。参数不对或状态不对时，把原因当作结果返回，让 LLM 自己改。"""
    try:
        if name not in _HANDLERS:
            raise ToolError(f"没有工具 {name}；可用的是 {', '.join(_HANDLERS)}")
        handler, schema = _HANDLERS[name]; arguments = dict(arguments or {})
        errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(arguments), key=lambda e: list(map(str, e.path)))
        if errors:
            raise ToolError('参数不对：' + '；'.join(f"{'.'.join(map(str, e.path)) or '整体'}：{e.message[:200]}" for e in errors[:4]))
        if name == 'measure':
            arguments['measures_'] = arguments.pop('measures')
        result, failed = handler(session, **arguments), False
    except ToolError as e:
        result, failed = Result({'error': str(e)}), True
    session.log('tool', name=name, arguments=arguments if isinstance(arguments, dict) else str(arguments), failed=failed, result=result.data, images=[c for _, c in result.images])
    return result, failed
