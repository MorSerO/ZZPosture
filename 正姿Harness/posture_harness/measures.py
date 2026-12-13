"""把 Flash 的数值变成 LLM 能用的结论：适不适用、读数、能否和误差分开、误差来自哪些点。"""
from __future__ import annotations
import numpy as np

from . import extra, knowledge

STATUS = {'clear_difference': '左右有差异，把握很大', 'likely_difference': '左右很可能有差异', 'possible_difference': '左右可能有一点差异', 'not_distinguishable': '没看出左右差异',
          'outside_range': '偏离常见或建议的范围', 'within_range': '在常见或建议的范围内', 'descriptive': '只作描述', 'not_applicable': '不适用于这个场景', 'unusable': '这张照片上量不了'}
NOTABLE = ('clear_difference', 'likely_difference', 'outside_range')
WORDS = {'ear_shoulder': ('头更靠后', '头更靠前'), 'trunk_axis': ('上身更后仰', '上身更前倾'), 'elbow': ('手肘弯得更紧', '手肘伸得更直'), 'knee': ('膝盖弯得更多', '膝盖伸得更直'),
         'trunk_thigh': ('髋部折得更紧', '髋部更打开'), 'hip_sway': ('胯更靠后', '胯更往前顶'), 'body_lean': ('整个人更往后仰', '整个人更往前倾'), 'knee_ankle_distance_ratio': ('膝盖靠得更近', '膝盖分得更开'), 'heel_stance_ratio': ('站得更窄', '站得更宽')}
PARTS = {'head': ('nose', 'eyes', 'ears', 'head_chain'), 'face': ('face_outline', 'brows', 'nose_detail', 'eye_outline', 'mouth'), 'shoulders': ('shoulders',),
         'elbows': ('elbows',), 'wrists': ('wrists',), 'hips': ('hips',), 'knees': ('knees',), 'ankles': ('ankles',), 'feet': ('big_toes', 'small_toes', 'heels')}
ONE_SIDE = {'elbow': 'elbows', 'wrist': 'wrists', 'knee': 'knees', 'ankle': 'ankles', 'foot': 'feet'}
BODY_PARTS = list(PARTS) + [f'{side}_{part}' for part in ONE_SIDE for side in ('left', 'right')]   # 例如 left_ankle
PERCENT_OF = {'hip_sway': '脚踝到肩的长度', 'trunk_shift': '躯干长度', 'head_offset': '躯干长度', 'head_over_pelvis': '躯干长度', 'knee_offset_left': '髋踝连线长度',
              'knee_offset_right': '髋踝连线长度', 'leg_length_diff': '平均腿长', 'brow_eye_height_diff': '眼线长度', 'nose_offset': '眼线长度',
              'chin_offset': '眼线长度', 'jaw_mirror_diff': '眼线长度', 'nose_width_balance': '鼻宽', 'gpa_midline_offset': '躯干长度',
              'gpa_midline_max_offset': '躯干长度', 'gpa_polyline_bend': '躯干长度'}
FACE_MIN_EYE_PX = 15   # 放大头肩再测一遍之后，测试集上 15 像素以上的误差已经稳定


def part_ids(name):
    """部位名 → 点的编号；left_ankle 只含一侧。"""
    side, _, one = name.partition('_'); parts = knowledge.table('points')['parts']
    if one in ONE_SIDE:
        return [parts[g]['ids'][side == 'right'] for g in PARTS[ONE_SIDE[one]]]
    return [i for g in PARTS[name] for i in parts[g]['ids']]


def hidden_ids(scene):
    return {i for part in scene.get('not_visible', []) for i in part_ids(part)}


def clearer_side(result):
    """四肢的点误差半径之和较小的一侧。斜侧照里另一侧常被挡住。"""
    r = {q['id']: q['radius95_px'] or 0 for q in result['points']}
    left, right = (sum(r[i] for i in ids) for ids in (('C5', 'C7', 'C9', 'C11', 'C13'), ('C6', 'C8', 'C10', 'C12', 'C14')))
    return 'left' if left <= right else 'right'


def position_facts(scene, result):
    """侧面照里四肢谁在前谁在后，由坐标算出，免得 LLM 看反。"""
    facing = {'image_right': 1, 'image_left': -1}.get(scene.get('facing')); near = near_side(scene)
    if scene['view'] != 'side' or not facing:
        return []
    q = {p['id']: p for p in result['points']}; hidden = hidden_ids(scene); word = lambda i: _swap('左', scene.get('mirrored')) if i else _swap('右', scene.get('mirrored'))
    out = [f"靠近镜头的是本人{word(near == 'left')}侧（叠加图里的{'蓝' if near == 'left' else '橙'}色点）"]
    for part, a, b in (('手腕', 'C9', 'C10'), ('膝', 'C13', 'C14'), ('脚踝', 'C15', 'C16')):
        if {a, b} & hidden or not q[a]['radius95_px']:
            continue
        gap = (q[a]['x'] - q[b]['x']) * facing
        if abs(gap) > q[a]['radius95_px'] + q[b]['radius95_px']:
            out.append(f"{word(gap > 0)}{part}在前，{word(gap < 0)}{part}在后")
    leg = front_leg(scene, result)
    return out + ([leg['text']] if leg else [])


def front_leg(scene, result):
    """走跑侧面照里前面那条腿的样子，由坐标算出：小腿往哪边斜、膝盖弯不弯。分不清前后时返回 None。"""
    facing = {'image_right': 1, 'image_left': -1}.get(scene.get('facing'))
    if scene['view'] != 'side' or scene['posture'] not in ('running', 'walking') or not facing:
        return None
    q = {p['id']: p for p in result['points']}; legs = (('C11', 'C13', 'C15'), ('C12', 'C14', 'C16')); a, b = q['C15'], q['C16']
    if {'C13', 'C14', 'C15', 'C16'} & hidden_ids(scene) or not a['radius95_px'] or not b['radius95_px'] or abs(a['x'] - b['x']) <= a['radius95_px'] + b['radius95_px']:
        return None
    left = (a['x'] - b['x']) * facing > 0; hip, knee, ankle = (np.array([q[i]['x'], q[i]['y']]) for i in legs[0 if left else 1]); shin = ankle - knee; thigh = hip - knee
    size = float(np.linalg.norm(shin) * np.linalg.norm(thigh)) or 1.0; angle = float(np.degrees(np.arccos(np.clip(shin @ thigh / size, -1, 1)))); lean = float(shin[0]) * facing / (float(np.linalg.norm(shin)) or 1.0)
    text = f"前面那条腿是本人{_swap('左' if left else '右', scene.get('mirrored'))}腿：小腿{'往前伸' if lean > 0.2 else '往后收' if lean < -0.2 else '接近竖直'}，膝盖{'接近伸直' if angle > 155 else '弯着'}"
    return {'shin_forward': lean > 0.2, 'straight': angle > 155, 'reaching': lean > 0.2 and angle > 145, 'text': text}


def near_side(scene):
    """侧面照里靠近镜头的一侧（按模型的左右；人朝画面左时是左侧）。"""
    return {'image_left': 'left', 'image_right': 'right'}.get(scene.get('facing'))


def scene_key(scene):
    return f"{scene['posture']}.{scene['view']}"


def plan(scene):
    """这个场景的优先指标和可选指标，已把 _near 换成具体一侧。"""
    rule = knowledge.table('scenes')['scenes'][scene_key(scene)]; near = near_side(scene); clear = scene.get('clear_side')

    def expand(names):
        out = []
        for n in names:
            stem, _, which = n.rpartition('_'); side = {'near': near, 'clear': clear}.get(which)
            out += [n] if which not in ('near', 'clear') else [f'{stem}_{side}'] if side else [f'{stem}_left', f'{stem}_right']
        return out
    return {'primary': expand(rule['primary']), 'optional': expand(rule['optional']), 'experimental': expand(rule.get('experimental', [])), 'symmetry': rule['symmetry'], 'note': rule['note']}


def _wrap(x, period):
    return (x + period / 2) % period - period / 2


def points_of(posture, name):
    """这个指标用到的点的编号和序号。"""
    if name in extra.POINTS:
        return [(posture._IDS[i], i) for i in extra.POINTS[name]]
    m = next(m for m in posture._R if m['name'] == name); ids = posture._all_ids(m)
    return [(i, next(k for k, v in posture._IDS.items() if v == i)) for i in ids]


def _swap(word, mirrored):
    return {'左': '右', '右': '左'}[word] if mirrored else word


def _screen_side(right, scene):
    """画面左右换成本人左右；只有正面和背面能换。"""
    if scene['view'] in ('front', 'back'):
        own = ('左' if right else '右') if scene['view'] == 'front' else ('右' if right else '左')
        return f"本人{_swap(own, scene.get('mirrored'))}侧"
    return '画面右侧' if right else '画面左侧'


def read(name, value, scene, points):
    """内部数值 → (读数, 方向说明)。读数以参照值为 0 点或以 180° 为伸直，和误差范围同单位。"""
    info = knowledge.table('measures')[name]; sense = info['sense']; mirrored = scene.get('mirrored')
    if sense in ('lower_side', 'relative_lower_side'):
        v = _wrap(value, 180); side = _screen_side(v > 0, scene)
        return abs(v), f"{side}较低" if sense == 'lower_side' else f"以{'髋线' if 'hip' in name else '眼线'}为准，{side}较低"
    if sense == 'tilt':
        v = _wrap(value + 90, 360)   # 0 表示竖直向上，正数表示向画面右边倾
        if scene['view'] in ('front', 'back'):
            return abs(v), f"上端偏向{_screen_side(v > 0, scene)}"
        facing = {'image_right': 1, 'image_left': -1}.get(scene.get('facing'))
        return abs(v), f"上端{'向前' if v * facing > 0 else '向后'}倾" if facing else f"上端偏向画面{'右' if v > 0 else '左'}侧"
    if sense in ('toward_right_body', 'toward_left_body'):
        own = '右' if (value > 0) == (sense == 'toward_right_body') else '左'
        return abs(value) * 100, f"偏向本人{_swap(own, mirrored)}侧"
    if sense in ('left_larger', 'right_larger'):
        own = '左' if (value > 0) == (sense == 'left_larger') else '右'
        return abs(value) * 100, f"本人{_swap(own, mirrored)}侧较大"
    if sense == 'sway':
        facing = {'image_right': 1, 'image_left': -1}.get(scene.get('facing'))
        if scene['view'] == 'side':
            return abs(value) * 100, f"胯偏{'前' if value * facing > 0 else '后'}" if facing else ''
        return abs(value) * 100, f'胯偏向{_screen_side(value > 0, scene)}'
    if sense == 'inward' and scene['view'] == 'side':
        return abs(value) * 100, '膝盖弯着' if knee_forward(name, scene, points) > 0 else '膝盖往后顶'
    if sense == 'inward':
        a, b, k, o = (points[i] for i in (('C11', 'C15', 'C13', 'C12') if name.endswith('left') else ('C12', 'C16', 'C14', 'C11')))
        u = (b - a) / max(np.linalg.norm(b - a), 1e-6); n = (k - a) - (k - a) @ u * u
        return abs(value) * 100, '膝偏向内侧' if n @ (o - a) > 0 else '膝偏向外侧'
    if sense == 'size':
        return abs(value) * 100, ''
    return value, ''


def knee_forward(name, scene, points):
    """侧面照里膝盖在髋踝连线前面为正、后面为负。"""
    a, b, k = (np.asarray(points[i], float) for i in (('C11', 'C15', 'C13') if name.endswith('left') else ('C12', 'C16', 'C14'))); u = (b - a) / max(np.linalg.norm(b - a), 1e-6); n = (k - a) - (k - a) @ u * u
    return float(n[0]) * {'image_right': 1, 'image_left': -1}.get(scene.get('facing'), 0)


def one_side(name):
    """左右两侧的同一指标合在一起比较：ear_shoulder_left → ear_shoulder。"""
    return name.rsplit('_', 1)[0] if name.endswith(('_left', '_right')) else name


def signed(name, value, reading, scene, points=None):
    """和别人比较用的数：侧面的倾斜以向前为正；左右对称类只比大小，不分左右；其余就是读数。"""
    sense = knowledge.table('measures')[name]['sense']
    if sense == 'tilt' and scene['view'] == 'side':
        facing = {'image_right': 1, 'image_left': -1}.get(scene.get('facing'))
        return _wrap(value + 90, 360) * facing if facing else None
    if sense in ('sway', 'inward') and scene['view'] == 'side':   # 向前为正
        facing = {'image_right': 1, 'image_left': -1}.get(scene.get('facing'))
        return None if not facing else value * 100 * facing if sense == 'sway' else reading * (1 if knee_forward(name, scene, points) > 0 else -1)
    return reading


def unit_of(name):
    info = knowledge.table('measures')[name]
    return '%' if name in PERCENT_OF else '倍' if info['sense'] == 'ratio' else '°'


def number(x, unit):
    return f'{x:.2f} 倍' if unit == '倍' else f'{x:.1f}{unit}'


def _group(scene):
    return f"view:{scene['view']}"


# 和同类照片里的人比时，哪个方向值得提：站得比别人直、步子比别人大都不算问题
WORTH = {'ear_shoulder': {'standing': (True,), 'sitting': (True,), 'walking': (True,), 'running': (True,)}, 'trunk_axis': {'standing': (True, False), 'walking': (True, False)},
         'knee': {'standing': (False,)}, 'trunk_thigh': {'standing': (False,), 'walking': (False,)}}


def share_of_people(name, scene, value):
    """同类照片里有百分之几的人数值比它小；没有统计时返回 None。"""
    row = knowledge.numbers('reference')['scenes'].get(scene_key(scene), {}).get(one_side(name))
    return float(np.interp(value, row['quantiles'], [5, 10, 25, 50, 75, 90, 95])) if row else None


def verdict(name, scene, value, h80, h50):
    """和建议范围或同类照片里的人比。返回 (状态, 说明, 事实)；没有可比的就返回 None。"""
    key, one = scene_key(scene), one_side(name); below, above = WORDS.get(one, ('偏小', '偏大')); tilt = knowledge.table('measures')[name]['sense'] == 'tilt'
    fact = lambda up: ('forward' if up else 'backward') if tilt else ('above' if up else 'below')
    target = knowledge.table('scenes')['targets'].get(key, {}).get(one)
    if target:
        low, high = target['low'], target['high']
        for up, gap in ((True, value - high), (False, low - value)):
            if gap > h50:
                return 'outside_range', f"{'很可能' if gap > h80 else '可能'}{above if up else below}，建议是{target['text']}", fact(up)
        return 'within_range', f"{'符合' if low <= value <= high else '接近'}建议：{target['text']}", None
    row = knowledge.numbers('reference')['scenes'].get(key, {}).get(one)
    if not row:
        return None
    q = row['quantiles']; share = share_of_people(name, scene, value)
    if tilt and scene['view'] != 'side':   # 正面看只有倾斜大小，没有前后
        above, fact = '身体倾斜更大', lambda up: None
    for up, beyond, ok in ((True, share >= 90, value - h50 > q[3]), (False, share <= 10, value + h50 < q[3])):
        if beyond and ok:
            if up not in WORTH.get(one, {}).get(scene['posture'], ()) or (tilt and scene['view'] != 'side' and not up):
                return None
            return 'outside_range', f"{above if up else below}，超过同类照片里约 {90 if (share if up else 100 - share) < 95 else 95}% 的人", fact(up)
    return 'within_range', '在同类照片的常见范围内', None


def width_rank(name, halfwidth, scene):
    """这个范围在测试集同视角的人里算窄、一般还是宽。"""
    groups = knowledge.evidence()['measures'].get(name, {}).get('groups', {}); row = groups.get(_group(scene)) or groups.get('all')
    if not row:
        return None
    q = row['halfwidth_quantiles']
    return 'narrow' if halfwidth <= q[1] else 'typical' if halfwidth <= q[3] else 'wide'


def edge_points(scene, result, size):
    """紧贴画面边缘的身体点。部位没拍进去时，模型常把点放在边缘上，而且把握很高，所以要请 LLM 看一眼。"""
    W, H = size; near = 0.02 * max(W, H); hidden = hidden_ids(scene); out = {}
    for q in result['points']:
        part = knowledge.part_of(q['id'])['part']
        if q['id'][0] == 'C' and q['id'] not in hidden and min(q['x'], q['y'], W - q['x'], H - q['y']) < near:
            out.setdefault(next(k for k, v in PARTS.items() if part in v), []).append(knowledge.point_name(q['id']))
    return out


def doubtful_hidden(scene, result, size):
    """LLM 说看不见、模型却很有把握而且离边缘很远的点。两边有一个错了，请 LLM 放大看。"""
    W, H = size; far = 0.04 * max(W, H)
    return [knowledge.point_name(q['id']) for q in result['points'] if q['id'] in hidden_ids(scene) and q['id'][0] == 'C'
            and (q['probability_within_tolerance'] or 0) >= 0.8 and min(q['x'], q['y'], W - q['x'], H - q['y']) > far]


def overlapping_pair(name, result, posture):
    """指标是否靠一对左右点的连线定方向，而这对点在画面里几乎重合。两点取中点的指标不受影响。"""
    if name in extra.POINTS:
        return None
    m = next(m for m in posture._R if m['name'] == name)
    if m['kind'] == 'chain_diff':
        return None
    pts = {q['index']: q for q in result['points']}; names = {v: k for k, v in posture._IDS.items()}
    for a, b in m['segments']:
        if len(m['ids'][a]) == len(m['ids'][b]) == 1:
            p, q = pts[m['ids'][a][0]], pts[m['ids'][b][0]]
            if p['radius95_px'] and np.hypot(p['x'] - q['x'], p['y'] - q['y']) < p['radius95_px'] + q['radius95_px']:
                return knowledge.point_name(names[p['index']]), knowledge.point_name(names[q['index']])
    return None


def block_reason(name, scene, result, size, posture):
    """返回 (状态, 理由)；可以使用时返回 None。"""
    p = plan(scene)
    if name not in p['primary'] + p['optional'] + p['experimental']:
        view, pose = knowledge.table('scenes')['views'][scene['view']]['name'], knowledge.table('scenes')['postures'][scene['posture']]['name']
        return 'not_applicable', f"{pose}{view}照不看这个指标。{p['note']}"
    xy = {q['id']: (q['x'], q['y']) for q in result['points']}; hidden = hidden_ids(scene)
    used = [pid for _, pid in points_of(posture, name)]
    lost = sorted({knowledge.point_name(i) for i in used if i in hidden})
    if lost:
        return 'unusable', f"照片里看不见：{'、'.join(lost)}"
    wrong = {knowledge.point_name(i): why for i, why in scene.get('rejected', {}).items() if i in used}
    if wrong:
        return 'unusable', '看图发现点标错了位置：' + '；'.join(f'{n}（{why}）' for n, why in wrong.items())
    W, H = size; out = sorted({knowledge.point_name(i) for i in used if not (0 <= xy[i][0] < W and 0 <= xy[i][1] < H)})
    if out:
        return 'unusable', f"这些点落在画面外，没有依据：{'、'.join(out)}"
    if name in ('eye_line', 'mouth_line', 'mouth_vs_eye_line', 'eye_width_ratio', 'brow_eye_height_diff', 'nose_offset', 'chin_offset', 'jaw_mirror_diff', 'nose_width_balance'):
        eye = float(np.hypot(xy['F36'][0] - xy['F45'][0], xy['F36'][1] - xy['F45'][1]))
        if eye < FACE_MIN_EYE_PX:
            return 'unusable', f'脸太小（两外眼角只隔 {eye:.0f} 像素），面部指标需要近照'
    return None


def from_activity(m, about):
    """测出的偏差可能来自当时在做的事时，返回原因；没有偏差或没有关系就返回 None。"""
    if not about or not m.get('fact') and not (m.get('status') in NOTABLE):
        return None
    return knowledge.table('activities')[about['activity']].get('explains', {}).get(one_side(m['measure']))


def turned(scene, points):
    """说是侧面，但肩宽超过躯干长的 0.35 倍：身体朝镜头转了一些。同类照片的统计也只收了 0.35 倍以内的侧面照。"""
    trunk = np.linalg.norm((points['C5'] + points['C6'] - points['C11'] - points['C12']) / 2) or 1.0
    return scene['view'] == 'side' and np.linalg.norm(points['C5'] - points['C6']) / trunk > 0.35


def evaluate(name, scene, result, size, posture):
    """一个指标的完整结论。所有给用户看的数字都从这里来。"""
    info = knowledge.table('measures')[name]; row = next(m for m in result['measures'] if m['measure'] == name)
    out = {'measure': name, 'name': info['name'], 'what': info['what']}
    blocked = block_reason(name, scene, result, size, posture)
    if not blocked and row['value'] is None:
        blocked = ('unusable', '相关的点在画面里离得太近，算不出可靠的方向')
    if blocked:
        return {**out, 'status': blocked[0], 'status_text': STATUS[blocked[0]], 'reason': blocked[1]}
    points = {q['id']: np.array([q['x'], q['y']]) for q in result['points']}; unit = unit_of(name); scale = 100 if unit == '%' else 1
    value, direction = read(name, row['value'], scene, points); hw = None if row['halfwidth95'] is None else row['halfwidth95'] * scale
    level = knowledge.numbers('levels')['measures'].get(name, {'f80': 1.0, 'f50': 1.0}); side = knowledge.numbers('levels').get('extra', {}).get(name, {}).get('side_view')
    if side and scene['view'] == 'side' and hw is not None:   # 侧面照里这两项的误差更大，单独校准
        hw, level = hw * side['f95'] / knowledge.numbers('levels')['extra'][name]['f95'], side
    h80, h50 = (None, None) if hw is None else (hw * level['f80'], hw * level['f50'])
    zero = info.get('zero'); symmetric = plan(scene)['symmetry'] and zero is not None and scene['view'] in info.get('zero_views', ('front', 'back'))
    base = 1.0 if zero == 1 else 0.0; caveats = []
    if hw is None:
        status = 'descriptive'; direction = ''; caveats.append('没有误差范围，只能参考，方向也不能当结论')
    elif not symmetric:
        status = 'descriptive'
    else:
        status = 'clear_difference' if abs(value - base) > hw else 'likely_difference' if abs(value - base) > h80 else 'possible_difference' if abs(value - base) > h50 else 'not_distinguishable'
    if info['camera'] and scene.get('camera') == 'tilted':
        status = 'descriptive'; caveats.append('照片里能看出手机拍歪了，所以这个数不能当作身体本身的倾斜')
    elif info['camera'] and scene.get('camera') != 'level':
        caveats.append('手机拍歪多少，这个数就会偏多少；误差范围不包含这一项')
    askew = one_side(name) == 'ear_shoulder' and turned(scene, points)
    if askew:
        caveats.append('身体朝镜头转了一些，近侧的肩会显得更靠后、头显得更靠前，所以不和别人比')
    whole = direction
    if status == 'not_distinguishable':
        direction = ''   # 方向也分辨不出，不给出来以免被当成结论
    elif direction and hw is not None and abs(value - base) <= (h50 if status == 'possible_difference' else h80):
        direction = '偏向哪边分辨不出'
    text = number(value, unit) + (f'（±{number(h80, unit)}，八成把握）' if hw is not None else '（无误差范围）')
    compare = signed(name, row['value'], value, scene, points); fact = 'difference' if status in NOTABLE else None; comment = STATUS[status]; common = False
    if fact and compare is not None:
        share = share_of_people(name, scene, compare)
        if share is not None and share < 75:   # 人人都有一点不对称，常见的幅度不当成问题
            common, fact = True, None; comment += '，但这个幅度很常见'
        elif share is not None and share >= 90:
            comment += '，幅度比约 90% 的人大'
    if compare is not None:
        out['signed'] = round(float(compare), 3)
        if status == 'descriptive' and hw is not None and not askew and not (info['camera'] and scene.get('camera') == 'tilted'):
            found = verdict(name, scene, compare, h80, h50)
            if found:
                status, comment, fact = found
    out |= {'value': round(value, 3 if unit == '倍' else 2), 'unit': unit, 'range95': None if hw is None else round(hw, 3 if unit == '倍' else 2),
            'range80': None if hw is None else round(h80, 3 if unit == '倍' else 2), 'range50': None if hw is None else round(h50, 3 if unit == '倍' else 2), 'raw_direction': whole, 'percent_of': PERCENT_OF.get(name), 'text': text, 'direction': direction, 'status': status,
            'status_text': STATUS[status], 'verdict': comment, 'fact': fact, 'common': common,
            'range_width': None if hw is None else width_rank(name, row['halfwidth95'], scene),
            'can_also_change_it': info['besides'], 'limits': info['limits'], 'caveats': caveats, 'askew': bool(askew), 'tilted_camera': bool(info['camera'] and scene.get('camera') == 'tilted')}
    if status == 'not_distinguishable':
        out['meaning'] = f'小于约 {number(h80, unit)} 的差异这张照片看不出来'
    return out


def error_sources(name, result, posture):
    """每个点占指标误差的比例（|导数|×95% 半径 的平方，按各点独立近似）。"""
    import torch
    if name in extra.POINTS:
        points = {q['id']: q for q in result['points']}; push = extra.effects(name, {i: (q['x'], q['y']) for i, q in points.items()}, {i: q['radius95_px'] or 0 for i, q in points.items()}); total = sum(v * v for v in push.values()) or 1.0
        return sorted(({'point': i, 'name': knowledge.point_name(i), 'probability_within_tolerance': points[i]['probability_within_tolerance'] and round(points[i]['probability_within_tolerance'], 2), 'radius95_px': points[i]['radius95_px'] and round(points[i]['radius95_px'], 1), 'share': round(v * v / total, 2)} for i, v in push.items()), key=lambda x: -x['share'])
    k = posture.NAMES.index(name); xy = torch.tensor([[q['x'], q['y']] for q in result['points']], dtype=torch.float64)[None].requires_grad_(True)
    grad, = torch.autograd.grad(posture.compute(xy)[0, k], xy); size = torch.nan_to_num(grad[0]).norm(dim=-1).numpy()
    rows = []
    for i, pid in points_of(posture, name):
        q = result['points'][i]; r = q['radius95_px']
        rows.append({'point': pid, 'name': knowledge.point_name(pid), 'probability_within_tolerance': None if r is None else round(q['probability_within_tolerance'], 2),
                     'radius95_px': None if r is None else round(r, 1), 'effect': None if r is None else float(size[i] * r)})
    total = sum(x['effect'] ** 2 for x in rows if x['effect'] is not None)
    for x in rows:
        e = x.pop('effect'); x['share'] = None if e is None or total <= 0 else round(e ** 2 / total, 2)
    return sorted(rows, key=lambda x: -(x['share'] or 0))


def candidate_causes(name, scene, result, quality, sources, posture):
    """先按客观信号排，再补上这些部位的常见原因。只是提示 LLM 去看什么，不是结论。"""
    out = {}; main = [s for s in sources if (s['share'] or 0) >= 0.2] or sources[:2]; person = quality['person_height_px']

    def add(key, why):
        out.setdefault(key, why)
    if person < 250:
        add('person_too_small', f'人物高度约 {person} 像素')
    if quality['sharpness'] < 60:
        add('blurry', '人物区域清晰度偏低')
    if quality['brightness'] < 60 or quality['brightness'] > 200:
        add('bad_light', '人物区域过暗或过亮')
    W, H = quality['photo_size']; xy = {q['id']: (q['x'], q['y']) for q in result['points']}
    for s in main:
        x, y = xy[s['point']]
        if min(x, y, W - x, H - y) < 0.02 * max(W, H):
            add('out_of_frame', f"{s['name']}离画面边缘很近")
    pts = {i: np.array(v) for i, v in xy.items()}; pair = overlapping_pair(name, result, posture)
    if pair:
        add('short_distance', f"{'和'.join(pair)}在画面里的距离小于两点误差半径之和")
    if (pts['C5'][0] - pts['C6'][0]) * (pts['C11'][0] - pts['C12'][0]) < 0 and scene['view'] in ('front', 'back'):
        add('left_right_confusion', '肩和髋的左右顺序相反')
    if scene['view'] == 'oblique':
        add('body_turned', '你判断为斜侧')
    for s in main:
        for key in knowledge.part_of(s['point'])['causes']:
            add(key, f"{s['name']}的常见原因")
    return [{**knowledge.cause(k), 'signal': why} for k, why in out.items()]
