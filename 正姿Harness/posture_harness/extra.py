"""Flash 的 37 项之外，为站姿补的两项：整个人歪不歪、胯有没有顶出去。

公式和 Flash 的体态量同一种写法；误差范围由点的 95% 半径传播，再乘上在校准集上求得的系数（knowledge/levels.json 的 extra）。
"""
from __future__ import annotations
import numpy as np

from . import knowledge

ANKLES, HIPS, SHOULDERS = ('C15', 'C16'), ('C11', 'C12'), ('C5', 'C6')
POINTS = {'body_lean': ANKLES + SHOULDERS, 'hip_sway': ANKLES + HIPS + SHOULDERS}
FACE = ('eye_line', 'mouth_line', 'mouth_vs_eye_line', 'eye_width_ratio', 'brow_eye_height_diff', 'nose_offset', 'chin_offset', 'jaw_mirror_diff', 'nose_width_balance')


def value(name, xy):
    """xy：点编号 → 坐标。body_lean 和 trunk_axis 同单位（度，-90 为竖直向上）；hip_sway 为偏离踝—肩连线的距离除以连线长度，正数表示偏向画面右侧。"""
    mid = lambda pair: (np.asarray(xy[pair[0]], float) + np.asarray(xy[pair[1]], float)) / 2; a, s = mid(ANKLES), mid(SHOULDERS); d = s - a; size = float(np.linalg.norm(d)) or 1.0
    if name == 'body_lean':
        return float(np.degrees(np.arctan2(d[1], d[0])))
    h = mid(HIPS) - a
    return float(h[1] * d[0] - h[0] * d[1]) / size / size * (1 if d[1] < 0 else -1)


def effects(name, xy, radius):
    """每个点的误差半径会让结果变多少。"""
    out = {}
    for i in POINTS[name]:
        g = []
        for axis in (0, 1):
            step = np.zeros(2); step[axis] = 0.5; up, down = ({**xy, i: np.asarray(xy[i], float) + k * step} for k in (1, -1)); g.append(value(name, up) - value(name, down))
        out[i] = float(np.hypot(*g)) * radius[i]
    return out


def spread(name, xy, radius):
    return float(np.sqrt(sum(v * v for v in effects(name, xy, radius).values())))


def rows(points):
    """按测量结果的格式返回两项；缺点的误差半径时没有范围。"""
    xy = {q['id']: (q['x'], q['y']) for q in points}; radius = {q['id']: q['radius95_px'] for q in points}; out = []
    for name in POINTS:
        known = all(radius[i] for i in POINTS[name]); k = knowledge.numbers('levels').get('extra', {}).get(name, {}).get('f95', 1.0)
        out.append({'measure': name, 'group': 'trunk', 'unit': 'deg' if name == 'body_lean' else 'ratio', 'value': value(name, xy), 'halfwidth95': spread(name, xy, radius) * k if known else None})
    return out


def head_box(points, size):
    """头和肩的框：第二遍只看这里，脸部的点会准得多。"""
    xy = np.array([(q['x'], q['y']) for q in points if q['id'][0] == 'F' or q['id'] in ('C0', 'C1', 'C2', 'C3', 'C4')]); both = np.vstack([xy, [(q['x'], q['y']) for q in points if q['id'] in SHOULDERS]])
    face = max(float((xy.max(0) - xy.min(0)).max()), 4.0); low = both.min(0) - face * np.array([.15, .5]); high = both.max(0) + face * np.array([.15, .35])
    low = np.clip(low, 0, np.array(size) - 2); high = np.clip(high, low + 2, size)
    return [*map(float, low), *map(float, high - low)]
