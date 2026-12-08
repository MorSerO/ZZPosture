"""Posture measures computed from the 69 points, usable both as a training loss and as an evaluation.

Definitions follow output/research/体态几何指标清单与69点候选方案.md. They are 2D image-plane quantities, not clinical
measurements. Every measure is invariant to rotation, uniform scaling and translation of the crop, or (for line,
vector) its prediction-minus-label difference is, so training can compare them in crop coordinates. The horizontal
flip used in augmentation changes prediction and label in the same way.

Each argument is a list of point ids; several ids mean their mean point. Kinds:
  line          direction of A->B modulo 180 deg
  vector        direction of A->B modulo 360 deg
  relline       angle between line A->B and line C->D, modulo 180 deg (camera roll cancels)
  joint         angle at B between A and C
  pair          angle between vectors A->B and C->D
  offset        signed offset of P from O along the unit axis A->B, divided by |S1-S2|
  normal        signed distance of P from the line A->B, divided by |A-B|
  normal_diff   [normal offset of P1 from O1 minus that of P2 from O2], both measured across axis A->B, divided by |A-B|
  ratio         |A-B| / |C-D|
  balance       (|A-B| - |C-B|) / (|A-B| + |C-B|)
  chain_diff    (length of chain 1 - length of chain 2) / their mean, each chain a list of points
  mirror        mean distance between each left point reflected across the midline (through O, perpendicular to A->B)
                and its right partner, divided by |A-B|
  midline_mean  mean signed distance of the inner chain points from the line first->last, divided by its length
  midline_max   largest absolute such distance (evaluation only)
  bend          polyline length / straight length - 1
"""
from __future__ import annotations
import math
import torch
from torch.nn import functional as F

from .common import ROOT, read_json

_IDS = {p['id']: p['target_index'] for p in read_json(ROOT / 'schemas/target69.json')['points']}
ANGLE_KINDS = ('line', 'vector', 'relline', 'joint', 'pair')

_GPA = [['G0'], ['G1'], ['G2'], ['G3'], ['G4'], ['G5']]
_LEFT_EYE = ['F36', 'F37', 'F38', 'F39', 'F40', 'F41']
_RIGHT_EYE = ['F42', 'F43', 'F44', 'F45', 'F46', 'F47']


def M(name, group, kind, args, segments, train=True, scale=None):
    """segments: pairs of argument positions whose distance must be meaningful in the label (gating)."""
    return {'name': name, 'group': group, 'kind': kind, 'args': args, 'segments': segments, 'train': train, 'scale': scale}


MEASURES = [
    # --- face (F01, F02, F04, F05, F06, F07, F08, F09) ---
    M('eye_line', 'face', 'line', [['F36'], ['F45']], [(0, 1)]),
    M('mouth_line', 'face', 'line', [['F48'], ['F54']], [(0, 1)]),
    M('mouth_vs_eye_line', 'face', 'relline', [['F48'], ['F54'], ['F36'], ['F45']], [(0, 1), (2, 3)]),
    M('eye_width_ratio', 'face', 'ratio', [['F36'], ['F39'], ['F42'], ['F45']], [(0, 1), (2, 3)], scale=0.1),
    M('brow_eye_height_diff', 'face', 'normal_diff', [['F17', 'F21'], _LEFT_EYE, ['F22', 'F26'], _RIGHT_EYE, ['F36'], ['F45']], [(4, 5)]),
    M('nose_offset', 'face', 'offset', [['F30'], ['F36', 'F45'], ['F36'], ['F45'], ['F36'], ['F45']], [(2, 3)]),
    M('chin_offset', 'face', 'offset', [['F8'], ['F36', 'F45'], ['F36'], ['F45'], ['F36'], ['F45']], [(2, 3)]),
    M('jaw_mirror_diff', 'face', 'mirror', [['F36', 'F45'], ['F36'], ['F45'], ['F0'], ['F16'], ['F4'], ['F12']], [(1, 2)]),
    M('nose_width_balance', 'face', 'balance', [['F31'], ['F33'], ['F35']], [(0, 1), (2, 1)]),
    # --- head, shoulders, trunk; the scoliosis-screening related asymmetries (T01-T09 and trunk shift) ---
    M('shoulder_line', 'trunk', 'line', [['C5'], ['C6']], [(0, 1)]),
    M('shoulder_vs_hip_line', 'trunk', 'relline', [['C5'], ['C6'], ['C11'], ['C12']], [(0, 1), (2, 3)]),
    M('trunk_axis', 'trunk', 'vector', [['C11', 'C12'], ['C5', 'C6']], [(0, 1)]),
    M('trunk_shift', 'trunk', 'offset', [['C5', 'C6'], ['C11', 'C12'], ['C11'], ['C12'], ['C5', 'C6'], ['C11', 'C12']], [(2, 3), (4, 5)]),
    M('head_offset', 'trunk', 'offset', [['C1', 'C2'], ['C5', 'C6'], ['C5'], ['C6'], ['C5', 'C6'], ['C11', 'C12']], [(2, 3), (4, 5)]),
    M('head_over_pelvis', 'trunk', 'offset', [['C1', 'C2'], ['C11', 'C12'], ['C11'], ['C12'], ['C5', 'C6'], ['C11', 'C12']], [(2, 3), (4, 5)]),
    M('ear_shoulder_left', 'trunk', 'vector', [['C5'], ['C3']], [(0, 1)]),
    M('ear_shoulder_right', 'trunk', 'vector', [['C6'], ['C4']], [(0, 1)]),
    M('gpa_trunk_axis', 'trunk', 'vector', [['G0'], ['G5']], [(0, 1)]),
    M('gpa_head_vs_upper_trunk', 'trunk', 'pair', [['G6'], ['G7'], ['G4'], ['G5']], [(0, 1), (2, 3)]),
    M('gpa_trunk_bend', 'trunk', 'pair', [['G0'], ['G2'], ['G4'], ['G5']], [(0, 1), (2, 3)]),
    M('gpa_midline_offset', 'trunk', 'midline_mean', _GPA, [(0, 5)]),
    M('gpa_midline_max_offset', 'trunk', 'midline_max', _GPA, [(0, 5)], train=False),
    M('gpa_polyline_bend', 'trunk', 'bend', _GPA, [(0, 5)], scale=0.02),
    # --- hips and legs (L01-L06) ---
    M('hip_line', 'hip_leg', 'line', [['C11'], ['C12']], [(0, 1)]),
    M('knee_left', 'hip_leg', 'joint', [['C11'], ['C13'], ['C15']], [(0, 1), (1, 2)]),
    M('knee_right', 'hip_leg', 'joint', [['C12'], ['C14'], ['C16']], [(0, 1), (1, 2)]),
    M('knee_offset_left', 'hip_leg', 'normal', [['C13'], ['C11'], ['C15']], [(1, 2)]),
    M('knee_offset_right', 'hip_leg', 'normal', [['C14'], ['C12'], ['C16']], [(1, 2)]),
    M('knee_ankle_distance_ratio', 'hip_leg', 'ratio', [['C13'], ['C14'], ['C15'], ['C16']], [(2, 3)], scale=0.1),
    M('leg_length_diff', 'hip_leg', 'chain_diff', [[['C11'], ['C13'], ['C15']], [['C12'], ['C14'], ['C16']]], []),
    M('trunk_thigh_left', 'hip_leg', 'joint', [['C5'], ['C11'], ['C13']], [(0, 1), (1, 2)]),
    M('trunk_thigh_right', 'hip_leg', 'joint', [['C6'], ['C12'], ['C14']], [(0, 1), (1, 2)]),
    # --- feet (P01, P03) ---
    M('shank_foot_left', 'foot', 'pair', [['C15'], ['C13'], ['W19'], ['W17']], [(0, 1), (2, 3)]),
    M('shank_foot_right', 'foot', 'pair', [['C16'], ['C14'], ['W22'], ['W20']], [(0, 1), (2, 3)]),
    M('heel_stance_ratio', 'foot', 'ratio', [['W19'], ['W22'], ['C11'], ['C12']], [(2, 3)], scale=0.1),
    # --- arms (A01) ---
    M('elbow_left', 'arm', 'joint', [['C5'], ['C7'], ['C9']], [(0, 1), (1, 2)]),
    M('elbow_right', 'arm', 'joint', [['C6'], ['C8'], ['C10']], [(0, 1), (1, 2)]),
]
NAMES = [m['name'] for m in MEASURES]
GROUP_NAMES = ('face', 'trunk', 'hip_leg', 'foot', 'arm')


def _ids(args):
    if args and isinstance(args[0], list) and args[0] and isinstance(args[0][0], list):   # chain_diff: list of chains
        return [[[_IDS[i] for i in g] for g in chain] for chain in args]
    return [[_IDS[i] for i in g] for g in args]


_R = [dict(m, ids=_ids(m['args'])) for m in MEASURES]


def _pt(xy, ids):
    return xy[..., ids, :].mean(-2)


def _norm(v):
    return torch.linalg.vector_norm(v, dim=-1)


def _unit(v):
    return v / _norm(v).clamp_min(1e-6)[..., None]


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _angle(v):
    return torch.atan2(v[..., 1], v[..., 0])


def _between(u, v):
    return torch.atan2(_cross(u, v).abs(), (u * v).sum(-1))


def _wrap(x, period):
    return torch.remainder(x + period / 2, period) - period / 2


def _chain_length(xy, chain):
    pts = [_pt(xy, g) for g in chain]
    return sum(_norm(b - a) for a, b in zip(pts, pts[1:]))


def _midline_distances(xy, ids):
    pts = [_pt(xy, g) for g in ids]
    a, b = pts[0], pts[-1]; length = _norm(b - a).clamp_min(1e-6); u = _unit(b - a)
    return torch.stack([_cross(u, p - a) for p in pts[1:-1]], -1) / length[..., None], pts, length


def _value(xy, m):
    kind, g = m['kind'], m['ids']
    if kind == 'chain_diff':
        a, b = _chain_length(xy, g[0]), _chain_length(xy, g[1])
        return (a - b) / ((a + b) / 2).clamp_min(1e-6)
    if kind in ('midline_mean', 'midline_max', 'bend'):
        d, pts, length = _midline_distances(xy, g)
        if kind == 'midline_mean':
            return d.mean(-1)
        if kind == 'midline_max':
            return d.abs().amax(-1)
        return sum(_norm(q - p) for p, q in zip(pts, pts[1:])) / length - 1
    p = [_pt(xy, ids) for ids in g]
    if kind in ('line', 'vector'):
        return _angle(p[1] - p[0])
    if kind == 'relline':
        return _wrap(_angle(p[1] - p[0]) - _angle(p[3] - p[2]), math.pi)
    if kind == 'joint':
        return _between(p[0] - p[1], p[2] - p[1])
    if kind == 'pair':
        return _between(p[1] - p[0], p[3] - p[2])
    if kind == 'offset':
        return ((p[0] - p[1]) * _unit(p[3] - p[2])).sum(-1) / _norm(p[4] - p[5]).clamp_min(1e-6)
    if kind == 'normal':
        return _cross(_unit(p[2] - p[1]), p[0] - p[1]) / _norm(p[2] - p[1]).clamp_min(1e-6)
    if kind == 'normal_diff':
        u = _unit(p[5] - p[4])
        return (_cross(u, p[0] - p[1]) - _cross(u, p[2] - p[3])) / _norm(p[5] - p[4]).clamp_min(1e-6)
    if kind == 'ratio':
        return _norm(p[1] - p[0]) / _norm(p[3] - p[2]).clamp_min(1e-6)
    if kind == 'balance':
        a, c = _norm(p[0] - p[1]), _norm(p[2] - p[1])
        return (a - c) / (a + c).clamp_min(1e-6)
    if kind == 'mirror':
        o = p[0]; v = _unit(torch.stack([-(p[2] - p[1])[..., 1], (p[2] - p[1])[..., 0]], -1))   # midline direction
        def reflect(q):
            r = q - o
            return o + 2 * (r * v).sum(-1, keepdim=True) * v - r
        pairs = [(p[k], p[k + 1]) for k in range(3, len(p), 2)]
        return torch.stack([_norm(reflect(a) - b) for a, b in pairs], -1).mean(-1) / _norm(p[2] - p[1]).clamp_min(1e-6)
    raise ValueError('Unknown measure kind ' + kind)


def compute(xy):
    """xy (..., 69, 2) -> measures (..., M). Angles in radians, others as ratios."""
    return torch.stack([_value(xy, m) for m in _R], -1)


def difference(pred, target):
    """Signed prediction-minus-label difference with the right wrap-around for each kind."""
    d = pred - target; cols = []
    for k, m in enumerate(_R):
        x = d[..., k]
        if m['kind'] in ('line', 'relline'):
            x = _wrap(x, math.pi)
        elif m['kind'] == 'vector':
            x = _wrap(x, 2 * math.pi)
        cols.append(x)
    return torch.stack(cols, -1)


def _all_ids(m):
    if m['kind'] == 'chain_diff':
        return sorted({i for chain in m['ids'] for g in chain for i in g})
    return sorted({i for g in m['ids'] for i in g})


def valid(xy, weights, min_segment):
    """Which measures the labels support: every point labelled (weight>0) and every gating segment long enough.
    min_segment may be a number or a per-person tensor. Returns (mask (..., M), weight (..., M))."""
    masks, ws = [], []
    for m in _R:
        w = weights[..., _all_ids(m)].min(-1).values
        ok = w > 0
        flat = m['ids'] if m['kind'] != 'chain_diff' else [g for chain in m['ids'] for g in chain]
        for a, b in m['segments']:
            ok = ok & (_norm(_pt(xy, flat[a]) - _pt(xy, flat[b])) >= min_segment)
        if m['kind'] == 'chain_diff':
            for chain in m['ids']:
                ok = ok & (_chain_length(xy, chain) >= min_segment)
        masks.append(ok); ws.append(w)
    return torch.stack(masks, -1), torch.stack(ws, -1)


def unit_of(m, angle_scale_deg, ratio_scale):
    if m['kind'] in ANGLE_KINDS:
        return math.radians(angle_scale_deg)
    return m['scale'] if m['scale'] is not None else ratio_scale


def scales(angle_scale_deg, ratio_scale, device=None):
    return torch.tensor([unit_of(m, angle_scale_deg, ratio_scale) for m in _R], device=device)


TRAIN_MASK = torch.tensor([m['train'] for m in _R])


def metric_loss(pred_xy, target_xy, weights, cfg):
    """Smooth-L1 on measure differences, each in units of its scale, weighted by label weight; 0 when none is valid.
    Only measures marked train=True take part."""
    mask, w = valid(target_xy, weights, cfg['min_segment_px'])
    mask = mask & TRAIN_MASK.to(mask.device)
    if not mask.any():
        return pred_xy.sum() * 0, 0
    d = difference(compute(pred_xy), compute(target_xy)) / scales(cfg['angle_scale_deg'], cfg['ratio_scale'], pred_xy.device)
    per = F.smooth_l1_loss(d, torch.zeros_like(d), reduction='none', beta=1.0)
    w = w * mask.float()
    return (per * w).sum() / w.sum(), int(mask.sum())


def soft_coordinates(heat, radius=6):
    """Differentiable sub-pixel peak: weighted mean of the positive heatmap inside a (2r+1)^2 window at the argmax.
    Radius 6 keeps the pull toward the window centre below 0.01 heatmap pixel for sigma 2 (radius 3: about 0.17).
    Returns heatmap coordinates (B,K,2)."""
    b, k, h, w = heat.shape
    flat = heat.reshape(b, k, -1)
    idx = flat.detach().argmax(-1)
    cy, cx = idx // w, idx % w
    r = torch.arange(-radius, radius + 1, device=heat.device)
    ys = (cy[..., None, None] + r[:, None]).clamp(0, h - 1).expand(b, k, 2 * radius + 1, 2 * radius + 1)
    xs = (cx[..., None, None] + r[None, :]).clamp(0, w - 1).expand(b, k, 2 * radius + 1, 2 * radius + 1)
    vals = flat.gather(-1, (ys * w + xs).reshape(b, k, -1)).float().clamp_min(0) + 1e-6
    total = vals.sum(-1)
    x = (vals * xs.reshape(b, k, -1).float()).sum(-1) / total
    y = (vals * ys.reshape(b, k, -1).float()).sum(-1) / total
    return torch.stack([x, y], -1)


def report_units(name):
    m = next(m for m in MEASURES if m['name'] == name)
    return 'deg' if m['kind'] in ANGLE_KINDS else 'ratio'


def group_of(name):
    return next(m for m in MEASURES if m['name'] == name)['group']
