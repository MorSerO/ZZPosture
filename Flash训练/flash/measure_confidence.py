"""95% ranges for the posture measures, propagated from the calibrated per-point 95% radii.

Each point with confidence is treated as an isotropic 2D Gaussian whose 95% circle is its calibrated radius
(sigma = r95 / sqrt(-2 ln 0.05) = r95 / 2.4477). Monte Carlo samples of all points give the spread of every measure
for that person; the 95% absolute deviation from the predicted value is the raw half-width. Real point errors are
not independent (a whole limb may be shifted), so the raw width is mainly a ranking. A per-measure split-conformal
multiplier, fitted on calibration_prob (people not used for the point radii), turns it into a range that holds for
`coverage` of new people. A measure that uses a point without confidence (GPA 8) or that has fewer than
min_reference labelled people gets no range.

Measures are 2D image-plane quantities. The ranges say how far the prediction may be from what a human annotator
would mark on the same photo; they say nothing about clinical meaning.
"""
from __future__ import annotations
import math
import numpy as np
import torch

from . import posture
from .build_data import load_role
from .common import Log, read_json, sha256_file, today, workspace, write_json
from .confidence import extract, head_outputs, load_all, paths
from .quality import apply_calibration

CHI2_95_2D = math.sqrt(-2 * math.log(0.05))   # radius of the 95% circle of a unit 2D Gaussian
DEFAULTS = {'samples': 256, 'seed': 0, 'role': 'calibration_prob'}


def settings(config):
    return {**DEFAULTS, **config.get('measure_confidence', {})}


def _involved():
    return [posture._all_ids(m) for m in posture._R]


def raw_halfwidth(xy, radius, samples=256, seed=0, chunk=256):
    """xy (N,69,2) pixels, radius (N,69) calibrated 95% radius in pixels (NaN: no confidence).
    Returns (N,M) 95% absolute deviation of each measure under the point noise; NaN where a point has no radius."""
    xy = torch.as_tensor(np.asarray(xy, np.float64)); r = np.asarray(radius, np.float64)
    sigma = torch.as_tensor(np.nan_to_num(r, nan=0.0) / CHI2_95_2D)
    gen = torch.Generator().manual_seed(seed); out = []
    for i in range(0, len(xy), chunk):
        x, s = xy[i:i + chunk], sigma[i:i + chunk]
        noise = torch.randn((samples, *x.shape), generator=gen, dtype=torch.float64) * s[None, ..., None]
        centre = posture.compute(x)
        d = posture.difference(posture.compute(x[None] + noise), centre[None]).abs()
        out.append(torch.quantile(d, 0.95, dim=0))
    hw = torch.cat(out).numpy() if out else np.zeros((0, len(posture.NAMES)))
    for k, ids in enumerate(_involved()):
        hw[~np.isfinite(r[:, ids]).all(-1), k] = np.nan
    return hw


def min_segment_px(config, bbox):
    """Gating length in original pixels: the same fraction of the box diagonal as metric_tune uses in the crop."""
    diag = np.linalg.norm(np.asarray(bbox)[:, 2:], axis=-1)
    return config['metric_tune']['min_segment_px'] / math.hypot(*config['model']['input_hw']) * diag * config['augment']['padding']


def gather(config, role, device, data=None, limit=None, loaded=None):
    """Predicted and reference measures, absolute errors, raw half-widths and the reference-validity mask for a role."""
    model, head, info, cal = loaded or load_all(config, device)
    if data is None:
        data = load_role(config, role)
    if limit:
        data = {k: v[:limit] for k, v in data.items()}
    ext = extract(model, config, role, device, data)
    raw = head_outputs(head, ext['features'], device)
    _, radius, _ = apply_calibration(raw, ext['bbox'], cal, info['tolerance'])
    s = settings(config)
    pred = torch.as_tensor(ext['xy'], dtype=torch.float64); truth = torch.as_tensor(ext['truth'], dtype=torch.float64)
    err = posture.difference(posture.compute(pred), posture.compute(truth)).abs().numpy()
    mask, _ = posture.valid(truth, torch.as_tensor(ext['gt'], dtype=torch.float64), torch.as_tensor(min_segment_px(config, ext['bbox'])))
    hw = raw_halfwidth(ext['xy'], radius, s['samples'], s['seed'])
    mask = mask.numpy() & np.isfinite(hw) & np.isfinite(err)
    return {'error': err, 'halfwidth': hw, 'mask': mask, 'people': len(ext['xy'])}


def conformal(scores, coverage):
    """Split-conformal quantile: the ceil((n+1)c)-th smallest score, or None if there are too few."""
    n = len(scores); k = math.ceil((n + 1) * coverage)
    return None if k > n else float(np.partition(scores, k - 1)[k - 1])


def to_report(name, x):
    return np.degrees(x) if posture.report_units(name) == 'deg' else x


def fit(config, device, data=None):
    """Per-measure multiplier (and a constant-width baseline) on calibration_prob; saved next to calibration.json."""
    q = config['quality']; s = settings(config); p = paths(config)
    loaded = load_all(config, device); _, _, info, cal = loaded
    g = gather(config, s['role'], device, data, loaded=loaded)
    rows = []
    for k, name in enumerate(posture.NAMES):
        m = g['mask'][:, k]; n = int(m.sum())
        e, w = g['error'][m, k], g['halfwidth'][m, k]
        ok = n >= q['min_reference']
        mult = conformal(e / np.maximum(w, 1e-12), q['coverage']) if ok else None
        const = conformal(e, q['coverage']) if ok else None
        rows.append({'measure': name, 'group': posture.group_of(name), 'unit': posture.report_units(name), 'count': n,
                     'multiplier': mult, 'constant_halfwidth': const})
    out = {'date': today(), 'locator_sha256': cal['locator_sha256'], 'quality_sha256': info['quality_sha256'],
           'calibration_sha256': sha256_file(p['calibration']), 'role': s['role'], 'people': g['people'],
           'coverage': q['coverage'], 'samples': s['samples'], 'seed': s['seed'],
           'point_model': 'isotropic Gaussian per point, 95% circle = calibrated radius, points independent',
           'measures': rows}
    write_json(measure_path(config), out)
    Log(workspace(config) / 'logs' / 'quality.log')('Measure calibration saved',
                                                     calibrated=sum(r['multiplier'] is not None for r in rows), of=len(rows))
    return out


def measure_path(config):
    return workspace(config) / 'checkpoints' / 'measure_calibration.json'


def load_measure_calibration(config, loaded):
    path = measure_path(config)
    if not path.is_file():
        return None
    mc = read_json(path); _, _, info, cal = loaded
    if (mc['locator_sha256'] != cal['locator_sha256'] or mc['quality_sha256'] != info['quality_sha256']
            or mc['calibration_sha256'] != sha256_file(paths(config)['calibration'])):
        raise SystemExit('Measure calibration belongs to other weights or point calibration; run measure-calibrate again.')
    return mc


def halfwidths(raw_hw, mc):
    """Calibrated 95% half-widths (N,M) in measure units (radians for angles); NaN where uncalibrated."""
    mult = np.array([np.nan if r['multiplier'] is None else r['multiplier'] for r in mc['measures']])
    return raw_hw * mult[None]


def _spearman(a, b):
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    c = np.corrcoef(ra, rb)[0, 1]
    return None if not np.isfinite(c) else float(c)


def evaluate(config, role, device, data=None, limit=None):
    """Coverage and width of the propagated ranges against a constant-width range, per measure, on a labelled role."""
    loaded = load_all(config, device)
    mc = load_measure_calibration(config, loaded)
    if mc is None:
        raise SystemExit('No measure calibration; run measure-calibrate first.')
    g = gather(config, role, device, data, limit, loaded)
    hw = halfwidths(g['halfwidth'], mc); rows = []
    for k, r in enumerate(mc['measures']):
        name = r['measure']; m = g['mask'][:, k] & np.isfinite(hw[:, k])
        row = {'measure': name, 'group': r['group'], 'unit': r['unit'], 'count': int(m.sum())}
        if r['multiplier'] is None or not m.any():
            rows.append(row); continue
        e, w = g['error'][m, k], hw[m, k]; c = r['constant_halfwidth']
        order = np.argsort(w)
        keep = {f'mae_narrowest_{int(f * 100)}pct': float(to_report(name, e[order[:max(1, int(len(e) * f))]].mean())) for f in (0.8, 0.5)}
        row.update({'coverage': float((e <= w).mean()), 'mean_halfwidth': float(to_report(name, w.mean())),
                    'median_halfwidth': float(to_report(name, np.median(w))),
                    'constant_coverage': float((e <= c).mean()), 'constant_halfwidth': float(to_report(name, c)),
                    'width_ratio_vs_constant': float(w.mean() / c) if c > 0 else None,
                    'width_error_spearman': _spearman(w, e),
                    'mae': float(to_report(name, e.mean())), **keep})
        rows.append(row)
    done = [r for r in rows if 'coverage' in r]
    summary = {'measures_with_range': len(done), 'measures': len(rows),
               'mean_coverage': float(np.mean([r['coverage'] for r in done])) if done else None,
               'min_coverage': float(min(r['coverage'] for r in done)) if done else None,
               'mean_constant_coverage': float(np.mean([r['constant_coverage'] for r in done])) if done else None,
               'mean_width_ratio_vs_constant': float(np.mean([r['width_ratio_vs_constant'] for r in done])) if done else None}
    return {'role': role, 'people': g['people'], 'coverage_target': mc['coverage'], 'summary': summary, 'measures': rows}


def for_person(config, xy, radius, bbox, mc, hw=None):
    """Measures with calibrated 95% ranges for one person (used by predict). xy (69,2), radius (69,), bbox (4,).
    hw: half-widths (M,) already computed by the joint head; by default they are propagated from the point radii."""
    if hw is None:
        s = settings(config)
        hw = halfwidths(raw_halfwidth(xy[None], radius[None], s['samples'], s['seed']), mc)[0]
    pts = torch.as_tensor(np.asarray(xy, np.float64))[None]
    values = posture.compute(pts)[0].numpy()
    ok, _ = posture.valid(pts, torch.ones(1, 69, dtype=torch.float64), torch.as_tensor(min_segment_px(config, np.asarray(bbox)[None])))
    out = []
    for k, name in enumerate(posture.NAMES):
        has = bool(np.isfinite(hw[k]) and ok[0, k])
        out.append({'measure': name, 'group': posture.group_of(name), 'unit': posture.report_units(name),
                    'value': float(to_report(name, values[k])) if ok[0, k] else None,
                    'halfwidth95': float(to_report(name, hw[k])) if has else None})
    return out
