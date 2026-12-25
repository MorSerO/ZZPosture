"""95% ranges of the posture measures: propagation of the point radii and the joint head that corrects it.
Generated from the training code by build_huggingface.py; do not edit."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn

from . import posture
from .quality import apply_calibration


def propagation_settings(config):
    return config['propagation']


CHI2_95_2D = math.sqrt(-2 * math.log(0.05))   # radius of the 95% circle of a unit 2D Gaussian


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


def to_report(name, x):
    return np.degrees(x) if posture.report_units(name) == 'deg' else x

def unit(m, cfg):
    if m['kind'] in posture.ANGLE_KINDS:
        return cfg['angle_scale_deg']
    return m['scale'] if m['scale'] is not None else cfg['ratio_scale']

LEVELS = (0.5, 0.8, 0.95)
PAIRS = [(k, j) for k, m in enumerate(posture._R) for j in posture._all_ids(m)]   # (measure, point) pairs
PAIR_MEASURE = torch.tensor([k for k, _ in PAIRS]); PAIR_POINT = torch.tensor([j for _, j in PAIRS])
N_MEASURES = len(posture.NAMES)
EPS = 1e-6


def units(config):
    """Size of one unit of each measure in its internal unit (radians for angles)."""
    cfg = config['metric_tune']
    return np.array([math.radians(unit(m, cfg)) if m['kind'] in posture.ANGLE_KINDS else unit(m, cfg) for m in posture.MEASURES])


def jacobian(xy):
    """d measure / d point, (N, pairs, 2), per pixel."""
    x = torch.as_tensor(np.asarray(xy, np.float64)).requires_grad_(True)
    # Differentiating one column of a stack traverses every measure each time.
    # Keep their graphs separate so each backward visits only its own points.
    values = [posture._value(x, m).sum() for m in posture._R]
    # Preserve the original stacked backward at singularities (e.g. atan2(0,0)).
    # Even a zero upstream gradient can give NaN on a shared coordinate.
    zero, = torch.autograd.grad(torch.stack(values), x, x.new_zeros(len(values)), retain_graph=True)
    invalid = ~torch.isfinite(zero)
    out = []
    for k, value in enumerate(values):
        g, = torch.autograd.grad(value, x)
        ids = PAIR_POINT[PAIR_MEASURE == k]
        part = g[:, ids].masked_fill(invalid[:, ids], 0.0)
        out.append(torch.nan_to_num(part, nan=0.0, posinf=0.0, neginf=0.0))
    return torch.cat(out, 1)


def build_inputs(config, xy, bbox, features, raw, cal, tolerance):
    """Everything the network sees; nothing here needs a label."""
    _, radius, _ = apply_calibration(raw, bbox, cal, tolerance)
    s = propagation_settings(config); hw = raw_halfwidth(xy, radius, s['samples'], s['seed'])
    diag = np.linalg.norm(bbox[:, 2:], axis=-1); u = units(config)
    jac = jacobian(xy).numpy(); pj, pm = PAIR_POINT.numpy(), PAIR_MEASURE.numpy()
    r = np.nan_to_num(radius[:, pj], nan=0.0); size = np.linalg.norm(jac, axis=-1)
    effect = size * r / u[pm]                                    # how far this point alone can move the measure, in units
    direction = jac / np.maximum(size, 1e-12)[..., None]
    total = np.sqrt(np.stack([np.where(pm == k, effect ** 2, 0).sum(1) for k in range(N_MEASURES)], 1))
    centre = np.stack([xy[:, pj[pm == k]].mean(1) for k in range(N_MEASURES)], 1)
    rel = (xy[:, pj] - centre[:, pm]) / diag[:, None, None]
    point = np.concatenate([np.log(effect + 1e-3)[..., None], (effect / np.maximum(total[:, pm], EPS))[..., None], direction, rel,
                            np.log(r / diag[:, None] + 1e-4)[..., None], np.clip(raw['logit'][:, pj], -12, 12)[..., None],
                            np.log(raw['q95'][:, pj] / raw['q50'][:, pj])[..., None]], -1)
    spread = np.stack([np.linalg.norm(rel[:, pm == k], axis=-1).max(1) for k in range(N_MEASURES)], 1)
    base = np.log(np.clip(np.nan_to_num(hw, nan=1.0) / u, 1e-3, 1e3))
    measure = np.stack([base, np.log(total + 1e-3), np.log(spread + 1e-3), np.repeat(np.log(diag / 100)[:, None], N_MEASURES, 1)], -1)
    return {'image': features[..., :-9].float() if isinstance(features, torch.Tensor) else torch.as_tensor(features[..., :-9]).float(),
            'diagnostics': torch.as_tensor(np.asarray(features[..., -9:], np.float32)),
            'point': torch.as_tensor(point, dtype=torch.float32), 'measure': torch.as_tensor(measure, dtype=torch.float32),
            'base': torch.as_tensor(base, dtype=torch.float32), 'halfwidth': hw}


class MeasureHead(nn.Module):
    """log(quantile / propagated half-width) for every measure and level; zero at initialisation."""

    def __init__(self, hidden=96, image_dim=32, dropout=0.2, image_features=True, image_in=256, point_in=9, measure_in=4):
        super().__init__()
        for name, d in (('image', image_in), ('diagnostics', 9), ('point', point_in), ('measure', measure_in)):
            self.register_buffer(name + '_mean', torch.zeros(d)); self.register_buffer(name + '_std', torch.ones(d))
        self.register_buffer('pm', PAIR_MEASURE.clone(), persistent=False); self.register_buffer('pj', PAIR_POINT.clone(), persistent=False)
        self.register_buffer('count', torch.bincount(PAIR_MEASURE, minlength=N_MEASURES).float(), persistent=False)
        self.image_features = image_features
        self.image_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(image_in, image_dim)) if image_features else None
        self.pair_id = nn.Parameter(torch.randn(len(PAIRS), 16) * 0.02); self.measure_id = nn.Parameter(torch.randn(N_MEASURES, 16) * 0.02)
        d = (image_dim + 9 if image_features else 0) + point_in + 16
        self.encode = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(2 * hidden + measure_in + 16, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, len(LEVELS)))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def set_normalization(self, x, usable):
        for name in ('image', 'diagnostics', 'point', 'measure'):
            v = x[name]
            if name in ('image', 'diagnostics'):
                v = v[:, :61]
            elif name == 'point':
                v = v[usable[:, PAIR_MEASURE]]
            else:
                v = v[usable]
            v = v.reshape(-1, v.shape[-1])
            getattr(self, name + '_mean').copy_(v.mean(0)); getattr(self, name + '_std').copy_(v.std(0).clamp_min(1e-4))

    def _norm(self, x, name):
        return ((x[name] - getattr(self, name + '_mean')) / getattr(self, name + '_std')).clamp(-8, 8)

    def forward(self, x):
        n = len(x['point']); parts = [self._norm(x, 'point'), self.pair_id.expand(n, -1, -1)]
        if self.image_features:
            parts += [self.image_proj(self._norm(x, 'image'))[:, self.pj], self._norm(x, 'diagnostics')[:, self.pj]]
        h = self.encode(torch.cat(parts, -1))
        mean = h.new_zeros(n, N_MEASURES, h.shape[-1]).index_add_(1, self.pm, h) / self.count[:, None]
        top = h.new_full((n, N_MEASURES, h.shape[-1]), -1e4).index_reduce_(1, self.pm, h, 'amax')
        return self.out(torch.cat([mean, top, self._norm(x, 'measure'), self.measure_id.expand(n, -1, -1)], -1))


def _take(x, idx, device):
    return {k: x[k][idx].to(device) for k in ('image', 'diagnostics', 'point', 'measure')}


@torch.no_grad()
def predict_raw(members, x, device):
    """Uncalibrated 95% half-width (N,M) in internal units; NaN where the propagation has none."""
    out = []
    for b in torch.arange(len(x['point'])).split(512):
        part = _take(x, b, device)
        out.append(torch.stack([net(part)[..., -1] for net in members]).mean(0).cpu())
    return np.where(np.isfinite(x['halfwidth']), x['halfwidth'] * np.exp(torch.cat(out).numpy().astype(np.float64)), np.nan)


def calibrated(raw_width, mult):
    return raw_width * np.array([np.nan if m is None else m for m in mult])[None]
