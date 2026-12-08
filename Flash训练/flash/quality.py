"""Per-point confidence for the frozen locator.

Following the reliability design (point error and confidence mechanism, 2026-11-13):
  1. The locator (best EMA weights) is frozen.
  2. For every point we build features that are available at deployment: the 256-channel head feature
     map pooled under that point's heatmap, plus heatmap diagnostics (peak, mass, entropy, spread,
     second peak, distance to the crop border, disagreement between the plain and the flipped
     prediction, person size).
  3. A small MLP predicts, in units of the tolerance tau (5% of the box diagonal), the expected error,
     the median and 95% error quantiles, and a logit for "error <= tau". It is trained on the
     `quality_train` people (human labels only), never on the locator's training images.
  4. Calibration on separate people: per-point temperature for the probability (`calibration_prob`)
     and a split-conformal multiplier for the 95% radius (`calibration_set`).
Points without enough human references (GPA8, which has none in these roles) get no confidence.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec import decode, flip_heatmaps, from_heatmap
from .common import GROUPS, POINTS
from .dataset import FLIP, to_input

DIAGNOSTICS = ('peak', 'log_mass', 'entropy', 'spread_x', 'spread_y', 'second_peak', 'border', 'flip_gap', 'log_size')


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else torch.autocast('cpu', enabled=False)


def _to_original(xy_heat, model, heat_hw, matrix):
    xy = from_heatmap(xy_heat, model.input_hw, heat_hw)
    ones = torch.ones_like(xy[..., :1])
    return (torch.cat([xy, ones], -1) @ torch.linalg.inv(matrix.float()).transpose(1, 2))[..., :2]


def _diagnostics(heat, xy_heat, flip_gap, bbox):
    """Deployable per-point statistics of the (flip-averaged) heatmaps. heat (B,K,H,W) float."""
    b, k, h, w = heat.shape
    pos = heat.clamp_min(0)
    mass = pos.sum((-2, -1)).clamp_min(1e-6)
    p = pos / mass[..., None, None]
    entropy = -(p * torch.log(p.clamp_min(1e-12))).sum((-2, -1)) / math.log(h * w)
    ys = torch.arange(h, device=heat.device, dtype=heat.dtype); xs = torch.arange(w, device=heat.device, dtype=heat.dtype)
    mx = (p.sum(-2) * xs).sum(-1); my = (p.sum(-1) * ys).sum(-1)
    sx = ((p.sum(-2) * (xs - mx[..., None]) ** 2).sum(-1)).sqrt(); sy = ((p.sum(-1) * (ys - my[..., None]) ** 2).sum(-1)).sqrt()
    peak = heat.flatten(2).amax(-1)
    dist2 = (xs[None, None, None, :] - xy_heat[..., 0, None, None]) ** 2 + (ys[None, None, :, None] - xy_heat[..., 1, None, None]) ** 2
    second = heat.masked_fill(dist2 <= 9, float('-inf')).flatten(2).amax(-1)
    second = (second / peak.clamp_min(1e-6)).clamp(-1, 1)
    border = torch.minimum(torch.minimum(xy_heat[..., 0], w - 1 - xy_heat[..., 0]),
                           torch.minimum(xy_heat[..., 1], h - 1 - xy_heat[..., 1])).clamp(0, 10) / 10
    size = torch.log(torch.linalg.vector_norm(bbox[:, 2:].float(), dim=-1).clamp_min(1) / 100)[:, None].expand(b, k)
    return torch.stack([peak, torch.log(mass), entropy, sx, sy, second, border, flip_gap.clamp(max=20), size], -1)


@torch.no_grad()
def infer(model, pixels, matrix, device, flip=True, sigma=2.0, bbox=None, features=False):
    """Original-image coordinates (B,69,2) and heatmap peaks; with features=True also (B,69,256+9)."""
    x = to_input(pixels, device); matrix = matrix.to(device)
    flip_index = torch.as_tensor(FLIP, device=device)
    with autocast(device):
        if features:
            heat, fmap = model(x, return_features=True)
        else:
            heat = model(x)
        heat = heat.float()
        if flip:
            if features:
                heat_f, fmap_f = model(x.flip(-1), return_features=True)
                fmap = (fmap.float() + fmap_f.float().flip(-1)) / 2
            else:
                heat_f = model(x.flip(-1))
            heat_f = flip_heatmaps(heat_f.float(), flip_index)
            both = (heat + heat_f) / 2
        else:
            both = heat
    xy_heat, peak = decode(both, sigma)
    xy = _to_original(xy_heat, model, both.shape[-2:], matrix)
    if not features:
        return xy, peak
    if flip:
        a, _ = decode(heat, sigma); c, _ = decode(heat_f, sigma)
        gap = torch.linalg.vector_norm(a - c, dim=-1)
    else:
        gap = torch.zeros_like(peak)
    weights = both.clamp_min(0); weights = weights / weights.sum((-2, -1), keepdim=True).clamp_min(1e-6)
    pooled = torch.einsum('bkhw,bchw->bkc', weights, fmap.float())
    return xy, peak, torch.cat([pooled, _diagnostics(both, xy_heat, gap, bbox.to(device))], -1)


class QualityHead(nn.Module):
    """Outputs per point, in units of the tolerance: mean error, q50, q95 (= q50 + positive step) and a logit."""

    def __init__(self, in_dim, hidden=128, points=POINTS):
        super().__init__()
        self.register_buffer('mean', torch.zeros(in_dim)); self.register_buffer('std', torch.ones(in_dim))
        self.point_id = nn.Parameter(torch.zeros(points, 32))
        self.mlp = nn.Sequential(nn.Linear(in_dim + 32, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 4))

    def set_normalization(self, features, mask):
        x = features[mask].float()
        self.mean.copy_(x.mean(0)); self.std.copy_(x.std(0).clamp_min(1e-4))

    def forward(self, features):
        z = (features.float() - self.mean) / self.std
        z = self.mlp(torch.cat([z, self.point_id.expand(z.shape[0], -1, -1)], -1))
        q50 = F.softplus(z[..., 1]) + 1e-4
        return {'mean': F.softplus(z[..., 0]) + 1e-4, 'q50': q50, 'q95': q50 + F.softplus(z[..., 2]), 'logit': z[..., 3]}


def quality_loss(out, error, mask):
    """error: true error / (tau * diagonal). MSE for the mean, pinball for the quantiles, BCE for error <= 1."""
    def pinball(pred, q):
        r = error - pred
        return torch.maximum(q * r, (q - 1) * r)
    total = ((out['mean'] - error) ** 2 + pinball(out['q50'], .5) + pinball(out['q95'], .95)
             + F.binary_cross_entropy_with_logits(out['logit'], (error <= 1).float(), reduction='none'))
    w = mask.float(); result = total.sum() * 0; used = 0
    for ix in GROUPS.values():
        den = w[:, ix].sum()
        if den > 0:
            result = result + (total[:, ix] * w[:, ix]).sum() / den; used += 1
    return result / max(used, 1)


def normalized_error(xy, truth, bbox, tolerance):
    diag = np.linalg.norm(bbox[:, 2:], axis=-1)[:, None]
    return np.linalg.norm(xy - truth, axis=-1) / (diag * tolerance)


# ---- calibration ----

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def fit_temperatures(logit, error, mask, min_count):
    """Per point: temperature minimising the log loss of 'error <= tau', on held-out people."""
    grid = np.exp(np.linspace(math.log(0.05), math.log(20), 161)); out = []
    for j in range(POINTS):
        m = mask[:, j]; z = logit[m, j].astype(np.float64); y = (error[m, j] <= 1).astype(np.float64)
        if len(z) < min_count:
            out.append({'point': j, 'count': int(len(z)), 'temperature': None}); continue
        losses = [np.mean(np.logaddexp(0, z / t) - y * z / t) for t in grid]
        t = float(grid[int(np.argmin(losses))])
        out.append({'point': j, 'count': int(len(z)), 'temperature': t,
                    'brier_raw': float(((sigmoid(z) - y) ** 2).mean()), 'brier_calibrated': float(((sigmoid(z / t) - y) ** 2).mean())})
    return out


def fit_radii(q95, error, mask, coverage, min_count):
    """Per point split-conformal multiplier c so that error <= c * q95 holds for `coverage` of new people."""
    out = []
    for j in range(POINTS):
        m = mask[:, j]; scores = error[m, j] / np.maximum(q95[m, j], 1e-6); n = len(scores)
        k = math.ceil((n + 1) * coverage)
        if n < min_count or k > n:
            out.append({'point': j, 'count': int(n), 'multiplier': None}); continue
        out.append({'point': j, 'count': int(n), 'multiplier': float(np.partition(scores, k - 1)[k - 1])})
    return out


def apply_calibration(raw, bbox, calibration, tolerance):
    """Calibrated probability of error <= tau, 95% radius in pixels and expected error in pixels (NaN where uncalibrated)."""
    n = raw['logit'].shape[0]; diag = np.linalg.norm(bbox[:, 2:], axis=-1)[:, None]
    prob = np.full((n, POINTS), np.nan); radius = np.full((n, POINTS), np.nan); expected = np.full((n, POINTS), np.nan)
    for t, r in zip(calibration['probability'], calibration['radius']):
        j = t['point']
        if t['temperature'] is not None:
            prob[:, j] = sigmoid(raw['logit'][:, j] / t['temperature'])
        if r['multiplier'] is not None:
            radius[:, j] = raw['q95'][:, j] * r['multiplier'] * tolerance * diag[:, 0]
            expected[:, j] = raw['mean'][:, j] * tolerance * diag[:, 0]
    return prob, radius, expected


def confidence_metrics(prob, radius, expected, error_px, error_norm, mask):
    """How well the confidence matches reality on labelled people (only calibrated points count)."""
    m = mask & np.isfinite(prob) & np.isfinite(radius)
    if not m.any():
        return {'points': 0}
    p = prob[m]; y = (error_norm[m] <= 1).astype(float); e = error_px[m]; r = radius[m]; ex = expected[m]
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    order = np.argsort(-p)
    keep = {f'pck05_top{int(q * 100)}pct': float(y[order[:max(1, int(len(p) * q))]].mean() * 100) for q in (1.0, 0.9, 0.8, 0.5)}
    rank = lambda a: np.argsort(np.argsort(a))
    return {'points': int(m.sum()), 'brier': float(((p - y) ** 2).mean()), 'ece': float(ece),
            'mean_probability': float(p.mean()), 'actual_rate': float(y.mean()),
            'radius95_coverage': float((e <= r).mean()), 'radius95_mean_px': float(r.mean()),
            'expected_error_mae_px': float(np.abs(ex - e).mean()),
            'expected_error_spearman': float(np.corrcoef(rank(ex), rank(e))[0, 1]), **keep}
