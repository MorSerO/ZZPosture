"""Per-point confidence: frozen-locator features, quality head and its calibration.
Generated from the training code by build_huggingface.py; do not edit."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec import decode, flip_heatmaps, from_heatmap
from .common import POINTS
from .geometry import FLIP, to_input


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


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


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

def head_outputs(head, features, device, batch=512):
    head.eval(); outs = {k: [] for k in ('mean', 'q50', 'q95', 'logit')}
    with torch.no_grad():
        for i in range(0, len(features), batch):
            o = head(features[i:i + batch].to(device))
            for k in outs:
                outs[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}
