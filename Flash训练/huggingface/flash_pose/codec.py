"""DARK heatmap decoding in the (size-1) pixel convention.
Generated from the training code by build_huggingface.py; do not edit."""
from __future__ import annotations
import torch
from torch.nn import functional as F


def from_heatmap(points, input_hw, heat_hw):
    ih, iw = input_hw; hh, hw = heat_hw
    return points * points.new_tensor([(iw - 1) / (hw - 1), (ih - 1) / (hh - 1)])


def _blur(heat, sigma):
    k = int(2 * round(3 * sigma) + 1)
    x = torch.arange(k, device=heat.device, dtype=heat.dtype) - k // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    b, n, h, w = heat.shape
    flat = heat.reshape(b * n, 1, h, w)
    # zero padding: a heatmap is ~0 outside the crop, so this distorts edge peaks less than replicate padding
    flat = F.conv2d(flat, g.view(1, 1, 1, k), padding=(0, k // 2))
    flat = F.conv2d(flat, g.view(1, 1, k, 1), padding=(k // 2, 0))
    return flat.reshape(b, n, h, w)


def decode(heat, sigma=2.0):
    """DARK: argmax then a second-order Taylor step on the log of the blurred heatmap.
    Returns heatmap coordinates (B,K,2) and peak values (B,K)."""
    heat = heat.float(); b, k, h, w = heat.shape
    flat = heat.reshape(b, k, -1)
    peak, idx = flat.max(-1)
    x = (idx % w).float(); y = (idx // w).float()
    smooth = _blur(heat, sigma)
    # keep the original maximum after blurring, as in DARK
    smax = smooth.reshape(b, k, -1).amax(-1).clamp_min(1e-10)
    smooth = smooth * (peak.clamp_min(1e-10) / smax)[..., None, None]
    logh = torch.log(smooth.clamp_min(1e-10))
    pad = F.pad(logh, (2, 2, 2, 2), mode='replicate')
    xi = x.long() + 2; yi = y.long() + 2
    def at(dy, dx):
        return pad.reshape(b, k, -1).gather(-1, ((yi + dy) * (w + 4) + (xi + dx))[..., None]).squeeze(-1)
    c = at(0, 0)
    dx = 0.5 * (at(0, 1) - at(0, -1)); dy = 0.5 * (at(1, 0) - at(-1, 0))
    dxx = 0.25 * (at(0, 2) - 2 * c + at(0, -2))
    dyy = 0.25 * (at(2, 0) - 2 * c + at(-2, 0))
    dxy = 0.25 * (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1))
    det = dxx * dyy - dxy ** 2
    # like mmpose DARK: no Taylor step at the border, where the replicate padding distorts derivatives
    ok = (det.abs() > 1e-6) & (x >= 2) & (x <= w - 3) & (y >= 2) & (y <= h - 3)
    safe = torch.where(ok, det, torch.ones_like(det))
    ox = -(dyy * dx - dxy * dy) / safe; oy = -(dxx * dy - dxy * dx) / safe
    ox = torch.where(ok, ox, torch.zeros_like(ox)).clamp(-1, 1)
    oy = torch.where(ok, oy, torch.zeros_like(oy)).clamp(-1, 1)
    return torch.stack([x + ox, y + oy], -1), peak


def flip_heatmaps(heat, flip_indices):
    """Heatmaps of a horizontally flipped crop -> heatmaps of the original crop."""
    return heat.flip(-1)[:, flip_indices]
