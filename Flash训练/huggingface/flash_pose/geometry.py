"""Person crop and input normalisation.
Generated from the training code by build_huggingface.py; do not edit."""
from __future__ import annotations
import math
import numpy as np
import torch

from .common import ROOT, read_json

FLIP = np.array(read_json(ROOT / 'schemas/target69.json')['flip_indices'], np.int64)


def crop_matrix(center, size, out_hw, angle_deg=0.0, flip=False):
    """3x3 matrix mapping original pixels to crop pixels; the box (size w,h) fills the crop."""
    oh, ow = out_hw
    t = math.radians(angle_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    linear = np.diag([(ow - 1) / size[0], (oh - 1) / size[1]]) @ rot
    m = np.eye(3); m[:2, :2] = linear
    m[:2, 2] = np.array([(ow - 1) / 2, (oh - 1) / 2]) - linear @ np.asarray(center, float)
    if flip:
        m = np.array([[-1.0, 0, ow - 1], [0, 1, 0], [0, 0, 1]]) @ m
    return m


def box_center_size(box, out_hw, padding):
    x, y, w, h = map(float, box)
    aspect = out_hw[1] / out_hw[0]
    cx, cy = x + w / 2, y + h / 2
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return np.array([cx, cy]), np.array([w * padding, h * padding])
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def to_input(pixels, device):
    """uint8 (B,H,W,3) -> normalized float (B,3,H,W) on the device."""
    x = pixels.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
    return (x - MEAN.to(device)) / STD.to(device)
