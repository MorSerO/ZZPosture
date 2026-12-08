"""Person crops for training and evaluation, read straight from local image files."""
from __future__ import annotations
import math, signal
import numpy as np
import torch
from PIL import Image, ImageEnhance

from .build_data import image_roots, load_role
from .common import POINTS, ROOT, read_json

SCHEMA = read_json(ROOT / 'schemas/target69.json')
FLIP = np.array(SCHEMA['flip_indices'], np.int64)
UPPER = list(range(0, 11)) + list(range(23, 61))       # head, shoulders, arms, face
LOWER = list(range(11, 23))                              # hips, legs, feet
EPOCH_STRIDE = 1 << 32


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


class Crops(torch.utils.data.Dataset):
    def __init__(self, config, role, train=False, data=None):
        self.config = config; self.role = role; self.train = train
        self.data = data if data is not None else load_role(config, role)
        self.roots = image_roots(config)
        self.hw = tuple(config['model']['input_hw'])
        self.aug = config['augment']; self.seed = int(config['seed'])
        pw = float(config['labels']['pseudo_weight'])
        self.weights = self.data['gt'].astype(np.float32) + self.data['pseudo'].astype(np.float32) * pw

    def __len__(self):
        return len(self.data['ids'])

    def path(self, i):
        return self.roots[int(self.data['family'][i])] / str(self.data['rel'][i])

    def __getitem__(self, key):
        epoch, i = divmod(int(key), EPOCH_STRIDE)
        with Image.open(self.path(i)) as source:
            image = source.convert('RGB')
        xy = self.data['xy'][i].astype(np.float64); weight = self.weights[i].copy()
        box = self.data['bbox'][i]
        if self.train:
            rng = np.random.default_rng([self.seed, epoch, i])
            matrix, flip = self._augmented_matrix(rng, box, xy, weight)
        else:
            center, size = box_center_size(box, self.hw, self.aug['padding'])
            matrix, flip = crop_matrix(center, size, self.hw), False
        inverse = np.linalg.inv(matrix)
        crop = image.transform((self.hw[1], self.hw[0]), Image.Transform.AFFINE,
                               tuple(inverse[:2].reshape(-1)), resample=Image.Resampling.BILINEAR)
        points = (np.c_[xy, np.ones(POINTS)] @ matrix.T)[:, :2]
        if flip:
            points = points[FLIP]; weight = weight[FLIP]
        if self.train:
            crop = self._color(rng, crop)
        pixels = np.asarray(crop, np.uint8).copy()
        if self.train and rng.random() < self.aug['erase_prob']:
            self._erase(rng, pixels)
        item = {'pixels': torch.from_numpy(pixels), 'points': torch.from_numpy(points.astype(np.float32)),
                'weights': torch.from_numpy(weight.astype(np.float32)), 'index': i}
        if not self.train:
            item.update(matrix=torch.from_numpy(matrix.astype(np.float32)),
                        truth=torch.from_numpy(self.data['xy'][i].astype(np.float32)),
                        gt=torch.from_numpy(self.data['gt'][i]),
                        bbox=torch.from_numpy(box.astype(np.float32)))
        return item

    def _augmented_matrix(self, rng, box, xy, weight):
        a = self.aug
        labelled = np.flatnonzero(weight > 0)
        if rng.random() < a['half_body_prob']:
            upper = [j for j in labelled if j in UPPER]; lower = [j for j in labelled if j in LOWER]
            pick = upper if (rng.random() < 0.5 and len(upper) >= 3) or len(lower) < 3 else lower
            if len(pick) >= 3:
                pts = xy[pick]; lo = pts.min(0); hi = pts.max(0)
                w, h = max(hi[0] - lo[0], 1.0), max(hi[1] - lo[1], 1.0)
                box = np.array([lo[0] - 0.25 * w, lo[1] - 0.25 * h, 1.5 * w, 1.5 * h])
        center, size = box_center_size(box, self.hw, a['padding'])
        size = size * rng.uniform(*a['scale_range'])
        center = center + rng.uniform(-a['shift'], a['shift'], 2) * size
        angle = 0.0
        if rng.random() < a['rotate_prob']:
            angle = float(np.clip(rng.normal(0, a['rotate_std_deg']), -a['rotate_max_deg'], a['rotate_max_deg']))
        flip = bool(rng.random() < a['flip_prob'])
        return crop_matrix(center, size, self.hw, angle, flip), flip

    def _color(self, rng, crop):
        j = self.aug['color_jitter']
        for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            crop = enhance(crop).enhance(rng.uniform(1 - j, 1 + j))
        return crop

    def _erase(self, rng, pixels):
        h, w = pixels.shape[:2]
        area = rng.uniform(0.02, 0.12) * h * w; ratio = math.exp(rng.uniform(math.log(0.3), math.log(3.3)))
        eh = int(min(h, math.sqrt(area * ratio))); ew = int(min(w, math.sqrt(area / ratio)))
        y = int(rng.integers(0, h - eh + 1)); x = int(rng.integers(0, w - ew + 1))
        pixels[y:y + eh, x:x + ew] = rng.integers(0, 256, (eh, ew, 3), dtype=np.uint8)


class EpochSampler(torch.utils.data.Sampler):
    """Deterministic shuffled order per epoch, resumable from any position within the epoch."""

    def __init__(self, n, seed, epoch, start=0, shuffle=True):
        self.n = n; self.seed = seed; self.epoch = epoch; self.start = start; self.shuffle = shuffle

    def order(self):
        if not self.shuffle:
            return np.arange(self.n)
        return np.random.default_rng([self.seed, 7919, self.epoch]).permutation(self.n)

    def __iter__(self):
        base = self.epoch * EPOCH_STRIDE
        for i in self.order()[self.start:]:
            yield base + int(i)

    def __len__(self):
        return self.n - self.start


def quiet_worker(_):
    """Data-loading workers ignore Ctrl+C; the main process handles it and saves a checkpoint first."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def to_input(pixels, device):
    """uint8 (B,H,W,3) -> normalized float (B,3,H,W) on the device."""
    x = pixels.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
    return (x - MEAN.to(device)) / STD.to(device)
