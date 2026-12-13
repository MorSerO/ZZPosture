"""Load the released weights and run them on one person in a photo."""
from __future__ import annotations
import contextlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from . import posture
from .common import ROOT, read_json
from .geometry import box_center_size, crop_matrix
from .model import build
from .quality import QualityHead, apply_calibration, head_outputs, infer
from .ranges import MeasureHead, build_inputs, calibrated, min_segment_px, predict_raw, to_report


@contextlib.contextmanager
def _tf32(device):
    """The reported results were measured with TF32 on the GPU; use it here too and restore the caller's setting."""
    if device.type != 'cuda':
        yield; return
    a, b = torch.backends.cuda.matmul, torch.backends.cudnn; old = a.allow_tf32, b.allow_tf32
    a.allow_tf32 = b.allow_tf32 = True
    try:
        yield
    finally:
        a.allow_tf32, b.allow_tf32 = old


class FlashPose:
    """model = FlashPose.from_pretrained('path/to/this/folder'); result = model.predict('photo.jpg', box=(x, y, w, h))"""

    def __init__(self, config, locator, quality, quality_info, calibration, members, head_info, device):
        self.config = config; self.locator = locator; self.quality = quality; self.info = quality_info
        self.calibration = calibration; self.members = members; self.head_info = head_info; self.device = device
        self.points = read_json(ROOT / 'schemas/target69.json')['points']

    @classmethod
    def from_pretrained(cls, folder='.', device=None):
        """folder: the downloaded model folder. device: 'cuda' or 'cpu' (default: cuda if available)."""
        folder = Path(folder); device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        config = read_json(folder / 'config.json'); c = folder / 'confidence'
        locator = build(config); locator.load_state_dict(load_file(str(folder / 'model.safetensors')))
        info = read_json(c / 'quality.json'); quality = QualityHead(info['in_dim'], info['hidden']); quality.load_state_dict(load_file(str(c / 'quality.safetensors')))
        head = read_json(c / 'measure_head.json'); s = head['settings']; state = load_file(str(c / 'measure_head.safetensors')); members = []
        for i in range(len(head['members'])):
            net = MeasureHead(s['hidden'], s['image_dim'], s['dropout'], s['image_features'], head['image_in'])
            net.load_state_dict({k.split('.', 1)[1]: v for k, v in state.items() if k.split('.', 1)[0] == str(i)}); members.append(net.to(device).eval())
        return cls(config, locator.to(device).eval(), quality.to(device).eval(), info, read_json(c / 'calibration.json'), members, head, device)

    def predict(self, image, box=None):
        """image: path or PIL image. box: the person as (x, y, width, height) in pixels; default is the whole image.

        Returns a dict with
          points     69 entries: x, y (pixels), heatmap_peak, probability_within_tolerance (error <= 5% of the box diagonal),
                     radius95_px and expected_error_px; the confidence is None for the 8 trunk points (no human labels)
          measures   37 posture measures: value and halfwidth95 (value +- halfwidth95 covers about 95%), in degrees or ratios;
                     None when the photo or the labels do not support the measure
        """
        with torch.no_grad(), _tf32(self.device):
            return self._predict(image, box)

    def _predict(self, image, box):
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                image = source.convert('RGB')
        image = image.convert('RGB'); cfg = self.config; hw = self.locator.input_hw; tol = self.info['tolerance']
        box = np.asarray(box if box is not None else (0, 0, image.width, image.height), np.float32)
        if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= 0).any():
            raise ValueError('box must be (x, y, width, height) with positive width and height')
        center, size = box_center_size(box, hw, cfg['augment']['padding'])
        matrix = crop_matrix(center, size, hw); inverse = np.linalg.inv(matrix)
        crop = image.transform((hw[1], hw[0]), Image.Transform.AFFINE, tuple(inverse[:2].reshape(-1)), resample=Image.Resampling.BILINEAR)
        pixels = torch.from_numpy(np.asarray(crop, np.uint8).copy())[None]
        xy, peak, f = infer(self.locator, pixels, torch.from_numpy(matrix.astype(np.float32))[None], self.device, self.info['flip'],
                            cfg['labels']['heatmap_sigma'], bbox=torch.from_numpy(box)[None], features=True)
        raw = head_outputs(self.quality, f.cpu(), self.device)
        prob, radius, expected = apply_calibration(raw, box[None], self.calibration, tol)
        xy = xy[0].cpu().numpy(); points = []
        for j, meta in enumerate(self.points):
            has = bool(np.isfinite(prob[0, j]) and np.isfinite(radius[0, j]))
            points.append({'index': j, 'id': meta['id'], 'label': meta['label'], 'x': float(xy[j, 0]), 'y': float(xy[j, 1]),
                           'heatmap_peak': float(peak[0, j]),
                           'probability_within_tolerance': float(prob[0, j]) if has else None,
                           'radius95_px': float(radius[0, j]) if has else None, 'expected_error_px': float(expected[0, j]) if has else None})
        return {'box_xywh': box.tolist(), 'points': points, 'measures': self._measures(xy, box, f.cpu(), raw)}

    def _measures(self, xy, box, features, raw):
        with torch.enable_grad():   # the inputs include the derivative of each measure with respect to its points
            x = build_inputs(self.config, np.asarray(xy, np.float64)[None], np.asarray(box, np.float64)[None], features, raw, self.calibration,
                             self.info['tolerance'])
        hw = calibrated(predict_raw(self.members, x, self.device), [r['multiplier'] for r in self.head_info['measures']])[0]
        pts = torch.as_tensor(np.asarray(xy, np.float64))[None]; values = posture.compute(pts)[0].numpy()
        ok, _ = posture.valid(pts, torch.ones(1, 69, dtype=torch.float64), torch.as_tensor(min_segment_px(self.config, np.asarray(box)[None])))
        return [{'measure': name, 'group': posture.group_of(name), 'unit': posture.report_units(name),
                 'value': float(to_report(name, values[k])) if ok[0, k] else None,
                 'halfwidth95': float(to_report(name, hw[k])) if ok[0, k] and np.isfinite(hw[k]) else None} for k, name in enumerate(posture.NAMES)]


def draw(image, result, path):
    """Save the photo with the 69 points and, where known, their 95% circles."""
    with Image.open(image) as source:
        canvas = source.convert('RGB')
    pen = ImageDraw.Draw(canvas); r = max(1.5, max(result['box_xywh'][2:]) / 250)
    for p in result['points']:
        color = (0, 170, 90) if p['index'] < 23 else (230, 120, 0) if p['index'] < 61 else (60, 90, 220)
        if p['radius95_px'] and p['index'] < 23:
            q = p['radius95_px']; pen.ellipse([p['x'] - q, p['y'] - q, p['x'] + q, p['y'] + q], outline=color)
        pen.ellipse([p['x'] - r, p['y'] - r, p['x'] + r, p['y'] + r], fill=color)
    canvas.save(path)
