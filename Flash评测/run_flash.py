"""Batch the released Flash pipeline. Store predictions locally, never images."""
import argparse
import hashlib
import json
import random
import sys
import time
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import people, image_path

HASHES = {
    'model.safetensors': '8cec9fd723d7016286016e99a7ce5e93cbc1e70791e57577743874c1725f7fea',
    'confidence/quality.safetensors': 'faaca982266a49299578a724f6b016cf23fe4b19f94bc60ce25c3ba3610eb6d3',
    'confidence/measure_head.safetensors': 'ca8c167eeeea9adb0b6371c47ff2ff3c4e168c9be04c76c048e1360b9ab7e553',
}


def load(folder, device):
    for name, sha in HASHES.items():
        with open(Path(folder)/name, 'rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == sha, name
    sys.path.insert(0, str(Path(folder).resolve()))
    from flash_pose import FlashPose
    model = FlashPose.from_pretrained(folder, device=device)
    assert [p['id'] for p in model.points[:7]] == [f'C{i}' for i in range(7)]
    return model


def prepare(image, box, hw, pad, mode):
    from flash_pose.geometry import box_center_size, crop_matrix
    x, y, w, h = box
    if mode == 'shift':
        box = [x + .15*w, y, w, h]
    if mode == 'tight':
        box = [x + .15*w, y + .15*h, .7*w, .7*h]
    if mode == 'lowres':
        size = image.size
        image = image.resize(tuple(max(1, s//4) for s in size), Image.Resampling.BILINEAR)
        image = image.resize(size, Image.Resampling.BILINEAR)
    if mode == 'cut':
        image.paste((0, 0, 0), (0, 0, max(0, round(x+.4*w)), image.height))
    box = np.asarray(box, np.float32)
    center, size = box_center_size(box, hw, pad)
    # Combine roll with the crop affine. Decoder inverts both to original pixels.
    m = crop_matrix(center, size, hw, angle_deg=10 if mode == 'roll' else 0)
    crop = image.transform(hw[::-1], Image.Transform.AFFINE, tuple(np.linalg.inv(m)[:2].ravel()),
                           resample=Image.Resampling.BILINEAR)
    return np.asarray(crop), m.astype(np.float32), box


def single_image_widths(xy, radius, samples, seed):
    """Repeat the release's one-person random draw for every row of a batch."""
    from flash_pose import posture, ranges
    x = torch.as_tensor(xy, dtype=torch.float64)
    sigma = torch.as_tensor(np.nan_to_num(radius, nan=0.) / ranges.CHI2_95_2D, dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((samples, 1, *x.shape[1:]), generator=gen, dtype=torch.float64)
    noisy = posture.compute(x[None] + z*sigma[None, :, :, None])
    diff = posture.difference(noisy, posture.compute(x)[None]).abs()
    hw = torch.quantile(diff, .95, dim=0).numpy()
    for k, ids in enumerate(ranges._involved()):
        hw[~np.isfinite(radius[:, ids]).all(-1), k] = np.nan
    return hw


@torch.no_grad()
def batch(model, data):
    from flash_pose.pipeline import infer, head_outputs, apply_calibration, _tf32
    from flash_pose import ranges, posture
    cfg, device = model.config, model.device
    pixels, matrices, boxes = [np.stack(v) for v in zip(*data)]
    with _tf32(device):
        xy, _, f = infer(model.locator, torch.from_numpy(pixels), torch.from_numpy(matrices),
                         device, model.info['flip'], cfg['labels']['heatmap_sigma'],
                         bbox=torch.from_numpy(boxes), features=True)
        coords, f = xy.cpu().numpy(), f.cpu()
        raw = head_outputs(model.quality, f, device)
        tol = model.info['tolerance']
        prob, radius, _ = apply_calibration(raw, boxes, model.calibration, tol)
        # Scoped to this single-process evaluation. Do not modify the release.
        with torch.enable_grad(), patch.object(ranges, 'raw_halfwidth', single_image_widths):
            inputs = ranges.build_inputs(cfg, coords.astype(float), boxes.astype(float), f,
                                         raw, model.calibration, tol)
        k = posture.NAMES.index('shoulder_line')
        hw = ranges.calibrated(ranges.predict_raw(model.members, inputs, device),
                               [r['multiplier'] for r in model.head_info['measures']])
        ok, _ = posture.valid(torch.tensor(coords, dtype=torch.float64),
                              torch.ones(len(boxes), 69, dtype=torch.float64),
                              torch.as_tensor(ranges.min_segment_px(cfg, boxes)))
        widths = [float(np.degrees(v)) if valid and np.isfinite(v) else None
                  for v, valid in zip(hw[:, k], ok[:, k])]
    return zip(coords[:, :7].tolist(), prob[:, :7].tolist(), radius[:, :7].tolist(), widths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('data')
    p.add_argument('out')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--stress', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    model = load(args.model, args.device)
    rows = people(args.data)
    keys = list(rows)
    modes = ['base']
    if args.stress:
        # One annotated shoulder pair per image, independent of predictions.
        eligible = {}
        for key, a in rows.items():
            if min(a['keypoints'][17], a['keypoints'][20]) > 0:
                eligible.setdefault(key[0], key)
        keys = random.Random(20261213).sample(list(eligible.values()), 200)
        modes = ['roll', 'lowres', 'tight', 'shift', 'cut']
    start = time.perf_counter()
    with open(args.out, 'x', encoding='utf8') as out:
        for mode in modes:
            for offset in range(0, len(keys), args.batch):
                group = keys[offset:offset+args.batch]
                crops = []
                for key in group:
                    with Image.open(image_path(args.data, key)) as im:
                        crops.append(prepare(im.convert('RGB'), rows[key]['bbox'], model.locator.input_hw,
                                             model.config['augment']['padding'], mode))
                for key, result in zip(group, batch(model, crops), strict=True):
                    print(json.dumps([mode, *key, *result], allow_nan=False), file=out)
                out.flush()
                if offset % (args.batch*5) == 0 or offset+args.batch >= len(keys):
                    print(mode, offset+len(group), round(time.perf_counter()-start, 1), flush=True)


if __name__ == '__main__':
    main()
