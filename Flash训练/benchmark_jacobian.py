"""Paired single-person timings for the published Flash interface, with fixed COCO inputs."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'huggingface'))
from flash_pose import FlashPose, pipeline, ranges


def stacked(xy):
    """Reference jacobian from 084f6c61."""
    x = torch.as_tensor(np.asarray(xy, np.float64)).requires_grad_(True)
    v = ranges.posture.compute(x)
    out = []
    for k in range(ranges.N_MEASURES):
        g, = torch.autograd.grad(v[:, k].sum(), x, retain_graph=k + 1 < ranges.N_MEASURES)
        ids = ranges.PAIR_POINT[ranges.PAIR_MEASURE == k]
        out.append(torch.nan_to_num(g[:, ids], nan=0.0, posinf=0.0, neginf=0.0))
    return torch.cat(out, 1)


def inputs(data):
    ids = [int(i) for i in (data / 'ids.txt').read_text().splitlines()]
    canonical = ''.join(f'{i:012d}\n' for i in ids).encode()
    if hashlib.sha256(canonical).hexdigest() != 'c97d90e16573cdb9ba8c0ce8f144b0545cc300f5e56dc7c7a038dc385f5a2994':
        raise ValueError('Expected the 1000 image IDs from PR #1')
    groups = defaultdict(list)
    doc = json.loads((data / 'person_keypoints_val2017.json').read_text(encoding='utf8'))
    for a in doc['annotations']:
        if not a['iscrowd'] and a['num_keypoints'] > 0 and min(a['bbox'][2:]) > 0:
            groups[a['image_id']].append(a['bbox'])
    people = [(i, box) for i in sorted(ids) for box in groups[i]]
    if len(people) != 2833:
        raise ValueError('Check annotation file')
    for i, box in random.Random(20261213).sample(people, 55):
        with Image.open(data / 'val2017' / f'{i:012d}.jpg') as im:
            yield im.convert('RGB'), box


def timed(fn, name, elapsed, sync):
    @wraps(fn)
    def measure(*args, **kwargs):
        sync()
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        sync()
        elapsed[name] += (time.perf_counter() - start) * 1000
        return result
    return measure


def predict(model, item, jacobian, profile, sync):
    elapsed = defaultdict(float)

    def capture(xy):
        nonlocal jac
        jac = jacobian(xy)
        return jac

    jac = None
    with ExitStack() as stack:
        stack.enter_context(patch.object(ranges, 'jacobian', capture))
        if profile:
            for obj, key in [(Image.Image, 'transform'), (pipeline, 'infer'),
                             (pipeline, 'head_outputs'), (pipeline, 'apply_calibration'),
                             (ranges, 'raw_halfwidth'), (ranges, 'jacobian'),
                             (pipeline, 'predict_raw')]:
                stack.enter_context(patch.object(obj, key, timed(getattr(obj, key), key, elapsed, sync)))
        result = timed(model.predict, 'total', elapsed, sync)(*item)
    return result, elapsed, jac


def verify(a, b):
    if len(a['points']) != 69 or len(a['measures']) != 37 or a['points'] != b['points']:
        raise AssertionError('Point outputs or sizes differ')
    diffs = []
    for left, right in zip(a['measures'], b['measures'], strict=True):
        x, y = left['halfwidth95'], right['halfwidth95']
        if left != dict(right, halfwidth95=x):
            raise AssertionError('Measure values differ')
        if x != y:
            if x is None or y is None or not np.isclose(x, y, rtol=1e-5, atol=1e-8):
                raise AssertionError((left['measure'], x, y))
            if left['measure'] == 'shoulder_line' and (x <= 10) != (y <= 10):
                raise AssertionError('Shoulder decision changed')
            diffs.append(abs(x-y))
    return diffs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights', type=Path)
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    p.add_argument('--repeat', action='store_true', help='Compare two unchanged optimized calls as a control')
    args = p.parse_args()
    torch.set_num_threads(4)
    sync = torch.cuda.synchronize if args.device == 'cuda' else lambda: None
    items = list(inputs(args.data))
    model = FlashPose.from_pretrained(args.weights, device=args.device)
    variants = [('original', stacked), ('optimized', ranges.jacobian)]
    if args.repeat:
        variants = [('optimized_a', ranges.jacobian), ('optimized_b', ranges.jacobian)]
    report = dict(device=args.device, torch=torch.__version__, threads=torch.get_num_threads())
    stages = [('warmup', items[:5]), ('paired', items[5:])]
    if not args.repeat:
        stages.append(('profile', items[5:15]))
    for stage, subset in stages:
        diffs = []
        samples = defaultdict(lambda: defaultdict(list))
        for i, item in enumerate(subset):
            results = []
            for name, fn in (variants if i % 2 == 0 else variants[::-1]):
                result, elapsed, jac = predict(model, item, fn, stage == 'profile', sync)
                results.append((result, jac))
                for key, ms in elapsed.items():
                    samples[name][key].append(ms)
            if not torch.equal(results[0][1], results[1][1]):
                raise AssertionError(f'Jacobian mismatch at {stage} {i}')
            diffs.extend(verify(results[0][0], results[1][0]))
            if (i+1) % 5 == 0:
                print(stage, i+1, 'checks passed', flush=True)
        report[stage] = {'n': len(subset), 'jacobian_equal': True, 'width_diffs': len(diffs),
                         'max_abs_width_diff': max(diffs, default=0.)}
        for name, records in samples.items():
            report[stage][name] = {key: dict(median_ms=round(float(np.median(ms)), 3),
                                               p95_ms=round(float(np.percentile(ms, 95)), 3))
                                   for key, ms in records.items()}
        print(report[stage], flush=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
