"""Compare desktop measurement with and without reusing the initial body prediction."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posture_harness import config
from posture_harness.desktop.core import Desktop, SharedEngine
from posture_harness.engine import widen_box


class CountingEngine(SharedEngine):
    calls = 0

    def predict(self, image, box):
        self.calls += 1
        return super().predict(image, box)

    def original(self, image, box):
        first = self.predict(image, box)
        final = widen_box(first, image.size, box) or box
        return final, self.measure(image, final)


def run_one(desk, name, method, sync):
    engine = desk.engine
    engine.calls = 0
    with patch.object(engine, 'measure_with_expansion', method):
        sync()
        start = time.perf_counter()
        view = desk.measure_only(name)
        sync()
        ms = 1000 * (time.perf_counter() - start)
    view.pop('owner')  # unique request ID
    return ms, engine.calls, view


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('detector', type=Path)
    p.add_argument('data', type=Path)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--count', type=int, default=20)
    args = p.parse_args()
    torch.set_num_threads(4)
    cfg = dict(config.DEFAULTS, flash_model=str(args.model.resolve()), detector=str(args.detector.resolve()),
               photos=str((args.data/'val2017').resolve()), device=args.device)
    ids = (args.data/'ids.txt').read_text().splitlines()
    if not 1 <= args.count <= len(ids) - 2:
        p.error('count must be positive and leave two images for warmup')
    selected = random.Random(20261218).sample(sorted(map(int, ids)), args.count+2)
    engine = CountingEngine(cfg)
    desk = Desktop(cfg, engine)
    sync = torch.cuda.synchronize if args.device == 'cuda' else lambda: None
    methods = [('old', engine.original), ('new', engine.measure_with_expansion)]
    timings = {'old': [], 'new': []}
    calls = Counter()
    people = Counter()
    changed = Counter()
    try:
        for i, image_id in enumerate(selected):
            runs = {k: run_one(desk, f'{image_id:012d}.jpg', fn, sync)
                    for k, fn in (methods if i % 2 == 0 else methods[::-1])}
            if i < 2:
                continue
            a, b = runs['old'], runs['new']
            if a[1] != 3 or b[1] not in (2, 3):
                raise AssertionError('Unexpected Flash invocation count')
            calls[b[1]] += 1
            people[min(2, len(b[2]['people']))] += 1
            changed.update(k for k in a[2].keys() | b[2].keys()
                           if k not in a[2] or k not in b[2] or a[2][k] != b[2][k])
            for key, (ms, _, _) in runs.items():
                timings[key].append(ms)
            print(i-1, 'of', args.count, file=sys.stderr, flush=True)
    finally:
        desk.close()
    stats = {k: dict(median_ms=round(float(np.median(v)), 2),
                     p95_ms=round(float(np.percentile(v, 95)), 2)) for k, v in timings.items()}
    print(json.dumps(dict(device=args.device, samples=args.count, new_call_counts=calls,
                          detected_0_1_many=people, changed_fields=changed, **stats), indent=2))


if __name__ == '__main__':
    main()
