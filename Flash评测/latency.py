"""Single-person wall time on CPU or GPU, excluding image decode and model load."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from dataset import image_path, people


def bench(predict, items, collect=None):
    for im, box in items[:5]:
        predict(im, box)
    ms = []
    for im, box in items[5:]:
        start = time.perf_counter()
        prediction = predict(im, box)
        ms.append(1000*(time.perf_counter()-start))
        if collect is not None:
            collect.append(prediction)
    return dict(n=len(ms), median_ms=round(float(np.median(ms)), 2),
                p95_ms=round(float(np.percentile(ms, 95)), 2))


def run_mp(folder, items):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    def predict(im, box):
        x, y, w, h = box
        cx, cy, r = x+w/2, y+h/2, max(w, h)*.75
        l, t = int(np.floor(cx-r)), int(np.floor(cy-r))
        rgb = np.asarray(im.crop((l, t, int(np.ceil(cx+r)), int(np.ceil(cy+r)))))
        return model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    results = {}
    for tier in ['lite', 'full', 'heavy']:
        path = Path(folder)/f'pose_landmarker_{tier}.task'
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.CPU),
            num_poses=5, min_pose_detection_confidence=.3, min_pose_presence_confidence=.3,
            min_tracking_confidence=.3)
        with vision.PoseLandmarker.create_from_options(opts) as model:
            results[tier] = bench(predict, items)
    return results


if __name__ == '__main__':
    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument('engine', choices=['mp', 'flash'])
    p.add_argument('folder')
    p.add_argument('data')
    p.add_argument('out')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cpu')
    p.add_argument('--compare', help='Check single-image Flash predictions against base.jsonl')
    args = p.parse_args()
    rows = people(args.data)
    keys = random.Random(20261213).sample(list(rows), 55)
    items = [(Image.open(image_path(args.data, k)).convert('RGB'), rows[k]['bbox']) for k in keys]
    if args.engine == 'mp':
        if args.device != 'cpu' or args.compare:
            p.error('MediaPipe timing only supports CPU without --compare')
        result = run_mp(args.folder, items)
    else:
        import torch
        from run_flash import load
        torch.set_num_threads(4)
        model = load(args.folder, args.device)
        predictions = []
        result = {'flash': bench(model.predict, items, predictions)}
        if args.compare:
            from retake import shoulder_check
            lookup = {(r[1], r[2]): r for r in map(json.loads, Path(args.compare).read_text().splitlines())}
            changes, distances, widths = 0, [], []
            for k, pred in zip(keys[5:], predictions, strict=True):
                ref = lookup[k]
                xy = [[p['x'], p['y']] for p in pred['points'][:7]]
                distances.extend(np.linalg.norm(np.array(xy)-ref[3], axis=1))
                hw = next(m['halfwidth95'] for m in pred['measures'] if m['measure'] == 'shoulder_line')
                if hw is not None and ref[6] is not None:
                    widths.append(abs(hw-ref[6]))
                keep = shoulder_check(pred)['action'] == 'show_with_range'
                changes += int(keep != (ref[6] is not None and 0 < ref[6] <= 10))
            result['single_vs_batch'] = dict(changed=changes, mean_distance_px=float(np.mean(distances)),
                                              comparable=len(widths), mean_width_diff=float(np.mean(widths)))
    print(result)
    Path(args.out).write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
