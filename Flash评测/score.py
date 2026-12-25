"""Re-score the same people and COCO labels across all four pipelines."""
import argparse
import csv
import warnings
import json
from pathlib import Path
import numpy as np
from dataset import people, POINTS


def angle(x):
    d = x[:, 5]-x[:, 6]
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return np.where(np.linalg.norm(d, axis=1) > 0, a, np.nan)


def delta(a, b):
    return abs((a-b+90) % 180-90)


def read_mp(path, index, gt, diag):
    coords = np.full_like(gt, np.nan)
    distances = np.full(gt.shape[:2], np.nan)
    info = json.loads(path.with_name("summary.json").read_text(encoding="utf8"))
    assert info['n_gt_person'] == len(gt) and info['mode'] == 'crop'
    assert info['iou_threshold'] == .3 and info['pad'] == .25
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            i = index[int(r['image_id']), int(r['gt_index'])]
            if not int(r['matched']):
                continue
            j = POINTS.index(r['point'])
            shift = np.array([float(r['dx_px']), float(r['dy_px'])])
            assert not np.isfinite(coords[i, j]).any() and np.isfinite(gt[i, j]).all()
            assert abs(np.linalg.norm(shift)-float(r['dist_norm'])*diag[i]) < .009
            coords[i, j] = gt[i, j]+shift
            distances[i, j] = float(r['dist_norm'])
    return coords, info['n_matched_person'], distances


def stats(err, deg, mask, pairs):
    v = err[mask]
    a = deg[pairs & np.isfinite(deg)]
    return dict(points=len(v), pck05=100*np.mean(v <= .05), pck10=100*np.mean(v <= .10),
                shoulder_pck05=100*np.mean(err[:, 5:][mask[:, 5:]] <= .05),
                pairs=len(a), mae=np.mean(a), median=np.median(a), p95=np.percentile(a, 95))


def bootstrap(ids, diff, mask):
    # Paired image-level resampling. Denominator counts points or shoulder pairs.
    num, den = [np.bincount(ids, weights=x.reshape(len(ids), -1).sum(1))
                for x in (np.where(mask, diff, 0.), mask)]
    rng = np.random.default_rng(20261213)
    ix = rng.integers(0, len(num), (2000, len(num)))
    return np.percentile(num[ix].sum(1)/den[ix].sum(1), [2.5, 97.5]).tolist()


def evaluate(data, mp, folder):
    rows = people(data)
    index = {k: i for i, k in enumerate(rows)}
    ids = np.array([k[0] for k in rows])
    image_ix = np.unique(ids, return_inverse=True)[1]
    kp = np.array([a['keypoints'][:21] for a in rows.values()], float).reshape(-1, 7, 3)
    mask = kp[:, :, 2] > 0
    gt = np.where(mask[:, :, None], kp[:, :, :2], np.nan)
    diag = np.array([np.hypot(*a['bbox'][2:]) for a in rows.values()])
    truth = angle(gt)
    pairs = np.isfinite(truth)
    coords = {}
    count, errors = {}, {}
    for model, sub in [('lite', 'lite_crop'), ('full', 'crop_iou03'), ('heavy', 'heavy_crop')]:
        coords[model], count[model], errors[model] = read_mp(mp/sub/'per_image.csv', index, gt, diag)
    if [int(np.isfinite(e).sum()) for e in errors.values()] != [8421, 8433, 8115]:
        warnings.warn("Matched point counts differ from the archive. Check models and inputs.")
    base = [json.loads(s) for s in (folder/'base.jsonl').read_text().splitlines()]
    assert [(r[1], r[2]) for r in base if r[0] == 'base'] == list(rows)
    coords['flash'] = np.array([r[3] for r in base])
    assert np.isfinite(coords['flash']).all()
    count['flash'] = len(rows)
    width = np.array([r[6] for r in base], float)
    errors['flash'] = np.linalg.norm(coords['flash']-gt, axis=2)/diag[:, None]
    angles = {m: delta(angle(c), truth) for m, c in coords.items()}
    shared = np.logical_and.reduce([np.isfinite(e) for e in errors.values()])
    shared_pairs = np.logical_and.reduce([np.isfinite(a) for a in angles.values()])
    out = dict(images=len(set(ids)), persons=len(rows), targets=int(mask.sum()),
               shoulder_pairs=int(pairs.sum()), matched=count, common={}, own={}, all_pck05={})
    for m, e in errors.items():
        out['own'][m] = stats(e, angles[m], np.isfinite(e), pairs)
        out['all_pck05'][m] = 100*np.mean(e[mask] <= .05)
        out['common'][m] = stats(e, angles[m], shared, shared_pairs)
    visible = kp[:, :, 2] == 2
    out['visible_common'] = {m: stats(e, angles[m], shared & visible,
                                      shared_pairs & visible[:, 5] & visible[:, 6])
                             for m, e in errors.items()}
    out['flash_minus_heavy_ci'] = dict(
        pck_pp=bootstrap(image_ix, 100*((errors['flash'] <= .05).astype(float) -
                                       (errors['heavy'] <= .05)), shared),
        mae=bootstrap(image_ix, angles['flash']-angles['heavy'], shared_pairs))
    out['quality'] = {}
    for bound in [5, 10, 15, np.inf]:
        use = np.isfinite(angles['flash']) & np.isfinite(width) & (width > 0) & (width <= bound)
        a = angles['flash'][use]
        out['quality'][str(bound)] = dict(n=len(a), mae=np.mean(a), p95=np.percentile(a, 95),
                                          coverage=100*np.mean(a <= width[use]),
                                          within5=100*np.mean(a <= 5))
    out['stress'] = {}
    out['undefined_flash_angle'] = int(np.sum(pairs & ~np.isfinite(angles['flash'])))
    if (folder/'stress.jsonl').exists():
        by_mode, widths = {}, {}
        for line in (folder/'stress.jsonl').read_text().splitlines():
            m, i, j, xy, _, _, hw = json.loads(line)
            widths.setdefault(m, []).append(hw)
            d = by_mode.setdefault(m, {})
            assert index[i, j] not in d
            d[index[i, j]] = xy
        assert set(by_mode) == {'roll','lowres','tight','shift','cut'}
        idx = list(by_mode['roll'])
        assert len(set(ids[idx])) == len(idx) == 200
        for m, d in [('base', dict(zip(idx, coords['flash'][idx]))), *by_mode.items()]:
            assert list(d) == idx
            c = np.array(list(d.values()))
            e = np.linalg.norm(c-gt[idx], axis=2)/diag[idx, None]
            a = delta(angle(c), truth[idx])
            result = stats(e, a, mask[idx], pairs[idx])
            hw = width[idx] if m == 'base' else np.array(widths[m], float)
            assert np.isfinite(hw).any()
            keep = np.isfinite(a) & (hw > 0) & (hw <= 10)
            result.update(kept=int(keep.sum()), kept_mae=float(a[keep].mean()) if keep.any() else None,
                          kept_over5=int(np.sum(keep & (a > 5))),
                          all_over5=int(np.sum(a > 5)))
            out['stress'][m] = result
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data')
    p.add_argument('mp', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    result = evaluate(args.data, args.mp, args.folder)
    doc = json.dumps(result, indent=2, allow_nan=False)
    (args.folder/'scores.json').write_text(doc+'\n')
    print(doc)
