"""Turn the shared index (GT + five-teacher labels) into compact per-role label arrays.

The index is only read. For training people, every point keeps its human reference when one exists;
otherwise it takes the primary teacher's prediction, dropped when the review teacher disagrees by more
than `disagreement_norm` of the box diagonal (same rule as the old pipeline). Image locations are stored
relative to two roots (the local COCO/Open Images mirror and the GPA folder) so the data can move.
"""
from __future__ import annotations
import hashlib, json, math, sqlite3, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from PIL import Image

from .common import POINTS, ROOT, Log, digest, read_json, resolve, sha256_file, today, workspace, write_json

FAMILIES = ('coco2017', 'openimages', 'gpa')
ROLES = ('train', 'val', 'test', 'quality_train', 'quality_val', 'calibration_prob', 'calibration_set')


def connect(path):
    uri = Path(path).resolve().as_uri() + '?mode=ro&immutable=1'
    return sqlite3.connect(uri, uri=True)


def relative_image(row):
    """(family code, path relative to that family's root)."""
    uri = row['image_uri']
    family = row['source_family']
    if family == 'gpa':
        return 2, Path(uri).name
    parts = urlsplit(uri)
    name = parts.path.rsplit('/', 1)[-1]
    if family == 'coco2017':
        key = hashlib.sha256(uri.encode()).hexdigest()
        return 0, f'coco2017/{key[:2]}/{name}'
    if family == 'openimages':
        return 1, f'openimages/{name[:2]}/{name}'
    raise ValueError('Unknown source family ' + family)


def image_roots(config):
    return {0: resolve(config['local_images']), 1: resolve(config['local_images']), 2: resolve(config['gpa_images'])}


def as_array(value, dtype):
    if isinstance(value, str):
        value = json.loads(value)
    return np.asarray(value, dtype)


def build(config, log=None):
    log = log or Log(workspace(config) / 'logs' / 'build_data.log')
    index = resolve(config['index']); out = resolve(config['data_dir']); out.mkdir(parents=True, exist_ok=True)
    plan = read_json(ROOT / 'schemas/teacher_plan.json')['points']
    primary = {p['target_index']: p['primary_teacher'] for p in plan}
    review = {p['target_index']: p.get('review_teacher') for p in plan}
    labels = config['labels']; roots = image_roots(config)
    db = connect(index)
    meta = dict(db.execute('SELECT key,value FROM metadata'))
    teacher_runs = [tuple(r) for r in db.execute('SELECT teacher,signature,completed FROM teacher_runs ORDER BY teacher')]
    if not all(r[2] for r in teacher_runs):
        raise ValueError('Not every teacher run is complete in the index')
    summary = {'date': today(), 'index': str(index), 'index_fingerprint': meta['fingerprint'],
               'teacher_runs_digest': digest(teacher_runs), 'teacher_plan_sha256': sha256_file(ROOT / 'schemas/teacher_plan.json'),
               'gating': {'review_gating': labels['review_gating'], 'disagreement_norm': labels['disagreement_norm']}, 'roles': {}}
    for role in ROLES:
        started = time.perf_counter()
        sql = 'SELECT payload FROM samples WHERE role=?' + ('' if role == 'train' else ' AND gt>0') + ' ORDER BY id'
        rows = [json.loads(p) for (p,) in db.execute(sql, (role,))]
        n = len(rows)
        ids = np.array([r['sample_id'] for r in rows])
        family = np.zeros(n, np.uint8); rel = []; size = np.zeros((n, 2), np.int32)
        bbox = np.zeros((n, 4), np.float32); xy = np.zeros((n, POINTS, 2), np.float32); gt = np.zeros((n, POINTS), bool)
        located = [relative_image(r) for r in rows]

        def probe(item):
            # File checks over the WSL/Windows share are slow one by one, so run them in parallel.
            (code, path), r = item
            full = roots[code] / path
            if not full.is_file():
                return None
            if r.get('width'):
                return (r['width'], r['height'])
            with Image.open(full) as im:
                return im.size
        with ThreadPoolExecutor(32) as pool:
            sizes = list(pool.map(probe, zip(located, rows), chunksize=64))
        missing = sum(s is None for s in sizes)
        if missing:
            raise FileNotFoundError(f'{role}: {missing} image files are missing under the configured roots')
        for i, (r, (code, path), wh) in enumerate(zip(rows, located, sizes)):
            family[i] = code; rel.append(path); size[i] = wh
            if 'bbox' in r and r['bbox'] is not None:
                bbox[i] = r['bbox']
            else:
                a = r['bbox_norm']; w, h = size[i]
                bbox[i] = (a[0] * w, a[1] * h, a[2] * w, a[3] * h)
            xy[i] = as_array(r.get('keypoints', [[0, 0]] * POINTS), np.float32)
            gt[i] = as_array(r.get('reference_mask', [False] * POINTS), bool)
        rel = np.array(rel)
        if (bbox[:, 2:] <= 0).any():
            raise ValueError(f'{role}: non-positive person box')
        pseudo = np.zeros((n, POINTS), bool)
        if role == 'train':
            position = {s: i for i, s in enumerate(ids)}
            prim = np.full((n, POINTS, 2), np.nan, np.float32); rev = np.full((n, POINTS, 2), np.nan, np.float32)
            for teacher in sorted(set(primary.values()) | {t for t in review.values() if t}):
                as_primary = np.array([primary[j] == teacher for j in range(POINTS)])
                as_review = np.array([review[j] == teacher for j in range(POINTS)])
                count = 0
                for sid, ix, coords in db.execute('SELECT id,indices,xy FROM pseudo WHERE teacher=?', (teacher,)):
                    i = position.get(sid)
                    if i is None:
                        continue
                    j = np.frombuffer(ix, np.uint8).astype(np.int64); p = np.frombuffer(coords, np.float32).reshape(-1, 2)
                    sel = as_primary[j]; prim[i, j[sel]] = p[sel]
                    sel = as_review[j]; rev[i, j[sel]] = p[sel]
                    count += 1
                log('Teacher labels read', role=role, teacher=teacher, rows=count)
            diag = np.hypot(bbox[:, 2], bbox[:, 3])[:, None]
            have = np.isfinite(prim).all(-1)
            keep = have
            if labels['review_gating']:
                has_review = np.isfinite(rev).all(-1)
                gap = np.linalg.norm(np.nan_to_num(prim) - np.nan_to_num(rev), axis=-1) / diag
                keep = have & (~has_review | (gap <= labels['disagreement_norm']))
            pseudo = keep & ~gt
            xy = np.where(pseudo[..., None], np.nan_to_num(prim), xy)
            labelled = (gt | pseudo).any(1)
            dropped = int((~labelled).sum())
            ids, family, rel, size, bbox, xy, gt, pseudo = (a[labelled] for a in (ids, family, rel, size, bbox, xy, gt, pseudo))
            n = len(ids)
        else:
            dropped = 0
        if not np.isfinite(xy).all():
            raise ValueError(f'{role}: non-finite label coordinate')
        np.savez(out / f'{role}.npz', ids=ids, family=family, rel=rel, size=size, bbox=bbox, xy=xy, gt=gt, pseudo=pseudo)
        counts = {'people': int(n), 'dropped_without_labels': dropped,
                  'gt_points': int(gt.sum()), 'teacher_points': int(pseudo.sum()),
                  'by_family': {FAMILIES[c]: int((family == c).sum()) for c in range(3)},
                  'seconds': round(time.perf_counter() - started, 1)}
        summary['roles'][role] = counts
        log('Role built', role=role, **{k: v for k, v in counts.items() if k != 'by_family'})
    write_json(out / 'build.json', summary)
    return summary


def load_role(config, role):
    data = np.load(resolve(config['data_dir']) / f'{role}.npz')
    return {k: data[k] for k in data.files}
