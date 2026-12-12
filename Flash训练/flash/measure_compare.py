"""Posture-measure accuracy on the fixed 133-point test set: Flash weights (main run and every metric-tune run)
against the teacher models and the per-point primary-teacher combination that produced Flash's pseudo-labels.

All models are scored on the same people for each measure. Teachers ran without flip test, so Flash is run
without flip test as well. GPA measures have no reference on this set and are left out. Differences come with an
image-level paired bootstrap interval.

Ratio measures can explode when a model puts the two points of a denominator on top of each other (the label
denominator is gated, the prediction is not), so a few people would dominate a plain mean. Every per-person error is
therefore capped at CAP units (angles: CAP x angle_scale_deg degrees; ratios: CAP x their scale) before averaging; the
median and the share of people within one unit are reported as well.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from safetensors.torch import load_file

from . import posture
from .common import read_json, resolve, workspace
from .dataset import Crops
from .evaluate import predict, teacher_predictions, teacher_test_set, SUBSET
from .measure_confidence import min_segment_px, to_report
from .model import build

COMBINATION = 'teacher_combination'
CAP = 5.0


def flash_candidates(config):
    out = {'flash_main': workspace(config) / 'checkpoints' / 'best.safetensors'}
    root = workspace(config) / 'metric_tune'
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if (d / 'best.safetensors').is_file():
                out['flash_' + d.name] = d / 'best.safetensors'
    return {k: v for k, v in out.items() if v.is_file()}


@torch.no_grad()
def flash_predict(path, config, data, device, flip):
    model = build(config); model.load_state_dict(load_file(str(path))); model.to(device).eval()
    cfg = {**config, 'gpa_images': '/', 'local_images': '/'}   # paths in `rel` are absolute here
    loader = torch.utils.data.DataLoader(Crops(cfg, 'test133', train=False, data=data), batch_size=config['train']['eval_batch'],
                                         num_workers=config['train']['workers'])
    out = [predict(model, b['pixels'], b['matrix'], device, flip, config['labels']['heatmap_sigma'])[0].cpu().numpy() for b in loader]
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return np.concatenate(out)


def combination(teachers):
    """Each of the 61 points from its primary teacher (the pseudo-label source used in training)."""
    plan = read_json(resolve('schemas/teacher_plan.json'))['points']
    out = np.full_like(next(iter(teachers.values())), np.nan)
    for j in range(61):
        out[:, j] = teachers[plan[j]['primary_teacher']][:, j]
    return out


def unit(m, cfg):
    if m['kind'] in posture.ANGLE_KINDS:
        return cfg['angle_scale_deg']
    return m['scale'] if m['scale'] is not None else cfg['ratio_scale']


def compare(config, device, flip=False, bootstrap=2000, seed=20261211):
    people, data, src = teacher_test_set()
    preds = {name: flash_predict(path, config, data, device, flip)[:, :61] for name, path in flash_candidates(config).items()}
    if not preds:
        raise SystemExit('No Flash weights found.')
    teachers = teacher_predictions(people, src)
    preds.update(teachers); preds[COMBINATION] = combination(teachers)
    n = len(people)
    truth = torch.as_tensor(data['xy'], dtype=torch.float64)
    mask, _ = posture.valid(truth, torch.as_tensor(data['gt'], dtype=torch.float64), torch.as_tensor(min_segment_px(config, data['bbox'])))
    mask = mask.numpy(); ref = posture.compute(truth)
    errors = {}
    for name, p in preds.items():
        full = np.full((n, 69, 2), np.nan); full[:, :61] = p
        errors[name] = posture.difference(posture.compute(torch.as_tensor(full)), ref).abs().numpy()

    cfg = config['metric_tune']; rows = []; measures = []
    for k, m in enumerate(posture.MEASURES):
        if m['group'] == 'trunk' and m['name'].startswith('gpa_'):
            continue
        models = [name for name in preds if np.isfinite(errors[name][mask[:, k], k]).all()]
        common = mask[:, k].copy()
        for name in models:
            common &= np.isfinite(errors[name][:, k])
        if common.sum() == 0:
            continue
        measures.append((k, m, models, common))
        row = {'measure': m['name'], 'group': m['group'], 'unit': posture.report_units(m['name']), 'count': int(common.sum()),
               'mae': {}}   # mae: mean of errors capped at CAP units
        u = unit(m, cfg); row['median'] = {}; row['within_unit'] = {}; row['unit_size'] = u
        for name in models:
            e = to_report(m['name'], errors[name][common, k])
            row['mae'][name] = float(np.minimum(e, CAP * u).mean())
            row['median'][name] = float(np.median(e)); row['within_unit'][name] = float((e <= u).mean())
        rows.append(row)

    # Image-level paired bootstrap of the group scores (mean over measures of MAE / unit; lower is better).
    image_of = np.array([a for a in read_ids(people)])
    images, inv = np.unique(image_of, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(images), np.full(len(images), 1 / len(images)), size=bootstrap).astype(float)
    groups = ['all'] + [g for g in posture.GROUP_NAMES if any(m['group'] == g for _, m, _, _ in measures)]
    scores, boots = {}, {}
    for name in preds:
        scores[name], boots[name] = {}, {}
        for g in groups:
            sel = [(k, m, c) for k, m, models, c in measures if name in models and (g == 'all' or m['group'] == g)]
            if g == 'all' and name == 'sapiens2-5b':
                sel = []   # no face measures: an 'all' score would not be comparable
            if not sel:
                continue
            point, b = [], []
            for k, m, c in sel:
                e = np.minimum(np.where(c, to_report(m['name'], errors[name][:, k]), 0.0) / unit(m, cfg), CAP)
                s = np.bincount(inv, weights=e, minlength=len(images)); cnt = np.bincount(inv, weights=c.astype(float), minlength=len(images))
                point.append(s.sum() / cnt.sum()); b.append((w @ s) / (w @ cnt))
            scores[name][g] = float(np.mean(point)); boots[name][g] = np.mean(b, axis=0)
    diffs = {}
    for f in [x for x in preds if x.startswith('flash_')]:
        diffs[f] = {}
        for name in preds:
            if name == f:
                continue
            diffs[f][name] = {g: {'flash_minus_model': scores[f][g] - scores[name][g],
                                  'ci95': [float(x) for x in np.percentile(boots[f][g] - boots[name][g], [2.5, 97.5])]}
                              for g in scores[name] if g in scores[f]}
    return {'people': n, 'images': int(len(images)), 'flip_test_flash': flip, 'bootstrap': bootstrap, 'seed': seed,
            'score_definition': 'mean over measures of capped MAE / unit (per-person error capped at %g units; angles %s deg, '
                                'ratios their scale or %s); lower is better' % (CAP, cfg['angle_scale_deg'], cfg['ratio_scale']),
            'scores': scores, 'differences': diffs, 'measures': rows}


def read_ids(people):
    ann = read_json(SUBSET / 'annotations.json'); anns = {a['id']: a for a in ann['annotations']}
    return [anns[a]['image_id'] for a in people]
