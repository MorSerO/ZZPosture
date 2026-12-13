"""Confidence stages after locator training: `quality` (train the error head) and `calibrate`,
plus confidence-aware evaluation and single-image prediction."""
from __future__ import annotations
import copy, os
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from .build_data import load_role
from .common import GROUPS, POINTS, Log, read_json, resolve, sha256_file, today, workspace, write_json
from .dataset import Crops, box_center_size, crop_matrix, quiet_worker
from .evaluate import Metrics
from .model import build
from .quality import (DIAGNOSTICS, QualityHead, apply_calibration, confidence_metrics, fit_radii,
                      fit_temperatures, infer, normalized_error, quality_loss)


def paths(config):
    c = workspace(config) / 'checkpoints'
    locator = resolve(config['locator_weights']) if config.get('locator_weights') else c / 'best.safetensors'
    return {'locator': locator, 'quality': c / 'quality.safetensors', 'quality_info': c / 'quality.json',
            'calibration': c / 'calibration.json'}


def load_locator(config, device, path=None):
    path = path or paths(config)['locator']
    if not path.is_file():
        raise SystemExit(f'No locator weights at {path}; finish training first.')
    model = build(config); model.load_state_dict(load_file(str(path))); model.to(device).eval()
    return model, sha256_file(path)


@torch.no_grad()
def extract(model, config, role, device, data=None, log=None):
    """Run the frozen locator over a labelled role; keep coordinates, per-point features and references."""
    q = config['quality']
    dataset = Crops(config, role, train=False, data=data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config['train']['eval_batch'], num_workers=config['train']['workers'],
                                         worker_init_fn=quiet_worker)
    xy, feats, truth, gt, bbox = [], [], [], [], []
    for batch in loader:
        p, _, f = infer(model, batch['pixels'], batch['matrix'], device, q['flip'], config['labels']['heatmap_sigma'],
                        bbox=batch['bbox'], features=True)
        xy.append(p.cpu().numpy()); feats.append(f.half().cpu())
        truth.append(batch['truth'].numpy()); gt.append(batch['gt'].numpy()); bbox.append(batch['bbox'].numpy())
    out = {'xy': np.concatenate(xy), 'features': torch.cat(feats), 'truth': np.concatenate(truth),
           'gt': np.concatenate(gt), 'bbox': np.concatenate(bbox)}
    out['error'] = normalized_error(out['xy'], out['truth'], out['bbox'], q['tolerance'])
    if log:
        log('Features extracted', role=role, people=len(out['xy']), reference_points=int(out['gt'].sum()))
    return out


def head_outputs(head, features, device, batch=512):
    head.eval(); outs = {k: [] for k in ('mean', 'q50', 'q95', 'logit')}
    with torch.no_grad():
        for i in range(0, len(features), batch):
            o = head(features[i:i + batch].to(device))
            for k in outs:
                outs[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def train_quality(config, device, data=None):
    """data: optional {'quality_train': ..., 'quality_val': ...} label arrays (tests)."""
    q = config['quality']; p = paths(config)
    log = Log(workspace(config) / 'logs' / 'quality.log')
    model, locator_sha = load_locator(config, device)
    torch.manual_seed(config['seed'])
    sets = {r: extract(model, config, r, device, (data or {}).get(r), log) for r in ('quality_train', 'quality_val')}
    tr, va = sets['quality_train'], sets['quality_val']
    head = QualityHead(tr['features'].shape[-1], q['hidden']).to(device)
    head.set_normalization(tr['features'].to(device), torch.from_numpy(tr['gt']).to(device))
    opt = torch.optim.AdamW(head.parameters(), lr=q['lr'], weight_decay=q['weight_decay'])
    tf, te, tm = tr['features'], torch.from_numpy(tr['error']).float(), torch.from_numpy(tr['gt'])
    vf, ve, vm = va['features'].to(device), torch.from_numpy(va['error']).float().to(device), torch.from_numpy(va['gt']).to(device)
    gen = torch.Generator().manual_seed(config['seed']); best = (float('inf'), None, -1)
    for epoch in range(q['epochs']):
        head.train()
        for idx in torch.randperm(len(tf), generator=gen).split(q['batch_people']):
            loss = quality_loss(head(tf[idx].to(device)), te[idx].to(device), tm[idx].to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            val = float(quality_loss(head(vf), ve, vm))
        if val < best[0]:
            best = (val, copy.deepcopy(head.state_dict()), epoch)
        log('Quality epoch', epoch=epoch, train_loss=float(loss), val_loss=val)
    head.load_state_dict(best[1])
    tmp = p['quality'].with_name('quality.safetensors.tmp')
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(tmp)); os.replace(tmp, p['quality'])
    raw = head_outputs(head, va['features'], device)
    info = {'date': today(), 'locator_sha256': locator_sha, 'quality_sha256': sha256_file(p['quality']),
            'flip': q['flip'], 'tolerance': q['tolerance'], 'hidden': q['hidden'], 'features': ['pooled_head_256', *DIAGNOSTICS],
            'in_dim': int(tr['features'].shape[-1]), 'best_epoch': best[2], 'val_loss': best[0],
            'train_people': int(len(tf)), 'val_people': int(len(va['xy'])),
            'val_uncalibrated_brier': float(((1 / (1 + np.exp(-raw['logit'][va['gt']])) - (va['error'][va['gt']] <= 1)) ** 2).mean())}
    write_json(p['quality_info'], info); log('Quality head saved', **{k: info[k] for k in ('best_epoch', 'val_loss')})
    return info


def load_head(config, device, locator_sha):
    p = paths(config)
    if not p['quality'].is_file():
        raise SystemExit('No quality head; run quality first.')
    info = read_json(p['quality_info'])
    if info['locator_sha256'] != locator_sha:
        raise SystemExit('The quality head was trained for different locator weights; run quality again.')
    if sha256_file(p['quality']) != info['quality_sha256']:
        raise SystemExit('quality.safetensors differs from quality.json')
    head = QualityHead(info['in_dim'], info['hidden']); head.load_state_dict(load_file(str(p['quality']))); head.to(device).eval()
    return head, info


def calibrate(config, device, data=None):
    q = config['quality']; p = paths(config); log = Log(workspace(config) / 'logs' / 'quality.log')
    model, locator_sha = load_locator(config, device); head, info = load_head(config, device, locator_sha)
    prob_set = extract(model, config, 'calibration_prob', device, (data or {}).get('calibration_prob'), log)
    rad_set = extract(model, config, 'calibration_set', device, (data or {}).get('calibration_set'), log)
    a = head_outputs(head, prob_set['features'], device); b = head_outputs(head, rad_set['features'], device)
    cal = {'date': today(), 'locator_sha256': locator_sha, 'quality_sha256': info['quality_sha256'], 'flip': info['flip'],
           'tolerance': info['tolerance'], 'coverage': q['coverage'], 'min_reference': q['min_reference'],
           'probability': fit_temperatures(a['logit'], prob_set['error'], prob_set['gt'], q['min_reference']),
           'radius': fit_radii(b['q95'], rad_set['error'], rad_set['gt'], q['coverage'], q['min_reference'])}
    write_json(p['calibration'], cal)
    done = [j for j in range(POINTS) if cal['probability'][j]['temperature'] is not None and cal['radius'][j]['multiplier'] is not None]
    log('Calibration saved', calibrated_points=len(done))
    return cal


def load_all(config, device, locator_path=None):
    model, locator_sha = load_locator(config, device, locator_path)
    head, info = load_head(config, device, locator_sha)
    cal = read_json(paths(config)['calibration']) if paths(config)['calibration'].is_file() else None
    if cal is None:
        raise SystemExit('No calibration; run calibrate first.')
    if cal['locator_sha256'] != locator_sha or cal['quality_sha256'] != info['quality_sha256']:
        raise SystemExit('Calibration belongs to other weights; run calibrate again.')
    return model, head, info, cal


def evaluate_confidence(config, role, device, data=None, limit=None):
    """Location metrics plus how well the confidence matches the real errors on a labelled role."""
    model, head, info, cal = load_all(config, device)
    if data is None:
        data = load_role(config, role)
    if limit:
        data = {k: v[:limit] for k, v in data.items()}
    ext = extract(model, config, role, device, data)
    raw = head_outputs(head, ext['features'], device)
    prob, radius, expected = apply_calibration(raw, ext['bbox'], cal, info['tolerance'])
    err_px = np.linalg.norm(ext['xy'] - ext['truth'], axis=-1)
    metrics = Metrics(); metrics.add(ext['xy'], ext['truth'], ext['gt'], ext['bbox'])
    conf = {'all': confidence_metrics(prob, radius, expected, err_px, ext['error'], ext['gt'])}
    for name, ix in GROUPS.items():
        mask = np.zeros_like(ext['gt']); mask[:, ix] = ext['gt'][:, ix]
        conf[name] = confidence_metrics(prob, radius, expected, err_px, ext['error'], mask)
    return {'location': metrics.summary(), 'confidence': conf, 'flip_test': info['flip'], 'tolerance': info['tolerance']}


def predict_image(config, device, image_path, box=None):
    """Coordinates and calibrated confidence for one person in one image. box: x,y,w,h in pixels (default: whole image)."""
    model, head, info, cal = load_all(config, device)
    schema = read_json(resolve('schemas/target69.json'))
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    box = np.asarray(box if box is not None else (0, 0, image.width, image.height), np.float32)
    center, size = box_center_size(box, model.input_hw, config['augment']['padding'])
    matrix = crop_matrix(center, size, model.input_hw); inverse = np.linalg.inv(matrix)
    crop = image.transform((model.input_hw[1], model.input_hw[0]), Image.Transform.AFFINE, tuple(inverse[:2].reshape(-1)),
                           resample=Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.asarray(crop, np.uint8).copy())[None]
    xy, peak, f = infer(model, pixels, torch.from_numpy(matrix.astype(np.float32))[None], device, info['flip'],
                        config['labels']['heatmap_sigma'], bbox=torch.from_numpy(box)[None], features=True)
    raw = head_outputs(head, f.cpu(), device)
    prob, radius, expected = apply_calibration(raw, box[None], cal, info['tolerance'])
    points = []
    for j, meta in enumerate(schema['points']):
        has = bool(np.isfinite(prob[0, j]) and np.isfinite(radius[0, j]))
        points.append({'index': j, 'id': meta['id'], 'label': meta['label'],
                       'x': float(xy[0, j, 0]), 'y': float(xy[0, j, 1]), 'heatmap_peak': float(peak[0, j]),
                       'probability_within_tolerance': float(prob[0, j]) if has else None,
                       'radius95_px': float(radius[0, j]) if has else None,
                       'expected_error_px': float(expected[0, j]) if has else None})
    out = {'image': str(image_path), 'box_xywh': box.tolist(), 'flip_test': info['flip'],
           'tolerance': f"{info['tolerance']} x box diagonal", 'coverage_target': cal['coverage'], 'points': points}
    from . import measure_confidence, measure_head   # posture measures with 95% ranges, once measure-calibrate has run
    loaded = (model, head, info, cal); mc = measure_confidence.load_measure_calibration(config, loaded)
    if mc is not None:
        person = xy[0].cpu().numpy(); ours = measure_head.load(config, device, loaded); hw = None   # joint head if trained
        if ours is not None:
            hw = measure_head.for_person(config, person, box, f.cpu(), raw, loaded, ours, device)
        out['measure_range_method'] = 'propagation' if ours is None else 'joint'
        out['measures'] = measure_confidence.for_person(config, person, radius[0], box, mc, hw)
    return out
