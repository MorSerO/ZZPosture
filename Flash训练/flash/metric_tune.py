"""Posture-measure fine-tuning: a short extra stage after the main training, started from its best weights.

The heatmap loss stays as in the main run; `metric_weight` adds a loss on the posture measures (flash/posture.py)
computed from differentiable peak coordinates. A control run uses the identical stage with metric_weight 0,
so any difference between the two comes from the measure loss and not from the extra epochs.
Each run lives in work/metric_tune/<name>/ with its own checkpoint, best weights and logs.
"""
from __future__ import annotations
import json, math, time
import numpy as np
import torch
from safetensors.torch import load_file

from . import posture
from .build_data import load_role
from .codec import from_heatmap, gaussian_targets, heatmap_loss
from .common import GROUPS, Log, digest, resolve, sha256_file, today, workspace, write_json
from .dataset import Crops, EpochSampler, quiet_worker, to_input
from .evaluate import Metrics, evaluate_role, predict
from .measure_compare import CAP, unit
from .model import build, param_groups
from .train import EMA, StopRequest, atomic_torch_save, autocast, device_for, save_best, signature


def folder(config, name):
    return workspace(config) / 'metric_tune' / name


@torch.no_grad()
def measure_errors(model, config, role, device, data=None, limit=None, detail=False):
    """Prediction-minus-reference error of every posture measure, on human-labelled people only (original image).
    `capped_mae` limits each person's error to CAP units, because a ratio explodes when the predicted denominator
    collapses and a few people would then decide the score. With `detail` the per-person values are returned too."""
    if data is None:
        data = load_role(config, role)
    if limit:
        data = {k: v[:limit] for k, v in data.items()}
    loader = torch.utils.data.DataLoader(Crops(config, role, train=False, data=data), batch_size=config['train']['eval_batch'],
                                         num_workers=config['train']['workers'], worker_init_fn=quiet_worker)
    cfg = config['metric_tune']; diffs, masks, hits, seen = [], [], [], []; metrics = Metrics(); model.eval()
    for batch in loader:
        xy, _ = predict(model, batch['pixels'], batch['matrix'], device, config['train']['eval_flip'], config['labels']['heatmap_sigma'])
        xy = xy.cpu().double(); truth = batch['truth'].double(); gt = batch['gt']
        metrics.add(xy.numpy(), truth.numpy(), gt.numpy(), batch['bbox'].numpy())
        dist = torch.linalg.vector_norm(xy - truth, dim=-1) / torch.linalg.vector_norm(batch['bbox'][:, 2:].double(), dim=-1)[:, None]
        hits.append((dist <= 0.05) & (gt > 0)); seen.append(gt > 0)
        # Minimum segment in original pixels: the same fraction of the box diagonal as in the crop during training.
        diag = torch.linalg.vector_norm(batch['bbox'][:, 2:].double(), dim=-1)
        crop_diag = math.hypot(*config['model']['input_hw'])
        mask, _ = posture.valid(truth, gt.double(), cfg['min_segment_px'] / crop_diag * diag * config['augment']['padding'])
        diffs.append(posture.difference(posture.compute(xy), posture.compute(truth))); masks.append(mask)
    d = torch.cat(diffs).numpy(); m = torch.cat(masks).numpy(); out = {}
    cfg_unit = [unit(spec, cfg) for spec in posture.MEASURES]; scaled = np.full(d.shape, np.nan)
    for k, name in enumerate(posture.NAMES):
        x = np.abs(d[m[:, k], k])
        if posture.report_units(name) == 'deg':
            x = np.degrees(x)
        capped = np.minimum(x, CAP * cfg_unit[k]); scaled[m[:, k], k] = capped / cfg_unit[k]
        out[name] = {'count': int(len(x)), 'unit': posture.report_units(name), 'group': posture.group_of(name),
                     'mae': float(x.mean()) if len(x) else None, 'capped_mae': float(capped.mean()) if len(x) else None, 'median': float(np.median(x)) if len(x) else None,
                     'p90': float(np.percentile(x, 90)) if len(x) else None}
    if detail:
        return out, metrics.summary(), {'scaled': scaled, 'hits': torch.cat(hits).numpy(), 'seen': torch.cat(seen).numpy()}
    return out, metrics.summary()


def summary_score(errors, cfg, group=None):
    """Mean over measures (optionally one group) of the capped MAE divided by the measure's unit (lower is better).
    Units: angles cfg['angle_scale_deg'] degrees; ratios their own scale or cfg['ratio_scale']."""
    vals = []
    for m in posture.MEASURES:
        e = errors.get(m['name'])
        if e is None or e['capped_mae'] is None or (group and m['group'] != group):
            continue
        vals.append(e['capped_mae'] / unit(m, cfg))
    return float(np.mean(vals)) if vals else float('nan')


def run(config, name, metric_weight, resume=False, max_steps=None, limit_train=None, limit_val=None):
    cfg = config['metric_tune']; t = config['train']; device = device_for(config)
    out = folder(config, name); out.mkdir(parents=True, exist_ok=True); last = out / 'last.pt'
    if last.exists() and not resume:
        raise SystemExit(f'{last} exists. Use --resume, or move the folder away to start this run again.')
    if resume and not last.exists():
        raise SystemExit('No checkpoint to resume from.')
    base = resolve(cfg['init']) if cfg.get('init') else workspace(config) / 'checkpoints' / 'best.safetensors'
    if not base.is_file():
        raise SystemExit(f'No starting weights at {base}; finish the main training first.')
    base_sha = sha256_file(base)
    sig = digest([signature(config), cfg, metric_weight, base_sha, limit_train, limit_val])
    log = Log(out / 'train.log'); history = (out / 'history.jsonl').open('a', encoding='utf-8')
    data = load_role(config, 'train')
    if limit_train:
        data = {k: v[:limit_train] for k, v in data.items()}
    dataset = Crops(config, 'train', train=True, data=data); n = len(dataset)
    val = load_role(config, 'val')
    if limit_val:
        val = {k: v[:limit_val] for k, v in val.items()}
    per_step = t['batch_size'] * t['grad_accum']; total = math.ceil(n / per_step) * cfg['epochs']
    model = build(config).to(device); model.checkpointing = bool(t.get('checkpointing', False))
    opt = torch.optim.AdamW(param_groups(model, cfg['lr'], t['weight_decay'], t['layer_decay']), lr=cfg['lr'],
                            fused=device.type == 'cuda')
    epoch = position = step = 0; best = float('inf')
    if resume:
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['signature'] != sig:
            raise SystemExit('Settings, data or starting weights differ from the saved checkpoint; resume refused.')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        epoch, position, step, best = state['epoch'], state['position'], state['step'], state['best']
        ema = EMA(model, t['ema_decay']); ema.model.load_state_dict(state['ema']); torch.set_rng_state(state['torch_rng'])
        log('Resumed', epoch=epoch, position=position, step=step); del state
    else:
        model.load_state_dict(load_file(str(base))); model.to(device); ema = EMA(model, t['ema_decay'])
        log('Started from main-run best weights', file=str(base), sha256=base_sha, metric_weight=metric_weight)
    write_json(out / 'run.json', {'date': today(), 'name': name, 'metric_weight': metric_weight, 'signature': sig, 'base_sha256': base_sha,
                                  'settings': cfg, 'train_people': n, 'total_steps': total, 'measures': posture.NAMES})
    forward = torch.compile(model) if t.get('compile') and device.type == 'cuda' else model
    (out / 'STOP').unlink(missing_ok=True); stop = StopRequest(out / 'STOP')
    sigma = config['labels']['heatmap_sigma']; heat_hw = model.heatmap_hw(); in_hw = model.input_hw
    last_save = started = time.perf_counter()

    def checkpoint(reason):
        atomic_torch_save({'signature': sig, 'model': model.state_dict(), 'ema': ema.model.state_dict(), 'optimizer': opt.state_dict(),
                           'epoch': epoch, 'position': position, 'step': step, 'best': best, 'torch_rng': torch.get_rng_state()}, last)
        log('Checkpoint saved', reason=reason, epoch=epoch, position=position, step=step)

    def lr_scale(s):
        if s < cfg['warmup_steps']:
            return (s + 1) / cfg['warmup_steps']
        p = min(1.0, (s - cfg['warmup_steps']) / max(1, total - cfg['warmup_steps']))
        return cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * 0.5 * (1 + math.cos(math.pi * p))

    try:
        while epoch < cfg['epochs']:
            loader = torch.utils.data.DataLoader(dataset, batch_size=t['batch_size'], sampler=EpochSampler(n, config['seed'] + 101, epoch, position),
                                                 num_workers=t['workers'], pin_memory=device.type == 'cuda', prefetch_factor=4 if t['workers'] else None,
                                                 worker_init_fn=quiet_worker)
            model.train(); accum = 0; hm_losses, m_losses, m_counts = [], [], []; window = 0; window_start = time.perf_counter()
            for batch in loader:
                x = to_input(batch['pixels'], device)
                points = batch['points'].to(device); weights = batch['weights'].to(device)
                target, w = gaussian_targets(points, weights, in_hw, heat_hw, sigma)
                with autocast(device):
                    pred = forward(x)
                loss = heatmap_loss(pred, target, w, GROUPS); hm_losses.append(loss.item())
                if metric_weight > 0:
                    soft = from_heatmap(posture.soft_coordinates(pred.float(), cfg['window']), in_hw, heat_hw)
                    mloss, count = posture.metric_loss(soft, points, w, cfg)
                    loss = loss + metric_weight * mloss; m_losses.append(float(mloss)); m_counts.append(count)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                (loss / t['grad_accum']).backward()
                accum += 1; size = len(batch['index']); position += size; window += size
                if accum == t['grad_accum'] or position >= n:
                    s = lr_scale(step)
                    for g in opt.param_groups:
                        g['lr'] = cfg['lr'] * g['lr_scale'] * s
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t['grad_clip'])
                    opt.step(); opt.zero_grad(set_to_none=True); ema.update(model, step); step += 1; accum = 0
                    if step % t['log_every_steps'] == 0:
                        now = time.perf_counter()
                        record = {'epoch': epoch, 'position': position, 'step': step, 'heatmap_loss': float(np.mean(hm_losses)),
                                  'metric_loss': float(np.mean(m_losses)) if m_losses else None,
                                  'measures_per_batch': float(np.mean(m_counts)) if m_counts else None,
                                  'lr': cfg['lr'] * s, 'people_per_s': window / (now - window_start)}
                        history.write(json.dumps(record) + '\n'); history.flush(); log('Training', **record)
                        hm_losses, m_losses, m_counts = [], [], []; window = 0; window_start = now
                    if stop or (max_steps and step >= max_steps):
                        checkpoint('stop request' if stop else 'step limit'); return {'stopped': True, 'step': step}
                    if time.perf_counter() - last_save > t['save_every_minutes'] * 60:
                        checkpoint('periodic'); last_save = time.perf_counter()
            del loader
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            errors, location = measure_errors(ema.model, config, 'val', device, data=val)
            score = summary_score(errors, cfg)
            log('Validation', epoch=epoch, measure_score=score, pck05=location['all69']['pck05'], body=location['body17']['pck05'])
            history.write(json.dumps({'epoch': epoch, 'step': step, 'measure_score': score, 'measures': errors, 'location': location}) + '\n')
            history.flush()
            if score < best:   # both control and metric runs choose their epoch by the same measure score
                best = score
                save_best(ema.model, out, {'epoch': epoch, 'step': step, 'measure_score': score, 'measures': errors,
                                           'location': location, 'metric_weight': metric_weight, 'base_sha256': base_sha})
                log('New best weights', measure_score=score)
            epoch += 1; position = 0
            checkpoint('epoch end'); last_save = time.perf_counter()
        write_json(out / 'summary.json', {'state': 'complete', 'best_measure_score': best, 'steps': step})
        log('Fine-tuning finished', best=best)
        return {'stopped': False, 'best_measure_score': best}
    finally:
        history.close()


def paired_differences(details, images, bootstrap=2000, seed=20261211):
    """Image-level paired bootstrap of score and PCK differences between every pair of weights (first minus second)."""
    _, inv = np.unique(images, return_inverse=True); n = int(inv.max()) + 1
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=bootstrap).astype(float)
    w = np.vstack([np.ones(n), w])   # row 0 is the point estimate
    total = lambda x: w @ np.bincount(inv, weights=x, minlength=n)
    stats = {}
    for name, d in details.items():
        per = {}
        for k, m in enumerate(posture.MEASURES):
            ok = np.isfinite(d['scaled'][:, k])
            if ok.any():
                per.setdefault(m['group'], []).append(total(np.where(ok, d['scaled'][:, k], 0.0)) / total(ok.astype(float)))
        s = {g: np.mean(v, axis=0) for g, v in per.items()}; s['all'] = np.mean([x for v in per.values() for x in v], axis=0)
        for key, cols in (('pck05_all69', slice(None)), ('pck05_body17', slice(0, 17))):
            s[key] = 100 * total(d['hits'][:, cols].sum(1).astype(float)) / total(d['seen'][:, cols].sum(1).astype(float))
        stats[name] = s
    return {a: {b: {g: {'difference': float(stats[a][g][0] - stats[b][g][0]),
                        'ci95': [float(x) for x in np.percentile(stats[a][g][1:] - stats[b][g][1:], [2.5, 97.5])]}
                    for g in stats[a]} for b in stats if b != a} for a in stats}


def compare_runs(config, role, device, limit=None):
    """Measure errors and location accuracy of the main-run best weights and of every fine-tuning run's best weights."""
    candidates = {'main_best': workspace(config) / 'checkpoints' / 'best.safetensors'}
    root = workspace(config) / 'metric_tune'
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if (d / 'best.safetensors').is_file():
                candidates[d.name] = d / 'best.safetensors'
    data = load_role(config, role); table = {}; details = {}
    for name, path in candidates.items():
        if not path.is_file():
            continue
        model = build(config); model.load_state_dict(load_file(str(path))); model.to(device).eval()
        errors, location, details[name] = measure_errors(model, config, role, device, data=data, limit=limit, detail=True)
        table[name] = {'weights': str(path), 'measure_score': summary_score(errors, config['metric_tune']),
                       'group_scores': {g: summary_score(errors, config['metric_tune'], g) for g in posture.GROUP_NAMES},
                       'measures': errors,
                       'pck05': location['all69']['pck05'], 'body17_pck05': location['body17']['pck05'],
                       'face38_epe': location['face38']['epe'] if 'face38' in location else None}
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    differences = paired_differences(details, data['rel'][:limit]) if details else {}
    return table, differences
