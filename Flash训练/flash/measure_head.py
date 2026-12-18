"""Joint uncertainty: a small network that predicts the error range of each posture measure directly.

measure_confidence.py propagates the per-point radii as if the points erred independently and in every direction alike.
Here the locator and the point-quality head stay frozen and a small network looks at all points of a measure together:
their image features, their predicted errors, how strongly (and in which direction) each point moves the measure, the
segment lengths and the propagated half-width. It outputs log(error quantile / propagated half-width), so the zero
output is exactly the propagation method and the network only learns the correction.

  train      quality_train people, human labels only; epoch chosen on quality_val.
             The point-quality head was itself trained on quality_train, where its outputs are too optimistic, so the
             training inputs come from K-fold heads that never saw the person.
  calibrate  per-measure split-conformal multiplier on calibration_prob, the same people and rule as the propagation
             method, so the two can be compared directly.

The measure values do not change. A range describes the distance to what a human annotator would mark on the same photo.
"""
from __future__ import annotations
import copy, math, os
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from . import posture
from .build_data import load_role
from .common import Log, read_json, sha256_file, today, workspace, write_json
from .confidence import extract, head_outputs, load_all, paths
from .measure_compare import CAP, unit
from .measure_confidence import conformal, min_segment_px, raw_halfwidth, to_report
from .measure_confidence import settings as propagation_settings
from .quality import QualityHead, apply_calibration, quality_loss

LEVELS = (0.5, 0.8, 0.95)
DEFAULTS = {'epochs': 40, 'batch_people': 256, 'lr': 1e-3, 'weight_decay': 0.05, 'hidden': 192, 'image_dim': 64, 'dropout': 0.3,
            'folds': 5, 'members': 5, 'image_features': True}
PAIRS = [(k, j) for k, m in enumerate(posture._R) for j in posture._all_ids(m)]   # (measure, point) pairs
PAIR_MEASURE = torch.tensor([k for k, _ in PAIRS]); PAIR_POINT = torch.tensor([j for _, j in PAIRS])
N_MEASURES = len(posture.NAMES)
EPS = 1e-6


def settings(config):
    return {**DEFAULTS, **config.get('measure_head', {})}


def files(config):
    c = workspace(config) / 'checkpoints'
    return c / 'measure_head.safetensors', c / 'measure_head.json'


def units(config):
    """Size of one unit of each measure in its internal unit (radians for angles)."""
    cfg = config['metric_tune']
    return np.array([math.radians(unit(m, cfg)) if m['kind'] in posture.ANGLE_KINDS else unit(m, cfg) for m in posture.MEASURES])


def jacobian(xy):
    """d measure / d point, (N, pairs, 2), per pixel."""
    x = torch.as_tensor(np.asarray(xy, np.float64)).requires_grad_(True)
    # Differentiating one column of a stack traverses every measure each time.
    # Keep their graphs separate so each backward visits only its own points.
    values = [posture._value(x, m).sum() for m in posture._R]
    # Preserve the original stacked backward at singularities (e.g. atan2(0,0)).
    # Even a zero upstream gradient can give NaN on a shared coordinate.
    zero, = torch.autograd.grad(torch.stack(values), x, x.new_zeros(len(values)), retain_graph=True)
    invalid = ~torch.isfinite(zero)
    out = []
    for k, value in enumerate(values):
        g, = torch.autograd.grad(value, x)
        ids = PAIR_POINT[PAIR_MEASURE == k]
        part = g[:, ids].masked_fill(invalid[:, ids], 0.0)
        out.append(torch.nan_to_num(part, nan=0.0, posinf=0.0, neginf=0.0))
    return torch.cat(out, 1)


def build_inputs(config, xy, bbox, features, raw, cal, tolerance):
    """Everything the network sees; nothing here needs a label."""
    _, radius, _ = apply_calibration(raw, bbox, cal, tolerance)
    s = propagation_settings(config); hw = raw_halfwidth(xy, radius, s['samples'], s['seed'])
    diag = np.linalg.norm(bbox[:, 2:], axis=-1); u = units(config)
    jac = jacobian(xy).numpy(); pj, pm = PAIR_POINT.numpy(), PAIR_MEASURE.numpy()
    r = np.nan_to_num(radius[:, pj], nan=0.0); size = np.linalg.norm(jac, axis=-1)
    effect = size * r / u[pm]                                    # how far this point alone can move the measure, in units
    direction = jac / np.maximum(size, 1e-12)[..., None]
    total = np.sqrt(np.stack([np.where(pm == k, effect ** 2, 0).sum(1) for k in range(N_MEASURES)], 1))
    centre = np.stack([xy[:, pj[pm == k]].mean(1) for k in range(N_MEASURES)], 1)
    rel = (xy[:, pj] - centre[:, pm]) / diag[:, None, None]
    point = np.concatenate([np.log(effect + 1e-3)[..., None], (effect / np.maximum(total[:, pm], EPS))[..., None], direction, rel,
                            np.log(r / diag[:, None] + 1e-4)[..., None], np.clip(raw['logit'][:, pj], -12, 12)[..., None],
                            np.log(raw['q95'][:, pj] / raw['q50'][:, pj])[..., None]], -1)
    spread = np.stack([np.linalg.norm(rel[:, pm == k], axis=-1).max(1) for k in range(N_MEASURES)], 1)
    base = np.log(np.clip(np.nan_to_num(hw, nan=1.0) / u, 1e-3, 1e3))
    measure = np.stack([base, np.log(total + 1e-3), np.log(spread + 1e-3), np.repeat(np.log(diag / 100)[:, None], N_MEASURES, 1)], -1)
    return {'image': features[..., :-9].float() if isinstance(features, torch.Tensor) else torch.as_tensor(features[..., :-9]).float(),
            'diagnostics': torch.as_tensor(np.asarray(features[..., -9:], np.float32)),
            'point': torch.as_tensor(point, dtype=torch.float32), 'measure': torch.as_tensor(measure, dtype=torch.float32),
            'base': torch.as_tensor(base, dtype=torch.float32), 'halfwidth': hw}


class MeasureHead(nn.Module):
    """log(quantile / propagated half-width) for every measure and level; zero at initialisation."""

    def __init__(self, hidden=96, image_dim=32, dropout=0.2, image_features=True, image_in=256, point_in=9, measure_in=4):
        super().__init__()
        for name, d in (('image', image_in), ('diagnostics', 9), ('point', point_in), ('measure', measure_in)):
            self.register_buffer(name + '_mean', torch.zeros(d)); self.register_buffer(name + '_std', torch.ones(d))
        self.register_buffer('pm', PAIR_MEASURE.clone(), persistent=False); self.register_buffer('pj', PAIR_POINT.clone(), persistent=False)
        self.register_buffer('count', torch.bincount(PAIR_MEASURE, minlength=N_MEASURES).float(), persistent=False)
        self.image_features = image_features
        self.image_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(image_in, image_dim)) if image_features else None
        self.pair_id = nn.Parameter(torch.randn(len(PAIRS), 16) * 0.02); self.measure_id = nn.Parameter(torch.randn(N_MEASURES, 16) * 0.02)
        d = (image_dim + 9 if image_features else 0) + point_in + 16
        self.encode = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(2 * hidden + measure_in + 16, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, len(LEVELS)))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def set_normalization(self, x, usable):
        for name in ('image', 'diagnostics', 'point', 'measure'):
            v = x[name]
            if name in ('image', 'diagnostics'):
                v = v[:, :61]
            elif name == 'point':
                v = v[usable[:, PAIR_MEASURE]]
            else:
                v = v[usable]
            v = v.reshape(-1, v.shape[-1])
            getattr(self, name + '_mean').copy_(v.mean(0)); getattr(self, name + '_std').copy_(v.std(0).clamp_min(1e-4))

    def _norm(self, x, name):
        return ((x[name] - getattr(self, name + '_mean')) / getattr(self, name + '_std')).clamp(-8, 8)

    def forward(self, x):
        n = len(x['point']); parts = [self._norm(x, 'point'), self.pair_id.expand(n, -1, -1)]
        if self.image_features:
            parts += [self.image_proj(self._norm(x, 'image'))[:, self.pj], self._norm(x, 'diagnostics')[:, self.pj]]
        h = self.encode(torch.cat(parts, -1))
        mean = h.new_zeros(n, N_MEASURES, h.shape[-1]).index_add_(1, self.pm, h) / self.count[:, None]
        top = h.new_full((n, N_MEASURES, h.shape[-1]), -1e4).index_reduce_(1, self.pm, h, 'amax')
        return self.out(torch.cat([mean, top, self._norm(x, 'measure'), self.measure_id.expand(n, -1, -1)], -1))


def quantile_loss(delta, log_ratio, weight):
    """Pinball loss in log space (quantiles survive the log), so a few exploding ratios cannot dominate."""
    q = torch.tensor(LEVELS, device=delta.device); r = log_ratio[..., None] - delta
    return (torch.maximum(q * r, (q - 1) * r).mean(-1) * weight).sum() / weight.sum()


def _take(x, idx, device):
    return {k: x[k][idx].to(device) for k in ('image', 'diagnostics', 'point', 'measure')}


def fold_outputs(ext, info, config, device):
    """Point-quality outputs for quality_train from heads that were not trained on that person."""
    q = config['quality']; s = settings(config); n = len(ext['xy'])
    groups = np.asarray(ext['group']) if 'group' in ext else np.arange(n)      # people of one image stay together
    names, inv = np.unique(groups, return_inverse=True)
    fold = np.random.default_rng(config['seed']).permutation(len(names))[inv] % s['folds']
    f, e, m = ext['features'], torch.from_numpy(ext['error']).float(), torch.from_numpy(ext['gt'])
    out = None
    for i in range(s['folds']):
        tr, te = torch.from_numpy(np.flatnonzero(fold != i)), np.flatnonzero(fold == i)
        torch.manual_seed(config['seed'] + i); head = QualityHead(f.shape[-1], q['hidden']).to(device)
        head.set_normalization(f[tr].to(device), m[tr].to(device))
        opt = torch.optim.AdamW(head.parameters(), lr=q['lr'], weight_decay=q['weight_decay']); gen = torch.Generator().manual_seed(i)
        for _ in range(info['best_epoch'] + 1):                                # the epoch count chosen for the real head
            head.train()
            for b in torch.randperm(len(tr), generator=gen).split(q['batch_people']):
                ix = tr[b]; loss = quality_loss(head(f[ix].to(device)), e[ix].to(device), m[ix].to(device))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        o = head_outputs(head, f[te], device)
        out = out or {k: np.zeros((n, *v.shape[1:]), v.dtype) for k, v in o.items()}
        for k, v in o.items():
            out[k][te] = v
    return out


def targets(config, ext, hw):
    """Absolute measure errors (internal units) and which ones can be scored."""
    pred, truth = torch.as_tensor(ext['xy'], dtype=torch.float64), torch.as_tensor(ext['truth'], dtype=torch.float64)
    err = posture.difference(posture.compute(pred), posture.compute(truth)).abs().numpy()
    mask, _ = posture.valid(truth, torch.as_tensor(ext['gt'], dtype=torch.float64), torch.as_tensor(min_segment_px(config, ext['bbox'])))
    return err, mask.numpy() & np.isfinite(hw) & np.isfinite(err)


def prepare(config, role, device, loaded, data=None, ext=None, crossfit=False):
    """Inputs, errors and mask of a labelled role. `ext` may be a stored result of confidence.extract."""
    model, head, info, cal = loaded
    if data is None and ext is None:
        data = load_role(config, role)
    if ext is None:
        ext = extract(model, config, role, device, data)
    if data is not None and 'rel' in data:
        ext['group'] = np.asarray(data['rel'])[:len(ext['xy'])]
    raw = fold_outputs(ext, info, config, device) if crossfit else head_outputs(head, ext['features'], device)
    x = build_inputs(config, ext['xy'], ext['bbox'], ext['features'], raw, cal, info['tolerance'])
    err, mask = targets(config, ext, x['halfwidth'])
    return {'x': x, 'error': err, 'mask': mask, 'group': ext.get('group', np.arange(len(err)))}


def _log_ratio(config, d):
    u = units(config)
    return torch.as_tensor(np.log(np.clip(np.nan_to_num(d['error'], nan=1.0) / u, 1e-4, 1e4)), dtype=torch.float32) - d['x']['base']


def train_members(config, train, val, device, log=None):
    """`members` networks with different seeds, each at its best quality_val epoch; predictions are averaged."""
    s = settings(config); members, history = [], []
    ty, vy = _log_ratio(config, train), _log_ratio(config, val)
    tm, vm = torch.from_numpy(train['mask']), torch.from_numpy(val['mask'])
    w = 1 / tm.sum(0).clamp_min(1).float().sqrt(); w[tm.sum(0) < config['quality']['min_reference']] = 0   # rare measures count a bit more per person
    every = torch.arange(len(vy))
    for i in range(s['members']):
        torch.manual_seed(config['seed'] + 100 + i); gen = torch.Generator().manual_seed(config['seed'] + 100 + i)
        net = MeasureHead(s['hidden'], s['image_dim'], s['dropout'], s['image_features'], train['x']['image'].shape[-1]).to(device)
        net.set_normalization(train['x'], tm)
        opt = torch.optim.AdamW(net.parameters(), lr=s['lr'], weight_decay=s['weight_decay'])
        steps = s['epochs'] * math.ceil(len(ty) / s['batch_people']); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, s['lr'] * 0.02)

        def val_loss():
            net.eval()
            with torch.no_grad():
                d = torch.cat([net(_take(val['x'], b, device)).cpu() for b in every.split(512)])
            return float(quantile_loss(d, vy, vm.float() * w))
        best = (val_loss(), copy.deepcopy(net.state_dict()), -1); start = best[0]   # epoch -1 is plain propagation
        for epoch in range(s['epochs']):
            net.train()
            for b in torch.randperm(len(ty), generator=gen).split(s['batch_people']):
                loss = quantile_loss(net(_take(train['x'], b, device)), ty[b].to(device), (tm[b].float() * w).to(device))
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            v = val_loss()
            if v < best[0]:
                best = (v, copy.deepcopy(net.state_dict()), epoch)
        net.load_state_dict(best[1]); members.append(net.eval())
        history.append({'member': i, 'best_epoch': best[2], 'val_loss': best[0], 'val_loss_start': start, 'train_loss_last': float(loss.detach())})
        if log:
            log('Measure head member', **history[-1])
    return members, history


@torch.no_grad()
def predict_raw(members, x, device):
    """Uncalibrated 95% half-width (N,M) in internal units; NaN where the propagation has none."""
    out = []
    for b in torch.arange(len(x['point'])).split(512):
        part = _take(x, b, device)
        out.append(torch.stack([net(part)[..., -1] for net in members]).mean(0).cpu())
    return np.where(np.isfinite(x['halfwidth']), x['halfwidth'] * np.exp(torch.cat(out).numpy().astype(np.float64)), np.nan)


def multipliers(config, error, width, mask):
    q = config['quality']; out = []
    for k in range(N_MEASURES):
        m = mask[:, k]
        out.append(conformal(error[m, k] / np.maximum(width[m, k], 1e-12), q['coverage']) if m.sum() >= q['min_reference'] else None)
    return out


def fit(config, device, data=None):
    """Train the network and calibrate it; writes work/checkpoints/measure_head.*"""
    data = data or {}; loaded = load_all(config, device); _, _, info, cal = loaded; log = Log(workspace(config) / 'logs' / 'quality.log')
    train = prepare(config, 'quality_train', device, loaded, data.get('quality_train'), crossfit=True)
    val = prepare(config, 'quality_val', device, loaded, data.get('quality_val'))
    members, history = train_members(config, train, val, device, log)
    role = propagation_settings(config)['role']; c = prepare(config, role, device, loaded, data.get(role))
    mult = multipliers(config, c['error'], predict_raw(members, c['x'], device), c['mask'])
    weights, meta = files(config); tmp = weights.with_name(weights.name + '.tmp')
    save_file({f'{i}.{k}': v.detach().cpu().contiguous() for i, net in enumerate(members) for k, v in net.state_dict().items()}, str(tmp))
    os.replace(tmp, weights)
    out = {'date': today(), 'locator_sha256': cal['locator_sha256'], 'quality_sha256': info['quality_sha256'],
           'calibration_sha256': sha256_file(paths(config)['calibration']), 'weights_sha256': sha256_file(weights),
           'settings': settings(config), 'image_in': train['x']['image'].shape[-1], 'members': history, 'role': role, 'people': len(c['error']),
           'train_people': len(train['error']), 'val_people': len(val['error']), 'coverage': config['quality']['coverage'],
           'measures': [{'measure': name, 'group': posture.group_of(name), 'unit': posture.report_units(name),
                         'count': int(c['mask'][:, k].sum()), 'multiplier': mult[k]} for k, name in enumerate(posture.NAMES)]}
    write_json(meta, out); log('Measure head saved', calibrated=sum(m is not None for m in mult), of=N_MEASURES)
    return out


def load(config, device, loaded):
    """(members, meta), or None when the head has not been trained."""
    weights, meta = files(config)
    if not meta.is_file():
        return None
    info = read_json(meta); _, _, qi, cal = loaded
    if (info['locator_sha256'] != cal['locator_sha256'] or info['quality_sha256'] != qi['quality_sha256']
            or info['calibration_sha256'] != sha256_file(paths(config)['calibration']) or info['weights_sha256'] != sha256_file(weights)):
        raise SystemExit('The measure head belongs to other weights or point calibration; run joint-train again.')
    s = info['settings']; state = load_file(str(weights)); members = []
    for i in range(len(info['members'])):
        net = MeasureHead(s['hidden'], s['image_dim'], s['dropout'], s['image_features'], info['image_in'])
        net.load_state_dict({k.split('.', 1)[1]: v for k, v in state.items() if k.split('.', 1)[0] == str(i)}); members.append(net.to(device).eval())
    return members, info


def calibrated(raw_width, mult):
    return raw_width * np.array([np.nan if m is None else m for m in mult])[None]


# ---- comparison ----

def _ranks(a):
    return np.argsort(np.argsort(a)).astype(float)


def compare_ranges(config, error, mask, widths, images, bootstrap=1000, seed=20261212):
    """Same people, same 95% target, several range methods. Widths and errors are in units and capped at CAP units, as in
    the measure scores, so exploding ratios do not decide an average. `widths`: {method: calibrated half-width (N,M)}.
      coverage, width   share of people inside the range; mean half-width
      interval          width + (error outside the range) / 0.05: the proper score of a 95% range (lower is better)
      spearman          rank correlation of width and error
      keep50            mean error of the half of the people with the narrowest range
      low_coverage      coverage among the third of the people with the narrowest range"""
    u = units(config); _, inv = np.unique(images, return_inverse=True); n = int(inv.max()) + 1
    w = np.vstack([np.ones(n), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=bootstrap)]).astype(float)
    alpha = 1 - config['quality']['coverage']; rows, boots = [], {m: {} for m in widths}
    for k, name in enumerate(posture.NAMES):
        m = mask[:, k].copy()
        for hw in widths.values():
            m &= np.isfinite(hw[:, k])
        if m.sum() < 3:
            continue
        e_raw, g = error[m, k], inv[m]; e = np.minimum(e_raw / u[k], CAP); pw = w[:, g]; tot = pw.sum(1)
        row = {'measure': name, 'group': posture.group_of(name), 'unit': posture.report_units(name), 'count': int(m.sum()), 'methods': {}}
        re = _ranks(e_raw)
        for method, hw in widths.items():
            h_raw = hw[m, k]; h = np.minimum(h_raw / u[k], CAP); inside = (e_raw <= h_raw).astype(float)
            order = np.argsort(h_raw, kind='stable'); po = pw[:, order]; cum = np.cumsum(po, 1)
            half = np.clip(0.5 * tot[:, None] - (cum - po), 0, po); third = np.clip(tot[:, None] / 3 - (cum - po), 0, po)
            rh = _ranks(h_raw); mean = lambda v: (pw @ v) / tot
            cov = mean(rh * re) - mean(rh) * mean(re)
            b = {'coverage': mean(inside), 'width': mean(h), 'interval': mean(h + np.maximum(e - h, 0) / alpha),
                 'spearman': cov / np.sqrt(np.maximum((mean(rh ** 2) - mean(rh) ** 2) * (mean(re ** 2) - mean(re) ** 2), 1e-12)),
                 'keep50': (half @ e[order]) / half.sum(1), 'low_coverage': (third @ inside[order]) / third.sum(1)}
            for s, v in b.items():
                boots[method].setdefault(s, []).append(v)
            row['methods'][method] = {**{s: float(v[0]) for s, v in b.items()},
                                      'median_halfwidth': float(to_report(name, np.median(h_raw)))}
        rows.append(row)
    mean = {m: {s: np.mean(v, 0) for s, v in b.items()} for m, b in boots.items()}
    names = list(widths)
    return {'people': int(len(error)), 'images': n, 'bootstrap': bootstrap, 'seed': seed, 'measures_compared': len(rows),
            'summary': {m: {s: float(v[0]) for s, v in b.items()} for m, b in mean.items()},
            'differences': {a: {b: {s: {'difference': float(mean[a][s][0] - mean[b][s][0]),
                                        'ci95': [float(x) for x in np.percentile(mean[a][s][1:] - mean[b][s][1:], [2.5, 97.5])]}
                                    for s in mean[a]} for b in names if b != a} for a in names},
            'measures': rows}


def evaluate(config, role, device, data=None, limit=None):
    """Joint head against independent propagation and a constant range on a labelled role."""
    from .measure_confidence import halfwidths, load_measure_calibration
    loaded = load_all(config, device); ours = load(config, device, loaded); mc = load_measure_calibration(config, loaded)
    if ours is None or mc is None:
        raise SystemExit('Run measure-calibrate and joint-train first.')
    if data is None:
        data = load_role(config, role)
    if limit:
        data = {k: v[:limit] for k, v in data.items()}
    d = prepare(config, role, device, loaded, data); members, info = ours
    const = np.array([np.nan if r['constant_halfwidth'] is None else r['constant_halfwidth'] for r in mc['measures']])
    widths = {'joint': calibrated(predict_raw(members, d['x'], device), [r['multiplier'] for r in info['measures']]),
              'propagation': halfwidths(d['x']['halfwidth'], mc), 'constant': np.repeat(const[None], len(d['error']), 0)}
    return {'role': role, **compare_ranges(config, d['error'], d['mask'], widths, d['group'])}


def for_person(config, xy, bbox, features, raw, loaded, ours, device):
    """Calibrated 95% half-widths (M,) in internal units for one person."""
    _, _, info, cal = loaded; members, meta = ours
    x = build_inputs(config, np.asarray(xy, np.float64)[None], np.asarray(bbox, np.float64)[None], features, raw, cal, info['tolerance'])
    return calibrated(predict_raw(members, x, device), [r['multiplier'] for r in meta['measures']])[0]
