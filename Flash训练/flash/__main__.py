"""python -m flash <command>

  build-data            turn the shared index into label arrays (once)
  bench                 measure speed and GPU memory on real crops
  train                 start training from the MAE weights
  resume                continue from work/checkpoints/last.pt
  stop                  ask the running training to save and exit
  eval [--role val]     evaluate best (EMA) weights, flip test on by default; adds confidence metrics once calibrated
  compare               compare best weights with the teachers on the fixed 133-point test set
  quality               train the per-point error head on the frozen best weights (quality_train / quality_val)
  calibrate             calibrate probability (calibration_prob) and 95% radius (calibration_set)
  predict --image P [--box x,y,w,h]   69 points with calibrated confidence for one person
  metric-tune --name N --metric-weight W [--resume]   extra fine-tuning stage with the posture-measure loss (W=0: control)
  metric-eval [--role val|test]   posture-measure errors of the main best weights and every fine-tuning run
  measure-calibrate     95% ranges of the posture measures from the point radii (calibration_prob)
  measure-eval [--role val|test]  coverage and width of those ranges against a constant-width range
  joint-train           network that predicts each measure's error range from all its points together (quality_train), then calibrates it
  joint-eval [--role val|test]   joint ranges vs independent propagation vs a constant range
  measure-compare       posture-measure errors of Flash (main and metric-tune runs) vs the teachers on the 133-point test set
"""
from __future__ import annotations
import argparse, json, sys, time
import numpy as np
import torch

from .common import load_config, read_json, resolve, workspace, write_json


def main(argv=None):
    p = argparse.ArgumentParser(prog='flash')
    p.add_argument('command', choices=['build-data', 'bench', 'train', 'resume', 'stop', 'eval', 'compare', 'quality', 'calibrate', 'predict', 'metric-tune', 'metric-eval', 'measure-calibrate', 'measure-eval', 'joint-train', 'joint-eval', 'measure-compare'])
    p.add_argument('--config'); p.add_argument('--role', default='val'); p.add_argument('--weights')
    p.add_argument('--no-flip', action='store_true'); p.add_argument('--steps', type=int, default=40)
    p.add_argument('--batch-size', type=int); p.add_argument('--checkpointing', action='store_true')
    p.add_argument('--max-steps', type=int); p.add_argument('--limit-train', type=int); p.add_argument('--limit-val', type=int)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--workspace', help='use another work folder, e.g. for trial runs')
    p.add_argument('--compile', action='store_true', help='bench only: try torch.compile')
    p.add_argument('--image'); p.add_argument('--box', help='x,y,w,h in pixels'); p.add_argument('--output')
    p.add_argument('--name', help='metric-tune run name, e.g. control or metric'); p.add_argument('--metric-weight', type=float)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args(argv)
    config = load_config(a.config)
    if a.workspace:
        config['workspace'] = a.workspace
    if a.device == 'cpu':
        config['_device'] = 'cpu'
    if a.batch_size:
        config['train']['batch_size'] = a.batch_size
    if a.checkpointing:
        config['train']['checkpointing'] = True

    if a.command == 'build-data':
        from .build_data import build
        print(json.dumps(build(config)['roles'], indent=1))
    elif a.command == 'stop':
        (workspace(config) / 'STOP').write_text('stop\n'); print('Stop requested; training saves a checkpoint and exits after the current step.')
    elif a.command in ('train', 'resume'):
        from .train import run
        print(run(config, resume=a.command == 'resume', max_steps=a.max_steps, limit_train=a.limit_train, limit_val=a.limit_val))
    elif a.command == 'bench':
        bench(config, a.steps, a.compile)
    elif a.command in ('metric-tune', 'metric-eval'):
        from . import metric_tune
        from .train import device_for
        if a.command == 'metric-tune':
            if not a.name or a.metric_weight is None:
                raise SystemExit('metric-tune needs --name and --metric-weight (use 0 for the control run)')
            print(metric_tune.run(config, a.name, a.metric_weight, resume=a.resume, max_steps=a.max_steps,
                                  limit_train=a.limit_train, limit_val=a.limit_val))
        else:
            table, differences = metric_tune.compare_runs(config, a.role, device_for(config), limit=a.limit_val)
            out = workspace(config) / 'reports' / f'metric_eval_{a.role}.json'
            write_json(out, {'role': a.role, 'flip_test': config['train']['eval_flip'], 'runs': table,
                             'differences': differences})
            names = list(table)
            if not names:
                raise SystemExit('No weights to compare yet.')
            from .posture import GROUP_NAMES, MEASURES
            head = f"{'measure (unit, people)':<40}" + ''.join(f'{n[:14]:>16}' for n in names)

            def mae(n, name):
                v = table[n]['measures'][name]['capped_mae']
                return float('nan') if v is None else v
            for group in GROUP_NAMES:
                print(f'\n[{group}]'); print(head)
                for m in (m for m in MEASURES if m['group'] == group):
                    e0 = table[names[0]]['measures'][m['name']]
                    label = f"{m['name']} ({e0['unit']}, {e0['count']})"
                    print(f'{label:<40}' + ''.join(f"{mae(n, m['name']):>16.4f}" for n in names))
                print(f"{'group score':<40}" + ''.join(f"{table[n]['group_scores'][group]:>16.3f}" for n in names))
            print(f"\n{'overall measure score':<40}" + ''.join(f"{table[n]['measure_score']:>16.3f}" for n in names))
            print(f"{'PCK@0.05 all points':<40}" + ''.join(f"{table[n]['pck05']:>16.2f}" for n in names))
            print('Saved', out)
    elif a.command == 'measure-compare':
        from . import measure_compare
        from .train import device_for
        result = measure_compare.compare(config, device_for(config))
        out = workspace(config) / 'reports' / 'measure_compare_test133.json'
        write_json(out, result)
        groups = ['all', 'face', 'trunk', 'hip_leg', 'foot', 'arm']
        print(f"{'model (score: capped MAE/unit, lower=better)':<34}" + ''.join(f'{g:>10}' for g in groups))
        for name, s in sorted(result['scores'].items(), key=lambda kv: kv[1].get('all', kv[1].get('trunk', 9))):
            print(f'{name:<34}' + ''.join(f"{s[g]:>10.3f}" if g in s else f"{'-':>10}" for g in groups))
        print('Saved', out)
    elif a.command in ('joint-train', 'joint-eval'):
        from . import measure_head
        from .train import device_for
        device = device_for(config)
        if a.command == 'joint-train':
            info = measure_head.fit(config, device)
            print(json.dumps(info['members'], indent=1))
            print(f"Measures with a joint 95% range: {sum(r['multiplier'] is not None for r in info['measures'])} of {len(info['measures'])}")
        else:
            result = measure_head.evaluate(config, a.role, device, limit=a.limit_val)
            out = workspace(config) / 'reports' / f'joint_eval_{a.role}.json'
            write_json(out, result); stats = ('coverage', 'width', 'interval', 'spearman', 'keep50', 'low_coverage')
            print(f"{'method (mean over measures)':<40}" + ''.join(f'{s:>14}' for s in stats))
            for name, s in result['summary'].items():
                print(f'{name:<40}' + ''.join(f'{s[k]:>14.3f}' for k in stats))
            print(f"\n{'measure (people)':<40}{'coverage':>14}{'median 95%':>14}{'(propagated)':>14}{'rank corr':>14}{'(propagated)':>14}")
            for r in result['measures']:
                j, q = r['methods']['joint'], r['methods']['propagation']
                print(f"{r['measure'] + ' (' + r['unit'] + ', ' + str(r['count']) + ')':<40}{j['coverage']:>14.3f}{j['median_halfwidth']:>14.3g}"
                      f"{q['median_halfwidth']:>14.3g}{j['spearman']:>14.2f}{q['spearman']:>14.2f}")
            print('Saved', out)
    elif a.command in ('measure-calibrate', 'measure-eval'):
        from . import measure_confidence
        from .train import device_for
        device = device_for(config)
        if a.command == 'measure-calibrate':
            mc = measure_confidence.fit(config, device)
            done = sum(r['multiplier'] is not None for r in mc['measures'])
            print(f"Measures with a 95% range: {done} of {len(mc['measures'])} "
                  f"(measures using GPA points or with fewer than {config['quality']['min_reference']} references get none)")
        else:
            result = measure_confidence.evaluate(config, a.role, device, limit=a.limit_val)
            out = workspace(config) / 'reports' / f'measure_eval_{a.role}.json'
            write_json(out, result)
            print(f"{'measure (unit, people)':<40}{'coverage':>10}{'mean 95%':>10}{'constant':>10}{'const cov':>10}{'rank corr':>10}")
            for r in result['measures']:
                if 'coverage' not in r:
                    print(f"{r['measure']:<40}{'no range':>10}"); continue
                sp = r['width_error_spearman']
                print(f"{r['measure'] + ' (' + r['unit'] + ', ' + str(r['count']) + ')':<40}{r['coverage']:>10.3f}"
                      f"{r['mean_halfwidth']:>10.3g}{r['constant_halfwidth']:>10.3g}{r['constant_coverage']:>10.3f}"
                      f"{(sp if sp is not None else float('nan')):>10.2f}")
            print(json.dumps(result['summary'], indent=1)); print('Saved', out)
    elif a.command in ('quality', 'calibrate', 'predict'):
        from . import confidence
        from .train import device_for
        device = device_for(config)
        if a.command == 'quality':
            print(json.dumps(confidence.train_quality(config, device), indent=1))
        elif a.command == 'calibrate':
            cal = confidence.calibrate(config, device)
            done = sum(1 for t, r in zip(cal['probability'], cal['radius']) if t['temperature'] is not None and r['multiplier'] is not None)
            print(f'Calibrated points: {done} of 69 (points without enough human references get no confidence)')
        else:
            if not a.image:
                raise SystemExit('predict needs --image')
            box = [float(v) for v in a.box.split(',')] if a.box else None
            result = confidence.predict_image(config, device, resolve(a.image), box)
            from pathlib import Path
            out = Path(a.output) if a.output else workspace(config) / 'reports' / f'predict_{Path(a.image).stem}.json'
            write_json(out, result)
            for pt in result['points']:
                conf = 'no confidence' if pt['probability_within_tolerance'] is None else                     f"P(within tolerance)={pt['probability_within_tolerance']:.2f}  95% radius={pt['radius95_px']:.1f}px"
                print(f"{pt['id']:>4} {pt['label']:<8} x={pt['x']:8.1f} y={pt['y']:8.1f}  {conf}")
            print('Saved', out)
    else:
        from safetensors.torch import load_file
        from .evaluate import compare_with_teachers, evaluate_role
        from .model import build
        from .train import device_for
        from . import confidence
        device = device_for(config)
        p = confidence.paths(config)
        with_conf = (a.command == 'eval' and not a.weights and p['calibration'].is_file() and p['quality_info'].is_file()
                     and read_json(p['quality_info'])['flip'] == (not a.no_flip))
        if with_conf:
            result = confidence.evaluate_confidence(config, a.role, device, limit=a.limit_val); path = p['locator']
        else:
            model = build(config)
            path = resolve(a.weights) if a.weights else p['locator']
            model.load_state_dict(load_file(str(path))); model.to(device).eval()
            if a.command == 'eval':
                result = evaluate_role(model, config, a.role, device, flip=not a.no_flip, limit=a.limit_val)
            else:
                result = compare_with_teachers(model, config, device, flip=not a.no_flip)
        out = workspace(config) / 'reports' / f'{a.command}_{a.role if a.command == "eval" else "teachers"}{"_noflip" if a.no_flip else ""}.json'
        write_json(out, {'weights': str(path), 'flip_test': not a.no_flip, 'with_confidence': with_conf, 'result': result})
        print(json.dumps(result, indent=1)); print('Saved', out)


def bench(config, steps, compile_model=False):
    """Real crops through forward/backward/optimizer: people per second, data wait share and peak memory."""
    from .build_data import load_role
    from .codec import gaussian_targets, heatmap_loss
    from .common import GROUPS
    from .dataset import Crops, EpochSampler, to_input
    from .model import build, load_mae, param_groups
    from .train import autocast, device_for
    t = config['train']; device = device_for(config)
    data = load_role(config, 'train'); dataset = Crops(config, 'train', train=True, data=data)
    model = build(config); load_mae(model, resolve(config['mae_checkpoint'])); model.to(device).train()
    model.checkpointing = bool(t.get('checkpointing', False))
    opt = torch.optim.AdamW(param_groups(model, t['lr'], t['weight_decay'], t['layer_decay']), fused=True)
    step_model = torch.compile(model) if compile_model else model
    loader = torch.utils.data.DataLoader(dataset, batch_size=t['batch_size'], sampler=EpochSampler(len(dataset), 1, 0),
                                         num_workers=t['workers'], pin_memory=True, prefetch_factor=4)
    times = []; waits = []; tick = time.perf_counter()
    for i, batch in enumerate(loader):
        got = time.perf_counter(); waits.append(got - tick)
        x = to_input(batch['pixels'], device)
        target, weight = gaussian_targets(batch['points'].to(device), batch['weights'].to(device), model.input_hw, model.heatmap_hw(), 2.0)
        with autocast(device):
            pred = step_model(x)
        heatmap_loss(pred, target, weight, GROUPS).backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); tick = time.perf_counter(); times.append(tick - got)
        if i + 1 >= steps:
            break
    skip = min(10, len(times) - 1); total = sum(times[skip:]) + sum(waits[skip:])
    people = t['batch_size'] * (len(times) - skip)
    print(json.dumps({'batch_size': t['batch_size'], 'checkpointing': model.checkpointing, 'workers': t['workers'],
                      'people_per_s': people / total, 'gpu_only_people_per_s': people / sum(times[skip:]),
                      'data_wait_share': sum(waits[skip:]) / total,
                      'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2 ** 30,
                      'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2 ** 30}, indent=1))


if __name__ == '__main__':
    main()
