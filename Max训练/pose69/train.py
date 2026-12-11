"""One training run: MAE-initialised ViT, GT + teacher labels, EMA weights, full validation with flip each epoch."""
from __future__ import annotations
import copy, json, math, os, signal, time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file

from .build_data import load_role
from .codec import gaussian_targets, heatmap_loss
from .common import GROUPS, Log, digest, read_json, resolve, sha256_file, today, workspace, write_json
from .dataset import Crops, EpochSampler, quiet_worker, to_input
from .evaluate import evaluate_role
from .model import build, count_parameters, load_mae, param_groups


def device_for(config):
    if config.get('_device') == 'cpu':
        return torch.device('cpu')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    return torch.device('cuda:0')


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else torch.autocast('cpu', enabled=False)


def signature(config, legacy_epochs=None):
    """Settings that must not change when resuming. Workers, logging, saving interval, eval batch,
    torch.compile and gradient checkpointing only affect speed or memory, so they may change.
    The number of epochs may change too: the cosine schedule is recomputed for the new total.
    Older checkpoints included the epoch count; legacy_epochs rebuilds that form for comparison."""
    free = ('workers', 'log_every_steps', 'save_every_minutes', 'eval_batch', 'compile', 'checkpointing', 'epochs')
    t = {k: v for k, v in config['train'].items() if k not in free}
    if legacy_epochs is not None:
        t['epochs'] = legacy_epochs
    build_info = read_json(resolve(config['data_dir']) / 'build.json')
    return digest({'model': config['model'], 'labels': config['labels'], 'augment': config['augment'], 'train': t,
                   'seed': config['seed'], 'data': {k: build_info[k] for k in ('index_fingerprint', 'teacher_runs_digest', 'teacher_plan_sha256', 'gating')},
                   'mae': config['mae_checkpoint_sha256']})


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False); self.decay = decay

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def lr_at(step, total, t):
    if step < t['warmup_steps']:
        return (step + 1) / t['warmup_steps']
    progress = min(1.0, (step - t['warmup_steps']) / max(1, total - t['warmup_steps']))
    return t['min_lr_ratio'] + (1 - t['min_lr_ratio']) * 0.5 * (1 + math.cos(math.pi * progress))


def atomic_torch_save(value, path):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp); os.replace(tmp, path)


def save_best(ema_model, folder, info):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / 'best.safetensors.tmp'
    save_file({k: v.detach().cpu().contiguous() for k, v in ema_model.state_dict().items()}, str(tmp))
    os.replace(tmp, folder / 'best.safetensors')
    write_json(folder / 'best.json', {**info, 'weights_sha256': sha256_file(folder / 'best.safetensors')})


class StopRequest:
    def __init__(self, path):
        self.path = path; self.flag = False
        signal.signal(signal.SIGINT, self._set); signal.signal(signal.SIGTERM, self._set)

    def _set(self, *_):
        self.flag = True

    def __bool__(self):
        return self.flag or self.path.exists()


def run(config, resume=False, max_steps=None, limit_train=None, limit_val=None):
    ws = workspace(config); ckpt_dir = ws / 'checkpoints'; ckpt_dir.mkdir(parents=True, exist_ok=True)
    last = ckpt_dir / 'last.pt'
    if last.exists() and not resume:
        raise SystemExit('A checkpoint already exists (work/checkpoints/last.pt). Use resume, or delete it to start over.')
    if resume and not last.exists():
        raise SystemExit('No checkpoint to resume from.')
    runs = ws / 'runs'; runs.mkdir(parents=True, exist_ok=True)
    run_dir = runs / f'{today()}_{len(list(runs.iterdir())) + 1:03d}'; run_dir.mkdir()
    log = Log(run_dir / 'train.log'); history = (run_dir / 'history.jsonl').open('a', encoding='utf-8')
    write_json(ws / 'latest_run.json', {'run': str(run_dir.relative_to(ws))})
    device = device_for(config); t = config['train']
    sig = digest([signature(config), limit_train, limit_val])
    torch.manual_seed(config['seed'])

    data = load_role(config, 'train')
    if limit_train:
        data = {k: v[:limit_train] for k, v in data.items()}
    dataset = Crops(config, 'train', train=True, data=data); n = len(dataset)
    val = load_role(config, 'val')
    per_step = t['batch_size'] * t['grad_accum']; steps_per_epoch = math.ceil(n / per_step)
    total = steps_per_epoch * t['epochs']

    model = build(config).to(device); model.checkpointing = bool(t.get('checkpointing', False))
    groups = param_groups(model, t['lr'], t['weight_decay'], t['layer_decay'])
    opt = torch.optim.AdamW(groups, lr=t['lr'], betas=(0.9, 0.999), fused=device.type == 'cuda')
    epoch = position = step = 0; best = -1.0
    if resume:
        state = torch.load(last, map_location='cpu', weights_only=False)
        saved_epochs = None
        if state['signature'] != sig:
            saved_epochs = next((e for e in range(1, 1001)
                                 if digest([signature(config, legacy_epochs=e), limit_train, limit_val]) == state['signature']), None)
            if saved_epochs is None:
                raise SystemExit('Settings or data differ from the saved checkpoint; resume refused.')
        if t['epochs'] < state['epoch']:
            raise SystemExit(f"epochs={t['epochs']} is below the saved epoch {state['epoch']}; resume refused.")
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        epoch, position, step, best = state['epoch'], state['position'], state['step'], state['best']
        if saved_epochs is not None and saved_epochs != t['epochs']:
            log('Epochs changed', saved=saved_epochs, now=t['epochs'], step=step,
                lr_before=t['lr'] * lr_at(step, steps_per_epoch * saved_epochs, t), lr_after=t['lr'] * lr_at(step, total, t))
        ema = EMA(model, t['ema_decay']); ema.model.load_state_dict(state['ema'])
        torch.set_rng_state(state['torch_rng'])
        log('Resumed', epoch=epoch, position=position, step=step, best=best)
        del state
    else:
        path = resolve(config['mae_checkpoint'])
        if config.get('mae_checkpoint_sha256') and sha256_file(path) != config['mae_checkpoint_sha256']:
            raise SystemExit('MAE checkpoint SHA-256 differs from config')
        loaded = load_mae(model, path); model.to(device)
        ema = EMA(model, t['ema_decay'])
        log('Encoder initialised from MAE', file=path.name, **loaded)
    write_json(run_dir / 'run.json', {'signature': sig, 'parameters': count_parameters(model), 'train_people': n,
                                      'val_people': int(len(val['ids'])), 'steps_per_epoch': steps_per_epoch, 'total_steps': total,
                                      'config': {k: v for k, v in config.items() if not k.startswith('_')}})
    log('Model ready', parameters=count_parameters(model), train_people=n, steps_per_epoch=steps_per_epoch, total_steps=total)

    (ws / 'STOP').unlink(missing_ok=True)
    stop = StopRequest(ws / 'STOP'); last_save = time.perf_counter(); started = time.perf_counter()
    sigma = config['labels']['heatmap_sigma']; heat_hw = model.heatmap_hw(); in_hw = model.input_hw
    forward = torch.compile(model) if t.get('compile') and device.type == 'cuda' else model   # same parameters as `model`

    def checkpoint(reason):
        atomic_torch_save({'signature': sig, 'model': model.state_dict(), 'ema': ema.model.state_dict(),
                           'optimizer': opt.state_dict(), 'epoch': epoch, 'position': position, 'step': step, 'best': best,
                           'torch_rng': torch.get_rng_state()}, last)
        log('Checkpoint saved', reason=reason, epoch=epoch, position=position, step=step)

    try:
        while epoch < t['epochs']:
            sampler = EpochSampler(n, config['seed'], epoch, position)
            loader = torch.utils.data.DataLoader(dataset, batch_size=t['batch_size'], sampler=sampler, num_workers=t['workers'],
                                                 pin_memory=device.type == 'cuda', drop_last=False,
                                                 prefetch_factor=4 if t['workers'] else None, persistent_workers=False,
                                                 worker_init_fn=quiet_worker)
            model.train(); accum = 0; losses = []; window_people = 0; window_start = time.perf_counter(); wait = 0.0
            fetch = time.perf_counter()
            for batch in loader:
                wait += time.perf_counter() - fetch
                x = to_input(batch['pixels'], device)
                target, weight = gaussian_targets(batch['points'].to(device), batch['weights'].to(device), in_hw, heat_hw, sigma)
                with autocast(device):
                    pred = forward(x)
                loss = heatmap_loss(pred, target, weight, GROUPS)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                (loss / t['grad_accum']).backward()
                accum += 1; size = len(batch['index']); position += size; window_people += size; losses.append(loss.item())
                if accum == t['grad_accum'] or position >= n:
                    scale = lr_at(step, total, t)
                    for g in opt.param_groups:
                        g['lr'] = t['lr'] * g['lr_scale'] * scale
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t['grad_clip'])
                    opt.step(); opt.zero_grad(set_to_none=True); ema.update(model, step); step += 1; accum = 0
                    if step % t['log_every_steps'] == 0:
                        now = time.perf_counter()
                        record = {'epoch': epoch, 'position': position, 'step': step, 'loss': float(np.mean(losses)),
                                  'lr': t['lr'] * scale, 'people_per_s': window_people / (now - window_start),
                                  'data_wait_share': wait / (now - window_start), 'elapsed_h': (now - started) / 3600}
                        if device.type == 'cuda':
                            record['gpu_mem_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
                        history.write(json.dumps(record) + '\n'); history.flush()
                        log('Training', **record)
                        losses = []; window_people = 0; window_start = now; wait = 0.0
                    if stop or (max_steps and step >= max_steps):
                        checkpoint('stop request' if stop else 'step limit'); return {'stopped': True, 'step': step}
                    if time.perf_counter() - last_save > t['save_every_minutes'] * 60:
                        checkpoint('periodic'); last_save = time.perf_counter()
                fetch = time.perf_counter()
            del loader
            if device.type == 'cuda':
                torch.cuda.empty_cache()   # leave room for validation instead of spilling into shared memory
            log('Validation started', epoch=epoch, people=int(len(val['ids'])) if not limit_val else limit_val)
            result = evaluate_role(ema.model, config, 'val', device, flip=t['eval_flip'], data=val, limit=limit_val)
            score = result['all69']['pck05']
            log('Validation', epoch=epoch, pck05=score, body=result['body17']['pck05'], foot=result['foot6']['pck05'],
                face=result['face38']['pck05'], face_epe=result['face38']['epe'], epe=result['all69']['epe'])
            history.write(json.dumps({'epoch': epoch, 'step': step, 'validation': result}) + '\n'); history.flush()
            if score > best:
                best = score
                save_best(ema.model, ckpt_dir, {'epoch': epoch, 'step': step, 'validation': result, 'signature': sig, 'flip_test': t['eval_flip']})
                log('New best weights', pck05=score)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            epoch += 1; position = 0
            checkpoint('epoch end'); last_save = time.perf_counter()
        write_json(run_dir / 'summary.json', {'state': 'complete', 'best_pck05': best, 'steps': step})
        log('Training finished', best=best)
        return {'stopped': False, 'best': best}
    finally:
        history.close()
