"""Measure the configured full-size flash batches on the local GPU."""
from datetime import date
import argparse
import gc
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from pose69train.common import configuration, exclusive, save, workspace
from pose69train.batching import FLASH_IMAGE_STAGES, flash_accumulation


def probe(config, batch_size=None, modes=('pretrain', 'pose', 'quality')):
    import torch
    from pose69train.engine import amp, device_for, hw_for
    from pose69train.losses import pose_loss, quality_loss
    from pose69train.models import MAE, build_model, optimizer_for

    device = device_for({'device': 'cuda'}, config)
    torch.set_num_threads(config['cpu_threads'])
    torch.manual_seed(config['seed'])
    h, w = hw_for('flash', False)
    settings = config['models']['flash']
    batch, accumulation = settings['batch_size'], settings['grad_accum']
    if batch_size is not None:
        batch, accumulation = batch_size, flash_accumulation(batch_size)
    result = {}

    def update(mode):
        model = build_model('flash', False).to(device)
        model.use_gradient_checkpointing = settings['checkpointing']
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('quality.') if mode == 'quality' else not name.startswith('quality.'))
        module = MAE(model, False).to(device) if mode == 'pretrain' else model
        optimizer = optimizer_for(module, 'adamw' if mode == 'quality' else settings['optimizer'], 1e-5, .01)
        parameters = [p for p in module.parameters() if p.requires_grad]
        microsteps = 1 if mode == 'quality' else accumulation
        if mode == 'quality':
            count = config['quality_batch']
            features = torch.randn(count, 69, 256, device=device)
            errors = torch.rand(count, 69, device=device) * .1
            mask = torch.ones(count, 69, device=device, dtype=torch.bool)
        else:
            pixels = torch.randn(batch, 3, h, w, device=device)
            points = torch.rand(batch, 69, 2, device=device) * pixels.new_tensor([w-1, h-1])
            targets = {'points': points, 'weights': torch.ones(batch, 69, device=device)}
        timings = []
        for step in range(3):
            torch.cuda.synchronize(device)
            began = perf_counter()
            optimizer.zero_grad()
            for _ in range(microsteps):
                with amp(device):
                    if mode == 'pretrain':
                        loss = module(pixels)
                    elif mode == 'pose':
                        loss = pose_loss(module(pixels), targets, [h, w])
                    else:
                        loss = quality_loss(module.quality(features), errors, mask, config['quality_tolerance'])
                (loss / microsteps).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize(device)
            if step:
                timings.append(perf_counter() - began)
        return sum(parameter.numel() for parameter in model.parameters()), median(timings)

    for mode in modes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        count, step_seconds = update(mode)
        torch.cuda.synchronize(device)
        result[mode] = {'parameters': count, 'optimizer_updates': 3,
                        'peak_allocated_mib': round(torch.cuda.max_memory_allocated(device)/1024**2, 1),
                        'peak_reserved_mib': round(torch.cuda.max_memory_reserved(device)/1024**2, 1),
                        'median_update_seconds': round(step_seconds, 4),
                        'seconds': round(perf_counter()-start, 3)}
        print(json.dumps({mode: result[mode]}), flush=True)
    return {'date': date.today().isoformat(), 'state': 'passed', 'gpu': torch.cuda.get_device_name(device),
            'vram_mib': round(torch.cuda.get_device_properties(device).total_memory/1024**2),
            'input_hw': [h, w], 'batch_size': batch, 'grad_accum': accumulation,
            'quality_batch': config['quality_batch'], 'synthetic_checks': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=(*FLASH_IMAGE_STAGES, 'quality'), nargs='?')
    parser.add_argument('--batch-size', type=int)
    args = parser.parse_args()
    if args.stage == 'quality' and args.batch_size is not None:
        parser.error('质量阶段使用配置中的特征批次。')
    if args.stage is None:
        modes = ('pretrain', 'pose', 'quality')
    elif args.stage in ('pretrain', 'quality'):
        modes = (args.stage,)
    else:
        modes = ('pose',)
    config = configuration(ROOT / 'config.json')
    with exclusive(workspace(config, 'locks/gpu.lock')):
        report = probe(config, args.batch_size, modes)
        save(workspace(config, 'local_gpu_check.json'), report)
    print('LOCAL FLASH GPU CHECK PASSED', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        print('本机 GPU 检查失败', error, file=sys.stderr)
        raise SystemExit(1)
