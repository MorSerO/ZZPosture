"""Import a verified flash pretrain checkpoint from a section 17.4 backup."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import sys
import tempfile

import torch


LOCAL = Path(__file__).resolve().parent
RELEASE = LOCAL.parent / '69点模型训练' / '训练程序'
sys.path.insert(0, str(RELEASE / 'code'))
from pose69train.common import canonical, digest, exclusive, read, save, sha
from pose69train.engine import protocol
from pose69train.input_upgrade import snapshot_hashes
from pose69train.val_profile import QUICK_PROFILE, quick_validation


GiB = 1024**3
MODEL, STAGE = 'flash', 'pretrain'
SUPPORT = ('cloud/quick_validation_sources.json', 'cloud/full_training_check.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_index(work, source_config, source_fingerprint):
    index = (work / 'data/index.sqlite').resolve()
    source_workspace = PurePosixPath(source_config['workspace'])
    require(source_workspace.is_absolute(), '云端请求缺少原始工作路径。')
    local_digest, cloud_digest = hashlib.sha256(), hashlib.sha256()
    records = images = 0
    with closing(sqlite3.connect(index.as_uri() + '?mode=ro', uri=True)) as db:
        expected, = db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
        for raw, in db.execute('SELECT payload FROM samples ORDER BY rowid'):
            row = json.loads(raw)
            records += 1
            local_digest.update(canonical(row))
            uri = row['image_uri']
            if not uri.startswith(('https://', 'http://')):
                require(row['source_family'] == 'gpa' and row.get('image_sha256'), '索引含未知的文件路径。')
                path = Path(uri)
                require(path.is_file(), '缺少索引引用的 GPA 图片 ' + path.name)
                row['image_uri'] = (source_workspace / 'datasets/gpa_train' / path.name).as_posix()
                images += 1
            cloud_digest.update(canonical(row))
    require(records == 379813 and images == 30000 and local_digest.hexdigest() == expected,
            '本机固定索引的实际内容与收据不一致。')
    require(cloud_digest.hexdigest() == source_fingerprint, '用云端图片路径重算的数据指纹不一致。')
    return expected


def signature_fields(config, source, dataset):
    resource = config['models'][MODEL]
    return {'source': source, 'variant': MODEL, 'stage': STAGE, 'tiny': False,
            'params': {**config['stages'][STAGE], 'batch_size': resource['batch_size'],
                       'grad_accum': resource['grad_accum']},
            'data': dataset, 'pseudo': None, 'protocol': protocol(config, MODEL, False), 'init_sha': None,
            'tolerance': config['quality_tolerance'], 'resource_profile': resource,
            'pseudo_weight': config.get('pseudo_weight', .3), 'review_gating': config.get('use_review_gating', True),
            'disagreement_norm': config.get('pseudo_disagreement_norm', .05), 'seed': config['seed'],
            'optimizer': resource.get('optimizer', 'adamw'), 'validation_samples': config['validation_samples'],
            'epoch_validation_profile': QUICK_PROFILE}


def equal_state(before, after):
    if isinstance(before, torch.Tensor):
        return before.dtype == after.dtype and torch.equal(before, after)
    if isinstance(before, dict):
        return before.keys() == after.keys() and all(equal_state(before[k], after[k]) for k in before)
    if isinstance(before, (list, tuple)):
        return type(before) is type(after) and len(before) == len(after) and all(map(equal_state, before, after))
    return before == after


def import_backup(backup, work, config):
    source = backup / 'work/artifacts/flash'
    last = read(source / 'resume/last.json')
    source_pt = source / 'resume/last.pt'
    active = work / 'artifacts/flash'
    marker = active / 'cloud_resume_receipt.json'
    if marker.is_file():
        receipt = read(marker)
        require(receipt['cloud_checkpoint_sha256'] == last['sha256'], '本机已导入另一份断点。请保留现有训练进度。')
        print('CLOUD CHECKPOINT ALREADY IMPORTED', receipt['global_step'], flush=True)
        return
    require((last['model'], last['stage']) == (MODEL, STAGE) and
            re.fullmatch(r'\d{4}-\d{2}-\d{2}_flash_pretrain_\d+', last['run']), '请选择已核验的 flash 预训练解压目录。')
    require(source_pt.stat().st_size == last['bytes'] and sha(source_pt) == last['sha256'], '云端 last.pt 摘要不一致。')
    account = backup / 'work/runs/flash' / last['run']
    request, settings = read(account / 'request.json'), read(account / 'run.json')
    cloud_config, args, cloud_source = request['config'], request['args'], request['source_signature']
    require(quick_validation(cloud_config) and args['epochs'] == 50 and args['device'] == 'cuda' and not args.get('tiny')
            and not any(args.get(k) for k in ('batch_size', 'grad_accum', 'lr', 'max_samples', 'max_updates', 'optimizer')),
            '云端配置与完整 flash 快验方案不一致。')
    versions = read(RELEASE / SUPPORT[0]); files = snapshot_hashes(RELEASE)
    old_files = snapshot_hashes(LOCAL)
    old_source = digest(old_files)
    require(files == read(account / 'source_hashes.json') == snapshot_hashes(backup) and
            digest(files) == cloud_source == versions['new_source'] and old_source in (*versions['accepted_from'], cloud_source),
            '云端或本机运行源码不是已核验的兼容版本。')
    for directory in (LOCAL, backup):
        require(sha(directory / 'schemas/target69.json') == sha(RELEASE / 'schemas/target69.json'), '69点表不同。')
    print('核对本机索引与云端索引，并检查 GPA 图片是否存在。', flush=True)
    cloud_fp = settings['dataset_fingerprint']
    local_fp = verify_index(work, cloud_config, cloud_fp)
    cloud_fields = signature_fields(cloud_config, cloud_source, cloud_fp)
    require(cloud_fields['params'] == settings['params'] and cloud_fields['protocol'] == settings['protocol'] and
            digest(cloud_fields) == settings['signature'], '无法复算云端训练签名。')
    local_config = {**config, 'validation_samples': cloud_config['validation_samples'], 'epoch_validation_profile': QUICK_PROFILE}
    local_fields = signature_fields(local_config, cloud_source, local_fp)
    require(local_fields == {**cloud_fields, 'data': local_fp}, '本机有不同的训练参数。')

    best = source / 'stages/pretrain/best.safetensors'
    best_info = read(best.with_name('best.json'))
    require(best_info['model'] == MODEL and best_info['stage'] == STAGE and best_info['dataset_fingerprint'] == cloud_fp and
            sha(best) == best_info['weights_sha256'] and best_info['global_step'] <= last['global_step'], '最佳权重与备份不匹配。')
    write_budget = math.ceil(last['bytes'] * 1.03) + 16 * 1024**2
    free = shutil.disk_usage(work).free
    floor = int(local_config['minimum_free_gib'] * GiB)
    remaining = free - floor - 2 * write_budget - best.stat().st_size - 128 * 1024**2
    require(remaining >= 0, f'磁盘余量为 {free / GiB:.2f} GiB，写入导入副本并保留下一次检查点的空间不足。')
    local_config['image_cache_gib'] = min(local_config['image_cache_gib'], (remaining // (GiB // 4)) / 4)

    torch.set_num_threads(min(int(config.get('cpu_threads', 4)), 4))
    state = torch.load(source_pt, weights_only=True, map_location='cpu', mmap=True)
    require(all(state[k] == last[k] for k in ('model', 'stage', 'global_step', 'epoch', 'offset', 'phase')) and
            state['signature'] == settings['signature'] and state['source_signature'] == cloud_source and
            state['run_id'] == last['run'] and not state['tiny'] and not state['init_info'], '检查点内容与云端记录不同。')
    if best_info.get('validation_profile') != QUICK_PROFILE:
        require(state['best_score'] == -1e300, '快验的最佳分数状态与旧最佳权重冲突。')

    previous = LOCAL / '_patch_backups' / ('cloud-pretrain-step-' + str(last['global_step']))
    run = work / 'runs/flash' / last['run']
    require(all(path.resolve().is_relative_to(LOCAL) for path in (previous, run, active)), '备份或激活路径超出本机训练目录。')
    require(not previous.exists() and not run.exists(), '发现同编号的导入留档。请先核对本机记录。')
    runtime = [f'code/{name}' for name, value in files.items() if old_files.get(name) != value]
    runtime += list(SUPPORT)
    print('写入本机副本并逐项比对模型、解码器、优化器及随机状态。', flush=True)
    with tempfile.TemporaryDirectory(dir=work, prefix='.cloud-import-') as name:
        stage = Path(name).resolve()
        require(stage.parent == work, '导入临时目录超出工作区。')
        new = stage / 'flash'
        new_pt = new / 'resume/last.pt'; new_pt.parent.mkdir(parents=True)
        converted = {**state, 'signature': digest(local_fields)}
        torch.save(converted, new_pt)
        check = torch.load(new_pt, weights_only=True, map_location='cpu', mmap=True)
        require(equal_state(converted, check), '本机副本的检查点内容发生变化。')
        del check, state, converted
        new_last = {**last, 'sha256': sha(new_pt), 'bytes': new_pt.stat().st_size}
        save(new_pt.with_suffix('.json'), new_last)
        new_best = new / 'stages/pretrain/best.safetensors'; new_best.parent.mkdir(parents=True)
        try:
            os.link(best, new_best)
        except OSError:
            shutil.copyfile(best, new_best)
        save(new_best.with_name('best.json'), best_info)
        save(new / marker.name, {'cloud_checkpoint_sha256': last['sha256'], 'local_checkpoint_sha256': new_last['sha256'],
                                 'cloud_dataset_fingerprint': cloud_fp, 'local_dataset_fingerprint': local_fp,
                                 'global_step': last['global_step'], 'epoch': last['epoch'], 'offset': last['offset'],
                                 'run': last['run'], 'source_signature': cloud_source, 'validation_profile': QUICK_PROFILE,
                                 'image_cache_gib': local_config['image_cache_gib'], 'tensor_state_verified': True})
        shutil.copytree(account, stage / 'run')
        shutil.copytree(backup / 'code', stage / 'run/code')
        save(stage / 'run/state.json', {'state': 'imported_checkpoint'})

        previous.mkdir(parents=True)
        paths = [*runtime, 'config.json']
        for relative in paths:
            path = LOCAL / relative
            if path.is_file():
                old = previous / relative; old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, old)
        moved_old = moved_new = moved_run = False
        try:
            for relative in runtime:
                shutil.copyfile(RELEASE / relative, LOCAL / relative)
            require(snapshot_hashes(LOCAL) == files, '本机安装的运行源码与云端不一致。')
            save(LOCAL / 'config.json', local_config)
            if active.exists():
                active.rename(previous / 'artifacts-flash'); moved_old = True
            new.rename(active); moved_new = True
            (stage / 'run').rename(run); moved_run = True
        except BaseException:
            if moved_run:
                run.rename(stage / 'run')
            if moved_new:
                active.rename(new)
            if moved_old:
                (previous / 'artifacts-flash').rename(active)
            for relative in paths:
                path, old = LOCAL / relative, previous / relative
                if old.is_file():
                    shutil.copyfile(old, path)
                else:
                    path.unlink(missing_ok=True)
            raise
    print('CLOUD CHECKPOINT IMPORTED', last['global_step'], 'epoch', last['epoch'], 'offset', last['offset'],
          'image_cache_gib', local_config['image_cache_gib'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backup', type=Path)
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('在本机 WSL 的已有学生环境中执行导入。')
    config = read(LOCAL / 'config.json')
    work = (LOCAL / config['workspace']).resolve()
    require(work.is_relative_to(LOCAL) and (work / 'data/index.sqlite').is_file(), '本机工作区或索引不正确。')
    with exclusive(work / 'locks/gpu.lock'):
        import_backup(args.backup.resolve(), work, config)


if __name__ == '__main__':
    main()
