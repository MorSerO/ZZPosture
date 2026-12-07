"""Install the fixed 64-record epoch-validation profile in an idle trainer."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

CODE = tuple('code/pose69train/' + name + '.py' for name in (
    'teacher_io', 'student_io', 'data', 'input_upgrade', 'engine', 'operations', 'worker',
    'checkpoints', 'storage', 'validation_http', 'val_profile'))
FILES = CODE + ('cloud/quick_validation_sources.json', 'cloud/full_training_check.py', 'docs/FULL_TRAINING_MANUAL.md')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def source_hash(root):
    code = root / 'code'
    table = {path.relative_to(code).as_posix(): sha(path.read_bytes())
             for path in sorted(code.rglob('*.py')) if '__pycache__' not in path.parts}
    return sha(canonical(table))


def safe(root, name):
    path = root / name
    require(path.resolve().is_relative_to(root), 'Patch path leaves the project: ' + name)
    for parent in (path, *path.parents):
        if parent == root:
            break
        require(not parent.is_symlink(), 'Patch target is a symbolic link: ' + name)
    return path


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.quick-val-', delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        temp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(temp, path)
    finally:
        if temp and temp.exists():
            temp.unlink()


def bundle(path):
    with zipfile.ZipFile(path) as archive:
        allowed = {'__main__.py', 'manifest.json'} | {'payload/' + name for name in FILES}
        require(set(archive.namelist()) == allowed and len(archive.namelist()) == len(allowed), 'Unexpected patch files.')
        manifest = json.loads(archive.read('manifest.json'))
        require(set(manifest['files']) == set(FILES), 'Patch manifest differs from the file list.')
        values = {}
        for name in FILES:
            raw = archive.read('payload/' + name)
            require(sha(raw) == manifest['files'][name], 'Patch content checksum failed: ' + name)
            if name.endswith('.py'):
                compile(raw, name, 'exec')
            values[name] = raw
    return values


def show_checkpoint(root, work, model, versions):
    supported = source_hash(root) in (*versions['accepted_from'], versions['new_source'])
    path = work / 'artifacts' / model / 'resume/last.json'
    if not path.is_file():
        print(json.dumps({'state': 'no_saved_checkpoint', 'model': model, 'source_supported': supported}))
        return
    info = read(path)
    weight = path.with_suffix('.pt')
    result = {'state': 'saved_checkpoint', 'model': model, 'stage': info['stage'], 'saved_step': info['global_step'],
              'saved_samples_in_epoch': info.get('offset', 0), 'saved_epochs': info.get('epoch', 0),
              'phase': info.get('phase', 'legacy'),
              'file_size_matches_receipt': weight.is_file() and weight.stat().st_size == info.get('bytes'),
              'source_supported': supported}
    run_name = info.get('run', '')
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}_' + model + r'_[a-z]+_\d+', run_name):
        history = work / 'runs' / model / run_name / 'history.jsonl'
        if history.is_file():
            with history.open('rb') as stream:
                stream.seek(max(0, history.stat().st_size - 8192))
                for line in reversed(stream.read().splitlines()):
                    try:
                        last = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    result['last_logged_step'] = last.get('global_step')
                    break
    print(json.dumps(result, indent=2), flush=True)


def install(root, work, config_path, payload):
    from pose69train.common import exclusive

    versions = json.loads(payload['cloud/quick_validation_sources.json'])
    with exclusive(work / 'locks/gpu.lock'):
        current = source_hash(root)
        require(current in (*versions['accepted_from'], versions['new_source']),
                'Unrecognized training source. Keep it and use the matching update.')
        config_before = config_path.read_bytes()
        config = json.loads(config_before.decode('utf-8-sig'))
        require('validation_samples' in config, 'Use the prepared full training configuration before enabling quick validation.')
        require((root / config.get('workspace','work')).resolve() == work, 'The configured workspace changed while acquiring the lock.')
        quick = {'validation_samples':64,'epoch_validation_profile':'quick-val-64-v1'}
        already_enabled = all(config.get(key) == value for key,value in quick.items())
        require(already_enabled or (config['validation_samples'] is None and 'epoch_validation_profile' not in config),
                'The configuration already has another validation profile. Keep it and use a matching run.')
        changes = {}
        for name in FILES:
            target = safe(root, name)
            before = target.read_bytes() if target.is_file() else None
            if before != payload[name]:
                changes[name] = (target, before, payload[name])
        if not already_enabled:
            changes['config.json'] = (config_path,config_before,
                                     (json.dumps({**config,**quick},ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
        if not changes:
            print('QUICK VAL PATCH ALREADY INSTALLED', flush=True)
            return
        backup_root = safe(root, '_patch_backups')
        backup_root.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='quick_val_' + date.today().isoformat() + '_', dir=backup_root))
        applied = []
        try:
            for name, (target, before, after) in changes.items():
                if before is not None:
                    write(backup / name, before)
                write(target, after)
                applied.append((target, before))
            require(source_hash(root) == versions['new_source'], 'Installed source did not match the verified release.')
            probe = ('import json,sys; sys.path.insert(0,"cloud"); from full_training_check import check_validation_config; '
                     'from pose69train.common import read; print(json.dumps({"validation_profile":check_validation_config(read("config.json"))}))')
            subprocess.run([sys.executable, '-B', '-c', probe],
                           cwd=root, env={**os.environ, 'PYTHONPATH': str(root / 'code')}, check=True, timeout=30)
        except BaseException:
            for target, before in reversed(applied):
                if before is None:
                    target.unlink()
                else:
                    write(target, before)
            raise
        print('QUICK VAL PATCH INSTALLED | up to 64 people per epoch', flush=True)
        print('Source backup:', backup.relative_to(root), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-package', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    parser.add_argument('--model', choices=['flash', 'max'], default='flash')
    args = parser.parse_args()
    try:
        path = Path(sys.argv[0]).resolve()
        payload = bundle(path)
        if args.check_package:
            print('PACKAGE OK: quick-val-64-v1')
            return 0
        root = path.parent.resolve()
        config_path = safe(root, 'config.json')
        require((root / 'train.py').is_file() and config_path.is_file(), 'Place the patch beside the existing train.py.')
        config = read(config_path)
        work = (root / config.get('workspace', 'work')).resolve()
        require(work.is_dir(), 'Existing training workspace is missing.')
        if args.checkpoint:
            show_checkpoint(root, work, args.model, json.loads(payload['cloud/quick_validation_sources.json']))
        else:
            sys.path.insert(0, str(root / 'code'))
            install(root, work, config_path, payload)
        return 0
    except Exception as error:
        print('QUICK VAL PATCH FAILED:', type(error).__name__, str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
