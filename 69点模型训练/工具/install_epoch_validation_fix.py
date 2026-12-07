"""Install bounded validation and epoch-boundary recovery in an idle trainer."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import zipfile

CODE = tuple('code/pose69train/' + name + '.py' for name in (
    'teacher_io', 'student_io', 'data', 'input_upgrade', 'engine', 'checkpoints', 'storage', 'validation_http'))
FILES = CODE + ('cloud/epoch_validation_sources.json', 'docs/FULL_TRAINING_MANUAL.md')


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
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.student-speed-', delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        temp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(temp, path)
    finally:
        if temp and temp.exists():
            temp.unlink()


def bundle(path):
    with zipfile.ZipFile(path) as archive:
        seed_manifest = archive.read('seed/manifest.json')
        seeds = json.loads(seed_manifest)
        entries = {}
        for item in seeds['images']:
            key = item['uri_sha256']
            require(re.fullmatch('[0-9a-f]{64}', key) and re.fullmatch('[0-9a-f]{64}', item['source_sha256'])
                    and item['file'] == key + '.asset', 'Invalid validation image identity.')
            name = 'seed/' + item['file']
            raw = archive.read(name)
            require(len(raw) == item['cache_bytes'] and sha(raw) == item['cache_sha256'], 'Validation image checksum failed.')
            entries[name] = raw
        allowed = {'__main__.py', 'manifest.json', 'seed/manifest.json', *entries} | {'payload/' + name for name in FILES}
        require(set(archive.namelist()) == allowed and len(archive.namelist()) == len(allowed), 'Unexpected patch files.')
        manifest = json.loads(archive.read('manifest.json'))
        require(sha(seed_manifest) == manifest['seed_manifest_sha256'], 'Validation image manifest checksum failed.')
        require(set(manifest['files']) == set(FILES), 'Patch manifest differs from the file list.')
        values = {}
        for name in FILES:
            raw = archive.read('payload/' + name)
            require(sha(raw) == manifest['files'][name], 'Patch content checksum failed: ' + name)
            if name.endswith('.py'):
                compile(raw, name, 'exec')
            values[name] = raw
    return values, seeds, entries


def show_checkpoint(root, work, model, versions):
    supported = source_hash(root) in (versions['install_from'], versions['new_source'])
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


def install(root, work, payload):
    from pose69train.common import exclusive

    versions = json.loads(payload['cloud/epoch_validation_sources.json'])
    with exclusive(work / 'locks/gpu.lock'):
        current = source_hash(root)
        require(current in (versions['install_from'], versions['new_source']),
                'Unrecognized training source. The student speed update must already be installed.')
        changes = {}
        for name in FILES:
            target = safe(root, name)
            before = target.read_bytes() if target.is_file() else None
            if before != payload[name]:
                changes[name] = (target, before, payload[name])
        if not changes:
            print('EPOCH VALIDATION PATCH ALREADY INSTALLED', flush=True)
            return
        backup_root = safe(root, '_patch_backups')
        backup_root.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='epoch_validation_' + date.today().isoformat() + '_', dir=backup_root))
        applied = []
        try:
            for name, (target, before, after) in changes.items():
                if before is not None:
                    write(backup / name, before)
                write(target, after)
                applied.append((target, before))
            require(source_hash(root) == versions['new_source'], 'Installed source did not match the verified release.')
            subprocess.run([sys.executable, '-B', '-c', 'from pose69train.student_io import StudentImageStore'],
                           cwd=root, env={**os.environ, 'PYTHONPATH': str(root / 'code')}, check=True, timeout=30)
        except BaseException:
            for target, before in reversed(applied):
                if before is None:
                    target.unlink()
                else:
                    write(target, before)
            raise
        print('EPOCH VALIDATION PATCH INSTALLED', flush=True)
        print('Source backup:', backup.relative_to(root), flush=True)


def seed_validation(root, work, config, sources, seeds, entries):
    from pose69train.common import exclusive
    from pose69train.image_cache import image_uri_key
    from pose69train.storage import Budget

    require(source_hash(root) == sources['new_source'], 'Install the epoch validation patch first.')
    index = work / 'data/index.sqlite'
    require(index.is_file(), 'The existing data index is required to verify validation images.')
    with exclusive(work / 'locks/gpu.lock'), closing(sqlite3.connect(index.as_uri() + '?mode=ro', uri=True)) as db:
        base = safe(work, 'verified_validation')
        file = safe(work, 'verified_validation/manifest.json')
        prior = read(file) if file.is_file() else {}
        writes = {}
        for item in seeds['images']:
            row = db.execute('SELECT role,payload FROM samples WHERE id=?', (item['sample_id'],)).fetchone()
            require(row is not None and row[0] == 'val', 'Validation sample not found in the active data index.')
            payload = json.loads(row[1])
            key = item['uri_sha256']
            require(image_uri_key(payload['image_uri']) == key and payload.get('image_sha256') in (None,'',item['source_sha256']),
                    'Verified image does not match the active data index.')
            identities = {name: item[name] for name in ('source_sha256','cache_sha256')}
            require(prior.get(key, identities) == identities, 'Existing verified validation asset has a different identity.')
            prior[key] = identities
            target = safe(work, 'verified_validation/' + item['file'])
            if not target.is_file() or sha(target.read_bytes()) != item['cache_sha256']:
                writes[target] = entries['seed/' + item['file']]
        budget = Budget({**config, 'workspace':str(work)})
        if writes:
            budget.ensure(sum(len(data) for data in writes.values()) + 4096)
        base.mkdir(exist_ok=True)
        for target, data in writes.items():
            write(target, data)
        write(file, (json.dumps(prior,indent=2)+'\n').encode('utf-8'))
    print(json.dumps({'state':'verified_validation_ready','images':len(seeds['images']),'new_or_repaired_files':len(writes)}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-package', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    parser.add_argument('--model', choices=['flash', 'max'], default='flash')
    parser.add_argument('--seed-validation', action='store_true')
    args = parser.parse_args()
    try:
        path = Path(sys.argv[0]).resolve()
        payload, seeds, entries = bundle(path)
        versions = json.loads(payload['cloud/epoch_validation_sources.json'])
        if args.check_package:
            print('PACKAGE OK: epoch-validation-fix-001')
            return 0
        root = path.parent.resolve()
        config_path = safe(root, 'config.json')
        require((root / 'train.py').is_file() and config_path.is_file(), 'Place the patch beside the existing train.py.')
        config = read(config_path)
        work = (root / config.get('workspace', 'work')).resolve()
        require(work.is_dir(), 'Existing training workspace is missing.')
        if args.checkpoint:
            show_checkpoint(root, work, args.model, versions)
        else:
            sys.path.insert(0, str(root / 'code'))
            if args.seed_validation:
                seed_validation(root, work, config, versions, seeds, entries)
            else:
                install(root, work, payload)
        return 0
    except Exception as error:
        print('EPOCH VALIDATION PATCH FAILED:', type(error).__name__, str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
