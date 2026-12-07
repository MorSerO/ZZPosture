"""Install the stage diagnostic outside the worker's checkpoint source tree."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

FILES = ('cloud/stage_progress.py', 'cloud/full_training_check.py', 'docs/FULL_TRAINING_MANUAL.md')


def digest(raw):
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def read_bundle(path):
    with zipfile.ZipFile(path) as archive:
        expected = {'__main__.py', 'manifest.json'} | {'payload/' + name for name in FILES}
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError('Unexpected patch file list.')
        manifest = json.loads(archive.read('manifest.json'))
        if set(manifest['files']) != set(FILES):
            raise ValueError('Unexpected patch manifest.')
        payload = {}
        for name in FILES:
            row = manifest['files'][name]
            raw = archive.read('payload/' + name)
            if len(raw) != row['bytes'] or digest(raw) != row['sha256']:
                raise ValueError('Patch file failed integrity check: ' + name)
            if name.endswith('.py'):
                compile(raw, name, 'exec')
            payload[name] = raw
        return manifest, payload


def target_path(root, name):
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError('Unexpected path outside the training directory: ' + name)
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError('Cannot replace a symbolic link: ' + name)
    return path


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.stage-check-', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def install(root, manifest, payload):
    if not all((root / name).is_file() for name in ('train.py', 'config.json', 'code/pose69train/common.py')):
        raise ValueError('Place the ZIP beside the existing train.py and config.json.')
    sys.path.insert(0, str(root / 'code'))
    from pose69train.common import exclusive

    backups = target_path(root, '_patch_backups')
    backups.mkdir(exist_ok=True)
    with exclusive(backups / 'stage-check-install.lock'):
        changes = {}
        for name in FILES:
            path = target_path(root, name)
            previous = path.read_bytes() if path.is_file() else None
            if previous == payload[name]:
                continue
            if name.endswith('.py') and digest(previous) not in manifest['files'][name]['accepted_before_sha256']:
                raise ValueError('Unexpected existing checker version: ' + name)
            changes[name] = (path, previous)
        if not changes:
            print('STAGE CHECK PATCH ALREADY INSTALLED', flush=True)
            return
        backup = Path(tempfile.mkdtemp(prefix='stage_check_' + date.today().isoformat() + '_', dir=backups))
        for name, (_, previous) in changes.items():
            if previous is not None:
                atomic_write(backup / name, previous)
        applied = []
        try:
            for name, (path, previous) in changes.items():
                atomic_write(path, payload[name])
                applied.append((path, previous))
            subprocess.run([sys.executable, '-B', str(root / 'cloud/full_training_check.py'), '--help'], cwd=root,
                           env={**os.environ, 'POSE69_ROOT': str(root), 'PYTHONUTF8': '1'},
                           stdout=subprocess.DEVNULL, check=True, timeout=30)
        except BaseException:
            for path, previous in reversed(applied):
                if previous is None:
                    path.unlink()
                else:
                    atomic_write(path, previous)
            raise
        print('STAGE CHECK PATCH INSTALLED', flush=True)
        print('Previous files:', backup.relative_to(root), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-package', action='store_true')
    args = parser.parse_args()
    try:
        path = Path(sys.argv[0]).resolve()
        manifest, payload = read_bundle(path)
        if args.check_package:
            print('PACKAGE OK:', manifest['patch'], flush=True)
        else:
            install(path.parent, manifest, payload)
        return 0
    except Exception as error:
        print('STAGE CHECK PATCH FAILED:', type(error).__name__, str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
