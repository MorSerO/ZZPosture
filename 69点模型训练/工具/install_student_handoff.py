"""Entry point for the in-place student-training handoff ZIP."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import zipfile

RUNTIME = {
    'code/pose69train/data.py', 'code/pose69train/cooperation.py', 'code/pose69train/storage.py',
    'code/pose69train/teacher_io.py', 'code/pose69train/image_transport.py',
}
TARGETS = RUNTIME | {'cloud/student_handoff.py', 'cloud/student_handoff_manifest.json',
                     'docs/FULL_TRAINING_MANUAL.md', 'docs/TEACHER_COLLABORATION.md'}
PREREQUISITES = {'train.py', 'run_stage.sh', 'code/pose69train/common.py', 'code/pose69train/teacher_protocol.py',
                 'schemas/teacher_plan.json', 'schemas/teacher_assets.json', 'schemas/target69.json',
                 'cloud/full_training_check.py', 'full_training_config.json'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def atomic_write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.handoff-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
        temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def target_path(root, relative):
    path = root / relative
    require(path.resolve().is_relative_to(root), 'Patch path leaves the project: ' + relative)
    for component in (path, *path.parents):
        if component == root:
            break
        require(not component.is_symlink(), 'Patch target is a symbolic link: ' + relative)
    return path


def read_archive(path):
    with zipfile.ZipFile(path) as archive:
        names = {'__main__.py', 'patch_manifest.json'} | {'payload/' + name for name in TARGETS}
        require(len(archive.namelist()) == len(names) and set(archive.namelist()) == names, 'Unexpected ZIP payload.')
        manifest = json.loads(archive.read('patch_manifest.json'))
        require(set(manifest['files']) == TARGETS and set(manifest['prerequisites']) == PREREQUISITES,
                'Patch manifest differs from the approved file set.')
        payload = {}
        for name, row in manifest['files'].items():
            raw = archive.read('payload/' + name)
            require(len(raw) == row['bytes'] and digest(raw) == row['sha256'], 'Patch file integrity failed: ' + name)
            if name.endswith('.py'):
                compile(raw, name, 'exec')
            payload[name] = raw
        return manifest, payload


def bank_snapshot(work):
    path = work / 'data/index.sqlite'
    require(path.is_file(), 'Existing data/index.sqlite is missing in the configured workspace.')
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=30)) as db:
        values = dict(db.execute('SELECT key,value FROM metadata'))
        require(values.get('teacher_bank_protocol') == 'five-family-full-2d-v1',
                'This is not the five-teacher bank that produced the current exports.')
        return {'fingerprint': values['fingerprint'], 'teachers': db.execute(
            'SELECT teacher, signature, completed FROM teacher_runs ORDER BY teacher').fetchall(),
            'coordinates': db.execute('SELECT teacher, COUNT(*) FROM pseudo GROUP BY teacher ORDER BY teacher').fetchall()}


def check_resume(work):
    for model in ('flash', 'max'):
        folder = work / 'artifacts' / model
        last = folder / 'resume/last.json'
        if last.is_file():
            stage = read(last)['stage']
            best = folder / 'stages' / stage / 'best.json'
            require(best.is_file() and read(best).get('training_complete') is True,
                    'An unfinished student checkpoint uses the current source. Keep the existing code for that resume: ' + model)


def install(path, manifest, payload):
    root = path.parent.resolve()
    config_file = root / 'config.json'
    require((root / 'train.py').is_file() and config_file.is_file(), 'Place the patch beside the existing train.py and config.json.')
    for name, expected in manifest['prerequisites'].items():
        source = target_path(root, name)
        require(source.is_file() and digest(source.read_bytes()) == expected,
                'Existing program does not match the five-teacher baseline: ' + name)
    config_raw = config_file.read_bytes()
    config = json.loads(config_raw.decode('utf-8-sig'))
    work = (root / config.get('workspace', 'work')).resolve()
    require(work.is_dir(), 'The configured workspace is missing.')
    sys.path.insert(0, str(root / 'code'))
    from pose69train.common import exclusive

    with exclusive(work / 'locks/gpu.lock'):
        before = bank_snapshot(work)
        changes = {}
        for name, raw in payload.items():
            target = target_path(root, name)
            current = target.read_bytes() if target.is_file() else None
            if current == raw:
                continue
            if not name.startswith('docs/'):
                require(digest(current) in manifest['files'][name]['accepted_before_sha256'],
                        'Unrecognized file version. Keep the existing file: ' + name)
            changes[name] = (target, current, raw)
        if not changes:
            print('STUDENT HANDOFF PATCH ALREADY INSTALLED', flush=True)
            return
        if changes.keys() & RUNTIME:
            check_resume(work)
        backups = target_path(root, '_patch_backups')
        backups.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='student_handoff_' + date.today().isoformat() + '_', dir=backups))
        for name, (_, current, _) in changes.items():
            if current is not None:
                atomic_write(backup / name, current)
        applied = []
        try:
            for target, current, raw in changes.values():
                atomic_write(target, raw)
                applied.append((target, current))
            subprocess.run([sys.executable, '-B', str(root / 'cloud/student_handoff.py'), '--help'], cwd=root,
                           env={**os.environ, 'POSE69_ROOT': str(root), 'PYTHONUTF8': '1'}, stdout=subprocess.DEVNULL, check=True)
            require(bank_snapshot(work) == before and config_file.read_bytes() == config_raw,
                    'Existing label counts or config changed during patch installation.')
            report = {'date': date.today().isoformat(), 'patch': manifest['patch'], 'bank': before,
                      'changed_files': {name: {'before': digest(current), 'after': digest(raw)}
                                        for name, (_, current, raw) in changes.items()}}
            atomic_write(backup / 'receipt.json', (json.dumps(report, indent=2) + '\n').encode())
        except BaseException:
            for target, current in reversed(applied):
                if current is None:
                    target.unlink()
                else:
                    atomic_write(target, current)
            raise
        print('STUDENT HANDOFF PATCH INSTALLED', flush=True)
        print('Code backup:', backup.relative_to(root), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-package', action='store_true')
    args = parser.parse_args()
    try:
        path = Path(sys.argv[0]).resolve()
        manifest, payload = read_archive(path)
        if args.check_package:
            print('PACKAGE OK:', manifest['patch'], flush=True)
        else:
            install(path, manifest, payload)
        return 0
    except Exception as error:
        print('HANDOFF PATCH FAILED:', type(error).__name__, str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
