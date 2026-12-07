from __future__ import annotations

import csv
from datetime import date
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

EXPERIMENT = Path(__file__).resolve().parents[2]
PROGRAM = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.writing')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('cannot write an empty successful metric table')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_run(stage, device):
    base = EXPERIMENT/'实验'
    base.mkdir(exist_ok=True)
    prefix = date.today().strftime('%Y%m%d') + f'_{stage}_{device}_'
    for number in range(1, 10000):
        target = base/f'{prefix}{number:03d}'
        try:
            target.mkdir()
            return target
        except FileExistsError:
            continue
    raise RuntimeError('no free experiment identifier')


def source_snapshot(target):
    files = [(p, p.relative_to(PROGRAM)) for p in PROGRAM.rglob('*')
             if p.is_file() and p.suffix in {'.py','.json','.txt','.md'}
             and not {'.cache','__pycache__','.git'}.intersection(p.relative_to(PROGRAM).parts)]
    files.extend((p, Path('launchers')/p.name) for p in EXPERIMENT.iterdir()
                 if p.is_file() and (p.suffix in {'.cmd','.ps1','.sh'} or p.name == '运行设置.json'))
    hashes = {}
    for source, relative in files:
        dest = Path(target)/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        hashes[relative.as_posix()] = sha256(source)
    return hashes


def safe_log_line(line):
    # Runtime diagnostics retain messages without wall-clock prefixes.
    line = re.sub(r'\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?', '[runtime]', line)
    line = re.sub(r'^[IWEF]\d{4}\s+\d{2}:\d{2}:[\d.]+\s+\d+\s+', '', line)
    return line.rstrip('\r\n')


def checked_model_path(value):
    path = (EXPERIMENT/value).resolve()
    if not path.is_relative_to(EXPERIMENT):
        raise ValueError('model path escapes the experiment folder')
    return path


def ensure_model(entry):
    archive_path = checked_model_path(entry['archive'])
    if archive_path.stat().st_size != entry['archive_bytes'] or sha256(archive_path) != entry['archive_sha256']:
        raise ValueError(f"archive integrity failed: {entry['id']}")
    target = checked_model_path(entry['extract_dir'])
    lock_name = '_prepared.json'
    expected = {PurePosixPath(r['path']).as_posix(): r for r in entry['files']}

    def verify(folder):
        lock = read_json(folder/lock_name)
        if lock['archive_sha256'] != entry['archive_sha256']:
            raise ValueError('prepared model belongs to another archive')
        actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p.name != lock_name}
        if actual != set(expected):
            raise ValueError('prepared model contains missing or unexpected files')
        for relative, record in expected.items():
            path = (folder/relative).resolve()
            if not path.is_relative_to(folder.resolve()) or path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
                raise ValueError(f'prepared file integrity failed: {relative}')

    if target.exists():
        verify(target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(target.name+'.preparing')
        if staging.exists():
            raise FileExistsError('prior incomplete extraction preserved; inspect it before retrying')
        if shutil.disk_usage(target.parent).free < entry['unpacked_bytes']+2*1024**3:
            raise OSError('insufficient free space for this model and reserve')
        staging.mkdir()
        written = set()
        try:
            with tarfile.open(archive_path, 'r|gz') as archive:
                for member in archive:
                    relative = PurePosixPath(member.name)
                    if relative.is_absolute() or '..' in relative.parts or '\\' in member.name or member.issym() or member.islnk():
                        raise ValueError('unsafe archive member')
                    if member.isdir():
                        continue
                    key = relative.as_posix()
                    if not member.isfile() or key not in expected or key in written:
                        raise ValueError('unexpected or duplicate archive member')
                    record = expected[key]
                    if member.size != record['bytes']:
                        raise ValueError('archive member size changed')
                    destination = (staging/relative).resolve()
                    if not destination.is_relative_to(staging.resolve()):
                        raise ValueError('archive destination escapes the staging folder')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    h = hashlib.sha256()
                    with archive.extractfile(member) as source, destination.open('xb') as output:
                        for block in iter(lambda: source.read(1048576), b''):
                            h.update(block)
                            output.write(block)
                    if h.hexdigest() != record['sha256']:
                        raise ValueError('archive member hash changed')
                    written.add(key)
            if written != set(expected):
                raise ValueError('archive did not yield all expected members')
            save_json(staging/lock_name, {'model_id': entry['id'], 'date': date.today().isoformat(),
                                        'archive_sha256': entry['archive_sha256'], 'files': len(written)})
            staging.rename(target)
        except BaseException:
            # The partial directory is an audit artifact, never a usable model.
            raise
        verify(target)
    root = (target/entry['saved_model_root']).resolve()
    if not root.is_relative_to(target) or not (root/'saved_model.pb').is_file():
        raise ValueError('prepared SavedModel root is invalid')
    return root
