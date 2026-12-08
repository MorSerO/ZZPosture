"""Paths, JSON helpers, hashing, atomic writes and a small logger."""
from __future__ import annotations
import datetime, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {'body17': list(range(17)), 'foot6': list(range(17, 23)),
          'face38': list(range(23, 61)), 'gpa8': list(range(61, 69))}
POINTS = 69


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else (ROOT / path).resolve()


def load_config(path=None):
    config = read_json(path or ROOT / 'config.json')
    config['_path'] = str(Path(path or ROOT / 'config.json').resolve())
    return config


def workspace(config):
    return resolve(config['workspace'])


def today():
    return datetime.date.today().isoformat()


class Log:
    """Writes each event as one JSON line to a file and a short line to the console."""

    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start = time.perf_counter()

    def __call__(self, event, **fields):
        record = {'event': event, 'elapsed_s': round(time.perf_counter() - self.start, 1), **fields}
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=float) + '\n')
        shown = ' '.join(f'{k}={v:.5g}' if isinstance(v, float) else f'{k}={v}' for k, v in fields.items())
        print(f'[{record["elapsed_s"]:>8.1f}s] {event} {shown}', flush=True, file=sys.stdout)
