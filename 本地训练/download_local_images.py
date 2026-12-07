"""Resumable, SHA-256 verified downloader for all remote training/eval images."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import threading
import time
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))

from pose69train.image_cache import decode_rgb, image_uri_key
from pose69train.local_images import local_image_path, local_image_relpath
from pose69train.validation_http import official_alternate

ACTIVE_STAGE_ROLES_ALL = {'train', 'val'}
ACTIVE_STAGE_ROLES_GT = {'quality_train', 'quality_val', 'calibration_prob', 'calibration_set', 'test'}
MAX_IMAGE_BYTES = 32 * 1024 * 1024


def translate_local_path(uri: str) -> Path:
    if os.name == 'nt' and uri.startswith('/mnt/') and len(uri) > 6 and uri[6] == '/':
        drive = uri[5].upper()
        return Path(f'{drive}:/' + uri[7:])
    return Path(uri)


def load_tasks(index_path: Path, cache_db_path: Path, scope: str):
    """Collect unique remote images required by the requested scope, plus GPA verification."""
    with closing(sqlite3.connect(index_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=60)) as db:
        fingerprint, = db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
        bindings = dict(db.execute('SELECT uri_key, raw_sha256 FROM teacher_image_sources').fetchall())

        tasks: dict[str, dict] = {}
        gpa_uris: set[str] = set()
        role_counts = defaultdict(lambda: defaultdict(int))

        for role, gt, payload_str in db.execute('SELECT role, gt, payload FROM samples'):
            row = json.loads(payload_str)
            uri = row['image_uri']
            fam = row.get('source_family', 'unknown')
            if not uri.startswith(('http://', 'https://')):
                gpa_uris.add(uri)
                continue
            if scope == 'active':
                needed = (role in ACTIVE_STAGE_ROLES_ALL) or (role in ACTIVE_STAGE_ROLES_GT and gt > 0)
                if not needed:
                    continue
            key = image_uri_key(uri)
            entry = tasks.get(key)
            if entry is None:
                entry = {
                    'key': key,
                    'uri': uri,
                    'family': fam,
                    'expected_sha': bindings.get(key) or row.get('image_sha256'),
                    'width': row.get('width'),
                    'height': row.get('height'),
                    'roles': {role},
                }
                tasks[key] = entry
            else:
                entry['roles'].add(role)
                if entry['width'] is None and row.get('width') is not None:
                    entry['width'] = row.get('width')
                    entry['height'] = row.get('height')

    # Also cross-check any previously verified origins from cache.sqlite (read-only).
    if cache_db_path.is_file():
        with closing(sqlite3.connect(cache_db_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)) as cdb:
            if cdb.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='origins'").fetchone():
                for key, raw_sha in cdb.execute('SELECT key, raw_sha FROM origins'):
                    entry = tasks.get(key)
                    if entry is not None:
                        if entry['expected_sha'] and entry['expected_sha'] != raw_sha:
                            raise ValueError(f'Origin conflict for {key}: binding != origins')
                        if not entry['expected_sha']:
                            entry['expected_sha'] = raw_sha

    for entry in tasks.values():
        for r in entry['roles']:
            role_counts[r][entry['family']] += 1

    # Prioritize validation/eval/quality/calibration images first, then train (COCO then Open Images).
    def sort_key(item: dict):
        priority = 0 if ('val' in item['roles'] or any(r in ACTIVE_STAGE_ROLES_GT for r in item['roles'])) else 1
        fam_rank = 0 if item['family'] == 'coco2017' else 1
        return (priority, fam_rank, item['key'])

    ordered = sorted(tasks.values(), key=sort_key)
    return fingerprint, ordered, gpa_uris, role_counts


def open_state_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute(
        'CREATE TABLE IF NOT EXISTS files ('
        'uri_key TEXT PRIMARY KEY,'
        'family TEXT NOT NULL,'
        'rel_path TEXT NOT NULL,'
        'raw_sha256 TEXT NOT NULL,'
        'bytes INTEGER NOT NULL,'
        'width INTEGER NOT NULL,'
        'height INTEGER NOT NULL,'
        'expected_matched INTEGER NOT NULL'
        ')'
    )
    db.execute(
        'CREATE TABLE IF NOT EXISTS failures ('
        'uri_key TEXT PRIMARY KEY,'
        'family TEXT NOT NULL,'
        'error TEXT NOT NULL,'
        'attempts INTEGER NOT NULL'
        ')'
    )
    db.commit()
    return db


class Downloader:
    def __init__(self, out_root: Path, workers: int, min_free_gib: float, timeout: float):
        self.out_root = out_root
        self.workers = workers
        self.min_free_bytes = int(min_free_gib * 1024**3)
        self.timeout = timeout
        self.local = threading.local()
        self.stop_event = threading.Event()
        self.disk_low = threading.Event()
        self.sessions: list[requests.Session] = []
        self.sessions_lock = threading.Lock()

    def session(self) -> requests.Session:
        sess = getattr(self.local, 'session', None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
            sess.mount('http://', adapter)
            sess.mount('https://', adapter)
            sess.headers.update({
                'Accept-Encoding': 'identity',
                'User-Agent': 'pose69-local-mirror',
                'Connection': 'keep-alive',
            })
            self.local.session = sess
            with self.sessions_lock:
                self.sessions.append(sess)
        return sess

    def close(self):
        with self.sessions_lock:
            for sess in self.sessions:
                try:
                    sess.close()
                except Exception:
                    pass
            self.sessions.clear()

    def fetch_one(self, item: dict):
        if self.stop_event.is_set():
            return ('stopped', item, None)
        if shutil.disk_usage(self.out_root).free < self.min_free_bytes:
            self.disk_low.set()
            self.stop_event.set()
            return ('disk_low', item, None)

        uri = item['uri']
        key = item['key']
        expected_sha = item['expected_sha']
        rel = local_image_relpath(uri, key)
        target = self.out_root / rel
        alternate = official_alternate(uri)

        # If file already exists on disk (e.g., from a previous interrupted run before DB commit), verify it first.
        if target.is_file():
            try:
                raw = target.read_bytes()
                actual_sha = hashlib.sha256(raw).hexdigest()
                if expected_sha and actual_sha != expected_sha:
                    target.unlink(missing_ok=True)
                else:
                    img = decode_rgb(raw)
                    if item['width'] and img.size != (item['width'], item['height']):
                        target.unlink(missing_ok=True)
                    else:
                        return ('ok', item, {
                            'rel_path': rel.as_posix(),
                            'raw_sha256': actual_sha,
                            'bytes': len(raw),
                            'width': img.width,
                            'height': img.height,
                            'expected_matched': 1 if expected_sha else 0,
                            'reused': True,
                        })
            except Exception:
                target.unlink(missing_ok=True)

        sess = self.session()
        last_error = 'unknown'
        max_attempts = 6
        for attempt in range(1, max_attempts + 1):
            if self.stop_event.is_set():
                return ('stopped', item, None)
            endpoint = alternate if (attempt % 2 == 0 and alternate != uri) else uri
            attempt_start = time.perf_counter()
            try:
                with sess.get(endpoint, timeout=(15, self.timeout), stream=True) as resp:
                    if resp.status_code >= 400:
                        last_error = f'HTTP {resp.status_code}'
                        retryable = resp.status_code in (408, 425, 429) or 500 <= resp.status_code <= 599
                        if not retryable and not (attempt == 1 and alternate != uri):
                            break
                        time.sleep(min(2 ** (attempt - 1) * 0.5, 8.0))
                        continue
                    cl_header = resp.headers.get('Content-Length')
                    expected_len = int(cl_header) if cl_header and cl_header.isdigit() else None
                    if expected_len is not None and expected_len > MAX_IMAGE_BYTES:
                        last_error = f'too_large:{expected_len}'
                        break
                    chunks = []
                    total = 0
                    for chunk in resp.iter_content(chunk_size=128 * 1024):
                        if time.perf_counter() - attempt_start > max(90.0, self.timeout * 2):
                            raise TimeoutError('total_attempt_deadline')
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > MAX_IMAGE_BYTES:
                            raise ValueError('Image exceeds 32 MiB limit')
                        chunks.append(chunk)
                    raw = b''.join(chunks)
                    if expected_len is not None and len(raw) != expected_len:
                        last_error = f'incomplete_read:{len(raw)}/{expected_len}'
                        time.sleep(min(0.5 * attempt, 4.0))
                        continue
                actual_sha = hashlib.sha256(raw).hexdigest()
                if expected_sha and actual_sha != expected_sha:
                    last_error = f'sha_mismatch:expected={expected_sha[:12]},got={actual_sha[:12]}'
                    time.sleep(min(0.5 * attempt, 4.0))
                    continue
                img = decode_rgb(raw)
                if item['width'] and img.size != (item['width'], item['height']):
                    last_error = f'dim_mismatch:expected={(item["width"], item["height"])},got={img.size}'
                    time.sleep(min(0.5 * attempt, 4.0))
                    continue

                # Check disk floor again right before writing.
                if shutil.disk_usage(self.out_root).free - len(raw) < self.min_free_bytes:
                    self.disk_low.set()
                    self.stop_event.set()
                    return ('disk_low', item, None)

                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + f'.partial.{threading.get_ident()}')
                try:
                    tmp.write_bytes(raw)
                    os.replace(tmp, target)
                finally:
                    tmp.unlink(missing_ok=True)

                return ('ok', item, {
                    'rel_path': rel.as_posix(),
                    'raw_sha256': actual_sha,
                    'bytes': len(raw),
                    'width': img.width,
                    'height': img.height,
                    'expected_matched': 1 if expected_sha else 0,
                    'reused': False,
                })
            except Exception as exc:
                last_error = f'{type(exc).__name__}:{exc}'
                if attempt < max_attempts:
                    time.sleep(min(2 ** (attempt - 1) * 0.5, 8.0))
        return ('fail', item, {'error': last_error, 'attempts': max_attempts})


def main(argv=None):
    parser = argparse.ArgumentParser(description='Download all required remote images to local_images/')
    parser.add_argument('--scope', choices=['active', 'all'], default='active',
                        help='active = all images used across all 7 stages incl. full val (100,743); all = all indexed remote images (105,557)')
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--min-free-gib', type=float, default=2.8)
    parser.add_argument('--timeout', type=float, default=45.0)
    parser.add_argument('--limit', type=int, default=None, help='Optional limit on pending images to download this run')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--out', default=str(ROOT / 'local_images'))
    args = parser.parse_args(argv)

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    index_path = ROOT / 'work/data/index.sqlite'
    cache_db_path = ROOT / 'work/cache.sqlite'
    if not index_path.is_file():
        print('ERROR: index.sqlite missing:', index_path, file=sys.stderr)
        return 1

    print('Scanning index.sqlite ...', flush=True)
    fingerprint, tasks, gpa_uris, role_counts = load_tasks(index_path, cache_db_path, args.scope)

    missing_gpa = sum(1 for u in gpa_uris if not translate_local_path(u).is_file())
    fam_totals = defaultdict(int)
    for t in tasks:
        fam_totals[t['family']] += 1
    free_gib = shutil.disk_usage(out_root).free / (1024**3)
    print(f'Dataset fingerprint: {fingerprint}', flush=True)
    print(f'Scope={args.scope}: {len(tasks)} unique remote images ({dict(fam_totals)}); local GPA={len(gpa_uris)} (missing={missing_gpa})', flush=True)
    print(f'Free disk space at {out_root}: {free_gib:.2f} GiB (safety floor: {args.min_free_gib:.2f} GiB)', flush=True)
    if missing_gpa:
        print(f'WARNING: {missing_gpa} GPA local files not found!', file=sys.stderr)

    state_db = open_state_db(out_root / 'download_state.sqlite')
    try:
        existing = {
            row[0]: (row[1], row[2], row[3])
            for row in state_db.execute('SELECT uri_key, rel_path, bytes, raw_sha256 FROM files')
        }
        already_ok = 0
        pending = []
        total_ok_bytes = 0
        for item in tasks:
            rec = existing.get(item['key'])
            if rec is not None:
                rel_path, size_bytes, saved_sha = rec
                fp = out_root / rel_path
                if fp.is_file() and fp.stat().st_size == size_bytes:
                    if not item['expected_sha'] or item['expected_sha'] == saved_sha:
                        already_ok += 1
                        total_ok_bytes += size_bytes
                        continue
                state_db.execute('DELETE FROM files WHERE uri_key=?', (item['key'],))
            pending.append(item)
        state_db.commit()

        print(f'Already verified on disk: {already_ok}/{len(tasks)} ({total_ok_bytes / 1024**3:.2f} GiB); pending: {len(pending)}', flush=True)
        if args.verify_only:
            return 0 if (already_ok == len(tasks) and missing_gpa == 0) else 3

        if args.limit is not None:
            pending = pending[:args.limit]
            print(f'Applying --limit {args.limit}: downloading up to {len(pending)} images this run.', flush=True)

        downloaded = 0
        reused = 0
        failed = 0
        new_bytes = 0
        started = time.perf_counter()
        last_log = started
        unsaved = 0
        dl = Downloader(out_root, args.workers, args.min_free_gib, args.timeout)

        def run_batch(batch_items, pass_label='main'):
            nonlocal downloaded, reused, failed, new_bytes, total_ok_bytes, last_log, unsaved
            failed_items = []
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                it = iter(batch_items)
                inflight = set()
                max_inflight = args.workers * 4

                def refill():
                    while len(inflight) < max_inflight and not dl.stop_event.is_set():
                        try:
                            nxt = next(it)
                        except StopIteration:
                            break
                        inflight.add(pool.submit(dl.fetch_one, nxt))

                refill()
                while inflight:
                    done_batch = []
                    for fut in as_completed(inflight):
                        done_batch.append(fut)
                        if len(done_batch) >= 16:
                            break
                    for fut in done_batch:
                        inflight.discard(fut)
                        status, item, info = fut.result()
                        if status == 'ok':
                            state_db.execute(
                                'INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?)',
                                (item['key'], item['family'], info['rel_path'], info['raw_sha256'],
                                 info['bytes'], info['width'], info['height'], info['expected_matched'])
                            )
                            state_db.execute('DELETE FROM failures WHERE uri_key=?', (item['key'],))
                            if info['reused']:
                                reused += 1
                            else:
                                downloaded += 1
                            new_bytes += info['bytes']
                            total_ok_bytes += info['bytes']
                            unsaved += 1
                        elif status == 'fail':
                            failed_items.append(item)
                            state_db.execute(
                                'INSERT OR REPLACE INTO failures VALUES (?,?,?,?)',
                                (item['key'], item['family'], info['error'][:500], info['attempts'])
                            )
                            unsaved += 1
                        if unsaved >= 200:
                            state_db.commit()
                            unsaved = 0
                    refill()
                    now = time.perf_counter()
                    if now - last_log >= 20.0:
                        elapsed = now - started
                        done_now = already_ok + downloaded + reused
                        rate = (downloaded + reused) / max(elapsed, 1e-6)
                        mb_s = (new_bytes / (1024**2)) / max(elapsed, 1e-6)
                        rem = len(tasks) - done_now
                        eta_min = (rem / rate / 60.0) if rate > 0 else 0.0
                        cur_free = shutil.disk_usage(out_root).free / (1024**3)
                        print(
                            f'[{elapsed:7.1f}s] ({pass_label}) verified={done_now}/{len(tasks)} '
                            f'(+{downloaded} dl, +{reused} reused, {len(failed_items)} fail) | '
                            f'{rate:.1f} img/s, {mb_s:.2f} MiB/s | '
                            f'total={total_ok_bytes / 1024**3:.2f} GiB, free={cur_free:.2f} GiB | '
                            f'ETA~{eta_min:.1f} min',
                            flush=True,
                        )
                        last_log = now
            state_db.commit()
            return failed_items

        try:
            failed_items = run_batch(pending, 'main')
            for retry_round in range(1, 3):
                if not failed_items or dl.stop_event.is_set() or len(failed_items) > 1000:
                    break
                print(f'Retry pass {retry_round} for {len(failed_items)} failed images ...', flush=True)
                time.sleep(3.0)
                failed_items = run_batch(failed_items, f'retry{retry_round}')
            failed = len(failed_items)
        except KeyboardInterrupt:
            print('Interrupted by user; flushing verified progress ...', flush=True)
            dl.stop_event.set()
            state_db.commit()
            return 130
        finally:
            state_db.commit()
            dl.close()

        verified_total, verified_bytes, matched_bindings = state_db.execute(
            'SELECT COUNT(*), COALESCE(SUM(bytes),0), COALESCE(SUM(expected_matched),0) FROM files'
        ).fetchone()
        by_family = dict(state_db.execute('SELECT family, COUNT(*) FROM files GROUP BY family').fetchall())
        elapsed = time.perf_counter() - started
        cur_free = shutil.disk_usage(out_root).free / (1024**3)
        print(
            f'Run finished in {elapsed:.1f}s: verified={verified_total}/{len(tasks)} '
            f'(+{downloaded} dl, +{reused} reused, {failed} fail) | '
            f'total={verified_bytes / 1024**3:.2f} GiB, free={cur_free:.2f} GiB',
            flush=True,
        )

        if dl.disk_low.is_set():
            print(f'STOPPED BY DISK GUARD: free space reached {cur_free:.2f} GiB (< {args.min_free_gib:.2f} GiB).', file=sys.stderr)
            return 2

        if args.limit is None and verified_total == len(tasks) and failed == 0 and missing_gpa == 0:
            manifest = {
                'complete': True,
                'date': date.today().isoformat(),
                'dataset_fingerprint': fingerprint,
                'scope': args.scope,
                'remote_images_total': int(verified_total),
                'by_family': by_family,
                'gpa_local_images_verified': len(gpa_uris),
                'total_bytes': int(verified_bytes),
                'sha256_verified_against_bindings': int(matched_bindings),
            }
            manifest_path = out_root / 'manifest.json'
            tmp_m = out_root / 'manifest.json.writing'
            tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            os.replace(tmp_m, manifest_path)
            print('COMPLETE MANIFEST WRITTEN:', manifest_path, flush=True)
            return 0
        return 0 if (args.limit is not None and failed == 0) else 4
    finally:
        state_db.close()


if __name__ == '__main__':
    raise SystemExit(main())
