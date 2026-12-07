"""Bounded, pixel-preserving input cache shared by all student stages."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import threading
from time import perf_counter

from .image_cache import cache_png, decode_rgb, image_uri_key, load_image_bindings
from .common import read
from .local_images import local_image_path, resolve_local_images
from .storage import key_lock
from .teacher_io import CacheSpaceError, ImageHTTP, TeacherBudget
from .validation_http import ValidationHTTP

JPEG_SEGMENTS = frozenset({0xC0, 0xC1, 0xC2, 0xC4, 0xDA, 0xDB, 0xDD})
# Restart markers and escaped FF bytes are part of the entropy-coded scan.
END_SCAN = re.compile(rb'\xff+[^\x00\xff\xd0-\xd7]')


def jpeg_without_metadata(raw):
    """Keep the JPEG coding segments and scans. Reject unfamiliar layouts."""
    if raw[:2] != b'\xff\xd8':
        return None
    cursor = 2
    parts = [raw[:2]]
    scans = 0
    while cursor + 1 < len(raw):
        start = cursor
        if raw[cursor] != 0xff:
            return None
        while cursor < len(raw) and raw[cursor] == 0xff:
            cursor += 1
        if cursor == len(raw):
            return None
        marker = raw[cursor]
        cursor += 1
        if marker == 0xd9:
            return b''.join(parts + [b'\xff\xd9']) if scans else None
        if marker not in JPEG_SEGMENTS and not (0xe0 <= marker <= 0xef or marker == 0xfe):
            return None
        length = int.from_bytes(raw[cursor:cursor + 2], 'big')
        if length < 2 or cursor + length > len(raw):
            return None
        cursor += length
        if marker in JPEG_SEGMENTS:
            parts.append(raw[start:cursor])
        if marker == 0xda:
            end = END_SCAN.search(raw, cursor)
            if end is None:
                return None
            parts.append(raw[cursor:end.start()])
            cursor = end.start()
            scans += 1
    return None


def encoded_pixels(raw, image, limit):
    compact = jpeg_without_metadata(raw)
    if compact is not None:
        try:
            decoded = decode_rgb(compact)
            if decoded.size == image.size and decoded.tobytes() == image.tobytes():
                return compact, 'compact_jpeg'
        except (ValueError, OSError):
            pass
    return cache_png(image, limit, compress_level=1), 'lossless_png'


class StudentImageStore:
    def __init__(self, config, log):
        self.budget = TeacherBudget(config, owner='student')
        self.bindings = load_image_bindings(self.budget.root)
        self.workers = max(1, min(16, int(config.get('student_input_workers', 12))))
        self.ram_limit = max(0, min(1024, int(config.get('student_image_ram_mib', 256)))) * 1024**2
        self.limit = int(config.get('max_image_mebibytes', 32) * 1024**2)
        self.ram = OrderedDict()
        self.ram_bytes = 0
        self.ram_lock = threading.Lock()
        self.stats = {}
        self.stats_lock = threading.Lock()
        self.readers = []
        self.reader_lock = threading.Lock()
        self.thread_data = threading.local()
        self.http = ImageHTTP(threading.Event(), self.add)
        self.validation_http = ValidationHTTP(self.add, config.get('validation_image_timeout_seconds', 120))
        self.seed_root = self.budget.root / 'verified_validation'
        manifest = self.seed_root / 'manifest.json'
        self.validation_seeds = read(manifest) if manifest.is_file() else {}
        self.local_images_root, self.local_only = resolve_local_images(config)
        self.origins_lock = threading.Lock()
        with self.budget.lock:
            self.verified_origins = {row[0]: row[1] for row in self.budget._all('SELECT key, raw_sha FROM origins')}
        self.pool = ThreadPoolExecutor(max_workers=self.workers)
        self.log = log
        if self.local_images_root is not None:
            self.log('Local disk image reader enabled', local_only=self.local_only,
                     path=str(self.local_images_root))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        try:
            self.validation_http.close()
            self.http.close()
        finally:
            try:
                self.pool.shutdown(wait=True, cancel_futures=True)
            finally:
                try:
                    for reader in self.readers:
                        reader.close()
                finally:
                    self.budget.close()

    def label_reader(self, path):
        """Reuse a read-only teacher-label connection in each loader thread."""
        if not hasattr(self.thread_data, 'label_readers'):
            self.thread_data.label_readers = {}
        readers = self.thread_data.label_readers
        if path not in readers:
            reader = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=120,
                                     isolation_level=None, check_same_thread=False)
            with self.reader_lock:
                self.readers.append(reader)
            self.add(label_connections=1)
            readers[path] = reader
        return readers[path]

    def add(self, **values):
        with self.stats_lock:
            for key, value in values.items():
                self.stats[key] = self.stats.get(key, 0) + value

    def snapshot(self):
        with self.stats_lock:
            values = dict(self.stats)
        return {**values, **self.budget.snapshot()}

    def remember(self, key, image):
        size = image.width * image.height * 3
        if size > self.ram_limit:
            return
        with self.ram_lock:
            prior = self.ram.pop(key, None)
            if prior:
                self.ram_bytes -= prior[1]
            while self.ram and self.ram_bytes + size > self.ram_limit:
                _, (_, removed) = self.ram.popitem(last=False)
                self.ram_bytes -= removed
            self.ram[key] = (image.copy(), size)
            self.ram_bytes += size

    def verify_origin(self, key, actual, expected=None):
        if expected and actual != expected:
            raise ValueError('Source image digest mismatch; uri_sha256=' + key +
                             '; expected_sha256=' + str(expected) + '; received_or_saved_sha256=' + str(actual))
        with self.origins_lock:
            saved = self.verified_origins.get(key)
        if saved is not None:
            if saved != actual:
                raise ValueError('Source image changed since first use; uri_sha256=' + key +
                                 '; saved_sha256=' + saved + '; received_sha256=' + actual)
            return saved
        self.budget.origin(key, actual, expected)
        with self.origins_lock:
            self.verified_origins[key] = actual
        return actual

    def get(self, uri, expected_sha=None, *, validation=False, retain_for_epoch=False):
        key = image_uri_key(uri)
        bound = self.bindings.get(key)
        if bound and expected_sha and bound != expected_sha:
            raise ValueError('Image identity conflicts with imported teacher labels')
        expected_sha = expected_sha or bound
        if not uri.startswith(('http://', 'https://')):
            raw = Path(uri).read_bytes()
            self.verify_origin(key, hashlib.sha256(raw).hexdigest(), expected_sha)
            self.add(local_reads=1)
            return decode_rgb(raw)
        ram_key = (key, expected_sha)
        with key_lock(key):
            with self.ram_lock:
                cached = self.ram.get(ram_key)
                if cached is not None:
                    self.ram.move_to_end(ram_key)
                    self.add(ram_hits=1)
                    return cached[0].copy()
            if self.local_images_root is not None:
                mirror = local_image_path(self.local_images_root, uri, key)
                if mirror.is_file():
                    raw = mirror.read_bytes()
                    self.verify_origin(key, hashlib.sha256(raw).hexdigest(), expected_sha)
                    image = decode_rgb(raw)
                    self.add(local_disk_hits=1, local_disk_bytes=len(raw))
                    self.remember(ram_key, image)
                    return image
                if self.local_only:
                    raise FileNotFoundError(
                        'Required image missing from local disk mirror: ' + mirror.name + '; uri_sha256=' + key
                    )
            seed = self.validation_seeds.get(key) if validation else None
            if seed is not None:
                raw = (self.seed_root / (key + '.asset')).read_bytes()
                if hashlib.sha256(raw).hexdigest() != seed['cache_sha256']:
                    raise ValueError('Verified validation image cache digest differs: ' + key)
                self.verify_origin(key, seed['source_sha256'], expected_sha)
                image = decode_rgb(raw)
                self.add(verified_validation_hits=1)
            else:
                image = self.remote(uri, key, expected_sha, validation=validation, retain_for_epoch=retain_for_epoch)
            self.remember(ram_key, image)
            return image

    def remote(self, uri, key, expected, *, validation=False, retain_for_epoch=False):
        kind = 'validation_image' if retain_for_epoch else 'image'
        state_key = 'student:' + key
        path = self.budget.cache / 'student_images' / key[:2] / (key + '.image')
        legacy = self.budget.cache / 'images' / key[:2] / (key + '.png')
        budget = self.budget
        with budget.pin(state_key):
            if path.is_file():
                origin = budget.origin(key, expected=expected)
                with budget.lock:
                    row = budget._one('SELECT raw_sha, state, kind FROM cache WHERE key=?', (state_key,))
                raw = path.read_bytes()
                if origin and row and row['state'] == 'ready' and hashlib.sha256(raw).hexdigest() == row['raw_sha']:
                    if retain_for_epoch and row['kind'] != kind:
                        try:
                            budget.reserve_cache(state_key, path, kind, len(raw))
                            self.add(validation_cache_promotions=1)
                        except CacheSpaceError:
                            pass
                    budget.touch(state_key, row['raw_sha'])
                    self.add(compact_cache_hits=1)
                    return decode_rgb(raw)
                path.unlink()
                self.add(cache_rebuilds=1)
            with budget.pin(key):
                if legacy.is_file():
                    budget.origin(key, expected=expected)
                    budget.touch(key)
                    self.add(legacy_cache_hits=1)
                    return decode_rgb(legacy.read_bytes())
            saved = budget.origin(key)
            if expected and saved not in (None, expected):
                budget.origin(key, expected=expected)
            start = perf_counter()
            transport = self.validation_http if validation else self.http
            raw = transport.fetch(uri, self.limit, expected or saved)
            self.add(downloads=1, download_s=perf_counter() - start)
            image = decode_rgb(raw)
            budget.origin(key, hashlib.sha256(raw).hexdigest(), expected)
            encoded, format_name = encoded_pixels(raw, image, self.limit)
            if encoded is None:
                self.add(cache_bypasses=1)
                return image
            try:
                budget.reserve_cache(state_key, path, kind, len(encoded))
            except CacheSpaceError:
                self.add(cache_bypasses=1)
                return image
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + '.partial')
            try:
                temporary.write_bytes(encoded)
                os.replace(temporary, path)
                budget.touch(state_key, hashlib.sha256(encoded).hexdigest())
            finally:
                if temporary.exists():
                    temporary.unlink()
            self.add(cache_bytes_written=len(encoded), **{format_name + '_writes': 1})
            return image
