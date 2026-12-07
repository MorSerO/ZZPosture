"""Total deadline for validation image requests, including DNS and body reads."""
from __future__ import annotations

from contextlib import suppress
import http.client
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
from time import monotonic
import urllib.error
from urllib.parse import urlsplit
import urllib.request

if __name__ == '__main__':
    # The downloader uses only the worker's archived code and the standard library.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose69train.image_transport import ImageDigestMismatch, read_complete_response, verify_digest


def official_alternate(url):
    parts = urlsplit(url)
    if (parts.scheme == 'https' and parts.netloc == 'open-images-dataset.s3.amazonaws.com'
            and not parts.query and not parts.fragment and re.fullmatch(r'/train/[0-9a-f]{16}\.jpg', parts.path)):
        return 'https://s3.amazonaws.com/open-images-dataset' + parts.path
    return url


def download_child():
    url, limit, timeout = json.load(sys.stdin)
    request = urllib.request.Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'pose69-stream'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = read_complete_response(response, limit)
        sys.stdout.buffer.write(raw)
        return 0
    except urllib.error.HTTPError as error:
        print(json.dumps({'kind': 'http', 'status': error.code}), file=sys.stderr)
        error.close()
    except (ValueError, OSError, http.client.HTTPException) as error:
        print(json.dumps({'kind': type(error).__name__, 'status': None}), file=sys.stderr)
    return 1


class ValidationHTTP:
    def __init__(self, add, deadline_seconds=120):
        self.add = add
        self.deadline_seconds = float(deadline_seconds)
        if not 0.5 <= self.deadline_seconds <= 120:
            raise ValueError('validation_image_timeout_seconds must be between 0.5 and 120')
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.children = set()

    def request(self, url, limit, timeout):
        argv = [sys.executable, '-B', str(Path(__file__).resolve())]
        data = json.dumps([url, limit, min(timeout, 15)]).encode('utf-8')
        with self.lock:
            if self.stop.is_set():
                raise InterruptedError('Validation input stopped')
            child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.children.add(child)
        try:
            try:
                raw, error = child.communicate(data, timeout=timeout)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    child.kill()
                child.communicate()
                return None, 'attempt_deadline', None
            if self.stop.is_set():
                raise InterruptedError('Validation input stopped')
            if child.returncode == 0:
                return raw, None, None
            try:
                reason = json.loads(error)
                return None, reason['kind'], reason['status']
            except (ValueError, TypeError, KeyError):
                return None, 'download_worker_failed', None
        finally:
            with self.lock:
                self.children.discard(child)

    def fetch(self, url, limit, expected_sha=None):
        from .teacher_io import SourceUnavailable

        deadline = monotonic() + self.deadline_seconds
        attempts = 0
        alternate = official_alternate(url)
        for attempt in range(1, 4):
            left = deadline - monotonic()
            if left <= 0:
                break
            attempts = attempt
            self.add(validation_http_requests=1)
            endpoint = alternate if attempt == 2 else url
            raw, kind, status = self.request(endpoint, limit, left)
            extra = None
            if raw is not None:
                try:
                    verified = verify_digest(url, raw, expected_sha)
                except ImageDigestMismatch as error:
                    kind, extra = 'image_digest_mismatch', error.details()
                else:
                    self.add(source_bytes=len(verified))
                    return verified
            failure = SourceUnavailable(url, status, kind, attempt, extra)
            if (not failure.retryable and not (attempt == 1 and alternate != url and status in (403, 404))) or kind == 'ValueError':
                raise failure
            if attempt == 3:
                raise failure
            self.add(validation_http_retries=1)
            if self.stop.wait(min(.5 * attempt, max(0, deadline - monotonic()))):
                raise InterruptedError('Validation input stopped')
        raise SourceUnavailable(url, None, 'total_validation_deadline', attempts,
                                {'deadline_seconds': self.deadline_seconds})

    def close(self):
        with self.lock:
            self.stop.set()
            for child in self.children:
                with suppress(OSError):
                    child.kill()


if __name__ == '__main__':
    raise SystemExit(download_child())
