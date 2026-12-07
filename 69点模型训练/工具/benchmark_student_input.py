"""Benchmark student reads with the same images, order and local HTTP server."""
from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import http.server
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
from time import perf_counter, sleep
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / '训练程序/code'))
from pose69train.storage import Budget, ImageStore
from pose69train.student_io import StudentImageStore


def main():
    fixture = BASE / '.cache/teacher_input_benchmark_002'
    images = sorted((fixture / 'images').glob('*.jpg'))
    assert len(images) >= 24
    images = images[:24]
    dummy = Budget.__new__(Budget)
    dummy.root = fixture / 'old/work'
    dummy.cache = dummy.root / 'cache'
    assert sum(p.is_file() for p in (dummy.root / 'datasets/fixed').iterdir()) == 30_000
    original_scan = Budget.noncache_bytes
    original_bytes = sum(path.stat().st_size for path in images)
    connections = {}
    current = ['old']

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True

        def get_request(self):
            connection, address = super().get_request()
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connections[current[0]] = connections.get(current[0], 0) + 1
            return connection, address

    class Handler(http.server.SimpleHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_GET(self):
            sleep(.035)
            return super().do_GET()

        def log_message(self, *args):
            pass

    server = Server(('127.0.0.1', 0), functools.partial(Handler, directory=str(fixture / 'images')))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    url = 'http://127.0.0.1:' + str(server.server_port) + '/'
    requests = [(url + p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in images for _ in range(2)]

    def scan(budget):
        return original_scan(budget) + original_scan(dummy)

    class MeasuredBudget(Budget):
        def noncache_bytes(self):
            self.scans = getattr(self, 'scans', 0) + 1
            return super().noncache_bytes()

    def consume(pool, store, results):
        encoded = hashlib.sha256()
        start = perf_counter()
        for image in pool.map(lambda args: store.get(*args), results):
            encoded.update(image.tobytes())
        return encoded.hexdigest(), perf_counter()-start

    results = {}
    digests = {}
    parent = BASE / '.cache'
    try:
        with tempfile.TemporaryDirectory(dir=parent, prefix='student_read_benchmark_') as name, patch.object(Budget,'noncache_bytes',scan):
            folder = Path(name).resolve()
            assert folder.is_relative_to(parent.resolve())
            config = {'workspace_limit_gib':1,'minimum_free_gib':0,'image_cache_gib':.24,'student_image_ram_mib':128}
            old_work = folder / 'old'
            old_work.mkdir()
            old_budget = MeasuredBudget({**config, 'workspace':str(old_work)})
            with ThreadPoolExecutor(max_workers=4) as pool:
                digests['old'], duration = consume(pool, ImageStore(old_budget), requests)
            results['old'] = {'seconds':duration,'space_scans':old_budget.scans,
                              'cache_bytes':sum(p.stat().st_size for p in (old_work/'cache/images').rglob('*.png')),
                              'http_connections':connections['old'],'workers':4}
            for stage, workers in [('new_same_workers',4),('new',12),('new_warm',12)]:
                work = folder / ('new' if stage == 'new_warm' else stage)
                work.mkdir(exist_ok=True)
                current[0] = stage
                with StudentImageStore({**config,'workspace':str(work),'student_input_workers':workers}, lambda *args, **kw:None) as store:
                    digests[stage], time = consume(store.pool, store, requests)
                    results[stage] = {'seconds':time,**store.snapshot(),'http_connections':connections.get(stage,0),'workers':workers,
                                      'cache_bytes':sum(p.stat().st_size for p in (work/'cache/student_images').rglob('*.image'))}
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()
    assert len(set(digests.values())) == 1
    assert results['new']['space_scans'] < results['old']['space_scans']
    assert not results['new_warm'].get('downloads',0)
    assert results['new']['cache_bytes'] <= original_bytes
    report = {'date':'2026-11-18','samples':len(requests),'unique_images':len(images),
              'workspace_metadata_entries':30_000,'pixels_identical_and_in_same_order':True,
              'baseline_over_new_local_ratio':results['old']['seconds']/results['new']['seconds'],
              'measurements':results,'scope':'local HTTP and cached input only','actual_cloud_gpu_measured':False}
    record = BASE/'验收记录/student_speed_2026-11-18_001'
    (record/'input_benchmark.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
