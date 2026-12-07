"""Transient content errors recover; persistent differences never replace trusted images."""
import contextlib,hashlib,http.client,http.server,io,json,sqlite3,sys,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.image_transport import ImageDigestMismatch,read_complete_response
from pose69train.teacher_io import ImageHTTP,SourceUnavailable,TeacherBudget,TeacherImageStore
from pose69train.storage import Budget,ImageStore

class NoDelay(threading.Event):
    def wait(self,delay=None):return self.is_set()

class DigestRetryTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/image_digest_tests';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
        self.config=json.loads((ROOT/'config.json').read_text());self.config.update(workspace=str(self.path/'work'),minimum_free_gib=0,workspace_limit_gib=1)
        (self.path/'work').mkdir();out=io.BytesIO();Image.new('RGB',(24,32),'red').save(out,format='JPEG');self.raw=out.getvalue();self.expected=hashlib.sha256(self.raw).hexdigest()
    def tearDown(self):
        __import__('gc').collect();assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/image_digest_tests').resolve());self.tmp.cleanup()
    def http(self):
        metrics={}
        def add(**values):
            for k,v in values.items():metrics[k]=metrics.get(k,0)+v
        client=ImageHTTP(NoDelay(),add);self.addCleanup(client.close);return client,metrics
    def test_short_response_with_content_length_is_not_accepted(self):
        class Response(io.BytesIO):
            def getheader(self,name):return '100'
        with self.assertRaises(http.client.IncompleteRead):read_complete_response(Response(b'partial'),1000)
    def test_transient_wrong_bytes_retry_before_returning(self):
        client,metrics=self.http()
        with patch.object(client,'_fetch',side_effect=[b'temporary incomplete body',self.raw]) as fetch:
            self.assertEqual(client.fetch('https://example.invalid/image.jpg',10000,self.expected),self.raw)
        self.assertEqual(fetch.call_count,2);self.assertEqual(metrics['image_digest_retries'],1)
    def test_persistent_hash_mismatch_has_safe_diagnostics_and_fails_after_three(self):
        client,metrics=self.http();url='https://example.invalid/image.jpg?secret=not-for-logs'
        with patch.object(client,'_fetch',return_value=b'wrong') as fetch:
            with self.assertRaises(SourceUnavailable) as caught:client.fetch(url,10000,self.expected)
        self.assertEqual(fetch.call_count,3);details=caught.exception.details();self.assertEqual(details['expected_raw_sha256'],self.expected)
        self.assertEqual(details['received_raw_sha256'],hashlib.sha256(b'wrong').hexdigest());self.assertEqual(details['received_bytes'],5)
        self.assertEqual(caught.exception.kind,'image_digest_mismatch');self.assertNotIn('not-for-logs',json.dumps(details));self.assertNotIn(url,str(caught.exception))
    def test_actual_http_truncated_body_is_retried_and_original_bytes_restored(self):
        requests=[];raw=self.raw
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def do_GET(self):
                requests.append(1);self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.send_header('Connection','close');self.end_headers()
                self.wfile.write(raw[:20] if len(requests)==1 else raw);self.wfile.flush();self.close_connection=True
            def log_message(self,*args):pass
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True;thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();client,metrics=self.http();client.proxies={}
        try:
            self.assertEqual(client.fetch('http://127.0.0.1:'+str(server.server_port)+'/image',10000,self.expected),self.raw)
            self.assertEqual(len(requests),2);self.assertEqual(metrics['http_retries'],1)
        finally:client.close();server.shutdown();server.server_close();thread.join()
    def test_teacher_does_not_change_origin_or_write_wrong_cache_on_persistent_mismatch(self):
        uri='https://example.invalid/locked.jpg';key=hashlib.sha256(uri.encode()).hexdigest();budget=TeacherBudget(self.config);store=TeacherImageStore(budget)
        try:
            budget.origin(key,self.expected)
            with patch.object(store.http,'_fetch',return_value=b'wrong'),patch.object(store.stop,'wait',return_value=False):
                with self.assertRaises(SourceUnavailable):store.get(uri,self.expected)
            self.assertEqual(budget.origin(key),self.expected);self.assertFalse(list(budget.cache.rglob('*.png')))
            self.assertEqual(budget._one('SELECT size FROM cache WHERE key=?',(key,))[0],0)
        finally:store.close();budget.close()
    def test_student_retries_transient_digest_and_keeps_exact_pixels(self):
        store=ImageStore(Budget(self.config));responses=[io.BytesIO(b'bad transfer'),io.BytesIO(self.raw)]
        with patch('pose69train.storage.urllib.request.urlopen',side_effect=responses),patch('pose69train.storage.time.sleep'):
            image=store.get('https://example.invalid/student.jpg',self.expected)
        with Image.open(io.BytesIO(self.raw)) as reference:self.assertEqual(image.tobytes(),reference.convert('RGB').tobytes())
    def test_student_rejects_persistent_different_content_without_rebinding(self):
        budget=Budget(self.config);store=ImageStore(budget);uri='https://example.invalid/persistent.jpg';key=hashlib.sha256(uri.encode()).hexdigest()
        with patch('pose69train.storage.urllib.request.urlopen',side_effect=lambda *a,**k:io.BytesIO(b'wrong')),patch('pose69train.storage.time.sleep'):
            with self.assertRaises(ImageDigestMismatch):store.get(uri,self.expected)
        with contextlib.closing(sqlite3.connect(budget.db_path)) as db:self.assertIsNone(db.execute('SELECT raw_sha FROM origins WHERE key=?',(key,)).fetchone())
        self.assertFalse(list(budget.cache.rglob('*.png')))

if __name__=='__main__':unittest.main()
