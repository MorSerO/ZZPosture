"""HTTP classification, deferred repair and retained labels under source outages."""
import contextlib,hashlib,http.server,io,json,sys,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train import teachers
from pose69train.common import save
from pose69train.data import Index
from pose69train.teacher_io import ImageHTTP,ImageStatusError,SourceUnavailable,prepared_events

class NoDelay(threading.Event):
    def __init__(self):super().__init__();self.delays=[]
    def wait(self,delay=None):self.delays.append(delay);return self.is_set()

class NetworkTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/teacher_network_tests';base.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
    def tearDown(self):
        assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/teacher_network_tests').resolve());self.tmp.cleanup()
    def http(self):
        stop=NoDelay();metrics={}
        def add(**kw):
            for k,v in kw.items():metrics[k]=metrics.get(k,0)+v
        client=ImageHTTP(stop,add);self.addCleanup(client.close);return client,stop,metrics
    def test_http_404_not_retried_and_diagnostics_redact_url(self):
        client,stop,metrics=self.http();url='https://example.invalid/item.jpg?token=private'
        with patch.object(client,'_fetch',side_effect=ImageStatusError(404)) as fetch:
            with self.assertRaises(SourceUnavailable) as captured:client.fetch(url,1000)
        error=captured.exception;self.assertEqual(fetch.call_count,1);self.assertFalse(error.retryable)
        self.assertEqual(error.status,404);self.assertEqual(error.attempts,1);self.assertEqual(stop.delays,[])
        self.assertNotIn('private',str(error));self.assertNotIn(url,json.dumps(error.details()))
    def test_503_retries_then_recovers_and_429_obeys_bounded_delay(self):
        client,stop,metrics=self.http()
        with patch.object(client,'_fetch',side_effect=[ImageStatusError(503),ImageStatusError(429,'9999'),b'image']):
            self.assertEqual(client.fetch('https://example.invalid/recover',100),b'image')
        self.assertEqual(stop.delays,[1,60]);self.assertEqual(metrics['http_retries'],2)
    def test_timeout_after_five_attempts_and_hard_errors_not_hidden(self):
        client,stop,_=self.http()
        with patch.object(client,'_fetch',side_effect=TimeoutError('private source')):
            with self.assertRaises(SourceUnavailable) as captured:client.fetch('https://example.invalid/slow',100)
        self.assertEqual(captured.exception.kind,'TimeoutError');self.assertEqual(captured.exception.attempts,5)
        with patch.object(client,'_fetch',side_effect=ValueError('Image exceeds configured byte limit')):
            with self.assertRaises(ValueError):client.fetch('https://example.invalid/large',100)
    def test_actual_http_503_and_404_status_are_retained(self):
        attempts={};raw=io.BytesIO();Image.new('RGB',(8,8),'red').save(raw,format='PNG');data=raw.getvalue()
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def do_GET(self):
                attempts[self.path]=attempts.get(self.path,0)+1
                code=404 if self.path=='/missing' else 503 if attempts[self.path]==1 else 200
                body=data if code==200 else b'not an image';self.send_response(code);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            def log_message(self,*args):pass
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();client,_,_=self.http();client.proxies={}
        try:
            base='http://127.0.0.1:'+str(server.server_port)
            self.assertEqual(client.fetch(base+'/recover',10000),data)
            with self.assertRaises(SourceUnavailable) as captured:client.fetch(base+'/missing',10000)
            self.assertEqual(captured.exception.status,404);self.assertEqual(attempts,{'/recover':2,'/missing':1})
        finally:client.close();server.shutdown();server.server_close();thread.join()
    def fixture(self,n=12):
        config=json.loads((ROOT/'config.json').read_text());config.update(workspace=str(self.path/'work'),minimum_free_gib=0,workspace_limit_gib=1)
        Path(config['workspace']).mkdir();manifest=self.path/'rows.jsonl'
        rows=[{'sample_id':str(i),'image_key':str(i),'group_id':str(i),'role':'train','source_family':'synthetic',
               'image_uri':'https://example.invalid/'+str(i)+'.jpg','bbox':[0,0,16,16],
               'keypoints':[[0,0]]*69,'reference_mask':[False]*69,'reference_type':'none'} for i in range(n)]
        manifest.write_text('\n'.join(json.dumps(row) for row in rows)+'\n');idx=Index(config);idx.build([manifest]);fingerprint=idx.fingerprint;idx.close()
        save(self.path/'work/teacher_locations.json',{'dwpose-l-384':{'root':str(self.path)}});return config,rows,fingerprint
    def execute(self,config,store_get,run_name):
        class Model:
            def predict(self,*args):return np.arange(266,dtype=np.float32).reshape(133,2),np.ones(133,np.float32)
        run=self.path/run_name;run.mkdir()
        with patch.object(teachers,'verify_files'),patch.object(teachers,'OnnxTeacher',lambda *args:Model()),patch.object(teachers.ImageStore,'get',store_get):
            teachers.label({'config':config,'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run)
        return run
    def test_permanent_failure_keeps_all_other_labels_and_only_repairs_missing_on_resume(self):
        config,rows,fingerprint=self.fixture();bad=rows[4]['image_uri'];seen=[]
        def first(store,uri,*args):
            seen.append(uri)
            if uri==bad:raise SourceUnavailable(uri,404,'http',1)
            return Image.new('RGB',(16,16))
        with self.assertRaisesRegex(RuntimeError,'1 source records unresolved'):self.execute(config,first,'run1')
        idx=Index(config)
        try:
            before=[tuple(row) for row in idx.db.execute('SELECT * FROM pseudo ORDER BY id')]
            self.assertEqual(len(before),11);self.assertEqual(idx.count_all(),12);self.assertEqual(idx.fingerprint,fingerprint)
            self.assertEqual(idx.db.execute('SELECT completed FROM teacher_runs').fetchone()[0],0)
            self.assertEqual(idx.db.execute('SELECT COUNT(*) FROM teacher_source_failures').fetchone()[0],1)
        finally:idx.close()
        self.assertEqual(len(seen),14);self.assertEqual(json.loads((self.path/'run1/summary.json').read_text())['state'],'incomplete_source_images')
        pending=[json.loads(line) for line in (self.path/'run1/pending_sources.jsonl').read_text().splitlines()]
        self.assertEqual(pending[0]['http_status'],404);self.assertEqual(pending[0]['sample_id'],'4')
        seen.clear()
        def repaired(store,uri,*args):seen.append(uri);return Image.new('RGB',(16,16))
        self.execute(config,repaired,'run2');idx=Index(config)
        try:
            after=[tuple(row) for row in idx.db.execute('SELECT * FROM pseudo WHERE id<>? ORDER BY id',('4',))]
            self.assertEqual(before,after);self.assertEqual(seen,[bad]);self.assertEqual(idx.count_all(),12);self.assertEqual(idx.fingerprint,fingerprint)
            self.assertEqual(idx.db.execute('SELECT completed FROM teacher_runs').fetchone()[0],1)
            self.assertEqual(idx.db.execute('SELECT COUNT(*) FROM teacher_source_failures').fetchone()[0],0)
        finally:idx.close()
    def test_failed_image_is_repaired_by_automatic_final_sweep(self):
        config,rows,_=self.fixture();bad=rows[3]['image_uri'];attempts={}
        def get(store,uri,*args):
            attempts[uri]=attempts.get(uri,0)+1
            if uri==bad and attempts[uri]==1:raise SourceUnavailable(uri,503,'http',5)
            return Image.new('RGB',(16,16))
        run=self.execute(config,get,'run');summary=json.loads((run/'summary.json').read_text())
        self.assertEqual(summary['state'],'complete');self.assertEqual(summary['processed'],12);self.assertEqual(attempts[bad],2)
        self.assertEqual((run/'pending_sources.jsonl').read_text(),'')
    def test_broad_outage_stops_after_twenty_distinct_sources_without_marking_complete(self):
        config,rows,_=self.fixture(100)
        def get(store,uri,*args):raise SourceUnavailable(uri,None,'TimeoutError',5)
        with self.assertRaisesRegex(RuntimeError,'20 source records unresolved'):self.execute(config,get,'run')
        summary=json.loads((self.path/'run/summary.json').read_text());self.assertTrue(summary['source_circuit_open']);self.assertEqual(summary['processed'],0)
        self.assertEqual(summary['total'],100);self.assertEqual(summary['pending_source_images'],20)

if __name__=='__main__':unittest.main()
