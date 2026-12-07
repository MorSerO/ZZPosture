"""Pixel identity, bounded reservations, connection reuse and ordered prefetch."""
import contextlib,functools,hashlib,http.server,io,json,sqlite3,sys,tempfile,threading,time,unittest
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.teacher_io import TeacherBudget,TeacherImageStore,SourceUnavailable,prepared_events
from pose69train.storage import scrub_image

class TeacherIOTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/teacher_io_tests';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
        self.config=json.loads((ROOT/'config.json').read_text());self.config.update(workspace=str(self.path/'work'),workspace_limit_gib=1,minimum_free_gib=0,image_cache_gib=.25,max_image_mebibytes=.25)
        (self.path/'work').mkdir();self.budgets=[];self.stores=[]
    def make(self):
        budget=TeacherBudget(self.config);store=TeacherImageStore(budget);self.budgets.append(budget);self.stores.append(store);return budget,store
    def tearDown(self):
        for store in self.stores:store.close()
        for budget in self.budgets:budget.close()
        assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/teacher_io_tests').resolve());self.tmp.cleanup()
    @contextlib.contextmanager
    def server(self):
        accepted=[];requests=[]
        class Server(http.server.ThreadingHTTPServer):
            daemon_threads=True
            def get_request(self):
                result=super().get_request();accepted.append(1);return result
        class Handler(http.server.SimpleHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def do_GET(self):requests.append(self.path);super().do_GET()
            def log_message(self,*args):pass
        server=Server(('127.0.0.1',0),functools.partial(Handler,directory=str(self.path)));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:yield 'http://127.0.0.1:'+str(server.server_port),accepted,requests
        finally:
            for store in self.stores:store.close()
            server.shutdown();server.server_close();thread.join()
    def test_identical_rgb_pixels_and_metadata_removal_across_formats(self):
        samples=[]
        for mode,fmt,extra in [('RGB','JPEG',{}),('RGB','JPEG',{'progressive':True}),('CMYK','JPEG',{}),('L','JPEG',{}),('RGBA','PNG',{})]:
            im=Image.new(mode,(48,32));raw=io.BytesIO();exif=Image.Exif();exif[270]='optional test metadata';im.save(raw,format=fmt,exif=exif,**extra)
            data=raw.getvalue();path=self.path/(str(len(samples))+'.img');path.write_bytes(data)
            with Image.open(io.BytesIO(scrub_image(data))) as reference:expected=np.asarray(reference.convert('RGB')).copy()
            samples.append((path.name,expected))
        _,store=self.make()
        with self.server() as (base,_,_):
            for name,expected in samples:
                actual=store.get(base+'/'+name);np.testing.assert_array_equal(np.asarray(actual),expected);self.assertFalse(actual.info);self.assertFalse(actual.getexif())
    def test_http_connection_reused_and_ram_avoids_second_decode(self):
        for i in range(5):Image.new('RGB',(24,24),(i*20,50,100)).save(self.path/(str(i)+'.jpg'))
        _,store=self.make()
        with self.server() as (base,accepted,requests):
            for i in range(5):store.get(base+'/'+str(i)+'.jpg')
            store.get(base+'/0.jpg');self.assertEqual(len(requests),5);self.assertLessEqual(len(accepted),2)
            self.assertEqual(store.snapshot()['ram_hits'],1)
    def test_write_credits_remove_per_image_worktree_scans_and_release(self):
        self.config.update(image_cache_gib=.05,max_image_mebibytes=.002,teacher_ram_cache_mib=0)
        for i in range(40):Image.new('RGB',(16,16),(i,40,80)).save(self.path/(str(i)+'.jpg'))
        budget,store=self.make()
        with self.server() as (base,_,_):
            for i in range(40):store.get(base+'/'+str(i)+'.jpg')
        self.assertLessEqual(budget.metrics['space_scans'],3)
        self.assertLessEqual(budget.usage()['managed_bytes'],budget.limit)
        with contextlib.closing(sqlite3.connect(budget.db_path)) as db:
            category=db.execute("SELECT SUM(size) FROM cache WHERE kind='image'").fetchone()[0]
        self.assertLessEqual(category,int(self.config['image_cache_gib']*1024**3));budget.close()
        with contextlib.closing(sqlite3.connect(budget.db_path)) as db:self.assertEqual(db.execute("SELECT COUNT(*) FROM cache WHERE key LIKE 'reservation:teacher-%'").fetchone()[0],0)
    def test_image_lru_preserves_artifacts_and_changed_remote_hash_rejected(self):
        self.config.update(image_cache_gib=1200/1024**3,max_image_mebibytes=.001,teacher_ram_cache_mib=0)
        for i in range(5):Image.new('RGB',(16,16),'red').save(self.path/(str(i)+'.jpg'))
        keep=self.path/'work/last.pt';keep.write_bytes(b'protected');budget,store=self.make()
        with self.server() as (base,_,_):
            for i in range(5):store.get(base+'/'+str(i)+'.jpg')
            Image.new('RGB',(16,16),'blue').save(self.path/'0.jpg')
            with self.assertRaises(SourceUnavailable) as error:store.get(base+'/0.jpg')
            self.assertEqual(error.exception.kind,'image_digest_mismatch')
        self.assertEqual(keep.read_bytes(),b'protected')
    def test_existing_png_cache_is_reused_without_a_download(self):
        budget,store=self.make();uri='https://example.invalid/already-cached.jpg';key=hashlib.sha256(uri.encode()).hexdigest();path=budget.cache/'images'/key[:2]/(key+'.png');path.parent.mkdir(parents=True)
        image=Image.new('RGB',(20,20),'blue');raw=io.BytesIO();image.save(raw,format='PNG');prepared=raw.getvalue()
        budget.reserve_cache(key,path,'image',len(prepared));path.write_bytes(prepared);budget.touch(key,'original-digest');budget.origin(key,'original-digest')
        result=store.get(uri,'original-digest');np.testing.assert_array_equal(np.asarray(result),np.asarray(image));self.assertEqual(store.snapshot().get('downloads',0),0)
    def test_threaded_prefetch_preserves_order_and_is_bounded(self):
        class Store:
            def __init__(self):self.active=0;self.maximum=0;self.lock=threading.Lock()
            def get(self,uri,*args):
                with self.lock:self.active+=1;self.maximum=max(self.maximum,self.active)
                time.sleep(.005*(1+int(uri)%3))
                with self.lock:self.active-=1
                return uri
            def cancel(self):pass
        store=Store();events=(({'sample_id':str(i),'image_uri':str(i)},'image') for i in range(25))
        results=list(prepared_events(events,store,4,8));self.assertEqual([r[2] for r in results],[str(i) for i in range(25)])
        self.assertGreater(store.maximum,1);self.assertLessEqual(store.maximum,4)
    def test_concurrent_reservations_remain_within_limits(self):
        self.config.update(image_cache_gib=.01,max_image_mebibytes=.003,teacher_ram_cache_mib=0)
        for i in range(20):Image.new('RGB',(16,16),(i,20,30)).save(self.path/(str(i)+'.jpg'))
        budget,store=self.make()
        with self.server() as (base,_,_):
            events=(({'sample_id':str(i),'image_uri':base+'/'+str(i)+'.jpg'},'image') for i in range(20))
            self.assertEqual(len(list(prepared_events(events,store,4,8))),20)
        self.assertLessEqual(budget.usage()['managed_bytes'],budget.limit)
    def test_oversized_write_reservation_refused(self):
        budget,_=self.make();path=budget.cache/'image-too-large';keep=self.path/'work/keep.safetensors';keep.write_bytes(b'keep')
        with self.assertRaises(RuntimeError):budget.reserve_cache('oversize',path,'image',2*1024**3)
        self.assertEqual(keep.read_bytes(),b'keep')
    def test_full_cache_batch_eviction_scans_worktree_only_once(self):
        self.config['image_cache_gib']=2*1024**2/1024**3;budget,_=self.make()
        for i in range(80):
            path=budget.cache/(str(i)+'.bin');budget.reserve_cache(str(i),path,'image',32768);path.write_bytes(b'x'*32768);budget.touch(str(i))
        before=budget.metrics['space_scans'];evicted=budget.metrics['cache_evictions']
        budget.ensure(256*1024,'image')
        self.assertEqual(budget.metrics['space_scans']-before,1);self.assertGreater(budget.metrics['cache_evictions'],evicted)
if __name__=='__main__':unittest.main()
