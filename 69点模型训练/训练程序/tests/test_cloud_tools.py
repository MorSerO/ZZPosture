"""Synthetic transfer/extraction checks, without downloading a model."""
import functools,hashlib,http.server,importlib.util,io,json,sys,tarfile,tempfile,threading,unittest,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
spec=importlib.util.spec_from_file_location('cloud_downloader',ROOT/'cloud/download_teacher.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class CloudToolsTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/cloud_tests';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
    def tearDown(self):
        assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/cloud_tests').resolve());self.tmp.cleanup()
    def item(self,name,raw):return {'path':name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    def test_zip_extracts_only_locked_members(self):
        raw=b'synthetic test bytes';archive=self.path/'fixture.zip';destination=self.path/'out'
        with zipfile.ZipFile(archive,'w') as z:z.writestr('nested/model.bin',raw);z.writestr('unused.txt',b'not extracted')
        module.extract_locked(archive,destination,{'kind':'zip','members':{'model.bin':'nested/model.bin'}},[self.item('model.bin',raw)])
        self.assertEqual((destination/'model.bin').read_bytes(),raw);self.assertFalse((destination/'unused.txt').exists())
    def test_tar_suffix_extract_and_traversal_rejection(self):
        raw=b'synthetic variables';archive=self.path/'fixture.tar.gz';destination=self.path/'out'
        with tarfile.open(archive,'w:gz') as z:
            info=tarfile.TarInfo('package/variables/data');info.size=len(raw);z.addfile(info,io.BytesIO(raw))
        module.extract_locked(archive,destination,{'kind':'tar'},[self.item('variables/data',raw)])
        self.assertEqual((destination/'variables/data').read_bytes(),raw)
        bad=self.path/'bad.tar.gz'
        with tarfile.open(bad,'w:gz') as z:
            info=tarfile.TarInfo('../outside');info.size=1;z.addfile(info,io.BytesIO(b'x'))
        with self.assertRaisesRegex(ValueError,'Unsafe'):module.extract_locked(bad,self.path/'badout',{'kind':'tar'},[self.item('model.bin',b'x')])
        self.assertFalse((self.path/'outside').exists())
    def test_wrong_extracted_digest_never_replaces_existing_file(self):
        destination=self.path/'keep';destination.write_bytes(b'known good')
        with self.assertRaisesRegex(ValueError,'differs'):module.extract_one(io.BytesIO(b'bad'),destination,self.item('keep',b'bad'))
        self.assertEqual(destination.read_bytes(),b'known good')
    def test_http_partial_restart_and_hash_check(self):
        raw=b'local synthetic transfer';(self.path/'source.bin').write_bytes(raw)
        class Handler(http.server.SimpleHTTPRequestHandler):
            def log_message(self,*args):pass
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(self.path)))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        destination=self.path/'result.bin';destination.with_name('result.bin.partial').write_bytes(raw[:3])
        try:module.fetch(destination,'http://127.0.0.1:'+str(server.server_port)+'/source.bin',len(raw),hashlib.sha256(raw).hexdigest())
        finally:server.shutdown();server.server_close();thread.join()
        self.assertEqual(destination.read_bytes(),raw)
if __name__=='__main__':unittest.main()
