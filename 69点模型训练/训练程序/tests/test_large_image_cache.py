"""A JPEG that expands past the PNG limit remains a valid full-resolution input."""
import contextlib,hashlib,importlib.util,io,json,sqlite3,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image,UnidentifiedImageError
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read
from pose69train.data import Index,Loader,transform
from pose69train.image_cache import _BoundedPNG,_CacheLimitReached,cache_png,decode_rgb
from pose69train.storage import Budget,ImageStore
from pose69train.teacher_io import TeacherBudget,TeacherImageStore
from pose69train import teachers

class LargeCacheTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/large_cache_tests';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
        self.config=read(ROOT/'config.json');self.config.update(workspace=str(self.path/'work'),workspace_limit_gib=1,minimum_free_gib=0,
            image_cache_gib=.05,max_image_mebibytes=8192/1024**2)
        (self.path/'work').mkdir();im=Image.fromarray(np.random.default_rng(9).integers(0,256,(64,80,3),dtype=np.uint8))
        output=io.BytesIO();im.save(output,format='JPEG',quality=85);self.raw=output.getvalue();self.expected=decode_rgb(self.raw)
        self.assertLess(len(self.raw),8192);self.assertIsNone(cache_png(self.expected,8192));self.assertIsNone(cache_png(self.expected,8192,1))
    def tearDown(self):
        assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/large_cache_tests').resolve());self.tmp.cleanup()
    def assert_no_image_write(self,budget,uri):
        key=hashlib.sha256(uri.encode()).hexdigest()
        with contextlib.closing(sqlite3.connect(budget.db_path)) as db:
            self.assertEqual(db.execute('SELECT size FROM cache WHERE key=?',(key,)).fetchone()[0],0)
            self.assertEqual(db.execute('SELECT raw_sha FROM origins WHERE key=?',(key,)).fetchone()[0],hashlib.sha256(self.raw).hexdigest())
        self.assertFalse(list(budget.cache.rglob('*.png')));self.assertFalse(list(budget.cache.rglob('*.partial')))
        self.assertLessEqual(budget.usage()['managed_bytes'],budget.limit)
    def test_png_writer_never_allocates_beyond_limit_and_exact_boundary_is_allowed(self):
        stream=_BoundedPNG(8);stream.write(b'12345678')
        with self.assertRaises(_CacheLimitReached):stream.write(b'9')
        self.assertEqual(stream.getvalue(),b'12345678');stream.close()
        raw=cache_png(self.expected,1024**2);self.assertIsNotNone(raw)
        self.assertEqual(cache_png(self.expected,len(raw)),raw);self.assertIsNone(cache_png(self.expected,len(raw)-1))
    def test_teacher_bypasses_disk_and_uses_ram_without_changing_pixels(self):
        uri='https://example.invalid/oversized-png.jpg';budget=TeacherBudget(self.config);store=TeacherImageStore(budget)
        try:
            with patch.object(store.http,'fetch',return_value=self.raw) as fetch:
                a=store.get(uri);b=store.get(uri)
            self.assertEqual(fetch.call_count,1);self.assertEqual(a.size,(80,64));self.assertEqual(a.tobytes(),self.expected.tobytes());self.assertEqual(b.tobytes(),a.tobytes())
            self.assertFalse(a.info);self.assertFalse(a.getexif());self.assertEqual(store.snapshot()['oversized_cache_bypasses'],1)
            self.assertLessEqual(store.ram_bytes,store.ram_limit);self.assert_no_image_write(budget,uri)
        finally:store.close();budget.close()
    def test_bypass_still_rejects_changed_source_and_expected_hash_mismatch(self):
        self.config['teacher_ram_cache_mib']=0;uri='https://example.invalid/changing.jpg';budget=TeacherBudget(self.config);store=TeacherImageStore(budget)
        try:
            with patch.object(store.http,'fetch',return_value=self.raw):
                store.get(uri)
                with self.assertRaisesRegex(ValueError,'digest mismatch'):store.get(uri,'wrong')
            other=io.BytesIO();Image.new('RGB',(80,64),'red').save(other,format='JPEG')
            with patch.object(store.http,'fetch',return_value=other.getvalue()):
                with self.assertRaisesRegex(ValueError,'changed'):store.get(uri)
        finally:store.close();budget.close()
    def test_student_cache_bypass_preserves_pixels_and_has_no_partial_file(self):
        uri='https://example.invalid/student-large.jpg';budget=Budget(self.config);store=ImageStore(budget)
        with patch('pose69train.storage.urllib.request.urlopen',side_effect=lambda *a,**kw:io.BytesIO(self.raw)):
            image=store.get(uri,hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(image.size,self.expected.size);self.assertEqual(image.tobytes(),self.expected.tobytes());self.assertFalse(image.info)
        self.assert_no_image_write(budget,uri)
    def test_student_loader_tensor_coordinates_and_transform_are_unchanged(self):
        row={'sample_id':'large','image_key':'large','group_id':'large','role':'train','source_family':'synthetic',
            'image_uri':'https://example.invalid/loader.jpg','width':80,'height':64,'bbox':[4,6,62,50],
            'keypoints':[[20.,30.]]*69,'reference_mask':[True]*69,'reference_type':'synthetic_reference'}
        manifest=self.path/'rows.jsonl';manifest.write_text(json.dumps(row)+'\n');index=Index(self.config);index.build([manifest])
        try:
            loader=Loader(index,self.config,(64,48),augment=False)
            with patch('pose69train.storage.urllib.request.urlopen',side_effect=lambda *a,**kw:io.BytesIO(self.raw)):sample=loader.load(row)
            expected=transform(self.expected,row['bbox'],(64,48),np.asarray(row['keypoints'],np.float32),np.ones(69,bool),None,loader.flip)
            np.testing.assert_array_equal(sample['pixels'],expected[0]);np.testing.assert_array_equal(sample['points'],expected[1]);np.testing.assert_array_equal(sample['matrix'],expected[3])
            self.assertEqual(sample['pixels'].shape,(3,64,48))
        finally:index.close()
    def test_invalid_orientation_and_decode_errors_are_not_treated_as_cache_overflow(self):
        with self.assertRaises(UnidentifiedImageError):decode_rgb(b'not an image')
        raw=io.BytesIO();exif=Image.Exif();exif[274]=6;self.expected.save(raw,format='JPEG',exif=exif)
        with self.assertRaisesRegex(ValueError,'orientation'):decode_rgb(raw.getvalue())
        with patch.object(Image.Image,'save',side_effect=OSError('simulated encode failure')):
            with self.assertRaisesRegex(OSError,'encode failure'):cache_png(self.expected,8192)
    def fixture_index(self):
        rows=[{'sample_id':str(i),'image_key':str(i),'group_id':str(i),'role':'train','source_family':'synthetic',
            'image_uri':'https://example.invalid/'+str(i)+'.jpg','bbox':[0,0,80,64],
            'keypoints':[[20.,30.]]*69,'reference_mask':[False]*69,'reference_type':'none'} for i in range(3)]
        manifest=self.path/'rows.jsonl';manifest.write_text('\n'.join(json.dumps(row) for row in rows)+'\n');index=Index(self.config);index.build([manifest]);return index
    def test_complete_teacher_label_job_predicts_every_overflow_sample_and_reuses_saved_rows(self):
        index=self.fixture_index();fingerprint=index.fingerprint;index.close();calls=[];expected=self.expected.tobytes()
        from pose69train.common import save
        save(self.path/'work/teacher_locations.json',{'dwpose-l-384':{'root':str(self.path)}})
        class Model:
            def predict(self,image,*args):
                assert image.size==(80,64) and image.tobytes()==expected;calls.append(1)
                return np.arange(266,dtype=np.float32).reshape(133,2),np.ones(133,np.float32)
        from pose69train.teacher_io import ImageHTTP
        for n in range(2):
            run=self.path/('label'+str(n));run.mkdir()
            with patch.object(teachers,'verify_files'),patch.object(teachers,'OnnxTeacher',lambda *a:Model()),patch.object(ImageHTTP,'fetch',return_value=self.raw):
                teachers.label({'config':self.config,'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run)
            summary=json.loads((run/'summary.json').read_text());self.assertEqual(summary['state'],'complete');self.assertEqual(summary['processed'],3)
        self.assertEqual(len(calls),3);index=Index(self.config)
        try:
            self.assertEqual(index.db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0],3)
            self.assertEqual(index.db.execute('SELECT completed FROM teacher_runs').fetchone()[0],1);self.assertEqual(index.fingerprint,fingerprint)
        finally:index.close()
    def test_actual_next_image_checker_does_not_modify_labels_or_database(self):
        index=self.fixture_index();index.close();dbpath=self.path/'work/data/index.sqlite';before=hashlib.sha256(dbpath.read_bytes()).hexdigest()
        (self.path/'config.json').write_text(json.dumps(self.config))
        spec=importlib.util.spec_from_file_location('large_image_checker_fixture',ROOT/'check_next_teacher_image.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        from pose69train.teacher_io import ImageHTTP
        with patch.object(module,'ROOT',self.path),patch.object(sys,'argv',['checker']),patch.object(ImageHTTP,'fetch',return_value=self.raw):
            self.assertEqual(module.main(),0)
        self.assertEqual(hashlib.sha256(dbpath.read_bytes()).hexdigest(),before)
        report=json.loads(next((self.path/'work/runs/shared').glob('*/summary.json')).read_text())
        self.assertEqual(report['state'],'passed');self.assertEqual(report['oversized_cache_bypasses'],1);self.assertFalse(report['model_loaded'])

if __name__=='__main__':unittest.main()
