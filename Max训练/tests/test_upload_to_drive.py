"""Offline checks for colab/upload_to_drive.py against a fake rclone and a local 'Drive' folder."""
import hashlib,io,json,os,sys,tarfile,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'colab'))
import upload_to_drive as up
import max_colab as mc

def write(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)

class UploadToDrive(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();t=Path(self.tmp.name)
        self.mirror=t/'local_images';self.upload=t/'upload';self.drive=t/'drive'
        self.images={'coco2017/00/000000000001.jpg':b'coco-a'*500,'coco2017/01/000000000002.jpg':b'coco-b'*300,
                     'openimages/0a/abc.jpg':b'oi'*700}
        for rel,data in self.images.items():write(self.mirror/rel,data)
        write(self.mirror/'download_state.sqlite',b'state'*50)
        write(self.mirror/'manifest.json',json.dumps({'complete':True,'dataset_fingerprint':'fp1',
              'by_family':{'coco2017':2,'openimages':1}}).encode())
        for i,name in enumerate(up.BASE_FILES):write(self.upload/'drive'/name,bytes([65+i])*(1000+i))
        os.environ['FAKE_DRIVE_ROOT']=str(self.drive);os.environ.pop('FAKE_RCLONE_CORRUPT',None)
        up.RCLONE=[sys.executable,str(ROOT/'tests/fake_rclone.py')]
    def tearDown(self):
        os.environ.pop('FAKE_RCLONE_CORRUPT',None);self.tmp.cleanup()

    def run_upload(self,what='all'):
        up.upload_base('gdrive:',self.upload/'drive') if what in ('all','base') else None
        if what in ('all','images'):up.upload_images('gdrive:',self.mirror,self.upload/'images_upload_state.json')

    def test_upload_verifies_and_extracts_to_the_same_mirror(self):
        self.run_upload()
        base=self.drive/'pose69_max/base'
        for name in up.BASE_FILES:self.assertEqual((base/name).read_bytes(),(self.upload/'drive'/name).read_bytes())
        images=self.drive/'pose69_max/images'
        self.assertEqual(sorted(p.name for p in images.iterdir()),
                         ['PACKED.json','coco2017.tar','local_images_meta.tar','openimages.tar'])
        packed=json.loads((images/'PACKED.json').read_text())
        for name,info in packed['packs'].items():
            data=(images/name).read_bytes()
            self.assertEqual((len(data),hashlib.md5(data).hexdigest(),hashlib.sha256(data).hexdigest()),
                             (info['bytes'],info['md5'],info['sha256']))
        out=Path(self.tmp.name)/'vm_local_images'
        for name in ('coco2017.tar','openimages.tar','local_images_meta.tar'):
            with tarfile.open(images/name) as tar:tar.extractall(out,filter='data')
        for rel,data in self.images.items():self.assertEqual((out/rel).read_bytes(),data)
        self.assertTrue(json.loads((out/'manifest.json').read_text())['complete'])

    def test_rerun_skips_completed_files(self):
        self.run_upload()
        stamps={p:p.stat().st_mtime_ns for p in self.drive.rglob('*.tar')}
        os.environ['FAKE_RCLONE_CORRUPT']='1'   # any new upload would now fail verification
        self.run_upload()
        self.assertEqual(stamps,{p:p.stat().st_mtime_ns for p in self.drive.rglob('*.tar')})

    def test_corrupted_upload_is_rejected_and_removed(self):
        os.environ['FAKE_RCLONE_CORRUPT']='1'
        with self.assertRaises(SystemExit):self.run_upload('images')
        images=self.drive/'pose69_max/images'
        self.assertEqual(list(images.iterdir()),[])
        self.assertFalse((self.upload/'images_upload_state.json').exists())

    def test_incomplete_mirror_is_refused(self):
        (self.mirror/'openimages/0a/abc.jpg').unlink()
        with self.assertRaises(SystemExit):self.run_upload('images')
        self.assertFalse((self.drive/'pose69_max/images').exists())

    def test_colab_side_rejects_a_truncated_pack(self):
        self.run_upload('images')
        images=self.drive/'pose69_max/images'
        with open(images/'openimages.tar','r+b') as f:f.truncate(512)
        mc.ROOT=Path(self.tmp.name)/'vm/max_train';mc.IMAGES=images;mc.say=lambda *a:None
        with self.assertRaises(SystemExit) as caught:mc.prepare_images()
        self.assertIn('PACKED.json says',str(caught.exception))

if __name__=='__main__':unittest.main()
