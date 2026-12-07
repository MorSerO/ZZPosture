import contextlib,csv,functools,hashlib,http.server,io,json,os,sys,tarfile,tempfile,threading,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.storage import Budget,ImageStore
from pose69train.data import prepare_coco,Index
from pose69train.gpa_stream import acquire

class StreamingTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/streamtests';base.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
        self.config=json.loads((ROOT/'config.json').read_text());self.config.update(workspace=str(self.path/'work'),workspace_limit_gib=.05,
             minimum_free_gib=0,image_cache_gib=1200/1024**3,max_image_mebibytes=.001)
        (self.path/'work').mkdir()
    def tearDown(self):
        __import__('gc').collect();assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/streamtests').resolve());self.tmp.cleanup()
    @contextlib.contextmanager
    def server(self):
        requests=[]
        class Handler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):requests.append(self.path);super().do_GET()
            def log_message(self,*args):pass
        instance=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(self.path)))
        thread=threading.Thread(target=instance.serve_forever,daemon=True);thread.start()
        try:yield 'http://127.0.0.1:'+str(instance.server_port),requests
        finally:instance.shutdown();instance.server_close();thread.join()
    def test_real_http_images_cache_eviction_and_refetch(self):
        for name,color in [('a','red'),('b','green'),('c','blue')]:Image.new('RGB',(16,16),color).save(self.path/(name+'.jpg'))
        budget=Budget(self.config);store=ImageStore(budget)
        with self.server() as (base,requests):
            for name in ['a','b','c','a']:self.assertEqual(store.get(base+'/'+name+'.jpg').size,(16,16))
            self.assertEqual(requests.count('/a.jpg'),2)
            self.assertLessEqual(budget.usage()['cache_reserved_bytes'],1200)
    def test_changed_remote_source_is_rejected_after_eviction(self):
        for name in ['a','b','c']:Image.new('RGB',(16,16),'red').save(self.path/(name+'.jpg'))
        store=ImageStore(Budget(self.config))
        with self.server() as (base,_):
            for name in ['a','b','c']:store.get(base+'/'+name+'.jpg')
            Image.new('RGB',(16,16),'blue').save(self.path/'a.jpg')
            with self.assertRaisesRegex(ValueError,'changed'):store.get(base+'/a.jpg')
    def test_changed_local_source_is_rejected_and_metadata_removed(self):
        source=self.path/'local.jpg';im=Image.new('RGB',(16,16),'red');exif=Image.Exif();exif[270]='optional metadata'
        im.save(source,exif=exif);store=ImageStore(Budget(self.config));loaded=store.get(str(source))
        self.assertFalse(loaded.info);self.assertFalse(loaded.getexif())
        Image.new('RGB',(16,16),'blue').save(source)
        with self.assertRaisesRegex(ValueError,'changed'):store.get(str(source))
    def test_teacher_cache_integrity_and_partial_restart(self):
        import pose69train.teacher_cache as module
        raw=b'locked tiny teacher bytes';(self.path/'tiny.bin').write_bytes(raw)
        fixture=self.path/'fixture';(fixture/'schemas').mkdir(parents=True)
        (fixture/'schemas/teacher_assets.json').write_text(json.dumps({'teachers':{'fixture':{'backend':'onnx','files':[
            {'path':'tiny.bin','bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}]}}}))
        destination=Path(self.config['workspace'])/'cache/teachers/fixture';destination.mkdir(parents=True)
        (destination/'tiny.bin.partial').write_bytes(raw[:3])
        with patch.object(module,'ROOT',fixture),self.server() as (base,requests):
            module.cache_teacher(self.config,{'teacher':'fixture','base_url':base})
            self.assertEqual((destination/'tiny.bin').read_bytes(),raw)
            (destination/'tiny.bin').write_bytes(b'corrupt')
            module.cache_teacher(self.config,{'teacher':'fixture','base_url':base})
            self.assertEqual((destination/'tiny.bin').read_bytes(),raw)
            self.assertEqual(len(requests),2)
        self.assertEqual((self.path/'tiny.bin').read_bytes(),raw)
        self.assertTrue((Path(self.config['workspace'])/'teacher_receipts/fixture.json').is_file())
    def test_streaming_coco_metadata_mapper(self):
        annotation={'images':[{'id':9000001,'width':96,'height':128,'file_name':'a.jpg','unused':'not retained'}],
           'annotations':[{'id':1,'image_id':9000001,'bbox':[0,0,96,128],'iscrowd':0,
              'keypoints':np.tile([20,30,2.],17).tolist(),'foot_kpts':np.tile([30,100,2.],6).tolist(),'face_kpts':np.tile([20,20,2.],68).tolist(),
              'foot_valid':True,'face_valid':True}]}
        source=self.path/'annotations_train.json';source.write_text(json.dumps(annotation));output=self.path/'manifest.jsonl'
        self.assertEqual(prepare_coco(source,'https://example.invalid/train',output),1)
        row=json.loads(output.read_text());self.assertEqual(sum(row['reference_mask']),61);self.assertNotIn('unused',row)
        np.testing.assert_array_equal(row['keypoints'][61:],np.zeros((8,2)))
    def test_streaming_gpa_training_archive_not_saved(self):
        im=Image.new('RGB',(32,32),'red');blob=io.BytesIO();im.save(blob,format='PNG');raw=blob.getvalue()
        tar=self.path/'source.tar.gz'
        with tarfile.open(tar,'w:gz') as archive:
            info=tarfile.TarInfo('Gaussian_cropped_images/0000000001.png');info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
        xyz=np.array([[i,2*i,1000] for i in range(34)],float);f=np.array([30.,30.]);c=np.array([16.,16.]);xy=xyz[:,:2]/xyz[:,2:]*f+c
        source=self.path/'source.json';source.write_text(json.dumps({'images':[{'id':9000001,'file_name':'0000000001.png'}],
           'annotations':[{'id':9000001,'image_id':9000001,'istrains':True,'istests':False,'joint_cams':xyz.T.tolist(),'joint_imgs':xy.tolist(),'c_f':f.tolist(),'c_c':c.tolist()}]}))
        out=self.path/'work/manifests/gpa_train.jsonl'
        n=acquire(self.config,{'output':str(out),'images':1,'storage_gib':.01,'network_gib':.01,'role':'train',
                              'annotations_url':source.resolve().as_uri(),'images_url':tar.resolve().as_uri()})
        self.assertEqual(n,1);row=json.loads(out.read_text());self.assertEqual(sum(row['reference_mask']),8)
        self.assertTrue(Path(row['image_uri']).exists());self.assertFalse(list((self.path/'work').rglob('*.tar.gz')))
    def test_gt_precedes_teacher_and_pseudo_fills_only_missing(self):
        points=[[10.,20.]]*69;mask=[True]*69;mask[2]=False
        row={'sample_id':'s','image_key':'im','group_id':'im','role':'train','source_family':'synthetic','image_uri':'unused',
             'bbox':[0,0,100,100],'keypoints':points,'reference_mask':mask,'reference_type':'synthetic_reference'}
        manifest=self.path/'rows.jsonl';manifest.write_text(json.dumps(row)+'\n');idx=Index(self.config);idx.build([manifest])
        for teacher,indices,xy in [('vitpose-plus-h-133',[0,2],[[999.,999.],[4.,5.]])]:
            idx.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',(teacher,'s',np.array(indices,np.uint8).tobytes(),np.array(xy,np.float32).tobytes(),np.ones(len(indices),np.float32).tobytes()))
        idx.db.commit();row['resolved_bbox']=row['bbox'];xy,gt,weights,pseudo=idx.labels(row)
        np.testing.assert_array_equal(xy[0],[10,20]);np.testing.assert_array_equal(xy[2],[4,5]);self.assertFalse(gt[2]);self.assertTrue(pseudo[2]);idx.close()

if __name__=='__main__':unittest.main()
