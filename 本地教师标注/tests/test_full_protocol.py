"""Check full-run gates and camera-aware teacher I/O with synthetic local fixtures."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
spec=importlib.util.spec_from_file_location('full_checker',ROOT/'cloud/full_training_check.py');checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
from pose69train.common import save,sha
from pose69train.data import Index
from pose69train import teachers

class FullProtocolTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/full_protocol_tests';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
        self.config=json.loads((ROOT/'full_training_config.json').read_text());self.config['workspace']=str(self.path/'work');(self.path/'work').mkdir()
    def tearDown(self):
        __import__('gc').collect();assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/full_protocol_tests').resolve());self.tmp.cleanup()
    def test_full_profile_uses_every_validation_reference(self):
        result=checker.check_config(self.config);self.assertEqual(result['epochs']['distill'],30);self.assertIsNone(self.config['validation_samples'])
    def test_rejects_capped_validation(self):
        self.config['validation_samples']=1024
        with self.assertRaisesRegex(ValueError,'capped'):checker.check_config(self.config)
    def test_rejects_shortened_training(self):
        self.config['stages']['pretrain']['epochs']=20
        with self.assertRaisesRegex(ValueError,'epoch'):checker.check_config(self.config)
    def test_rejects_incomplete_stage_before_next_phase(self):
        save(self.path/'work/artifacts/flash/stages/pretrain/best.json',{'training_complete':False})
        save(self.path/'work/artifacts/flash/resume/last.json',{})
        with self.assertRaisesRegex(ValueError,'not marked'):checker.check_stage(self.config,'flash','pretrain')
    def test_five_family_recipe_uses_only_one_variant_and_preserves_face_teacher(self):
        points=json.loads((ROOT/'schemas/teacher_plan.json').read_text())['points'];lookup={p['target_id']:p for p in points}
        self.assertTrue(all(lookup['G'+str(i)]['primary_teacher']=='metrabs-xl-384' for i in range(8)))
        self.assertTrue(all(lookup['G'+str(i)]['review_teacher'] is None for i in range(8)))
        self.assertEqual(len({p[k] for p in points for k in ['primary_teacher','review_teacher'] if p[k]}),5)
        self.assertTrue(all(p['primary_teacher']=='dwpose-l-384' for p in points[23:61]))
    def test_completed_teacher_with_stale_mapping_is_rejected(self):
        points=json.loads((ROOT/'schemas/teacher_plan.json').read_text())['points'];names={p[k] for p in points for k in ('primary_teacher','review_teacher') if p[k]}
        class FakeDatabase:
            def execute(self,*args):return [{'teacher':n,'signature':'obsolete mapping','completed':1} for n in names]
        class FakeIndex:
            db=FakeDatabase();fingerprint='fixture'
            def count(self,*args):return 331506
            def close(self):pass
        with patch.object(checker,'Index',lambda *args:FakeIndex()):
            with self.assertRaisesRegex(ValueError,'different data, mapping'):checker.check_teachers(self.config)
    def test_unknown_camera_record_is_fetched_predicted_and_saved(self):
        known=self.path/'known.png';Image.new('RGB',(32,32),'red').save(known);manifest=self.path/'rows.jsonl'
        rows=[]
        for n,uri in [(0,'not-available'),(1,str(known))]:
            row={'sample_id':str(n),'image_key':str(n),'group_id':str(n),'role':'train','source_family':'synthetic',
                'image_uri':uri,'bbox':[0,0,32,32],'keypoints':[[0,0]]*69,'reference_mask':[False]*69,'reference_type':'none'}
            if n:row['intrinsic']=[[32.,0,16.],[0,32.,16.],[0,0,1.]]
            rows.append(row)
        manifest.write_text('\n'.join(json.dumps(p) for p in rows)+'\n');index=Index(self.config);index.build([manifest]);index.close()
        save(self.path/'work/teacher_locations.json',{'metrabs-xl-384':{'root':str(self.path)}})
        class FakeTeacher:
            def predict(self,*args):return np.arange(68,dtype=np.float32).reshape(34,2),np.ones(34,np.float32)
        calls=[]
        def image_get(self,uri,*args):
            calls.append(uri)
            return Image.new('RGB',(32,32),'red')
        run=self.path/'run';run.mkdir()
        with patch.object(teachers,'verify_files'),patch.object(teachers,'MetrabsTeacher',lambda *args:FakeTeacher()),patch.object(teachers.ImageStore,'get',image_get):
            teachers.label({'config':self.config,'args':{'teacher':'metrabs-xl-384','teacher_device':'cpu'}},run)
        self.assertEqual(len(calls),2);self.assertIn('not-available',[Path(p).name for p in calls]);self.assertIn(str(known),calls)
        index=Index(self.config)
        try:
            self.assertEqual(index.db.execute('SELECT length(indices) FROM pseudo WHERE id=?',('0',)).fetchone()[0],8)
            self.assertGreater(index.db.execute('SELECT length(indices) FROM pseudo WHERE id=?',('1',)).fetchone()[0],0)
            self.assertEqual(index.db.execute('SELECT completed FROM teacher_runs').fetchone()[0],1)
            camera=index.db.execute('SELECT kind,fov_degrees FROM teacher_camera_sources WHERE id=?',('0',)).fetchone()
            self.assertEqual(tuple(camera),('default_fov_prior',55.))
        finally:index.close()
if __name__=='__main__':unittest.main()
