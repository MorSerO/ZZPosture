"""Portable identities, lossless label exchange, conflict rejection and durable pause."""
import hashlib,json,sqlite3,sys,tempfile,unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,save,digest
from pose69train.data import Index
from pose69train import cooperation as coop,teachers
from pose69train.teacher_io import prepared_events

class CooperationTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/teacher_cooperation_tests';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
    def tearDown(self):
        assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/teacher_cooperation_tests').resolve());self.tmp.cleanup()
    def fixture(self,name,n=12,change=False,gpa=False,remote=False):
        folder=self.path/name;folder.mkdir();config=read(ROOT/'config.json');config.update(workspace=str(folder/'work'),workspace_limit_gib=1,minimum_free_gib=0)
        Path(config['workspace']).mkdir();rows=[]
        for i in range(n+1):
            row={'sample_id':str(i),'image_key':str(i),'group_id':str(i),'role':'train' if i<n else 'val','source_family':'synthetic',
                'image_uri':str(folder/'images'/str(i))+'.png','image_sha256':hashlib.sha256(str(i).encode()).hexdigest(),
                'bbox':[0,0,20,24],'keypoints':[[1.,2.]]*69,'reference_mask':[False]*69,'reference_type':'none'}
            if change and i==n:row['keypoints'][0]=[100.,200.]
            if gpa and i<3:row['intrinsic']=[[100.,0.,10.],[0.,100.,12.],[0.,0.,1.]]
            if remote:row['image_uri']='https://example.invalid/'+str(i)+'.jpg';row.pop('image_sha256')
            rows.append(row)
        manifest=folder/'rows.jsonl';manifest.write_text('\n'.join(json.dumps(r) for r in rows)+'\n');index=Index(config);index.build([manifest]);index.close();return config,rows
    def labels(self,config,ids,teacher='dwpose-l-384',offset=0):
        index=Index(config);indices=np.array([p[0] for p in coop.mapping(teacher)],np.uint8)
        try:
            for i in ids:
                xy=np.arange(len(indices)*2,dtype=np.float32).reshape(-1,2)+i+offset
                index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',(teacher,str(i),indices.tobytes(),xy.tobytes(),np.ones(len(indices),np.float32).tobytes()))
            index.db.execute('INSERT OR REPLACE INTO teacher_runs VALUES (?,?,0)',(teacher,coop.signature(teacher,index.fingerprint)));index.db.commit()
        finally:index.close()
    def count(self,config):
        with closing(coop.connect_ro(Path(config['workspace'])/'data/index.sqlite')) as db:return db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]
    def packet(self,config,teacher='dwpose-l-384'):
        coop.export_labels(config,teacher);return Path(config['workspace'])/'exchange/outgoing'/(teacher+'.pose69.sqlite')
    def test_portable_identity_allows_only_physical_path_changes(self):
        a,_=self.fixture('a');b,_=self.fixture('b');c,_=self.fixture('c',change=True)
        profiles=[]
        for config in [a,b,c]:
            with closing(coop.connect_ro(Path(config['workspace'])/'data/index.sqlite')) as db:profiles.append(coop.identity(db))
        self.assertNotEqual(profiles[0]['native_fingerprint'],profiles[1]['native_fingerprint'])
        self.assertEqual(profiles[0]['portable_sha256'],profiles[1]['portable_sha256']);self.assertNotEqual(profiles[0]['portable_sha256'],profiles[2]['portable_sha256'])
    def test_partial_then_full_transfer_is_exact_and_repeated_import_is_idempotent(self):
        a,_=self.fixture('a');b,_=self.fixture('b');dest,_=self.fixture('dest');self.labels(a,range(6));self.labels(b,range(6,12))
        first=coop.import_labels(dest,self.packet(a));self.assertEqual(first['new_rows'],6);self.assertFalse(first['teacher_complete'])
        second=coop.import_labels(dest,self.packet(b));self.assertEqual(second['new_rows'],6);self.assertTrue(second['teacher_complete']);self.assertEqual(self.count(dest),12)
        again=coop.import_labels(dest,self.packet(a));self.assertEqual(again['new_rows'],0);self.assertEqual(again['identical_existing_rows'],6)
        import importlib.util
        spec=importlib.util.spec_from_file_location('coop_full_checker',ROOT/'cloud/full_training_check.py');checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
        self.assertEqual(checker.check_teachers(dest,'dwpose-l-384')['teachers']['dwpose-l-384']['records'],12)
        index=Index(dest)
        try:self.assertEqual(index.db.execute('SELECT signature FROM teacher_runs').fetchone()[0],coop.signature('dwpose-l-384',index.fingerprint))
        finally:index.close()
    def test_conflict_rolls_back_all_new_rows_and_preserves_old_values(self):
        a,_=self.fixture('a');b,_=self.fixture('b');self.labels(a,[0,1,2]);self.labels(b,[1],offset=9)
        with closing(coop.connect_ro(Path(b['workspace'])/'data/index.sqlite')) as db:before=db.execute('SELECT * FROM pseudo').fetchall()
        with self.assertRaisesRegex(ValueError,'Conflicting existing label'):coop.import_labels(b,self.packet(a))
        with closing(coop.connect_ro(Path(b['workspace'])/'data/index.sqlite')) as db:self.assertEqual(db.execute('SELECT * FROM pseudo').fetchall(),before)
    def test_validation_split_reference_change_rejects_entire_packet(self):
        a,_=self.fixture('a');b,_=self.fixture('b',change=True);self.labels(a,[0,1])
        with self.assertRaisesRegex(ValueError,'samples/splits/references differ'):coop.import_labels(b,self.packet(a))
        self.assertEqual(self.count(b),0)
    def test_corrupt_transport_file_and_missing_sidecar_are_rejected(self):
        a,_=self.fixture('a');b,_=self.fixture('b');self.labels(a,[0]);packet=self.packet(a)
        raw=bytearray(packet.read_bytes());raw[-1]^=1;packet.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'checksum mismatch'):coop.import_labels(b,packet)
        packet.with_suffix(packet.suffix+'.json').unlink()
        with self.assertRaisesRegex(ValueError,'checksum receipt'):coop.import_labels(b,packet)
        self.assertEqual(self.count(b),0)
    def test_cpu_or_unknown_teacher_binding_is_not_relabelled_as_cuda(self):
        a,_=self.fixture('a');self.labels(a,[0]);index=Index(a)
        index.db.execute('UPDATE teacher_runs SET signature=?',('cpu-binding',));index.db.commit();index.close()
        with self.assertRaisesRegex(ValueError,'identity differs|signature differs'):self.packet(a)
    def test_malformed_coordinate_indices_rejected_without_partial_merge(self):
        a,_=self.fixture('a');b,_=self.fixture('b');self.labels(a,[0,1]);index=Index(a)
        index.db.execute('UPDATE pseudo SET indices=? WHERE id=?',(b'\0','1'));index.db.commit();index.close()
        with self.assertRaisesRegex(ValueError,'target indices differ'):coop.import_labels(b,self.packet(a))
        self.assertEqual(self.count(b),0)
    def test_imported_partial_labels_resume_native_worker_without_signature_error(self):
        a,_=self.fixture('a');b,_=self.fixture('b');self.labels(a,range(6));coop.import_labels(b,self.packet(a))
        save(Path(b['workspace'])/'teacher_locations.json',{'dwpose-l-384':{'root':str(self.path)}});calls=[]
        class Model:
            def predict(self,*args):calls.append(1);return np.zeros((133,2),np.float32),np.ones(133,np.float32)
        run=self.path/'resume';run.mkdir()
        with patch.object(teachers,'verify_files'),patch.object(teachers,'OnnxTeacher',lambda *a:Model()),patch.object(teachers.ImageStore,'get',lambda *a:Image.new('RGB',(20,24))):
            teachers.label({'config':b,'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run)
        self.assertEqual(len(calls),6);self.assertEqual(self.count(b),12);self.assertEqual(read(run/'summary.json')['state'],'complete')
    def test_every_prediction_committed_before_next_predict_and_pause_then_resume(self):
        config,_=self.fixture('a',n=64);config.update(teacher_commit_every=1,teacher_sqlite_synchronous='FULL')
        save(Path(config['workspace'])/'teacher_locations.json',{'dwpose-l-384':{'root':str(self.path)}});run=self.path/'pause';run.mkdir();owner=self;calls=[]
        class Model:
            def predict(self,*args):
                owner.assertEqual(owner.count(config),len(calls));calls.append(1)
                if len(calls)==37:save(run/'stop.request',{'reason':'test pause'})
                return np.zeros((133,2),np.float32),np.ones(133,np.float32)
        with patch.object(teachers,'verify_files'),patch.object(teachers,'OnnxTeacher',lambda *a:Model()),patch.object(teachers.ImageStore,'get',lambda *a:Image.new('RGB',(20,24))):
            teachers.label({'config':config,'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run)
        self.assertEqual(self.count(config),37);self.assertEqual(read(run/'summary.json')['state'],'paused')
        run2=self.path/'resume';run2.mkdir()
        class ResumeModel:
            def predict(self,*args):return np.zeros((133,2),np.float32),np.ones(133,np.float32)
        with patch.object(teachers,'verify_files'),patch.object(teachers,'OnnxTeacher',lambda *a:ResumeModel()),patch.object(teachers.ImageStore,'get',lambda *a:Image.new('RGB',(20,24))):
            teachers.label({'config':config,'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run2)
        self.assertEqual(self.count(config),64);self.assertEqual(read(run2/'summary.json')['performance']['cached_labels'],37)
    def test_pause_interrupts_wait_for_input_and_closes_the_prefetch_pool(self):
        import threading,time
        class Store:
            def __init__(self):self.stop=threading.Event()
            def get(self,*args):self.stop.wait(5);return 'unused'
            def cancel(self):self.stop.set()
        store=Store();start=time.perf_counter()
        events=(({'sample_id':str(i),'image_uri':str(i)},'image') for i in range(4))
        stream=prepared_events(events,store,2,2,stop_requested=lambda:time.perf_counter()-start>.1)
        row=next(stream);self.assertEqual(row[1],'paused');stream.close();self.assertLess(time.perf_counter()-start,2)
    def test_metrabs_known_and_unknown_camera_records_all_transfer_coordinates(self):
        from pose69train.teacher_protocol import camera_tables,camera_source
        a,rows=self.fixture('a',gpa=True);b,_=self.fixture('b',gpa=True);teacher='metrabs-xl-384';index=Index(a)
        indices=bytes(j for j,_ in coop.mapping(teacher))
        try:
            camera_tables(index.db)
            for row in rows[:-1]:
                values=(indices,np.zeros((len(indices),2),np.float32).tobytes(),np.full(len(indices),np.nan,np.float32).tobytes())
                index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',(teacher,row['sample_id'],*values))
                index.db.execute('INSERT INTO teacher_camera_sources VALUES (?,?,?,?)',(teacher,row['sample_id'],*camera_source(row)))
            index.db.execute('INSERT INTO teacher_runs VALUES (?,?,0)',(teacher,coop.signature(teacher,index.fingerprint)));index.db.commit()
        finally:index.close()
        result=coop.import_labels(b,self.packet(a,teacher));self.assertTrue(result['teacher_complete']);self.assertEqual(result['total_saved_rows'],12)
    def test_hard_exit_retains_every_previously_completed_prediction(self):
        import subprocess,os
        config,_=self.fixture('hard_exit',n=64);config.update(teacher_commit_every=1,teacher_sqlite_synchronous='FULL')
        save(Path(config['workspace'])/'teacher_locations.json',{'dwpose-l-384':{'root':str(self.path)}})
        request=self.path/'hard_request.json';save(request,{'config':config,'run':str(self.path/'hard_run')})
        script=self.path/'hard_exit.py'
        script.write_text('''import os,sys,json\nfrom pathlib import Path\nfrom unittest.mock import patch\nimport numpy as np\nfrom PIL import Image\nsys.path.insert(0,sys.argv[1])\nfrom pose69train import teachers\nr=json.loads(Path(sys.argv[2]).read_text());run=Path(r['run']);run.mkdir()\nclass Model:\n n=0\n def predict(self,*args):\n  self.n+=1\n  if self.n==38:os._exit(17)\n  return np.zeros((133,2),np.float32),np.ones(133,np.float32)\nwith patch.object(teachers,'verify_files'),patch.object(teachers,'OnnxTeacher',lambda *a:Model()),patch.object(teachers.ImageStore,'get',lambda *a:Image.new('RGB',(20,24))):\n teachers.label({'config':r['config'],'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run)\n''')
        result=subprocess.run([sys.executable,'-B',str(script),str(ROOT/'code'),str(request)],capture_output=True,timeout=30,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        self.assertEqual(result.returncode,17);self.assertEqual(self.count(config),37)
    def test_reexport_preserves_flat_original_source_lineage(self):
        a,_=self.fixture('a');b,_=self.fixture('b');self.labels(a,[0,1]);packet=self.packet(a)
        original_hash=coop.sha(packet);coop.import_labels(b,packet);packet_b=self.packet(b)
        with closing(coop.connect_ro(packet_b)) as db:manifest=json.loads(db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])
        self.assertEqual([p['source_packet_sha256'] for p in manifest['lineage']],[original_hash]);self.assertNotIn('lineage',manifest['lineage'][0])
    def test_remote_image_hash_conflicts_are_rejected_and_import_pins_future_reads(self):
        from pose69train.storage import Budget
        from pose69train.teacher_io import TeacherBudget,TeacherImageStore
        a,rows=self.fixture('a',remote=True);b,_=self.fixture('b',remote=True);self.labels(a,[0,1]);raw=b'original remote bytes';expected=hashlib.sha256(raw).hexdigest()
        for config,known in [(a,expected),(b,'0'*64)]:
            budget=Budget(config)
            with closing(sqlite3.connect(budget.db_path)) as db:
                for row in rows[:2]:db.execute('INSERT INTO origins VALUES (?,?)',(coop.image_uri_key(row['image_uri']),known))
                db.commit()
        packet=self.packet(a)
        with self.assertRaisesRegex(ValueError,'cached image bytes differ'):coop.import_labels(b,packet)
        self.assertEqual(self.count(b),0)
        with closing(sqlite3.connect(Path(b['workspace'])/'cache.sqlite')) as db:db.execute('DELETE FROM origins');db.commit()
        coop.import_labels(b,packet);budget=TeacherBudget(b);store=TeacherImageStore(budget)
        try:
            with patch.object(store.http,'fetch',return_value=b'changed bytes'):
                with self.assertRaisesRegex(ValueError,'digest mismatch'):store.get(rows[0]['image_uri'])
        finally:store.close();budget.close()

if __name__=='__main__':unittest.main()
