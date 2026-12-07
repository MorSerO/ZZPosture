"""Teacher output/cache identity and narrow process matching remain unchanged."""
import importlib.util,json,os,sqlite3,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import save
from pose69train.data import Index
from pose69train import teachers
old_file=ROOT/'tests/fixtures/_teachers_baseline_v1_2.py'
legacy_spec=importlib.util.spec_from_file_location('pose69train.old_teacher_speed_fixture',old_file)
legacy=importlib.util.module_from_spec(legacy_spec);legacy_spec.loader.exec_module(legacy)
stop_spec=importlib.util.spec_from_file_location('stop_teacher_fixture',ROOT/'stop_teacher_label.py');stopper=importlib.util.module_from_spec(stop_spec);stop_spec.loader.exec_module(stopper)

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/teacher_speed_workflow';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
    def tearDown(self):
        __import__('gc').collect();assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/teacher_speed_workflow').resolve());self.tmp.cleanup()
    def test_native_label_rows_and_signatures_match_before_and_after(self):
        images=self.path/'images';images.mkdir();manifest=self.path/'rows.jsonl';rows=[]
        for n in range(512):
            path=images/(str(n)+'.png');Image.new('RGB',(20,24),(n%256,n//256,80)).save(path)
            rows.append({'sample_id':str(n),'image_key':str(n),'group_id':str(n),'role':'train','source_family':'synthetic','image_uri':str(path),
                'bbox':[0,0,20,24],'keypoints':[[0,0]]*69,'reference_mask':[False]*69,'reference_type':'none'})
        manifest.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
        outputs=[];signatures=[];orders=[]
        for name,module in [('old',legacy),('new',teachers)]:
            config=json.loads((ROOT/'config.json').read_text());config.update(workspace=str(self.path/name/'work'),minimum_free_gib=0,workspace_limit_gib=1)
            Path(config['workspace']).mkdir(parents=True);idx=Index(config);idx.build([manifest]);idx.close();save(Path(config['workspace'])/'teacher_locations.json',{'dwpose-l-384':{'root':str(self.path)}})
            order=[]
            class FakeTeacher:
                def predict(self,image,*args):
                    pixel=image.getpixel((0,0));order.append(pixel);xy=np.arange(266,dtype=np.float32).reshape(133,2)+pixel[0]+pixel[1]/10
                    return xy,np.arange(133,dtype=np.float32)/133
            run=self.path/name/'run';run.mkdir()
            with patch.object(module,'verify_files'),patch.object(module,'OnnxTeacher',lambda *args:FakeTeacher()):module.label({'config':config,'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run)
            idx=Index(config)
            try:
                outputs.append([tuple(r) for r in idx.db.execute('SELECT * FROM pseudo ORDER BY teacher,id')]);signatures.append(idx.teacher_signature())
            finally:idx.close()
            orders.append(order)
        self.assertEqual(outputs[0],outputs[1]);self.assertEqual(signatures[0],signatures[1]);self.assertEqual(orders[0],orders[1])
    def test_stop_discovery_excludes_students_and_other_workspaces(self):
        root=self.path/'project';root.mkdir();work=root/'work';work.mkdir();save(root/'config.json',{'workspace':'work'});proc=self.path/'proc';proc.mkdir()
        def fake(pid,kind,chosen_work,teacher='fixture'):
            request=chosen_work/'runs/shared'/('run_'+str(pid))/'request.json';save(request,{'args':{'command':kind,'teacher':teacher},'config':{'workspace':str(chosen_work.resolve())}})
            p=proc/str(pid);p.mkdir();(p/'cmdline').write_bytes(b'python\0-m\0pose69train\0_worker\0--request\0'+str(request.resolve()).encode()+b'\0')
            (p/'stat').write_text(str(pid)+' (python) '+' '.join(['S']+['0']*18+[str(pid)])+'\n')
        fake(101,'label',work);fake(102,'pretrain',work);fake(103,'label',self.path/'other_work')
        uid=(proc/'101').stat().st_uid;found=stopper.find_workers(root,proc,uid)
        self.assertEqual([r['pid'] for r in found],[101])
    def test_keyboard_interrupt_commits_completed_labels_for_resume(self):
        config=json.loads((ROOT/'config.json').read_text());config.update(workspace=str(self.path/'work'),minimum_free_gib=0,workspace_limit_gib=1)
        Path(config['workspace']).mkdir();manifest=self.path/'rows.jsonl';rows=[]
        for n in range(256):rows.append({'sample_id':str(n),'image_key':str(n),'group_id':str(n),'role':'train','source_family':'synthetic','image_uri':'unused',
            'bbox':[0,0,20,24],'keypoints':[[0,0]]*69,'reference_mask':[False]*69,'reference_type':'none'})
        manifest.write_text('\n'.join(json.dumps(r) for r in rows)+'\n');idx=Index(config);idx.build([manifest]);idx.close()
        save(self.path/'work/teacher_locations.json',{'dwpose-l-384':{'root':str(self.path)}})
        class FakeTeacher:
            n=0
            def predict(self,*args):
                self.n+=1
                if self.n==38:raise KeyboardInterrupt()
                return np.zeros((133,2),np.float32),np.ones(133,np.float32)
        run=self.path/'run';run.mkdir()
        with patch.object(teachers,'verify_files'),patch.object(teachers,'OnnxTeacher',lambda *args:FakeTeacher()),patch.object(teachers.ImageStore,'get',lambda *args:Image.new('RGB',(20,24))):
            with self.assertRaises(KeyboardInterrupt):teachers.label({'config':config,'args':{'teacher':'dwpose-l-384','teacher_device':'cuda'}},run)
        idx=Index(config)
        try:self.assertEqual(idx.db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0],37);self.assertEqual(idx.db.execute('SELECT completed FROM teacher_runs').fetchone()[0],0)
        finally:idx.close()
if __name__=='__main__':unittest.main()
