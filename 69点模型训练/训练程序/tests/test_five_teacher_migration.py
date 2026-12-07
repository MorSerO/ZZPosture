"""Legacy empty markers never count as labels; completed DWPose bytes survive upgrade."""
import hashlib,json,sqlite3,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,digest
from pose69train.data import Index
from pose69train.teacher_protocol import active_teachers,mapping,binding,ensure_bank,coordinates_digest
from pose69train.teacher_io import existing_pages

class FiveTeacherMigrationTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/five_teacher_migration';base.mkdir(parents=True,exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
        self.config=read(ROOT/'config.json');self.config.update(workspace=str(self.path/'work'),minimum_free_gib=0,workspace_limit_gib=1);(self.path/'work').mkdir()
        rows=[{'sample_id':str(n),'image_key':str(n),'group_id':str(n),'source_family':'synthetic','role':'train','image_uri':'https://example.invalid/'+str(n)+'.jpg',
            'bbox':[0,0,32,32],'keypoints':[[0,0]]*69,'reference_mask':[False]*69,'reference_type':'none'} for n in range(12)]
        manifest=self.path/'rows.jsonl';manifest.write_text('\n'.join(json.dumps(r) for r in rows)+'\n');self.index=Index(self.config);self.index.build([manifest])
    def tearDown(self):
        self.index.close();__import__('gc').collect();assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/five_teacher_migration').resolve());self.tmp.cleanup()
    def test_active_recipe_has_five_families_and_all_69_targets(self):
        active=active_teachers();self.assertEqual(len(active),5);self.assertEqual(len({t.split('-')[0] for t in active}),5)
        self.assertEqual(len(mapping('metrabs-xl-384')),8);self.assertEqual(len(mapping('dwpose-l-384')),38)
    def test_archive_old_versions_and_empty_markers_without_changing_completed_face_rows(self):
        assets=read(ROOT/'schemas/teacher_assets.json')['teachers'];teacher='dwpose-l-384';indices=bytes(j for j,_ in mapping(teacher))
        for n in range(12):self.index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',(teacher,str(n),indices,np.full((38,2),n,np.float32).tobytes(),np.ones(38,np.float32).tobytes()))
        self.index.db.execute('INSERT INTO teacher_runs VALUES (?,?,1)',(teacher,binding(teacher,assets[teacher]['files'],self.index.fingerprint,mapping(teacher))))
        self.index.db.execute('INSERT INTO teacher_runs VALUES (?,?,1)',('metrabs-xl-384','legacy-known-camera-signature'))
        for n in range(12):self.index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('metrabs-xl-384',str(n),b'',b'',b''))
        self.index.db.execute('INSERT INTO teacher_runs VALUES (?,?,0)',('rtmw-l-256','retired-family-version'))
        self.index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('rtmw-l-256','0',b'\2',np.zeros((1,2),np.float32).tobytes(),np.ones(1,np.float32).tobytes()));self.index.db.commit()
        before=coordinates_digest(self.index.db,teacher);result=ensure_bank(self.index,self.config)
        self.assertEqual(coordinates_digest(self.index.db,teacher),before);self.assertEqual(self.index.db.execute('SELECT completed FROM teacher_runs WHERE teacher=?',(teacher,)).fetchone()[0],1)
        self.assertEqual(self.index.db.execute('SELECT COUNT(*) FROM pseudo WHERE teacher<>?',(teacher,)).fetchone()[0],0)
        archive=Path(self.config['workspace'])/result['legacy_archive'];self.assertTrue(archive.exists())
        archived=sqlite3.connect(archive)
        try:self.assertEqual(archived.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0],25);self.assertEqual(coordinates_digest(archived,teacher),before)
        finally:archived.close()
        self.assertIsNone(ensure_bank(self.index,self.config))
    def test_empty_rows_are_pending_even_if_they_have_old_ids(self):
        teacher='metrabs-xl-384';self.index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',(teacher,'0',b'',b'',b''));self.index.db.commit()
        rows=list(existing_pages(self.index,teacher));self.assertFalse(next(saved for row,saved in rows if row['sample_id']=='0'))
