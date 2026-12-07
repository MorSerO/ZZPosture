"""Streaming labels must leave no read statement open across write checkpoints."""
import hashlib,json,random,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.data import Index

class DatabaseStreamingTests(unittest.TestCase):
    def setUp(self):
        base=ROOT.parent/'.cache/database_streaming_tests';base.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=base);self.path=Path(self.tmp.name)
        self.config=json.loads((ROOT/'config.json').read_text());self.config.update(workspace=str(self.path/'work'),workspace_limit_gib=1,minimum_free_gib=0)
        (self.path/'work').mkdir();manifest=self.path/'rows.jsonl'
        with manifest.open('w',encoding='utf-8') as f:
            for n in range(4096):
                mask=[False]*69;mask[0]=n%3==0
                f.write(json.dumps({'sample_id':str(n),'image_key':str(n),'group_id':str(n),'role':'train','source_family':'synthetic',
                    'image_uri':'unused','bbox':[0,0,32,32],'keypoints':[[0,0]]*69,'reference_mask':mask,'reference_type':'synthetic_reference'})+'\n')
        self.index=Index(self.config);self.index.build([manifest])
    def tearDown(self):
        self.index.close();assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/database_streaming_tests').resolve());self.tmp.cleanup()
    def legacy_rows(self,epoch,seed,gt,limit,skip,shuffle):
        rng=random.Random(seed+epoch*104729);buckets=list(range(256))
        if shuffle:rng.shuffle(buckets)
        buffer=[];mixed=[]
        for bucket in buckets:
            sql='SELECT payload FROM samples WHERE role=? AND bucket=?'+(' AND gt>0' if gt else '')+' ORDER BY id'
            for row in self.index.db.execute(sql,('train',bucket)).fetchall():
                buffer.append(json.loads(row[0]))
                if len(buffer)>=256:mixed.append(buffer.pop(rng.randrange(len(buffer)) if shuffle else 0))
        while buffer:mixed.append(buffer.pop(rng.randrange(len(buffer)) if shuffle else 0))
        return [p['sample_id'] for n,p in enumerate(mixed) if n>=skip and (limit is None or n<limit)]
    def test_exact_order_shuffle_gt_limit_and_resume_offset_are_preserved(self):
        for shuffle,gt,limit,skip in [(False,False,None,0),(True,False,None,0),(True,True,521,73),(False,True,None,289),(True,False,1027,513)]:
            with self.subTest(shuffle=shuffle,gt=gt,limit=limit,skip=skip):
                expected=self.legacy_rows(2,13,gt,limit,skip,shuffle)
                actual=[r['sample_id'] for r in self.index.rows('train',2,13,gt,limit,skip,shuffle)]
                self.assertEqual(actual,expected)
    def test_periodic_write_checkpoints_and_resume_preserve_prior_labels(self):
        fingerprint=self.index.fingerprint;rows=self.index.rows('train',shuffle=False)
        for n,row in enumerate(rows,1):
            self.index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('fixture',row['sample_id'],b'\0',b'\0'*8,b'\0'*4))
            if n%100==0:self.index.db.commit();self.index.db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
            if n==300:break
        rows.close();self.index.close();self.index=Index(self.config)
        before={r['id']:bytes(r['xy']) for r in self.index.db.execute('SELECT id,xy FROM pseudo')}
        self.assertEqual(len(before),300);added=0
        for n,row in enumerate(self.index.rows('train',shuffle=False),1):
            if not self.index.db.execute('SELECT 1 FROM pseudo WHERE id=?',(row['sample_id'],)).fetchone():
                self.index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('fixture',row['sample_id'],b'\0',b'\0'*8,b'\0'*4));added+=1
            if n%100==0:self.index.db.commit();self.index.db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
        self.index.db.commit();self.index.db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
        self.assertEqual(added,3796);self.assertEqual(self.index.db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0],4096)
        for sid,value in before.items():self.assertEqual(bytes(self.index.db.execute('SELECT xy FROM pseudo WHERE id=?',(sid,)).fetchone()[0]),value)
        self.assertEqual(self.index.fingerprint,fingerprint)
    def test_paused_generator_does_not_pin_read_cursor(self):
        rows=self.index.rows('train',shuffle=True);next(rows)
        self.index.db.execute('INSERT INTO teacher_runs VALUES (?,?,?)',('fixture','identity',0));self.index.db.commit()
        self.index.db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
        rows.close();self.assertEqual(self.index.db.execute('SELECT COUNT(*) FROM teacher_runs').fetchone()[0],1)
    def test_multiple_pages_in_one_bucket_keep_exact_order_and_allow_writes(self):
        self.index.db.execute('UPDATE samples SET bucket=0');self.index.db.commit()
        expected=self.legacy_rows(0,0,False,None,0,False);actual=[]
        for n,row in enumerate(self.index.rows('train',shuffle=False),1):
            actual.append(row['sample_id'])
            self.index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('fixture',row['sample_id'],b'\0',b'\0'*8,b'\0'*4))
            if n%100==0:self.index.db.commit();self.index.db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
        self.index.db.commit();self.assertEqual(actual,expected)
        self.assertEqual(self.index.db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0],4096)
if __name__=='__main__':unittest.main()
