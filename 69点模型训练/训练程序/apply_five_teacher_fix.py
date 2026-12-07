"""Install teacher collaboration with backups and read-only checks of existing labels."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib,json,os,sqlite3,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PATCH_ID='five-teacher-full-labels-001'

def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,value):path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode())
@contextmanager
def workspace_lock(work):
    path=work/'locks/gpu.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:raise RuntimeError('Workspace is still in use. Run stop_teacher_label.py and wait for lock release before installing.') from error
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

def database_snapshot(work):
    path=work/'data/index.sqlite'
    if not path.exists():return {'database_present':False}
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=10)
    try:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")};value={'database_present':True}
        if 'metadata' in tables:
            row=db.execute('SELECT value FROM metadata WHERE key=?',('fingerprint',)).fetchone();value['fingerprint']=row[0] if row else None
        if 'pseudo' in tables:value['labels']={str(r[0]):r[1] for r in db.execute('SELECT teacher,COUNT(*) FROM pseudo GROUP BY teacher')}
        if 'teacher_runs' in tables:value['teacher_runs']=[list(r) for r in db.execute('SELECT * FROM teacher_runs ORDER BY teacher')]
        return value
    finally:db.close()

def self_test(backup_root):
    sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT/'code'))
    from PIL import Image
    from pose69train.teacher_io import TeacherBudget,TeacherImageStore,SourceUnavailable,ImageStatusError,prepared_events
    from pose69train.teacher_sources import SourceFailures
    from pose69train.image_cache import decode_rgb,cache_png
    from pose69train.storage import Budget,ImageStore
    from pose69train.data import Index
    with tempfile.TemporaryDirectory(prefix='input_probe_',dir=backup_root) as name:
        folder=Path(name);assert folder.resolve().is_relative_to(backup_root.resolve());work=folder/'work';work.mkdir()
        config=json.loads((ROOT/'config.json').read_text());config.update(workspace=str(work),workspace_limit_gib=1,minimum_free_gib=0,image_cache_gib=.05)
        image=folder/'source.jpg';Image.new('RGB',(32,24),(30,80,140)).save(image)
        with Image.open(image) as source:expected=source.convert('RGB').tobytes()
        budget=TeacherBudget(config);store=TeacherImageStore(budget)
        try:
            budget.prime();events=(({'image_uri':str(image),'sample_id':str(n)},'image') for n in range(8))
            rows=list(prepared_events(events,store,2,4));assert [r[0]['sample_id'] for r in rows]==[str(n) for n in range(8)]
            assert all(r[2].tobytes()==expected for r in rows)
        finally:store.close();budget.close()
        db=sqlite3.connect(folder/'stream.sqlite');db.execute('PRAGMA journal_mode=WAL');db.executescript('CREATE TABLE samples(id TEXT PRIMARY KEY,role TEXT,bucket INTEGER,gt INTEGER,payload TEXT);CREATE TABLE labels(id TEXT PRIMARY KEY);')
        db.executemany('INSERT INTO samples VALUES (?,?,?,?,?)',[(str(n),'train',n%256,0,json.dumps({'sample_id':str(n)})) for n in range(4096)]);db.commit()
        index=Index.__new__(Index);index.db=db;iterator=index.rows('train',shuffle=False)
        try:
            for n,row in enumerate(iterator,1):
                db.execute('INSERT INTO labels VALUES (?)',(row['sample_id'],))
                if n%100==0:db.commit();db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
            db.commit();assert db.execute('SELECT COUNT(*) FROM labels').fetchone()[0]==4096
        finally:iterator.close();db.close()
    class FailedSource:
        def get(self,uri,*args):
            if uri=='missing':raise SourceUnavailable('https://example.invalid/missing',404,'http',1)
            return uri
        def cancel(self):pass
    events=(({'sample_id':str(n),'image_uri':uri},'image') for n,uri in enumerate(['first','missing','last']))
    results=list(prepared_events(events,FailedSource(),2,2))
    assert [r[1] for r in results]==['image','image_error','image'] and results[2][2]=='last'
    assert results[1][2].status==404 and not results[1][2].retryable
    from unittest.mock import patch
    import io,random
    with tempfile.TemporaryDirectory(prefix='overflow_probe_',dir=backup_root) as name:
        folder=Path(name);assert folder.resolve().is_relative_to(backup_root.resolve());work=folder/'work';work.mkdir()
        config=json.loads((ROOT/'config.json').read_text());config.update(workspace=str(work),workspace_limit_gib=1,minimum_free_gib=0,
            image_cache_gib=.05,max_image_mebibytes=8192/1024**2)
        rgb=Image.frombytes('RGB',(80,64),random.Random(9).randbytes(80*64*3));raw=io.BytesIO();rgb.save(raw,format='JPEG',quality=85);raw=raw.getvalue()
        expected=decode_rgb(raw);assert len(raw)<8192 and cache_png(expected,8192) is None
        budget=TeacherBudget(config);store=TeacherImageStore(budget)
        try:
            with patch.object(store.http,'fetch',return_value=raw):actual=store.get('https://example.invalid/overflow.jpg')
            assert actual.size==expected.size and actual.tobytes()==expected.tobytes();assert store.snapshot()['oversized_cache_bypasses']==1
        finally:store.close();budget.close()
        student=ImageStore(Budget(config))
        with patch('pose69train.storage.urllib.request.urlopen',side_effect=lambda *a,**kw:io.BytesIO(raw)):
            actual=student.get('https://example.invalid/student-overflow.jpg')
        assert actual.size==expected.size and actual.tobytes()==expected.tobytes()
        assert not list(work.rglob('*.png')) and not list(work.rglob('*.partial'))
    from pose69train import cooperation
    from contextlib import redirect_stdout
    with tempfile.TemporaryDirectory(prefix='exchange_probe_',dir=backup_root) as name:
        folder=Path(name);assert folder.resolve().is_relative_to(backup_root.resolve());configs=[]
        with redirect_stdout(io.StringIO()):
            for worker in ['a','b']:
                root=folder/worker;root.mkdir();work=root/'work';work.mkdir();conf=json.loads((ROOT/'config.json').read_text());conf.update(workspace=str(work),workspace_limit_gib=1,minimum_free_gib=0)
                rows=[{'sample_id':'fixture:'+str(i),'image_key':str(i),'group_id':str(i),'role':'train','source_family':'synthetic','image_uri':str(root/(str(i)+'.png')),
                    'image_sha256':sha(str(i).encode()),'bbox':[0,0,20,24],'keypoints':[[0,0]]*69,'reference_mask':[False]*69,'reference_type':'none'} for i in range(3)]
                manifest=root/'rows.jsonl';manifest.write_text('\n'.join(json.dumps(r) for r in rows)+'\n');index=Index(conf)
                try:
                    index.build([manifest])
                    if worker=='a':
                        indices=bytes(j for j,_ in cooperation.mapping('dwpose-l-384'))
                        for i in range(2):index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('dwpose-l-384','fixture:'+str(i),indices,b'\0'*(len(indices)*8),b'\0'*(len(indices)*4)))
                        index.db.execute('INSERT INTO teacher_runs VALUES (?,?,0)',('dwpose-l-384',cooperation.signature('dwpose-l-384',index.fingerprint)));index.db.commit()
                finally:index.close()
                configs.append(conf)
            cooperation.export_labels(configs[0],'dwpose-l-384');packet=Path(configs[0]['workspace'])/'exchange/outgoing/dwpose-l-384.pose69.sqlite'
            merged=cooperation.import_labels(configs[1],packet);assert merged['new_rows']==2 and not merged['teacher_complete']
            again=cooperation.import_labels(configs[1],packet);assert again['new_rows']==0 and again['identical_existing_rows']==2
        __import__('gc').collect()
    return {'portable_partial_exchange':'passed','repeat_import_preserves_labels':'passed','ordered_prefetch':'passed','exact_rgb_pixels':'passed','metadata_rows_with_checkpoints':4096,
        'failed_source_does_not_abort_other_images':'passed','teacher_and_student_overflow_bypass':'passed',
        'model_loaded':False,'external_network_used':False}

def apply():
    if not (ROOT/'train.py').is_file():raise RuntimeError('Extract the patch beside train.py in the pose69-training directory')
    config_file=ROOT/'config.json';config_raw=config_file.read_bytes();config=json.loads(config_raw.decode('utf-8-sig'));work=Path(config.get('workspace','work'))
    if not work.is_absolute():work=ROOT/work
    package=ROOT/'_five_teacher_patch';manifest=json.loads((package/'manifest.json').read_text(encoding='utf-8'));backup_root=ROOT/'_patch_backups'
    if not backup_root.resolve().is_relative_to(ROOT.resolve()):raise RuntimeError('Backup path leaves the program directory')
    allowed={'code/pose69train/teachers.py','code/pose69train/teacher_io.py','code/pose69train/cli.py','code/pose69train/cooperation.py',
        'code/pose69train/storage.py','code/pose69train/image_cache.py','code/pose69train/teacher_protocol.py','teacher_coop.py',
        'label_full_teachers.sh','label_common_teachers.sh','cloud/full_training_check.py','cloud/download_teacher.py','schemas/teacher_plan.json','schemas/teacher_plan_v0_2_legacy.json'}
    if {r['path'] for r in manifest['files']}!=allowed:raise RuntimeError('Unexpected patch targets')
    backup_root.mkdir(exist_ok=True)
    with workspace_lock(work):
        before=database_snapshot(work);changes=[];already=True
        for item in manifest['files']:
            target=(ROOT/item['path']).resolve();payload=(package/'payload'/item['path']).resolve()
            if not target.is_relative_to(ROOT.resolve()) or not payload.is_relative_to(package.resolve()):raise RuntimeError('Unsafe patch path')
            new=payload.read_bytes();old=target.read_bytes() if target.exists() else None
            if sha(new)!=item['sha256']:raise RuntimeError('Patch payload checksum failed: '+item['path'])
            if target.suffix=='.py':compile(new.decode('utf-8-sig'),str(target),'exec')
            if target.suffix=='.json':json.loads(new.decode('utf-8-sig'))
            if old is not None and sha(old)==item['sha256']:continue
            if (sha(old) if old is not None else None) not in item['accepted_before_sha256']:raise RuntimeError('Unrecognized custom source; nothing changed: '+item['path'])
            changes.append((item,target,old,new));already=False
        if already:
            result=self_test(backup_root);migration=migrate(config,work)
            print('FIVE TEACHER PATCH ALREADY APPLIED; SELF-TEST PASSED',json.dumps(result),flush=True);print('Bank migration:',json.dumps(migration),flush=True);return 0
        for n in range(1,10000):
            backup=backup_root/f'{PATCH_ID}_{n:03d}'
            try:backup.mkdir();break
            except FileExistsError:continue
        for item,target,old,new in changes:
            if old is not None:
                p=backup/item['path'];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(old)
        installed=[];data_migrated=False
        try:
            for item,target,old,new in changes:
                target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.cooperation-writing');tmp.write_bytes(new);os.replace(tmp,target);installed.append((target,old))
            test=self_test(backup_root);after=database_snapshot(work)
            if before!=after or config_file.read_bytes()!=config_raw:raise RuntimeError('Original label identity or configuration changed during source self-test')
            migration=migrate(config,work);data_migrated=True
        except BaseException:
            if not data_migrated:
                for target,old in reversed(installed):
                    if old is None:target.unlink()
                    else:
                        tmp=target.with_name(target.name+'.cooperation-writing');tmp.write_bytes(old);os.replace(tmp,target)
            raise
        receipt={'date':'2026-11-15','patch_id':PATCH_ID,'files':[{'path':r['path'],'before_sha256':sha(old) if old else None,'after_sha256':sha(new)} for r,t,old,new in changes],
            'database_before':before,'database_after':after,'self_test':test,'environment_changed':False,'configuration_changed':False,
            'teacher_mapping_changed':True,'weights_changed':False,'old_rows_archived_before_migration':True,'migration':migration,
            'database_after_migration':database_snapshot(work),'model_batch_size':1,'models_parallel':1}
        save(backup/'receipt.json',receipt)
        print('FIVE TEACHER PATCH APPLIED; SELF-TEST PASSED',flush=True);print('Original label counts:',json.dumps(before.get('labels',{})),flush=True)
        print('Bank migration:',json.dumps(migration),flush=True)
        print('Source backup:',str(backup.relative_to(ROOT)),flush=True)
        print('Resume an active teacher ID with teacher_coop.py using the existing environment.',flush=True)
    return 0
def migrate(config,work):
    if not (work/'data/index.sqlite').exists():return {'no_existing_index':True}
    from pose69train.data import Index
    from pose69train.teacher_protocol import ensure_bank
    chosen=dict(config);chosen['workspace']=str(work.resolve());index=Index(chosen)
    try:return ensure_bank(index,chosen) or {'already_current':True}
    finally:index.close()

if __name__=='__main__':
    try:raise SystemExit(apply())
    except Exception as error:print('FIVE TEACHER PATCH FAILED:',type(error).__name__,str(error),file=sys.stderr);raise SystemExit(1)
