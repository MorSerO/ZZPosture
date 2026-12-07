"""Standalone metadata-cursor fix. Run beside train.py using the existing environment."""
from __future__ import annotations
import hashlib,json,os,sqlite3,sys,tempfile
from contextlib import contextmanager
from pathlib import Path

PATCH_ID='teacher-db-lock-001'
ROOT=Path(__file__).resolve().parent
OLD='''        def records():
            for bucket in buckets:
                sql='SELECT payload FROM samples WHERE role=? AND bucket=?'+(' AND gt>0' if gt else '')+' ORDER BY id'
                for row in self.db.execute(sql,(role,bucket)):yield json.loads(row[0])
'''
NEW='''        def records():
            for bucket in buckets:
                after=None
                while True:
                    sql='SELECT id,payload FROM samples WHERE role=? AND bucket=?'+(' AND gt>0' if gt else '')
                    params=[role,bucket]
                    if after is not None:sql+=' AND id>?';params.append(after)
                    cursor=self.db.execute(sql+' ORDER BY id LIMIT 256',params)
                    try:chunk=cursor.fetchall()
                    finally:cursor.close()
                    if not chunk:break
                    after=chunk[-1][0]
                    # No SQLite read cursor remains open while the caller writes labels.
                    for item in chunk:yield json.loads(item[1])
'''

def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,value):path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:raise RuntimeError('A task still owns this workspace. Wait for it to exit; this patch does not stop processes.') from error
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

def snapshot_database(work):
    path=work/'data/index.sqlite'
    if not path.exists():return {'database_present':False}
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=10)
    try:
        db.execute('PRAGMA query_only=ON')
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        result={'database_present':True}
        if 'metadata' in tables:
            row=db.execute('SELECT value FROM metadata WHERE key=?',('fingerprint',)).fetchone();result['dataset_fingerprint']=row[0] if row else None
        if 'pseudo' in tables:
            result['saved_labels']={str(r[0]):r[1] for r in db.execute('SELECT teacher,COUNT(*) FROM pseudo GROUP BY teacher')}
        if 'teacher_runs' in tables:result['teacher_runs']=[list(r) for r in db.execute('SELECT * FROM teacher_runs ORDER BY teacher')]
        return result
    finally:db.close()

def self_test(backup_root):
    sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT/'code'))
    from pose69train.data import Index
    with tempfile.TemporaryDirectory(prefix='sqlite_probe_',dir=backup_root) as name:
        folder=Path(name);assert folder.resolve().is_relative_to(backup_root.resolve())
        db=sqlite3.connect(folder/'probe.sqlite');db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE samples(id TEXT PRIMARY KEY,role TEXT,bucket INTEGER,gt INTEGER,payload TEXT)')
        db.execute('CREATE TABLE labels(id TEXT PRIMARY KEY)')
        db.executemany('INSERT INTO samples VALUES (?,?,?,?,?)',[(str(n),'train',n%256,0,json.dumps({'sample_id':str(n)})) for n in range(4096)]);db.commit()
        index=Index.__new__(Index);index.db=db;iterator=index.rows('train',shuffle=False)
        try:
            for n,row in enumerate(iterator,1):
                db.execute('INSERT INTO labels VALUES (?)',(row['sample_id'],))
                if n%100==0:db.commit();db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
            db.commit();db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
            assert db.execute('SELECT COUNT(*) FROM labels').fetchone()[0]==4096
        finally:iterator.close();db.close()
    return {'rows':4096,'periodic_commits_and_checkpoints':'passed','model_loaded':False}

def apply():
    require=(ROOT/'train.py').is_file() and (ROOT/'code/pose69train/data.py').is_file()
    if not require:raise RuntimeError('Put this single file in the pose69-training directory beside train.py, then run it again.')
    config=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'));work=Path(config.get('workspace','work'))
    if not work.is_absolute():work=ROOT/work
    target=(ROOT/'code/pose69train/data.py').resolve()
    if not target.is_relative_to((ROOT/'code').resolve()):raise RuntimeError('Code path leaves the program directory')
    backup_root=ROOT/'_patch_backups';backup_root.mkdir(exist_ok=True)
    with lock(work/'locks/gpu.lock'):
        before=snapshot_database(work);raw=target.read_bytes();text=raw.decode('utf-8-sig').replace('\r\n','\n')
        if NEW in text:
            result=self_test(backup_root);print('PATCH ALREADY APPLIED; SELF-TEST PASSED',json.dumps(result));return 0
        if text.count(OLD)!=1:raise RuntimeError('This source block differs from the supported version. Nothing changed; preserve the file for review.')
        changed=text.replace(OLD,NEW,1);compile(changed,str(target),'exec')
        newline='\r\n' if b'\r\n' in raw else '\n';new_raw=changed.replace('\n',newline).encode('utf-8')
        if raw.startswith(b'\xef\xbb\xbf'):new_raw=b'\xef\xbb\xbf'+new_raw
        for n in range(1,10000):
            backup=backup_root/f'{PATCH_ID}_{n:03d}'
            try:backup.mkdir();break
            except FileExistsError:continue
        (backup/'data.py.before').write_bytes(raw)
        temporary=target.with_name('data.py.patch-writing')
        try:
            temporary.write_bytes(new_raw);os.replace(temporary,target)
            test=self_test(backup_root);after=snapshot_database(work)
            if before!=after:raise RuntimeError('Database metadata changed during patch verification')
        except BaseException:
            temporary.write_bytes(raw);os.replace(temporary,target);raise
        finally:
            if temporary.exists():temporary.unlink()
        receipt={'date':'2026-11-13','patch_id':PATCH_ID,'old_sha256':sha(raw),'new_sha256':sha(new_raw),
          'file':'code/pose69train/data.py','database_before':before,'database_after':after,'self_test':test,
          'environment_modified':False,'weights_modified':False,'labels_deleted':False,'sample_order_changed':False}
        save(backup/'receipt.json',receipt)
        print('PATCH APPLIED; SELF-TEST PASSED',flush=True)
        print('Code backup:',str(backup.relative_to(ROOT)),flush=True)
        print('Preserved label counts:',json.dumps(before.get('saved_labels',{})),flush=True)
        print('No environment install is required. Re-run the same teacher-label command.',flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(apply())
    except Exception as error:print('PATCH FAILED:',type(error).__name__,str(error),file=sys.stderr);raise SystemExit(1)
