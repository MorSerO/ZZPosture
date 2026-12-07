from __future__ import annotations
from contextlib import contextmanager
from datetime import date
import hashlib,json,os,re,sqlite3,sys,time
from pathlib import Path

ROOT=Path(os.environ.get('POSE69_ROOT',str(Path(__file__).resolve().parents[2]))).resolve()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def canonical(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.writing')
    tmp.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'));os.replace(tmp,path)
def clean(value):
    value=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',str(value)).replace('\x00','')
    value=re.sub(r'https?://\S+','[source]',value)
    value=re.sub(r'\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?','[runtime]',value)
    return value.rstrip()
class Log:
    def __init__(self,path=None):self.path=Path(path) if path else None;self.start=time.perf_counter()
    def __call__(self,message,**values):
        line=f'[{time.perf_counter()-self.start:9.1f}s] '+clean(message)
        if values:line+=' '+json.dumps(values,ensure_ascii=False,allow_nan=False)
        print(line,flush=True)
        if self.path:
            with self.path.open('a',encoding='utf-8') as f:f.write(line+'\n')
class ClosingConnection(sqlite3.Connection):
    def __exit__(self,*args):
        try:return super().__exit__(*args)
        finally:self.close()
def db_connect(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=120,factory=ClosingConnection);db.row_factory=sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL');db.execute('PRAGMA wal_autocheckpoint=100')
    return db
def configuration(path=None):
    config=read(path or ROOT/'config.json')
    base=Path(config.get('workspace','work'))
    if not base.is_absolute():base=ROOT/base
    config['workspace']=str(base.resolve());base.mkdir(parents=True,exist_ok=True)
    if config['workspace_limit_gib']<1:raise ValueError('Invalid workspace limit')
    return config
def workspace(config,*parts):
    base=Path(config['workspace']).resolve();out=base.joinpath(*parts).resolve()
    if not out.is_relative_to(base):raise ValueError('Managed path leaves workspace')
    return out
def artifact_root(config,model,tiny=False):return workspace(config,'artifacts','_test' if tiny else model,model if tiny else '')
def new_run(config,model,stage,tiny=False):
    base=workspace(config,'runs','_test' if tiny else model);base.mkdir(parents=True,exist_ok=True)
    for n in range(1,100000):
        p=base/f'{date.today().isoformat()}_{model}_{stage}_{n:03d}'
        try:p.mkdir();return p
        except FileExistsError:pass
    raise RuntimeError('No free run identifier')
@contextmanager
def exclusive(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        f.seek(0);f.write(b'0');f.flush();f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:raise RuntimeError('Another process owns this workspace operation') from error
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
