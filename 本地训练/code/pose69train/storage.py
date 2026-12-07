"""Bounded reconstructible cache; trained artifacts are never LRU eviction targets."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib,http.client,io,os,shutil,threading,time,urllib.request,urllib.error
from pathlib import Path
from PIL import Image
from .common import db_connect,sha,workspace,exclusive
from .image_cache import decode_rgb,cache_png,load_image_bindings,expected_image_sha,image_uri_key
from .image_transport import ImageDigestMismatch,verify_digest,read_complete_response
from .local_images import local_image_path,resolve_local_images

PINNED=set()

class Budget:
    def __init__(self,config):
        self.config=config;self.root=Path(config['workspace']);self.cache=self.root/'cache';self.cache.mkdir(exist_ok=True)
        self.limit=int(config['workspace_limit_gib']*1024**3);self.reserve_free=int(config.get('minimum_free_gib',2)*1024**3)
        self.db_path=self.root/'cache.sqlite';self.lock=threading.RLock();self.pinned=PINNED
        with db_connect(self.db_path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY,path TEXT,kind TEXT,size INTEGER,ticket INTEGER,raw_sha TEXT,state TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS origins (key TEXT PRIMARY KEY,raw_sha TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS counters (id INTEGER PRIMARY KEY,value INTEGER)')
            db.execute('INSERT OR IGNORE INTO counters VALUES (1,0)')
    def noncache_bytes(self):
        total=0;seen=set();pending=[self.root];cache=os.path.normcase(str(self.cache.resolve()))
        while pending:
            base=pending.pop()
            with os.scandir(base) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if os.path.normcase(str(Path(entry.path).resolve()))!=cache:pending.append(entry.path)
                            continue
                        if not entry.is_file():continue
                        info=entry.stat()
                        # Directory enumeration already supplies file sizes on Windows.
                        # Query IDs for large files and model artifacts to count their hardlinks once.
                        if not info.st_ino and (info.st_size>=16*1024**2 or Path(entry.name).suffix in ('.pt','.safetensors','.onnx')):
                            info=os.stat(entry.path)
                        identity=(info.st_dev,info.st_ino) if info.st_ino else entry.path
                        if identity not in seen:total+=info.st_size;seen.add(identity)
                    except FileNotFoundError:pass
        return total
    def cache_bytes(self,db,kind=None):
        sql='SELECT COALESCE(SUM(size),0) FROM cache'+(' WHERE kind=?' if kind else '')
        return int(db.execute(sql,(kind,) if kind else ()).fetchone()[0])
    def usage(self):
        with db_connect(self.db_path) as db:c=self.cache_bytes(db)
        return {'managed_bytes':self.noncache_bytes()+c,'limit_bytes':self.limit,'cache_reserved_bytes':c,
                'filesystem_free_bytes':shutil.disk_usage(self.root).free}
    def _remove(self,db,row):
        p=(self.root/row['path']).resolve()
        if not p.is_relative_to(self.cache.resolve()):raise RuntimeError('Cache ledger path is unsafe')
        if p.exists():p.unlink()
        writing=p.with_name(p.name+'.partial')
        if writing.exists():writing.unlink()
        db.execute('DELETE FROM cache WHERE key=?',(row['key'],))
    def ensure(self,extra=0,kind=None,exclude=None):
        with self.lock,exclusive(self.root/'locks/disk.lock'),db_connect(self.db_path) as db:
            field={'image':'image_cache_gib','feature':'feature_cache_gib','teacher':'teacher_cache_gib'}.get(kind,'teacher_cache_gib')
            kind_limit=int(self.config.get(field,6 if kind=='image' else 4 if kind=='feature' else 24)*1024**3)
            while True:
                total=self.noncache_bytes()+self.cache_bytes(db)
                disk=shutil.disk_usage(self.root).free
                category=self.cache_bytes(db,kind) if kind else 0
                if total+extra<=self.limit and disk>=extra+self.reserve_free and (not kind or category+extra<=kind_limit):break
                candidates=db.execute('SELECT * FROM cache ORDER BY ticket').fetchall()
                row=next((r for r in candidates if r['key'] not in self.pinned and r['key']!=exclude and
                          (not kind or category+extra<=kind_limit or r['kind']==kind)),None)
                if row is None:raise RuntimeError('Disk budget cannot reserve this write. Download/archive artifacts or increase the explicit budget; trained weights were not deleted.')
                self._remove(db,row);db.commit()
    def reserve_cache(self,key,path,kind,size):
        with self.lock:
            with db_connect(self.db_path) as db:old=db.execute('SELECT size FROM cache WHERE key=?',(key,)).fetchone()
            self.ensure(max(0,size-(old[0] if old else 0)),kind,key)
            with db_connect(self.db_path) as db:
                db.execute('UPDATE counters SET value=value+1 WHERE id=1');ticket=db.execute('SELECT value FROM counters WHERE id=1').fetchone()[0]
                db.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?)',(key,str(Path(path).relative_to(self.root)),kind,size,ticket,None,'partial'))
    def touch(self,key,raw_sha=None):
        with db_connect(self.db_path) as db:
            db.execute('UPDATE counters SET value=value+1 WHERE id=1');n=db.execute('SELECT value FROM counters WHERE id=1').fetchone()[0]
            db.execute('UPDATE cache SET ticket=?,raw_sha=COALESCE(?,raw_sha),state=? WHERE key=?',(n,raw_sha,'ready',key))
    @contextmanager
    def pin(self,key):
        self.pinned.add(key)
        try:yield
        finally:self.pinned.discard(key)
    def cleanup(self,kind):
        with self.lock,db_connect(self.db_path) as db:
            for row in db.execute('SELECT * FROM cache WHERE kind IN (?,?)',(kind,'validation_image' if kind=='image' else kind)).fetchall():
                if row['key'] not in self.pinned:self._remove(db,row)

_KEY_LOCKS={};_MUTEX=threading.Lock()
def key_lock(key):
    with _MUTEX:return _KEY_LOCKS.setdefault(key,threading.Lock())

def scrub_image(raw):
    """Re-encode decoded pixels without optional source metadata."""
    converted=decode_rgb(raw)
    with io.BytesIO() as output:
        converted.save(output,format='PNG')
        return output.getvalue()

class ImageStore:
    def __init__(self,budget):
        self.budget=budget;self.image_bindings=load_image_bindings(budget.root)
        self.local_images_root,self.local_only=resolve_local_images(budget.config)
    def get(self,uri,expected_sha=None):
        expected_sha=expected_image_sha(self.image_bindings,uri,expected_sha)
        if not uri.startswith(('http://','https://')):
            path=Path(uri)
            raw=path.read_bytes()
            actual=hashlib.sha256(raw).hexdigest();key=hashlib.sha256(str(path.resolve()).encode()).hexdigest()
            if expected_sha and actual!=expected_sha:raise ValueError('Local source image digest changed')
            with db_connect(self.budget.db_path) as db:
                first=db.execute('SELECT raw_sha FROM origins WHERE key=?',(key,)).fetchone()
                if first and first[0]!=actual:raise ValueError('Local source image changed since first use')
                db.execute('INSERT OR IGNORE INTO origins VALUES (?,?)',(key,actual))
            with Image.open(io.BytesIO(raw)) as image:
                if int(image.getexif().get(274,1))!=1:raise ValueError('Normalize image orientation and labels before training')
                prepared=image.convert('RGB');prepared.info.clear();return prepared.copy()
        key=image_uri_key(uri)
        if self.local_images_root is not None:
            mirror=local_image_path(self.local_images_root,uri,key)
            if mirror.is_file():
                raw=mirror.read_bytes();actual=hashlib.sha256(raw).hexdigest()
                if expected_sha and actual!=expected_sha:raise ValueError('Local mirror image digest mismatch')
                with db_connect(self.budget.db_path) as db:
                    first=db.execute('SELECT raw_sha FROM origins WHERE key=?',(key,)).fetchone()
                    if first and first[0]!=actual:raise ValueError('Local mirror image changed since first use')
                    db.execute('INSERT OR IGNORE INTO origins VALUES (?,?)',(key,actual))
                return decode_rgb(raw)
            if self.local_only:
                raise FileNotFoundError('Required image missing from local disk mirror: '+mirror.name+'; uri_sha256='+key)
        path=self.budget.cache/'images'/key[:2]/(key+'.png')
        with key_lock(key),self.budget.pin(key):
            if path.exists():
                if expected_sha:
                    with db_connect(self.budget.db_path) as db:origin=db.execute('SELECT raw_sha FROM origins WHERE key=?',(key,)).fetchone()
                    if not origin or origin[0]!=expected_sha:raise ValueError('Cached source digest does not match manifest')
                self.budget.touch(key)
                with Image.open(path) as image:return image.convert('RGB').copy()
            path.parent.mkdir(parents=True,exist_ok=True)
            limit=int(self.budget.config.get('max_image_mebibytes',32)*1024**2)
            # Reserve an upper bound while data is in flight, then shrink to the prepared bytes.
            self.budget.reserve_cache(key,path,'image',limit)
            with self.budget.pin(key):
                with db_connect(self.budget.db_path) as db:first=db.execute('SELECT raw_sha FROM origins WHERE key=?',(key,)).fetchone()
                if first and expected_sha and first[0]!=expected_sha:raise ValueError('Existing source binding conflicts with fixed image identity')
                trusted=expected_sha or (first[0] if first else None)
                error=None
                for attempt in range(5):
                    try:
                        request=urllib.request.Request(uri,headers={'User-Agent':'pose69-stream','Accept-Encoding':'identity'})
                        with urllib.request.urlopen(request,timeout=45) as response:raw=read_complete_response(response,limit)
                        verify_digest(uri,raw,trusted)
                        break
                    except (OSError,urllib.error.URLError,http.client.HTTPException,ImageDigestMismatch) as exc:
                        error=exc
                        if isinstance(exc,ImageDigestMismatch):
                            if attempt>=2:self.budget.reserve_cache(key,path,'image',0);raise
                            time.sleep(.25*(attempt+1));continue
                        if attempt==4:raise RuntimeError('Source image unavailable after retries') from exc
                        time.sleep(min(2**attempt,8))
                actual=hashlib.sha256(raw).hexdigest()
                if expected_sha and actual!=expected_sha:raise ValueError('Remote image digest mismatch')
                image=decode_rgb(raw)
                with db_connect(self.budget.db_path) as db:
                    first=db.execute('SELECT raw_sha FROM origins WHERE key=?',(key,)).fetchone()
                    if first and first[0]!=actual:raise ValueError('Remote image changed since first use')
                    db.execute('INSERT OR IGNORE INTO origins VALUES (?,?)',(key,actual))
                prepared=cache_png(image,limit)
                if prepared is None:
                    self.budget.reserve_cache(key,path,'image',0)
                    return image
                temporary=path.with_name(path.name+'.partial');temporary.write_bytes(prepared);os.replace(temporary,path)
                self.budget.reserve_cache(key,path,'image',len(prepared));self.budget.touch(key,actual)
                with Image.open(path) as image:return image.convert('RGB').copy()

def atomic_file(budget,path,size_estimate,writer):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.writing')
    budget.ensure(int(size_estimate))
    try:
        writer(tmp)
        if tmp.stat().st_size>size_estimate:
            budget.ensure(0)
            if budget.usage()['managed_bytes']>budget.limit:raise RuntimeError('Write exceeded reserved disk budget')
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()
