"""Bounded teacher input prefetch with accounted write credits and exact RGB pixels."""
from __future__ import annotations
from collections import OrderedDict,deque
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor,TimeoutError as FutureTimeout
import hashlib,http.client,io,itertools,json,os,shutil,socket,sqlite3,ssl,threading,time,urllib.error,urllib.parse,urllib.request
from pathlib import Path
from PIL import Image
from .common import db_connect,exclusive
from .storage import Budget,key_lock
from .image_cache import decode_rgb,cache_png,load_image_bindings,expected_image_sha
from .image_transport import ImageDigestMismatch,verify_digest,read_complete_response

class CacheSpaceError(RuntimeError):
    pass


class TeacherBudget(Budget):
    """Reserve a visible cache-ledger credit; never bypass the global disk budget."""
    def __init__(self,config,*,owner='teacher'):
        super().__init__(config)
        self.owner=owner
        self.connection=sqlite3.connect(self.db_path,timeout=120,check_same_thread=False,isolation_level=None)
        self.connection.row_factory=sqlite3.Row;self.connection.execute('PRAGMA synchronous=NORMAL')
        self.connection.execute('PRAGMA wal_autocheckpoint=100')
        self.connection.execute('CREATE INDEX IF NOT EXISTS cache_lru_ticket ON cache(ticket)')
        self.window_key='reservation:'+owner+'-images';self.window_path=self.cache/'reservations'/(owner+'-images')
        self.head_key='reservation:'+owner+'-labels';self.head_path=self.cache/'reservations'/(owner+'-labels')
        self.validation_key='reservation:student-validation'
        self.validation_path=self.cache/'reservations/student-validation'
        self.held_keys=(self.window_key,self.head_key,self.validation_key) if owner=='student' else (self.window_key,self.head_key)
        self.window_bytes=min(128*1024**2,max(1,self.limit//8),max(1,int(config.get('image_cache_gib',6)*1024**3)//4))
        self.headroom=min(16*1024**2,max(64*1024,self.limit//64))
        self.growth=0;self.last_check=time.perf_counter();self.metrics={'space_scans':0,'space_scan_s':0.,'cache_evictions':0}
        with self.lock:
            self.connection.executemany('DELETE FROM cache WHERE key=?',[(key,) for key in self.held_keys]);self.pinned.update(self.held_keys)
    def _one(self,sql,params=()):
        cur=self.connection.execute(sql,params)
        try:return cur.fetchone()
        finally:cur.close()
    def _all(self,sql,params=()):
        cur=self.connection.execute(sql,params)
        try:return cur.fetchall()
        finally:cur.close()
    def _ticket(self):
        self.connection.execute('UPDATE counters SET value=value+1 WHERE id=1')
        return self._one('SELECT value FROM counters WHERE id=1')[0]
    def noncache_bytes(self):
        start=time.perf_counter();value=super().noncache_bytes()
        self.metrics['space_scans']+=1;self.metrics['space_scan_s']+=time.perf_counter()-start;return value
    def _unwritten(self,row):
        if row['state']!='partial':return 0
        path=(self.root/row['path']).resolve()
        if not path.is_relative_to(self.cache.resolve()):raise RuntimeError('Unsafe cache reservation path')
        actual=0
        for p in (path,path.with_name(path.name+'.partial')):
            try:actual+=p.stat().st_size
            except FileNotFoundError:pass
        return max(0,row['size']-actual)
    def _unwritten_reservations(self):return sum(self._unwritten(row) for row in self._all("SELECT * FROM cache WHERE state='partial'"))
    def ensure(self,extra=0,kind=None,exclude=None):
        with self.lock,exclusive(self.root/'locks/disk.lock'):
            # Only cache files change inside this eviction loop: scan immutable data once.
            noncache=self.noncache_bytes();field={'image':'image_cache_gib','validation_image':'validation_cache_gib','feature':'feature_cache_gib','teacher':'teacher_cache_gib'}.get(kind,'teacher_cache_gib')
            default={'image':6,'validation_image':2,'feature':4}.get(kind,24)
            kind_limit=int(self.config.get(field,default)*1024**3)
            totals={r[0]:r[1] for r in self._all('SELECT kind,SUM(size) FROM cache GROUP BY kind')}
            cache_total=sum(totals.values());pending=self._unwritten_reservations();after=-1;last_mode=None
            while True:
                total=noncache+cache_total;category=totals.get(kind,0) if kind else 0;disk=shutil.disk_usage(self.root).free
                if total+extra<=self.limit and disk>=extra+pending+self.reserve_free and (not kind or category+extra<=kind_limit):return
                mode=kind if kind and category+extra>kind_limit else None
                if mode!=last_mode:after=-1;last_mode=mode
                query='SELECT * FROM cache WHERE ticket>?'+(' AND kind=?' if mode else '')+' ORDER BY ticket LIMIT 256'
                rows=self._all(query,(after,mode) if mode else (after,))
                if not rows:raise CacheSpaceError('Disk budget cannot reserve this write. Trained weights were not deleted.')
                for row in rows:
                    after=row['ticket']
                    if row['key'] in self.pinned or row['key']==exclude:continue
                    pending=max(0,pending-self._unwritten(row));self._remove(self.connection,row);self.metrics['cache_evictions']+=1
                    cache_total-=row['size'];totals[row['kind']]-=row['size']
                    total=noncache+cache_total;category=totals.get(kind,0) if kind else 0;disk=shutil.disk_usage(self.root).free
                    if total+extra<=self.limit and disk>=extra+pending+self.reserve_free and (not kind or category+extra<=kind_limit):return
                    if mode and category+extra<=kind_limit:break
    def _window(self,key=None):
        row=self._one('SELECT size FROM cache WHERE key=?',(key or self.window_key,));return row[0] if row else 0
    def prime(self):
        with self.lock:
            if self._one('SELECT 1 FROM cache WHERE key=?',(self.head_key,)):return
            self.ensure(self.headroom,exclude=self.head_key)
            self.connection.execute('INSERT INTO cache VALUES (?,?,?,?,?,?,?)',
                (self.head_key,str(self.head_path.relative_to(self.root)),'reservation',self.headroom,self._ticket(),None,'partial'))
    def _refill(self,needed,kind,key,path):
        if self.owner=='teacher':self.prime()
        current=self._window(key);target=max(self.window_bytes,needed)
        try:self.ensure(max(0,target-current),kind,key)
        except CacheSpaceError:
            if self.owner!='student' or target==needed:raise
            target=needed;self.ensure(max(0,target-current),kind,key)
        self.connection.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?)',
            (key,str(path.relative_to(self.root)),kind,target,self._ticket(),None,'partial'))
        self.growth=0;self.last_check=time.perf_counter()
    def reserve_cache(self,key,path,kind,size):
        if kind not in ('image','validation_image'):return super().reserve_cache(key,path,kind,size)
        window_key=self.validation_key if kind=='validation_image' else self.window_key
        window_path=self.validation_path if kind=='validation_image' else self.window_path
        with self.lock:
            old=self._one('SELECT size,kind FROM cache WHERE key=?',(key,));delta=int(size)-(old[0] if old and old[1]==kind else 0)
            if delta>0:
                if self._window(window_key)<delta:self._refill(delta,kind,window_key,window_path)
            credit=min(self.window_bytes,max(0,self._window(window_key)-delta))
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                self.connection.execute('UPDATE cache SET size=? WHERE key=?',(credit,window_key))
                self.connection.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?)',
                    (key,str(Path(path).relative_to(self.root)),kind,int(size),self._ticket(),None,'partial'))
                self.connection.execute('COMMIT')
            except BaseException:self.connection.execute('ROLLBACK');raise
    def touch(self,key,raw_sha=None):
        with self.lock:self.connection.execute('UPDATE cache SET ticket=?,raw_sha=COALESCE(?,raw_sha),state=? WHERE key=?',(self._ticket(),raw_sha,'ready',key))
    def origin(self,key,actual=None,expected=None):
        with self.lock:
            row=self._one('SELECT raw_sha FROM origins WHERE key=?',(key,));saved=row[0] if row else None
            if expected and (actual or saved)!=expected:raise ValueError('Source image digest mismatch; uri_sha256='+key+'; expected_sha256='+str(expected)+'; received_or_saved_sha256='+str(actual or saved))
            if saved and actual and saved!=actual:raise ValueError('Source image changed since first use; uri_sha256='+key+'; saved_sha256='+saved+'; received_sha256='+actual)
            if actual and not saved:self.connection.execute('INSERT INTO origins VALUES (?,?)',(key,actual))
            return saved
    @contextmanager
    def pin(self,key):
        with self.lock:self.pinned.add(key)
        try:yield
        finally:
            with self.lock:self.pinned.discard(key)
    def note_label_write(self,bytes_count):
        with self.lock:self.growth+=8*(int(bytes_count)+512)
    def tick(self,force=False):
        with self.lock:
            if force or self.growth>=self.headroom//2 or time.perf_counter()-self.last_check>=30:
                self.ensure(0);self.growth=0;self.last_check=time.perf_counter()
    def snapshot(self):
        with self.lock:return dict(self.metrics)
    def close(self):
        with self.lock:
            if self.connection is not None:
                self.connection.executemany('DELETE FROM cache WHERE key=?',[(key,) for key in self.held_keys]);self.connection.close();self.connection=None
            self.pinned.difference_update(self.held_keys)

class SourceUnavailable(RuntimeError):
    """A recoverable fetch failure; never stores a URL or server response body."""
    def __init__(self,url,status=None,kind='network',attempts=1,details_extra=None):
        self.uri_sha256=hashlib.sha256(url.encode()).hexdigest();self.status=status;self.kind=kind;self.attempts=attempts
        self.details_extra=details_extra or {}
        self.retryable=status is None or status in (408,425,429) or 500<=status<=599
        super().__init__('Source image unavailable: '+('HTTP '+str(status) if status else kind)+'; attempts='+str(attempts)+'; uri_sha256='+self.uri_sha256)
    def details(self):
        return {'uri_sha256':self.uri_sha256,'http_status':self.status,'error_kind':self.kind,'http_attempts':self.attempts,'retryable':self.retryable,**self.details_extra}

class ImageStatusError(OSError):
    def __init__(self,status,retry_after=None):
        self.status=int(status);self.retry_after=retry_after;super().__init__('Image HTTP status '+str(status))

class ImageHTTP:
    def __init__(self,stop,add):
        self.stop=stop;self.add=add;self.local=threading.local();self.lock=threading.Lock();self.connections=set()
        self.proxies=urllib.request.getproxies();self.context=ssl.create_default_context()
    def fetch(self,url,limit,expected_sha=None):
        for attempt in range(5):
            if self.stop.is_set():raise InterruptedError('Teacher input stopped')
            try:return verify_digest(url,self._fetch(url,limit),expected_sha)
            except (OSError,http.client.HTTPException,ImageDigestMismatch) as error:
                if self.stop.is_set():raise InterruptedError('Teacher input stopped')
                status=error.code if isinstance(error,urllib.error.HTTPError) else getattr(error,'status',None)
                is_digest=isinstance(error,ImageDigestMismatch)
                kind='image_digest_mismatch' if is_digest else 'http' if status else type(error).__name__
                failure=SourceUnavailable(url,status,kind,attempt+1,error.details() if is_digest else None)
                retry_after=error.headers.get('Retry-After') if isinstance(error,urllib.error.HTTPError) else getattr(error,'retry_after',None)
                if isinstance(error,urllib.error.HTTPError):error.close()
                if attempt==4 or (is_digest and attempt>=2) or not failure.retryable:raise failure from None
                if is_digest:
                    self.drop_connection(url);self.add(image_digest_retries=1);self.stop.wait(.25*(attempt+1));continue
                delay=min(2**attempt,8)
                # Accept delta seconds only; response headers are never persisted.
                if retry_after and str(retry_after).strip().isdigit():delay=max(delay,min(60,int(retry_after)))
                self.add(http_retries=1);self.stop.wait(delay)
    def _fetch(self,url,limit):
        for redirect in range(6):
            parsed=urllib.parse.urlsplit(url);scheme=parsed.scheme.lower();host=parsed.hostname
            if scheme not in ('http','https') or not host:raise ValueError('Unsupported image URL')
            self.add(http_requests=1)
            if (self.proxies.get(scheme) or self.proxies.get('all')) and not urllib.request.proxy_bypass(host):
                with urllib.request.urlopen(urllib.request.Request(url,headers={'Accept-Encoding':'identity','User-Agent':'pose69-stream'}),timeout=45) as response:raw=read_complete_response(response,limit)
                self.add(proxy_fallback_requests=1,source_bytes=len(raw));return raw
            if not hasattr(self.local,'pool'):self.local.pool={}
            key=(scheme,host,parsed.port);connection=self.local.pool.get(key)
            if connection is None:
                connection=http.client.HTTPSConnection(host,parsed.port,timeout=45,context=self.context) if scheme=='https' else http.client.HTTPConnection(host,parsed.port,timeout=45)
                self.local.pool[key]=connection
                with self.lock:self.connections.add(connection)
                self.add(http_connections=1)
            path=urllib.parse.urlunsplit(('','',parsed.path or '/',parsed.query,''))
            try:
                connection.request('GET',path,headers={'Accept-Encoding':'identity','User-Agent':'pose69-stream','Connection':'keep-alive'})
                response=connection.getresponse()
                if response.status in (301,302,303,307,308):
                    location=response.getheader('Location');response.close();connection.close();self.local.pool.pop(key,None)
                    with self.lock:self.connections.discard(connection)
                    if not location:raise ValueError('Image redirect has no destination')
                    url=urllib.parse.urljoin(url,location);continue
                if response.status>=400:raise ImageStatusError(response.status,response.getheader('Retry-After'))
                raw=read_complete_response(response,limit)
                if response.will_close:
                    connection.close();self.local.pool.pop(key,None)
                    with self.lock:self.connections.discard(connection)
                if len(raw)>limit:raise ValueError('Image exceeds configured byte limit')
                self.add(source_bytes=len(raw));return raw
            except BaseException:
                connection.close();self.local.pool.pop(key,None)
                with self.lock:self.connections.discard(connection)
                raise
        raise ValueError('Too many image redirects')
    def drop_connection(self,url):
        parsed=urllib.parse.urlsplit(url);key=(parsed.scheme.lower(),parsed.hostname,parsed.port)
        connection=getattr(self.local,'pool',{}).pop(key,None)
        if connection:
            connection.close()
            with self.lock:self.connections.discard(connection)
    def close(self):
        self.stop.set()
        with self.lock:connections=list(self.connections);self.connections.clear()
        for connection in connections:
            try:
                if connection.sock is not None:connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:pass
            connection.close()

class TeacherImageStore:
    def __init__(self,budget):
        self.budget=budget;self.stop=threading.Event();self.http=ImageHTTP(self.stop,self.add)
        self.stats={};self.stats_lock=threading.Lock();self.ram=OrderedDict();self.ram_bytes=0;self.ram_lock=threading.Lock()
        self.ram_limit=int(budget.config.get('teacher_ram_cache_mib',128)*1024**2)
        self.image_bindings=load_image_bindings(budget.root)
    def add(self,**values):
        with self.stats_lock:
            for key,value in values.items():self.stats[key]=self.stats.get(key,0)+value
    def snapshot(self):
        with self.stats_lock:value=dict(self.stats)
        return {**value,**self.budget.snapshot()}
    def _decode(self,raw):
        start=time.perf_counter();image=decode_rgb(raw)
        self.add(decode_s=time.perf_counter()-start);return image
    def _remember(self,key,image):
        size=image.width*image.height*3
        if size>self.ram_limit:return
        with self.ram_lock:
            if key in self.ram:self.ram_bytes-=self.ram.pop(key)[1]
            while self.ram and self.ram_bytes+size>self.ram_limit:
                _,(_,n)=self.ram.popitem(last=False);self.ram_bytes-=n
            self.ram[key]=(image.copy(),size);self.ram_bytes+=size
    def get(self,uri,expected_sha=None):
        expected_sha=expected_image_sha(self.image_bindings,uri,expected_sha)
        if self.stop.is_set():raise InterruptedError('Teacher input stopped')
        if not uri.startswith(('http://','https://')):
            path=Path(uri);raw=path.read_bytes();actual=hashlib.sha256(raw).hexdigest();key=hashlib.sha256(str(path.resolve()).encode()).hexdigest()
            self.budget.origin(key,actual,expected_sha);self.add(local_reads=1);return self._decode(raw)
        key=hashlib.sha256(uri.encode()).hexdigest();ram_key=(key,expected_sha)
        with key_lock(key),self.budget.pin(key):
            with self.ram_lock:
                if ram_key in self.ram:
                    value=self.ram.pop(ram_key);self.ram[ram_key]=value;self.add(ram_hits=1);return value[0].copy()
            path=self.budget.cache/'images'/key[:2]/(key+'.png')
            if path.exists():
                self.budget.origin(key,expected=expected_sha);self.budget.touch(key);image=self._decode(path.read_bytes())
                self.add(disk_hits=1);self._remember(ram_key,image);return image
            path.parent.mkdir(parents=True,exist_ok=True);limit=int(self.budget.config.get('max_image_mebibytes',32)*1024**2)
            saved=self.budget.origin(key)
            if expected_sha and saved and expected_sha!=saved:
                self.budget.origin(key,expected=expected_sha)
            trusted=expected_sha or saved
            self.budget.reserve_cache(key,path,'image',limit);start=time.perf_counter()
            try:
                raw=self.http.fetch(uri,limit,trusted)
                verify_digest(uri,raw,trusted)
            except SourceUnavailable:
                # Return unused credit instead of retaining a full-size failed reservation.
                self.budget.reserve_cache(key,path,'image',0);raise
            self.add(download_s=time.perf_counter()-start,downloads=1);actual=hashlib.sha256(raw).hexdigest()
            image=self._decode(raw);self.budget.origin(key,actual,expected_sha);start=time.perf_counter();prepared=cache_png(image,limit,compress_level=1)
            if prepared is None:
                prepared=cache_png(image,limit);self.add(default_compression_fallbacks=1)
            if prepared is None:
                self.budget.reserve_cache(key,path,'image',0)
                self.add(oversized_cache_bypasses=1,encode_write_s=time.perf_counter()-start)
                self._remember(ram_key,image);return image
            temporary=path.with_name(path.name+'.partial');temporary.write_bytes(prepared);os.replace(temporary,path)
            self.budget.reserve_cache(key,path,'image',len(prepared));self.budget.touch(key,actual)
            self.add(encode_write_s=time.perf_counter()-start,cache_bytes_written=len(prepared));self._remember(ram_key,image);return image
    def cancel(self):self.http.close()
    def close(self):
        self.cancel()
        with self.ram_lock:self.ram.clear();self.ram_bytes=0

def existing_pages(index,teacher,probe=0):
    rows=index.rows('train',shuffle=False);emitted=0
    try:
        while True:
            page=list(itertools.islice(rows,256))
            if not page:break
            saved=set()
            if not probe:
                ids=[r['sample_id'] for r in page];cur=index.db.execute('SELECT id FROM pseudo WHERE teacher=? AND length(indices)>0 AND id IN ('+','.join('?' for _ in ids)+')',[teacher,*ids])
                try:saved={r[0] for r in cur.fetchall()}
                finally:cur.close()
            for row in page:
                yield row,row['sample_id'] in saved
                emitted+=1
                if probe and emitted>=probe:return
    finally:rows.close()

def prepared_events(events,store,workers=4,depth=8,keep_open=False,stop_requested=None):
    workers=max(1,min(8,int(workers)));depth=max(workers,min(16,int(depth)));pool=ThreadPoolExecutor(max_workers=workers);pending=deque()
    finished=False
    def result(row,status,future):
        start=time.perf_counter()
        try:
            while True:
                if stop_requested and stop_requested():return row,'paused',None,time.perf_counter()-start
                if future is None:image=None;break
                try:image=future.result(timeout=.25);break
                except FutureTimeout:
                    if future.done():raise
        except SourceUnavailable as error:status='image_error';image=error
        return row,status,image,time.perf_counter()-start
    try:
        for row,status in events:
            future=pool.submit(store.get,row['image_uri'],row.get('image_sha256')) if status=='image' else None
            pending.append((row,status,future))
            if len(pending)>=depth:
                yield result(*pending.popleft())
        while pending:
            yield result(*pending.popleft())
        finished=True
    finally:
        if not finished or not keep_open:store.cancel()
        for _,_,future in pending:
            if future:future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)
        if hasattr(events,'close'):events.close()
