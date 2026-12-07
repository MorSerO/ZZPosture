"""Acquire a capped GPA training subset while streaming the source archive."""
from __future__ import annotations
import hashlib,io,json,math,os,sqlite3,tarfile,time,urllib.request
from pathlib import Path,PurePosixPath
import numpy as np
from PIL import Image
from .common import read,save,sha,workspace,db_connect,Log
from .storage import Budget,scrub_image
from .data import split_for

ANNOTATIONS='https://drive.usercontent.google.com/download?id=1HnWcM50WOTJQ5mg4cjsC_D0wS2PC0_xn&export=download&confirm=t'
IMAGES='https://drive.usercontent.google.com/download?id=1_GZw5pSc2BlcEguyTxtt9RswgOykiFcj&export=download&confirm=t'

class Stream(io.RawIOBase):
    def __init__(self,url,cap,log):
        self.url=url;self.cap=cap;self.log=log;self.count=0;self.hash=hashlib.sha256();self.last=0
        self.response=urllib.request.urlopen(urllib.request.Request(url,headers={'Accept-Encoding':'identity'}),timeout=60)
        if 'text/html' in self.response.headers.get('Content-Type','').lower():raise RuntimeError('Source returned a web page; obtain an authorized direct data URL')
    def readable(self):return True
    def read(self,size=-1):
        if size<0:raise ValueError('Unbounded source reads are disabled')
        size=min(size,max(1,self.cap-self.count+1))
        raw=self.response.read(size);self.count+=len(raw)
        if self.count>self.cap:raise RuntimeError('Source network-read cap reached; the full archive was not saved')
        self.hash.update(raw)
        if self.count-self.last>=128*1024**2:self.log('Source stream progress',mebibytes_read=round(self.count/1024**2,1));self.last=self.count
        return raw
    def readinto(self,b):
        raw=self.read(len(b));b[:len(raw)]=raw;return len(raw)
    def close(self):
        if not self.closed:self.response.close()
        super().close()

def objects(stream):
    import ijson
    from ijson.common import ObjectBuilder
    builder=None;kind=None;depth=0
    for prefix,event,value in ijson.parse(stream,use_float=True):
        if builder is None:
            if prefix in ('images.item','annotations.item') and event=='start_map':
                builder=ObjectBuilder();kind=prefix.split('.')[0];depth=1;builder.event(event,value)
        else:
            builder.event(event,value)
            if event in ('start_map','start_array'):depth+=1
            elif event in ('end_map','end_array'):depth-=1
            if depth==0:yield kind,builder.value;builder=None

def acquire(config,args):
    budget=Budget(config);folder=workspace(config,'datasets/gpa_train');folder.mkdir(parents=True,exist_ok=True)
    output=Path(args['output']).resolve()
    if not output.is_relative_to(Path(config['workspace'])):raise ValueError('GPA output must stay in the managed workspace')
    output.parent.mkdir(parents=True,exist_ok=True);log=Log(folder/'acquire.log')
    target=args.get('images') or 30000;disk_cap=int(args.get('storage_gib',8)*1024**3);network_cap=int(args.get('network_gib',128)*1024**3)
    role=args.get('role','train');group_map=read(args['group_map']) if args.get('group_map') else None
    if role!='train' and not group_map:raise ValueError('Non-training roles need an explicit person/sequence group map')
    index=workspace(config,'data/gpa_candidates.sqlite');receipt=index.with_suffix('.json')
    with db_connect(index) as db:
        db.executescript('CREATE TABLE IF NOT EXISTS images(id INTEGER PRIMARY KEY,stem TEXT);CREATE TABLE IF NOT EXISTS candidates(stem TEXT PRIMARY KEY,image_id INTEGER,payload TEXT);')
        if not receipt.exists():
            if db.execute('SELECT COUNT(*) FROM images').fetchone()[0]:raise ValueError('An incomplete metadata attempt exists; preserve it and use a fresh workspace')
            with Stream(args.get('annotations_url') or ANNOTATIONS,network_cap,log) as stream:
                count=0
                for kind,item in objects(stream):
                    if kind=='images':
                        stem=PurePosixPath(item['file_name']).stem
                        if not stem.isdigit():raise ValueError('Unexpected GPA image identifier')
                        db.execute('INSERT INTO images VALUES (?,?)',(int(item['id']),stem))
                    elif item.get('istrains') in (True,1) and item.get('istests') in (False,0):
                        row=db.execute('SELECT stem FROM images WHERE id=?',(item['image_id'],)).fetchone()
                        if not row:raise ValueError('Training annotation has no corresponding image')
                        retained={k:item[k] for k in ['id','image_id','joint_cams','joint_imgs','c_f','c_c']}
                        db.execute('INSERT INTO candidates VALUES (?,?,?)',(row[0],int(item['image_id']),json.dumps(retained)))
                    count+=1
                    if count%2000==0:db.commit();budget.ensure(8*1024**2)
                db.commit();save(receipt,{'state':'complete','source_sha256':stream.hash.hexdigest(),'bytes_read':stream.count,
                      'training_candidates':db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0],'full_source_file_saved':False})
        existing={}
        if output.exists():
            for line in output.read_text(encoding='utf-8').splitlines():
                row=json.loads(line);existing[Path(row['image_uri']).stem]=row
                if not Path(row['image_uri']).is_file() or sha(row['image_uri'])!=row['image_sha256']:raise ValueError('Existing GPA subset image changed')
        done=len(existing);actual=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
        if done>=target:return done
        disk_window_remaining=0
        with Stream(args.get('images_url') or IMAGES,network_cap,log) as source:
            with io.BufferedReader(source,buffer_size=1024**2) as buffered,tarfile.open(fileobj=buffered,mode='r|gz') as archive,output.open('a',encoding='utf-8') as manifest:
                for member in archive:
                    if not member.isfile() or not member.name.lower().endswith('.png'):continue
                    rel=PurePosixPath(member.name)
                    if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe archive member')
                    stem=rel.stem
                    if stem in existing:continue
                    candidate=db.execute('SELECT payload FROM candidates WHERE stem=?',(stem,)).fetchone()
                    if not candidate:continue
                    if member.size>16*1024**2:raise ValueError('Oversized GPA image member')
                    ann=json.loads(candidate[0]);xy=np.asarray(ann['joint_imgs'],np.float64).reshape(34,2)
                    xyz=np.asarray(ann['joint_cams'],np.float64)
                    if xyz.shape==(3,34):xyz=xyz.T
                    if xyz.shape!=(34,3):raise ValueError('Unexpected GPA camera-coordinate layout')
                    f=np.asarray(ann['c_f']);c=np.asarray(ann['c_c'])
                    if not np.isfinite(xy).all() or (xyz[:,2]<=0).any():raise ValueError('Invalid GPA reference geometry')
                    projected=xyz[:,:2]/xyz[:,2:]*f+c
                    if np.linalg.norm(projected-xy,axis=1).max()>.1:raise ValueError('GPA reference projection mismatch')
                    raw=archive.extractfile(member).read(member.size+1)
                    if len(raw)!=member.size:raise ValueError('Incomplete image member')
                    prepared=scrub_image(raw)
                    if actual+len(prepared)+8*1024**2>disk_cap:raise RuntimeError('GPA subset storage cap reached; selected images remain recoverable')
                    # Reserve a bounded write window, then debit actual image/manifest bytes.
                    # This avoids a full directory scan for every small PNG.
                    if disk_window_remaining<len(prepared)+8*1024**2:
                        disk_window_remaining=max(min(64*1024**2,budget.limit//8),len(prepared)+8*1024**2)
                        budget.ensure(disk_window_remaining)
                    path=folder/(stem+'.png');path.write_bytes(prepared);actual+=len(prepared)
                    with Image.open(path) as image:w,h=image.size
                    lo=xy.min(0);span=np.maximum(xy.max(0)-lo,1);key='gpa:'+str(ann['image_id'])
                    group='gpa:source-train' if group_map is None else 'gpa:'+hashlib.sha256(str(group_map[str(ann['image_id'])]).encode()).hexdigest()[:16]
                    points=np.zeros((69,2),np.float32);points[61:]=xy[:8];mask=np.zeros(69,bool);mask[61:]=True
                    intrinsic=[[float(f[0]),0,float(c[0])],[0,float(f[1]),float(c[1])],[0,0,1]]
                    row={'sample_id':'gpa:'+str(ann['id']),'image_key':key,'group_id':group,'source_family':'gpa','image_id':int(ann['image_id']),
                         'annotation_id':int(ann['id']),'role':split_for(group,args.get('seed',20261113)) if role=='auto' else role,
                         'image_uri':str(path),'image_sha256':sha(path),'width':w,'height':h,'bbox':[*lo.tolist(),*span.tolist()],
                         'keypoints':points.tolist(),'reference_mask':mask.tolist(),'reference_type':'measurement_projection','intrinsic':intrinsic}
                    line=json.dumps(row,allow_nan=False)+'\n';manifest.write(line);manifest.flush()
                    disk_window_remaining-=len(prepared)+len(line.encode('utf-8'))+1024
                    existing[stem]=row;done+=1
                    if done%100==0:log('GPA training subset',saved=done,target=target,bytes_stored=actual)
                    if done>=target:break
            save(folder/'source_receipt.json',{'date':'2026-11-13','state':'complete' if done>=target else 'partial','images':done,
              'archive_bytes_read':source.count,'archive_prefix_sha256':source.hash.hexdigest(),'whole_archive_saved':False,
              'sampling':'archive-order convenience subset of official training records','split_group_map_supplied':group_map is not None,
              'subject_independence_verified':False,
              'reference_source':'https://wangzheallen.github.io/GPA'})
        if done<target:raise RuntimeError('Archive ended before requested training subset was completed')
    return done
