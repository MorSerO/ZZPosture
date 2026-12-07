"""Image-at-a-time loading with indexed metadata and deterministic bounded shuffle."""
from __future__ import annotations
import csv,gzip,hashlib,json,math,random,re,sqlite3
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image,ImageEnhance
from .common import ROOT,canonical,db_connect,digest,read,save,workspace
from .storage import Budget,ImageStore
from .teacher_io import SourceUnavailable

ROLES=('train','val','quality_train','quality_val','calibration_prob','calibration_set','test')
FRACTIONS=(.86,.04,.04,.01,.015,.015,.02)
GROUPS={'body17':list(range(17)),'foot6':list(range(17,23)),'face38':list(range(23,61)),'gpa8':list(range(61,69))}
MEAN=np.array([.485,.456,.406],np.float32)[:,None,None]
STD=np.array([.229,.224,.225],np.float32)[:,None,None]

def split_for(group,seed):
    v=int(hashlib.sha256((str(seed)+'/'+group).encode()).hexdigest()[:12],16)/16**12
    cumulative=0
    for role,fraction in zip(ROLES,FRACTIONS):
        cumulative+=fraction
        if v<cumulative:return role
    return 'test'
def uri_join(base,name):
    name=str(name).replace('\\','/')
    if name.startswith('/') or '..' in name.split('/'):raise ValueError('Unsafe source image name')
    return base.rstrip('/')+'/'+name if base.startswith(('http://','https://')) else str((Path(base)/name).resolve())
def json_items(path,prefix):
    import ijson
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rb') as stream:yield from ijson.items(stream,prefix,use_float=True)
def mapped_reference(ann,kind,schema):
    xy=np.zeros((69,2),np.float32);mask=np.zeros(69,bool)
    if kind=='coco':
        body=np.asarray(ann['keypoints'],np.float32).reshape(17,3)
        foot=np.asarray(ann['foot_kpts'],np.float32).reshape(6,3)
        face=np.asarray(ann['face_kpts'],np.float32).reshape(68,3)
        joined=np.concatenate([body,foot,face]);valid=joined[:,2]>0
        valid[17:23]&=bool(ann['foot_valid']);valid[23:]&=bool(ann['face_valid'])
        for p in schema['points']:
            src=p.get('source_index_wholebody133')
            if src is not None:xy[p['target_index']]=joined[src,:2];mask[p['target_index']]=valid[src]
    elif kind=='halpe':
        points=np.asarray(ann['keypoints'],np.float32).reshape(136,3)
        foot=[20,22,24,21,23,25]
        for p in schema['points']:
            idx=p['target_index'];pid=p['id']
            src=idx if idx<17 else foot[idx-17] if idx<23 else 26+int(pid[1:]) if pid.startswith('F') else None
            if src is not None:xy[idx]=points[src,:2];mask[idx]=points[src,2]>0
    else:raise ValueError('Unknown annotation mapping')
    if not np.isfinite(xy).all():raise ValueError('Non-finite reference coordinate')
    return xy,mask

def prepare_coco(annotations,image_base,output,kind='coco',role='auto',seed=20261113,max_samples=None):
    if role in ('auto','train') and re.search(r'(?:val|test)',Path(annotations).name,re.I):
        raise ValueError('Use a training annotation release, not a validation/test file')
    schema=read(ROOT/'schemas/target69.json');output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.images.sqlite');count=0
    if temporary.exists():raise ValueError('Preparation temporary index exists; use another output name')
    try:
        with db_connect(temporary) as db:
            db.execute('CREATE TABLE images (id INTEGER PRIMARY KEY,payload TEXT)')
            for im in json_items(annotations,'images.item'):
                selected={k:im[k] for k in ['id','file_name','width','height']}
                db.execute('INSERT INTO images VALUES (?,?)',(im['id'],json.dumps(selected)))
            db.commit()
            with output.open('w',encoding='utf-8') as stream:
                for ann in json_items(annotations,'annotations.item'):
                    if ann.get('iscrowd',0):continue
                    box=np.asarray(ann['bbox'],float)
                    if box.shape!=(4,) or not np.isfinite(box).all() or min(box[2:])<=0:continue
                    xy,mask=mapped_reference(ann,kind,schema)
                    if not mask.any():continue
                    found=db.execute('SELECT payload FROM images WHERE id=?',(ann['image_id'],)).fetchone()
                    if not found:raise ValueError('Annotation image missing')
                    im=json.loads(found[0]);name=im['file_name'];family='coco2017' if kind=='coco' or re.fullmatch(r'\d{12}\.jpg',name) else 'hico2015'
                    image_key=f'{family}:{im["id"] if family=="coco2017" else name}'
                    item={'sample_id':f'{kind}:{ann["id"]}','image_key':image_key,'group_id':image_key,
                       'source_family':family,'image_id':im['id'],'annotation_id':ann['id'],'role':split_for(image_key,seed) if role=='auto' else role,
                       'image_uri':uri_join(image_base,name),'width':im['width'],'height':im['height'],
                       'bbox':box.tolist(),'keypoints':xy.tolist(),'reference_mask':mask.tolist(),
                       'reference_type':'dataset_reference','native_gt_family':kind}
                    stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n');count+=1
                    if max_samples and count>=max_samples:break
    finally:
        if temporary.exists():temporary.unlink()
    return count

def prepare_openimages(boxes,descriptions,image_base,output,seed=20261113,max_samples=None):
    classes={}
    with open(descriptions,encoding='utf-8-sig',newline='') as stream:
        for row in csv.reader(stream):
            if len(row)>=2:classes[row[1].strip().lower()]=row[0]
    if 'person' not in classes:raise ValueError('Class descriptions do not contain Person')
    label=classes['person'];seen={};count=0
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    with open(boxes,encoding='utf-8-sig',newline='') as source,open(output,'w',encoding='utf-8') as out:
        for row in csv.DictReader(source):
            if row['LabelName']!=label or int(row.get('IsGroupOf','0')):continue
            image_id=row['ImageID'];box=[float(row['XMin']),float(row['YMin']),float(row['XMax'])-float(row['XMin']),float(row['YMax'])-float(row['YMin'])]
            if min(box[2:])<=0:continue
            key='openimages:'+image_id;index=seen.get(image_id,0);seen[image_id]=index+1
            item={'sample_id':key+':'+str(index),'image_key':key,'group_id':key,'source_family':'openimages',
              'role':split_for(key,seed),'image_uri':uri_join(image_base,image_id+'.jpg'),'bbox_norm':box,
              'keypoints':[[0.,0.]]*69,'reference_mask':[False]*69,'reference_type':'none'}
            out.write(json.dumps(item)+'\n');count+=1
            if max_samples and count>=max_samples:break
    return count

def prepare_gpa(directory,output,role='auto',seed=20261113,max_samples=None):
    directory=Path(directory);data=read(directory/'annotations.json');manifest=read(directory/'sample_manifest.json')
    split=str(data.get('split',manifest.get('split',''))).lower()
    if 'test' in split:raise ValueError('GPA test assets cannot become a training/quality/calibration pool; provide a training-derived subset')
    images=data['images'];count=0;Path(output).parent.mkdir(parents=True,exist_ok=True)
    with open(output,'w',encoding='utf-8') as stream:
        for im in images:
            xy=np.zeros((69,2),np.float32);mask=np.zeros(69,bool)
            ref=np.asarray(im['keypoints_2d'],np.float32).reshape(34,2);xy[61:]=ref[:8];mask[61:]=True
            # A retained subject/sequence group must be supplied by the subset preparer.
            group=im.get('split_group')
            if not group:raise ValueError('GPA training subset needs split_group to avoid adjacent-frame leakage')
            box=im.get('bbox')
            if box is None:
                lo=ref.min(0);hi=ref.max(0);box=[*lo.tolist(),*np.maximum(hi-lo,1).tolist()]
            item={'sample_id':'gpa:'+str(im['annotation_id']),'image_key':'gpa:'+str(im['image_id']),
              'group_id':'gpa:'+str(group),'source_family':'gpa','role':split_for('gpa:'+str(group),seed) if role=='auto' else role,
              'image_uri':uri_join(str(directory),im['file_name']),'width':im['width'],'height':im['height'],
              'bbox':box,'keypoints':xy.tolist(),'reference_mask':mask.tolist(),'reference_type':'measurement_projection',
              'intrinsic':im.get('intrinsic_matrix') or ([[im['camera_intrinsics']['f'][0],0,im['camera_intrinsics']['c'][0]],
                   [0,im['camera_intrinsics']['f'][1],im['camera_intrinsics']['c'][1]],[0,0,1]] if im.get('camera_intrinsics') else None)}
            stream.write(json.dumps(item,allow_nan=False)+'\n');count+=1
            if max_samples and count>=max_samples:break
    return count

class Index:
    def __init__(self,config,path=None):
        self.config=config;self.path=Path(path) if path else workspace(config,'data/index.sqlite')
        self.db=db_connect(self.path)
        self.db.executescript('CREATE TABLE IF NOT EXISTS samples (id TEXT PRIMARY KEY,role TEXT,grp TEXT,bucket INTEGER,gt INTEGER,payload TEXT);'
            'CREATE INDEX IF NOT EXISTS sample_role ON samples(role,bucket,id);CREATE TABLE IF NOT EXISTS groups (id TEXT PRIMARY KEY,role TEXT);'
            'CREATE TABLE IF NOT EXISTS image_roles (id TEXT PRIMARY KEY,role TEXT);'
            'CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT);'
            'CREATE TABLE IF NOT EXISTS pseudo (teacher TEXT,id TEXT,indices BLOB,xy BLOB,scores BLOB,PRIMARY KEY(teacher,id));'
            'CREATE TABLE IF NOT EXISTS teacher_runs (teacher TEXT PRIMARY KEY,signature TEXT,completed INTEGER);')
    def build(self,manifests):
        if self.count_all():raise ValueError('Index is not empty; build a new workspace or explicitly clear only its own index')
        reserved=read(ROOT/'schemas/reserved_eval_ids.json');h=hashlib.sha256();counts={};test_only=False
        for manifest in manifests:
            with Path(manifest).open(encoding='utf-8-sig') as stream:
                for line in stream:
                    if not line.strip():continue
                    row=json.loads(line);role=row['role']
                    if role not in ROLES:raise ValueError('Unknown role '+role)
                    family=row.get('source_family','custom');image_id=row.get('image_id')
                    test_only|=family=='synthetic'
                    if family=='coco2017' and image_id in reserved['coco_image_ids']:raise ValueError('Previously evaluated COCO image is reserved, not a new training/test sample')
                    if family=='gpa' and image_id in reserved['gpa_image_ids']:raise ValueError('Previously evaluated GPA image is reserved')
                    xy=np.asarray(row.get('keypoints',[[0.,0.]]*69),np.float32);mask=np.asarray(row.get('reference_mask',[False]*69),bool)
                    if xy.shape!=(69,2) or mask.shape!=(69,) or not np.isfinite(xy).all():raise ValueError('Invalid 69-point reference')
                    if row.get('reference_type') in ('teacher','pseudo') and mask.any():raise ValueError('Pseudo labels cannot be marked as reference GT')
                    if not row.get('bbox') and not row.get('bbox_norm'):raise ValueError('Person bounding box required')
                    grp=row.get('group_id',row['image_key']);old=self.db.execute('SELECT role FROM groups WHERE id=?',(grp,)).fetchone()
                    if old and old[0]!=role:raise ValueError('Group crosses dataset roles: '+grp)
                    same=self.db.execute('SELECT role FROM image_roles WHERE id=?',(row['image_key'],)).fetchone()
                    if same and same[0]!=role:raise ValueError('One image crosses roles')
                    self.db.execute('INSERT OR IGNORE INTO groups VALUES (?,?)',(grp,role))
                    self.db.execute('INSERT OR IGNORE INTO image_roles VALUES (?,?)',(row['image_key'],role))
                    if not str(row['image_uri']).startswith(('http://','https://')):
                        p=Path(row['image_uri']);row['image_uri']=str((Path(manifest).parent/p).resolve()) if not p.is_absolute() else str(p)
                    payload=json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))
                    bucket=int(hashlib.sha256(row['sample_id'].encode()).hexdigest()[:4],16)%256
                    self.db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?)',(row['sample_id'],role,grp,bucket,int(mask.sum()),payload))
                    h.update(canonical(row));counts[role]=counts.get(role,0)+1
                    if sum(counts.values())%1000==0:self.db.commit();Budget(self.config).ensure(0)
        self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('fingerprint',h.hexdigest()))
        self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('test_only',str(int(test_only))));self.db.commit()
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)');return counts
    def count_all(self):return self.db.execute('SELECT COUNT(*) FROM samples').fetchone()[0]
    def close(self):self.db.close()
    def __del__(self):
        try:self.db.close()
        except (AttributeError,sqlite3.Error):pass
    @property
    def fingerprint(self):
        row=self.db.execute('SELECT value FROM metadata WHERE key=?',('fingerprint',)).fetchone()
        if not row:raise ValueError('Dataset index has no identity')
        return row[0]
    def count(self,role,gt=False):return self.db.execute('SELECT COUNT(*) FROM samples WHERE role=?'+(' AND gt>0' if gt else ''),(role,)).fetchone()[0]
    def rows(self,role,epoch=0,seed=0,gt=False,limit=None,skip=0,shuffle=True):
        buckets=list(range(256))
        rng=random.Random(seed+epoch*104729)
        if shuffle:rng.shuffle(buckets)
        emitted=0;buffer=[]
        def records():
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
        def mixed():
            for row in records():
                buffer.append(row)
                if len(buffer)>=256:yield buffer.pop(rng.randrange(len(buffer)) if shuffle else 0)
            while buffer:yield buffer.pop(rng.randrange(len(buffer)) if shuffle else 0)
        for n,row in enumerate(mixed()):
            if n<skip:continue
            if limit is not None and n>=limit:break
            yield row
    def teacher_signature(self):
        rows=[tuple(r) for r in self.db.execute('SELECT teacher,signature,completed FROM teacher_runs ORDER BY teacher')]
        return digest(rows)
    def labels(self,row,reviewed=True,reader=None):
        if not hasattr(self,'_teacher_points'):self._teacher_points=read(ROOT/'schemas/teacher_plan.json')['points']
        plan=self._teacher_points
        if not hasattr(self, '_teacher_lookup'):
            # The existing primary key is (teacher, id). Use both columns for each lookup.
            teachers = tuple(sorted({p[key] for p in plan for key in ('primary_teacher', 'review_teacher') if p.get(key)}))
            slots = ','.join('?' for _ in teachers)
            self._teacher_lookup = (f'SELECT teacher, indices, xy FROM pseudo WHERE teacher IN ({slots}) AND id=?', teachers)
        query, teachers = self._teacher_lookup
        predictions={}
        with (nullcontext(reader) if reader is not None else db_connect(self.path)) as connection:
            saved_rows=connection.execute(query, (*teachers, row['sample_id'])).fetchall()
        for teacher, indices, coordinates in saved_rows:
            ix=np.frombuffer(indices,np.uint8);xy=np.frombuffer(coordinates,np.float32).reshape(-1,2)
            predictions[teacher]={int(j):p for j,p in zip(ix,xy)}
        xy=np.asarray(row.get('keypoints',[[0.,0.]]*69),np.float32).copy();gt=np.asarray(row.get('reference_mask',[False]*69),bool)
        weight=gt.astype(np.float32);pseudo=np.zeros(69,bool)
        diag=math.hypot(*row['resolved_bbox'][2:])
        for p in plan:
            j=p['target_index']
            if gt[j]:continue
            prediction=predictions.get(p['primary_teacher'],{}).get(j)
            if prediction is None or not np.isfinite(prediction).all():continue
            review=predictions.get(p['review_teacher'],{}).get(j)
            if reviewed and review is not None and np.linalg.norm(prediction-review)/diag>self.config.get('pseudo_disagreement_norm',.05):continue
            xy[j]=prediction;weight[j]=self.config.get('pseudo_weight',.3);pseudo[j]=True
        return xy,gt,weight,pseudo

def transform(image,box,hw,xy,mask,rng=None,flip_indices=None):
    h,w=hw;x,y,bw,bh=map(float,box);cx,cy=x+bw/2,y+bh/2
    aspect=w/h;bw=max(bw,bh*aspect);bh=bw/aspect
    factor=1.25*(rng.uniform(.85,1.15) if rng else 1.)
    bw*=factor;bh*=factor;theta=math.radians(rng.uniform(-25,25) if rng else 0.)
    rot=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    linear=np.diag([(w-1)/bw,(h-1)/bh])@rot
    matrix=np.eye(3);matrix[:2,:2]=linear;matrix[:2,2]=np.array([(w-1)/2,(h-1)/2])-linear@np.array([cx,cy])
    flip=bool(rng and rng.random()<.5)
    if flip:matrix=np.array([[-1.,0,w-1],[0,1.,0],[0,0,1.]])@matrix
    inverse=np.linalg.inv(matrix);coeff=tuple(inverse[:2].reshape(-1))
    crop=image.transform((w,h),Image.Transform.AFFINE,coeff,resample=Image.Resampling.BILINEAR)
    if rng:crop=ImageEnhance.Brightness(crop).enhance(rng.uniform(.85,1.15))
    points=np.c_[xy,np.ones(69)]@matrix.T;points=points[:,:2]
    permutation=np.array(flip_indices if flip else range(69),int)
    points=points[permutation];mask=mask[permutation]
    tensor=np.asarray(crop,np.float32).transpose(2,0,1)/255
    return np.ascontiguousarray((tensor-MEAN)/STD),points.astype(np.float32),mask,np.asarray(matrix,np.float32),permutation

class Loader:
    def __init__(self,index,config,hw,augment=False,distill=False,store=None):
        self.index=index;self.config=config;self.hw=hw;self.augment=augment;self.distill=distill
        self.fast_store=store;self.store=store if store is not None else ImageStore(Budget(config))
        self.flip=read(ROOT/'schemas/target69.json')['flip_indices']
    def load(self,row,epoch=0):
        row=dict(row)
        if self.fast_store is not None:
            epoch_validation=row.get('role')=='val'
            image=self.store.get(row['image_uri'],row.get('image_sha256'),validation=epoch_validation,retain_for_epoch=epoch_validation)
        else:
            image=self.store.get(row['image_uri'],row.get('image_sha256'))
        if row.get('width') and image.size!=(row['width'],row['height']):raise ValueError('Decoded image dimensions differ from manifest')
        box=row.get('bbox')
        if box is None:
            a=row['bbox_norm'];box=[a[0]*image.width,a[1]*image.height,a[2]*image.width,a[3]*image.height]
        if min(box[2:])<=0:raise ValueError('Invalid person box')
        row['resolved_bbox']=list(map(float,box))
        if self.distill:
            reader=self.fast_store.label_reader(self.index.path) if self.fast_store else None
            xy,gt,weight,pseudo=self.index.labels(row,self.config.get('use_review_gating',True),reader=reader)
        else:
            xy=np.asarray(row.get('keypoints',[[0.,0.]]*69),np.float32);gt=np.asarray(row.get('reference_mask',[False]*69),bool)
            weight=gt.astype(np.float32);pseudo=np.zeros(69,bool)
        key=int(hashlib.sha256((row['sample_id']+'/'+str(epoch)).encode()).hexdigest()[:16],16)
        rng=random.Random(self.config['seed']+key) if self.augment else None
        tensor,points,valid,matrix,perm=transform(image,box,self.hw,xy,weight>0,rng,self.flip)
        inside=(weight[perm]>0)&(points[:,0]>=0)&(points[:,0]<self.hw[1])&(points[:,1]>=0)&(points[:,1]<self.hw[0])
        if self.augment and weight.any() and not inside.any():
            # Retry this exact sample without augmentation rather than losing its supervision.
            tensor,points,valid,matrix,perm=transform(image,box,self.hw,xy,weight>0,None,self.flip)
        if self.distill and not weight.any():
            raise ValueError('No accepted GT/primary teacher labels for training sample '+row['sample_id']+'; finish its teacher cache or remove it from the training manifest')
        return {'pixels':tensor,'points':points,'weights':weight[perm],'gt_mask':gt[perm],'pseudo_mask':pseudo[perm],
                'matrix':matrix,'bbox':np.array(box,np.float32),'original_points':xy,'original_gt_mask':gt,
                'row':row,'permutation':perm}
    def batches(self,role,batch_size,epoch=0,gt=False,limit=None,skip=0,cached_rows=None):
        stream=self.index.rows(role,epoch,self.config['seed'],gt,limit,skip,self.augment)
        shared=self.fast_store
        depth=max(batch_size*3,shared.workers*3) if shared else max(batch_size*2,4)
        pool_context=nullcontext(shared.pool) if shared else ThreadPoolExecutor(max_workers=self.config.get('image_workers',4))
        def rows():
            if not cached_rows:
                yield from stream
                return
            # Preserve original inference batch boundaries when only some rows were cached.
            while group:=list(islice(stream,batch_size)):
                if all(row['sample_id'] in cached_rows for row in group):
                    if shared:shared.add(feature_rows_reused=len(group))
                else:yield from group
        def result(sample_id,job):
            if not shared:return job.result()
            start=perf_counter()
            try:
                while True:
                    try:return job.result(timeout=15)
                    except FutureTimeout:
                        if job.done():raise
                        waited=perf_counter()-start
                        if role=='val' and waited>=shared.validation_http.deadline_seconds+15:
                            raise RuntimeError(f'Validation input wait expired for {role} sample {sample_id}')
                        shared.log('Waiting for input image',role=role,sample_id=sample_id,seconds=round(waited,1))
            except SourceUnavailable as error:
                raise RuntimeError(f'Input image unavailable for {role} sample {sample_id}: {error}') from error
            finally:shared.add(input_wait_s=perf_counter()-start)
        with pool_context as pool:
            pending=deque();buffer=[]
            try:
                for row in rows():
                    pending.append((row['sample_id'],pool.submit(self.load,row,epoch)))
                    if len(pending)>=depth:
                        buffer.append(result(*pending.popleft()))
                        if len(buffer)==batch_size:yield buffer;buffer=[]
                while pending:
                    buffer.append(result(*pending.popleft()))
                    if len(buffer)==batch_size:yield buffer;buffer=[]
                if buffer:yield buffer
            finally:
                for _,job in pending:job.cancel()
                stream.close()
