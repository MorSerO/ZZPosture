"""Stream the publisher's training JSON into a compact training-only copy."""
from __future__ import annotations
import collections,hashlib,io,json,math,os,sys,time,urllib.error,urllib.request
from pathlib import Path
import ijson
from ijson.common import ObjectBuilder

BASE=Path(__file__).resolve().parents[1]
TRAIN=BASE/'训练程序';DEST=TRAIN/'work/input/coco_wholebody_train_v1.0.json'
RECEIPT=BASE/'验收记录/wholebody_train_download_2026-11-13.json'
SOURCE='https://drive.usercontent.google.com/download?id=1thErEToRbmM9uLNi1JXXfOsaS5VK2FXf&export=download&confirm=t'
EXPECTED=3158585395
ANNOTATION_FIELDS=('segmentation','num_keypoints','area','iscrowd','keypoints','image_id','bbox','category_id','id',
  'face_box','lefthand_box','righthand_box','lefthand_kpts','righthand_kpts','face_kpts','face_valid',
  'lefthand_valid','righthand_valid','foot_valid','foot_kpts')
FACES=(0,4,8,12,16,17,21,22,26,*range(27,48),48,51,54,57,60,62,64,66)

def emit(message,**values):print(json.dumps({'message':message,**values},ensure_ascii=False),flush=True)

class Source(io.RawIOBase):
    def __init__(self):
        super().__init__();self.count=0;self.hash=hashlib.sha256();self.response=None;self.last=0;self.started=time.perf_counter();self.connect()
    def readable(self):return True
    def connect(self):
        headers={'Accept-Encoding':'identity','User-Agent':'pose69-annotations'}
        if self.count:headers['Range']=f'bytes={self.count}-'
        self.response=urllib.request.urlopen(urllib.request.Request(SOURCE,headers=headers),timeout=45)
        if 'text/html' in self.response.headers.get('Content-Type','').lower():raise RuntimeError('Publisher returned HTML rather than dataset bytes')
        if self.count:
            if self.response.status!=206 or not self.response.headers.get('Content-Range','').startswith(f'bytes {self.count}-'):
                raise RuntimeError('Source did not honor checked byte-range continuation')
        else:
            length=self.response.headers.get('Content-Length')
            if self.response.status!=200 or (length and int(length)!=EXPECTED):raise RuntimeError('Unexpected source size/status; refusing a truncated cached range')
    def readinto(self,b):
        if not len(b):return 0
        for attempt in range(6):
            try:
                data=self.response.read(len(b))
                if not data and self.count<EXPECTED:raise OSError('Premature source end')
                if self.count+len(data)>EXPECTED:raise ValueError('Source exceeds declared training file size')
                b[:len(data)]=data;self.count+=len(data);self.hash.update(data)
                now=time.perf_counter()
                if now-self.last>=10:
                    emit('annotation_download',received_mb=round(self.count/1e6,1),total_mb=round(EXPECTED/1e6,1),
                         elapsed_seconds=round(now-self.started,1));self.last=now
                return len(data)
            except (OSError,urllib.error.URLError):
                if attempt==5:raise RuntimeError('Public annotation read retries exhausted')
                if self.response:self.response.close()
                time.sleep(min(2**attempt,8));self.connect()
    def close(self):
        if not self.closed and self.response:self.response.close()
        super().close()

def objects(stream):
    builder=None;kind=None;depth=0
    for prefix,event,value in ijson.parse(stream,use_float=True):
        if builder is None:
            if prefix in ('images.item','annotations.item','categories.item','licenses.item') and event=='start_map':
                builder=ObjectBuilder();kind=prefix.split('.')[0];depth=1;builder.event(event,value)
        else:
            builder.event(event,value)
            if event in ('start_map','start_array'):depth+=1
            elif event in ('end_map','end_array'):depth-=1
            if not depth:yield kind,builder.value;builder=None

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.writing')
    tmp.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode());os.replace(tmp,path)

def digest_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def main():
    if DEST.exists():
        if RECEIPT.exists():
            receipt=json.loads(RECEIPT.read_text(encoding='utf-8'))
            if receipt.get('state')=='complete' and DEST.stat().st_size==receipt['output_bytes'] and digest_file(DEST)==receipt['output_sha256']:
                emit('already_verified',file=str(DEST));return
        raise ValueError('Destination exists without a matching receipt; preserve it instead of overwriting')
    DEST.parent.mkdir(parents=True,exist_ok=True);tmp=DEST.with_name(DEST.name+'.writing')
    if tmp.exists():raise ValueError('Incomplete output exists; preserve it and review before retrying')
    images=set();annotations=set();referenced_images=set();counts=collections.Counter();valid=[0]*61;per_role=collections.Counter()
    sys.path.insert(0,str(TRAIN/'code'));from pose69train.data import split_for
    reserved=set(json.loads((TRAIN/'schemas/reserved_eval_ids.json').read_text())['coco_image_ids'])
    current=None;seen_kinds=set();first=True;eligible=0;rejected_reserved=0;start=time.perf_counter()
    save(RECEIPT,{'date':'2026-11-13','state':'downloading','source_catalog':'https://github.com/jin-s13/COCO-WholeBody#download',
          'source_file_id':'1thErEToRbmM9uLNi1JXXfOsaS5VK2FXf','expected_source_bytes':EXPECTED,'images_downloaded':0})
    with Source() as raw,io.BufferedReader(raw,buffer_size=1024**2) as stream,tmp.open('w',encoding='utf-8',newline='\n') as out:
        out.write('{')
        for kind,obj in objects(stream):
            if kind=='images':
                obj={k:obj[k] for k in ('id','file_name','width','height','license') if k in obj}
                if obj['id'] in images or min(obj['width'],obj['height'])<1:raise ValueError('Invalid or duplicate training image')
                if not str(obj['file_name']).endswith('.jpg'):raise ValueError('Unexpected image name')
                images.add(obj['id'])
            elif kind=='annotations':
                unknown=set(obj)-set(ANNOTATION_FIELDS)
                if unknown:raise ValueError('Unreviewed annotation fields: '+','.join(sorted(unknown)))
                if obj['id'] in annotations:raise ValueError('Duplicate annotation identity')
                annotations.add(obj['id']);referenced_images.add(obj['image_id'])
                for field,n in [('keypoints',51),('foot_kpts',18),('face_kpts',204),('lefthand_kpts',63),('righthand_kpts',63)]:
                    if len(obj[field])!=n or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in obj[field]):raise ValueError('Invalid pose array '+field)
                if len(obj['bbox'])!=4 or obj['category_id']!=1:raise ValueError('Invalid person annotation')
                body=obj['keypoints'];feet=obj['foot_kpts'];face=obj['face_kpts']
                mask=[body[j*3+2]>0 for j in range(17)]+[bool(obj['foot_valid']) and feet[j*3+2]>0 for j in range(6)]+[bool(obj['face_valid']) and face[j*3+2]>0 for j in FACES]
                if not obj.get('iscrowd') and min(obj['bbox'][2:])>0 and any(mask):
                    eligible+=1
                    if obj['image_id'] in reserved:rejected_reserved+=1
                    else:
                        for j,m in enumerate(mask):valid[j]+=int(m)
                        per_role[split_for('coco2017:'+str(obj['image_id']),20261113)]+=1
            elif kind=='categories':obj={k:obj[k] for k in ('id','name','supercategory','keypoints','skeleton') if k in obj}
            else:obj={k:obj[k] for k in ('id','name','url') if k in obj}
            if current!=kind:
                if current:out.write(']')
                if kind in seen_kinds:raise ValueError('Source arrays are unexpectedly interleaved')
                out.write((',' if seen_kinds else '')+json.dumps(kind)+':[');current=kind;seen_kinds.add(kind);first=True
            if not first:out.write(',\n')
            json.dump(obj,out,ensure_ascii=False,allow_nan=False,separators=(',',':'));first=False;counts[kind]+=1
        if current:out.write(']')
        out.write('}\n');out.flush()
        if raw.count!=EXPECTED or not {'images','annotations','categories'}.issubset(seen_kinds):raise ValueError('Incomplete source dataset')
        if referenced_images-images:raise ValueError('Annotation references an absent image')
        if len(images)!=118287:raise ValueError('Source is not the expected COCO2017 training image split')
        receipt={'date':'2026-11-13','state':'complete','source_catalog':'https://github.com/jin-s13/COCO-WholeBody#download',
             'source_file_id':'1thErEToRbmM9uLNi1JXXfOsaS5VK2FXf','source_bytes':raw.count,'source_sha256':raw.hash.hexdigest(),
             'output_path':str(DEST.relative_to(BASE)),'output_bytes':tmp.stat().st_size,'output_sha256':digest_file(tmp),
             'counts':dict(counts),'eligible_pose_people':eligible,'reserved_eval_image_people':rejected_reserved,
             'eligible_role_counts':dict(per_role),'matching_target_point_categories':61,'valid_reference_counts_per_target_0_to_60':valid,
             'gpa8_reference_present':False,'images_downloaded':0,'full_source_copy_retained':False,
             'image_fields_retained':['id','file_name','width','height','license'],
             'pose_arrays_and_annotation_numbers_preserved':True,'elapsed_seconds':round(time.perf_counter()-start,3),
             'source_hash_is_local_download_identity_not_publisher_signature':True}
    os.replace(tmp,DEST);save(RECEIPT,receipt);emit('complete',**receipt)
if __name__=='__main__':main()
