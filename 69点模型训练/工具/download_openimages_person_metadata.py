"""Download public human-box metadata, retaining a fixed small unlabeled pool."""
import collections,csv,hashlib,io,json,os,sqlite3,sys,time,urllib.request
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';OUT=TRAIN/'work/input'
BOXES='https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv'
CLASSES='https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv'
TARGET=200000;SEED=20261113
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for raw in iter(lambda:f.read(8*1024**2),b''):h.update(raw)
    return h.hexdigest()
def write(path,value):path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode())
class Source(io.RawIOBase):
    def __init__(self,url):
        super().__init__();self.url=url;self.count=0;self.hash=hashlib.sha256();self.last=0;self.start=time.perf_counter();self.total=None;self.response=None;self.connect()
    def readable(self):return True
    def connect(self):
        headers={'Accept-Encoding':'identity','User-Agent':'pose69-metadata'}
        if self.count:headers['Range']=f'bytes={self.count}-'
        self.response=urllib.request.urlopen(urllib.request.Request(self.url,headers=headers),timeout=60)
        if self.count:
            if self.response.status!=206 or not self.response.headers.get('Content-Range','').startswith(f'bytes {self.count}-'):raise RuntimeError('Unsafe metadata continuation')
        else:
            if self.response.status!=200:raise RuntimeError('Expected full metadata response')
            if self.response.headers.get('Content-Length'):self.total=int(self.response.headers['Content-Length'])
        if 'text/html' in self.response.headers.get('Content-Type','').lower():raise RuntimeError('Source returned HTML')
    def readinto(self,b):
        for attempt in range(5):
            try:
                data=self.response.read(len(b))
                if not data and self.total and self.count<self.total:raise OSError('Metadata response ended early')
                b[:len(data)]=data;self.count+=len(data);self.hash.update(data)
                if self.count-self.last>=128*1024**2:
                    print(json.dumps({'read_mb':round(self.count/1e6,1),'total_mb':round(self.total/1e6,1) if self.total else None,
                        'elapsed_seconds':round(time.perf_counter()-self.start,1)}),flush=True);self.last=self.count
                return len(data)
            except OSError:
                if attempt==4:raise
                self.response.close();time.sleep(min(2**attempt,8));self.connect()
    def close(self):
        if not self.closed and self.response:self.response.close()
        super().close()
def main():
    OUT.mkdir(parents=True,exist_ok=True);receipt=BASE/'验收记录/openimages_person_download_2026-11-13.json'
    final=OUT/'oid_train_boxes.csv';desc=OUT/'oid_class_descriptions.csv'
    if receipt.exists():
        old=json.loads(receipt.read_text(encoding='utf-8'))
        if old.get('state')=='complete' and sha(final)==old['boxes_sha256'] and sha(desc)==old['descriptions_sha256']:
            print('Previously verified metadata already exists.');return
    if final.exists():raise ValueError('Preserve existing output before a new download')
    with urllib.request.urlopen(CLASSES,timeout=45) as response:raw=response.read(1024**2)
    matches=[row for row in csv.reader(io.StringIO(raw.decode('utf-8-sig'))) if len(row)==2 and row[1].lower()=='person']
    if len(matches)!=1:raise ValueError('Publisher class names do not identify one Person class')
    person=matches[0][0]
    with desc.open('w',encoding='utf-8',newline='') as stream:csv.writer(stream).writerow(matches[0])
    temp=BASE/'.cache/openimages_metadata';temp.mkdir(parents=True,exist_ok=True);os.environ['SQLITE_TMPDIR']=str(temp.resolve())
    database=temp/'candidates.sqlite'
    if database.exists():raise ValueError('Candidate scratch exists; preserve it before restarting')
    db=sqlite3.connect(database);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA temp_store=MEMORY')
    db.execute('CREATE TABLE candidate (rank TEXT,ordinal INTEGER PRIMARY KEY,payload TEXT)')
    fields=['ImageID','LabelName','XMin','XMax','YMin','YMax','IsGroupOf','IsOccluded','IsTruncated','IsDepiction','Confidence']
    scanned=eligible=0;start=time.perf_counter()
    try:
        with Source(BOXES) as source,io.BufferedReader(source,1024**2) as buffered,io.TextIOWrapper(buffered,encoding='utf-8-sig',newline='') as text:
            for row in csv.DictReader(text):
                scanned+=1
                if row['LabelName']!=person or int(row.get('IsGroupOf','0')) or int(row.get('IsDepiction','0')):continue
                if float(row.get('Confidence','1'))<1:continue
                xmin,xmax,ymin,ymax=[float(row[k]) for k in ('XMin','XMax','YMin','YMax')]
                if not (0<=xmin<xmax<=1 and 0<=ymin<ymax<=1):continue
                kept={k:row.get(k,'0') for k in fields};rank=hashlib.sha256((str(SEED)+'/'+row['ImageID']).encode()).hexdigest()
                db.execute('INSERT INTO candidate VALUES (?,?,?)',(rank,eligible,json.dumps(kept,separators=(',',':'))));eligible+=1
                if eligible%10000==0:db.commit()
            db.commit();source_bytes=source.count;source_hash=source.hash.hexdigest()
        if eligible<TARGET:raise ValueError('Source has fewer eligible human boxes than requested')
        part=final.with_name(final.name+'.writing');images=set();count=0
        with part.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for (payload,) in db.execute('SELECT payload FROM candidate ORDER BY rank,ordinal LIMIT ?',(TARGET,)):
                row=json.loads(payload);writer.writerow(row);images.add(row['ImageID']);count+=1
        os.replace(part,final)
    finally:db.close()
    sys.path.insert(0,str(TRAIN/'code'));from pose69train.data import prepare_openimages
    manifest=TRAIN/'work/manifests/openimages_person.jsonl';manifest.parent.mkdir(parents=True,exist_ok=True)
    assert prepare_openimages(final,desc,'https://open-images-dataset.s3.amazonaws.com/train',manifest)==TARGET
    roles=collections.Counter()
    with manifest.open(encoding='utf-8') as stream:
        for line in stream:roles[json.loads(line)['role']]+=1
    result={'date':'2026-11-13','state':'complete','publisher_catalog':'https://storage.googleapis.com/openimages/web/download_v7.html',
      'boxes_source':BOXES,'class_names_source':CLASSES,'source_bytes':source_bytes,'source_sha256':source_hash,
      'class_names_source_sha256':hashlib.sha256(raw).hexdigest(),'person_label':person,'scanned_boxes':scanned,'eligible_person_boxes':eligible,
      'selected_people':count,'selected_images':len(images),'seed':SEED,'sampling':'image-hash order then source row, first 200000 eligible Person boxes',
      'boxes_bytes':final.stat().st_size,'boxes_sha256':sha(final),'descriptions_sha256':sha(desc),
      'manifest_bytes':manifest.stat().st_size,'manifest_sha256':sha(manifest),'role_counts':dict(roles),
      'keypoint_ground_truth_present':False,'images_downloaded':0,'model_weights_downloaded':0,
      'full_source_csv_saved':False,'elapsed_seconds':round(time.perf_counter()-start,3)}
    write(receipt,result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
