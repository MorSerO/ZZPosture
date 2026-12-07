"""Read-only source re-fetch diagnosis; raw image bodies and headers are not retained."""
import hashlib,io,json,sqlite3,sys,threading
from contextlib import closing
from pathlib import Path
from PIL import Image
BASE=Path(__file__).resolve().parents[1];LOCAL=BASE.parent/'本地教师标注';sys.path.insert(0,str(LOCAL/'code'))
from pose69train.teacher_io import ImageHTTP
def main():
    root=LOCAL/'work';audit=BASE/'验收记录/image_digest_fix_2026-11-16_001';audit.mkdir(exist_ok=True)
    with closing(sqlite3.connect((root/'data/index.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
        row=db.execute("SELECT s.id,s.payload FROM samples s WHERE role='train' AND NOT EXISTS(SELECT 1 FROM pseudo p WHERE p.teacher=? AND p.id=s.id AND length(p.indices)>0) ORDER BY bucket,id LIMIT 1",('vitpose-plus-h-133',)).fetchone()
        sample=json.loads(row[1]);key=hashlib.sha256(sample['image_uri'].encode()).hexdigest();expected=db.execute('SELECT raw_sha256 FROM teacher_image_sources WHERE uri_key=?',(key,)).fetchone()[0]
        counts={r[0]:r[1] for r in db.execute('SELECT teacher,COUNT(*) FROM pseudo GROUP BY teacher')}
    cases=[]
    for attempt in range(2):
        metrics={}
        def add(**kw):
            for k,v in kw.items():metrics[k]=metrics.get(k,0)+v
        client=ImageHTTP(threading.Event(),add)
        try:
            raw=client.fetch(sample['image_uri'],32*1024**2);actual=hashlib.sha256(raw).hexdigest()
            item={'attempt':attempt+1,'received_bytes':len(raw),'actual_sha256':actual,'matches_expected':actual==expected,**metrics}
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    image.load();rgb=image.convert('RGB');item.update(width=image.width,height=image.height,rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
            except Exception as error:item['decode_error']=type(error).__name__
            cases.append(item);print(json.dumps(item),flush=True)
        finally:client.close()
    result={'date':'2026-11-16','sample_id':row[0],'image_key':sample['image_key'],'uri_sha256':key,'expected_raw_sha256':expected,
        'saved_label_counts_before_repair':counts,'refetch_cases':cases,'raw_image_bodies_saved':False,'production_database_modified':False}
    (audit/'source_diagnosis.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
