"""Validate the next unlabelled input with the existing cache, without loading a model."""
import argparse,hashlib,json,sqlite3,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import configuration,exclusive,workspace,save,new_run,clean,sha
from pose69train.teacher_io import TeacherBudget,TeacherImageStore

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--teacher',default='dwpose-l-384');args=parser.parse_args()
    config=configuration(ROOT/'config.json')
    with exclusive(workspace(config,'locks/gpu.lock')):
        db=sqlite3.connect(workspace(config,'data/index.sqlite').as_uri()+'?mode=ro',uri=True)
        try:
            saved=db.execute('SELECT COUNT(*) FROM pseudo WHERE teacher=?',(args.teacher,)).fetchone()[0]
            row=db.execute('SELECT s.payload FROM samples s WHERE s.role=? AND NOT EXISTS('
                'SELECT 1 FROM pseudo p WHERE p.teacher=? AND p.id=s.id) ORDER BY s.bucket,s.id LIMIT 1',('train',args.teacher)).fetchone()
        finally:db.close()
        if row is None:print('NEXT IMAGE CHECK PASSED: no unlabelled train records; saved_labels='+str(saved));return 0
        sample=json.loads(row[0]);run=new_run(config,'shared','image_check');budget=TeacherBudget(config);store=TeacherImageStore(budget)
        details={'teacher':args.teacher,'sample_id':sample['sample_id'],'source_family':sample.get('source_family','custom'),
            'uri_sha256':hashlib.sha256(sample['image_uri'].encode()).hexdigest(),'saved_labels':saved,'model_loaded':False,'checker_sha256':sha(__file__)}
        try:
            image=store.get(sample['image_uri'],sample.get('image_sha256'))
            details.update(state='passed',width=image.width,height=image.height,rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                oversized_cache_bypasses=store.snapshot().get('oversized_cache_bypasses',0))
            save(run/'summary.json',details);print('NEXT IMAGE CHECK PASSED',json.dumps(details),flush=True);return 0
        except Exception as error:
            details.update(state='failed',error_type=type(error).__name__,message=clean(error));save(run/'summary.json',details)
            print('NEXT IMAGE CHECK FAILED',json.dumps(details),file=sys.stderr,flush=True);return 1
        finally:store.close();budget.close()

if __name__=='__main__':raise SystemExit(main())
