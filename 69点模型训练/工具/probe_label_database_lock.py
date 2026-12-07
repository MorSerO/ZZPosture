"""Reproduce the label writer's checkpoint while streaming metadata, without a model."""
import argparse,json,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';sys.path.insert(0,str(TRAIN/'code'))
from pose69train.common import read,save,sha
from pose69train.data import Index

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--expect-lock',action='store_true');args=parser.parse_args()
    for n in range(1,1000):
        folder=BASE/'.cache'/f'label_lock_probe_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    config=read(TRAIN/'config.json');config.update(workspace=str(folder/'work'),minimum_free_gib=0);(folder/'work').mkdir()
    rows=folder/'rows.jsonl'
    with rows.open('w',encoding='utf-8') as f:
        for n in range(4096):
            f.write(json.dumps({'sample_id':str(n),'image_key':str(n),'group_id':str(n),'role':'train','source_family':'synthetic',
                'image_uri':'unused','bbox':[0,0,32,32],'keypoints':[[0,0]]*69,'reference_mask':[False]*69,'reference_type':'none'})+'\n')
    index=Index(config);index.build([rows]);iterator=index.rows('train',shuffle=False);processed=0;error=None
    try:
        for row in iterator:
            index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('fixture',row['sample_id'],b'\x00',b'\x00'*8,b'\x00'*4));processed+=1
            if processed%100==0:index.db.commit();index.db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
        index.db.commit();index.db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)}
    finally:iterator.close();index.close()
    reopened=Index(config)
    try:saved=reopened.db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]
    finally:reopened.close()
    result={'date':'2026-11-13','source_data_sha256':sha(TRAIN/'code/pose69train/data.py'),'processed':processed,'saved_records':saved,
            'error':error,'synthetic_metadata_only':True,'model_inference_executed':False}
    target=BASE/'验收记录/db_lock_patch_2026-11-13';target.mkdir(exist_ok=True)
    save(target/('before.json' if args.expect_lock else 'after.json'),result);print(json.dumps(result),flush=True)
    if args.expect_lock:assert error and 'database table is locked' in error['message'] and saved==100
    else:assert error is None and saved==4096
if __name__=='__main__':main()
