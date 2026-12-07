"""Verify the supplied data bundle, generate the COCO manifest and build one fixed index."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,save,sha,digest,configuration,workspace,exclusive,clean
from pose69train.data import prepare_coco,Index
from pose69train.storage import Budget

def run(check_only=False):
    config=configuration(ROOT/'config.json');receipt=read(ROOT/'ready_data_manifest.json');budget=Budget(config)
    with exclusive(workspace(config,'locks/gpu.lock')):
        for n,item in enumerate(receipt['files'],1):
            path=(ROOT/item['path']).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
                raise ValueError('Missing or changed supplied data: '+item['path'])
            if n%2000==0:print('Verified data files:',n,'/',len(receipt['files']),flush=True)
        print('All supplied data verified:',len(receipt['files']),flush=True)
        if check_only:return
        coco=workspace(config,'manifests/coco_train.jsonl');co_receipt=workspace(config,'manifests/coco_train.receipt.json')
        input_json=workspace(config,'input/coco_wholebody_train_v1.0.json')
        if not coco.exists():
            budget.ensure(512*1024**2)
            count=prepare_coco(input_json,'https://s3.amazonaws.com/images.cocodataset.org/train2017',coco)
            save(co_receipt,{'source_sha256':sha(input_json),'manifest_sha256':sha(coco),'people':count})
        elif not co_receipt.exists() or read(co_receipt)['manifest_sha256']!=sha(coco) or read(co_receipt)['source_sha256']!=sha(input_json):
            raise ValueError('Existing COCO manifest is not this verified preparation; preserve it and use a separate workspace')
        manifests=[coco,workspace(config,'manifests/openimages_person.jsonl'),workspace(config,'manifests/gpa_train.jsonl')]
        identity=digest({p.name:sha(p) for p in manifests})
        index=Index(config)
        try:
            if index.count_all():
                old=index.db.execute('SELECT value FROM metadata WHERE key=?',('ready_manifest_identity',)).fetchone()
                if not old or old[0]!=identity:raise ValueError('A different nonempty training index exists; preserve it and use a new workspace/configuration')
                print('This verified training index already exists.',flush=True);return
            counts=index.build(manifests);index.db.execute('INSERT INTO metadata VALUES (?,?)',('ready_manifest_identity',identity));index.db.commit()
            value={'date':'2026-11-13','state':'ready','people_by_role':counts,'dataset_fingerprint':index.fingerprint,
                  'manifest_identity':identity,'images_for_coco_and_openimages_are_read_on_demand':True,'student_training_started':False}
            save(workspace(config,'ready_data.json'),value);print(json.dumps(value),flush=True)
        finally:index.close()
        budget.ensure(0)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    try:run(args.check_only);return 0
    except Exception as error:print('ERROR:',type(error).__name__,clean(error),file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())
