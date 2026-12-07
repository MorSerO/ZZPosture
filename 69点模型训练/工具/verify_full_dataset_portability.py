"""Read-only comparison of all fixed rows before and after local path preparation."""
import json,sys,time
from contextlib import closing
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];LOCAL=BASE.parent/'本地教师标注';sys.path.insert(0,str(BASE/'训练程序/code'))
from pose69train.cooperation import connect_ro,identity
def main():
    paths=[BASE/'.cache/ready_cloud_validation_002/pose69-training/work/data/index.sqlite',LOCAL/'work/data/index.sqlite'];results=[]
    for path in paths:
        start=time.perf_counter()
        with closing(connect_ro(path)) as db:
            profile=identity(db);assert profile['records']==379813 and profile['roles']['train']==331506
            assert db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]==0
        profile['elapsed_seconds']=time.perf_counter()-start;results.append(profile)
    assert results[0]['portable_sha256']==results[1]['portable_sha256'];assert results[0]['native_fingerprint']!=results[1]['native_fingerprint']
    result={'date':'2026-11-14','state':'passed','full_sample_count':379813,'train_people':331506,'profiles':results,
        'native_paths_differ_but_logical_samples_are_identical':True,'formal_label_records_written':0,'cloud_database_accessed':False}
    (BASE/'验收记录/teacher_collaboration_001/full_dataset_portability.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
