"""Exercise the standalone patch on an old source copy with existing saved labels."""
import hashlib,json,os,shutil,sqlite3,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';AUDIT=BASE/'验收记录/db_lock_patch_2026-11-13'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for number in range(1,1000):
        fixture=BASE/'.cache'/f'db_patch_install_{number:03d}'
        try:fixture.mkdir();break
        except FileExistsError:continue
    (fixture/'train.py').write_text('# isolated patch installation fixture\n')
    shutil.copytree(TRAIN/'code',fixture/'code',ignore=shutil.ignore_patterns('__pycache__'))
    old=TRAIN/'_patch_backups/teacher-db-lock-001_001/data.py.before';target=fixture/'code/pose69train/data.py';target.write_bytes(old.read_bytes())
    config=json.loads((TRAIN/'config.json').read_text());config['workspace']='work';(fixture/'config.json').write_text(json.dumps(config))
    database=fixture/'work/data/index.sqlite';database.parent.mkdir(parents=True)
    # This earlier reproduction contains 100 committed labels from the old implementation.
    shutil.copyfile(BASE/'.cache/label_lock_probe_001/work/data/index.sqlite',database)
    connection=sqlite3.connect(database);connection.execute('INSERT INTO teacher_runs VALUES (?,?,?)',('fixture','existing-label-identity',0));connection.commit();connection.close()
    env_file=fixture/'.venv/environment.keep';env_file.parent.mkdir();env_file.write_bytes(b'existing installed environment remains untouched')
    weight=fixture/'work/cache/teachers/fixture/model.keep';weight.parent.mkdir(parents=True);weight.write_bytes(b'already downloaded bytes remain untouched')
    sentinels={p.relative_to(fixture).as_posix():sha(p) for p in [env_file,weight,fixture/'config.json']}
    script=fixture/'fix_teacher_db_lock.py';shutil.copyfile(BASE/'release/fix_teacher_db_lock.py',script)
    outputs=[]
    for expected in ['PATCH APPLIED; SELF-TEST PASSED','PATCH ALREADY APPLIED; SELF-TEST PASSED']:
        result=subprocess.run([sys.executable,'-B',str(script)],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
        outputs.append(result.stdout+result.stderr);assert result.returncode==0 and expected in result.stdout,result.stdout+result.stderr
    for name,h in sentinels.items():assert sha(fixture/name)==h
    receipts=list((fixture/'_patch_backups').glob('teacher-db-lock-001_*/receipt.json'));assert len(receipts)==1
    receipt=json.loads(receipts[0].read_text());assert receipt['database_before']==receipt['database_after']
    assert receipt['database_before']['saved_labels']=={'fixture':100}
    # Finish the interrupted metadata labeling using the patched iterator, skipping saved rows.
    runner=fixture/'finish_fixture.py';runner.write_text('''import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'code'))
from pose69train.data import Index
config=json.loads(Path(__file__).with_name('config.json').read_text());config['workspace']=str(Path(__file__).parent/'work')
index=Index(config);added=0
for n,row in enumerate(index.rows('train',shuffle=False),1):
    if not index.db.execute('SELECT 1 FROM pseudo WHERE id=?',(row['sample_id'],)).fetchone():
        index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('fixture',row['sample_id'],b'\\0',b'\\0'*8,b'\\0'*4));added+=1
    if n%100==0:index.db.commit();index.db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
index.db.commit();index.db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
assert added==3996
assert index.db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]==4096
index.close()
print('RESUMED ALL 4096 RECORDS; PRESERVED PREVIOUS 100')
''',encoding='utf-8')
    finished=subprocess.run([sys.executable,'-B',str(runner)],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
    assert finished.returncode==0,finished.stdout+finished.stderr
    (AUDIT/'installer_output.log').write_text('\n'.join(outputs)+finished.stdout,encoding='utf-8')
    result={'date':'2026-11-13','state':'passed','old_code_sha256':sha(old),'patched_code_sha256':sha(target),
      'existing_label_count_preserved':100,'resume_added_label_count':3996,'final_label_count':4096,'installer_idempotent':True,
      'config_unchanged':True,'environment_sentinel_unchanged':True,'downloaded_weight_sentinel_unchanged':True,
      'real_model_downloaded_or_loaded':False,'actual_cloud_server_accessed':False,'patch_script_bytes':script.stat().st_size,'patch_script_sha256':sha(script)}
    (AUDIT/'installer_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
