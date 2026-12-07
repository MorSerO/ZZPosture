"""Install into the last released program with 60100 labels and immutable sentinels."""
import hashlib,importlib.util,json,shutil,sqlite3,subprocess,sys,zipfile
from unittest.mock import patch
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for n in range(1,1000):
        folder=BASE/'.cache'/f'cooperation_install_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    root=folder/'pose69-training';root.mkdir();(root/'train.py').write_text('# isolated installer fixture\n')
    shutil.copytree(TRAIN/'code',root/'code',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(TRAIN/'schemas',root/'schemas')
    (root/'code/pose69train/cooperation.py').unlink()
    for name in ['teacher_io.py','teachers.py','cli.py','storage.py','image_cache.py']:
        shutil.copyfile(BASE/'方案归档/cooperation_before_001/code/pose69train'/name,root/'code/pose69train'/name)
    config=json.loads((TRAIN/'config.json').read_text());config['workspace']='work';(root/'config.json').write_text(json.dumps(config))
    dbpath=root/'work/data/index.sqlite';dbpath.parent.mkdir(parents=True);db=sqlite3.connect(dbpath)
    db.executescript('CREATE TABLE metadata(key TEXT,value TEXT);CREATE TABLE pseudo(teacher TEXT,id TEXT,indices BLOB,xy BLOB,scores BLOB);CREATE TABLE teacher_runs(teacher TEXT,signature TEXT,completed INTEGER);')
    db.execute('INSERT INTO metadata VALUES (?,?)',('fingerprint','existing-dataset'))
    db.executemany('INSERT INTO pseudo VALUES (?,?,?,?,?)',[('dwpose-l-384',str(n),b'\0',b'\0'*8,b'\0'*4) for n in range(60100)])
    db.execute('INSERT INTO teacher_runs VALUES (?,?,?)',('dwpose-l-384','existing-teacher-signature',0));db.commit();db.close()
    env=root/'.venv/keep';env.parent.mkdir();env.write_bytes(b'existing environment')
    weight=root/'work/cache/teachers/dwpose-l-384/keep';weight.parent.mkdir(parents=True);weight.write_bytes(b'existing downloaded model')
    sentinels={p.relative_to(root).as_posix():sha(p) for p in [env,weight,root/'config.json',dbpath]}
    with zipfile.ZipFile(BASE/'release/pose69-teacher-cooperation.zip') as archive:
        for name in archive.namelist():assert (root/name).resolve().is_relative_to(root.resolve())
        archive.extractall(root)
    logs=[]
    for expected in ['COOPERATION PATCH APPLIED; SELF-TEST PASSED','COOPERATION PATCH ALREADY APPLIED; SELF-TEST PASSED']:
        result=subprocess.run([sys.executable,'-B',str(root/'apply_teacher_cooperation.py')],cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
        logs.append(result.stdout+result.stderr);assert result.returncode==0 and expected in result.stdout,result.stdout+result.stderr
    for name,value in sentinels.items():assert sha(root/name)==value,'Unexpected original file change: '+name
    receipts=list((root/'_patch_backups').glob('teacher-cooperation-001_*/receipt.json'));assert len(receipts)==1
    receipt=json.loads(receipts[0].read_text());assert receipt['database_before']==receipt['database_after'] and receipt['database_before']['labels']=={'dwpose-l-384':60100}
    for name in ['data.py','teachers.py','teacher_io.py','teacher_sources.py','storage.py','image_cache.py','cooperation.py','cli.py']:assert sha(root/'code/pose69train'/name)==sha(TRAIN/'code/pose69train'/name)
    for name in ['teacher_io.py','teachers.py','cli.py','storage.py','image_cache.py']:
        shutil.copyfile(BASE/'方案归档/cooperation_before_001/code/pose69train'/name,root/'code/pose69train'/name)
    (root/'code/pose69train/cooperation.py').unlink()
    initial={name:(root/'code/pose69train'/name).read_bytes() for name in ['teacher_io.py','teachers.py','cli.py','storage.py','image_cache.py']}
    spec=importlib.util.spec_from_file_location('cooperation_installer_fixture',root/'apply_teacher_cooperation.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with patch.object(module,'self_test',side_effect=RuntimeError('injected self-test failure')):
        try:module.apply();raise AssertionError('Expected injected failure')
        except RuntimeError as error:assert str(error)=='injected self-test failure'
    for name,raw in initial.items():assert (root/'code/pose69train'/name).read_bytes()==raw
    assert not (root/'code/pose69train/cooperation.py').exists()
    custom=root/'code/pose69train/teacher_io.py';custom.write_bytes(initial['teacher_io.py']+b'\n# custom fixture\n')
    result=subprocess.run([sys.executable,'-B',str(root/'apply_teacher_cooperation.py')],cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
    assert result.returncode==1 and 'Unrecognized custom source' in result.stderr
    assert (root/'code/pose69train/cli.py').read_bytes()==initial['cli.py'] and not (root/'code/pose69train/cooperation.py').exists()
    for name,value in sentinels.items():assert sha(root/name)==value
    audit=BASE/'验收记录/teacher_collaboration_001';(audit/'installer_output.log').write_text('\n'.join(logs),encoding='utf-8')
    value={'date':'2026-11-14','state':'passed','existing_60100_labels_preserved':True,'original_database_bytes_unchanged':True,
        'environment_config_and_downloaded_model_unchanged':True,'source_backup_created':True,'idempotent':True,
        'existing_cursor_fix_preserved':True,'self_test_failure_rolls_back_sources':True,'unknown_custom_source_refused':True,
        'model_loaded_or_downloaded':False,'cloud_accessed':False}
    (audit/'installer_verification.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)
if __name__=='__main__':main()
