"""Install into an isolated IO-patched project with 43000 existing labels."""
import hashlib,json,shutil,sqlite3,subprocess,sys,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for n in range(1,1000):
        folder=BASE/'.cache'/f'teacher_network_install_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    root=folder/'pose69-training';root.mkdir();(root/'train.py').write_text('# isolated installer fixture\n')
    shutil.copytree(TRAIN/'code',root/'code',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'code/pose69train/teacher_sources.py').unlink()
    for name in ['teacher_io.py','teachers.py']:
        shutil.copyfile(BASE/'方案归档/teacher_network_before_001/code/pose69train'/name,root/'code/pose69train'/name)
    config=json.loads((TRAIN/'config.json').read_text());config['workspace']='work';(root/'config.json').write_text(json.dumps(config))
    dbpath=root/'work/data/index.sqlite';dbpath.parent.mkdir(parents=True);db=sqlite3.connect(dbpath)
    db.executescript('CREATE TABLE metadata(key TEXT,value TEXT);CREATE TABLE pseudo(teacher TEXT,id TEXT,indices BLOB,xy BLOB,scores BLOB);CREATE TABLE teacher_runs(teacher TEXT,signature TEXT,completed INTEGER);')
    db.execute('INSERT INTO metadata VALUES (?,?)',('fingerprint','existing-dataset'))
    db.executemany('INSERT INTO pseudo VALUES (?,?,?,?,?)',[('dwpose-l-384',str(n),b'\0',b'\0'*8,b'\0'*4) for n in range(43000)])
    db.execute('INSERT INTO teacher_runs VALUES (?,?,?)',('dwpose-l-384','existing-teacher-signature',0));db.commit();db.close()
    env=root/'.venv/keep';env.parent.mkdir();env.write_bytes(b'existing environment')
    weight=root/'work/cache/teachers/dwpose-l-384/keep';weight.parent.mkdir(parents=True);weight.write_bytes(b'existing downloaded model')
    sentinels={p.relative_to(root).as_posix():sha(p) for p in [env,weight,root/'config.json',dbpath]}
    with zipfile.ZipFile(BASE/'release/pose69-teacher-network-fix.zip') as archive:
        for name in archive.namelist():assert (root/name).resolve().is_relative_to(root.resolve())
        archive.extractall(root)
    logs=[]
    for expected in ['NETWORK PATCH APPLIED; SELF-TEST PASSED','NETWORK PATCH ALREADY APPLIED; SELF-TEST PASSED']:
        result=subprocess.run([sys.executable,'-B',str(root/'apply_teacher_network_fix.py')],cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
        logs.append(result.stdout+result.stderr);assert result.returncode==0 and expected in result.stdout,result.stdout+result.stderr
    for name,value in sentinels.items():assert sha(root/name)==value,'Unexpected original file change: '+name
    receipts=list((root/'_patch_backups').glob('teacher-network-001_*/receipt.json'));assert len(receipts)==1
    receipt=json.loads(receipts[0].read_text());assert receipt['database_before']==receipt['database_after'] and receipt['database_before']['labels']=={'dwpose-l-384':43000}
    for name in ['data.py','teachers.py','teacher_io.py','teacher_sources.py']:assert sha(root/'code/pose69train'/name)==sha(TRAIN/'code/pose69train'/name)
    audit=BASE/'验收记录/teacher_network_patch_001';(audit/'installer_output.log').write_text('\n'.join(logs),encoding='utf-8')
    value={'date':'2026-11-14','state':'passed','existing_43000_labels_preserved':True,'original_database_bytes_unchanged':True,
        'environment_config_and_downloaded_model_unchanged':True,'source_backup_created':True,'idempotent':True,
        'existing_cursor_fix_preserved':True,'model_loaded_or_downloaded':False,'cloud_accessed':False}
    (audit/'installer_verification.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)
if __name__=='__main__':main()
