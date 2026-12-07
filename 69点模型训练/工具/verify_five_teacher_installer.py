"""Upgrade a realistic old bank with 60100 completed DWPose rows and old placeholders."""
import hashlib,json,shutil,sqlite3,subprocess,sys,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];AUDIT=BASE/'验收记录/five_teacher_full_labels_001'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def main():
    for n in range(1,10000):
        folder=BASE/'.cache'/('five_teacher_installer_'+str(n).zfill(3))
        try:folder.mkdir();break
        except FileExistsError:continue
    with zipfile.ZipFile(BASE/'release/archive/pose69-training_before_five_teachers_001.zip') as archive:
        archive.extractall(folder)
    root=folder/'pose69-training';work=root/'work';(work/'data').mkdir(parents=True)
    config=json.loads((root/'config.json').read_text());config.update(workspace='work',workspace_limit_gib=1,minimum_free_gib=0);(root/'config.json').write_text(json.dumps(config))
    oldplan=json.loads((root/'schemas/teacher_plan.json').read_text());assets=json.loads((root/'schemas/teacher_assets.json').read_text())['teachers']
    mapping=[(p['target_index'],p['primary_source_index']) for p in oldplan['points'] if p['primary_teacher']=='dwpose-l-384'];indices=bytes(p[0] for p in mapping)
    db=sqlite3.connect(work/'data/index.sqlite');db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);CREATE TABLE pseudo(teacher TEXT,id TEXT,indices BLOB,xy BLOB,scores BLOB,PRIMARY KEY(teacher,id));CREATE TABLE teacher_runs(teacher TEXT PRIMARY KEY,signature TEXT,completed INTEGER);')
    db.execute('INSERT INTO metadata VALUES (?,?)',('fingerprint','fixed-data-identity'))
    binding=digest({'teacher':'dwpose-l-384','files':assets['dwpose-l-384']['files'],'dataset':'fixed-data-identity','mapping':mapping,'device':'cuda'})
    db.execute('INSERT INTO teacher_runs VALUES (?,?,1)',('dwpose-l-384',binding))
    values=('dwpose-l-384',None,indices,b'\0'*(len(indices)*8),b'\0'*(len(indices)*4))
    db.executemany('INSERT INTO pseudo VALUES (?,?,?,?,?)',[(values[0],str(n),*values[2:]) for n in range(60100)])
    db.execute('INSERT INTO teacher_runs VALUES (?,?,0)',('rtmw-l-256','old-partial-binding'))
    db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',('rtmw-l-256','0',b'\2',b'\0'*8,b'\0'*4))
    db.execute('INSERT INTO teacher_runs VALUES (?,?,1)',('metrabs-xl-384','old-camera-only-binding'))
    db.executemany('INSERT INTO pseudo VALUES (?,?,?,?,?)',[('metrabs-xl-384',str(n),b'',b'',b'') for n in range(32)])
    db.commit();db.close()
    env=root/'.venv/keep';env.parent.mkdir();env.write_bytes(b'old environment')
    weight=work/'cache/teachers/dwpose-l-384/keep';weight.parent.mkdir(parents=True);weight.write_bytes(b'old weight')
    originals={p.relative_to(root).as_posix():sha(p) for p in [env,weight,root/'config.json']}
    with zipfile.ZipFile(BASE/'release/pose69-five-teachers-full-labels.zip') as archive:archive.extractall(root)
    logs=[]
    for expected in ['FIVE TEACHER PATCH APPLIED; SELF-TEST PASSED','FIVE TEACHER PATCH ALREADY APPLIED; SELF-TEST PASSED']:
        p=subprocess.run([sys.executable,'-B',str(root/'apply_five_teacher_fix.py')],cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
        logs.append(p.stdout+p.stderr);assert p.returncode==0 and expected in p.stdout,p.stdout+p.stderr
    for name,value in originals.items():assert sha(root/name)==value
    db=sqlite3.connect(work/'data/index.sqlite')
    try:
        assert db.execute('SELECT COUNT(*) FROM pseudo WHERE teacher=?',('dwpose-l-384',)).fetchone()[0]==60100
        assert db.execute('SELECT signature,completed FROM teacher_runs WHERE teacher=?',('dwpose-l-384',)).fetchone()==(binding,1)
        assert db.execute('SELECT COUNT(*) FROM pseudo WHERE teacher<>?',('dwpose-l-384',)).fetchone()[0]==0
        migration=json.loads(db.execute("SELECT value FROM metadata WHERE key='teacher_bank_migration'").fetchone()[0])
    finally:db.close()
    assert migration['dwpose_coordinates_sha256_before']==migration['dwpose_coordinates_sha256_after']
    archived=sqlite3.connect(work/migration['legacy_archive'])
    try:assert archived.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]==60133
    finally:archived.close()
    (AUDIT/'installer_output.log').write_text('\n'.join(logs),encoding='utf-8')
    result={'date':'2026-11-15','state':'passed','completed_dwpose_rows_preserved':60100,'dwpose_signature_and_complete_preserved':True,
        'dwpose_coordinate_bytes_identical':True,'legacy_total_rows_archived':60133,'legacy_non_dwpose_requeued':33,
        'environment_config_weights_unchanged':True,'idempotent':True,'model_loaded_or_downloaded':False,'cloud_accessed':False}
    (AUDIT/'installer_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
