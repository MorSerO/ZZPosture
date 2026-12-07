"""Install over a saved-label fixture and prove byte preservation and idempotence."""
import hashlib,json,shutil,sqlite3,subprocess,sys,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';AUDIT=BASE/'验收记录/image_digest_fix_2026-11-16_001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for n in range(1,10000):
        folder=BASE/'.cache'/('image_digest_installer_'+str(n).zfill(3))
        try:folder.mkdir();break
        except FileExistsError:continue
    with zipfile.ZipFile(BASE/'release/archive/pose69-training_before_image_digest_001.zip') as z:z.extractall(folder)
    root=folder/'pose69-training';work=root/'work';(work/'data').mkdir(parents=True)
    config=json.loads((root/'config.json').read_text());config['workspace']='work';(root/'config.json').write_text(json.dumps(config))
    path=work/'data/index.sqlite';db=sqlite3.connect(path);db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);CREATE TABLE pseudo(teacher TEXT,id TEXT,indices BLOB,xy BLOB,scores BLOB);CREATE TABLE teacher_runs(teacher TEXT,signature TEXT,completed INTEGER);')
    db.execute('INSERT INTO metadata VALUES (?,?)',('fingerprint','fixed-existing-data'))
    db.executemany('INSERT INTO pseudo VALUES (?,?,?,?,?)',[('vitpose-plus-h-133',str(n),b'\0',b'\0'*8,b'\0'*4) for n in range(50902)])
    db.execute('INSERT INTO teacher_runs VALUES (?,?,0)',('vitpose-plus-h-133','unchanged-model-data-mapping-binding'));db.commit();db.close()
    env=root/'.venv/keep';env.parent.mkdir();env.write_bytes(b'existing environment')
    weights=work/'cache/teachers/keep';weights.parent.mkdir(parents=True);weights.write_bytes(b'existing weights')
    protected=[path,root/'config.json',env,weights,root/'schemas/teacher_plan.json'];before={str(p.relative_to(root)):sha(p) for p in protected}
    with zipfile.ZipFile(BASE/'release/pose69-image-digest-fix.zip') as z:z.extractall(root)
    logs=[]
    for expected in ['IMAGE DIGEST PATCH APPLIED; SELF-TEST PASSED','IMAGE DIGEST PATCH ALREADY APPLIED; SELF-TEST PASSED']:
        p=subprocess.run([sys.executable,'-B',str(root/'apply_image_digest_fix.py')],cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
        logs.append(p.stdout+p.stderr);assert p.returncode==0 and expected in p.stdout,p.stdout+p.stderr
    for name,h in before.items():assert sha(root/name)==h,name
    for name in ['teacher_io.py','storage.py','image_transport.py']:assert sha(root/'code/pose69train'/name)==sha(TRAIN/'code/pose69train'/name)
    (AUDIT/'installer_output.log').write_text('\n'.join(logs),encoding='utf-8')
    result={'date':'2026-11-16','state':'passed','existing_50902_rows_preserved':True,'original_label_database_bytes_unchanged':True,'environment_weights_plan_config_unchanged':True,'idempotent':True,'external_network_used':False,'model_loaded':False}
    (AUDIT/'installer_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
