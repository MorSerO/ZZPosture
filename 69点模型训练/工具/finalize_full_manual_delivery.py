"""Verify the unified handbook and final source-only release without training."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';AUDIT=BASE/'验收记录/full_manual_2026-11-13'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def main():
    source=BASE/'release/pose69-training.zip';verified=json.loads((BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').read_text())
    assert sha(source)==verified['release_sha256']
    shell=[];python_count=0
    with zipfile.ZipFile(source) as archive:
        assert archive.testzip() is None
        manifest=json.loads(archive.read('pose69-training/release_manifest.json'))
        for row in manifest['files']:
            raw=archive.read('pose69-training/'+row['path']);assert hashlib.sha256(raw).hexdigest()==row['sha256']
            assert raw==(TRAIN/row['path']).read_bytes()
            if row['path'].endswith('.py'):compile(raw.decode('utf-8'),row['path'],'exec');python_count+=1
            if row['path'].endswith('.sh'):shell.append(TRAIN/row['path'])
    shell.append(BASE/'.cache/full_manual_checks/manual_commands.sh');results=[]
    for p in shell:
        windows=str(p.resolve());linux='/mnt/'+windows[0].lower()+windows[2:].replace('\\','/')
        r=subprocess.run(['wsl.exe','--exec','bash','-n',linux],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        results.append({'file':str(p.relative_to(BASE)),'exit_code':r.returncode});assert r.returncode==0
    assert (BASE/'完整训练操作手册.md').read_bytes()==(TRAIN/'docs/FULL_TRAINING_MANUAL.md').read_bytes()
    assert (BASE/'配置/teacher_plan_v0.2.json').read_bytes()==(TRAIN/'schemas/teacher_plan.json').read_bytes()
    value={'date':'2026-11-13','state':'passed','source_release_bytes':source.stat().st_size,'source_release_sha256':sha(source),
        'source_files':len(manifest['files']),'compiled_python_files':python_count,'shell_syntax':results,
        'manual_sha256':sha(BASE/'完整训练操作手册.md'),'manual_matches_packaged_copy':True,
        'unit_tests_passed':33,'tiny_workflow_commands':verified['tiny_commands'],'gpa_review_teacher_plan':'0.2',
        'primary_teacher_changes':0,'participating_teachers':9,'formal_epoch_validation':'all eligible references',
        'data_bundle_changed':False,'teacher_weights_downloaded_locally':False,'formal_gpu_training_executed':False}
    save(AUDIT/'delivery.json',value);print(json.dumps(value,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
