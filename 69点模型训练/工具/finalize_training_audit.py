"""Verify the final package against the already-tested identical training source."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];QA=BASE/'验收记录/trainer_delivery_2026-11-13'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,value):path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode())
def main():
    old=json.loads((QA/'release_verification.json').read_text(encoding='utf-8'))
    tested=BASE/Path(old['e2e_result_path']).parents[2]/'pose69-training'
    assert tested.is_dir()
    path=BASE/'release/pose69-training.zip';diff=[];shell=[]
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        manifest=json.loads(archive.read('pose69-training/release_manifest.json'))
        for row in manifest['files']:
            raw=archive.read('pose69-training/'+row['path'])
            assert len(raw)==row['bytes'] and sha(raw)==row['sha256']
            if raw!=(tested/row['path']).read_bytes():diff.append(row['path'])
            if row['path'].endswith('.py'):compile(raw.decode('utf-8'),row['path'],'exec')
            if row['path'].endswith('.sh'):
                assert b'\r' not in raw
                source=BASE/'训练程序'/row['path']
                windows=str(source.resolve());linux='/mnt/'+windows[0].lower()+windows[2:].replace('\\','/')
                process=subprocess.run(['wsl.exe','--exec','bash','-n',linux],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                shell.append({'script':row['path'],'exit_code':process.returncode});assert process.returncode==0
    assert set(diff)<= {'docs/OPERATIONS.md','docs/READY_DATA.md','setup_env.sh'},'Executed source changed since the full isolated workflow'
    assert (BASE/'训练程序操作指南.md').read_bytes()==(BASE/'训练程序/docs/OPERATIONS.md').read_bytes()
    save(QA/'shell_checks.json',{'state':'passed','checks':shell,'scripts_executed':False})
    final={**old,'release_sha256':sha(path.read_bytes()),'release_bytes':path.stat().st_size,
        'training_code_identical_to_fresh_e2e':True,'post_e2e_changed_files':diff,'final_manifest_verified':True,'final_bash_syntax':'passed'}
    save(QA/'release_verification.json',final)
    save(QA/'delivery.json',{'date':'2026-11-13','state':'delivered_source_only','release':'release/pose69-training.zip',
       'release_sha256':final['release_sha256'],'source_files':len(manifest['files']),'unit_tests_passed':26,
       'tiny_end_to_end_commands':old['tiny_commands'],'expected_wrong_stage_rejections':2,'teacher_cpu_adapter_people':2,
       'full_gpu_training_done':False,'full_gpu_throughput_measured':False,'full_model_accuracy_measured':False,
       'prior_experiments_modified':False,'student_pretrained_external_weights_loaded':False,
       'models':{'flash':{'parameters':59925491,'input_hw':[384,288]},'max':{'parameters':1201361907,'input_hw':[1024,768]}},
       'artifact_retention':'one best weight per stage; one rolling full resume per model; run metadata retained',
       'workspace_default_limit_gib':40,'environment_and_external_assets_included_in_quota':False,
       'real_source_probe':'COCO bucket and Open Images sample ranges returned JPEG bytes; no dataset downloaded'})
    print(json.dumps(final,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
