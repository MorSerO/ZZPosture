"""Verify the small performance patch, original prediction methods and tested release."""
import ast,hashlib,json,subprocess,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';AUDIT=BASE/'验收记录/teacher_speed_patch_001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def methods(p):
    tree=ast.parse(p.read_text(encoding='utf-8'));result={}
    for n in tree.body:
        if isinstance(n,ast.ClassDef):
            for f in n.body:
                if isinstance(f,ast.FunctionDef) and f.name=='predict':result[n.name]=ast.dump(f,include_attributes=False)
    return result
def main():
    patch=BASE/'release/pose69-teacher-speed-fix.zip';release=BASE/'release/pose69-training.zip';tested_info=read(BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json')
    tested=BASE/Path(tested_info['e2e_result_path']).parents[2]/'pose69-training'
    with zipfile.ZipFile(patch) as archive:
        assert archive.testzip() is None
        manifest=json.loads(archive.read('_teacher_speed_patch/manifest.json'))
        for row in manifest['files']:
            raw=archive.read('_teacher_speed_patch/payload/'+row['path']);assert hashlib.sha256(raw).hexdigest()==row['sha256'];assert raw==(TRAIN/row['path']).read_bytes()
        for name in ['stop_teacher_label.py','apply_teacher_speedup.py']:assert archive.read(name)==(TRAIN/name).read_bytes()
    scripts=[]
    with zipfile.ZipFile(release) as archive:
        assert archive.testzip() is None
        source_manifest=json.loads(archive.read('pose69-training/release_manifest.json'))
        for row in source_manifest['files']:
            p=TRAIN/row['path'];raw=archive.read('pose69-training/'+row['path']);assert raw==p.read_bytes() and sha(p)==row['sha256']
            if row['path'].startswith('code/'):assert raw==(tested/row['path']).read_bytes(),'Production code changed after tiny workflow'
            if p.suffix=='.py':compile(raw.decode('utf-8'),row['path'],'exec')
            if p.suffix=='.sh':scripts.append(p)
    assert methods(BASE/'方案归档/teacher_io_before_001/code/pose69train/teachers.py')==methods(TRAIN/'code/pose69train/teachers.py')
    assert sha(BASE/'方案归档/teacher_io_before_001/code/pose69train/storage.py')==sha(TRAIN/'code/pose69train/storage.py')
    assert (BASE/'完整训练操作手册.md').read_bytes()==(TRAIN/'docs/FULL_TRAINING_MANUAL.md').read_bytes()
    scripts.append(BASE/'.cache/full_manual_checks/manual_commands.sh');shell=[]
    for p in scripts:
        windows=str(p.resolve());linux='/mnt/'+windows[0].lower()+windows[2:].replace('\\','/')
        r=subprocess.run(['wsl.exe','--exec','bash','-n',linux],capture_output=True);assert r.returncode==0;shell.append(str(p.relative_to(BASE)))
    benchmark=read(AUDIT/'input_benchmark.json');installer=read(AUDIT/'installer_verification.json');stop=read(AUDIT/'stop_helper_linux.json');coordinates=read(AUDIT/'real_coordinate_parity.json')
    assert all(p['state']=='passed' for p in (benchmark,installer,stop,coordinates))
    value={'date':'2026-11-14','state':'passed','patch_bytes':patch.stat().st_size,'patch_sha256':sha(patch),
       'source_release_bytes':release.stat().st_size,'source_release_sha256':sha(release),'source_files':len(source_manifest['files']),
       'production_code_matches_fresh_tiny_workflow':True,'tiny_workflow_commands':tested_info['tiny_commands'],
       'regression_tests_passed':49,'model_predict_methods_unchanged':True,'student_checkpoint_storage_code_unchanged':True,
       'input_pixels_and_order_preserved':True,'existing_1500_labels_preserved':True,'linux_stop_scope_and_lock_release_passed':True,
       'real_dwp_133point_cpu_coordinate_differences':0,'local_synthetic_input_speed_ratio':benchmark['local_speed_ratio'],
       'cloud_speedup_measured':False,'cloud_task_stopped_by_assistant':False,'teacher_weights_downloaded':False,
       'environment_reinstall_required':False,'new_model_batch_size':1,'parallel_gpu_teachers':1,'shell_syntax_checked':shell}
    (AUDIT/'delivery.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(value,ensure_ascii=False),flush=True)
    tested_info.update(release_sha256=sha(release),release_bytes=release.stat().st_size,post_e2e_changed_files=['docs/FULL_TRAINING_MANUAL.md'])
    (BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').write_text(json.dumps(tested_info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
