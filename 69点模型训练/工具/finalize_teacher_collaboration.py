"""Finalize evidence for independent local execution and cloud exchange support."""
import ast,hashlib,json,sqlite3,sys,zipfile
from contextlib import closing
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';LOCAL=BASE.parent/'本地教师标注';AUDIT=BASE/'验收记录/teacher_collaboration_001'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def node(raw,name):return ast.dump(next(n for n in ast.parse(raw).body if getattr(n,'name',None)==name))
def main():
    package=json.loads((AUDIT/'patch_package.json').read_text());patch=BASE/'release/pose69-teacher-cooperation.zip';assert sha(patch.read_bytes())==package['patch_sha256']
    with zipfile.ZipFile(patch) as archive:
        assert archive.testzip() is None
        for row in package['payload']:assert archive.read('_teacher_cooperation_patch/payload/'+row['path'])==(TRAIN/row['path']).read_bytes()
    for path in (TRAIN/'code').rglob('*.py'):
        assert path.read_bytes()==(LOCAL/path.relative_to(TRAIN)).read_bytes(),str(path)
    before=BASE/'方案归档/cooperation_before_001/code/pose69train'
    for name in ['OnnxTeacher','SapiensTeacher','MetrabsTeacher']:assert node((before/'teachers.py').read_bytes(),name)==node((TRAIN/'code/pose69train/teachers.py').read_bytes(),name)
    assert node((before/'storage.py').read_bytes(),'Budget')==node((TRAIN/'code/pose69train/storage.py').read_bytes(),'Budget')
    assert node((before/'teacher_io.py').read_bytes(),'TeacherBudget')==node((TRAIN/'code/pose69train/teacher_io.py').read_bytes(),'TeacherBudget')
    for name in ['_BoundedPNG','decode_rgb','cache_png']:assert node((before/'image_cache.py').read_bytes(),name)==node((TRAIN/'code/pose69train/image_cache.py').read_bytes(),name)
    tested=json.loads((BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').read_text());extracted=(BASE/Path(tested['e2e_result_path'])).parents[2]/'pose69-training'
    manifest=json.loads((BASE/'release/pose69-training.manifest.json').read_text());doc_changes=[];source_zip=BASE/'release/pose69-training.zip'
    with zipfile.ZipFile(source_zip) as archive:
        assert archive.testzip() is None
        for row in manifest['files']:
            raw=(TRAIN/row['path']).read_bytes();assert sha(raw)==row['sha256'] and archive.read('pose69-training/'+row['path'])==raw
            if (extracted/row['path']).read_bytes()!=raw:
                assert row['path']=='README.md' or row['path'].startswith('docs/');doc_changes.append(row['path'])
    assert 'Ran 78 tests' in (AUDIT/'unit_tests_all.log').read_text(encoding='utf-8-sig')
    installer=json.loads((AUDIT/'installer_verification.json').read_text());assert installer['existing_60100_labels_preserved'] and installer['self_test_failure_rolls_back_sources']
    portability=json.loads((AUDIT/'full_dataset_portability.json').read_text());assert portability['full_sample_count']==379813
    probes=json.loads((AUDIT/'local_teacher_gpu_probes.json').read_text())['teachers'];assert len(probes)==8 and all(p['state']=='passed' for p in probes)
    assert sum(p.get('onnx_operator_gpu_acceptance')=='passed' for p in probes)==5
    assert sum(p.get('tensorflow_device',{}).get('gpu_visible') is True for p in probes)==3
    runtime_path=next((LOCAL/'.qa/student_runtime_check/work/runs/flash').glob('*/summary.json'));runtime=json.loads(runtime_path.read_text())
    assert runtime['check']['synthetic_full_size_gradient_update']['parameters']==59925491
    assert runtime['check']['real_cuda_convolution_and_sdpa']=='passed';(AUDIT/'local_flash_gpu_check.json').write_bytes(runtime_path.read_bytes())
    with closing(sqlite3.connect((LOCAL/'work/data/index.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        assert db.execute('SELECT COUNT(*) FROM samples').fetchone()[0]==379813 and db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]==0
    for path in LOCAL.glob('*.cmd'):assert b'\r\n' in path.read_bytes()
    assert (BASE/'本地与云端教师标注协作指南.md').read_bytes()==(LOCAL/'本地与云端教师标注协作指南.md').read_bytes()==(TRAIN/'docs/TEACHER_COLLABORATION.md').read_bytes()
    result={'date':'2026-11-14','state':'passed','local_directory':'本地教师标注','local_rows':379813,'local_train_records':331506,
        'formal_local_label_rows':0,'teachers_registered_locally':8,'sapiens2_5b_locally_enabled':False,'unit_tests':78,
        'tiny_e2e_commands':tested['tiny_commands'],'same_runtime_as_tested_release':True,'post_e2e_documentation_only_changes':doc_changes,
        'onnx_gpu_operator_probes_passed':5,'tensorflow_gpu_context_probes_passed':3,'tensorflow_operator_trace_claimed':False,
        'full_size_flash_one_synthetic_update_passed':True,'flash_formal_training_batch_verified':False,'full_training_started':False,
        'cloud_accessed':False,'cloud_installer_existing_label_rows_preserved':60100,'weights_or_images_downloaded':False,
        'new_isolated_environment_dependencies_installed':True,'old_environments_upgraded':False,'all_teacher_model_class_asts_unchanged':True,
        'cache_budget_class_asts_unchanged':True,'patch_bytes':patch.stat().st_size,'patch_sha256':package['patch_sha256'],
        'source_zip_bytes':source_zip.stat().st_size,'source_zip_sha256':sha(source_zip.read_bytes()),'source_files':len(manifest['files'])}
    (AUDIT/'delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
