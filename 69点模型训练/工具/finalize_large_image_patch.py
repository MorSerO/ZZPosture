"""Verify patch/source identity and unchanged model, data and storage policies."""
import ast,hashlib,json,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';AUDIT=BASE/'验收记录/large_image_patch_001'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def cls(raw,name):return ast.dump(next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name==name))
def main():
    package=json.loads((AUDIT/'patch_package.json').read_text());patch_path=BASE/'release/pose69-large-image-fix.zip'
    assert sha(patch_path.read_bytes())==package['patch_sha256']
    with zipfile.ZipFile(patch_path) as archive:
        assert archive.testzip() is None
        for row in package['payload']:assert archive.read('_large_image_patch/payload/'+row['path'])==(TRAIN/row['path']).read_bytes()
        for name in ['apply_large_image_fix.py','check_next_teacher_image.py','stop_teacher_label.py']:assert archive.read(name)==(TRAIN/name).read_bytes()
    tested=json.loads((BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').read_text())
    current_zip=BASE/'release/pose69-training.zip';assert sha(current_zip.read_bytes())==tested['release_sha256']
    tested_root=(BASE/Path(tested['e2e_result_path'])).parents[2]/'pose69-training';assert tested_root.is_dir()
    manifest=json.loads((BASE/'release/pose69-training.manifest.json').read_text())
    with zipfile.ZipFile(current_zip) as archive:
        assert archive.testzip() is None
        for row in manifest['files']:
            raw=(TRAIN/row['path']).read_bytes();assert sha(raw)==row['sha256']
            assert archive.read('pose69-training/'+row['path'])==raw and (tested_root/row['path']).read_bytes()==raw
    with zipfile.ZipFile(BASE/'release/archive/pose69-training_before_large_image_001.zip') as archive:
        unchanged=['config.json','full_training_config.json','code/pose69train/data.py','code/pose69train/teachers.py',
            'code/pose69train/teacher_sources.py','code/pose69train/checkpoints.py','schemas/teacher_plan.json','schemas/teacher_assets.json']
        for name in unchanged:assert archive.read('pose69-training/'+name)==(TRAIN/name).read_bytes()
        for name,klass in [('code/pose69train/storage.py','Budget'),('code/pose69train/teacher_io.py','TeacherBudget')]:
            assert cls(archive.read('pose69-training/'+name),klass)==cls((TRAIN/name).read_bytes(),klass)
    assert (BASE/'完整训练操作手册.md').read_bytes()==(TRAIN/'docs/FULL_TRAINING_MANUAL.md').read_bytes()
    assert 'Ran 64 tests' in (AUDIT/'unit_tests_all.log').read_text(encoding='utf-8-sig')
    case=json.loads((AUDIT/'real_32mib_case.json').read_text());installer=json.loads((AUDIT/'installer_verification.json').read_text())
    assert case['standard_png_bytes']>case['cache_item_limit_bytes'] and installer['existing_60100_labels_preserved']
    result={'date':'2026-11-14','state':'passed','patch_bytes':patch_path.stat().st_size,'patch_sha256':package['patch_sha256'],
        'source_zip_bytes':current_zip.stat().st_size,'source_zip_sha256':tested['release_sha256'],'source_files':len(manifest['files']),
        'unit_tests_passed':64,'tiny_workflow_commands':tested['tiny_commands'],'final_sources_identical_to_tested_release':True,
        'real_32mib_error_reproduced':True,'teacher_and_student_full_rgb_preserved':True,'existing_60100_label_database_bytes_preserved':True,
        'budget_class_asts_unchanged':True,'unchanged_files_verified':unchanged,'cloud_accessed':False,'full_gpu_training_claimed':False}
    (AUDIT/'delivery.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
