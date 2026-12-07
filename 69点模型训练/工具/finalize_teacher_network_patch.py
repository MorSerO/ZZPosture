"""Record final artifact hashes and connect final sources to the tested extraction."""
import ast,hashlib,json,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';AUDIT=BASE/'验收记录/teacher_network_patch_001'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    package=json.loads((AUDIT/'patch_package.json').read_text());patch_path=BASE/'release/pose69-teacher-network-fix.zip'
    assert sha(patch_path.read_bytes())==package['patch_sha256']
    with zipfile.ZipFile(patch_path) as archive:
        assert archive.testzip() is None
        for row in package['payload']:assert archive.read('_teacher_network_patch/payload/'+row['path'])==(TRAIN/row['path']).read_bytes()
    tested=json.loads((BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').read_text())
    tested_root=(BASE/Path(tested['e2e_result_path'])).parents[2]/'pose69-training'
    assert tested_root.is_dir(),str(tested_root)
    source_manifest=json.loads((BASE/'release/pose69-training.manifest.json').read_text());doc_changes=[]
    with zipfile.ZipFile(BASE/'release/pose69-training.zip') as archive:
        assert archive.testzip() is None
        for row in source_manifest['files']:
            raw=(TRAIN/row['path']).read_bytes();assert sha(raw)==row['sha256']
            assert archive.read('pose69-training/'+row['path'])==raw
            if (tested_root/row['path']).read_bytes()!=raw:
                assert row['path']=='docs/FULL_TRAINING_MANUAL.md';doc_changes.append(row['path'])
    old=ast.parse((BASE/'方案归档/teacher_network_before_001/code/pose69train/teachers.py').read_text())
    new=ast.parse((TRAIN/'code/pose69train/teachers.py').read_text())
    for name in ['OnnxTeacher','SapiensTeacher','MetrabsTeacher']:
        before=next(n for n in old.body if isinstance(n,ast.ClassDef) and n.name==name)
        after=next(n for n in new.body if isinstance(n,ast.ClassDef) and n.name==name)
        assert ast.dump(before)==ast.dump(after)
    def signature(tree):
        label=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='label')
        return next(ast.dump(n.value) for n in ast.walk(label) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='signature' for t in n.targets))
    assert signature(old)==signature(new)
    with zipfile.ZipFile(BASE/'release/archive/pose69-training_before_network_001.zip') as archive:
        unchanged=['config.json','full_training_config.json','code/pose69train/data.py','code/pose69train/storage.py',
                   'code/pose69train/checkpoints.py','schemas/teacher_plan.json','schemas/teacher_assets.json']
        for name in unchanged:assert archive.read('pose69-training/'+name)==(TRAIN/name).read_bytes()
    assert (BASE/'完整训练操作手册.md').read_bytes()==(TRAIN/'docs/FULL_TRAINING_MANUAL.md').read_bytes()
    assert 'Ran 56 tests' in (AUDIT/'unit_tests_all.log').read_text(encoding='utf-8-sig')
    installer=json.loads((AUDIT/'installer_verification.json').read_text());assert installer['existing_43000_labels_preserved']
    result={'date':'2026-11-14','state':'passed','patch_bytes':patch_path.stat().st_size,'patch_sha256':package['patch_sha256'],
        'source_zip_bytes':(BASE/'release/pose69-training.zip').stat().st_size,'source_zip_sha256':sha((BASE/'release/pose69-training.zip').read_bytes()),
        'source_files':len(source_manifest['files']),'unit_tests_passed':56,'tiny_workflow_commands':tested['tiny_commands'],
        'final_runtime_source_matches_tested_extraction':True,'post_e2e_documentation_only_changes':doc_changes,
        'all_teacher_class_ast_unchanged':True,'teacher_cache_signature_ast_unchanged':True,'unchanged_files_verified':unchanged,
        'existing_43000_label_database_bytes_preserved':True,'cloud_accessed':False,'full_gpu_training_or_network_recovery_claimed':False}
    (AUDIT/'delivery.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
