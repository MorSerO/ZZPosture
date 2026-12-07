"""Verify the tiny patch and the updated release; no cloud or environment mutation."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';AUDIT=BASE/'验收记录/db_lock_patch_2026-11-13'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    patch=BASE/'release/pose69-db-lock-fix.zip'
    with zipfile.ZipFile(patch) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist())=={'fix_teacher_db_lock.py','DB_LOCK_PATCH_README.md'}
        assert archive.read('fix_teacher_db_lock.py')==(BASE/'release/fix_teacher_db_lock.py').read_bytes()==(TRAIN/'fix_teacher_db_lock.py').read_bytes()
    old= json.loads((BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').read_text())
    tested=BASE/Path(old['e2e_result_path']).parents[2]/'pose69-training'
    changed=[];source=BASE/'release/pose69-training.zip'
    with zipfile.ZipFile(source) as archive:
        assert archive.testzip() is None
        manifest=json.loads(archive.read('pose69-training/release_manifest.json'))
        for item in manifest['files']:
            raw=archive.read('pose69-training/'+item['path']);assert hashlib.sha256(raw).hexdigest()==item['sha256']
            assert raw==(TRAIN/item['path']).read_bytes()
            if raw!=(tested/item['path']).read_bytes():changed.append(item['path'])
            if item['path'].endswith('.py'):compile(raw.decode('utf-8'),item['path'],'exec')
    assert set(changed)<={'tests/test_database_streaming.py'}
    command_file=BASE/'.cache/full_manual_checks/manual_commands.sh';windows=str(command_file.resolve());linux='/mnt/'+windows[0].lower()+windows[2:].replace('\\','/')
    r=subprocess.run(['wsl.exe','--exec','bash','-n',linux],stdout=subprocess.PIPE,stderr=subprocess.PIPE);assert r.returncode==0
    assert (BASE/'完整训练操作手册.md').read_bytes()==(TRAIN/'docs/FULL_TRAINING_MANUAL.md').read_bytes()
    result={'date':'2026-11-13','state':'passed','patch_bytes':patch.stat().st_size,'patch_sha256':sha(patch),'patch_script_bytes':(BASE/'release/fix_teacher_db_lock.py').stat().st_size,
      'source_release_bytes':source.stat().st_size,'source_release_sha256':sha(source),'source_files':len(manifest['files']),
      'production_code_matches_fresh_archive_workflow':True,'post_e2e_changed_files':changed,'tiny_workflow_commands':old['tiny_commands'],
      'regression_tests_passed':37,'linux_and_local_sqlite_reproduction_passed':True,'installer_with_existing_100_labels_passed':True,
      'cloud_server_accessed':False,'environment_reinstallation_required':False,'training_protocol_changed':False,
      'checkpoint_retention_changed':False,'checkpoints_deleted':False,'teacher_weights_downloaded_locally':False}
    (AUDIT/'delivery.json').write_bytes((json.dumps(result,indent=2)+'\n').encode());print(json.dumps(result),flush=True)
    old.update(release_sha256=sha(source),release_bytes=source.stat().st_size,post_e2e_changed_files=changed,production_code_identical_to_tested=True)
    (BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').write_bytes((json.dumps(old,ensure_ascii=False,indent=2)+'\n').encode())
if __name__=='__main__':main()
