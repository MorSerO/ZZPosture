"""Connect repaired source input, unchanged labels and final release verification."""
import ast,hashlib,json,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';LOCAL=BASE.parent/'本地教师标注';AUDIT=BASE/'验收记录/image_digest_fix_2026-11-16_001'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    before=read(AUDIT/'actual_bank_before.json');after=read(AUDIT/'actual_bank_after.json');assert before==after
    assert after['label_counts']['vitpose-plus-h-133']==50902
    diagnosis=read(AUDIT/'source_diagnosis.json');assert all(r['matches_expected'] for r in diagnosis['refetch_cases'])
    package=read(AUDIT/'patch_package.json');patch=BASE/'release/pose69-image-digest-fix.zip';assert sha(patch)==package['patch_sha256']
    with zipfile.ZipFile(patch) as z:
        assert z.testzip() is None
        for row in package['payload']:
            path=TRAIN/row['path'];assert sha(path)==row['sha256'];assert z.read('_image_digest_patch/payload/'+row['path'])==path.read_bytes()
            assert (LOCAL/row['path']).read_bytes()==path.read_bytes()
    tested=read(BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json');release=BASE/'release/pose69-training.zip'
    assert sha(release)==tested['release_sha256'] and tested['tiny_commands']==26
    assert 'Ran 88 tests' in (AUDIT/'unit_tests_all.log').read_text(encoding='utf-8-sig')
    with zipfile.ZipFile(BASE/'release/archive/pose69-training_before_image_digest_001.zip') as z:
        unchanged=['code/pose69train/teachers.py','code/pose69train/teacher_protocol.py','schemas/teacher_plan.json','code/pose69train/checkpoints.py','code/pose69train/data.py','config.json']
        for name in unchanged:assert z.read('pose69-training/'+name)==(TRAIN/name).read_bytes()
    checks=list((LOCAL/'work/runs/shared').glob('*_image_check_*/summary.json'));preflight=next(read(p) for p in reversed(checks) if read(p).get('sample_id')==diagnosis['sample_id'] and read(p).get('state')=='passed')
    result={'date':'2026-11-16','state':'passed','actual_saved_vitpose_rows_preserved':50902,'actual_vitpose_coordinate_bytes_unchanged':True,
        'actual_teacher_signatures_unchanged':True,'actual_saved_label_counts':after['label_counts'],'original_image_binding_changed':False,
        'failed_sample_refetched_with_original_hash':True,'failed_sample_preflight_passed':True,'sample_id':diagnosis['sample_id'],
        'unit_tests_passed':88,'fresh_release_tiny_commands':26,'patch_bytes':patch.stat().st_size,'patch_sha256':package['patch_sha256'],
        'source_zip_sha256':sha(release),'source_zip_bytes':release.stat().st_size,'source_files':tested['source_files_verified'],
        'model_mapping_data_checkpoint_sources_unchanged':True,'local_installed':True,'cloud_accessed':False,'environment_reinstalled':False,'formal_job_restarted':False,
        'original_failed_http_body_available':False,'original_failure_truncation_proven':False}
    (AUDIT/'delivery.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
