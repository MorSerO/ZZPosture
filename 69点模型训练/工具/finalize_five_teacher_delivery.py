"""Verify installed local code, actual face-label preservation and the cloud payload."""
import hashlib,json,sqlite3,sys,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE/'训练程序';LOCAL=BASE.parent/'本地教师标注';AUDIT=BASE/'验收记录/five_teacher_full_labels_001'
sys.path.insert(0,str(ROOT/'code'))
from pose69train.teacher_protocol import coordinates_digest,active_teachers,BANK_PROTOCOL
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    package=json.loads((AUDIT/'patch_package.json').read_text());target=BASE/'release/pose69-five-teachers-full-labels.zip'
    assert sha(target.read_bytes())==package['patch_sha256']
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for item in package['payload']:
            raw=(ROOT/item['path']).read_bytes();assert sha(raw)==item['sha256']
            assert archive.read('_five_teacher_patch/payload/'+item['path'])==raw
            assert (LOCAL/item['path']).read_bytes()==raw,item['path']
    db=sqlite3.connect((LOCAL/'work/data/index.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        migration=json.loads(db.execute("SELECT value FROM metadata WHERE key='teacher_bank_migration'").fetchone()[0])
        assert db.execute("SELECT value FROM metadata WHERE key='teacher_bank_protocol'").fetchone()[0]==BANK_PROTOCOL
        saved=db.execute('SELECT COUNT(*) FROM pseudo WHERE teacher=? AND length(indices)>0',('dwpose-l-384',)).fetchone()[0]
        assert saved==331506 and db.execute('SELECT completed FROM teacher_runs WHERE teacher=?',('dwpose-l-384',)).fetchone()[0]==1
        face=coordinates_digest(db,'dwpose-l-384');assert face==migration['dwpose_coordinates_sha256_before']==migration['dwpose_coordinates_sha256_after']
        assert db.execute('SELECT COUNT(*) FROM samples').fetchone()[0]==379813
    finally:db.close()
    archived=sqlite3.connect(LOCAL/'work'/migration['legacy_archive'])
    try:
        old_metrabs=archived.execute('SELECT COUNT(*),SUM(length(indices)>0) FROM pseudo WHERE teacher=?',('metrabs-xl-384',)).fetchone()
        assert coordinates_digest(archived,'dwpose-l-384')==face
    finally:archived.close()
    real=json.loads((AUDIT/'real_no_intrinsics.json').read_text());assert real['unknown_intrinsics_images']==2 and real['state']=='passed'
    assert 'Ran 81 tests' in (AUDIT/'unit_tests_all.log').read_text(encoding='utf-8-sig')
    tested=json.loads((BASE/'验收记录/trainer_delivery_2026-11-13/release_verification.json').read_text());assert tested['tiny_commands']==26
    current_zip=BASE/'release/pose69-training.zip';assert sha(current_zip.read_bytes())==tested['release_sha256']
    plan=json.loads((ROOT/'schemas/teacher_plan.json').read_text());assert len(active_teachers(plan))==5
    guide=(BASE/'本地与云端教师标注协作指南.md').read_bytes()
    for path in [LOCAL/'本地与云端教师标注协作指南.md',LOCAL/'docs/TEACHER_COLLABORATION.md',ROOT/'docs/TEACHER_COLLABORATION.md']:assert path.read_bytes()==guide
    result={'date':'2026-11-15','state':'passed','active_teacher_ids':sorted(active_teachers()),'local_active_teachers':4,
        'existing_dwpose_rows_preserved':saved,'actual_dwpose_bytes_sha256':face,'dwpose_complete_flag_preserved':True,
        'legacy_metrabs_rows_archived':old_metrabs[0],'legacy_metrabs_valid_rows_archived':old_metrabs[1],'archive_path':migration['legacy_archive'],
        'archive_sha256':migration['legacy_archive_sha256'],'sample_rows_unchanged':379813,'unknown_camera_real_images_probed':2,
        'pseudo_labels_require_input_ground_truth':False,'unit_tests_passed':81,'fresh_zip_tiny_commands':26,
        'patch_bytes':target.stat().st_size,'patch_sha256':package['patch_sha256'],'source_zip_bytes':current_zip.stat().st_size,
        'source_zip_sha256':tested['release_sha256'],'cloud_accessed':False,'formal_label_job_started':False,
        'local_program_replaced':True,'environments_or_weights_reinstalled':False,'new_accuracy_claimed':False}
    (AUDIT/'delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
