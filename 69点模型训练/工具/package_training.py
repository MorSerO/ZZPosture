"""Create the portable source-only training release with deterministic ZIP entries."""
import hashlib,json,zipfile
from pathlib import Path

BASE=Path(__file__).resolve().parents[1];SOURCE=BASE/'训练程序';RELEASE=BASE/'release'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    RELEASE.mkdir(exist_ok=True)
    allowed=['train.py','watch_training.py','config.json','README.md','.gitignore','requirements.txt','requirements-teacher-onnx.txt',
             'requirements-teacher-sapiens.txt','setup_env.sh','run_stage.sh','run_flash_preview.sh','prepare_ready_data.sh','label_common_teachers.sh','full_training_config.json','label_full_teachers.sh','fix_teacher_db_lock.py','stop_teacher_label.py','check_next_teacher_image.py','teacher_coop.py','migrate_teacher_bank.py']
    files=[SOURCE/name for name in allowed]
    for directory in ['code','schemas','docs','tests','cloud']:
        files.extend(p for p in (SOURCE/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    rows=[{'path':p.relative_to(SOURCE).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)]
    manifest={'release':'pose69-training-v1.2-quick-val-64-v1','patches':['teacher-db-lock-001','teacher-io-speed-001','teacher-network-001','large-image-cache-001','teacher-cooperation-001','five-teacher-full-labels-001','image-digest-retry-001','student-handoff-2026-11-18-001','stage-check-fix-001','student-speed-fix-001','epoch-validation-fix-001','quick-val-64-v1'],'date':'2026-11-19','weights_included':False,'images_included':False,'files':rows}
    payload=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    target=RELEASE/'pose69-training.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(files):
            name=p.relative_to(SOURCE).as_posix();info=zipfile.ZipInfo('pose69-training/'+name,(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=(0o100755 if p.suffix=='.sh' else 0o100644)<<16
            archive.writestr(info,p.read_bytes())
        info=zipfile.ZipInfo('pose69-training/release_manifest.json',(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        info.external_attr=0o100644<<16;archive.writestr(info,payload)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist())==len(rows)+1
    (RELEASE/'pose69-training.manifest.json').write_bytes(payload)
    (RELEASE/'pose69-training.zip.sha256').write_text(sha(target)+'  pose69-training.zip\n',encoding='ascii')
    print(json.dumps({'release':str(target),'bytes':target.stat().st_size,'sha256':sha(target),'source_files':len(rows)}))
if __name__=='__main__':main()
