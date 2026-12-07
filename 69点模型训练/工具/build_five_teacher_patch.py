"""Build a small upgrade that keeps DWPose labels and changes the active recipe to five."""
import hashlib,json,shutil,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';RELEASE=BASE/'release'
TARGETS=['code/pose69train/teachers.py','code/pose69train/teacher_io.py','code/pose69train/cli.py','code/pose69train/cooperation.py',
    'code/pose69train/storage.py','code/pose69train/image_cache.py','code/pose69train/teacher_protocol.py','teacher_coop.py','label_full_teachers.sh',
    'cloud/full_training_check.py','cloud/download_teacher.py','label_common_teachers.sh','schemas/teacher_plan.json','schemas/teacher_plan_v0_2_legacy.json']
def sha(raw):return hashlib.sha256(raw).hexdigest()
def main():
    package=RELEASE/'_five_teacher_patch';payload=package/'payload';payload.mkdir(parents=True,exist_ok=True);entries=[]
    historical=[RELEASE/'archive/pose69-training_before_five_teachers_001.zip',RELEASE/'archive/pose69-training_before_cooperation_001.zip']
    for name in TARGETS:
        target=payload/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(TRAIN/name,target);accepted=[]
        for archive_path in historical:
            with zipfile.ZipFile(archive_path) as archive:
                member='pose69-training/'+name
                value=sha(archive.read(member)) if member in archive.namelist() else None
                if value not in accepted:accepted.append(value)
        if name=='label_common_teachers.sh' and None not in accepted:accepted.append(None)
        entries.append({'path':name,'bytes':target.stat().st_size,'sha256':sha(target.read_bytes()),'accepted_before_sha256':accepted})
    manifest={'date':'2026-11-15','patch_id':'five-teacher-full-labels-001','files':entries,'environment_reinstall_required':False,
        'existing_dwpose_labels_preserved':True,'old_changed_recipe_rows_archived':True,'sample_count_reduced':False}
    (package/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    for name in ['apply_five_teacher_fix.py','migrate_teacher_bank.py']:shutil.copyfile(TRAIN/name,RELEASE/name)
    files=[RELEASE/'apply_five_teacher_fix.py',RELEASE/'migrate_teacher_bank.py',RELEASE/'FIVE_TEACHER_PATCH_README.md']+sorted(p for p in package.rglob('*') if p.is_file())
    target=RELEASE/'pose69-five-teachers-full-labels.zip'
    with zipfile.ZipFile(target,'w') as archive:
        for path in files:
            info=zipfile.ZipInfo(path.relative_to(RELEASE).as_posix(),(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;archive.writestr(info,path.read_bytes())
    with zipfile.ZipFile(target) as archive:assert archive.testzip() is None
    result={'date':'2026-11-15','file_count':len(files),'patch_bytes':target.stat().st_size,'patch_sha256':sha(target.read_bytes()),'payload':entries}
    target.with_suffix('.zip.sha256').write_text(result['patch_sha256']+'  '+target.name+'\n',encoding='ascii')
    (BASE/'验收记录/five_teacher_full_labels_001/patch_package.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
