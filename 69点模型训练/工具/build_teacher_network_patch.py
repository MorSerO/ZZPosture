"""Package only source recovery changes for installations with the IO speed patch."""
import hashlib,json,shutil,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';RELEASE=BASE/'release'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    package=RELEASE/'_teacher_network_patch';payload=package/'payload';payload.mkdir(parents=True,exist_ok=True);entries=[]
    for name in ['code/pose69train/teacher_io.py','code/pose69train/teachers.py','code/pose69train/teacher_sources.py']:
        target=payload/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(TRAIN/name,target)
        old=BASE/'方案归档/teacher_network_before_001'/name
        entries.append({'path':name,'bytes':target.stat().st_size,'sha256':sha(target),'accepted_before_sha256':[sha(old) if old.exists() else None]})
    manifest={'date':'2026-11-14','patch_id':'teacher-network-001','prerequisite':'teacher-io-speed-001','files':entries,
              'environment_reinstall_required':False,'teacher_fingerprint_changed':False,'dataset_reduced':False}
    (package/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    for name in ['apply_teacher_network_fix.py','stop_teacher_label.py']:shutil.copyfile(TRAIN/name,RELEASE/name)
    files=[RELEASE/'apply_teacher_network_fix.py',RELEASE/'stop_teacher_label.py',RELEASE/'TEACHER_NETWORK_PATCH_README.md']+sorted(p for p in package.rglob('*') if p.is_file())
    target=RELEASE/'pose69-teacher-network-fix.zip'
    with zipfile.ZipFile(target,'w') as archive:
        for p in files:
            info=zipfile.ZipInfo(p.relative_to(RELEASE).as_posix(),(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;archive.writestr(info,p.read_bytes())
    with zipfile.ZipFile(target) as archive:assert archive.testzip() is None
    target.with_suffix('.zip.sha256').write_text(sha(target)+'  '+target.name+'\n',encoding='ascii')
    result={'date':'2026-11-14','patch_bytes':target.stat().st_size,'patch_sha256':sha(target),'file_count':len(files),'payload':entries}
    (BASE/'验收记录/teacher_network_patch_001/patch_package.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
