"""Package source identity recovery without weakening image bindings."""
import hashlib,json,shutil,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';RELEASE=BASE/'release'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    package=RELEASE/'_image_digest_patch';payload=package/'payload';payload.mkdir(parents=True,exist_ok=True);entries=[]
    for name in ['code/pose69train/teacher_io.py','code/pose69train/storage.py','code/pose69train/image_transport.py']:
        target=payload/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(TRAIN/name,target);old=BASE/'方案归档/image_digest_before_001'/name
        entries.append({'path':name,'bytes':target.stat().st_size,'sha256':sha(target),'accepted_before_sha256':[sha(old) if old.exists() else None]})
    manifest={'date':'2026-11-16','patch_id':'image-digest-retry-001','files':entries,'image_bindings_changed':False,'teacher_signatures_changed':False,'environment_reinstall_required':False}
    (package/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');shutil.copyfile(TRAIN/'apply_image_digest_fix.py',RELEASE/'apply_image_digest_fix.py')
    files=[RELEASE/'apply_image_digest_fix.py',RELEASE/'IMAGE_DIGEST_PATCH_README.md']+sorted(p for p in package.rglob('*') if p.is_file());target=RELEASE/'pose69-image-digest-fix.zip'
    with zipfile.ZipFile(target,'w') as archive:
        for path in files:
            info=zipfile.ZipInfo(path.relative_to(RELEASE).as_posix(),(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;archive.writestr(info,path.read_bytes())
    with zipfile.ZipFile(target) as archive:assert archive.testzip() is None
    result={'date':'2026-11-16','patch_bytes':target.stat().st_size,'patch_sha256':sha(target),'members':len(files),'payload':entries}
    target.with_suffix('.zip.sha256').write_text(result['patch_sha256']+'  '+target.name+'\n',encoding='ascii');(BASE/'验收记录/image_digest_fix_2026-11-16_001/patch_package.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
