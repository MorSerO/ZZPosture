"""Build the small validation-profile update and pin compatible source versions."""
import json
from pathlib import Path
import zipfile

from install_quick_val_fix import FILES, bundle, canonical, sha, source_hash

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / '训练程序'
RELEASE = BASE / 'release'
BEFORE = RELEASE / 'archive/pose69-training_before_quick_validation_001.zip'
PATCH = RELEASE / 'pose69-quick-val-fix.zip'


def add(archive, name, data):
    entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_DEFLATED
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data)


def main():
    prefix = 'pose69-training/code/'
    with zipfile.ZipFile(BEFORE) as archive:
        old = {name.removeprefix(prefix):sha(archive.read(name)) for name in archive.namelist()
               if name.startswith(prefix) and name.endswith('.py')}
    installed = sha(canonical(old))
    previous = json.loads((ROOT/'cloud/epoch_validation_sources.json').read_text(encoding='utf-8'))
    assert installed == previous['new_source']
    versions = {'date':'2026-11-19','accepted_from':[installed,*previous['accepted_from']],
                'new_source':source_hash(ROOT)}
    (ROOT/'cloud/quick_validation_sources.json').write_bytes((json.dumps(versions,indent=2)+'\n').encode('utf-8'))
    files = {name:(ROOT/name).read_bytes() for name in FILES}
    manifest = {'patch':'quick-val-64-v1','date':'2026-11-19','files':{name:sha(raw) for name,raw in files.items()}}
    temporary=PATCH.with_suffix('.writing')
    with zipfile.ZipFile(temporary,'w') as archive:
        add(archive,'__main__.py',(BASE/'工具/install_quick_val_fix.py').read_bytes())
        add(archive,'manifest.json',(json.dumps(manifest,indent=2)+'\n').encode('utf-8'))
        for name,raw in files.items():add(archive,'payload/'+name,raw)
    bundle(temporary)
    temporary.replace(PATCH)
    checksum=sha(PATCH.read_bytes())
    PATCH.with_suffix('.zip.sha256').write_text(checksum+'  '+PATCH.name+'\n',encoding='ascii')
    print(json.dumps({'file':PATCH.name,'bytes':PATCH.stat().st_size,'sha256':checksum,**versions}))


if __name__=='__main__':
    main()
