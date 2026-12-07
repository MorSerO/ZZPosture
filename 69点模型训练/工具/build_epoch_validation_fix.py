"""Bundle the epoch fix and exact validation assets for the reported inputs."""
import json
from pathlib import Path
import zipfile

from install_epoch_validation_fix import FILES, bundle, canonical, sha, source_hash

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / '训练程序'
RELEASE = BASE / 'release'
BEFORE = RELEASE / 'archive/pose69-training_before_epoch_validation_001.zip'
PATCH = RELEASE / 'pose69-epoch-validation-fix.zip'
AUDIT = BASE / '验收记录/epoch_validation_2026-11-18_001'


def add(archive, name, data, *, stored=False):
    entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data)


def main():
    prefix = 'pose69-training/code/'
    with zipfile.ZipFile(BEFORE) as archive:
        old = {name.removeprefix(prefix): sha(archive.read(name)) for name in archive.namelist()
               if name.startswith(prefix) and name.endswith('.py')}
    installed = sha(canonical(old))
    speed = json.loads((ROOT/'cloud/student_speed_sources.json').read_text(encoding='utf-8'))
    assert installed == speed['new_source']
    versions = {'date':'2026-11-18','install_from':installed,'accepted_from':[installed,speed['old_source']],
                'new_source':source_hash(ROOT)}
    (ROOT/'cloud/epoch_validation_sources.json').write_bytes((json.dumps(versions,indent=2)+'\n').encode('utf-8'))
    files = {name:(ROOT/name).read_bytes() for name in FILES}
    seeds = (AUDIT/'validation_seed.json').read_bytes()
    manifest = {'patch':'epoch-validation-fix-001','date':'2026-11-18','seed_manifest_sha256':sha(seeds),
                'files':{name:sha(raw) for name,raw in files.items()}}
    temporary=PATCH.with_suffix('.writing')
    with zipfile.ZipFile(temporary,'w') as archive:
        add(archive,'__main__.py',(BASE/'工具/install_epoch_validation_fix.py').read_bytes())
        add(archive,'manifest.json',(json.dumps(manifest,indent=2)+'\n').encode('utf-8'))
        add(archive,'seed/manifest.json',seeds)
        for item in json.loads(seeds)['images']:
            add(archive,'seed/'+item['file'],(AUDIT/'seed'/item['file']).read_bytes(),stored=True)
        for name,raw in files.items():
            add(archive,'payload/'+name,raw)
    bundle(temporary)
    temporary.replace(PATCH)
    checksum=sha(PATCH.read_bytes())
    PATCH.with_suffix('.zip.sha256').write_text(checksum+'  '+PATCH.name+'\n',encoding='ascii')
    print(json.dumps({'file':PATCH.name,'bytes':PATCH.stat().st_size,'sha256':checksum,**versions}))


if __name__=='__main__':
    main()
