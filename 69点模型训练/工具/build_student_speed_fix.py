"""Build the input update and pin the before/after worker source hashes."""
import json
from pathlib import Path
import zipfile

from install_student_speed_fix import FILES, bundle, canonical, sha, source_hash

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / '训练程序'
RELEASE = BASE / 'release'
BEFORE = RELEASE / 'archive/pose69-training_before_student_speed_001.zip'
PATCH = RELEASE / 'pose69-student-speed-fix.zip'


def add(archive, name, data):
    entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_DEFLATED
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data)


def main():
    prefix = 'pose69-training/code/'
    with zipfile.ZipFile(BEFORE) as archive:
        old = {name.removeprefix(prefix): sha(archive.read(name)) for name in archive.namelist()
               if name.startswith(prefix) and name.endswith('.py')}
    versions = {'date': '2026-11-18', 'old_source': sha(canonical(old)), 'new_source': source_hash(ROOT)}
    (ROOT / 'cloud/student_speed_sources.json').write_bytes((json.dumps(versions, indent=2) + '\n').encode('utf-8'))
    files = {name: (ROOT / name).read_bytes() for name in FILES}
    manifest = {'patch': 'student-speed-fix-001', 'date': '2026-11-18', 'files': {k: sha(v) for k, v in files.items()}}
    temporary = PATCH.with_suffix('.writing')
    with zipfile.ZipFile(temporary, 'w') as archive:
        add(archive, '__main__.py', (BASE / '工具/install_student_speed_fix.py').read_bytes())
        add(archive, 'manifest.json', (json.dumps(manifest, indent=2) + '\n').encode('utf-8'))
        for name, data in files.items():
            add(archive, 'payload/' + name, data)
    bundle(temporary)
    temporary.replace(PATCH)
    checksum = sha(PATCH.read_bytes())
    PATCH.with_suffix('.zip.sha256').write_text(checksum + '  ' + PATCH.name + '\n', encoding='ascii')
    print(json.dumps({'file': PATCH.name, 'bytes': PATCH.stat().st_size, 'sha256': checksum, **versions}))


if __name__ == '__main__':
    main()
