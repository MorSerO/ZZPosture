"""Build a small update for the checker and the existing training manual."""
from pathlib import Path
import json
import zipfile

from install_stage_check_fix import FILES, digest, read_bundle

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / '训练程序'
RELEASE = BASE / 'release'
BEFORE = RELEASE / 'archive/pose69-training_before_stage_check_001.zip'
PATCH = RELEASE / 'pose69-stage-check-fix.zip'


def add(archive, name, data):
    entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_DEFLATED
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data)


def main():
    manifest = {'patch': 'stage-check-fix-001', 'date': '2026-11-18', 'files': {}}
    with zipfile.ZipFile(BEFORE) as baseline:
        names = set(baseline.namelist())
        payload = {name: (SOURCE / name).read_bytes() for name in FILES}
        for name, raw in payload.items():
            member = 'pose69-training/' + name
            previous = baseline.read(member) if member in names else None
            manifest['files'][name] = {'bytes': len(raw), 'sha256': digest(raw), 'accepted_before_sha256': [digest(previous)]}
    temp = PATCH.with_suffix('.writing')
    with zipfile.ZipFile(temp, 'w') as archive:
        add(archive, '__main__.py', (BASE / '工具/install_stage_check_fix.py').read_bytes())
        add(archive, 'manifest.json', (json.dumps(manifest, indent=2) + '\n').encode('utf-8'))
        for name, raw in payload.items():
            add(archive, 'payload/' + name, raw)
    read_bundle(temp)
    temp.replace(PATCH)
    checksum = digest(PATCH.read_bytes())
    PATCH.with_suffix('.zip.sha256').write_text(checksum + '  ' + PATCH.name + '\n', encoding='ascii')
    print(json.dumps({'file': PATCH.name, 'bytes': PATCH.stat().st_size, 'sha256': checksum}))


if __name__ == '__main__':
    main()
