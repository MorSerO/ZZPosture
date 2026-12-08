"""Build the files Max needs on Colab (run on the PC, from any folder).

  python pack.py            -> upload/max_code.zip and upload/SUMS.json
  python pack.py --check    -> only print what would be packed

The program zip holds pose69/, schemas/, colab/ and config.json. The label arrays are not copied:
SUMS.json records the SHA-256 of each file in ../Flash训练/work/data (built from the shared index
with the same labelling rules), and upload_data.sh sends those files to Drive.
"""
import argparse, hashlib, json, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'Flash训练' / 'work' / 'data'
FILES = ['build.json', 'train.npz', 'val.npz', 'test.npz', 'quality_train.npz', 'quality_val.npz',
         'calibration_prob.npz', 'calibration_set.npz']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def program_files():
    out = [HERE / 'config.json']
    for folder in ('pose69', 'schemas', 'colab'):
        out += sorted(p for p in (HERE / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return out


def main():
    a = argparse.ArgumentParser(); a.add_argument('--check', action='store_true'); args = a.parse_args()
    files = program_files()
    missing = [n for n in FILES if not (DATA / n).is_file()]
    if missing:
        sys.exit('Label arrays missing in ' + str(DATA) + ': ' + ', '.join(missing))
    if args.check:
        print('\n'.join(str(p.relative_to(HERE)) for p in files)); return
    up = HERE / 'upload'; up.mkdir(exist_ok=True)
    target = up / 'max_code.zip'; tmp = up / 'max_code.zip.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(HERE).as_posix())
    tmp.replace(target)
    sums = {'files': {n: {'bytes': (DATA / n).stat().st_size, 'sha256': sha256(DATA / n)} for n in FILES}}
    (up / 'SUMS.json').write_text(json.dumps(sums, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'zip': str(target), 'zip_bytes': target.stat().st_size, 'zip_sha256': sha256(target),
                      'program_files': len(files), 'data_bytes': sum(v['bytes'] for v in sums['files'].values())}, indent=1))


if __name__ == '__main__':
    main()
