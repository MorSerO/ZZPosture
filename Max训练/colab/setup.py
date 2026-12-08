"""Unpack the uploaded Max program, then restore labels, images, MAE weights and saved state on this VM."""
import hashlib, importlib, shutil, sys, zipfile
from pathlib import Path

ZIP = Path('/content/max_code.zip'); ROOT = Path('/content/max')
if not ZIP.is_file():
    raise SystemExit('Upload the program first: colab upload -s max upload/max_code.zip /content/max_code.zip')
digest = hashlib.sha256(ZIP.read_bytes()).hexdigest(); marker = ROOT / '.code_zip_sha256'
if not (marker.is_file() and marker.read_text() == digest):
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ('pose69', 'schemas', 'colab'):
        if (ROOT / name).is_dir():
            shutil.rmtree(ROOT / name)
    with zipfile.ZipFile(ZIP) as archive:
        for member in archive.namelist():
            if member.startswith('/') or '..' in Path(member).parts:
                raise SystemExit('Unsafe path in program zip: ' + member)
        archive.extractall(ROOT)
    marker.write_text(digest); print('Program unpacked to', ROOT, 'zip sha256', digest, flush=True)
else:
    print('Program already unpacked (same zip).', flush=True)
sys.path.insert(0, str(ROOT / 'colab'))
import vm
importlib.reload(vm)
vm.setup()
