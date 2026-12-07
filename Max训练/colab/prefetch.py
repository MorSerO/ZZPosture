"""CPU session only: unpack the program, then download the image mirror and MAE weights to Drive (no GPU needed)."""
import hashlib,importlib,shutil,sys,zipfile
from pathlib import Path

ZIP=Path('/content/max_code.zip');ROOT=Path('/content/max_train')
if not ZIP.is_file():raise SystemExit('Upload the program first: colab upload -s prep upload/max_code.zip /content/max_code.zip')
digest=hashlib.sha256(ZIP.read_bytes()).hexdigest();marker=ROOT/'.code_zip_sha256'
if not (marker.is_file() and marker.read_text()==digest):
    ROOT.mkdir(parents=True,exist_ok=True)
    for name in ('code','cloud','schemas','colab'):
        if (ROOT/name).is_dir():shutil.rmtree(ROOT/name)
    with zipfile.ZipFile(ZIP) as archive:
        for member in archive.namelist():
            if member.startswith('/') or '..' in Path(member).parts:raise SystemExit('Unsafe path in program zip: '+member)
        archive.extractall(ROOT)
    shutil.copyfile(ROOT/'config.json',ROOT/'config.shipped.json')
    marker.write_text(digest);print('Program unpacked to',ROOT,'zip sha256',digest,flush=True)
else:print('Program already unpacked (same zip).',flush=True)
sys.path.insert(0,str(ROOT/'colab'))
import max_colab
importlib.reload(max_colab)
max_colab.prefetch()
