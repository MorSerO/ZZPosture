"""Build the files Colab needs from the local training workspace (run on this PC).

Outputs (inside Max训练/upload/):
  drive/index.sqlite        consistent copy of 本地训练/work/data/index.sqlite (samples, GT, five teachers)
  drive/cache.sqlite        image source digests only (the local cache ledger is emptied)
  drive/gpa_datasets.tar    the 30,000 GPA crops referenced by the index, stored as datasets/gpa_train/*.png
  drive/SHA256SUMS.json     sizes and SHA-256 of the three files above
  max_code.zip              this program (code, cloud, schemas, colab, configs), uploaded with the Colab CLI

Reads the local training data read-only; it does not touch 本地训练 or a running Flash job.
"""
from __future__ import annotations
import hashlib,json,os,sqlite3,sys,tarfile,time,zipfile
from contextlib import closing
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
PROJECT=HERE.parent
SOURCE_WORK=PROJECT/'本地训练'/'work'
OUT=HERE/'upload';DRIVE=OUT/'drive'
CODE_ITEMS=['code','cloud','schemas','colab','train.py','config.json','full_training_config.json','requirements.txt',
            'check_gpu.py','watch_training.py','download_local_images.py','README.md']

def sha256(path,chunk=16*1024**2):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(chunk),b''):h.update(block)
    return h.hexdigest()

def local_path(uri):
    if os.name=='nt' and uri.startswith('/mnt/') and uri[6]=='/':return Path(uri[5].upper()+':/'+uri[7:])
    return Path(uri)

def backup(src,dst):
    tmp=dst.with_name(dst.name+'.tmp');tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(src.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)) as a,closing(sqlite3.connect(tmp)) as b:a.backup(b)
    os.replace(tmp,dst)

def write_code_zip():
    print('Writing max_code.zip ...',flush=True)
    zpath=OUT/'max_code.zip';ztmp=OUT/'max_code.zip.tmp'
    with zipfile.ZipFile(ztmp,'w',zipfile.ZIP_DEFLATED) as z:
        for item in CODE_ITEMS:
            path=HERE/item
            if path.is_file():z.write(path,item)
            else:
                for f in sorted(path.rglob('*')):
                    if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':z.write(f,f.relative_to(HERE).as_posix())
    os.replace(ztmp,zpath)
    print('max_code.zip',zpath.stat().st_size,'bytes sha256',sha256(zpath))

def main():
    started=time.time()
    if '--code-only' in sys.argv[1:]:
        write_code_zip();print('Done in',round(time.time()-started),'s.');return 0
    DRIVE.mkdir(parents=True,exist_ok=True)
    print('Copying index.sqlite (read-only backup) ...',flush=True)
    backup(SOURCE_WORK/'data/index.sqlite',DRIVE/'index.sqlite')
    with closing(sqlite3.connect(DRIVE/'index.sqlite')) as db:
        fingerprint=db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()[0]
        check=db.execute('PRAGMA quick_check').fetchone()[0]
        uris=[json.loads(p)['image_uri'] for (p,) in db.execute("SELECT payload FROM samples WHERE payload LIKE '%\"image_uri\":\"/mnt/%'")]
    if check!='ok':raise SystemExit('index copy failed quick_check: '+check)
    print('  fingerprint',fingerprint,flush=True)
    print('Copying cache.sqlite (source digests only) ...',flush=True)
    backup(SOURCE_WORK/'cache.sqlite',DRIVE/'cache.sqlite')
    with closing(sqlite3.connect(DRIVE/'cache.sqlite')) as db:
        db.execute('DELETE FROM cache');db.execute("UPDATE counters SET value=0");db.commit()
        origins=db.execute('SELECT COUNT(*) FROM origins').fetchone()[0];db.execute('VACUUM')
    gpa=sorted({u for u in uris if '/datasets/gpa_train/' in u})
    if len(gpa)!=30000:raise SystemExit(f'Expected 30000 GPA files in the index, found {len(gpa)}')
    print('Writing gpa_datasets.tar ...',flush=True)
    tmp=DRIVE/'gpa_datasets.tar.tmp'
    with tarfile.open(tmp,'w') as tar:
        for uri in gpa:
            name=uri.split('/datasets/',1)[1]
            tar.add(local_path(uri),arcname='datasets/'+name,recursive=False)
    os.replace(tmp,DRIVE/'gpa_datasets.tar')
    files={name:{'bytes':(DRIVE/name).stat().st_size,'sha256':sha256(DRIVE/name)} for name in ('index.sqlite','cache.sqlite','gpa_datasets.tar')}
    sums={'date':time.strftime('%Y-%m-%d'),'dataset_fingerprint':fingerprint,'gpa_files':len(gpa),'origin_digests':origins,'files':files}
    (DRIVE/'SHA256SUMS.json').write_text(json.dumps(sums,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_code_zip()
    print(json.dumps(sums,ensure_ascii=False,indent=2))
    print('Done in',round(time.time()-started),'s. Upload everything in',DRIVE,'to MyDrive/pose69_max/base/')

if __name__=='__main__':sys.exit(main())
