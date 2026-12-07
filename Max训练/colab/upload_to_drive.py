"""Upload the Max training data from this PC straight to Google Drive with rclone (run inside WSL).

  base    the four files in upload/drive/            -> <remote>pose69_max/base/
  images  the COCO + Open Images mirror in 本地训练/local_images, streamed as three tar files
                                                      -> <remote>pose69_max/images/
          The tar files are built while uploading, so nothing extra is written to the local disk.

Every file goes up under a temporary name. Its MD5 on Drive must equal the MD5 computed locally
while sending; only then is it renamed to the final name. PACKED.json is written last, so the
Colab side never uses a half-uploaded mirror. Rerunning skips files that are already complete.

Usage (in WSL, from the Max训练 folder):
  python3 colab/upload_to_drive.py            # base + images
  python3 colab/upload_to_drive.py images     # only the image mirror
"""
from __future__ import annotations
import argparse,hashlib,json,shlex,subprocess,sys,tarfile,time
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
LOCAL_IMAGES=HERE.parent/'本地训练'/'local_images'
UPLOAD=HERE/'upload'
BASE_FILES=('index.sqlite','cache.sqlite','gpa_datasets.tar','SHA256SUMS.json')
PACKS=(('coco2017.tar',('coco2017',)),('openimages.tar',('openimages',)),
       ('local_images_meta.tar',('manifest.json','download_state.sqlite')))
CHUNK='64M'
RCLONE=['rclone']

def run(*args,check=True):
    result=subprocess.run([*RCLONE,*args],capture_output=True,text=True)
    if check and result.returncode:
        raise SystemExit('rclone '+args[0]+' failed (exit '+str(result.returncode)+'):\n'+result.stderr.strip())
    return result

def listing(folder):
    """Files in a Drive folder: name -> (size, md5). Missing folder -> empty."""
    result=run('lsjson','--hash','--files-only',folder,check=False)
    if result.returncode:
        if 'not found' in result.stderr.lower():return {}
        raise SystemExit('rclone lsjson failed:\n'+result.stderr.strip())
    return {e['Name']:(e['Size'],(e.get('Hashes') or {}).get('md5')) for e in json.loads(result.stdout or '[]')}

def md5_of(path,chunk=16*1024**2):
    h=hashlib.md5()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(chunk),b''):h.update(block)
    return h.hexdigest()

def finish(folder,name,size,md5):
    """Check the temporary upload against the local size/MD5, then rename it to its final name."""
    tmp=name+'.uploading'
    remote=listing(folder).get(tmp)
    if remote is None:raise SystemExit(name+': upload finished but the file is not on Drive')
    if remote!=(size,md5):
        run('deletefile',folder+'/'+tmp,check=False)
        raise SystemExit(f'{name}: Drive has {remote}, expected {(size,md5)}; deleted the bad copy, run again')
    run('moveto',folder+'/'+tmp,folder+'/'+name)
    print(f'  {name}: verified on Drive ({size/1024**3:.2f} GiB, md5 {md5})',flush=True)

class Sender:
    """File-like object for tarfile: forwards bytes to rclone and hashes them on the way."""
    def __init__(self,pipe,label):
        self.pipe=pipe;self.label=label;self.md5=hashlib.md5();self.sha256=hashlib.sha256()
        self.bytes=0;self.started=self.last=time.time()
    def write(self,data):
        self.pipe.write(data);self.md5.update(data);self.sha256.update(data);self.bytes+=len(data)
        now=time.time()
        if now-self.last>=30:
            rate=self.bytes/max(now-self.started,1e-9)
            print(f'  {self.label}: {self.bytes/1024**3:.2f} GiB sent, {rate/1024**2:.1f} MiB/s',flush=True);self.last=now
        return len(data)

def upload_base(remote,base_dir):
    folder=remote+'pose69_max/base';present=listing(folder)
    for name in BASE_FILES:
        path=base_dir/name
        if not path.is_file():raise SystemExit('Missing '+str(path)+'; run colab/pack_for_drive.py first')
        size=path.stat().st_size
        print(f'{name}: computing local MD5 ...',flush=True);md5=md5_of(path)
        if present.get(name)==(size,md5):
            print(f'  {name}: already on Drive, skipped',flush=True);continue
        print(f'{name}: uploading {size/1024**3:.2f} GiB ...',flush=True)
        result=subprocess.run([*RCLONE,'copyto','--drive-chunk-size',CHUNK,'--stats','30s','--stats-one-line','-v',
                               str(path),folder+'/'+name+'.uploading'])
        if result.returncode:raise SystemExit(name+': rclone copyto failed (exit '+str(result.returncode)+'); run again')
        finish(folder,name,size,md5)

def check_mirror(local):
    manifest=json.loads((local/'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete'):raise SystemExit('Local mirror manifest is not complete: '+str(local))
    wal=local/'download_state.sqlite-wal'
    if wal.is_file() and wal.stat().st_size:raise SystemExit('download_state.sqlite has pending writes; is the downloader running?')
    if set(manifest['by_family'])!={m for _,members in PACKS[:2] for m in members}:
        raise SystemExit('Unexpected image families in the manifest: '+str(manifest['by_family']))
    print('Counting local image files ...',flush=True)
    for family,expected in manifest['by_family'].items():
        found=sum(1 for p in (local/family).rglob('*') if p.is_file())
        if found!=expected:raise SystemExit(f'{family}: manifest lists {expected} files, found {found} on disk')
    return manifest

def upload_images(remote,local,state_path):
    folder=remote+'pose69_max/images';manifest=check_mirror(local)
    state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.is_file() else {}
    if state.get('fingerprint')!=manifest['dataset_fingerprint']:state={'fingerprint':manifest['dataset_fingerprint'],'packs':{}}
    present=listing(folder)
    for name,members in PACKS:
        done=state['packs'].get(name)
        if done and present.get(name)==(done['bytes'],done['md5']):
            print(f'{name}: already on Drive, skipped',flush=True);continue
        print(f'{name}: streaming {"+".join(members)} to Drive ...',flush=True)
        proc=subprocess.Popen([*RCLONE,'rcat','--drive-chunk-size',CHUNK,folder+'/'+name+'.uploading'],stdin=subprocess.PIPE)
        sender=Sender(proc.stdin,name)
        try:
            with tarfile.open(fileobj=sender,mode='w|',bufsize=1024**2) as tar:
                for member in members:tar.add(local/member,arcname=member)
            proc.stdin.close()
        except BaseException:
            proc.kill();proc.wait();raise
        if proc.wait():raise SystemExit(name+': rclone rcat failed (exit '+str(proc.returncode)+'); run again')
        info={'bytes':sender.bytes,'md5':sender.md5.hexdigest(),'sha256':sender.sha256.hexdigest()}
        finish(folder,name,info['bytes'],info['md5'])
        state['packs'][name]=info
        state_path.parent.mkdir(parents=True,exist_ok=True);state_path.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    packed={'date':time.strftime('%Y-%m-%d'),'source':'uploaded from the local mirror','manifest':manifest,'packs':state['packs']}
    data=(json.dumps(packed,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    proc=subprocess.run([*RCLONE,'rcat',folder+'/PACKED.json'],input=data)
    if proc.returncode:raise SystemExit('Writing PACKED.json failed; run again')
    print('PACKED.json written: the Colab side will extract these files instead of downloading.',flush=True)

def main(argv=None):
    global RCLONE
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what',nargs='?',choices=['all','base','images'],default='all')
    parser.add_argument('--remote',default='gdrive:',help='rclone remote, with the trailing colon (default gdrive:)')
    parser.add_argument('--local-images',default=str(LOCAL_IMAGES))
    parser.add_argument('--upload-dir',default=str(UPLOAD))
    parser.add_argument('--rclone',default='rclone',help=argparse.SUPPRESS)
    args=parser.parse_args(argv);RCLONE=shlex.split(args.rclone)
    try:run('version')
    except FileNotFoundError:raise SystemExit('rclone is not installed; see Colab操作说明.md')
    remote=args.remote if args.remote.endswith((':','/')) else args.remote+'/'
    started=time.time();upload=Path(args.upload_dir)
    if args.what in ('all','base'):upload_base(remote,upload/'drive')
    if args.what in ('all','images'):upload_images(remote,Path(args.local_images),upload/'images_upload_state.json')
    print(f'Done in {(time.time()-started)/60:.1f} min.',flush=True)

if __name__=='__main__':sys.exit(main())
