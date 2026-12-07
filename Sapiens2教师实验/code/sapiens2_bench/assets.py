from __future__ import annotations
from datetime import date
import io
import os
from pathlib import Path
import struct
from concurrent.futures import ThreadPoolExecutor,as_completed
import urllib.request
from .io_utils import ROOT,read,save,sha,Heartbeat

def strip_jpeg_metadata(raw):
    """Drop EXIF/XMP/IPTC/comments without changing the compressed image pixels."""
    from PIL import Image
    if raw[:2]!=b'\xff\xd8':raise ValueError('Expected a JPEG image')
    with Image.open(io.BytesIO(raw)) as image:orientation=int(image.getexif().get(274,1))
    out=bytearray(raw[:2]);pos=2
    if orientation not in range(1,9):raise ValueError('Invalid image orientation')
    if orientation!=1:
        exif=Image.Exif();exif[274]=orientation;segment=exif.tobytes()
        out+=b'\xff\xe1'+struct.pack('>H',len(segment)+2)+segment
    while pos<len(raw):
        start=pos
        if raw[pos]!=255:raise ValueError('Malformed JPEG segment')
        while pos<len(raw) and raw[pos]==255:pos+=1
        marker=raw[pos];pos+=1
        if marker==0xDA:
            out+=raw[start:];return bytes(out)
        if marker in {0xD8,0xD9} or 0xD0<=marker<=0xD7:
            out+=raw[start:pos];continue
        length=int.from_bytes(raw[pos:pos+2],'big')
        if length<2 or pos+length>len(raw):raise ValueError('Malformed JPEG length')
        end=pos+length
        if marker not in {0xE1,0xED,0xFE}:out+=raw[start:end]
        pos=end
    raise ValueError('JPEG scan data missing')

def verify_model(model_dir,log=None):
    model_dir=Path(model_dir).resolve();spec=read(ROOT/'schema/model_download.json')
    for name,item in spec['files'].items():
        path=(model_dir/name).resolve()
        if not path.is_relative_to(model_dir) or not path.is_file() or path.stat().st_size!=item['bytes']:
            raise ValueError('Missing or incomplete model file: '+name+'; run bash download_assets.sh')
        if log:log('Verifying '+name+' SHA256')
        if log:
            with Heartbeat(log,'Hash check '+name):digest=sha(path)
        else:digest=sha(path)
        if digest!=item['sha256']:raise ValueError('Model integrity failed: '+name)
    return spec

def download_model(model_dir,log):
    from huggingface_hub import hf_hub_download
    model_dir=Path(model_dir);model_dir.mkdir(parents=True,exist_ok=True)
    spec=read(ROOT/'schema/model_download.json')
    for name,item in spec['files'].items():
        path=model_dir/name
        log('Checking cached '+name)
        if path.is_file() and path.stat().st_size==item['bytes'] and sha(path)==item['sha256']:
            log('Reusing verified '+name);continue
        log('Downloading only '+name+' from the pinned model revision')
        hf_hub_download(repo_id=spec['repo_id'],revision=spec['revision'],filename=name,local_dir=str(model_dir),force_download=path.is_file())
    verify_model(model_dir,log)
    save(model_dir/'verified_files.json',{'date':date.today().isoformat(),'repo_id':spec['repo_id'],'revision':spec['revision'],'files':spec['files']})

def download_missing_images(data_dir,log,workers=4):
    data_dir=Path(data_dir).resolve();manifest=read(data_dir/'manifest.json')
    def one(item):
        path=data_dir/'images'/item['file_name']
        if not path.resolve().is_relative_to(data_dir/'images'):raise ValueError('Invalid image path')
        expected=manifest['file_sha256']['images/'+item['file_name']]
        if path.is_file() and sha(path)==expected:return False
        url='https://images.cocodataset.org/val2017/'+item['file_name']
        with urllib.request.urlopen(url,timeout=60) as response:raw=response.read(item['source_bytes']+1)
        import hashlib
        if len(raw)!=item['source_bytes'] or hashlib.sha256(raw).hexdigest()!=item['source_sha256']:raise ValueError('Source image identity failed: '+item['file_name'])
        cleaned=strip_jpeg_metadata(raw)
        if hashlib.sha256(cleaned).hexdigest()!=expected:raise ValueError('Prepared image identity failed')
        path.parent.mkdir(exist_ok=True);temporary=path.with_suffix('.writing');temporary.write_bytes(cleaned);os.replace(temporary,path)
        return True
    log('Checking the fixed image cohort; missing images will be fetched individually.')
    flags=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(one,item) for item in manifest['images']]
        for count,job in enumerate(as_completed(jobs),1):
            flags.append(job.result())
            if count%50==0 or count==len(jobs):log(f'Image assets {count}/{len(jobs)} verified')
    log('Images downloaded: '+str(sum(flags))+'; the full COCO archive was not requested.')
