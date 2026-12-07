"""Resumable public asset acquisition with content checks and neutral receipts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import urljoin, urlparse
import uuid

import requests


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
STATE = threading.local()
LOCK = threading.Lock()
RUN = None
STARTED = time.perf_counter()


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    temporary = path.with_name(path.name+'.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def event(kind, **values):
    row = {'event':kind,'elapsed_seconds':round(time.perf_counter()-STARTED,3),**values}
    with LOCK:
        with (RUN/'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=False),flush=True)


def client():
    if not hasattr(STATE,'session'):
        STATE.session=requests.Session()
        STATE.session.trust_env=False
    return STATE.session


def path_for(relative):
    path=(ROOT/relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('asset path escapes experiment folder')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def fetch(item):
    target=path_for(item['target'])
    expected=item['bytes'];digest=item.get('sha256')
    if target.exists():
        actual=sha(target)
        if target.stat().st_size!=expected or (digest and actual!=digest):
            raise ValueError('existing complete asset does not match the locked identity')
        return {'path':item['target'],'bytes':expected,'sha256':actual,'mode':'existing_verified'}
    source=item.get('reuse_source')
    if source:
        source=PROJECT/source
        if source.is_file() and source.stat().st_size==expected and sha(source)==digest:
            try:
                os.link(source,target);mode='verified_local_hardlink'
            except OSError:
                shutil.copyfile(source,target);mode='verified_local_copy'
            return {'path':item['target'],'bytes':expected,'sha256':digest,'mode':mode,
                    'source':source.relative_to(PROJECT).as_posix()}
    partial=target.with_name(target.name+'.part')
    for attempt in range(5):
        offset=partial.stat().st_size if partial.exists() else 0
        if offset==expected and (not digest or sha(partial)==digest):
            partial.rename(target)
            return {'path':item['target'],'bytes':expected,'sha256':sha(target),'mode':'resumed_download'}
        try:
            url=item['url']
            if 'huggingface.co/' in url:
                url+='?download=true&fetch='+uuid.uuid4().hex
            headers={'User-Agent':'pose-asset-acquisition/1','Cache-Control':'no-cache'}
            if offset:headers['Range']=f'bytes={offset}-'
            with client().get(url,headers=headers,stream=True,timeout=(20,70)) as response:
                response.raise_for_status()
                append=bool(offset and response.status_code==206)
                if append and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise ValueError('unexpected resumed range')
                if not append:offset=0
                last=time.monotonic()
                with partial.open('ab' if append else 'wb') as output:
                    for block in response.iter_content(1024**2):
                        if not block:continue
                        output.write(block);offset+=len(block)
                        if offset>expected:raise ValueError('asset exceeds expected size')
                        if time.monotonic()-last>12:
                            event('transfer_progress',file=target.name,bytes=offset,total_bytes=expected)
                            last=time.monotonic()
            if partial.stat().st_size!=expected:raise ValueError('incomplete asset size')
            actual=sha(partial)
            if digest and actual!=digest:raise ValueError('published asset digest mismatch')
            partial.rename(target)
            return {'path':item['target'],'bytes':expected,'sha256':actual,'mode':'downloaded'}
        except (requests.RequestException,OSError,ValueError) as exc:
            code=getattr(getattr(exc,'response',None),'status_code',None)
            event('transfer_retry',file=target.name,attempt=attempt+1,error_type=type(exc).__name__,http_status=code)
            if attempt==4:raise RuntimeError('locked public asset transfer failed') from None
            time.sleep(min(2**attempt,8))


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__();self.action=None;self.fields={}
    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        if tag=='form' and 'download' in values.get('action',''):
            self.action=values['action']
        if tag=='input' and values.get('name'):
            self.fields[values['name']]=values.get('value','')


def acquire_annotation(date):
    destination=ROOT/'数据/COCO-WholeBody/annotations/coco_wholebody_val_v1.0.json'
    if destination.exists():
        data=json.loads(destination.read_text(encoding='utf-8'))
        assert data.get('annotations') and data.get('images')
        return {'path':destination.relative_to(ROOT).as_posix(),'mode':'existing_annotation',
                'bytes':destination.stat().st_size,'retained_sha256':sha(destination)}
    url='https://drive.usercontent.google.com/download'
    params={'id':'1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb','export':'download','confirm':'t'}
    partial=destination.with_name('validation_source.part')
    for attempt in range(4):
        try:
            response=client().get(url,params=params,stream=True,timeout=(20,70))
            response.raise_for_status()
            if 'text/html' in response.headers.get('Content-Type',''):
                body=response.raw.read(400000,decode_content=True).decode('utf-8',errors='replace');response.close()
                form=DownloadForm();form.feed(body)
                if not form.action:raise ValueError('public annotation download form unavailable')
                action=urljoin(url,form.action)
                if urlparse(action).hostname not in {'drive.usercontent.google.com','drive.google.com'}:
                    raise ValueError('unexpected annotation download form host')
                response=client().get(action,params=form.fields,stream=True,timeout=(20,70));response.raise_for_status()
            total=0;source_hash=hashlib.sha256();last=time.monotonic()
            with response,partial.open('wb') as output:
                if 'text/html' in response.headers.get('Content-Type',''):
                    raise ValueError('annotation endpoint returned HTML')
                for block in response.iter_content(1024**2):
                    if not block:continue
                    total+=len(block)
                    if total>1024**3:raise ValueError('annotation exceeds bounded transfer size')
                    source_hash.update(block);output.write(block)
                    if time.monotonic()-last>10:
                        event('annotation_progress',bytes=total);last=time.monotonic()
            data=json.loads(partial.read_text(encoding='utf-8'))
            assert len(data['images'])==5000 and data['annotations']
            assert any('face_kpts' in a and 'lefthand_kpts' in a for a in data['annotations'])
            # Retain all pose labels, while minimizing unrelated image metadata.
            image_fields={'id','file_name','width','height','license'}
            retained={'images':[{k:v for k,v in image.items() if k in image_fields} for image in data['images']],
                      'annotations':data['annotations'],'categories':data['categories']}
            if 'licenses' in data:
                retained['licenses']=[{k:v for k,v in entry.items() if k in {'id','url'}} for entry in data['licenses']]
            save(destination,retained)
            receipt={'path':destination.relative_to(ROOT).as_posix(),'mode':'downloaded_metadata_minimized',
                     'source_bytes':total,'source_sha256':source_hash.hexdigest(),
                     'bytes':destination.stat().st_size,'retained_sha256':sha(destination),
                     'image_metadata_fields_retained':sorted(image_fields),
                     'pose_annotation_records_unchanged':True,'images':len(retained['images']),
                     'annotations':len(retained['annotations']),'date':date}
            # The temporary incoming representation is not an archived dataset.
            partial.unlink()
            return receipt
        except (requests.RequestException,OSError,ValueError,AssertionError,KeyError) as exc:
            response_code=getattr(getattr(exc,'response',None),'status_code',None)
            event('annotation_retry',attempt=attempt+1,error_type=type(exc).__name__,http_status=response_code)
            if attempt==3:raise RuntimeError('public annotation transfer failed') from None
            time.sleep(min(2**attempt,8))


def main():
    global RUN
    parser=argparse.ArgumentParser();parser.add_argument('--date',required=True)
    args=parser.parse_args()
    if len(args.date)!=10 or args.date[4]!='-' or args.date[7]!='-':raise ValueError('date must use YYYY-MM-DD')
    manifest=json.loads((ROOT/'文档/下载清单.json').read_text(encoding='utf-8'))
    for number in range(1,10000):
        RUN=ROOT/'实验'/f"{args.date.replace('-','')}_download_{number:03d}"
        try:RUN.mkdir();break
        except FileExistsError:continue
    (RUN/'code').mkdir();(RUN/'inputs').mkdir()
    shutil.copyfile(Path(__file__),RUN/'code/acquire_assets.py')
    shutil.copyfile(ROOT/'文档/下载清单.json',RUN/'inputs/download_manifest.json')
    save(RUN/'status.json',{'state':'running','date':args.date,'kind':'asset_acquisition'})
    old_root=PROJECT/'17点模型测试/pose_benchmark/weights/vitpose-plus-h-256'
    old=json.loads((old_root/'lock.json').read_text(encoding='utf-8'))['external_files']
    jobs=[]
    for model in manifest['models']:
        if model.get('files'):
            for item in model['files']:
                job={'target':item['save_relative_to_experiment'],'url':item['download_url'],
                     'bytes':item['bytes'],'sha256':item['sha256_expected'],'model_id':model['id']}
                key=Path(item['repo_path']).name
                if key in old and old[key]['sha256']==job['sha256'] and old[key]['bytes']==job['bytes']:
                    job['reuse_source']=(old_root/key).relative_to(PROJECT).as_posix()
                jobs.append(job)
        else:
            jobs.append({'target':model['save_relative_to_experiment'],'url':model['download_url'],
                         'bytes':model['remote_metadata']['bytes'],'sha256':None,'model_id':model['id']})
    needed=sum(j['bytes'] for j in jobs if not j.get('reuse_source') and not path_for(j['target']).exists())
    if shutil.disk_usage(ROOT).free<needed+2*1024**3:raise OSError('not enough space for acquisition and reserve')
    records=[];failures=[]
    event('acquisition_start',assets=len(jobs),expected_network_bytes=needed,run=RUN.name)
    with ThreadPoolExecutor(max_workers=4) as pool, ThreadPoolExecutor(max_workers=1) as data_pool:
        annotation=data_pool.submit(acquire_annotation,args.date)
        futures={pool.submit(fetch,j):j for j in sorted(jobs,key=lambda j:j['bytes'],reverse=True)}
        for future in as_completed(futures):
            job=futures[future]
            try:
                record=future.result();record['model_id']=job['model_id'];records.append(record)
                event('asset_ready',file=Path(job['target']).name,mode=record['mode'],bytes=record['bytes'],completed=len(records),total=len(jobs))
            except Exception as exc:
                failures.append({'path':job['target'],'error_type':type(exc).__name__})
                event('asset_failed',file=Path(job['target']).name,error_type=type(exc).__name__)
            save(RUN/'assets.json',{'files':records,'failures':failures})
        try:
            annotation_record=annotation.result();save(RUN/'annotation_receipt.json',annotation_record)
            event('annotation_ready',bytes=annotation_record['bytes'])
        except Exception as exc:
            failures.append({'asset':'validation_annotation','error_type':type(exc).__name__})
    state='complete' if not failures else 'incomplete'
    save(RUN/'status.json',{'state':state,'date':args.date,'kind':'asset_acquisition',
          'verified_files':len(records),'expected_files':len(jobs),'failures':failures,
          'elapsed_seconds':time.perf_counter()-STARTED,'model_inference_run':False})
    event('acquisition_finished',state=state,verified_files=len(records))
    save(RUN/'checksums.json',{p.relative_to(RUN).as_posix():sha(p) for p in RUN.rglob('*') if p.is_file() and p!=RUN/'checksums.json'})
    return 1 if failures else 0


if __name__=='__main__':raise SystemExit(main())
