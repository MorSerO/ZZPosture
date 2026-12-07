"""Run on the cloud host only: fetch one frozen teacher into the bounded cache."""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,os,shutil,subprocess,sys,tarfile,time,urllib.parse,urllib.request,uuid,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,save,sha,digest,configuration,workspace,exclusive,db_connect,clean
from pose69train.storage import Budget

def endpoint(url,base):
    if not base or not url.startswith('https://huggingface.co/'):return url
    parsed=urllib.parse.urlsplit(base)
    if parsed.scheme not in ('https','http') or not parsed.netloc or parsed.path.strip('/') or parsed.query:raise ValueError('Use an HTTP endpoint origin without a path or query')
    return base.rstrip('/')+'/'+url.removeprefix('https://huggingface.co/')

def fetch(path,url,size,expected):
    if path.exists():
        if path.stat().st_size==size and sha(path)==expected:return
        raise ValueError('Existing cache file differs from locked identity: '+path.name)
    part=path.with_name(path.name+'.partial');path.parent.mkdir(parents=True,exist_ok=True);notice=time.perf_counter()
    for attempt in range(5):
        offset=part.stat().st_size if part.exists() else 0
        if offset>size:raise ValueError('Oversized partial; preserve it and review before retrying')
        if offset==size:
            if sha(part)==expected:os.replace(part,path);return
            raise ValueError('Complete partial has the wrong digest; preserve and review it')
        headers={'Accept-Encoding':'identity','User-Agent':'pose69-cloud-weights'}
        if offset:headers['Range']=f'bytes={offset}-'
        request_url=url
        if '/resolve/' in url:request_url+=('?download=true&request='+uuid.uuid4().hex)
        try:
            with urllib.request.urlopen(urllib.request.Request(request_url,headers=headers),timeout=70) as response:
                if offset and response.status==206:
                    if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise ValueError('Unsafe weight range response')
                elif response.status==200:offset=0
                else:raise ValueError('Unexpected weight response status')
                if 'text/html' in response.headers.get('Content-Type','').lower():raise ValueError('Weight source returned HTML')
                with part.open('ab' if offset else 'wb') as out:
                    while True:
                        raw=response.read(min(8*1024**2,size-offset+1))
                        if not raw:break
                        offset+=len(raw)
                        if offset>size:raise ValueError('Weight source exceeded locked size')
                        out.write(raw)
                        if time.perf_counter()-notice>=15:
                            print('Downloading',path.name,offset,'/',size,flush=True);notice=time.perf_counter()
            if offset!=size:raise OSError('Incomplete weight response')
            if sha(part)!=expected:raise ValueError('Weight content digest mismatch')
            os.replace(part,path);return
        except OSError:
            if attempt==4:raise
            time.sleep(min(2**attempt,8))

def extract_one(stream,target,item):
    if target.exists():
        if target.stat().st_size==item['bytes'] and sha(target)==item['sha256']:return
        raise ValueError('Existing extracted cache file differs from lock: '+target.name)
    target.parent.mkdir(parents=True,exist_ok=True);part=target.with_name(target.name+'.partial');h=hashlib.sha256();n=0
    with part.open('wb') as out:
        for raw in iter(lambda:stream.read(8*1024**2),b''):
            n+=len(raw)
            if n>item['bytes']:raise ValueError('Archive member exceeds locked size')
            out.write(raw);h.update(raw)
    if n!=item['bytes'] or h.hexdigest()!=item['sha256']:raise ValueError('Extracted teacher file differs from lock')
    os.replace(part,target)

def extract_locked(archive_path,destination,source,items):
    wanted={p['path']:p for p in items};found=set()
    for name in wanted:
        if not (destination/name).resolve().is_relative_to(destination.resolve()):raise ValueError('Unsafe locked output path')
    if source['kind']=='zip':
        with zipfile.ZipFile(archive_path) as archive:
            for name,item in wanted.items():
                member=source['members'][name];info=archive.getinfo(member)
                if info.file_size!=item['bytes']:raise ValueError('ZIP member size mismatch')
                with archive.open(info) as stream:extract_one(stream,destination/name,item)
                found.add(name)
    else:
        with tarfile.open(archive_path,'r|gz') as archive:
            for member in archive:
                if not member.isfile():continue
                p=PurePosixPath(member.name)
                if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe TAR entry')
                for name,item in wanted.items():
                    if member.name==name or member.name.endswith('/'+name):
                        if name in found or member.size!=item['bytes']:raise ValueError('Ambiguous or invalid TAR member')
                        with archive.extractfile(member) as stream:extract_one(stream,destination/name,item)
                        found.add(name)
    if found!=set(wanted):raise ValueError('Archive did not contain the complete locked package')

def run(args):
    from pose69train.teacher_protocol import active_teachers
    if args.teacher not in active_teachers():raise ValueError('Teacher is retired from the active five-family recipe')
    config=configuration(ROOT/'config.json');assets=read(ROOT/'schemas/teacher_assets.json')['teachers'];teacher=args.teacher
    entry=assets[teacher];source=read(ROOT/'schemas/cloud_download_sources.json')['teachers'][teacher]
    executable=str(ROOT/('.envs/onnx/bin/python' if entry['backend']=='onnx' else '.envs/metrabs/bin/python' if entry['backend']=='metrabs' else '.venv/bin/python'))
    if source['kind']=='native_hf':
        cmd=[sys.executable,str(ROOT/'train.py'),'cache-teacher','--teacher',teacher,'--python',executable]
        if args.hf_endpoint:cmd+=['--base-url',args.hf_endpoint.rstrip('/')+'/'+source['repo']+'/resolve/'+source['revision']]
        return subprocess.call(cmd,cwd=ROOT)
    budget=Budget(config);destination=budget.cache/'teachers'/teacher;destination.mkdir(parents=True,exist_ok=True)
    items=entry['files'];keys=['teacher:'+teacher+'/'+p['path'] for p in items];archive_key='teacher-archive:'+teacher
    with exclusive(workspace(config,'locks/gpu.lock')):
        budget.pinned.update(keys+[archive_key])
        try:
            for item,key in zip(items,keys):budget.reserve_cache(key,destination/item['path'],'teacher',item['bytes'])
            complete=all((destination/p['path']).is_file() and (destination/p['path']).stat().st_size==p['bytes'] and sha(destination/p['path'])==p['sha256'] for p in items)
            if not complete:
                if source['kind']=='files':
                    def task(item):
                        fetch(destination/item['path'],endpoint(source['files'][item['path']],args.hf_endpoint),item['bytes'],item['sha256'])
                    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(task,items))
                else:
                    archive_path=budget.cache/'teacher_archives'/(teacher+('.zip' if source['kind']=='zip' else '.tar.gz'))
                    archive_path.parent.mkdir(exist_ok=True);budget.reserve_cache(archive_key,archive_path,'teacher',source['archive_bytes'])
                    fetch(archive_path,source['url'],source['archive_bytes'],source['archive_sha256'])
                    extract_locked(archive_path,destination,source,items)
                    # Only the verified reconstructible archive in this cache is discarded.
                    assert archive_path.resolve().is_relative_to(budget.cache.resolve());archive_path.unlink()
                    with db_connect(budget.db_path) as db:db.execute('DELETE FROM cache WHERE key=?',(archive_key,))
            for item,key in zip(items,keys):
                if sha(destination/item['path'])!=item['sha256']:raise ValueError('Final package verification failed')
                budget.touch(key)
            path=workspace(config,'teacher_locations.json');locations=read(path) if path.exists() else {}
            locations[teacher]={'root':str(destination),'python':executable};save(path,locations)
            save(workspace(config,'teacher_receipts',teacher+'.json'),{'teacher':teacher,'files':items,'package_fingerprint':digest(items),'download_source':source})
        finally:budget.pinned.difference_update(keys+[archive_key])
    print('Teacher ready and configured:',teacher,flush=True);return 0

def main():
    registry=read(ROOT/'schemas/teacher_assets.json')['teachers'];parser=argparse.ArgumentParser()
    parser.add_argument('--teacher',choices=sorted(registry),required=True);parser.add_argument('--hf-endpoint');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.workers<1 or args.workers>8:parser.error('workers must be between 1 and 8')
    try:return run(args)
    except Exception as error:print('ERROR:',type(error).__name__,clean(error),file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())
