"""Optional bounded weight cache, verified against frozen package identities."""
import os,shutil,time,urllib.request,urllib.error
from pathlib import Path
from .common import ROOT,read,save,sha,workspace,exclusive,Log
from .storage import Budget

def cache_teacher(config,args):
    teacher=args['teacher'];entry=read(ROOT/'schemas/teacher_assets.json')['teachers'][teacher];budget=Budget(config);log=Log()
    dest=budget.cache/'teachers'/teacher;dest.mkdir(parents=True,exist_ok=True)
    source=args.get('source');base=args.get('base_url')
    if not source and not base:
        if entry['backend']=='sapiens2':base='https://huggingface.co/'+entry['repo_id']+'/resolve/'+entry['revision']
        else:raise ValueError('Provide --source with an extracted verified package, or --base-url with matching files')
    keys=['teacher:'+teacher+'/'+item['path'] for item in entry['files']]
    with exclusive(workspace(config,'locks/gpu.lock')):
        budget.pinned.update(keys)
        try:
            for item,key in zip(entry['files'],keys):
                path=(dest/item['path']).resolve()
                if not path.is_relative_to(dest.resolve()):raise ValueError('Unsafe teacher package path')
                path.parent.mkdir(parents=True,exist_ok=True);size=item['bytes']
                budget.reserve_cache(key,path,'teacher',size)
                if path.exists() and path.stat().st_size==size and sha(path)==item['sha256']:budget.touch(key);continue
                if path.exists():path.unlink()
                part=path.with_name(path.name+'.partial')
                bundled={'config.json':'sapiens_config.json','preprocessor_config.json':'sapiens_preprocessor_config.json'}.get(item['path']) if entry['backend']=='sapiens2' else None
                if bundled:
                    shutil.copyfile(ROOT/'schemas'/bundled,part)
                elif source:
                    original=(Path(source)/item['path']).resolve()
                    if not original.is_relative_to(Path(source).resolve()):raise ValueError('Unsafe source package path')
                    if original.stat().st_size!=size or sha(original)!=item['sha256']:raise ValueError('Source teacher package does not match lock')
                    shutil.copyfile(original,part)
                else:
                    url=base.rstrip('/')+'/'+item['path'];last_notice=time.perf_counter()
                    for attempt in range(5):
                        offset=part.stat().st_size if part.exists() else 0
                        if offset>size:part.unlink();offset=0
                        if offset==size:
                            if sha(part)==item['sha256']:break
                            # Only this reconstructible cache partial is reset.
                            part.unlink();offset=0
                        headers={'Accept-Encoding':'identity','User-Agent':'pose69-weight-cache'}
                        if offset:headers['Range']=f'bytes={offset}-'
                        try:
                            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60) as response:
                                status=getattr(response,'status',200)
                                if offset and status==206:
                                    if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise ValueError('Weight range response mismatch')
                                elif offset and status==200:offset=0
                                elif offset:raise ValueError('Weight source cannot resume safely')
                                if 'text/html' in response.headers.get('Content-Type','').lower():raise ValueError('Weight source returned HTML')
                                with part.open('ab' if offset else 'wb') as stream:
                                    total=offset
                                    while True:
                                        chunk=response.read(min(8*1024**2,size-total+1))
                                        if not chunk:break
                                        total+=len(chunk)
                                        if total>size:raise ValueError('Weight exceeds locked size')
                                        stream.write(chunk)
                                        if time.perf_counter()-last_notice>15:log('Weight download',file=item['path'],received_bytes=total,expected_bytes=size);last_notice=time.perf_counter()
                            if part.stat().st_size!=size:raise OSError('Incomplete weight response')
                            break
                        except (OSError,urllib.error.URLError) as error:
                            if attempt==4:raise RuntimeError('Weight request failed; cache partial retained for retry') from error
                            time.sleep(min(2**attempt,8))
                if part.stat().st_size!=size or sha(part)!=item['sha256']:raise ValueError('Teacher weight integrity failed')
                os.replace(part,path);budget.touch(key);log('Teacher cache file verified',file=item['path'])
            locations_path=workspace(config,'teacher_locations.json');locations=read(locations_path) if locations_path.exists() else {}
            locations[teacher]={'root':str(dest),'python':args.get('python')};save(locations_path,locations)
            save(workspace(config,'teacher_receipts',teacher+'.json'),{'teacher':teacher,'files':entry['files'],'cache_is_reconstructible':True})
        finally:budget.pinned.difference_update(keys)
    log('Teacher is configured in bounded cache',teacher=teacher)
