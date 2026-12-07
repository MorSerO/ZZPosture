"""Stop only native label workers for this exact project/workspace, without broad kills."""
import argparse,json,os,signal,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def workspace_root(root=ROOT):
    config=json.loads((root/'config.json').read_text(encoding='utf-8-sig'));p=Path(config.get('workspace','work'))
    return (p if p.is_absolute() else root/p).resolve()
def identity(pid,proc=Path('/proc')):
    p=proc/str(pid)
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split();return fields[0],fields[19]
    except (OSError,IndexError):return None
def find_workers(root=ROOT,proc=Path('/proc'),uid=None):
    work=workspace_root(root);wanted=(work/'runs/shared').resolve();uid=os.getuid() if uid is None else uid;result=[]
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=uid:continue
            args=[v.decode('utf-8',errors='replace') for v in (p/'cmdline').read_bytes().split(b'\0') if v]
            if 'pose69train' not in args or '_worker' not in args or '--request' not in args:continue
            request=Path(args[args.index('--request')+1]).resolve()
            if not request.is_relative_to(wanted):continue
            data=json.loads(request.read_text(encoding='utf-8-sig'))
            if data['args']['command']!='label' or Path(data['config']['workspace']).resolve()!=work:continue
            state=identity(int(p.name),proc)
            if not state or state[0]=='Z':continue
            result.append({'pid':int(p.name),'teacher':data['args']['teacher'],'run':request.parent.name,'identity':state})
        except (OSError,KeyError,ValueError,IndexError):continue
    return result
def lock_available(work):
    import fcntl
    p=work/'locks/gpu.lock';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+b') as stream:
        try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:return False
        fcntl.flock(stream.fileno(),fcntl.LOCK_UN);return True
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');parser.add_argument('--wait-seconds',type=int,default=60);parser.add_argument('--terminate',action='store_true');args=parser.parse_args()
    if os.name!='posix' or not Path('/proc').exists():raise RuntimeError('Run this stop helper on the Linux training server')
    work=workspace_root();workers=find_workers()
    if not workers:print('No matching teacher worker found.',flush=True)
    for item in workers:
        print('Matched teacher:',item['teacher'],'PID:',item['pid'],'run:',item['run'],flush=True)
        if not args.dry_run and identity(item['pid'])==item['identity']:os.kill(item['pid'],signal.SIGTERM if args.terminate else signal.SIGINT)
    if args.dry_run:return 0
    start=time.perf_counter()
    while time.perf_counter()-start<max(1,args.wait_seconds):
        remaining=[p for p in workers if identity(p['pid']) not in (None,('Z',p['identity'][1]))]
        if not remaining and lock_available(work):
            print('TEACHER STOPPED; WORKSPACE LOCK RELEASED. Existing committed labels and environments are retained.',flush=True);return 0
        time.sleep(.5)
    print('Still exiting or another task owns the workspace. No force-kill was sent; wait and run this helper again.',flush=True);return 1
if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:print('STOP FAILED:',type(error).__name__,str(error),file=sys.stderr);raise SystemExit(1)
