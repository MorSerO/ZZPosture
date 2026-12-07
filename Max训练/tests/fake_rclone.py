"""Minimal stand-in for the rclone commands used by colab/upload_to_drive.py (tests only).

Remote paths look like 'gdrive:pose69_max/base/x'; the part after the colon is mapped to the folder
in FAKE_DRIVE_ROOT. FAKE_RCLONE_CORRUPT=1 flips one byte of every rcat upload.
"""
import hashlib,json,os,shutil,sys
from pathlib import Path

ROOT=Path(os.environ['FAKE_DRIVE_ROOT'])

def local(remote):
    return ROOT/remote.split(':',1)[1]

def positional(args):
    out=[];skip=False
    for a in args:
        if skip:skip=False;continue
        if a in ('--drive-chunk-size','--stats'):skip=True;continue
        if a.startswith('-'):continue
        out.append(a)
    return out

def main():
    cmd,args=sys.argv[1],positional(sys.argv[2:])
    if cmd=='version':print('rclone fake');return 0
    if cmd=='lsjson':
        folder=local(args[0])
        if not folder.is_dir():print('directory not found',file=sys.stderr);return 3
        entries=[{'Name':p.name,'Size':p.stat().st_size,'Hashes':{'md5':hashlib.md5(p.read_bytes()).hexdigest()}}
                 for p in sorted(folder.iterdir()) if p.is_file()]
        print(json.dumps(entries));return 0
    if cmd=='rcat':
        data=sys.stdin.buffer.read()
        if os.environ.get('FAKE_RCLONE_CORRUPT') and data:data=bytes([data[0]^1])+data[1:]
        dst=local(args[0]);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data);return 0
    if cmd=='copyto':
        dst=local(args[1]);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(args[0],dst);return 0
    if cmd=='moveto':
        os.replace(local(args[0]),local(args[1]));return 0
    if cmd=='deletefile':
        local(args[0]).unlink();return 0
    print('unsupported fake rclone command',cmd,file=sys.stderr);return 2

if __name__=='__main__':sys.exit(main())
