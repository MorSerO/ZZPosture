from __future__ import annotations
import csv
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from time import perf_counter
import threading

ROOT=Path(os.environ.get('SAPIENS2_EXPERIMENT_ROOT',str(Path(__file__).resolve().parents[2]))).resolve()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.writing')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)

def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):value.update(block)
    return value.hexdigest()

def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()

def csv_write(path,rows):
    rows=list(rows)
    if not rows:raise ValueError('An empty table cannot represent a successful evaluation')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def new_run(stage):
    if not re.fullmatch(r'[a-z0-9_]+',stage):raise ValueError('Invalid run stage')
    base=ROOT/'runs';base.mkdir(parents=True,exist_ok=True)
    for index in range(1,10000):
        path=base/(date.today().isoformat()+'_'+stage+'_'+f'{index:03d}')
        try:path.mkdir();return path
        except FileExistsError:continue
    raise RuntimeError('No unused run identifier')

def source_snapshot(target):
    paths=list((ROOT/'code').rglob('*.py'))+list((ROOT/'code').rglob('*.txt'))
    paths += [p for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.sh','.json','.txt','.md'}]
    paths += list((ROOT/'文档').glob('*.json'))+list((ROOT/'文档').glob('*.md'))
    paths += list((ROOT/'schema').glob('*.json'))+list((ROOT/'docs').glob('*.md'))
    hashes={}
    for path in sorted(paths):
        if '__pycache__' in path.parts:continue
        relative=path.relative_to(ROOT);dest=Path(target)/relative
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        hashes[relative.as_posix()]=sha(path)
    return hashes

def seal(directory):
    directory=Path(directory)
    save(directory/'checksums.json',{p.relative_to(directory).as_posix():sha(p) for p in sorted(directory.rglob('*'))
         if p.is_file() and p.name!='checksums.json' and '__pycache__' not in p.parts})

def clean_line(line):
    line=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',line.replace('\x00',''))
    line=re.sub(r'\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?','[runtime]',line)
    line=re.sub(r'https?://[^\s]+','[url]',line)
    return line.rstrip('\r\n')

class Log:
    def __init__(self,path=None):self.path=Path(path) if path else None;self.started=perf_counter()
    def __call__(self,message):
        line=f'[{perf_counter()-self.started:8.1f}s] '+clean_line(str(message))
        print(line,flush=True)
        if self.path:
            with self.path.open('a',encoding='utf-8') as stream:stream.write(line+'\n')

class Heartbeat:
    def __init__(self,log,label,interval=20):self.log=log;self.label=label;self.interval=interval;self.stop=threading.Event()
    def __enter__(self):
        self.start=perf_counter()
        def monitor():
            while not self.stop.wait(self.interval):self.log(self.label+f' still running ({perf_counter()-self.start:.0f}s)')
        self.thread=threading.Thread(target=monitor,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join(timeout=2)
