from __future__ import annotations

import csv
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

PROGRAM=Path(__file__).resolve().parents[1]
EXPERIMENT=Path(os.environ.get('POSE133_ROOT',str(PROGRAM.parent))).resolve()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.writing')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):value.update(block)
    return value.hexdigest()


def csv_write(path,rows):
    rows=list(rows)
    if not rows:raise ValueError('empty metric table cannot represent a success')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def create_run(stage,device,run_date=None):
    prefix=(run_date or date.today().isoformat()).replace('-','')+f'_{stage}_{device}_'
    base=EXPERIMENT/'实验';base.mkdir(exist_ok=True)
    for number in range(1,10000):
        path=base/(prefix+f'{number:03d}')
        try:path.mkdir();return path
        except FileExistsError:continue
    raise RuntimeError('no unused run identifier')


def clean_line(text):
    # Native Windows runtime stderr may mix UTF-16 ASCII with UTF-8 Python output.
    text=text.replace('\x00','')
    text=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',text)
    text=re.sub(r'\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?','[runtime]',text)
    return text.rstrip('\r\n')


def snapshot(target):
    rows=[]
    for path in PROGRAM.rglob('*'):
        relative=path.relative_to(PROGRAM)
        if path.is_file() and path.suffix in {'.py','.txt','.json','.md'} and not {'.cache','__pycache__'}.intersection(relative.parts):
            rows.append((path,relative))
    for path in EXPERIMENT.iterdir():
        if path.is_file() and (path.suffix in {'.cmd','.ps1','.md','.txt'} or path.name=='运行设置.json'):
            rows.append((path,Path('launchers')/path.name))
    for name in ['133点环境配置与一键实验.md','模型调研与评测方案.md']:
        path=EXPERIMENT/'文档'/name
        if path.is_file():rows.append((path,Path('documentation')/name))
    hashes={}
    for source,relative in rows:
        destination=Path(target)/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination);hashes[relative.as_posix()]=sha(source)
    return hashes


def seal(directory):
    directory=Path(directory)
    save(directory/'checksums.json',{p.relative_to(directory).as_posix():sha(p) for p in directory.rglob('*')
                                    if p.is_file() and p!=directory/'checksums.json' and '__pycache__' not in p.parts})
