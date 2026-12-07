"""Derive cloud-only download commands from the previously verified asset locks."""
import hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];PROJECT=BASE.parent;TRAIN=BASE/'训练程序'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for raw in iter(lambda:stream.read(8*1024**2),b''):h.update(raw)
    return h.hexdigest()
def main():
    models={p['id']:p for p in read(PROJECT/'133点模型测试/文档/下载清单.json')['models']}
    metrabs={p['id']:p for p in read(PROJECT/'34点模型测试/实验程序/models.json')['models']}
    assets=read(TRAIN/'schemas/teacher_assets.json')['teachers'];result={}
    for teacher,entry in assets.items():
        if entry['backend']=='sapiens2':
            result[teacher]={'kind':'native_hf','repo':entry['repo_id'],'revision':entry['revision']};continue
        if teacher in models:
            model=models[teacher]
            if 'download_url' in model:
                original=PROJECT/'133点模型测试'/model['save_relative_to_experiment']
                result[teacher]={'kind':'zip','url':model['download_url'],'archive_bytes':original.stat().st_size,'archive_sha256':sha(original),
                    'members':{f['path']:f['archive_member'] for f in read(PROJECT/'133点模型测试/模型'/teacher/'asset_lock.json')['prepared_files']}}
            else:
                result[teacher]={'kind':'files','files':{Path(f['repo_path']).name:f['download_url'] for f in model['files']}}
                assert set(result[teacher]['files'])=={f['path'] for f in entry['files']}
        else:
            model=metrabs[teacher]
            result[teacher]={'kind':'tar','url':model['official_url'],'archive_bytes':model['archive_bytes'],
                  'archive_sha256':model['archive_sha256'],'member_matching':'exact path or unique path suffix'}
    path=TRAIN/'schemas/cloud_download_sources.json'
    path.write_bytes((json.dumps({'date':'2026-11-13','weight_downloads_executed_locally':False,'teachers':result},indent=2)+'\n').encode())
    print('Prepared cloud download sources:',len(result))
if __name__=='__main__':main()
