"""Extract and validate the shipped archive, then run its isolated tiny workflow."""
import argparse,hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--record-dir',type=Path);args=parser.parse_args()
    archive_path=BASE/'release/pose69-training.zip';cache=BASE/'.cache';cache.mkdir(exist_ok=True)
    for n in range(1,100000):
        folder=cache/f'training_release_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():assert (folder/name).resolve().is_relative_to(folder.resolve())
        archive.extractall(folder)
    root=folder/'pose69-training';manifest=json.loads((root/'release_manifest.json').read_text(encoding='utf-8'))
    checked=0
    for row in manifest['files']:
        p=root/row['path'];assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'];checked+=1
        if p.suffix=='.py':compile(p.read_text(encoding='utf-8'),str(p),'exec')
        if p.suffix=='.sh':assert b'\r' not in p.read_bytes()
    assert json.loads((root/'config.json').read_text())['workspace']=='work'
    records=args.record_dir or BASE/'验收记录/trainer_delivery_2026-11-13';records.mkdir(parents=True,exist_ok=True)
    with (records/'release_e2e.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([sys.executable,'-B',str(root/'tests/run_e2e.py')],cwd=root,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONUNBUFFERED':'1'})
        for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
        code=process.wait()
    assert code==0,'Fresh-extraction tiny workflow failed'
    qa=next((folder/'.cache').glob('trainer_e2e_*'));result=json.loads((qa/'e2e_result.json').read_text(encoding='utf-8'))
    assert not (qa/'work/artifacts/flash').exists() and not (qa/'work/artifacts/max').exists()
    value={'date':manifest['date'],'state':'passed','release_sha256':sha(archive_path),'source_files_verified':checked,
        'syntax_compile':'passed','shell_line_endings':'LF','fresh_archive_extraction':'passed',
        'tiny_commands':len(result['commands']),'isolated_fixture_only':True,'full_gpu_training_verified':False,
        'flash_only_before_max_assertion':'passed','no_production_training_artifacts':True,
        'e2e_result_path':str((qa/'e2e_result.json').relative_to(BASE))}
    (records/'release_verification.json').write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps(value,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
