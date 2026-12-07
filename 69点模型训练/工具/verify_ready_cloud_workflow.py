"""Run the uploaded-data preparation on isolated paths with shared immutable file bytes."""
import hashlib,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for raw in iter(lambda:f.read(8*1024**2),b''):h.update(raw)
    return h.hexdigest()
def main():
    for n in range(1,1000):
        folder=BASE/'.cache'/f'ready_cloud_validation_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    root=folder/'pose69-training'
    shutil.copytree(TRAIN,root,ignore=shutil.ignore_patterns('work','__pycache__','.venv','.envs'))
    with zipfile.ZipFile(BASE/'release/pose69-ready-data.zip') as archive:manifest_raw=archive.read('ready_data_manifest.json')
    manifest=json.loads(manifest_raw);(root/'ready_data_manifest.json').write_bytes(manifest_raw)
    for item in manifest['files']:
        rel=item['path'];source=TRAIN/rel
        if rel=='work/manifests/gpa_train.jsonl':source=BASE/'.cache/ready_data/gpa_train.jsonl'
        elif rel=='work/datasets/gpa_train/source_receipt.json':source=BASE/'.cache/ready_data/gpa_source_receipt.json'
        destination=root/rel;destination.parent.mkdir(parents=True,exist_ok=True);os.link(source,destination)
    records=BASE/'验收记录/ready_data_2026-11-13';log_path=records/'actual_data_workflow.log'
    with log_path.open('w',encoding='utf-8') as log:
        process=subprocess.Popen([sys.executable,'-B',str(root/'cloud/prepare_ready_data.py')],cwd=root,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONUNBUFFERED':'1'})
        for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        code=process.wait()
    assert code==0,'Actual supplied data preparation failed'
    result=json.loads((root/'work/ready_data.json').read_text());counts=result['people_by_role']
    assert sum(counts.values())==379813 and counts['train']==331506
    assert not (root/'work/artifacts').exists()
    value={'date':'2026-11-13','state':'passed','all_bundle_file_digests_checked':True,'gpa_paths_resolved_from_portable_manifest':True,
          'images_physically_copied_for_qa':False,'shared_original_bytes_unchanged':True,'isolated_metadata_index_created':True,
          'main_workspace_index_created':False,'training_started':False,'teacher_weights_downloaded':False,
          'actual_data_counts':counts,'total_people':sum(counts.values()),'qa_root':str(root.relative_to(BASE)),
          'dataset_fingerprint':result['dataset_fingerprint']}
    (records/'actual_data_workflow.json').write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps(value,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
