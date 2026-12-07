"""Prepare a separate local workspace while reusing immutable project assets."""
import hashlib,json,os,shutil,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];PROJECT=BASE.parent;SOURCE=BASE/'训练程序';LOCAL=PROJECT/'本地教师标注'
def linux(path):
    p=Path(path).resolve();return '/mnt/'+p.drive[0].lower()+p.as_posix()[2:]
def link(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():return
    try:os.link(source,target)
    except OSError:shutil.copyfile(source,target)
def main():
    LOCAL.mkdir(exist_ok=True)
    for folder in ['code','schemas','docs','tests','cloud']:
        for p in (SOURCE/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
                target=LOCAL/p.relative_to(SOURCE);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    names=['train.py','teacher_coop.py','check_next_teacher_image.py','stop_teacher_label.py','full_training_config.json',
        'requirements.txt','requirements-teacher-onnx.txt','requirements-teacher-sapiens.txt','setup_env.sh','run_stage.sh','label_full_teachers.sh','.gitignore']
    for name in names:shutil.copyfile(SOURCE/name,LOCAL/name)
    config=json.loads((SOURCE/'full_training_config.json').read_text());config.update(annotation_worker_profile='local',teacher_commit_every=1,teacher_sqlite_synchronous='FULL')
    if not (LOCAL/'config.json').exists():(LOCAL/'config.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    prepared=BASE/'.cache/ready_cloud_validation_002/pose69-training/work/manifests'
    for name in ['coco_train.jsonl','openimages_person.jsonl']:
        link(prepared/name,LOCAL/'work/manifests'/name)
    gpa=LOCAL/'work/manifests/gpa_train.jsonl';source_gpa=SOURCE/'work/datasets/gpa_train'
    if not gpa.exists():
        with (prepared/'gpa_train.jsonl').open(encoding='utf-8') as input_file,gpa.open('w',encoding='utf-8',newline='\n') as output:
            for line in input_file:
                row=json.loads(line);row['image_uri']=linux(source_gpa/Path(row['image_uri']).name);output.write(json.dumps(row,separators=(',',':'))+'\n')
    for path in (SOURCE/'work/input').glob('*'):
        if path.is_file():link(path,LOCAL/'work/input'/path.name)
    for directory in ['exchange/incoming','exchange/outgoing','runs','data','locks']:(LOCAL/'work'/directory).mkdir(parents=True,exist_ok=True)
    assets=json.loads((SOURCE/'schemas/teacher_assets.json').read_text())['teachers'];points=json.loads((SOURCE/'schemas/teacher_plan.json').read_text())['points']
    ids={p[k] for p in points for k in ('primary_teacher','review_teacher') if p.get(k)}-{'sapiens2-5b'};locations={}
    for teacher in sorted(ids):
        folder=PROJECT/('34点模型测试/模型/tensorflow' if assets[teacher]['backend']=='metrabs' else '133点模型测试/模型')/teacher
        for item in assets[teacher]['files']:
            path=folder/item['path'];assert path.is_file() and path.stat().st_size==item['bytes'],str(path)
        executable='/mnt/d/conda_envs/metrabs-gpu/bin/python' if assets[teacher]['backend']=='metrabs' else linux(LOCAL/'.envs/onnx/bin/python')
        locations[teacher]={'root':linux(folder),'python':executable}
    path=LOCAL/'work/teacher_locations.json'
    if not path.exists():path.write_text(json.dumps(locations,indent=2)+'\n',encoding='utf-8')
    settings={'wsl_python':'/mnt/d/conda_envs/metrabs-gpu/bin/python','worker_id':'worker-a'}
    if not (LOCAL/'local_settings.json').exists():(LOCAL/'local_settings.json').write_text(json.dumps(settings,indent=2)+'\n',encoding='utf-8')
    for name in ['local_teacher.ps1','setup_local_env.sh','prepare_local_index.py','requirements-local-onnx.txt','probe_local_teachers.py']:
        src=BASE/'工具/local_templates'/name;shutil.copyfile(src,LOCAL/name)
    for name,args in [('list_teachers.cmd','-Action list'),('pause_teacher.cmd','-Action pause'),('view_logs.cmd','-Action logs'),('setup_local_env.cmd','-Action setup')]+[
        ('start_'+teacher+'.cmd','-Action run -Teacher '+teacher) for teacher in sorted(ids)]:
        (LOCAL/name).write_bytes(('@echo off\r\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0local_teacher.ps1" '+args+'\r\nset "POSE_EXIT=%ERRORLEVEL%"\r\npause\r\nexit /b %POSE_EXIT%\r\n').encode('ascii'))
    result={'date':'2026-11-14','state':'files_prepared','teachers_registered':sorted(ids),'weights_downloaded':False,'new_dataset_images_downloaded':False,
        'source_data_and_models_reused':True,'formal_labelling_started':False,'index_preparation_required':True}
    (BASE/'验收记录/teacher_collaboration_001/local_preparation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
