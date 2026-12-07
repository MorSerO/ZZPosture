"""Exercise the actual quick-validation ZIP with a real old pending checkpoint."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import zipfile

from PIL import Image

BASE=Path(__file__).resolve().parents[1]
RELEASE=BASE/'release'
AUDIT=BASE/'验收记录/quick_val_2026-11-19_001'
PATCH=RELEASE/'pose69-quick-val-fix.zip'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(name, folder):
    folder.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(RELEASE/'archive'/name) as archive:
        assert all((folder/member).resolve().is_relative_to(folder.resolve()) for member in archive.namelist())
        archive.extractall(folder)
    return folder/'pose69-training'


def run(root,*args,expected=0):
    result=subprocess.run([sys.executable,'-B',*args],cwd=root,capture_output=True,text=True,encoding='utf-8',timeout=90,
                          env={**os.environ,'POSE69_ROOT':str(root),'PYTHONUTF8':'1','CUDA_VISIBLE_DEVICES':''})
    assert result.returncode==expected,(args,result.stdout,result.stderr)
    return result.stdout+result.stderr


def prepare(root,fixture):
    config=read(root/'full_training_config.json')
    config.update(workspace_limit_gib=1,minimum_free_gib=0,test_mode=True,student_input_workers=3)
    (root/'config.json').write_text(json.dumps(config),encoding='utf-8')
    samples=[]
    image=Image.new('RGB',(63,81),(18,44,120))
    for role,count in [('train',4),('val',70),('quality_train',3),('quality_val',68)]:
        shared=fixture/(role+'.png')
        image.save(shared)
        for number in range(count):
            key=f'{role}-{number}'
            path=shared
            if role=='val':
                path=fixture/(key+'.png');image.save(path)
            samples.append({'sample_id':key,'image_key':key,'group_id':key,'source_family':'synthetic','role':role,
                            'image_uri':str(path),'width':63,'height':81,'bbox':[4,4,55,73],'keypoints':[[20,20]]*69,
                            'reference_mask':[True]*69,'reference_type':'fixture'})
    manifest=fixture/'rows.jsonl';manifest.write_text('\n'.join(json.dumps(row) for row in samples)+'\n',encoding='utf-8')
    run(root,'train.py','index','--manifest',str(manifest))
    return config


def apply(root):
    shutil.copyfile(PATCH,root/PATCH.name)
    result=run(root,PATCH.name)
    assert 'QUICK VAL PATCH INSTALLED' in result and 'quick-val-64-v1' in result
    assert 'QUICK VAL PATCH ALREADY INSTALLED' in run(root,PATCH.name)


QUALITY_PROBE='''
import json,sys,torch
sys.path.insert(0,'code')
from pose69train.common import configuration
from pose69train.data import Index
from pose69train.engine import QualityFeatures
from pose69train.models import build_model
conf=configuration(); index=Index(conf)
torch.set_num_threads(2)
model=build_model('flash',True).eval()
q=QualityFeatures(model,index,conf,'flash',torch.device('cpu'),'quality-fixture',True,lambda *a,**k:None)
try:
    assert q.count('quality_train')==3 and q.count('quality_val')==64
    expected={r['sample_id'] for r in index.rows('quality_val',gt=True,limit=64,shuffle=False)}
    actual={row[0] for row in q.db.execute("SELECT id FROM features WHERE role='quality_val'")}
    assert actual==expected
    example=next(r['sample_id'] for r in index.rows('quality_val',gt=True,skip=64,shuffle=False))
    q.db.execute("INSERT INTO features SELECT ?,role,x,error,mask FROM features WHERE role='quality_val' LIMIT 1",(example,))
    q.db.commit()
    assert q.count('quality_val')==64
    assert sum(len(x[0]) for x in q.batches('quality_val',16,0,0))==64
finally:q.close(); index.close()
print('QUALITY QUICK VAL PASSED')
'''


def main():
    parent=BASE/'.cache'
    with tempfile.TemporaryDirectory(dir=parent,prefix='quick_val_review_') as name:
        folder=Path(name).resolve();assert folder.is_relative_to(parent.resolve())
        fixture=folder/'dataset';fixture.mkdir()
        epoch=extract('pose69-training_before_quick_validation_001.zip',folder/'epoch')
        initial_config=prepare(epoch,fixture)
        command=('train.py','pretrain','--model','flash','--tiny','--device','cpu','--epochs','2',
                 '--batch-size','2','--grad-accum','1')
        first=run(epoch,*command,'--max-updates','1')
        assert '"validation_people": 70' in first
        best=epoch/'work/artifacts/_test/flash/stages/pretrain/best.safetensors'
        previous_sha=sha(best)
        index=epoch/'work/data/index.sqlite'
        with closing(sqlite3.connect(index.as_uri()+'?mode=ro',uri=True)) as db:
            payload,=db.execute("SELECT payload FROM samples WHERE role='val' ORDER BY bucket,id LIMIT 1 OFFSET 64").fetchone()
        missing=Path(json.loads(payload)['image_uri']).resolve()
        assert missing.is_relative_to(fixture) and missing.name.startswith('val-')
        missing.unlink()
        failed=run(epoch,*command,'--resume',expected=1)
        assert 'FileNotFoundError' in failed and 'validation_pending' in failed
        last=epoch/'work/artifacts/_test/flash/resume/last.pt'
        before=read(last.with_suffix('.json'))
        checkpoint=sha(last)
        assert (before['epoch'],before['offset'],before['global_step'],before['phase'])==(0,4,2,'validation_pending')
        apply(epoch)
        assert sha(last)==checkpoint and read(epoch/'config.json')=={**initial_config,'validation_samples':64,'epoch_validation_profile':'quick-val-64-v1'}
        run(epoch,'cloud/full_training_check.py','config')
        wrong=list(command); wrong[wrong.index('--epochs')+1]='3'
        rejected=run(epoch,*wrong,'--resume',expected=1)
        assert 'Resume signature differs' in rejected and sha(last)==checkpoint
        resumed=run(epoch,*command,'--resume')
        assert 'Resuming pending validation without replaying training' in resumed
        assert resumed.index('Validation progress')<resumed.index('Training {')
        assert resumed.count('"validation_people": 64')==2
        final=read(last.with_suffix('.json'))
        assert (final['epoch'],final['global_step'])==(2,4)
        stage_best=read(best.with_suffix('.json'))
        assert stage_best['validation_profile']=='quick-val-64-v1' and stage_best['validation']['validation_people']==64
        baseline=list((epoch/'work/artifacts/_test/flash/validation_baselines/pretrain').rglob('best.safetensors'))
        assert len(baseline)==1 and sha(baseline[0])==previous_sha
        pointer=read(epoch/'work/latest_flash.json')
        run_folder=epoch/'work'/pointer['run']
        assert [json.loads(line)['epoch'] for line in (run_folder/'history.jsonl').read_text().splitlines()]==[1,1]
        assert 'QUALITY QUICK VAL PASSED' in run(epoch,'-c',QUALITY_PROBE)
        for source, dirname in [('pose69-training_before_epoch_validation_001.zip','speed'),
                                ('pose69-training_before_student_speed_001.zip','base')]:
            alternate=extract(source,folder/dirname)
            shutil.copyfile(alternate/'full_training_config.json',alternate/'config.json')
            (alternate/'work').mkdir(exist_ok=True)
            apply(alternate)
            assert 'quick-val-64-v1' in run(alternate,'cloud/full_training_check.py','config')
        result={'date':'2026-11-19','state':'passed','source_versions_installed':3,'previous_val_people':70,
                'new_val_people':64,'quality_validation_limited':64,'checkpoint_preserved_by_installer':True,
                'pending_epoch_training_replayed':False,'training_hyperparameter_mismatch_rejected':True,
                'previous_best_archived':True,'completed_fixture_epochs':2,'patch_sha256':sha(PATCH),
                'platform':os.name,'formal_training_started':False}
        (AUDIT/('quick_val_resume_'+os.name+'.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
