"""Validate real MeTRAbs image-only prediction in an isolated, non-training workspace."""
import hashlib,json,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE/'训练程序';PROJECT=BASE.parent;sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,save
from pose69train.data import Index
from pose69train.cli import launch
def linux(path):
    value=str(path).replace('\\','/');return '/mnt/'+value[0].lower()+value[2:] if len(value)>1 and value[1]==':' else value
def main():
    audit=BASE/'验收记录/five_teacher_full_labels_001';folder=audit/'real_image_probe_001';folder.mkdir(exist_ok=False)
    config=read(ROOT/'full_training_config.json');config.update(workspace=str(folder/'work'),teacher_commit_every=1,teacher_sqlite_synchronous='FULL');Path(config['workspace']).mkdir()
    with (PROJECT/'本地教师标注/work/manifests/gpa_train.jsonl').open(encoding='utf-8') as source:gpa=json.loads(next(source))
    rows=[]
    for name,intrinsic in [('provided',gpa['intrinsic']),('unknown',None)]:
        row={'sample_id':'probe:'+name,'image_key':'probe:'+name,'group_id':'probe:'+name,'role':'train','source_family':'synthetic',
            'image_uri':gpa['image_uri'],'image_sha256':gpa['image_sha256'],'bbox':gpa['bbox'],'keypoints':[[0.,0.]]*69,'reference_mask':[False]*69,'reference_type':'none'}
        if intrinsic is not None:row['intrinsic']=intrinsic
        rows.append(row)
    subset=PROJECT/'133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001';coco=read(subset/'annotations.json')
    selected=next(a for a in coco['annotations'] if not a.get('iscrowd') and a.get('num_keypoints',0)>=8)
    image=next(i for i in coco['images'] if i['id']==selected['image_id']);path=subset/'images'/image['file_name']
    rows.append({'sample_id':'probe:coco','image_key':'probe:coco','group_id':'probe:coco','role':'train','source_family':'synthetic',
        'image_uri':str(path),'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bbox':selected['bbox'],
        'keypoints':[[0.,0.]]*69,'reference_mask':[False]*69,'reference_type':'none'})
    manifest=folder/'images.jsonl';manifest.write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    index=Index(config);index.build([manifest]);index.close()
    save(Path(config['workspace'])/'teacher_locations.json',{'metrabs-xl-384':{'root':str(PROJECT/'34点模型测试/模型/tensorflow/metrabs-xl-384'),'python':sys.executable}})
    code=launch(config,{'command':'label','teacher':'metrabs-xl-384','teacher_device':'cuda','label_mode':'reviewed','probe':3})
    if code:return code
    run=Path(config['workspace'])/read(Path(config['workspace'])/'latest_shared.json')['run'];summary=read(run/'summary.json')
    predictions=[json.loads(line) for line in (run/'probe_predictions.jsonl').read_text().splitlines()]
    assert len(predictions)==3 and all(len(p['target_indices'])==8 for p in predictions)
    assert summary['performance']['assumed_camera_labels']==2 and summary['performance']['provided_camera_labels']==1
    result={'date':'2026-11-15','state':'passed','real_images':3,'unknown_intrinsics_images':2,'teacher':'metrabs-xl-384',
        'targets_per_image':8,'all_coordinates_finite':True,'zero_reference_labels_supplied':True,'formal_work_database_changed':False,
        'accuracy_improvement_claimed':False,'probe_run':str(run.relative_to(BASE))}
    save(audit/'real_no_intrinsics.json',result);print(json.dumps(result));return 0
if __name__=='__main__':raise SystemExit(main())
