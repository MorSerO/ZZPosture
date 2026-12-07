"""One real local training image per teacher; isolated probes never write production labels."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,save
from pose69train.data import Index
from pose69train.cli import launch
from pose69train.teacher_protocol import active_teachers
def main():
    base=ROOT/'.qa';base.mkdir(exist_ok=True)
    for n in range(1,10000):
        folder=base/('teacher_gpu_probe_'+str(n).zfill(3))
        try:folder.mkdir();break
        except FileExistsError:continue
    config=read(ROOT/'config.json');config['workspace']=str(folder/'work');Path(config['workspace']).mkdir()
    save(Path(config['workspace'])/'teacher_locations.json',read(ROOT/'work/teacher_locations.json'))
    with (ROOT/'work/manifests/gpa_train.jsonl').open(encoding='utf-8') as source:row=json.loads(next(source))
    row['role']='train';manifest=folder/'one_image.jsonl';manifest.write_text(json.dumps(row)+'\n')
    index=Index(config);index.build([manifest]);index.close();results=[]
    for teacher in sorted(active_teachers()-{'sapiens2-5b'}):
        code=launch(config,{'command':'label','teacher':teacher,'teacher_device':'cuda','label_mode':'reviewed','probe':1})
        pointer=read(Path(config['workspace'])/'latest_shared.json');run=Path(config['workspace'])/pointer['run']
        item={'teacher':teacher,'exit_code':code,'state':'passed' if code==0 else 'failed','run':str(run.relative_to(ROOT))}
        if (run/'teacher_gpu_acceptance.json').exists():item['onnx_operator_gpu_acceptance']=read(run/'teacher_gpu_acceptance.json')['state']
        if (run/'teacher_device.json').exists():item['tensorflow_device']=read(run/'teacher_device.json')
        results.append(item);save(folder/'summary.json',{'date':'2026-11-14','teachers':results,'formal_labels_written':False})
    require_all=all(r['state']=='passed' for r in results);print('LOCAL TEACHER PROBES',json.dumps({'passed':require_all,'folder':str(folder),'teachers':results}),flush=True)
    return 0 if require_all else 1
if __name__=='__main__':raise SystemExit(main())
