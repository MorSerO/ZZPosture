"""Compare real DWPose CPU coordinates for old/new input paths; no model download."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1];PROJECT=BASE.parent;TRAIN=BASE/'训练程序';sys.path.insert(0,str(TRAIN/'code'))
from pose69train.teacher_io import TeacherBudget,TeacherImageStore
from pose69train.teachers import OnnxTeacher
from pose69train.common import read
spec=importlib.util.spec_from_file_location('pose69train.old_input_coordinate_fixture',BASE/'方案归档/teacher_io_before_001/code/pose69train/storage.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

def main():
    folder=BASE/'.cache/teacher_io_coordinate_probe';folder.mkdir(exist_ok=True);work=folder/'work';work.mkdir(exist_ok=True)
    config=read(TRAIN/'config.json');config.update(workspace=str(work.resolve()),minimum_free_gib=0)
    legacy=old.ImageStore(old.Budget(config));budget=TeacherBudget(config);current=TeacherImageStore(budget)
    entry=read(TRAIN/'schemas/teacher_assets.json')['teachers']['dwpose-l-384'];out=BASE/'验收记录/teacher_speed_patch_001'
    model=OnnxTeacher(PROJECT/'133点模型测试/模型/dwpose-l-384',entry,out,'cpu');rows=[]
    try:
        source=PROJECT/'133点模型测试/实验/20261109_full_cuda_001/models/dwpose-l-384/predictions.jsonl'
        with source.open(encoding='utf-8') as f:
            for n,line in enumerate(f):
                if n==4:break
                row=json.loads(line);path=PROJECT/'133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001/images'/f'{row["image_id"]:012d}.jpg'
                a=legacy.get(str(path));b=current.get(str(path));assert a.tobytes()==b.tobytes()
                xy0,p0=model.predict(a,row['bbox_xywh']);xy1,p1=model.predict(b,row['bbox_xywh']);assert np.array_equal(xy0,xy1) and np.array_equal(p0,p1)
                rows.append({'annotation_id':row['annotation_id'],'point_count':133,'max_coordinate_difference_px':float(np.abs(xy0-xy1).max()),'response_difference':float(np.abs(p0-p1).max())})
    finally:current.close();budget.close()
    value={'date':'2026-11-14','state':'passed','backend':'existing real DWPose CPU model','people':4,'checks':rows,'model_weights_downloaded':False,'cloud_gpu_verified':False,'original_sealed_predictions_modified':False}
    (out/'real_coordinate_parity.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(json.dumps(value),flush=True)
if __name__=='__main__':main()
