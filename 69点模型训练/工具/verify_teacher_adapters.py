"""Read-only, one-person CPU adapter check against sealed previous predictions."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image

BASE=Path(__file__).resolve().parents[1];PROJECT=BASE.parent;TRAIN=BASE/'训练程序'
sys.path.insert(0,str(TRAIN/'code'))
from pose69train.teachers import OnnxTeacher,verify_files
from pose69train.common import read,save,sha,Log

def main():
    folder=BASE/'验收记录/trainer_delivery_2026-11-13/teacher_adapters';folder.mkdir(parents=True,exist_ok=True)
    assets=read(TRAIN/'schemas/teacher_assets.json')['teachers'];rows=[]
    for teacher in ['dwpose-l-384','vitpose-plus-l-133']:
        prediction_file=PROJECT/'133点模型测试/实验/20261109_full_cuda_001/models'/teacher/'predictions.jsonl'
        before=sha(prediction_file)
        with prediction_file.open(encoding='utf-8') as stream:reference=json.loads(next(stream))
        path=PROJECT/'133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001/images'/f'{reference["image_id"]:012d}.jpg'
        model_root=PROJECT/'133点模型测试/模型'/teacher;entry=assets[teacher]
        verify_files(model_root,entry,Log());adapter=OnnxTeacher(model_root,entry,folder,'cpu')
        with Image.open(path) as image:xy,responses=adapter.predict(image.convert('RGB'),reference['bbox_xywh'])
        error=np.linalg.norm(xy-np.asarray(reference['keypoints_2d']),axis=-1)
        row={'teacher':teacher,'backend':'CPU adapter sanity check','people':1,'max_position_difference_px':float(error.max()),
             'mean_position_difference_px':float(error.mean()),'sealed_prediction_unchanged':before==sha(prediction_file),
             'not_a_new_accuracy_or_speed_benchmark':True,'not_a_cuda_acceptance':True}
        rows.append(row);print(json.dumps(row),flush=True)
        assert error.max()<=2.0 and row['sealed_prediction_unchanged']
        del adapter
    save(folder/'result.json',{'state':'passed','tests':rows,'full_teacher_matrix_verified':False})
if __name__=='__main__':main()
