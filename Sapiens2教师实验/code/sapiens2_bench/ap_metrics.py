from __future__ import annotations
import contextlib
import copy
import io
import numpy as np
from pycocotools.coco import COCO
from .official_cocoeval import COCOeval
from .io_utils import clean_line

def prediction(person,xy,scores):
    xy=np.asarray(xy,np.float64);scores=np.maximum(np.asarray(scores,np.float64),0)
    if xy.shape!=(23,2) or scores.shape!=(23,) or not np.isfinite(xy).all() or not np.isfinite(scores).all():raise ValueError('Invalid AP prediction')
    points=np.column_stack([xy,scores])
    return {'image_id':person.image_id,'category_id':1,'keypoints':points[:17].reshape(-1).tolist(),
            'foot_kpts':points[17:].reshape(-1).tolist(),'score':float(scores[:17].mean()),'foot_score':float(scores[17:].mean())}

def evaluate(gt_data,predictions,sigmas23):
    if not predictions:raise ValueError('No AP predictions')
    stream=io.StringIO();rows=[]
    with contextlib.redirect_stdout(stream):
        gt=COCO();gt.dataset=copy.deepcopy(gt_data);gt.createIndex()
        dt=gt.loadRes(copy.deepcopy(predictions))
        for key,kind,indices in [('body17','keypoints_body',slice(0,17)),('foot6','keypoints_foot',slice(17,23))]:
            evaluator=COCOeval(gt,dt,kind,sigmas=np.asarray(sigmas23)[indices],use_area=True)
            evaluator.params.imgIds=[i['id'] for i in gt_data['images']]
            evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
            labels=['AP','AP50','AP75','AP_medium','AP_large','AR','AR50','AR75','AR_medium','AR_large']
            rows.append({'body_part_id':key,**{name+'_pct':float(evaluator.stats[i]*100) if evaluator.stats[i]>=0 else None for i,name in enumerate(labels)}})
    return rows,'\n'.join(clean_line(v) for v in stream.getvalue().splitlines())+'\n'
