"""WholeBody evaluation with the retained official Python evaluator."""
from __future__ import annotations
import contextlib
import copy
import io
import numpy as np
from pycocotools.coco import COCO
from .official_cocoeval import COCOeval
from .io_utils import clean_line

TYPES={'wholebody':'keypoints_wholebody','body':'keypoints_body','foot':'keypoints_foot',
       'face':'keypoints_face','lefthand':'keypoints_lefthand','righthand':'keypoints_righthand'}


def make_prediction(person,xy,scores,parts):
    nonnegative=np.maximum(np.asarray(scores,np.float64),0)
    triples=np.column_stack([xy,nonnegative])
    result={'image_id':person.image_id,'category_id':1}
    for group in parts:
        a,b=group['start'],group['end_exclusive']
        result[group['annotation_field']]=triples[a:b].reshape(-1).tolist()
        result['score' if group['id']=='body' else group['id']+'_score']=float(nonnegative[a:b].mean())
    result['wholebody_score']=float(nonnegative.mean())
    return result


def evaluate(gt_data,predictions,parts,sigmas):
    if not predictions:raise ValueError('no predictions for official AP')
    stream=io.StringIO();rows=[]
    with contextlib.redirect_stdout(stream):
        gt=COCO();gt.dataset=copy.deepcopy(gt_data);gt.createIndex()
        # COCO loadRes derives detection area from the body17 prediction, as the author format does.
        dt=gt.loadRes(copy.deepcopy(predictions))
        for key in ['wholebody','body','foot','face','lefthand','righthand']:
            group=next((g for g in parts if g['id']==key),None)
            selected=sigmas if group is None else sigmas[group['start']:group['end_exclusive']]
            evaluator=COCOeval(gt,dt,TYPES[key],sigmas=selected,use_area=True)
            evaluator.params.imgIds=[i['id'] for i in gt_data['images']]
            evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
            stats=evaluator.stats
            labels=['AP','AP50','AP75','AP_medium','AP_large','AR','AR50','AR75','AR_medium','AR_large']
            row={'body_part_id':key,'status':'evaluated' if stats[0]>=0 else 'no_valid_reference'}
            row.update({label+'_pct':float(stats[i]*100) if stats[i]>=0 else None for i,label in enumerate(labels)})
            rows.append(row)
    return rows,'\n'.join(clean_line(line) for line in stream.getvalue().splitlines())+'\n'
