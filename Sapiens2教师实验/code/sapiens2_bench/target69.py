from __future__ import annotations
import numpy as np

def reference69(ann,target):
    body=np.asarray(ann['keypoints'],np.float64).reshape(17,3)
    foot=np.asarray(ann['foot_kpts'],np.float64).reshape(6,3)
    face=np.asarray(ann['face_kpts'],np.float64).reshape(68,3)
    joined=np.concatenate([body,foot,face]);valid=joined[:,2]>0
    valid[17:23]&=bool(ann['foot_valid']);valid[23:]&=bool(ann['face_valid'])
    xy=np.zeros((69,2),np.float64);mask=np.zeros(69,bool)
    for point in target['points']:
        i=point['target_index'];source=point.get('source_index_wholebody133')
        if source is not None:xy[i]=joined[source,:2];mask[i]=valid[source]
    return xy,mask

def project69(xy308,scores308,alignment):
    xy=np.full((69,2),np.nan,np.float32);scores=np.full(69,np.nan,np.float32)
    available=np.zeros(69,bool)
    for point in alignment['points']:
        source=point['model_index']
        if source is not None:
            i=point['target_index'];xy[i]=xy308[source];scores[i]=scores308[source];available[i]=True
    return xy,scores,available

def evaluate69(expected,xy_by_id,alignment):
    errors=[];normal=[];masks=[];pred_available=[]
    for person in expected:
        xy=np.asarray(xy_by_id[person.annotation_id],np.float64)
        if xy.shape!=(69,2):raise ValueError('Expected a fixed 69-slot prediction')
        available=np.isfinite(xy).all(axis=1)
        errors.append(np.linalg.norm(xy-person.reference69,axis=1));normal.append(errors[-1]/np.linalg.norm(person.bbox[2:]))
        masks.append(person.mask69 & available);pred_available.append(available)
    error=np.stack(errors);norm=np.stack(normal);mask=np.stack(masks);available=np.stack(pred_available)
    references=np.stack([p.mask69 for p in expected]);rows=[]
    for point in alignment['points']:
        i=point['target_index'];valid=mask[:,i];count=int(valid.sum())
        rows.append({'target_index':i,'target_id':point['target_id'],'mapping_status':point['mapping_status'],
             'model_index':point['model_index'],'model_name':point['model_name'],
             'reference_points':int(references[:,i].sum()),'predictions_available':int(available[:,i].sum()),'evaluated_points':count,
             'pck_bboxdiag_005_pct':float((norm[valid,i]<=.05).mean()*100) if count else None,
             'pck_bboxdiag_010_pct':float((norm[valid,i]<=.10).mean()*100) if count else None,
             'mean_error_px':float(error[valid,i].mean()) if count else None,
             'normalized_mean_error':float(norm[valid,i].mean()) if count else None})
    groups=[]
    for status,label in [('strict','公共身体足23点'),('candidate','面部18个名义对应点，待核查')]:
        indices=[p['target_index'] for p in alignment['points'] if p['mapping_status']==status]
        selected=mask[:,indices];count=int(selected.sum());e=error[:,indices];n=norm[:,indices]
        groups.append({'mapping_group':status,'label':label,'points_defined':len(indices),'evaluated_points':count,
             'pck_bboxdiag_005_pct':float((n[selected]<=.05).mean()*100) if count else None,
             'mean_error_px':float(e[selected].mean()) if count else None,
             'normalized_mean_error':float(n[selected].mean()) if count else None})
    return rows,groups

def json_coordinates(xy):
    return [[float(x),float(y)] if np.isfinite([x,y]).all() else None for x,y in xy]
