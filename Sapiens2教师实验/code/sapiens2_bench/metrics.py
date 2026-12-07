from __future__ import annotations
import numpy as np

GROUPS=[('public23','公共身体与足23点',list(range(23))),('body17','身体17点',list(range(17))),
        ('foot6','足部6点',list(range(17,23))),('head5','头部鼻眼耳',[0,1,2,3,4]),
        ('shoulders','双肩',[5,6]),('elbows','双肘',[7,8]),('wrists','双腕',[9,10]),
        ('hips','双髋',[11,12]),('knees','双膝',[13,14]),('ankles','双踝',[15,16]),
        ('left_foot','左足',[17,18,19]),('right_foot','右足',[20,21,22])]

class Metrics:
    def __init__(self,expected,joints):
        self.expected={p.annotation_id for p in expected};self.joints=joints
        self.ids=[];self.errors=[];self.normalized=[];self.masks=[];self.instance_rows=[]
    def add(self,person,xy):
        xy=np.asarray(xy,np.float64)
        if xy.shape!=(23,2) or not np.isfinite(xy).all():raise ValueError('Expected finite public keypoints[23,2]')
        if person.annotation_id not in self.expected or person.annotation_id in self.ids:raise ValueError('Unexpected or duplicate person')
        error=np.linalg.norm(xy-person.reference,axis=1);normal=error/np.linalg.norm(person.bbox[2:])
        self.ids.append(person.annotation_id);self.errors.append(error);self.normalized.append(normal);self.masks.append(person.mask.copy())
        result=self._aggregate(error[None],normal[None],person.mask[None])
        self.instance_rows.append({'image_id':person.image_id,'annotation_id':person.annotation_id,**result})
        return result
    @staticmethod
    def _aggregate(errors,normal,masks):
        count=int(masks.sum())
        return {'labelled_keypoints':count,'persons':int(masks.any(axis=1).sum()),
                'pck_bboxdiag_005_pct':float(np.mean(normal[masks]<=.05)*100) if count else None,
                'pck_bboxdiag_010_pct':float(np.mean(normal[masks]<=.10)*100) if count else None,
                'mean_error_px':float(np.mean(errors[masks])) if count else None,
                'normalized_mean_error':float(np.mean(normal[masks])) if count else None,
                'p95_error_px':float(np.percentile(errors[masks],95)) if count else None}
    def complete(self):
        if set(self.ids)!=self.expected or len(self.ids)!=len(self.expected) or not self.ids:raise ValueError('Incomplete predictions')
    def group(self,indices):
        self.complete()
        return self._aggregate(np.stack(self.errors)[:,indices],np.stack(self.normalized)[:,indices],np.stack(self.masks)[:,indices])
    def parts(self):return [{'body_part_id':key,'body_part':label,**self.group(indices)} for key,label,indices in GROUPS]
    def per_joint(self):return [{'joint_index':i,'joint_name':name,**self.group([i])} for i,name in enumerate(self.joints)]
