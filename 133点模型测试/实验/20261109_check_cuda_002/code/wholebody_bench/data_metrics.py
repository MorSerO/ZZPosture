from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .io_utils import read,sha


@dataclass
class Person:
    image_id:int
    annotation_id:int
    bbox:np.ndarray
    area:float
    reference:np.ndarray
    mask:np.ndarray


class Dataset:
    def __init__(self,root,verify=True):
        self.root=Path(root).resolve()
        self.manifest=read(self.root/'sample_manifest.json')
        self.schema=read(self.root/'joint_schema.json')
        if self.schema['num_keypoints']!=133:raise ValueError('expected COCO133 definition')
        self.parts=self.schema['parts']
        self.joints=self.schema['keypoints']
        self.sigmas=np.array([r['oks_sigma'] for r in self.joints],np.float64)
        if len(self.joints)!=133 or len(self.manifest['image_ids'])!=1000:raise ValueError('wrong sealed cohort')
        self.fingerprint=sha(self.root/'sample_manifest.json')
        if verify:
            for relative,expected in read(self.root/'checksums.json').items():
                path=(self.root/relative).resolve()
                if not path.is_relative_to(self.root) or sha(path)!=expected:raise ValueError('sealed subset changed: '+relative)
        self.raw=read(self.root/'annotations.json')
        self.images={r['id']:r for r in self.raw['images']}
        self.image_ids=list(self.manifest['image_ids'])
        if len(set(self.image_ids))!=1000 or set(self.images)!=set(self.image_ids):raise ValueError('image IDs disagree')
        self.by_image={i:[] for i in self.image_ids};self.persons={};self.raw_by_image={i:[] for i in self.image_ids}
        self.validity_conflicts=0
        for ann in self.raw['annotations']:
            self.raw_by_image[ann['image_id']].append(ann)
            if ann['category_id']!=1:raise ValueError('only person categories expected')
            bbox=np.asarray(ann['bbox'],np.float64)
            if ann.get('iscrowd',0) or bbox.shape!=(4,) or not np.isfinite(bbox).all() or (bbox[2:]<=0).any() or ann.get('area',0)<=0:continue
            chunks=[];valid=[]
            for group in self.parts:
                points=np.array(ann[group['annotation_field']],np.float64).reshape(group['count'],3)
                if not np.isfinite(points).all():raise ValueError('non-finite reference')
                labelled=points[:,2]>0
                ok=group['validity_field'] is None or bool(ann[group['validity_field']])
                if not ok:self.validity_conflicts+=int(labelled.sum())
                chunks.append(points[:,:2]);valid.extend((labelled & ok).tolist())
            mask=np.array(valid,dtype=bool)
            if not mask.any():continue
            person=Person(ann['image_id'],ann['id'],bbox,float(ann['area']),np.concatenate(chunks),mask)
            if person.annotation_id in self.persons:raise ValueError('duplicate annotation ID')
            self.persons[person.annotation_id]=person;self.by_image[person.image_id].append(person)
        for key in self.by_image:self.by_image[key].sort(key=lambda p:p.annotation_id)
        if len(self.persons)!=self.manifest['evaluable_persons'] or sum(p.mask.sum() for p in self.persons.values())!=self.manifest['valid_reference_points']:
            raise ValueError('sealed validity counts disagree')

    def select(self,count):
        if not 1<=count<=len(self.image_ids):raise ValueError('invalid image count')
        return self.image_ids[:count]

    def image_path(self,image_id):
        return self.root/'images'/self.images[image_id]['file_name']

    def expected(self,image_ids):
        return [p for i in image_ids for p in self.by_image[i]]

    def gt_for(self,image_ids):
        return {'images':[self.images[i] for i in image_ids],
                'annotations':[a for i in image_ids for a in self.raw_by_image[i]],
                'categories':self.raw['categories'],'info':{'description':'fixed COCO-WholeBody133 subset'}}


class Metrics:
    def __init__(self,expected,parts,joints,sigmas):
        self.expected_ids={p.annotation_id for p in expected};self.parts=parts;self.joints=joints;self.sigmas=sigmas
        self.rows=[];self.ids=set();self.errors=[];self.normalized=[];self.masks=[]

    def add(self,person,xy):
        xy=np.asarray(xy,np.float64)
        if xy.shape!=(133,2) or not np.isfinite(xy).all():raise ValueError('expected finite coordinates[133,2]')
        if person.annotation_id not in self.expected_ids or person.annotation_id in self.ids:raise ValueError('unexpected or duplicate prediction')
        error=np.linalg.norm(xy-person.reference,axis=1)
        norm=error/max(float(np.linalg.norm(person.bbox[2:])),1e-12)
        valid=person.mask
        oks=np.exp(-(error**2)/((self.sigmas*2)**2)/(person.area+np.spacing(1))/2)
        row={'image_id':person.image_id,'annotation_id':person.annotation_id,'labelled_keypoints':int(valid.sum()),
             'pck_bboxdiag_005_pct':float(np.mean(norm[valid]<=.05)*100),
             'pck_bboxdiag_010_pct':float(np.mean(norm[valid]<=.10)*100),
             'mean_error_px':float(error[valid].mean()),'normalized_mean_error':float(norm[valid].mean()),
             'person_oks':float(oks[valid].mean())}
        self.ids.add(person.annotation_id);self.rows.append(row);self.errors.append(error);self.normalized.append(norm);self.masks.append(valid.copy())
        return row

    def complete(self):
        if self.ids!=self.expected_ids or not self.rows:raise ValueError('incomplete predictions cannot produce a success summary')

    def group(self,indices):
        error=np.stack(self.errors)[:,indices];norm=np.stack(self.normalized)[:,indices];valid=np.stack(self.masks)[:,indices]
        count=int(valid.sum())
        return {'labelled_keypoints':count,'persons':int(valid.any(axis=1).sum()),
             'pck_bboxdiag_005_pct':float(np.mean(norm[valid]<=.05)*100) if count else None,
             'pck_bboxdiag_010_pct':float(np.mean(norm[valid]<=.10)*100) if count else None,
             'mean_error_px':float(error[valid].mean()) if count else None,
             'normalized_mean_error':float(norm[valid].mean()) if count else None,
             'p95_error_px':float(np.percentile(error[valid],95)) if count else None}

    def summary(self):
        self.complete()
        return {**self.group(list(range(133))),'mean_person_oks':float(np.mean([r['person_oks'] for r in self.rows]))}

    def body_rows(self):
        self.complete();result=[]
        for group in self.parts:
            result.append({'body_part_id':group['id'],'body_part':group['label'],
                           **self.group(list(range(group['start'],group['end_exclusive'])))})
        result.append({'body_part_id':'no_face65','body_part':'无脸65点子集',**self.group(list(range(23))+list(range(91,133)))})
        return result

    def joint_rows(self):
        self.complete()
        return [{'joint_index':r['index'],'joint_name':r['name'],'body_part_id':r['part'],**self.group([r['index']])} for r in self.joints]
