from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from .io_utils import read,sha
from .target69 import reference69

@dataclass
class Person:
    image_id:int
    annotation_id:int
    bbox:np.ndarray
    area:float
    reference:np.ndarray
    mask:np.ndarray
    reference69:np.ndarray|None=None
    mask69:np.ndarray|None=None

def reference23(ann):
    body=np.asarray(ann['keypoints'],np.float64).reshape(17,3)
    foot=np.asarray(ann['foot_kpts'],np.float64).reshape(6,3)
    points=np.concatenate([body,foot])
    if not np.isfinite(points).all():raise ValueError('Non-finite reference')
    mask=points[:,2]>0
    mask[17:] &= bool(ann['foot_valid'])
    return points[:,:2],mask

class Dataset:
    def __init__(self,root,verify=True):
        self.root=Path(root).resolve();self.manifest=read(self.root/'manifest.json')
        self.raw=read(self.root/'annotations.json');self.image_ids=list(self.manifest['image_ids'])
        target=read(self.root/'target69.json')
        self.images={v['id']:v for v in self.raw['images']}
        if len(set(self.image_ids))!=len(self.image_ids) or set(self.images)!=set(self.image_ids):raise ValueError('Image identity mismatch')
        if verify:
            for name,digest in self.manifest['file_sha256'].items():
                path=(self.root/name).resolve()
                if not path.is_relative_to(self.root) or sha(path)!=digest:raise ValueError('Cohort integrity failed: '+name)
        self.by_image={i:[] for i in self.image_ids};self.persons={}
        chosen=set(self.manifest['annotation_ids'])
        for ann in self.raw['annotations']:
            if ann['id'] not in chosen:continue
            bbox=np.asarray(ann['bbox'],np.float64)
            if ann.get('iscrowd',0) or bbox.shape!=(4,) or not np.isfinite(bbox).all() or (bbox[2:]<=0).any() or ann['area']<=0:
                raise ValueError('Invalid selected person')
            reference,mask=reference23(ann)
            if not mask.any():raise ValueError('Selected person has no public-point reference')
            p=Person(ann['image_id'],ann['id'],bbox,float(ann['area']),reference,mask)
            p.reference69,p.mask69=reference69(ann,target)
            if p.annotation_id in self.persons:raise ValueError('Duplicate person')
            self.persons[p.annotation_id]=p;self.by_image[p.image_id].append(p)
        if set(self.persons)!=chosen:raise ValueError('Person IDs do not match the sealed manifest')
        for persons in self.by_image.values():persons.sort(key=lambda v:v.annotation_id)
        if sum(int(p.mask.sum()) for p in self.persons.values())!=self.manifest['public23_reference_points']:
            raise ValueError('Reference-point count mismatch')
        if sum(int(p.mask69.sum()) for p in self.persons.values())!=self.manifest['target69_reference_points']:
            raise ValueError('Target69 reference-point count mismatch')
    def select(self,count):
        if not 1<=count<=len(self.image_ids):raise ValueError('Invalid number of images')
        return self.image_ids[:count]
    def expected(self,images):return [p for image in images for p in self.by_image[image]]
    def image_path(self,image_id):
        path=(self.root/'images'/self.images[image_id]['file_name']).resolve()
        if not path.is_relative_to(self.root/'images'):raise ValueError('Image path leaves the cohort')
        return path
    def load_image(self,image_id):
        with Image.open(self.image_path(image_id)) as image:image=ImageOps.exif_transpose(image).convert('RGB')
        info=self.images[image_id]
        if image.size!=(info['width'],info['height']):raise ValueError('Image dimensions differ from annotation')
        return image
    def gt_for(self,images):
        selected=set(images)
        return {'images':[self.images[i] for i in images],
                'annotations':[a for a in self.raw['annotations'] if a['image_id'] in selected],
                'categories':self.raw['categories'],'info':{'description':'Fixed public body17 and foot6 evaluation'}}
