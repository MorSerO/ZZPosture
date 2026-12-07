"""Independently verify the retained GPA images and their source references."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('subset',type=Path)
    args=parser.parse_args()
    root=args.subset.resolve()
    data=json.loads((root/'annotations.json').read_text(encoding='utf-8'))
    rows=data['images'];annotations=data['source_annotations']
    assert len(rows)==len(annotations)==1000
    assert len({x['image_id'] for x in rows})==1000
    assert len({x['annotation_id'] for x in rows})==1000
    assert len(list((root/'images').glob('*.png')))==1000
    shapes=Counter();cameras=Counter();pixel_hashes=Counter();errors=[];clean_count=0
    for row,source in zip(rows,annotations):
        assert source['image_id']==row['image_id'] and source['id']==row['annotation_id']
        assert source['istests'] in (True,1) and source['istrains'] in (False,0)
        path=root/row['file_name'];assert path.resolve().is_relative_to(root/'images')
        raw=path.read_bytes();assert sha(raw)==row['sha256']
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            im.load();rgb=im.convert('RGB')
            assert sha(rgb.tobytes())==row['decoded_rgb_sha256']
            assert 34853 not in im.getexif()
            assert not getattr(im,'text',{})
            assert im.size==(row['width'],row['height'])
            shapes[str(im.size)]+=1
        xyz=np.asarray(source['joint_cams'],dtype=np.float64).T
        xy=np.asarray(source['joint_imgs'],dtype=np.float64)
        assert xyz.shape==(34,3) and xy.shape==(34,2)
        assert np.array_equal(xyz,np.asarray(row['keypoints_3d_camera']))
        assert np.array_equal(xy,np.asarray(row['keypoints_2d']))
        focal=np.asarray(source['c_f']);center=np.asarray(source['c_c'])
        assert row['camera_intrinsics']['f']==focal.tolist()
        assert row['camera_intrinsics']['c']==center.tolist()
        projected=xyz[:,:2]/xyz[:,2:3]*focal+center
        error=float(np.linalg.norm(projected-xy,axis=1).max());assert error<=0.1
        errors.append(error);cameras[row['camera_id']]+=1;pixel_hashes[row['decoded_rgb_sha256']]+=1
        clean_count+=1
    assert sorted(cameras.values())==[200]*5
    verification={'state':'passed','date':'2026-11-08','image_count':len(rows),'source_annotation_count':len(annotations),
                  'joint_count':len(data['joint_names']),'camera_counts':dict(cameras),'image_dimensions':dict(shapes),
                  'readable_and_hash_verified_images':clean_count,'all_images_official_test':True,
                  'camera_reference_projection_max_error_pixels':max(errors),'exact_duplicate_rgb_groups':sum(n>1 for n in pixel_hashes.values()),
                  'duplicate_rgb_extra_images':sum(n-1 for n in pixel_hashes.values() if n>1),
                  'model_accuracy_measured':False,'sampling_is_globally_uniform_random':False}
    (root/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(root/'provenance/matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    edges=[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),
           (4,8),(8,9),(9,10),(10,11),(11,12),(12,13),(11,14),(14,15),
           (4,16),(16,17),(17,18),(18,19),(19,20),(20,21),(19,22),(22,23),
           (0,24),(24,25),(25,26),(26,27),(27,28),(0,29),(29,30),(30,31),(31,32),(32,33)]
    fig,axes=plt.subplots(2,4,figsize=(12,6.8))
    # Inspect eight spread records, retaining a stable reproducible preview.
    indices=np.linspace(0,len(rows)-1,8,dtype=int)
    for ax,index in zip(axes.flat,indices):
        row=rows[index];xy=np.asarray(row['keypoints_2d'])
        with Image.open(root/row['file_name']) as im:ax.imshow(im)
        for a,b in edges:ax.plot(xy[[a,b],0],xy[[a,b],1],color='#12e4b4',linewidth=1)
        ax.scatter(xy[:,0],xy[:,1],s=7,c='#ffb31a',edgecolors='black',linewidths=.2)
        ax.set_title(f"id {row['image_id']} / camera {row['camera_id']}",fontsize=9)
        ax.set_xlim(0,row['width']);ax.set_ylim(row['height'],0);ax.axis('off')
    fig.suptitle('GPA official test subset / reference keypoints / no model inference',fontsize=12)
    fig.tight_layout()
    fig.savefig(root/'preview_reference_keypoints.png',dpi=140,metadata={'Software':None})
    plt.close(fig)
    print(json.dumps(verification,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
