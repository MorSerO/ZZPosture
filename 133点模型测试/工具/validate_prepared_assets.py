"""Independently validate the delivered random subset and model layouts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import onnx

from onnx_metadata import inspect


ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--date',required=True)
    args=parser.parse_args()
    subset=ROOT/'数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001'
    manifest=read(subset/'sample_manifest.json')
    eligibility=read(subset/'eligibility.json')['image_ids']
    assert random.Random(manifest['seed']).sample(sorted(eligibility),1000)==manifest['image_ids']
    assert len(set(manifest['image_ids']))==len(list((subset/'images').glob('*.jpg')))==1000
    checksum=read(subset/'checksums.json')
    for relative,expected in checksum.items():assert sha(subset/relative)==expected,relative
    for image in manifest['images']:
        source=PROJECT/image['shared_source_relative_to_project']
        assert sha(source)==image['sha256'] and sha(subset/image['file_name'])==image['sha256']
    annotations=read(subset/'annotations.json');schema=read(subset/'joint_schema.json')
    ids=set(manifest['image_ids'])
    assert {i['id'] for i in annotations['images']}==ids
    assert len(annotations['annotations'])==manifest['retained_annotation_count']
    assert all(a['image_id'] in ids and a['category_id']==1 for a in annotations['annotations'])
    by_id={a['id']:a for a in annotations['annotations']}
    counts=Counter();people=Counter();rows=0
    with (subset/'validity_masks.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);ann=by_id[row['annotation_id']];computed=[]
            assert not ann.get('iscrowd',0) and ann['bbox'][2]>0 and ann['bbox'][3]>0 and ann['area']>0
            for group in schema['parts']:
                points=np.asarray(ann[group['annotation_field']],dtype=np.float64).reshape(group['count'],3)
                valid=np.isfinite(points).all(axis=1)&(points[:,2]>0)
                if group['validity_field'] and not ann[group['validity_field']]:valid[:]=False
                computed.extend(valid.tolist());counts[group['id']]+=int(valid.sum())
                people[group['id']]+=int(valid.any())
            assert computed==row['valid_mask'] and len(computed)==133
            rows+=1
    assert rows==manifest['evaluable_persons']
    assert dict(counts)==manifest['valid_points_by_part']
    assert dict(people)==manifest['persons_with_valid_part']
    assert sum(counts.values())==manifest['valid_reference_points']
    full=read(ROOT/'数据/COCO-WholeBody/annotations/coco_wholebody_val_v1.0.json')
    full_by_id={a['id']:a for a in full['annotations']}
    assert all(a==full_by_id[a['id']] for a in annotations['annotations'])
    rebuilt=set()
    for ann in full['annotations']:
        box=ann.get('bbox',[])
        if ann.get('iscrowd',0) or len(box)!=4 or box[2]<=0 or box[3]<=0 or ann.get('area',0)<=0:continue
        body=np.asarray(ann['keypoints']).reshape(17,3)
        extra=any(bool(ann[group['validity_field']]) and
                  bool((np.asarray(ann[group['annotation_field']]).reshape(group['count'],3)[:,2]>0).any())
                  for group in schema['parts'][1:])
        if (body[:,2]>0).any() and extra:rebuilt.add(ann['image_id'])
    assert sorted(rebuilt)==sorted(eligibility)
    prepared=read(ROOT/'模型/模型索引.json')['models']
    assert len(prepared)==8
    verified_files=0
    for model in prepared:
        folder=ROOT/'模型'/model['model_id'];graph=ROOT/model['model_file_relative_to_experiment']
        for file in model['prepared_files']:
            path=folder/file['path']
            assert path.stat().st_size==file['bytes'] and sha(path)==file['sha256']
            verified_files+=1
        info=inspect(graph)
        assert info['inputs'][0]['shape'][2:]==model['input_height_width_expected']
        assert model['num_keypoints_expected']==133
        assert any(133 in o['shape'] for o in info['outputs']) or info['initializer_shapes_with_133']
        if model['model_id']=='vitpose-plus-h-133':
            assert len(info['external_tensors'])==393 and len(model['prepared_files'])==394
            for tensor in info['external_tensors']:
                assert (folder/tensor['external']['location']).is_file()
        print('Verified prepared model',model['model_id'],flush=True)
    # Cross-check the lightweight reader with the reference protobuf parser.
    for model_id in ['dwpose-m-256','vitpose-plus-h-133']:
        item=next(m for m in prepared if m['model_id']==model_id)
        graph=ROOT/item['model_file_relative_to_experiment']
        reference=onnx.load(str(graph),load_external_data=False)
        total=sum(int(np.prod(t.dims,dtype=np.int64)) for t in reference.graph.initializer if t.data_type in {1,10,11,16,17,18,19,20})
        assert total==inspect(graph)['floating_initializer_elements']
    report={'date':args.date,'state':'static_assets_and_random_subset_verified','images':1000,
            'evaluable_persons':rows,'retained_annotations':len(annotations['annotations']),
            'valid_reference_points':sum(counts.values()),'valid_points_by_part':dict(counts),
            'sampling_reproduced':True,'image_and_subset_hashes_verified':True,
            'source_images_unchanged':True,'all_subset_annotation_records_match_full_source':True,
            'subset_manifest_sha256':sha(subset/'sample_manifest.json'),
            'subset_annotation_sha256':sha(subset/'annotations.json'),
            'full_annotation_sha256':sha(ROOT/'数据/COCO-WholeBody/annotations/coco_wholebody_val_v1.0.json'),
            'model_index_sha256':sha(ROOT/'模型/模型索引.json'),
            'models':8,'prepared_model_files_verified':verified_files,'h_external_files':393,
            'metadata_reader_crosschecked':True,'inference_run':False,'gpu_execution_verified':False}
    (ROOT/'文档/下载与子集验收.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
