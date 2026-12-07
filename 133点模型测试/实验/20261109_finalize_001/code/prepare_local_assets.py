"""Prepare loadable model layouts and a reproducible random image subset."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import stat
import zipfile

from PIL import Image
from onnx_metadata import inspect


ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def new_record(kind,date):
    for index in range(1,10000):
        target=ROOT/'实验'/f"{date.replace('-','')}_{kind}_{index:03d}"
        try:target.mkdir();return target
        except FileExistsError:continue
    raise RuntimeError('no unused record identifier')


def link_or_copy(source,target):
    if target.exists():
        if target.stat().st_size!=source.stat().st_size or sha(target)!=sha(source):
            raise ValueError('existing prepared asset does not match source')
        return 'existing_verified'
    target.parent.mkdir(parents=True,exist_ok=True)
    try:os.link(source,target);return 'hardlink'
    except OSError:shutil.copyfile(source,target);return 'copy'


def valid_box(ann):
    box=ann.get('bbox',[])
    return (not ann.get('iscrowd',0) and len(box)==4 and all(math.isfinite(float(v)) for v in box)
            and box[2]>0 and box[3]>0 and float(ann.get('area',0))>0)


def mask_for(ann,parts):
    mask=[]
    for part in parts:
        points=ann.get(part['annotation_field'],[])
        if len(points)!=part['count']*3:raise ValueError('unexpected annotation point array length')
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in points):
            raise ValueError('non-finite reference point')
        valid=part['validity_field'] is None or bool(ann.get(part['validity_field'],False))
        mask.extend(valid and points[3*i+2]>0 for i in range(part['count']))
    return mask


def dataset(date,seed,run):
    full=ROOT/'数据/COCO-WholeBody/annotations/coco_wholebody_val_v1.0.json'
    source=read(full);schema=read(ROOT/'文档/coco_wholebody133_点位定义.json')
    images={im['id']:im for im in source['images']}
    assert len(images)==5000 and len(source['annotations'])==11004
    by_image={i:[] for i in images}
    eligible=set();masks={}
    for ann in source['annotations']:
        by_image[ann['image_id']].append(ann)
        if not valid_box(ann):continue
        mask=mask_for(ann,schema['parts']);masks[ann['id']]=mask
        if any(mask[:17]) and any(mask[17:]):eligible.add(ann['image_id'])
    candidates=sorted(eligible)
    if len(candidates)<1000:raise ValueError('not enough eligible whole-body images')
    chosen=random.Random(seed).sample(candidates,1000)
    for index in range(1,10000):
        subset=ROOT/'数据/COCO-WholeBody/subsets'/f'coco_wholebody_val1000_seed{seed}_{index:03d}'
        if not subset.exists():break
    subset.mkdir(parents=True);(subset/'images').mkdir()
    source_images=PROJECT/'17点模型测试/COCO2017/val2017/val2017'
    retained_annotations=[];entries=[];validity_rows=[];part_points=Counter();part_persons=Counter()
    total_persons=0;image_modes=Counter();raw_hashes={}
    for image_id in chosen:
        image=images[image_id]
        filename=image['file_name']
        if Path(filename).name!=filename:raise ValueError('unexpected image filename')
        original=source_images/filename;dest=subset/'images'/filename
        with Image.open(original) as decoded:
            if decoded.size!=(image['width'],image['height']):raise ValueError('image dimensions disagree')
            decoded.load()
        digest=sha(original);mode=link_or_copy(original,dest)
        assert sha(dest)==digest
        image_modes[mode]+=1;raw_hashes[filename]=digest
        retained_annotations.extend(by_image[image_id])
        for ann in by_image[image_id]:
            mask=masks.get(ann['id'])
            if mask is None or not any(mask):continue
            total_persons+=1
            validity_rows.append({'image_id':image_id,'annotation_id':ann['id'],'valid_mask':mask})
            for part in schema['parts']:
                count=sum(mask[part['start']:part['end_exclusive']])
                part_points[part['id']]+=count
                part_persons[part['id']]+=int(count>0)
        entries.append({'image_id':image_id,'file_name':'images/'+filename,'width':image['width'],
                        'height':image['height'],'sha256':digest,'storage_mode':mode,
                        'shared_source_relative_to_project':original.relative_to(PROJECT).as_posix(),
                        'retained_annotations':len(by_image[image_id])})
    filtered={'images':[images[i] for i in chosen],'annotations':retained_annotations,'categories':source['categories']}
    if 'licenses' in source:filtered['licenses']=source['licenses']
    save(subset/'annotations.json',filtered)
    with (subset/'validity_masks.jsonl').open('w',encoding='utf-8') as stream:
        for row in validity_rows:stream.write(json.dumps(row,separators=(',',':'))+'\n')
    old=read(PROJECT/'17点模型测试/COCO2017/annotations_trainval2017/annotations/person_keypoints_val2017.json')
    original_annotations={a['id']:a for a in old['annotations']}
    common=0;differences=[]
    fields=['image_id','category_id','bbox','area','iscrowd','num_keypoints','keypoints']
    for ann in source['annotations']:
        reference=original_annotations.get(ann['id'])
        if reference is None:continue
        common+=1
        if any(ann.get(k)!=reference.get(k) for k in fields):differences.append(ann['id'])
    protocol={'date':date,'seed':seed,'sampler':'random.Random(seed).sample(sorted(eligible_ids),1000)',
              'sampling_without_replacement':True,'eligible_images':len(candidates),
              'eligibility':'at least one non-crowd person, positive finite bbox and area, valid body point and valid extra WholeBody point',
              'image_ids':chosen,'retained_annotation_count':len(retained_annotations),
              'crowd_and_zero_point_records_retained':True,'evaluable_persons':total_persons,
              'valid_reference_points':sum(part_points.values()),'valid_points_by_part':dict(part_points),
              'persons_with_valid_part':dict(part_persons),'images':entries,'image_storage':dict(image_modes),
              'source_annotation_sha256':sha(full),'body17_comparison':{'common_annotations':common,
                      'changed_annotation_count':len(differences),'fields':fields},
              'source_image_bytes_modified':False,'model_inference_run':False}
    save(subset/'sample_manifest.json',protocol)
    save(subset/'eligibility.json',{'image_ids':candidates,'criterion':protocol['eligibility']})
    save(subset/'joint_schema.json',schema)
    assert len(chosen)==len(set(chosen))==len(list((subset/'images').glob('*.jpg')))==1000
    assert all(sha(source_images/name)==value for name,value in raw_hashes.items())
    (subset/'README.md').write_text(f'''# COCO-WholeBody固定随机1000张

日期：{date}。seed={seed}，从{len(candidates)}张可评测全身图像中无放回随机抽1000张。

图片已逐张核对JPEG与尺寸、SHA256；实际存储方式为{dict(image_modes)}，复用本地COCO且未改原图片字节。后续图像改动另存衍生目录，保持这份参考资产不变。

筛选条件：至少一名非crowd人体有有效bbox/area、身体标注点以及至少一个新增部位标注点。只根据参考标注筛选，没有查看任何模型预测；这不是从全部5000张中不加条件抽样。

保留所选图像的全部{len(retained_annotations)}条原标注（包括crowd/忽略记录），供官方规则处理。有效人体{total_persons}，有效参考点{sum(part_points.values())}；各部位分母见sample_manifest.json。图像ID不同不等于受试者独立。

annotations.json为配套验证标注，joint_schema.json为133点定义，validity_masks.jsonl保存按部位有效性与v>0得到的参考掩码，sample_manifest.json保存抽样/路径/摘要。没有运行模型或取得准确率。
''',encoding='utf-8')
    save(subset/'checksums.json',{p.relative_to(subset).as_posix():sha(p) for p in subset.rglob('*') if p.is_file()})
    save(run/'dataset_receipt.json',{'subset_relative_to_experiment':subset.relative_to(ROOT).as_posix(),
             'images':1000,'seed':seed,'eligible_images':len(candidates),'annotations':len(retained_annotations),
             'evaluable_persons':total_persons,'valid_points':sum(part_points.values()),
             'image_storage':dict(image_modes),'body17_changed_annotations':len(differences),
             'source_annotation_sha256':sha(full),'sample_manifest_sha256':sha(subset/'sample_manifest.json')})
    print('Prepared dataset:',subset,'images',1000,'persons',total_persons,flush=True)
    return subset


def models(run):
    manifest=read(ROOT/'文档/下载清单.json');rows=[]
    for model in manifest['models']:
        folder=(ROOT/'模型'/model['id']).resolve()
        if not folder.is_relative_to(ROOT/'模型'):raise ValueError('model destination escapes model directory')
        folder.mkdir(exist_ok=True)
        files=[]
        if model.get('files'):
            item=next(f for f in model['files'] if f['repo_path'].endswith('.onnx'))
            original=ROOT/item['save_relative_to_experiment'];graph=folder/original.name
            mode=link_or_copy(original,graph)
            files.append({'path':graph.name,'bytes':graph.stat().st_size,'sha256':sha(graph),'mode':mode})
            meta=inspect(graph)
            sources={Path(f['repo_path']).name:ROOT/f['save_relative_to_experiment'] for f in model['files']}
            for tensor in meta['external_tensors']:
                location=tensor['external']['location'];target=(folder/location).resolve()
                if Path(location).is_absolute() or not target.is_relative_to(folder):raise ValueError('external tensor escapes model directory')
                source=sources[Path(location).name]
                if not target.exists():
                    mode=link_or_copy(source,target)
                    files.append({'path':target.relative_to(folder).as_posix(),'bytes':target.stat().st_size,'sha256':sha(target),'mode':mode})
                byte_width={1:4,10:2,11:8,16:2}[tensor['dtype']]
                needed=int(tensor['external'].get('offset',0))+int(tensor['external'].get('length',tensor['elements']*byte_width))
                if target.stat().st_size<needed:raise ValueError('external tensor data is too short')
        else:
            archive=ROOT/model['save_relative_to_experiment']
            with zipfile.ZipFile(archive) as zipped:
                if zipped.testzip() is not None:raise ValueError('model ZIP CRC failed')
                for item in zipped.infolist():
                    if item.is_dir():continue
                    if stat.S_ISLNK(item.external_attr>>16):raise ValueError('unexpected archive link')
                    if not item.filename.endswith(('.onnx','.json')):continue
                    name=Path(item.filename).name;target=(folder/name).resolve()
                    if not target.is_relative_to(folder):raise ValueError('archive destination is unsafe')
                    if target.exists():
                        source_digest=hashlib.sha256()
                        with zipped.open(item) as source:
                            for block in iter(lambda:source.read(1024**2),b''):source_digest.update(block)
                        if target.stat().st_size!=item.file_size or sha(target)!=source_digest.hexdigest():
                            raise ValueError('existing prepared SDK member differs from archive')
                    else:
                        with zipped.open(item) as source,target.open('xb') as output:shutil.copyfileobj(source,output,1024**2)
                    files.append({'path':name,'bytes':target.stat().st_size,'sha256':sha(target),'archive_member':item.filename})
            graphs=list(folder.glob('*.onnx'))
            if len(graphs)!=1:raise ValueError('expected one pose graph per SDK')
            graph=graphs[0];meta=inspect(graph)
        has_133=any(133 in output['shape'] for output in meta['outputs'])
        row={'model_id':model['id'],'label':model['label'],
             'model_file_relative_to_experiment':graph.relative_to(ROOT).as_posix(),
             'input_height_width_expected':model['input_height_width'],
             'graph_sha256':sha(graph),'floating_initializer_M':meta['floating_initializer_elements']/1e6,
             'num_keypoints_expected':133,'output_keypoint_count_declared':133 if has_133 else None,
             'output_shape_status':'133 declared' if has_133 else 'symbolic keypoint dimension; inference validation pending',
             'prepared_files':files,
             'static':meta,'gpu_inference_verified':False,'semantic_joint_mapping_verified':False}
        save(folder/'asset_lock.json',row);rows.append(row)
        print('Prepared model:',model['id'],'floating M',round(row['floating_initializer_M'],3),flush=True)
    save(ROOT/'模型/模型索引.json',{'scope':'static assets prepared; inference not executed','models':rows})
    save(run/'model_preparation.json',{'models':rows,'inference_run':False})
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--date',required=True);parser.add_argument('--seed',type=int,default=20261109)
    parser.add_argument('--reuse-subset')
    args=parser.parse_args();run=new_record('prepare',args.date)
    (run/'code').mkdir();(run/'inputs').mkdir()
    for name in ['prepare_local_assets.py','onnx_metadata.py']:shutil.copyfile(Path(__file__).parent/name,run/'code'/name)
    shutil.copyfile(ROOT/'文档/下载清单.json',run/'inputs/download_manifest.json')
    save(run/'status.json',{'state':'running','date':args.date,'kind':'static_models_and_random_subset'})
    try:
        if args.reuse_subset:
            subset=(ROOT/args.reuse_subset).resolve()
            if not subset.is_relative_to(ROOT/'数据/COCO-WholeBody/subsets'):raise ValueError('subset reference escapes data directory')
            sample=read(subset/'sample_manifest.json')
            if sample['seed']!=args.seed or len(sample['image_ids'])!=1000:raise ValueError('subset identity differs')
            save(run/'dataset_receipt.json',{'subset_relative_to_experiment':subset.relative_to(ROOT).as_posix(),
                 'images':1000,'seed':sample['seed'],'evaluable_persons':sample['evaluable_persons'],
                 'valid_points':sample['valid_reference_points'],'reused_existing_subset':True,
                 'sample_manifest_sha256':sha(subset/'sample_manifest.json')})
        else:
            subset=dataset(args.date,args.seed,run)
        rows=models(run)
        save(run/'status.json',{'state':'complete','date':args.date,'kind':'static_models_and_random_subset',
                    'models':len(rows),'images':1000,'subset':subset.relative_to(ROOT).as_posix(),'inference_run':False})
    except Exception as exc:
        save(run/'status.json',{'state':'failed','error_type':type(exc).__name__,'inference_run':False})
        raise
    finally:
        save(run/'checksums.json',{p.relative_to(run).as_posix():sha(p) for p in run.rglob('*') if p.is_file() and p!=run/'checksums.json'})
    print('Saved preparation record:',run,flush=True)


if __name__=='__main__':main()
