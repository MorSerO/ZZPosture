"""Prepare a portable, fixed cohort from existing assets without model inference."""
from __future__ import annotations
import argparse
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent
sys.path.insert(0,str(ROOT/'code'))
from sapiens2_bench.io_utils import read,save,sha
from sapiens2_bench.assets import strip_jpeg_metadata

def zip_add(archive,name,raw):
    info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3
    info.external_attr=0o100644<<16;info.compress_type=zipfile.ZIP_DEFLATED
    archive.writestr(info,raw)

def prepare():
    import numpy as np
    from PIL import Image,ImageOps
    source=PROJECT/'133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001'
    original_manifest=read(source/'sample_manifest.json');raw=read(source/'annotations.json')
    schema=ROOT/'schema';schema.mkdir(exist_ok=True)
    native=read(ROOT/'文档/model_keypoints308.json');save(schema/'keypoints308.json',native)
    wb=read(source/'joint_schema.json')['keypoints'];native_by_name={p['name']:p['index'] for p in native['keypoints']}
    names=[r['name'] for r in wb[:23]];mapping=[native_by_name[n] for n in names]
    assert mapping==[0,1,2,3,4,5,6,7,8,62,41,9,10,11,12,13,14,15,16,17,18,19,20]
    save(schema/'public23.json',{'names':names,'model_indices':mapping,'oks_sigmas':[p['oks_sigma'] for p in wb[:23]],
          'source_schema_sha256':sha(source/'joint_schema.json'),'native_schema_sha256':sha(schema/'keypoints308.json')})
    target=read(PROJECT/'output/research/69点候选点表与指标依赖.json')
    save(schema/'target69.json',target)
    face_candidates={'F8':'tip_of_chin','F27':'center_of_nose_root','F30':'tip_of_nose',
       'F31':'r_outer_corner_of_nose','F33':'bottom_center_of_nose','F35':'l_outer_corner_of_nose',
       'F36':'r_outer_end_of_upper_lash_line','F39':'r_inner_end_of_upper_lash_line',
       'F42':'l_inner_end_of_upper_lash_line','F45':'l_outer_end_of_upper_lash_line',
       'F48':'r_outer_corner_of_mouth','F51':'center_of_cupid_bow','F54':'l_outer_corner_of_mouth','F57':'center_of_lower_outer_lip',
       'F60':'r_inner_corner_of_mouth','F62':'center_of_upper_inner_lip','F64':'l_inner_corner_of_mouth','F66':'center_of_lower_inner_lip'}
    alignment=[]
    for point in target['points']:
        pid=point['id'];source_name=None;status='unsupported'
        if pid.startswith(('C','W')):source_name=point['source_name'];status='strict'
        elif pid in face_candidates:source_name=face_candidates[pid];status='candidate'
        if source_name is not None and source_name not in native_by_name:raise ValueError('Candidate landmark not found: '+source_name)
        alignment.append({'target_index':point['target_index'],'target_id':pid,'mapping_status':status,
                          'model_index':native_by_name[source_name] if source_name is not None else None,'model_name':source_name})
    assert sum(p['mapping_status']=='strict' for p in alignment)==23
    assert sum(p['mapping_status']=='candidate' for p in alignment)==18
    save(schema/'target69_alignment.json',{'target_points':69,'strict_points':23,'candidate_points':18,'unsupported_points':28,
         'candidate_note':'Name-based anatomical anchor proposals; confirm on pilot overlays before treating these as agreed correspondences.',
         'points':alignment})
    metadata=read(ROOT/'验收记录/upstream_metadata.json')
    lock={'repo_id':'facebook/sapiens2-pose-5b','revision':metadata['model_revision'],'files':{},
          'license_url':'https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md',
          'architecture':{'hidden_size':2432,'layers':56,'attention_heads':32,'keypoints':308,'input_hw':[1024,768]}}
    for item in metadata['model_files']:
        name=item['name'];digest=item['lfs']['sha256'] if item.get('lfs') else metadata[name+'_sha256']
        lock['files'][name]={'bytes':item['size'],'sha256':digest}
    save(schema/'model_download.json',lock)
    shutil.copyfile(ROOT/'文档/hf_config.json',schema/'reference_model_config.json')
    shutil.copyfile(ROOT/'文档/hf_preprocessor_config.json',schema/'reference_preprocessor_config.json')
    output=ROOT/'data/cohort';(output/'images').mkdir(parents=True,exist_ok=True);(output/'baselines').mkdir(exist_ok=True)
    # Keep only task-relevant annotation fields and preserve ignore records.
    fields={'id','image_id','category_id','bbox','area','iscrowd','num_keypoints','keypoints','foot_kpts','foot_valid','face_kpts','face_valid','face_box'}
    clean={'images':[{k:i[k] for k in ['id','file_name','width','height']} for i in raw['images']],
           'annotations':[{k:v for k,v in a.items() if k in fields} for a in raw['annotations']],
           'categories':raw['categories'],'info':{'description':'Fixed evaluation images; body17 and foot6 reference'}}
    save(output/'annotations.json',clean)
    save(output/'target69.json',target)
    baseline_root=PROJECT/'133点模型测试/实验/20261109_full_cuda_001/models'
    baselines=[];reference_ids=None
    for folder in sorted(p for p in baseline_root.iterdir() if p.is_dir()):
        path=folder/'predictions.npz'
        if not path.is_file():continue
        with np.load(path,allow_pickle=False) as arrays:
            ids=arrays['annotation_ids'].copy();image_ids=arrays['image_ids'].copy()
            if reference_ids is None:reference_ids=ids
            assert set(map(int,ids))==set(map(int,reference_ids))
            dest=output/'baselines'/(folder.name+'.npz')
            target_xy=np.full((len(ids),69,2),np.nan,np.float32);target_scores=np.full((len(ids),69),np.nan,np.float32)
            for point in target['points']:
                index=point.get('source_index_wholebody133')
                if index is not None:
                    target_xy[:,point['target_index']]=arrays['keypoints'][:,index];target_scores[:,point['target_index']]=arrays['responses'][:,index]
            np.savez_compressed(dest,annotation_ids=ids,image_ids=image_ids,keypoints=arrays['keypoints'][:,:23],responses=arrays['responses'][:,:23],
                   target69=target_xy,target69_responses=target_scores)
        baselines.append({'model_id':folder.name,'file':dest.name,'source_prediction_sha256':sha(path),
                          'source_run':'20261109_full_cuda_001','source_device':'RTX 5060 Laptop GPU','source_precision':'FP32','source_backend':'ONNX Runtime'})
    assert len(baselines)==8 and len(reference_ids)==2803
    save(output/'baselines/index.json',{'models':baselines,'role':'saved coordinates for accuracy comparison; no old model inference on the cloud GPU'})
    images=[];changed=0
    for item in original_manifest['images']:
        filename=Path(item['file_name']).name
        path=source/'images'/filename;original=path.read_bytes()
        if hashlib.sha256(original).hexdigest()!=item['sha256']:raise ValueError('Source image differs from the sealed cohort')
        cleaned=strip_jpeg_metadata(original)
        with Image.open(io.BytesIO(original)) as image:before=np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
        with Image.open(io.BytesIO(cleaned)) as image:after=np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
        if not np.array_equal(before,after):raise ValueError('Metadata removal changed decoded pixels')
        if after.shape[:2]!=(item['height'],item['width']):raise ValueError('Unexpected source image orientation')
        dest=output/'images'/filename;dest.write_bytes(cleaned);changed+=int(cleaned!=original)
        images.append({'image_id':item['image_id'],'file_name':filename,'width':item['width'],'height':item['height'],
                       'source_bytes':len(original),'source_sha256':hashlib.sha256(original).hexdigest()})
    chosen=set(map(int,reference_ids));body_count=0;foot_count=0;target_count=0
    from sapiens2_bench.target69 import reference69
    for ann in clean['annotations']:
        if ann['id'] in chosen:
            body_count+=int((np.asarray(ann['keypoints']).reshape(17,3)[:,2]>0).sum())
            foot_count+=int((np.asarray(ann['foot_kpts']).reshape(6,3)[:,2]>0).sum()) if ann['foot_valid'] else 0
            target_count+=int(reference69(ann,target)[1].sum())
    assert (body_count,foot_count)==(31240,6185)
    manifest={'date':date.today().isoformat(),'image_ids':original_manifest['image_ids'],'annotation_ids':list(map(int,reference_ids)),
              'seed':20261109,'evaluable_persons':2803,'body17_reference_points':body_count,'foot6_reference_points':foot_count,
              'public23_reference_points':body_count+foot_count,'images':images,'retained_annotations':len(clean['annotations']),
              'target69_reference_points':target_count,'target69_GPA_reference_points_in_this_cohort':0,
              'source_cohort_manifest_sha256':sha(source/'sample_manifest.json'),'metadata_cleaned_images':changed,'decoded_pixels_unchanged':True,
              'file_sha256':{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='manifest.json'}}
    save(output/'manifest.json',manifest)
    print(json.dumps({'images':len(images),'persons':len(reference_ids),'public_points':body_count+foot_count,'metadata_cleaned_images':changed,'model_weights_copied':False},ensure_ascii=False))
    return manifest

def package(include_images=True):
    release=ROOT/'release';release.mkdir(exist_ok=True)
    output=release/('sapiens2-cloud-experiment.zip' if include_images else 'sapiens2-cloud-code-only.zip')
    paths=[]
    allowed_roots={'code','schema','docs','data','tests'}
    for path in sorted(ROOT.rglob('*')):
        rel=path.relative_to(ROOT)
        if not path.is_file() or rel.parts[0] in {'.cache','.venv','runs','release','assets','验收记录','文档','工具'} or '__pycache__' in rel.parts:continue
        if len(rel.parts)==1 and path.name not in {'README.md','requirements.txt','settings.json','settings_fp16.json','settings_sdpa_auto.json','setup_env.sh','download_assets.sh','run_all.sh','watch_logs.sh'}:continue
        if len(rel.parts)>1 and rel.parts[0] not in allowed_roots:continue
        if not include_images and rel.parts[:3]==('data','cohort','images'):continue
        if not rel.as_posix().isascii():raise ValueError('Runtime package paths must be ASCII: '+rel.as_posix())
        paths.append((path,rel))
    with zipfile.ZipFile(output.with_suffix('.incoming'),'w') as archive:
        for path,rel in paths:zip_add(archive,'sapiens2-cloud/'+rel.as_posix(),path.read_bytes())
        zip_add(archive,'sapiens2-cloud/delivery_manifest.json',(json.dumps({'date':date.today().isoformat(),'images_included':include_images,
            'files':{rel.as_posix():sha(path) for path,rel in paths}},indent=2)+'\n').encode('utf-8'))
    __import__('os').replace(output.with_suffix('.incoming'),output)
    output.with_name(output.name+'.sha256').write_text(sha(output)+'  '+output.name+'\n',encoding='ascii')
    print('Upload package:',output.name,'bytes:',output.stat().st_size)
    return output

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package-only',action='store_true');args=parser.parse_args()
    if not args.package_only:prepare()
    package(True);package(False)
