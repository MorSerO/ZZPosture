"""Read public file metadata only; never download weights or annotations."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import build_opener, ProxyHandler, Request


ROOT = Path(__file__).resolve().parents[1]
OPENER = build_opener(ProxyHandler({}))
REPO = 'JunkyByte/easy_ViTPose'
ZIP_MODELS = [
    ('dwpose-m-256', 'DWPose-M', [256,192], 'DWPose',
     'rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.zip', 'rtmposev1'),
    ('dwpose-l-384', 'DWPose-L', [384,288], 'DWPose',
     'rtmpose-l_simcc-ucoco_dw-ucoco_270e-384x288-2438fd99_20230728.zip', 'rtmposev1'),
    ('rtmw-l-256', 'RTMW-L', [256,192], 'RTMW',
     'rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip', 'rtmw'),
    ('rtmw-l-384', 'RTMW-L', [384,288], 'RTMW',
     'rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip', 'rtmw'),
]


def read_json(url):
    with OPENER.open(Request(url, headers={'User-Agent':'pose-asset-metadata-check'}), timeout=35) as response:
        payload = response.read(4*1024**2+1)
        if len(payload) > 4*1024**2:
            raise ValueError('metadata response exceeds the bounded limit')
        link = response.headers.get('Link', '')
    return json.loads(payload), link


def head(url):
    try:
        with OPENER.open(Request(url, method='HEAD', headers={'User-Agent':'pose-asset-metadata-check'}), timeout=30) as response:
            raw_size = response.headers.get('Content-Length')
            return {'state':'head_reachable','status':response.status,
                    'bytes':int(raw_size) if raw_size and raw_size.isdigit() else None,
                    'content_type':response.headers.get('Content-Type'),
                    'etag_is_not_sha256':response.headers.get('ETag')}
    except Exception as exc:
        return {'state':'head_not_verified','error_type':type(exc).__name__}


def main():
    info, _ = read_json('https://huggingface.co/api/models/'+REPO)
    revision = info['sha']
    url = f'https://huggingface.co/api/models/{REPO}/tree/{revision}/onnx/wholebody?recursive=true&expand=false&limit=1000'
    entries = []
    while url:
        page, link = read_json(url)
        entries.extend(page)
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
    files = []
    for item in entries:
        path = item['path']
        if item['type'] != 'file' or not path.startswith('onnx/wholebody/'):
            continue
        lfs = item.get('lfs') or {}
        checksum = lfs.get('oid')
        if checksum and checksum.startswith('sha256:'):
            checksum = checksum[7:]
        if checksum and not re.fullmatch('[0-9a-f]{64}', checksum):
            raise ValueError('unexpected published digest format')
        files.append({'repo_path':path,'bytes':item['size'],
                      'sha256_expected':checksum,'digest_source':'published HF LFS metadata' if checksum else None,
                      'download_url':f'https://huggingface.co/{REPO}/resolve/{revision}/'+quote(path, safe='/'),
                      'save_relative_to_experiment':'下载原件/ViTPose++/'+path,
                      'downloaded':False})
    models = []
    for model_id, name, hw, family, basename, project in ZIP_MODELS:
        url = f'https://download.openmmlab.com/mmpose/v1/projects/{project}/onnx_sdk/{basename}'
        headers = head(url)
        models.append({'id':model_id,'label':name,'family':family,'input_height_width':hw,
                       'num_keypoints_expected':133,'output_dimension':2,'format':'ONNX SDK ZIP',
                       'download_url':url,'save_relative_to_experiment':f'下载原件/{family}/{basename}',
                       'remote_metadata':headers,'sha256_expected':None,'downloaded':False,
                       'local_model_inspected':False,'gpu_inference_verified':False})
        print(model_id, headers['state'], headers.get('bytes'), flush=True)
    for grade in ['s','b','l','h']:
        main_path = f'onnx/wholebody/vitpose-{grade}-wholebody.onnx'
        bundle = [f for f in files if f['repo_path']==main_path or
                  (grade=='h' and f['repo_path'].startswith('onnx/wholebody/vitpose-h-wholebody_onnx/'))]
        assert any(f['repo_path']==main_path for f in bundle)
        models.append({'id':f'vitpose-plus-{grade}-133','label':f'ViTPose++-{grade.upper()}',
                       'family':'ViTPose++','input_height_width':[256,192],
                       'num_keypoints_expected':133,'output_dimension':2,
                       'format':'ONNX with external data' if grade=='h' else 'ONNX',
                       'hf_repo':REPO,'hf_revision':revision,'files':bundle,
                       'total_bytes':sum(f['bytes'] for f in bundle),
                       'downloaded':False,'local_model_inspected':False,'gpu_inference_verified':False})
    record = {'date':date.today().isoformat(),'status':'recommended_assets_pending_user_download',
              'scope':'metadata only; no weight or annotation binary downloaded',
              'models':models,'huggingface_files':files,
              'hf_repo':REPO,'hf_revision':revision,
              'annotations':{'name':'coco_wholebody_val_v1.0.json',
                 'author_download_page':'https://github.com/jin-s13/COCO-WholeBody#download',
                 'google_drive':'https://drive.google.com/file/d/1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb/view',
                 'alternative':'https://pan.baidu.com/s/19daDw9JeMlOnfNGZ2pB5Gw?pwd=pu6j',
                 'alternative_code':'pu6j','author_link_verified':True,
                 'file_download_verified':False,'bytes':None,'sha256_expected':None,
                 'save_relative_to_experiment':'数据/COCO-WholeBody/annotations/coco_wholebody_val_v1.0.json',
                 'downloaded':False}}
    path = ROOT/'文档/下载清单.json'
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    hf_bytes = sum(f['bytes'] for f in files)
    zip_bytes = sum(m['remote_metadata']['bytes'] or 0 for m in models if 'remote_metadata' in m)
    print('HF revision', revision, 'files', len(files), 'bytes', hf_bytes, flush=True)
    print('H package files', len(models[-1]['files']), 'bytes', models[-1]['total_bytes'], flush=True)
    print('Known model download bytes', hf_bytes+zip_bytes, flush=True)
    print('Saved metadata manifest', path, flush=True)


if __name__ == '__main__':
    main()
