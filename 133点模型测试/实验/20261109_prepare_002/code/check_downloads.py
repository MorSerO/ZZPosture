"""Offline asset intake only. No downloads, package installation or inference."""
from __future__ import annotations

from datetime import date
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def checked_path(relative):
    path = (ROOT/relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('asset path escapes its experiment directory')
    return path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--date',default=date.today().isoformat())
    args=parser.parse_args()
    record_date=args.date
    manifest = read(ROOT/'文档/下载清单.json')
    base = ROOT/'实验'
    for number in range(1,10000):
        target = base/(record_date.replace('-','')+f'_assets_{number:03d}')
        try:
            target.mkdir(parents=True)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError('no unused intake record identifier')
    (target/'code').mkdir()
    (target/'inputs').mkdir()
    shutil.copyfile(Path(__file__),target/'code/check_downloads.py')
    for relative in ['文档/下载清单.json','文档/coco_wholebody133_点位定义.json',
                     '数据/COCO-WholeBody/本地数据引用.json','数据/COCO-WholeBody/候选1000张图片清单.json']:
        source=ROOT/relative
        shutil.copyfile(source,target/'inputs'/source.name)
    result = {'date':record_date,'kind':'offline_asset_intake',
              'model_inference_tested':False,'point_alignment_tested':False,
              'manifest_sha256':sha(ROOT/'文档/下载清单.json'),'models':[], 'issues':[]}
    for model in manifest['models']:
        row = {'model_id':model['id'],'files':[]}
        if model.get('files'):
            for item in model['files']:
                path = checked_path(item['save_relative_to_experiment'])
                entry = {'path':item['save_relative_to_experiment'],'state':'missing'}
                if path.is_file():
                    entry.update(bytes=path.stat().st_size,sha256=sha(path))
                    entry['state'] = 'matched' if entry['bytes']==item['bytes'] and entry['sha256']==item['sha256_expected'] else 'mismatch'
                row['files'].append(entry)
        else:
            path = checked_path(model['save_relative_to_experiment'])
            entry = {'path':model['save_relative_to_experiment'],'state':'missing'}
            if path.is_file():
                entry.update(bytes=path.stat().st_size,sha256=sha(path),
                             digest_scope='local fingerprint; no published upstream SHA256')
                expected = model['remote_metadata'].get('bytes')
                try:
                    with zipfile.ZipFile(path) as archive:
                        members = archive.infolist()
                        if sum(m.file_size for m in members)>2*1024**3:
                            raise ValueError('SDK archive exceeds the planned intake size')
                        if any(PurePosixPath(m.filename).is_absolute() or '..' in PurePosixPath(m.filename).parts for m in members):
                            raise ValueError('unexpected archive member path')
                        if not any(m.filename.lower().endswith('.onnx') for m in members):
                            raise ValueError('SDK archive does not contain an ONNX graph')
                        if archive.testzip() is not None:
                            raise ValueError('ZIP CRC integrity check failed')
                        entry['members']=[{'path':m.filename,'bytes':m.file_size} for m in members]
                    entry['state']='matched_size_and_zip_crc' if expected is None or entry['bytes']==expected else 'mismatch'
                except (ValueError, zipfile.BadZipFile, OSError) as exc:
                    entry.update(state='invalid_archive',error_type=type(exc).__name__)
            row['files'].append(entry)
        bad = [r for r in row['files'] if r['state'] not in {'matched','matched_size_and_zip_crc'}]
        row.update(state='incomplete' if bad else 'files_verified',expected_files=len(row['files']),problem_files=len(bad))
        if bad:result['issues'].append({'model_id':model['id'],'problem_files':len(bad)})
        print(model['id'], row['state'], f"{len(row['files'])-len(bad)}/{len(row['files'])}", flush=True)
        result['models'].append(row)
    refs = read(ROOT/'数据/COCO-WholeBody/本地数据引用.json')
    images = (PROJECT/refs['images_relative_to_project_root']).resolve()
    result['shared_images']={'path':refs['images_relative_to_project_root'],
                             'jpg_count':len(list(images.glob('*.jpg'))) if images.is_dir() else 0}
    if result['shared_images']['jpg_count'] != refs['observed_image_count']:
        result['issues'].append({'asset':'shared_coco_images','state':'count_changed_or_missing'})
    annotation = checked_path(manifest['annotations']['save_relative_to_experiment'])
    result['annotation']={'path':manifest['annotations']['save_relative_to_experiment'],'state':'missing'}
    if annotation.is_file():
        try:
            data=read(annotation)
            records=data['annotations'];images=data['images']
            fields=['keypoints','foot_kpts','face_kpts','lefthand_kpts','righthand_kpts']
            if not images or not records or not any(all(k in a for k in fields) for a in records):
                raise ValueError('expected WholeBody JSON fields are missing')
            result['annotation'].update(state='parsed_wholebody_fields',bytes=annotation.stat().st_size,
                    sha256=sha(annotation),images=len(images),annotations=len(records),full_schema_evaluation_pending=True)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            result['annotation'].update(state='invalid_json_or_schema',error_type=type(exc).__name__)
    if result['annotation']['state'] != 'parsed_wholebody_fields':
        result['issues'].append({'asset':'wholebody_validation_annotation','state':result['annotation']['state']})
    result['state']='incomplete' if result['issues'] else 'assets_present_and_integrity_checked'
    (target/'asset_intake.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (target/'status.json').write_text(json.dumps({'state':result['state'],'kind':'offline_asset_intake',
                                   'model_inference_tested':False},indent=2)+'\n',encoding='utf-8')
    checksums={p.relative_to(target).as_posix():sha(p) for p in target.rglob('*') if p.is_file()}
    (target/'checksums.json').write_text(json.dumps(checksums,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Annotation:',result['annotation']['state'],flush=True)
    print('Saved intake record:',target,flush=True)
    return 1 if result['issues'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
