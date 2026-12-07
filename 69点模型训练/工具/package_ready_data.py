"""Build a path-portable data-only ZIP; never include weights or Python environments."""
import collections,hashlib,json,os,struct,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';WORK=TRAIN/'work';RELEASE=BASE/'release'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for raw in iter(lambda:f.read(8*1024**2),b''):h.update(raw)
    return h.hexdigest()
def save(path,value):path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode())
def main():
    receipt=json.loads((WORK/'datasets/gpa_train/source_receipt.json').read_text());assert receipt['state']=='complete' and receipt['images']==30000
    temp=BASE/'.cache/ready_data';temp.mkdir(parents=True,exist_ok=True);manifest=temp/'gpa_train.jsonl'
    reserved=set(json.loads((TRAIN/'schemas/reserved_eval_ids.json').read_text())['gpa_image_ids']);seen=set();files=[];gpa_bytes=0
    with (WORK/'manifests/gpa_train.jsonl').open(encoding='utf-8') as source,manifest.open('w',encoding='utf-8',newline='\n') as output:
        for line in source:
            row=json.loads(line);path=Path(row['image_uri']);assert path.resolve().is_relative_to((WORK/'datasets/gpa_train').resolve())
            assert row['role']=='train' and row['source_family']=='gpa' and row['image_id'] not in reserved and row['image_id'] not in seen
            assert sum(row['reference_mask'])==8 and all(row['reference_mask'][61:]);seen.add(row['image_id'])
            actual=sha(path);assert actual==row['image_sha256']
            with path.open('rb') as f:header=f.read(24)
            assert header.startswith(b'\x89PNG\r\n\x1a\n') and struct.unpack('>II',header[16:24])==(row['width'],row['height'])
            assert (row['width'],row['height'])==(256,256)
            relative='work/datasets/gpa_train/'+path.name;files.append((path,relative,actual));gpa_bytes+=path.stat().st_size
            row['image_uri']='../datasets/gpa_train/'+path.name
            output.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    assert len(seen)==30000
    source_receipt=temp/'gpa_source_receipt.json';save(source_receipt,receipt)
    files.extend([(manifest,'work/manifests/gpa_train.jsonl',sha(manifest)),(source_receipt,'work/datasets/gpa_train/source_receipt.json',sha(source_receipt))])
    for name in ['coco_wholebody_train_v1.0.json','oid_train_boxes.csv','oid_class_descriptions.csv']:
        p=WORK/'input'/name;files.append((p,'work/input/'+name,sha(p)))
    p=WORK/'manifests/openimages_person.jsonl';files.append((p,'work/manifests/openimages_person.jsonl',sha(p)))
    rows=[{'path':rel,'bytes':p.stat().st_size,'sha256':h} for p,rel,h in files]
    meta={'date':'2026-11-13','format':'pose69-ready-data-v1','files':rows,'images_for_coco_or_openimages_included':False,
          'gpa_train_images':30000,'gpa_image_bytes':gpa_bytes,'model_weights_included':False,
          'gpa_sampling':'archive-order convenience subset of official training records; all assigned to train',
          'gpa_quality_calibration_or_test_independence_verified':False,'portable_manifest_uses_relative_gpa_paths':True}
    RELEASE.mkdir(exist_ok=True);dest=RELEASE/'pose69-ready-data.zip';partial=dest.with_suffix('.zip.writing')
    with zipfile.ZipFile(partial,'w',allowZip64=True) as z:
        for n,(path,relative,_) in enumerate(files,1):
            entry=zipfile.ZipInfo(relative,(1980,1,1,0,0,0));entry.external_attr=0o100644<<16
            entry.compress_type=zipfile.ZIP_STORED if path.suffix=='.png' else zipfile.ZIP_DEFLATED;entry._compresslevel=3
            with path.open('rb') as src,z.open(entry,'w',force_zip64=True) as dst:
                for raw in iter(lambda:src.read(8*1024**2),b''):dst.write(raw)
            if n%5000==0:print('Packaged data files:',n,'/',len(files),flush=True)
        info=zipfile.ZipInfo('ready_data_manifest.json',(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
        z.writestr(info,(json.dumps(meta,ensure_ascii=False,indent=2)+'\n').encode())
    with zipfile.ZipFile(partial) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)+1
    os.replace(partial,dest);checksum=sha(dest);dest.with_suffix('.zip.sha256').write_text(checksum+'  '+dest.name+'\n',encoding='ascii')
    save(RELEASE/'pose69-ready-data.manifest.json',meta)
    result={'date':'2026-11-13','state':'passed','file_count':len(files),'gpa_images':len(seen),'gpa_image_bytes':gpa_bytes,
       'zip_bytes':dest.stat().st_size,'zip_sha256':checksum,'zip_crc':'passed','weights_downloaded_locally':False,
       'old_gpa_test_images_used':False,'student_training_started':False,'portable_paths_verified':True}
    save(BASE/'验收记录/ready_data_2026-11-13/data_package.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
