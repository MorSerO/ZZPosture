"""Check the downloaded JSON with the real adapter and make a compact upload ZIP."""
import hashlib,json,os,shutil,sys,zipfile
from pathlib import Path

BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for raw in iter(lambda:stream.read(8*1024**2),b''):h.update(raw)
    return h.hexdigest()
def main():
    receipt_path=BASE/'验收记录/wholebody_train_download_2026-11-13.json'
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'));assert receipt['state']=='complete'
    source=BASE/receipt['output_path'];assert source.stat().st_size==receipt['output_bytes'] and sha(source)==receipt['output_sha256']
    sys.path.insert(0,str(TRAIN/'code'));from pose69train.data import prepare_coco
    probe=BASE/'.cache/wholebody_train_probe_001/probe.jsonl';probe.parent.mkdir(parents=True,exist_ok=True)
    count=prepare_coco(source,'https://s3.amazonaws.com/images.cocodataset.org/train2017',probe,max_samples=1000)
    assert count==1000
    total_points=0
    with probe.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);assert len(row['keypoints'])==69 and len(row['reference_mask'])==69
            assert not any(row['reference_mask'][61:]);total_points+=sum(row['reference_mask'])
    print(json.dumps({'actual_training_adapter':'passed','probe_people':count,'reference_points':total_points,'training_started':False}),flush=True)
    zip_path=source.with_suffix('.json.zip');tmp=zip_path.with_suffix('.zip.writing')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        entry=zipfile.ZipInfo(source.name,(1980,1,1,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16
        with source.open('rb') as src,archive.open(entry,'w',force_zip64=True) as dst:shutil.copyfileobj(src,dst,8*1024**2)
    with zipfile.ZipFile(tmp) as archive:assert archive.testzip() is None and archive.namelist()==[source.name]
    os.replace(tmp,zip_path)
    source.with_suffix('.json.sha256').write_text(receipt['output_sha256']+'  '+source.name+'\n',encoding='ascii')
    zip_hash=sha(zip_path);zip_path.with_suffix('.zip.sha256').write_text(zip_hash+'  '+zip_path.name+'\n',encoding='ascii')
    receipt.update(actual_training_adapter_probe={'state':'passed','people':count,'reference_points':total_points,'production_index_built':False},
        upload_zip={'path':str(zip_path.relative_to(BASE)),'bytes':zip_path.stat().st_size,'sha256':zip_hash,'crc_check':'passed'})
    receipt_path.write_bytes((json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
    print(json.dumps({'json_bytes':source.stat().st_size,'zip_bytes':zip_path.stat().st_size,'json_sha256':receipt['output_sha256'],
          'zip_sha256':zip_hash,'state':'verified'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
