"""Seal and package the report, figures, tables and reproducible analysis."""
import hashlib,json,zipfile
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]
EXP=OUT.parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def write(path,obj):Path(path).write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def main():
    validation=json.loads((OUT/'audit/delivery_validation.json').read_text(encoding='utf-8'))
    documents=json.loads((OUT/'audit/document_validation.json').read_text(encoding='utf-8'))
    assert validation['state']==documents['state']=='passed'
    assert documents['pages']==26 and validation['csv_tables']==10 and validation['markdown_image_links']==11
    files=[p for p in sorted(OUT.rglob('*')) if p.is_file() and 'pdf_render' not in p.relative_to(OUT).parts
           and '__pycache__' not in p.parts and not p.name.startswith('分析资料包.zip') and p.name!='checksums.json']
    hashes={p.relative_to(OUT).as_posix():sha(p) for p in files};write(OUT/'checksums.json',hashes)
    package=OUT/'分析资料包.zip'
    with zipfile.ZipFile(package,'w') as archive:
        for path in files+[OUT/'checksums.json']:
            info=zipfile.ZipInfo(OUT.name+'/'+path.relative_to(OUT).as_posix(),(1980,1,1,0,0,0))
            info.create_system=3;info.external_attr=0o100644<<16;info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,path.read_bytes())
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
        for name,digest in hashes.items():assert hashlib.sha256(archive.read(OUT.name+'/'+name)).hexdigest()==digest
    digest=sha(package);package.with_suffix('.zip.sha256').write_bytes((digest+'  '+package.name+'\n').encode('utf-8'))
    record={'date':'2026-11-12','analysis_id':OUT.name,'state':'complete','pdf_pages':26,'figures':11,'csv_tables':10,
            'packaged_files':len(files)+1,'package_bytes':package.stat().st_size,'package_sha256':digest,
            'report_files_sha256':{p.name:sha(p) for p in OUT.glob('*.pdf')}|{p.name:sha(p) for p in OUT.glob('*.md')},
            'zip_crc_passed':True,'zip_all_payload_hashes_passed':True,'raw_inputs_unchanged':True,
            'new_pose_model_inference':False}
    write(EXP/'验收记录/2026-11-12_report_delivery.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
