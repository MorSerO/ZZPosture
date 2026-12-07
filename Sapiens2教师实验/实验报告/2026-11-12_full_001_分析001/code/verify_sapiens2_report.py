"""Final data/signature, saved-heatmap decode, document and layout checks."""
from __future__ import annotations
import csv,hashlib,json,os,re,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
OUT=Path(__file__).resolve().parents[1];EXP=OUT.parents[1]
os.environ['MPLCONFIGDIR']=str(EXP/'.cache/matplotlib')
sys.path.insert(0,str(EXP/'code'))
BASE='Sapiens2-5B_COCO1000实验报告'
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def check_documents():
    import pdfplumber
    from pypdf import PdfReader
    f=read(OUT/'audit/checked_results.json');layout=read(OUT/'audit/pdf_layout.json');pdf=OUT/(BASE+'.pdf')
    reader=PdfReader(pdf);assert len(reader.pages)==layout['planned_sections']
    assert '/CreationDate' not in reader.metadata and '/ModDate' not in reader.metadata and '/Metadata' not in reader.trailer['/Root']
    page_checks=[];fonts={}
    with pdfplumber.open(pdf) as document:
        for i,page in enumerate(document.pages):
            outside=[c for c in page.chars if c['x0']<20 or c['x1']>page.width-20 or c['top']<10 or c['bottom']>page.height-10]
            assert not outside,('text outside page bounds',i+1)
            page_checks.append({'page':i+1,'chars':len(page.chars),'text_outside_bounds':0})
    for page in reader.pages:
        for font in page['/Resources']['/Font'].values():
            font=font.get_object();name=str(font.get('/BaseFont',''))
            if 'YaHei' in name:
                desc=font.get('/FontDescriptor').get_object();embedded='/FontFile2' in desc or '/FontFile' in desc or '/FontFile3' in desc
                fonts[name]=embedded;assert embedded
    assert len(fonts)>=2
    result={'date':'2026-11-12','state':'passed','pages':len(reader.pages),'all_pages_within_bounds':True,
            'embedded_chinese_fonts':fonts,'page_checks':page_checks,'document_date_metadata_removed':True}
    (OUT/'audit/document_validation.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps({'document_checks':'passed','pages':len(reader.pages),'embedded_chinese_fonts':len(fonts)}))
def main():
    if '--documents-only' in sys.argv:check_documents();return
    f=read(OUT/'audit/checked_results.json');raw=EXP/f['raw_directory_relative']/'runs'/f['run_id']
    manifest=read(EXP/'data/cohort/manifest.json');record=read(raw/'run.json');sources=read(raw/'source_hashes.json')
    with np.load(raw/'predictions308.npz',allow_pickle=False) as a:ids=a['annotation_ids'].tolist();first_xy=a['keypoints'][0].copy()
    signature={'protocol':record['protocol'],'config':record['config'],'image_ids':manifest['image_ids'],
       'annotation_ids':ids,'model':record['model_lock'],'manifest':sha(EXP/'data/cohort/manifest.json'),
       'schema':sha(EXP/'schema/public23.json'),'target69':sha(EXP/'schema/target69_alignment.json'),
       'code':{k:v for k,v in sources.items() if k.startswith('code/')}}
    assert hashlib.sha256(json.dumps(signature,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()==record['prediction_signature']
    teacher_ap=[r for r in f['official_ap'] if r['model_id']=='sapiens2-5b']
    with (raw/'official_AP.csv').open(encoding='utf-8-sig',newline='') as stream:saved_ap=list(csv.DictReader(stream))
    for row,stored in zip(teacher_ap,saved_ap):
        assert row['body_part_id']==stored['body_part_id']
        for key,value in row.items():
            if key not in ['model_id','body_part_id']:assert np.isclose(value,float(stored[key]))
    # Decode the saved first heatmap on CPU; the 5B network is never instantiated.
    import torch
    from transformers import Sapiens2ImageProcessor
    processor=Sapiens2ImageProcessor(**read(raw/'code/schema/reference_preprocessor_config.json'))
    first=json.loads((raw/'predictions308.jsonl').open(encoding='utf-8').readline())
    with np.load(raw/'first_sample_heatmaps.npz',allow_pickle=False) as saved:heat=saved['original'].copy()
    item=processor.post_process_pose_estimation(SimpleNamespace(heatmaps=torch.from_numpy(heat)),
         boxes=[[first['bbox_xywh']]],kernel_size=11,threshold=None)[0][0]
    decoded=item['keypoints'].numpy();max_error=float(np.max(np.abs(decoded-first_xy)))
    assert np.array_equal(item['labels'].numpy(),np.arange(308)) and max_error<1e-3,('saved native decode discrepancy',max_error)
    md=(OUT/(BASE+'.md')).read_text(encoding='utf-8');links=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md)
    assert len(links)==11 and all((OUT/x).is_file() for x in links)
    assert len(list((OUT/'tables').glob('*.csv')))==10
    inputs=read(OUT/'audit/received_archive.json')
    assert inputs['archive_sha256']==sha(EXP/'sapiens2-results.tar.gz') and inputs['launch_sha256']==sha(EXP/'launch.log')
    before=read(OUT/'audit/original_files_before.json')
    for name,digest in before.items():assert sha(EXP/f['raw_directory_relative']/name)==digest
    result={'date':'2026-11-12','state':'passed','prediction_signature_reconstructed':True,'teacher_all_AP_columns_match':True,
        'first_saved_heatmap_cpu_decode_max_coordinate_delta_px':max_error,'real_5b_network_executed':False,
        'markdown_image_links':len(links),'csv_tables':10,'original_archive_and_extracted_files_unchanged':True}
    (OUT/'audit/delivery_validation.json').write_bytes((json.dumps(result,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
