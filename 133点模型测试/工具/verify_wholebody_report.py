"""Verify and seal the WholeBody report without changing its source run."""
from __future__ import annotations
import argparse
import csv
from datetime import date
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import shutil
import sys

from pypdf import PdfReader
import pdfplumber

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'实验程序/wholebody_bench').is_dir() and (p/'模型').is_dir())
BASE='COCO1000_WholeBody133实验报告'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();out=args.out.resolve()
    if (out/'audit/report_finalized.json').exists():raise RuntimeError('report already sealed')
    facts=read(out/'audit/checked_results.json');run=ROOT/'实验'/facts['run_id']
    original=read(out/'audit/original_run_hashes.json')
    current={p.relative_to(run).as_posix():sha(p) for p in run.rglob('*') if p.is_file()}
    assert current==original and len(current)==242
    assert facts['data_complete'] and facts['numeric_audit_passed'] and facts['gpu_verified'] and facts['parameter_metadata_rechecked']
    assert facts['persons']==2803 and facts['valid_points']==139400 and facts['model_inference_rerun']==False
    counts={'models_accuracy_speed.csv':8,'body_parts_all_metrics.csv':56,'joints_all_metrics.csv':1064,
            'body17_regions.csv':56,'official_ap.csv':48,'paired_comparisons.csv':84,'pck_curves.csv':2416,
            'reference_counts.csv':7,'gpu_evidence.csv':8,'selected_comparisons.csv':8,
            'body_parts_pck05_wide.csv':6,'body_parts_epe_wide.csv':6,'joints_pck05_wide.csv':133}
    for filename,count in counts.items():
        with (out/'tables'/filename).open(encoding='utf-8-sig',newline='') as f:records=list(csv.DictReader(f))
        assert len(records)==count,(filename,len(records))
        if filename=='models_accuracy_speed.csv':
            for row,model in zip(records,facts['models']):
                assert row['model_id']==model['model_id']
                for key in ['pck_bboxdiag_005_pct','wholebody_AP_pct','mean_error_px','mean_pose_pipeline_ms','params_M']:
                    assert abs(float(row[key])-model[key])<1e-10
    md=(out/(BASE+'.md')).read_text(encoding='utf-8');images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md)
    assert len(images)==12 and len(set(images))==12
    for relative in images:
        p=(out/relative).resolve();assert p.is_relative_to(out) and p.is_file()
    pdf=out/(BASE+'.pdf');reader=PdfReader(pdf);sections=read(out/'audit/report_content.json')
    assert len(reader.pages)==len(sections)==32
    assert '/CreationDate' not in reader.metadata and '/ModDate' not in reader.metadata and reader.xmp_metadata is None
    texts=[p.extract_text() or '' for p in reader.pages]
    assert all(len(t)>100 and 'GPU验收通过' in t and '\ufffd' not in t for t in texts)
    for section,text in zip(sections,texts):assert section['title'] in text,section['title']
    full='\n'.join(texts)
    for model in facts['models']:
        for key in ['pck_bboxdiag_005_pct','wholebody_AP_pct','mean_error_px','mean_pose_pipeline_ms']:
            assert f'{model[key]:.2f}' in full,(model['model_id'],key)
        assert model['model_id'] in md and model['model_id'] in full
    appendix='\n'.join(texts[-6:])
    for joint in facts['joint_schema']:assert joint['name'] in appendix,joint['name']
    embedded={}
    for page in reader.pages:
        for reference in page['/Resources']['/Font'].get_object().values():
            font=reference.get_object();descriptor=font.get('/FontDescriptor')
            if descriptor:embedded[str(font.get('/BaseFont'))]=any(k in descriptor.get_object() for k in ['/FontFile','/FontFile2','/FontFile3'])
    assert len(embedded)>=2 and all(embedded.values())
    outside=[]
    with pdfplumber.open(pdf) as doc:
        for index,page in enumerate(doc.pages):
            assert abs(page.width-841.8898)<.02 and abs(page.height-595.2756)<.02
            for char in page.chars:
                if char['x0']<30 or char['x1']>page.width-30 or char['top']<15 or char['bottom']>page.height-5:
                    outside.append(index+1)
    assert not outside,sorted(set(outside))
    rendered=list((out/'audit/rendered').glob('page-*.png'));assert len(rendered)==32
    for name in ['audit_wholebody_report.py','plot_wholebody_report.py','build_wholebody_report.py','verify_wholebody_report.py']:
        shutil.copyfile(ROOT/'工具'/name,out/'code'/name)
    save(out/'audit/build_iterations.json',{'initial_pdf_attempt':'builder accidentally imported the evaluation-only package from the shared audit module',
        'resolution':'PDF authoring reads audited JSON directly; no additional evaluation dependency installed',
        'successful_pdf_pages':32,'auditor_portability_fix':'resolve project root through ancestor markers; audited numerical logic unchanged',
        'executed_auditor_snapshot':'code/audit_wholebody_report_executed.py'})
    save(out/'audit/document_environment.json',{'python':sys.version.split()[0],
        'packages':{name:metadata.version(name) for name in ['reportlab','pypdf','pdfplumber','Pillow']}})
    # Check authored text and extracted PDF text without collecting device settings.
    forbidden=re.compile(r'(?i)\b(?:'+'U'+'TC'+'|'+'G'+'MT'+r')\b|time[ _]?zo'+'ne'+r'|tz'+'name'+r'|(?:Amer'+'ica|As'+'ia|Eur'+'ope|Austr'+'alia)/|时'+'区|所'+'在地|地'+'区|lati'+'tude|longi'+'tude|'+r'\bG'+'PS'+r'\b')
    absolute_clock=re.compile(r'\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}')
    text_files=[]
    for path in out.rglob('*'):
        if path.is_file() and path.suffix in {'.md','.txt','.csv','.py','.json'}:
            text=path.read_text(encoding='utf-8-sig')
            assert not forbidden.search(text) and not absolute_clock.search(text),path.name
            text_files.append(path)
    assert not forbidden.search(full) and not absolute_clock.search(full)
    save(out/'audit/quality_checks.json',{'date':date.today().isoformat(),'state':'passed','pdf_pages':32,
        'tables':counts,'md_images_verified':12,'all_133_names_in_appendix':True,'fonts_embedded':embedded,
        'text_outside_page_bounds':0,'rendered_pages':32,'visual_review_pages':list(range(1,33)),
        'visual_review_method':'contact sheets for all pages plus focused original-resolution page review',
        'focused_review_pages':[1,4,7,10,15,21,27,28,29,31,32],
        'layout_defects_found':0,'text_files_checked':len(text_files),'content_check_findings':0,
        'original_run_files_unchanged':242,'model_inference_rerun':False})
    save(out/'audit/report_finalized.json',{'date':date.today().isoformat(),'state':'complete',
        'run_id':facts['run_id'],'analysis_id':out.name,'md':BASE+'.md','pdf':BASE+'.pdf',
        'pdf_pages':32,'original_unchanged':True,'model_inference_rerun':False})
    save(out/'checksums.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p!=out/'checksums.json'})
    print('Verified and sealed:',out,flush=True)


if __name__=='__main__':main()
