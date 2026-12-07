"""Validate and seal this report, leaving the original experiment unchanged."""
from __future__ import annotations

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


EXPERIMENT = Path(__file__).resolve().parents[1]
OUT = EXPERIMENT/'实验报告/20261108_full_gpu_001_分析001'
RUN = EXPERIMENT/'实验/20261108_full_gpu_001'
BASE = 'GPA1000_MeTRAbs34实验报告'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    facts = json.loads((OUT/'audit/checked_results.json').read_text(encoding='utf-8'))
    original = json.loads((OUT/'audit/original_run_hashes.json').read_text(encoding='utf-8'))
    assert original == {p.relative_to(RUN).as_posix(): sha(p) for p in RUN.rglob('*') if p.is_file()}
    assert facts['data_complete'] and facts['numeric_audit_passed'] and not facts['gpu_model_placement_verified']
    md = (OUT/(BASE+'.md')).read_text(encoding='utf-8')
    figures = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', md)
    for relative in figures:
        path = (OUT/relative).resolve()
        assert path.is_relative_to(OUT) and path.is_file(), relative
    table_counts = {}
    for name, count in [('models_accuracy_speed.csv',4),('body_parts_all_metrics.csv',40),
                        ('joints_all_metrics.csv',136),('camera_groups.csv',20),('paired_comparisons.csv',6),
                        ('pck_curves.csv',1208),('body_parts_pck05_wide.csv',10),('joints_pck05_wide.csv',34)]:
        with (OUT/'tables'/name).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count, name
        if name == 'models_accuracy_speed.csv':
            for row, model in zip(rows, facts['models']):
                assert row['model_id'] == model['model_id'] and row['gpu_accepted'] == 'False'
                assert abs(float(row['pck_bboxdiag_005_pct'])-model['pck_bboxdiag_005_pct']) < 1e-10
        table_counts[name] = len(rows)
    reader = PdfReader(OUT/(BASE+'.pdf'))
    assert len(reader.pages) == 21
    assert '/CreationDate' not in reader.metadata and '/ModDate' not in reader.metadata
    assert reader.xmp_metadata is None
    texts = [page.extract_text() or '' for page in reader.pages]
    assert all('GPU逐算子验收未通过' in text and len(text) > 100 and '\ufffd' not in text for text in texts)
    whole = '\n'.join(texts)
    for model in facts['models']:
        for key in ['pck_bboxdiag_005_pct','mean_error_px','root_relative_mpjpe_mm','pipeline_mean_ms']:
            assert f'{model[key]:.2f}' in whole, (model['model'],key)
    fonts = {}
    for page in reader.pages:
        for reference in page['/Resources']['/Font'].get_object().values():
            font = reference.get_object()
            name = str(font.get('/BaseFont'))
            descriptor = font.get('/FontDescriptor')
            if descriptor:
                fonts[name] = any(k in descriptor.get_object() for k in ['/FontFile','/FontFile2','/FontFile3'])
    assert len(fonts) >= 2 and all(fonts.values())
    bounds = []
    with pdfplumber.open(OUT/(BASE+'.pdf')) as doc:
        for index, page in enumerate(doc.pages):
            for char in page.chars:
                if char['x0'] < 30 or char['x1'] > page.width-30 or char['top'] < 15 or char['bottom'] > page.height-5:
                    bounds.append(index+1)
    assert not bounds
    rendered = sorted((OUT/'audit/rendered').glob('page-*.png'))
    assert len(rendered) == 21
    shutil.copyfile(Path(__file__), OUT/'code'/Path(__file__).name)
    # The builder's final overwrite guard is part of the retained code.
    shutil.copyfile(EXPERIMENT/'工具/build_gpa_report.py', OUT/'code/build_gpa_report.py')
    save(OUT/'audit/quality_checks.json', {
        'date': date.today().isoformat(), 'state': 'passed', 'pdf_pages': len(reader.pages),
        'custom_fonts_embedded': fonts, 'text_outside_bounds': 0, 'markdown_images_checked': len(figures),
        'tables': table_counts, 'rendered_pages': len(rendered),
        'visual_review_pages': list(range(1,22)), 'focused_review_pages': [1,14,16,18,20],
        'layout_defects_found': 0, 'original_run_unchanged': True, 'model_inference_rerun': False})
    save(OUT/'audit/document_environment.json', {
        'python': sys.version.split()[0],
        'packages': {name: metadata.version(name) for name in ['reportlab','pypdf','pdfplumber','Pillow']}})
    save(OUT/'audit/report_finalized.json', {
        'date': date.today().isoformat(), 'state': 'complete',
        'scope': 'saved_predictions_report; original GPU model acceptance remains failed',
        'pdf_sha256': sha(OUT/(BASE+'.pdf')), 'markdown_sha256': sha(OUT/(BASE+'.md')),
        'numeric_data': 'verified', 'gpu_model_acceptance': 'not_verified'})
    save(OUT/'checksums.json', {p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*')
                              if p.is_file() and p != OUT/'checksums.json'})
    print('Report checks passed; original experiment unchanged; 21 PDF pages sealed.')


if __name__ == '__main__':
    main()
