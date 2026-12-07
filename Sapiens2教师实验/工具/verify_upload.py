"""Verify tests and the real extracted cloud package; no 5B model is loaded."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from sapiens2_bench.io_utils import read,save,sha

def main():
    record=ROOT/'验收记录';record.mkdir(exist_ok=True)
    env={**os.environ,'PYTHONUTF8':'1','MPLCONFIGDIR':str(ROOT/'.cache/matplotlib'),'PYTHONPATH':str(ROOT/'code')}
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    text=tests.stdout.decode('utf-8',errors='replace');(record/'tests.log').write_text(text,encoding='utf-8');print(text)
    if tests.returncode:raise RuntimeError('Offline/API tests failed')
    count=int(re.search(r'Ran (\d+) tests',text).group(1))
    spec=importlib.util.spec_from_file_location('upload_builder',ROOT/'工具/build_upload.py');builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    full=builder.package(True);small=builder.package(False)
    temp_root=ROOT/'.cache/upload_qa';temp_root.mkdir(parents=True,exist_ok=True)
    temporary=tempfile.TemporaryDirectory(dir=temp_root,prefix='fresh_')
    try:
        with zipfile.ZipFile(full) as archive:
            if archive.testzip() is not None:raise ValueError('ZIP CRC failed')
            names=archive.namelist();assert all(n.startswith('sapiens2-cloud/') and '..' not in Path(n).parts and n.isascii() for n in names)
            assert not any('/.cache/' in n or '/.venv/' in n or '/assets/' in n or '/runs/' in n for n in names)
            archive.extractall(temporary.name)
        fresh=Path(temporary.name)/'sapiens2-cloud';manifest=read(fresh/'delivery_manifest.json')
        for name,expected in manifest['files'].items():assert sha(fresh/name)==expected,name
        child_env={**env,'PYTHONPATH':str(fresh/'code')};child_env.pop('SAPIENS2_EXPERIMENT_ROOT',None)
        result=subprocess.run([sys.executable,'-B','-m','sapiens2_bench','verify-data'],cwd=fresh,env=child_env,capture_output=True,timeout=60)
        assert result.returncode==0,result.stderr.decode('utf-8',errors='replace')
        cohort_message=result.stdout.decode('utf-8').strip()
        # A fresh upload without weights must fail clearly, not emit a fake complete score.
        result=subprocess.run([sys.executable,'-B','-m','sapiens2_bench','run','--images','1','--warmup','0','--stage','qa_expected_failure'],cwd=fresh,env=child_env,capture_output=True,timeout=120)
        assert result.returncode!=0
        pointer=read(fresh/'runs/latest.json');run=fresh/'runs'/pointer['run']
        assert read(run/'state.json')['state']=='failed'
        assert not (run/'summary.json').exists()
        execution=read(run/'execution.json');assert execution['source_is_archived_snapshot'] is True
        assert execution['worker_sha256']==sha(run/'code/code/sapiens2_bench/worker.py')
        save(record/'fresh_upload_expected_failure.json',{'state':read(run/'state.json'),'execution':execution,'failure':read(run/'failure.json')})
        with zipfile.ZipFile(small) as archive:
            assert archive.testzip() is None
            assert not any('/data/cohort/images/' in n for n in archive.namelist())
            assert 'sapiens2-cloud/data/cohort/manifest.json' in archive.namelist()
        cohort=read(ROOT/'data/cohort/manifest.json');alignment=read(ROOT/'schema/target69_alignment.json')
        result={'date':'2026-11-12','state':'ready_for_cloud_gpu_verification','offline_tests':count,
             'tiny_random_cpu_model_API_test':True,'real_5b_model_run':False,'cuda_5b_4090d_acceptance':False,
             'images':len(cohort['image_ids']),'persons':len(cohort['annotation_ids']),'strict_reference_points':cohort['public23_reference_points'],
             'target69_reference_points':cohort['target69_reference_points'],'target69_points':69,
             'strict_mappings':alignment['strict_points'],'provisional_face_mappings':alignment['candidate_points'],'unsupported_targets':alignment['unsupported_points'],
             'decoded_pixels_preserved':cohort['decoded_pixels_unchanged'],'metadata_cleaned_images':cohort['metadata_cleaned_images'],
             'fresh_archive_data_verification':cohort_message,'fresh_snapshot_execution_checked':True,'missing_weights_correctly_fail':True,
             'full_package':{'name':full.name,'bytes':full.stat().st_size,'sha256':sha(full)},
             'small_package':{'name':small.name,'bytes':small.stat().st_size,'sha256':sha(small)},
             'old_experiment_program_modified':False,'new_dataset_downloaded':False,
             'source_files':{p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'code').rglob('*.py') if '__pycache__' not in p.parts}}
        save(record/'delivery.json',result);print(json.dumps(result,ensure_ascii=False))
    finally:
        assert Path(temporary.name).resolve().is_relative_to(temp_root.resolve());temporary.cleanup()

if __name__=='__main__':main()
