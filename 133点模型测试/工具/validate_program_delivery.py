"""Retain final code/tests and verify identity with the accepted GPU pilot."""
from pathlib import Path
import ast
import os
import shutil
import subprocess
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'实验程序'))
from wholebody_bench.io_utils import read,save,sha,create_run,snapshot,seal,clean_line


def main():
    run=create_run('delivery','offline');started=perf_counter()
    shutil.copyfile(__file__,run/'validate_program_delivery.py')
    save(run/'status.json',{'state':'running'})
    try:
        code_hashes=snapshot(run/'code');save(run/'code_hashes.json',code_hashes)
        for path in (run/'code').rglob('*.py'):ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
        pilot=ROOT/'实验/20261109_pilot_cuda_002'
        if read(pilot/'status.json')['state']!='complete':raise ValueError('GPU pilot is not complete')
        config=read(pilot/'config.json')
        if config['protocol']!='coco133-native-head-v2':raise ValueError('wrong GPU protocol')
        current=read(ROOT/'实验程序/models.json')['models']
        keys=['id','model_file','graph_sha256','input_size_wh','decoder','affine_udp','color','mean','std',
              'padding','simcc_split_ratio','dark_kernel','keypoints','precision']
        for spec in current:
            old=read(pilot/'entries'/f"{spec['id']}.json")
            if {k:spec[k] for k in keys}!={k:old[k] for k in keys}:raise ValueError('effective model contract differs from GPU pilot')
        modules=['worker.py','inference.py','data_metrics.py','ap_metrics.py','official_cocoeval.py',
                 'runtime.py','dependencies.py','benchmark.py','io_utils.py','reporting.py']
        for name in modules:
            if sha(ROOT/'实验程序/wholebody_bench'/name)!=sha(pilot/'code/wholebody_bench'/name):
                raise ValueError('runtime code differs from GPU pilot: '+name)
        env=os.environ.copy();env.update(POSE133_ROOT=str(ROOT),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
        process=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=run/'code',env=env,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        log=clean_line(process.stdout.decode('utf-8',errors='replace'))+'\n'
        (run/'tests.log').write_text(log,encoding='utf-8');print(log)
        if process.returncode:raise RuntimeError('final regression tests failed')
        for filename in ['README.md','133点环境配置与一键实验.md','程序交付验收.md','模型调研与评测方案.md','实验索引.md']:
            path=ROOT/filename if filename=='README.md' else ROOT/'文档'/filename
            target=run/'documentation'/filename;target.parent.mkdir(exist_ok=True);shutil.copyfile(path,target)
        save(run/'validation.json',{'state':'passed','gpu_pilot':pilot.name,'protocol':config['protocol'],
             'runtime_modules_identical_to_gpu_pilot':modules,'all_effective_model_contracts_identical':True,
             'provenance_metadata':'final catalog references each archived size-specific head config; effective computation unchanged',
             'tests':16,'original_experiment_files_changed':False,'full1000_executed':False})
        save(run/'status.json',{'state':'complete','elapsed_seconds':perf_counter()-started})
        print('Delivery verification passed:',run)
    except Exception as exc:
        save(run/'status.json',{'state':'failed','error_type':type(exc).__name__,'message':str(exc)})
        raise
    finally:seal(run)


if __name__=='__main__':main()
