"""Reproduce the original default-32MiB failure using a real 4096x3072 JPEG."""
import hashlib,importlib.util,io,json,sys,tempfile,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';sys.path.insert(0,str(TRAIN/'code'))
from pose69train.common import read
from pose69train.storage import Budget,ImageStore
from pose69train.teacher_io import TeacherBudget,TeacherImageStore

def main():
    audit=BASE/'验收记录/large_image_patch_001';fixtures=audit/'fixtures';fixtures.mkdir(exist_ok=True)
    image_path=fixtures/'noise_4096x3072.jpg'
    if not image_path.exists():
        image=Image.fromarray(np.random.default_rng(20261114).integers(0,256,(3072,4096,3),dtype=np.uint8));image.save(image_path,format='JPEG',quality=85);image.close()
    raw=image_path.read_bytes();source_sha=hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as source:reference=source.convert('RGB')
    expected=hashlib.sha256(reference.tobytes()).hexdigest();limit=32*1024**2;assert len(raw)<limit
    png=io.BytesIO();reference.save(png,format='PNG');png_bytes=len(png.getvalue());png.close();assert png_bytes>limit
    old_file=BASE/'方案归档/large_image_before_001/code/pose69train/teacher_io.py'
    spec=importlib.util.spec_from_file_location('pose69train.large_image_original',old_file);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    results=[];cache=BASE/'.cache';cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='actual_large_image_',dir=cache) as temporary:
        folder=Path(temporary);assert folder.resolve().is_relative_to(cache.resolve())
        for name,module in [('original_teacher',old),('fixed_teacher',None),('fixed_student',None)]:
            work=folder/name;work.mkdir();config=read(TRAIN/'config.json');config.update(workspace=str(work),workspace_limit_gib=1,minimum_free_gib=0,image_cache_gib=.1,teacher_ram_cache_mib=0)
            budget=(old.TeacherBudget if module else TeacherBudget if name=='fixed_teacher' else Budget)(config)
            store=(old.TeacherImageStore if module else TeacherImageStore if name=='fixed_teacher' else ImageStore)(budget);start=time.perf_counter()
            try:
                with patch.object(store.http,'fetch',return_value=raw) if hasattr(store,'http') else patch('pose69train.storage.urllib.request.urlopen',side_effect=lambda *a,**kw:io.BytesIO(raw)):
                    try:image=store.get('https://example.invalid/large-case.jpg',source_sha)
                    except ValueError as error:
                        assert name=='original_teacher' and str(error)=='Prepared image exceeds cache item limit';results.append({'path':name,'state':'reproduced_original_error','message':str(error)});continue
                assert name!='original_teacher';actual=hashlib.sha256(image.tobytes()).hexdigest();assert actual==expected and image.size==(4096,3072)
                assert not list(budget.cache.rglob('*.png')) and not list(budget.cache.rglob('*.partial'))
                record={'path':name,'state':'passed','rgb_sha256':actual,'width':image.width,'height':image.height,
                        'image_file_bytes_written':0,'elapsed_seconds':time.perf_counter()-start}
                if hasattr(store,'snapshot'):record['oversized_cache_bypasses']=store.snapshot().get('oversized_cache_bypasses')
                results.append(record);image.close()
            finally:
                if hasattr(store,'close'):store.close()
                if hasattr(budget,'close'):budget.close()
    reference.close()
    result={'date':'2026-11-14','state':'passed','source_bytes':len(raw),'source_sha256':source_sha,'standard_png_bytes':png_bytes,
            'cache_item_limit_bytes':limit,'reference_rgb_sha256':expected,'cases':results,'external_network_used':False,'model_loaded':False,'cloud_case_verified':False}
    (audit/'real_32mib_case.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
