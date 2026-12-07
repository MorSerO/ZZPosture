"""Compare complete input paths on a synthetic metadata-heavy tree, not a cloud GPU."""
import functools,hashlib,http.server,importlib.util,io,json,os,shutil,socket,sys,threading,time
from pathlib import Path
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';sys.path.insert(0,str(TRAIN/'code'))
from pose69train.teacher_io import TeacherBudget,TeacherImageStore,prepared_events
spec=importlib.util.spec_from_file_location('pose69train.legacy_storage_probe',BASE/'方案归档/teacher_io_before_001/code/pose69train/storage.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

def main():
    for n in range(1,1000):
        folder=BASE/'.cache'/f'teacher_input_benchmark_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    images=folder/'images';images.mkdir();rng=np.random.default_rng(17)
    for n in range(24):
        arr=rng.integers(0,256,(384,512,3),dtype=np.uint8);Image.fromarray(arr).save(images/(str(n)+'.jpg'),quality=90)
    for name in ('old','new'):
        data=folder/name/'work/datasets/fixed';data.mkdir(parents=True)
        for n in range(30000):(data/(str(n)+'.meta')).touch()
    connections={'old':0,'new':0};phase=['old']
    class Server(http.server.ThreadingHTTPServer):
        daemon_threads=True
        def get_request(self):
            result=super().get_request();result[0].setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);connections[phase[0]]+=1;return result
    class Handler(http.server.SimpleHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def do_GET(self):time.sleep(.04);super().do_GET()
        def log_message(self,*args):pass
    server=Server(('127.0.0.1',0),functools.partial(Handler,directory=str(images)));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base='http://127.0.0.1:'+str(server.server_port);rows=[{'sample_id':str(i),'image_uri':base+'/'+str(i//2)+'.jpg'} for i in range(48)]
    config=json.loads((TRAIN/'config.json').read_text());config.update(workspace_limit_gib=1,minimum_free_gib=0,image_cache_gib=.1,max_image_mebibytes=4)
    class OldBudget(old.Budget):
        def __init__(self,*args):super().__init__(*args);self.scans=0
        def noncache_bytes(self):self.scans+=1;return super().noncache_bytes()
    results={};digests={}
    try:
        config['workspace']=str(folder/'old/work');budget=OldBudget(config);store=old.ImageStore(budget);h=hashlib.sha256();start=time.perf_counter()
        for row in rows:
            im=store.get(row['image_uri']);h.update(im.tobytes());time.sleep(.004)
        results['old']={'seconds':time.perf_counter()-start,'worktree_scans':budget.scans,'http_connections':connections['old']};digests['old']=h.hexdigest()
        phase[0]='new';config['workspace']=str(folder/'new/work');budget=TeacherBudget(config);store=TeacherImageStore(budget);h=hashlib.sha256();start=time.perf_counter();budget.prime()
        try:
            for row,status,im,wait in prepared_events(((r,'image') for r in rows),store,4,8):h.update(im.tobytes());time.sleep(.004)
            results['new']={'seconds':time.perf_counter()-start,'worktree_scans':budget.metrics['space_scans'],'http_connections':connections['new'],**store.snapshot()};digests['new']=h.hexdigest()
        finally:store.close();budget.close()
    finally:server.shutdown();server.server_close();thread.join()
    assert digests['old']==digests['new'];value={'date':'2026-11-14','state':'passed','scope':'local synthetic data path; no real GPU timing',
       'person_records':len(rows),'unique_images':24,'metadata_files_per_worktree':30000,'synthetic_server_wait_seconds':.04,'synthetic_predict_wait_seconds':.004,
       'input_rgb_and_order_sha256':digests['new'],'old_and_new_pixels_identical':True,'results':results,'local_speed_ratio':results['old']['seconds']/results['new']['seconds'],
       'cloud_speedup_measured':False,'models_downloaded_or_loaded':False}
    target=BASE/'验收记录/teacher_speed_patch_001/input_benchmark.json'
    if target.exists():
        for n in range(1,1000):
            previous=target.with_name('input_benchmark_previous_'+str(n).zfill(3)+'.json')
            if not previous.exists():shutil.copyfile(target,previous);break
    target.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(json.dumps(value),flush=True)
if __name__=='__main__':main()
