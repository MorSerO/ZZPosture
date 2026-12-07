"""Reproduce a stalled validation body and continue from the saved epoch end."""
from contextlib import closing
import http.server
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
from time import sleep

from PIL import Image

BASE=Path(__file__).resolve().parents[1]
TRAIN=BASE/'训练程序'
AUDIT=BASE/'验收记录/epoch_validation_2026-11-18_001'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    slow=threading.Event()
    slow.set()
    buffer=io.BytesIO()
    Image.new('RGB',(64,80),(80,50,120)).save(buffer,format='PNG')
    image=buffer.getvalue()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            blocks=slow.is_set() and self.path=='/slow.png'
            self.send_response(200)
            self.send_header('Content-Length',str(len(image)))
            self.end_headers()
            if not blocks:
                self.wfile.write(image)
                return
            # Keep the socket busy often enough that an idle timeout cannot stop it.
            try:
                for char in image:
                    self.wfile.write(bytes([char])); self.wfile.flush(); sleep(.07)
            except OSError:
                pass

        def log_message(self,*args):
            pass

    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    server_thread=threading.Thread(target=server.serve_forever,daemon=True)
    server_thread.start()
    parent=BASE/'.cache'
    try:
        with tempfile.TemporaryDirectory(dir=parent,prefix='val_boundary_') as folder:
            temp=Path(folder).resolve()
            assert temp.is_relative_to(parent.resolve())
            config=read(TRAIN/'full_training_config.json')
            work=temp/'work'
            config.update(workspace=str(work),workspace_limit_gib=1,minimum_free_gib=0,validation_samples=None,
                          validation_image_timeout_seconds=1.0,test_mode=True,student_input_workers=3)
            config['models']['flash'].update(batch_size=2,grad_accum=1,eval_batch=2)
            config['stages']['pretrain']['epochs']=2
            cfg=temp/'config.json';cfg.write_text(json.dumps(config))
            local=temp/'image.png';local.write_bytes(image)
            endpoint='http://127.0.0.1:'+str(server.server_port)
            rows=[]
            items=[(str(i), 'train', str(local)) for i in range(4)]
            items.extend([('val-slow','val',endpoint+'/slow.png'),('val-good','val',endpoint+'/other.png')])
            for key,role,uri in items:
                rows.append({'sample_id':key,'image_key':key,'group_id':key,'source_family':'synthetic','role':role,
                             'image_uri':uri,'width':64,'height':80,'bbox':[5,5,54,70],'keypoints':[[20,20]]*69,
                             'reference_mask':[True]*69,'reference_type':'fixture'})
            data=temp/'input.jsonl';data.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
            def run(*args,expected=0):
                result=subprocess.run([sys.executable,'-B',str(TRAIN/'train.py'),'--config',str(cfg),*args],cwd=TRAIN,
                                      capture_output=True,text=True,encoding='utf-8',timeout=40)
                assert result.returncode==expected,(result.stdout,result.stderr)
                return result.stdout+result.stderr
            run('index','--manifest',str(data))
            command=('pretrain','--model','flash','--tiny','--device','cpu','--epochs','2')
            failed=run(*command,expected=1)
            assert 'Input image unavailable for val sample val-slow' in failed and 'total_validation_deadline' in failed, failed
            receipt=work/'artifacts/_test/flash/resume/last.json'
            after_failure=read(receipt)
            assert (after_failure['epoch'],after_failure['global_step'],after_failure['offset'],after_failure['phase'])==(0,2,4,'validation_pending')
            assert not (work/'artifacts/_test/flash/stages/pretrain/best.json').exists()
            slow.clear()
            resumed=run(*command,'--resume')
            assert 'Resuming pending validation without replaying training' in resumed
            assert resumed.index('Validation progress')<resumed.index('Training {')
            assert resumed.count('"validation_people": 2')==2,resumed
            final=read(receipt)
            assert (final['epoch'],final['global_step'],final['offset'],final['phase'])==(2,4,0,'training')
            pointer=read(work/'latest_flash.json')
            history=(work/pointer['run']/'history.jsonl').read_text().splitlines()
            assert [json.loads(line)['epoch'] for line in history]==[1,1]
            assert json.loads((work/pointer['run']/'summary.json').read_text())['state']=='complete'
            (AUDIT/'fractional_run_failure.log').write_text(failed.replace(str(temp),'[fixture]'),encoding='utf-8')
            (AUDIT/'fractional_run_resume.log').write_text(resumed.replace(str(temp),'[fixture]'),encoding='utf-8')
            with closing(sqlite3.connect(work/'cache.sqlite')) as db:
                storage=db.execute("SELECT kind,state,COUNT(*) FROM cache GROUP BY kind,state").fetchall()
                assert ('validation_image','ready',2) in storage,storage
            outcome={'date':'2026-11-18','state':'passed','streaming_socket_timeout_reproduced':True,
                     'saved_optimizer_step_before_validation':2,'failed_validation_phase_preserved':True,
                     'first_epoch_replayed_after_resume':False,'full_validation_samples_per_epoch':2,
                     'second_epoch_completed':True,'validation_cache_separate':True,'actual_server_accessed':False}
            (AUDIT/'validation_resume.json').write_text(json.dumps(outcome,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(outcome),flush=True)
    finally:
        server.shutdown();server.server_close();server_thread.join()


if __name__=='__main__':
    main()
