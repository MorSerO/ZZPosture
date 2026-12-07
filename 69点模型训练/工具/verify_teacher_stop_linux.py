"""Exercise stop filtering on disposable fake workers using only the Linux standard library."""
import json,os,shutil,sqlite3,subprocess,sys,time
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def main():
    for n in range(1,1000):
        folder=BASE/'.cache'/f'teacher_stop_linux_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    root=folder/'project';root.mkdir();(root/'config.json').write_text(json.dumps({'workspace':'work'}))
    stopper=root/'stop_teacher_label.py';shutil.copyfile(BASE/'训练程序/stop_teacher_label.py',stopper)
    worker=folder/'fake_worker.py';worker.write_text('''import fcntl,json,signal,sqlite3,sys,time
from pathlib import Path
request=Path(sys.argv[sys.argv.index('--request')+1]);data=json.loads(request.read_text());work=Path(data['config']['workspace']);(work/'locks').mkdir(parents=True,exist_ok=True)
lock=(work/'locks/gpu.lock').open('a+b');fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
db=sqlite3.connect(work/'labels.sqlite');db.execute('CREATE TABLE labels(id INTEGER)');db.executemany('INSERT INTO labels VALUES (?)',[(n,) for n in range(1500)]);db.commit()
request.with_name('ready').write_text('ready')
try:
    while True:time.sleep(.1)
except KeyboardInterrupt:pass
finally:db.close();lock.close()
''',encoding='utf-8')
    def spawn(project,name,kind):
        work=(project/'work').resolve();request=work/'runs/shared'/name/'request.json';request.parent.mkdir(parents=True)
        request.write_text(json.dumps({'args':{'command':kind,'teacher':'fixture'},'config':{'workspace':str(work)}}))
        process=subprocess.Popen([sys.executable,'-B',str(worker),'pose69train','_worker','--request',str(request)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for n in range(100):
            if request.with_name('ready').exists():break
            time.sleep(.05)
        assert request.with_name('ready').exists();return process
    target=spawn(root,'teacher','label');other=spawn(folder/'other-project','teacher','label');student=spawn(folder/'student-project','student','pretrain')
    try:
        result=subprocess.run([sys.executable,'-B',str(stopper),'--wait-seconds','10','--terminate'],capture_output=True,text=True,timeout=20)
        assert result.returncode==0,result.stdout+result.stderr
        target.wait(timeout=10);assert other.poll() is None and student.poll() is None
        db=sqlite3.connect(root/'work/labels.sqlite')
        try:assert db.execute('SELECT COUNT(*) FROM labels').fetchone()[0]==1500
        finally:db.close()
        value={'date':'2026-11-14','state':'passed','matching_teacher_stopped':True,'other_project_and_student_untouched':True,
            'committed_labels_retained':1500,'workspace_lock_released':True,'real_user_task_stopped_by_test':False}
        out=BASE/'验收记录/teacher_speed_patch_001/stop_helper_linux.json';out.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)
    finally:
        for p in (target,other,student):
            if p.poll() is None:p.terminate();p.wait(timeout=10)
if __name__=='__main__':main()
