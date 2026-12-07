"""Test the shipped viewer and GNU tail with separate Linux processes."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

BASE = Path(__file__).resolve().parents[1]
VIEWER = BASE / 'release/watch_training.py'
RECORD = BASE / '验收记录/live_watcher_2026-11-18_001'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    incoming = path.with_suffix('.incoming')
    incoming.write_text(json.dumps(value) + '\n', encoding='utf-8')
    incoming.replace(path)


class Process:
    def __init__(self, root, *args):
        self.process = subprocess.Popen(args, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding='utf-8')
        self.lines = []
        self.changed = threading.Condition()
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.process.stdout:
            with self.changed:
                self.lines.append(line)
                self.changed.notify_all()

    def output(self):
        with self.changed:
            return ''.join(self.lines)

    def expect(self, marker):
        with self.changed:
            assert self.changed.wait_for(lambda: marker in ''.join(self.lines), timeout=10), ''.join(self.lines)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        self.thread.join(timeout=3)
        self.process.stdin.close()
        self.process.stdout.close()


def make_run(base, name, state):
    path = base / name
    save(path / 'state.json', {'state': state})
    save(path / 'request.json', {'args':{'model':'flash','command':path.name.split('_')[2]}})
    return path


def main():
    assert sys.platform == 'linux'
    parent = BASE / '.cache'
    with tempfile.TemporaryDirectory(dir=parent, prefix='live_watcher_') as name, ExitStack() as stack:
        root = Path(name).resolve()
        assert root.is_relative_to(parent.resolve())
        shutil.copyfile(VIEWER, root / VIEWER.name)
        save(root / 'config.json', {'workspace':'work'})
        work = root / 'work'
        base = work / 'runs/flash'
        launch = (sys.executable, '-B', VIEWER.name, '--model', 'flash', '--stage', 'pretrain',
                  '--interval', '.12', '--heartbeat', '.4')
        view = Process(root, *launch)
        stack.callback(view.close)
        view.expect('等待匹配的训练运行创建')

        saved = make_run(base, '2026-11-18_flash_pretrain_001', 'paused')
        (saved / 'history.jsonl').write_text('{"global_step":1}\n', encoding='utf-8')
        receipt = work / 'artifacts/flash/resume/last.json'
        save(receipt, {'run':saved.name,'global_step':1})
        previous = receipt.read_bytes()
        legacy = Process(root, 'tail', '-n', '5', '-F', '--', str(saved / 'history.jsonl'))
        stack.callback(legacy.close)
        legacy.expect('"global_step":1')
        view.expect('切换到 '+saved.name)

        resumed = make_run(base, '2026-11-18_flash_pretrain_002', 'starting')
        save(work/'latest_flash.json', {'run':resumed.relative_to(work).as_posix(),'log':'process.log','command':'pretrain'})
        view.expect('切换到 '+resumed.name)
        view.expect('等待逐步记录生成')
        (resumed/'process.log').write_text('Constructing only the selected model\n',encoding='utf-8')
        view.expect('[过程] Constructing only the selected model')
        view.expect('等待逐步记录生成。进程启动和错误')

        worker = Process(root, sys.executable, '-c', 'import sys; print("worker ready",flush=True); sys.stdin.readline()',
                         '-m','pose69train','_worker','--run-dir',str(resumed))
        stack.callback(worker.close)
        worker.expect('worker ready')
        save(resumed/'state.json',{'state':'running'})
        save(resumed/'run.json',{'stage':'pretrain'})
        view.expect('已识别运行中的进程')
        duplicate=make_run(base,'2026-11-18_flash_pretrain_003','failed')
        save(duplicate/'failure.json',{'message':'Another process owns this workspace operation'})
        (duplicate/'process.log').write_text('REJECTED-DUPLICATE\n',encoding='utf-8')
        save(work/'latest_flash.json',{'run':duplicate.relative_to(work).as_posix(),'log':'process.log','command':'pretrain'})
        check=make_run(base,'2026-11-18_flash_check_001','complete')
        (check/'process.log').write_text('OTHER-STAGE-CHECK\n',encoding='utf-8')
        save(work/'latest_flash.json',{'run':check.relative_to(work).as_posix(),'log':'process.log','command':'check'})
        history=resumed/'history.jsonl'
        history.write_text('{"global_step":2}\n{"global_',encoding='utf-8')
        view.expect('[逐步] {"global_step":2}')
        assert '[逐步] {"global_\n' not in view.output()
        assert receipt.read_bytes()==previous and '"global_step":2' not in legacy.output()
        with history.open('a',encoding='utf-8') as stream:
            stream.write('step":3}\n')
        view.expect('[逐步] {"global_step":3}')
        view.expect('暂时没有新增日志')
        assert view.output().count('[逐步] {"global_step":2}')==1
        assert 'REJECTED-DUPLICATE' not in view.output() and 'OTHER-STAGE-CHECK' not in view.output()

        view.process.send_signal(signal.SIGINT)
        assert view.process.wait(timeout=10)==0 and worker.process.poll() is None
        second=Process(root,*launch)
        stack.callback(second.close)
        second.expect('切换到 '+resumed.name)
        save(resumed/'failure.json',{'type':'RuntimeError','message':'FIXTURE-TRAINING-ERROR'})
        save(resumed/'state.json',{'state':'failed'})
        second.expect('训练错误 FIXTURE-TRAINING-ERROR')
        assert 'REJECTED-DUPLICATE' not in second.output()
        assert not (work/'locks').exists() and receipt.read_bytes()==previous
        report={'date':'2026-11-18','state':'passed','legacy_tail_stayed_on_old_step':True,
                'follow_before_run_exists':True,'new_process_log_before_history':True,
                'new_step_seen_before_checkpoint_changes':True,'ignored_duplicate_and_check_pointer':True,
                'partial_line_buffered':True,'reported_actual_run_failure':True,'viewer_sigint_left_worker_alive':True,
                'script_sha256':hashlib.sha256(VIEWER.read_bytes()).hexdigest(),'cloud_connected':False}
        (RECORD/'linux_watcher.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
