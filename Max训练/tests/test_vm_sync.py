"""Offline checks for the Colab supervisor's Drive sync (colab/vm.py). Standard library only.

python -m unittest tests.test_vm_sync -v   (run from the Max训练 folder)
"""
import json, sys, tempfile, textwrap, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'colab'))
import vm  # noqa: E402

FAKE_TRAINER = textwrap.dedent('''
    import json, os, time
    from pathlib import Path
    ws = Path('work'); ck = ws / 'checkpoints'; ck.mkdir(parents=True, exist_ok=True)
    run = ws / 'runs' / 'new'; run.mkdir(parents=True, exist_ok=True)
    tmp = ws / 'latest_run.json.tmp'; tmp.write_text(json.dumps({'run': 'runs/new'})); os.replace(tmp, ws / 'latest_run.json')
    for step in (10, 20):
        tmp = ck / 'last.pt.tmp'; tmp.write_bytes(os.urandom(4096) + str(step).encode()); os.replace(tmp, ck / 'last.pt')
        with open(run / 'train.log', 'a') as f:
            f.write(json.dumps({'event': 'Checkpoint saved', 'reason': 'periodic', 'epoch': 0,
                                'position': step * 64, 'step': step}) + '\\n')
        time.sleep(1.5)
''')


class Paths:
    """Point vm's module-level paths at a temporary folder and restore them afterwards."""
    names = ('ROOT', 'WORK', 'STATE', 'STATUS', 'CONSOLE', 'SESSION_LOG', 'STOP', 'SETUP_MARK', 'POLL_SECONDS',
             'FALLBACK_SYNC_MINUTES', 'sync_state')

    def __init__(self, base):
        self.saved = {n: getattr(vm, n) for n in self.names}
        root = Path(base) / 'max'
        vm.ROOT = root; vm.WORK = root / 'work'; vm.STATE = Path(base) / 'drive' / 'state'
        vm.STATUS = Path(base) / 'status.txt'; vm.CONSOLE = Path(base) / 'console.log'
        vm.SESSION_LOG = Path(base) / 'session.log'; vm.STOP = Path(base) / 'stop.request'
        vm.SETUP_MARK = Path(base) / 'setup_ok.json'
        vm.WORK.mkdir(parents=True)

    def restore(self):
        for n, v in self.saved.items():
            setattr(vm, n, v)


def write_run(work, name, lines):
    run = work / 'runs' / name; run.mkdir(parents=True, exist_ok=True)
    vm.write_json(work / 'latest_run.json', {'run': f'runs/{name}'})
    with open(run / 'train.log', 'a', encoding='utf-8') as f:
        f.writelines(lines)
    return run / 'train.log'


SAVED = json.dumps({'event': 'Checkpoint saved', 'step': 1}) + '\n'
OTHER = json.dumps({'event': 'Training', 'step': 1}) + '\n'


class SaveWatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.paths = Paths(self.tmp.name)

    def tearDown(self):
        self.paths.restore(); self.tmp.cleanup()

    def test_no_run_yet(self):
        self.assertEqual(vm.SaveWatch().new_saves(), 0)

    def test_lines_before_start_are_ignored(self):
        log = write_run(vm.WORK, 'old', [SAVED, OTHER, SAVED])
        watch = vm.SaveWatch()
        self.assertEqual(watch.new_saves(), 0)
        with open(log, 'a') as f:
            f.write(OTHER + SAVED)
        self.assertEqual(watch.new_saves(), 1)
        self.assertEqual(watch.new_saves(), 0)

    def test_half_written_line_counts_once_when_complete(self):
        log = write_run(vm.WORK, 'r', [])
        watch = vm.SaveWatch()
        with open(log, 'a') as f:
            f.write(SAVED[:12])
        self.assertEqual(watch.new_saves(), 0)
        with open(log, 'a') as f:
            f.write(SAVED[12:])
        self.assertEqual(watch.new_saves(), 1)

    def test_new_run_folder_is_read_from_the_start(self):
        write_run(vm.WORK, 'old', [SAVED])
        watch = vm.SaveWatch(); self.assertEqual(watch.new_saves(), 0)
        write_run(vm.WORK, 'new', [OTHER, SAVED, SAVED])
        self.assertEqual(watch.new_saves(), 2)


class SuperviseTest(unittest.TestCase):
    def test_each_save_reaches_drive_before_the_next(self):
        with tempfile.TemporaryDirectory() as base:
            paths = Paths(base)
            try:
                (vm.ROOT / 'pose69').mkdir()
                (vm.ROOT / 'pose69' / '__main__.py').write_text(FAKE_TRAINER, encoding='utf-8')
                write_run(vm.WORK, 'old', [SAVED])            # a previous session's log, must not trigger a sync
                vm.SETUP_MARK.write_text('{}')
                vm.POLL_SECONDS = 0.1; vm.FALLBACK_SYNC_MINUTES = 60
                calls = []
                real_sync = paths.saved['sync_state']

                def recording_sync(reason='periodic'):
                    real_sync(reason)
                    receipt = vm.STATE / 'checkpoints' / 'last.json'
                    calls.append((reason, vm.read_json(receipt) if receipt.is_file() else None))
                vm.sync_state = recording_sync

                self.assertEqual(vm.supervise(['resume'], 'test'), 0)
            finally:
                paths.restore()

            after_save = [r for reason, r in calls if reason == 'after save']
            self.assertEqual([r['step'] for r in after_save], [10, 20])     # one sync per save, receipt matches it
            self.assertEqual(calls[-1][0], 'final')
            drive = Path(base) / 'drive' / 'state' / 'checkpoints'
            work = Path(base) / 'max' / 'work' / 'checkpoints'
            self.assertEqual((drive / 'last.pt').read_bytes(), (work / 'last.pt').read_bytes())
            self.assertEqual(vm.read_json(drive / 'last.json')['sha256'], vm.sha256(work / 'last.pt'))
            self.assertFalse((work / 'last.pt.sync').exists())


if __name__ == '__main__':
    unittest.main()
