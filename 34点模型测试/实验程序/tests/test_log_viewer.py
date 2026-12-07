"""Exercise the actual Windows entry and appended-log behavior."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest


EXPERIMENT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.name == 'nt', 'Windows launcher regression')
class LogViewerTests(unittest.TestCase):
    def fixture(self, base):
        root = base/'日志测试 含空格'
        folder = root/'启动记录/20000101_smoke_wsl_001'
        folder.mkdir(parents=True)
        for name in ['查看实时日志.cmd', '查看实时日志.ps1']:
            shutil.copyfile(EXPERIMENT/name, root/name)
        (folder/'startup.json').write_text(json.dumps({'state': 'running', 'backend': 'wsl'}), encoding='utf-8')
        log = folder/'console.log'
        log.write_text('INITIAL_LINE\n', encoding='utf-16')
        return root, log

    def test_real_cmd_entry_handles_spaces_and_unicode(self):
        cache = EXPERIMENT/'.cache/log_viewer_tests'
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            root, _ = self.fixture(Path(tmp))
            completed = subprocess.run(['cmd.exe', '/d', '/c', 'call',
                                        str(root/'查看实时日志.cmd'), '-Once'],
                                       input=b'\r\n', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
            output = completed.stdout.decode('utf-8', errors='replace')
            self.assertEqual(completed.returncode, 0, output)
            self.assertIn('INITIAL_LINE', output)
            self.assertNotIn('not recognized', output)

    def test_live_viewer_reads_newly_appended_lines(self):
        cache = EXPERIMENT/'.cache/log_viewer_tests'
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            root, log = self.fixture(Path(tmp))
            output_file = root/'viewer_output.txt'
            with output_file.open('wb') as output:
                viewer = subprocess.Popen(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                                           '-File', str(root/'查看实时日志.ps1')],
                                          stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    def wait_for(marker):
                        deadline = time.monotonic()+8
                        while time.monotonic() < deadline:
                            text = output_file.read_bytes().decode('utf-8', errors='replace')
                            if marker in text:
                                return
                            if viewer.poll() is not None:
                                self.fail('viewer exited before reading the log: '+text)
                            time.sleep(.05)
                        self.fail('viewer did not display '+marker)
                    wait_for('INITIAL_LINE')
                    with log.open('a', encoding='utf-16') as writer:
                        writer.write('APPENDED_LINE\n')
                        writer.flush()
                    wait_for('APPENDED_LINE')
                    self.assertIsNone(viewer.poll())
                finally:
                    # Only this synthetic test viewer is owned by the test.
                    if viewer.poll() is None:
                        viewer.terminate()
                    viewer.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
