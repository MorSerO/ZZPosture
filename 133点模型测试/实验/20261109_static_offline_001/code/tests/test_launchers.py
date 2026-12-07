import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from wholebody_bench.io_utils import EXPERIMENT,clean_line


class NativeLogTests(unittest.TestCase):
    def test_native_runtime_stderr_is_readable_and_neutral(self):
        prefix='-'.join(['2'*4,'1'*2,'1'*2])+' '+':'.join(['0'*2]*3)+'.'+'1'*7
        native='\x1b[1;31m'+prefix+' [E:onnxruntime] probe message\x1b[m'
        mixed='\x00'.join(native)+'\x00'
        self.assertEqual(clean_line(mixed),'[runtime] [E:onnxruntime] probe message')


@unittest.skipUnless(os.name=='nt','Windows entry regression')
class EntryTests(unittest.TestCase):
    def test_all_cmd_entries_use_ascii_and_crlf(self):
        paths=list(EXPERIMENT.glob('*.cmd'))
        self.assertGreaterEqual(len(paths),7)
        for path in paths:
            content=path.read_bytes()
            self.assertTrue(content.isascii(),path.name)
            self.assertNotIn(b'\n',content.replace(b'\r\n',b''),path.name)

    def test_actual_cmd_viewer_in_chinese_space_path(self):
        cache=EXPERIMENT/'.cache';cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='日志 入口_',dir=cache) as temporary:
            root=Path(temporary).resolve()
            self.assertTrue(root.is_relative_to(cache.resolve()))
            for name in ['查看实时日志.cmd','watch_logs.ps1']:
                (root/name).write_bytes((EXPERIMENT/name).read_bytes())
            record=root/'启动记录/test_001';record.mkdir(parents=True)
            (record/'startup.json').write_text(json.dumps({'state':'complete','backend':'windows_onnx_cuda'}),encoding='utf-8')
            marker='pose133 log marker 逐点完成'
            for encoding in ['utf-8','utf-16']:
                with self.subTest(encoding=encoding):
                    (record/'console.log').write_text(marker+'\n',encoding=encoding)
                    process=subprocess.run(['cmd.exe','/d','/c',str(root/'查看实时日志.cmd'),'-Once'],
                         stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=25,
                         creationflags=subprocess.CREATE_NO_WINDOW)
                    output=process.stdout.decode('utf-8',errors='replace')
                    self.assertEqual(process.returncode,0,output)
                    self.assertIn(marker,output)


if __name__=='__main__':unittest.main()
