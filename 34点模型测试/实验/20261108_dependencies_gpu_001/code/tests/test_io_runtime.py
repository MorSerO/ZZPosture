from __future__ import annotations

from contextlib import nullcontext
import gzip
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
import tarfile
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np

from metrabs_bench import io_utils
from metrabs_bench.benchmark import accept_gpu_proof, child_process
from metrabs_bench.data_metrics import GPA_JOINT_NAMES
from metrabs_bench.runtime import PoseModel


class FakeTensor:
    def __init__(self,value):self.value=np.asarray(value)
    def numpy(self):return self.value


class FakeTF:
    uint8=np.uint8;float32=np.float32;int32=np.int32
    class RaggedTensor:pass
    def device(self,_):return nullcontext()
    def convert_to_tensor(self,value,dtype=None):return FakeTensor(np.asarray(value,dtype=dtype))
    def constant(self,value,dtype=None):return self.convert_to_tensor(value,dtype)
    def zeros(self,shape,dtype=None):return self.convert_to_tensor(np.zeros(shape),dtype)
    def eye(self,size,dtype=None):return self.convert_to_tensor(np.eye(size),dtype)


class AdapterTests(unittest.TestCase):
    def test_native_order_and_calibration_are_preserved(self):
        tf=FakeTF();order=np.arange(34)[::-1]
        xy=np.arange(68,dtype=np.float32).reshape(34,2)
        xyz=np.arange(102,dtype=np.float32).reshape(34,3)
        expected_k=np.array([[170.,0.,90.],[0.,180.,100.],[0.,0.,1.]],np.float32)
        called=[]
        def estimate(**kw):
            self.assertEqual(kw['image'].numpy().dtype,np.uint8)
            self.assertEqual(kw['image'].numpy().shape,(256,256,3))
            np.testing.assert_array_equal(kw['intrinsic_matrix'].numpy(),expected_k)
            np.testing.assert_array_equal(kw['boxes'].numpy(),[[10.,20.,30.,40.]])
            self.assertEqual(kw['num_aug'].numpy().item(),1)
            self.assertEqual(kw['internal_batch_size'].numpy().item(),1)
            self.assertEqual(kw['skeleton'].numpy().item(),'gpa_34')
            called.append(True)
            return {'poses2d':FakeTensor(xy[order][None]),'poses3d':FakeTensor(xyz[order][None])}
        model=SimpleNamespace(estimate_poses=estimate,
               per_skeleton_joint_names={'gpa_34':FakeTensor([(GPA_JOINT_NAMES[i]+'_gpa').encode() for i in order])},
               crop_model=SimpleNamespace(input_resolution=FakeTensor(256)))
        tf.saved_model=SimpleNamespace(load=lambda _:model)
        adapter=PoseModel(tf,'unused',{'input_hw':[256,256]},'cpu')
        got2d,got3d,raw2d,_=adapter.predict(np.zeros((256,256,3),np.uint8),np.array([10.,20.,30.,40.]),expected_k)
        np.testing.assert_array_equal(got2d,xy);np.testing.assert_array_equal(got3d,xyz)
        np.testing.assert_array_equal(raw2d,xy[order]);self.assertTrue(called)

    def test_gpu_claim_requires_convolution_evidence(self):
        self.assertFalse(accept_gpu_proof({'heavy_op_placement_counts':{}}))
        self.assertTrue(accept_gpu_proof({'heavy_op_placement_counts':{'_FusedConv2D:GPU:0':3,'MatMul:CPU:0':1}}))
        self.assertFalse(accept_gpu_proof({'heavy_op_placement_counts':{'Conv2D:GPU:0':3,'DepthwiseConv2dNative:CPU:0':1}}))

    def test_subprocess_captures_only_the_model_window_and_normalizes_prefixes(self):
        cache=Path(__file__).resolve().parents[1]/'.cache/tests';cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path=Path(tmp)/'worker.log'
            source="\n".join([
                "print('probe: (Conv2D) /device:CPU:0')",
                "print('@@METRABS_EVENT@@{\"event\":\"placement_start\"}')",
                "print('body: (_FusedConv2D) /device:GPU:0')",
                "print('@@METRABS_EVENT@@{\"event\":\"placement_end\"}')",
                "print('2000-01-01 00:00:00.000: diagnostic')",
            ])
            code,proof=child_process([sys.executable,'-u','-c',source],path)
            self.assertEqual(code,0)
            self.assertEqual(proof['heavy_op_placement_counts'],{'_FusedConv2D:GPU:0':1})
            self.assertTrue(accept_gpu_proof(proof))
            self.assertNotIn('00:00:00',path.read_text(encoding='utf-8'))


class ArchiveTests(unittest.TestCase):
    def make_entry(self,root,members):
        path=root/'archive.tar.gz';files=[]
        with path.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as compressed,tarfile.open(fileobj=compressed,mode='w') as archive:
            for name,payload in members.items():
                info=tarfile.TarInfo(name);info.size=len(payload);info.mtime=0
                archive.addfile(info,io.BytesIO(payload))
                files.append({'path':name,'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
        return {'id':'test-model','archive':path.name,'archive_bytes':path.stat().st_size,
                'archive_sha256':io_utils.sha256(path),'unpacked_bytes':sum(len(v) for v in members.values()),
                'extract_dir':'prepared','saved_model_root':'.','files':files}

    def test_prepare_reuse_and_tamper_rejection(self):
        cache=Path(__file__).resolve().parents[1]/'.cache/tests';cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            root=Path(tmp).resolve();entry=self.make_entry(root,{'saved_model.pb':b'graph','variables/data':b'weights'})
            with patch.object(io_utils,'EXPERIMENT',root):
                path=io_utils.ensure_model(entry)
                self.assertEqual(path,root/'prepared')
                self.assertEqual(io_utils.ensure_model(entry),path)
                (path/'variables/data').write_bytes(b'tampered')
                with self.assertRaises(ValueError):io_utils.ensure_model(entry)
                self.assertEqual((path/'variables/data').read_bytes(),b'tampered')

    def test_path_traversal_is_rejected_and_partial_state_retained(self):
        cache=Path(__file__).resolve().parents[1]/'.cache/tests';cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            root=Path(tmp).resolve();entry=self.make_entry(root,{'../../escape':b'bad','saved_model.pb':b'graph'})
            with patch.object(io_utils,'EXPERIMENT',root):
                with self.assertRaises(ValueError):io_utils.ensure_model(entry)
            self.assertFalse((root/'prepared').exists())
            self.assertTrue((root/'prepared.preparing').exists())


if __name__=='__main__':unittest.main()
