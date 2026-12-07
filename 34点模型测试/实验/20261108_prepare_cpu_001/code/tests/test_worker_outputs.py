from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from test_data_metrics import fixture
from metrabs_bench.data_metrics import GPADataset, GPA_JOINT_NAMES
from metrabs_bench import worker


class WorkerOutputTests(unittest.TestCase):
    def test_oracle_double_writes_complete_ids_predictions_and_metrics(self):
        cache=Path(__file__).resolve().parents[1]/'.cache/tests';cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            base=Path(tmp);data_root=base/'input';data_root.mkdir();fixture(data_root)
            dataset=GPADataset(data_root,expected_images=2)
            samples=dataset.select_samples(2)
            config={'dataset':str(data_root),'images':2,'selected_annotation_ids':[s.annotation_id for s in samples],
                    'dataset_fingerprint':dataset.fingerprint,'device':'cpu','runtime_cache':str(base/'cache'),
                    'threads':1,'warmup':1,'box_padding':1.25,'model_path':'unused'}
            entry={'id':'oracle-test-double','label':'offline test double','archive_sha256':'not-a-real-model'}
            fake_tf=SimpleNamespace(debugging=SimpleNamespace(set_log_device_placement=lambda _:None))
            class Oracle:
                def __init__(self,*_):
                    self.native_names=list(GPA_JOINT_NAMES);self.indices=np.arange(34);self.native_resolution=256
                def predict(self,image,box,intrinsic):
                    s=min(samples,key=lambda sample:np.linalg.norm(worker.expand_box(sample.bbox_xywh,1.25)-box))
                    return s.gt2d.copy(),s.gt3d.copy(),s.gt2d.copy(),s.gt3d.copy()
            output=base/'output'
            with patch.object(worker,'GPADataset',lambda *a,**k:dataset),patch.object(worker,'initialize',lambda *a,**k:(fake_tf,{'test_double':True})),patch.object(worker,'PoseModel',Oracle),redirect_stdout(io.StringIO()):
                worker.run(config,entry,output)
            result=json.loads((output/'result.json').read_text(encoding='utf-8'))
            self.assertEqual(result['state'],'computed')
            self.assertEqual(result['annotation_ids'],config['selected_annotation_ids'])
            self.assertEqual(result['summary']['sample_count'],2)
            self.assertEqual(result['summary']['pck_bboxdiag_005'],1.)
            self.assertLess(result['summary']['root_relative_mpjpe_mm'],1e-9)
            self.assertEqual(len((output/'predictions.jsonl').read_text().splitlines()),2)
            with np.load(output/'predictions.npz',allow_pickle=False) as predictions:
                np.testing.assert_array_equal(predictions['annotation_ids'],config['selected_annotation_ids'])
                self.assertEqual(predictions['poses3d'].shape,(2,34,3))
            self.assertTrue((output/'per_joint.csv').is_file())
            self.assertTrue((output/'per_instance.csv').is_file())


if __name__=='__main__':unittest.main()
