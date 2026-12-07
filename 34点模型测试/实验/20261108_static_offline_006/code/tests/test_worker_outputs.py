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
from metrabs_bench.reporting import aggregate_results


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
            self.assertTrue((output/'per_body_part.csv').is_file())

    def test_combined_body_tables_do_not_label_a_partial_round_complete(self):
        cache=Path(__file__).resolve().parents[1]/'.cache/tests';cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            root=Path(tmp);(root/'models/demo').mkdir(parents=True)
            import csv
            from metrabs_bench.data_metrics import GPA_BODY_PARTS, GPA_JOINT_NAMES, GPA_JOINT_LABELS
            from metrabs_bench.io_utils import write_csv
            write_csv(root/'models/demo/per_body_part.csv',[{'body_part_id':key,'body_part':label,'pck_bboxdiag_005_pct':80.} for key,label,_ in GPA_BODY_PARTS])
            write_csv(root/'models/demo/per_joint.csv',[{'joint_name':name,'joint_cn':label,'pck_bboxdiag_005_pct':80.} for name,label in zip(GPA_JOINT_NAMES,GPA_JOINT_LABELS)])
            row={'model_id':'demo','pck_bboxdiag_005_pct':80.,'pck_bboxdiag_010_pct':90.,'mean_error_px':5.,'normalized_mean_error':.02,
                 'mean_pose_pipeline_ms':10.,'p95_pose_pipeline_ms':12.,'absolute_mpjpe_mm':100.,'root_relative_mpjpe_mm':50.,
                 'pa_mpjpe_mm':30.,'pck3d_150mm':.9,'worker_wall_seconds':5.,'measured_loop_seconds':2.}
            config={'stage':'smoke','device':'cpu','images':5,'model_ids':['demo','pending']}
            aggregate_results(root,[{'model_id':'demo','summary':row}],[],config)
            result=json.loads((root/'summary.json').read_text(encoding='utf-8'));self.assertEqual(result['state'],'running')
            with (root/'body_parts_pck05_wide.csv').open(encoding='utf-8-sig') as stream:parts=list(csv.DictReader(stream))
            self.assertEqual(len(parts),10);self.assertEqual(parts[0]['pending'],'')
            self.assertTrue((root/'joint_accuracy.png').is_file())
            report=(root/'report.md').read_text(encoding='utf-8')
            self.assertIn('34个关键点PCK@0.05对照',report)
            for name in GPA_JOINT_NAMES:
                self.assertIn('| '+name+' |',report)


if __name__=='__main__':unittest.main()
