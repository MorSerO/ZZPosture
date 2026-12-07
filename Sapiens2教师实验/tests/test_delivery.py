from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import shutil
import contextlib
import io
from unittest.mock import patch
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from sapiens2_bench.dataset import Dataset
from sapiens2_bench.io_utils import read
from sapiens2_bench.metrics import Metrics
from sapiens2_bench.reporting import evaluate_baselines,write_report
from sapiens2_bench.ap_metrics import prediction,evaluate
from sapiens2_bench.target69 import project69,evaluate69

class DeliveryTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'.cache/tests';base.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=base,prefix='delivery_');self.root=Path(self.temporary.name)
    def tearDown(self):
        self.assertTrue(self.root.resolve().is_relative_to((ROOT/'.cache/tests').resolve()));self.temporary.cleanup()
    def test_report_outputs_and_candidate_mappings_are_separate(self):
        # Saved RTMW coordinates are a rendering fixture, never a Sapiens2 inference claim.
        dataset=Dataset(ROOT/'data/cohort');images=dataset.select(5);expected=dataset.expected(images)
        schema=read(ROOT/'schema/public23.json');alignment=read(ROOT/'schema/target69_alignment.json')
        metric=Metrics(expected,schema['names']);preds=[];target_predictions={};timings=[]
        with np.load(dataset.root/'baselines/rtmw-l-384.npz') as arrays:
            lookup={int(v):i for i,v in enumerate(arrays['annotation_ids'])}
            for p in expected:
                i=lookup[p.annotation_id];xy=arrays['keypoints'][i];scores=arrays['responses'][i]
                metric.add(p,xy);preds.append(prediction(p,xy,scores));target_predictions[p.annotation_id]=arrays['target69'][i].copy()
                for point in alignment['points']:
                    if point['mapping_status']=='unsupported':target_predictions[p.annotation_id][point['target_index']]=np.nan
                timings.append({'preprocess_ms':1.,'forward_ms':2.,'decode_ms':1.,'pipeline_ms':4.,'cuda_forward_ms':2.})
        aps,_=evaluate(dataset.gt_for(images),preds,schema['oks_sigmas'])
        target_rows,target_groups=evaluate69(expected,target_predictions,alignment)
        baselines=evaluate_baselines(dataset,images,schema,lambda _:None)
        info={'images':5,'persons':len(expected),'protocol':'SYNTHETIC_REPORT_FIXTURE_ONLY','dtype':'fixture',
              'flip':False,'environment':{'gpu_name':'CPU rendering fixture, no 5B execution'}}
        write_report(self.root,metric,aps,timings,info,baselines,lambda _:None,target_rows,target_groups)
        for name in ['report.md','accuracy_comparison.csv','target69_comparison.csv','target69_group_comparison.csv',
                     'figures/target69_heatmap.png','figures/accuracy_comparison.png','figures/joint_heatmap.png','figures/latency.png']:
            self.assertTrue((self.root/name).is_file(),name)
        text=(self.root/'report.md').read_text(encoding='utf-8')
        self.assertIn('SYNTHETIC_REPORT_FIXTURE_ONLY',text);self.assertIn('18个面部',text)
        self.assertIn('28项',text);self.assertIn('候选',text)
        self.assertTrue(all((ROOT/'data/cohort'/name).exists() for name in ['manifest.json','target69.json']))
        retained=ROOT/'验收记录/renderer_fixture';retained.mkdir(parents=True,exist_ok=True)
        for path in (self.root/'figures').glob('*.png'):shutil.copyfile(path,retained/path.name)
        (retained/'README.txt').write_text('Synthetic rendering fixture only. Saved baseline coordinates were used to test layout. No Sapiens2 inference was performed.\n',encoding='ascii')
    def test_help_and_offline_data_verification(self):
        env={**os.environ,'PYTHONPATH':str(ROOT/'code'),'PYTHONUTF8':'1'}
        for args in [['--help'],['verify-data']]:
            result=subprocess.run([sys.executable,'-B','-m','sapiens2_bench',*args],cwd=ROOT,env=env,capture_output=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr.decode('utf-8',errors='replace'))
        result=subprocess.run([sys.executable,'-B','-m','sapiens2_bench','check','--config','settings_fp16.json'],cwd=ROOT,env=env,capture_output=True,timeout=60)
        if not __import__('torch').cuda.is_available():
            self.assertNotEqual(result.returncode,0)
            self.assertIn('does not fall back',result.stderr.decode('utf-8',errors='replace'))
    def test_log_viewer_follows_series_checks_then_current_stage(self):
        from sapiens2_bench import cli
        runs=self.root/'runs';(runs/'series').mkdir(parents=True);(runs/'phase').mkdir()
        (runs/'series/controller.log').write_text('checking assets\n',encoding='utf-8')
        (runs/'phase/console.log').write_text('running phase\n',encoding='utf-8')
        old=runs/'latest.json';new=runs/'latest_series.json'
        old.write_text(json.dumps({'run':'phase','log':'console.log'}),encoding='utf-8')
        new.write_text(json.dumps({'run':'series','log':'controller.log'}),encoding='utf-8')
        os.utime(old,ns=(1000000000,1000000000));os.utime(new,ns=(2000000000,2000000000))
        with patch.object(cli,'ROOT',self.root),contextlib.redirect_stdout(io.StringIO()) as output:cli.logs(False)
        self.assertIn('checking assets',output.getvalue())
        os.utime(old,ns=(3000000000,3000000000))
        with patch.object(cli,'ROOT',self.root),contextlib.redirect_stdout(io.StringIO()) as output:cli.logs(False)
        self.assertIn('running phase',output.getvalue())
    def test_shell_entries_use_LF_and_no_experiment_state_is_in_source(self):
        for name in ['setup_env.sh','download_assets.sh','run_all.sh','watch_logs.sh']:
            raw=(ROOT/name).read_bytes();self.assertNotIn(b'\r',raw);self.assertTrue(raw.isascii())
        spec=read(ROOT/'schema/model_download.json')
        self.assertEqual(set(spec['files']),{'config.json','preprocessor_config.json','model.safetensors'})
        self.assertEqual(spec['files']['model.safetensors']['bytes'],20480899148)

if __name__=='__main__':unittest.main()
