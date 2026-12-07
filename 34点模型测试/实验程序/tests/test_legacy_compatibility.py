from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest

import numpy as np

from metrabs_bench.data_metrics import GPA_BODY_PARTS, MetricAccumulator, PoseSample


class CompatibilityTests(unittest.TestCase):
    def test_shared_2d_formulas_match_the_existing_coco_implementation(self):
        source=Path(__file__).resolve().parents[3]/'17点模型测试/pose_benchmark/data_metrics.py'
        if not source.is_file():self.skipTest('legacy source is not included in this isolated code snapshot')
        tree=ast.parse(source.read_text(encoding='utf-8'))
        wanted=[]
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'KEYPOINTS','SIGMAS'} for t in node.targets):wanted.append(node)
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in {'point_errors','MetricAccumulator'}:wanted.append(node)
        namespace={'np':np,'math':math}
        exec(compile(ast.Module(body=wanted,type_ignores=[]),str(source),'exec'),namespace)
        rng=np.random.default_rng(74)
        gt=rng.uniform(0,80,(17,2));errors=np.array([0,1,5,5.1,10,10.1,20,2,3,4,6,8,15,0,1,30,50.])
        prediction=gt+np.c_[errors,np.zeros(17)]
        annotation={'keypoints':np.c_[gt,np.ones(17)].reshape(-1).tolist(),'bbox':[0,0,60,80],'area':3000}
        old=namespace['MetricAccumulator']();old.add(annotation,prediction);expected=old.summary()
        xyz=rng.normal(size=(34,3))+[0,0,3000]
        sample=PoseSample(1,1,Path('unused.png'),'00',256,256,np.tile(gt,(2,1)),xyz,np.eye(3),np.array([0,0,60,80.]),100.)
        new=MetricAccumulator([sample]);new.add(sample,np.tile(prediction,(2,1)),xyz)
        actual=new.summary()
        for key in ['pck_bboxdiag_005_pct','pck_bboxdiag_010_pct','mean_error_px','normalized_mean_error']:
            self.assertAlmostEqual(actual[key],expected[key],places=12,msg=key)
        self.assertIsNone(actual['mean_person_oks']);self.assertIsNone(actual['coco_AP_pct'])

    def test_body_groups_partition_all_points_and_recover_overall_pck(self):
        indices=[i for _,_,group in GPA_BODY_PARTS for i in group]
        self.assertEqual(sorted(indices),list(range(34)))
        self.assertEqual(len(indices),len(set(indices)))
        rng=np.random.default_rng(2);xyz=rng.normal(size=(34,3))+[0,0,3000];xy=rng.uniform(0,100,(34,2))
        sample=PoseSample(1,1,Path('unused.png'),'00',256,256,xy,xyz,np.eye(3),np.array([0,0,60,80.]),100.)
        predicted=xy.copy();predicted[::2,0]+=20
        acc=MetricAccumulator([sample]);acc.add(sample,predicted,xyz)
        groups=acc.per_body_part_rows();summary=acc.summary()
        recovered=sum(r['pck_bboxdiag_005_pct']*r['labelled_keypoints'] for r in groups)/34
        self.assertAlmostEqual(recovered,summary['pck_bboxdiag_005_pct'])
        self.assertEqual(len(groups),10)


if __name__=='__main__':unittest.main()
