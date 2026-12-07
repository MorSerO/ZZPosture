from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from sapiens2_bench.target69 import project69,evaluate69,json_coordinates
from sapiens2_bench.dataset import Person

class Target69Tests(unittest.TestCase):
    def test_schema_preserves_original_69_ids_and_explicit_gaps(self):
        target=json.loads((ROOT/'schema/target69.json').read_text(encoding='utf-8'))
        alignment=json.loads((ROOT/'schema/target69_alignment.json').read_text(encoding='utf-8'))
        self.assertEqual([p['id'] for p in target['points']],[p['target_id'] for p in alignment['points']])
        self.assertEqual(sum(p['mapping_status']=='strict' for p in alignment['points']),23)
        self.assertEqual(sum(p['mapping_status']=='candidate' for p in alignment['points']),18)
        for point in alignment['points']:
            if point['target_id'].startswith('G'):self.assertIsNone(point['model_index'])
    def test_unmapped_points_are_not_zero_coordinates_or_counted_correct(self):
        alignment=json.loads((ROOT/'schema/target69_alignment.json').read_text(encoding='utf-8'))
        native=np.arange(616,dtype=np.float32).reshape(308,2);xy,scores,available=project69(native,np.ones(308),alignment)
        self.assertEqual(int(available.sum()),41);self.assertTrue(np.isnan(xy[~available]).all())
        encoded=json_coordinates(xy);self.assertEqual(sum(p is None for p in encoded),28)
        json.dumps(encoded,allow_nan=False)
        p=Person(1,2,np.array([0.,0.,100.,200.]),20000.,np.zeros((23,2)),np.ones(23,bool))
        p.reference69=np.nan_to_num(xy.copy());p.mask69=np.ones(69,bool)
        bad=xy.copy();index=next(v['target_index'] for v in alignment['points'] if v['mapping_status']=='candidate');bad[index]+=[1000,0]
        rows,groups=evaluate69([p],{2:bad},alignment)
        self.assertEqual(groups[0]['pck_bboxdiag_005_pct'],100)
        self.assertLess(groups[1]['pck_bboxdiag_005_pct'],100)
        for row in rows:
            if row['mapping_status']=='unsupported':self.assertEqual(row['evaluated_points'],0);self.assertIsNone(row['mean_error_px'])

if __name__=='__main__':unittest.main()
