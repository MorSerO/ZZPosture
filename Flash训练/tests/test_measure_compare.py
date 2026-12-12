"""Offline checks of the posture-measure comparison helpers (no model, no data)."""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flash import posture
from flash.common import read_json, resolve
from flash.measure_compare import CAP, combination, unit


class Helpers(unittest.TestCase):
    def test_combination_takes_each_point_from_its_primary_teacher(self):
        plan = read_json(resolve('schemas/teacher_plan.json'))['points']
        names = sorted({p['primary_teacher'] for p in plan[:61]})
        teachers = {n: np.full((2, 61, 2), float(i)) for i, n in enumerate(names)}
        out = combination(teachers)
        for j in range(61):
            self.assertTrue(np.all(out[:, j] == names.index(plan[j]['primary_teacher'])))

    def test_units_match_the_metric_tune_scales(self):
        cfg = {'angle_scale_deg': 5, 'ratio_scale': 0.05}
        for m in posture.MEASURES:
            u = unit(m, cfg)
            self.assertEqual(u, 5 if m['kind'] in posture.ANGLE_KINDS else (m['scale'] or 0.05))
        self.assertGreater(CAP, 1)


if __name__ == '__main__':
    unittest.main()
