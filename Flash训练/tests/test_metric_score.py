"""Offline checks of the capped posture-measure score and its paired bootstrap (no model, no data)."""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flash import posture
from flash.metric_tune import paired_differences, summary_score

CFG = {'angle_scale_deg': 5, 'ratio_scale': 0.05}


class Score(unittest.TestCase):
    def test_score_uses_capped_error(self):
        errors = {m['name']: {'mae': 1e6, 'capped_mae': None} for m in posture.MEASURES}
        errors['shoulder_line'] = {'mae': 1e6, 'capped_mae': 10.0}
        self.assertAlmostEqual(summary_score(errors, CFG), 2.0)

    def test_paired_differences(self):
        rng = np.random.default_rng(0); n = 60; k = len(posture.MEASURES)
        base = rng.uniform(0, 2, (n, k)); seen = np.ones((n, 69), bool); hits = rng.random((n, 69)) < 0.9
        images = np.array([f'{i // 2}.jpg' for i in range(n)])
        runs = {'a': {'scaled': base + 0.1, 'hits': hits, 'seen': seen}, 'b': {'scaled': base, 'hits': hits, 'seen': seen}}
        d = paired_differences(runs, images, bootstrap=50)['a']['b']
        self.assertAlmostEqual(d['all']['difference'], 0.1); self.assertAlmostEqual(d['all']['ci95'][0], 0.1)
        self.assertAlmostEqual(d['pck05_all69']['difference'], 0.0)


if __name__ == '__main__':
    unittest.main()
