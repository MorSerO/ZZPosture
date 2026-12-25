"""Offline checks of the joint measure-uncertainty head (CPU, tiny model, synthetic data; no real training)."""
import sys, tempfile, unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flash import measure_head as mh, posture
from flash.common import load_config
from flash.model import build
from test_confidence import CPU, synthetic_role, tiny_config
from test_measure_confidence import standing_person

K = posture.NAMES.index


class Pieces(unittest.TestCase):
    def test_jacobian_matches_stacked_backward(self):
        from benchmark_jacobian import stacked, ranges
        rng = np.random.default_rng(20261218)
        xy = rng.uniform(0, 600, size=(8, 69, 2))
        xy[1, 5] = xy[1, 6]  # collapsed shoulder line
        xy[2, 7] = xy[2, 9]  # zero-length segment shared by multiple measures
        xy[3] = 0
        xy[4] = standing_person()[0]
        xy[5, 0] = np.nan
        xy[6, 6] = xy[6, 5] + 1e-9
        for points in (xy[:1], xy):
            expected = stacked(points)
            self.assertTrue(torch.isfinite(expected).all())
            self.assertTrue(torch.equal(mh.jacobian(points), expected))
            self.assertTrue(torch.equal(ranges.jacobian(points), expected))

    def test_jacobian_matches_finite_differences(self):
        xy = standing_person(); jac = mh.jacobian(xy)[0]
        base = posture.compute(torch.as_tensor(xy))
        for name in ('shoulder_line', 'knee_left', 'trunk_shift'):
            for p in [i for i, (k, _) in enumerate(mh.PAIRS) if k == K(name)]:
                moved = xy.copy(); moved[0, mh.PAIRS[p][1], 1] += 1e-4
                d = posture.difference(posture.compute(torch.as_tensor(moved)), base)[0, K(name)] / 1e-4
                self.assertAlmostEqual(float(d), float(jac[p, 1]), places=5)

    def test_untrained_head_equals_propagation(self):
        net = mh.MeasureHead(16, 4, 0.0, True, 8).eval(); n = 3
        x = {'image': torch.randn(n, 69, 8), 'diagnostics': torch.randn(n, 69, 9), 'point': torch.randn(n, len(mh.PAIRS), 9),
             'measure': torch.randn(n, mh.N_MEASURES, 4), 'halfwidth': np.random.default_rng(0).uniform(1, 2, (n, mh.N_MEASURES))}
        x['halfwidth'][0, 2] = np.nan
        w = mh.predict_raw([net], x, CPU)
        self.assertTrue(np.isnan(w[0, 2])); self.assertTrue(np.allclose(w[1:], x['halfwidth'][1:]))

    def test_loss_is_lowest_at_the_true_quantiles(self):
        r = torch.randn(200000, 1); w = torch.ones(1)
        z = torch.tensor([0.0, 0.8416, 1.6449])
        best = float(mh.quantile_loss(z.expand(len(r), 1, 3), r, w.expand(len(r), 1)))
        for shift in (-0.3, 0.3):
            self.assertGreater(float(mh.quantile_loss((z + shift).expand(len(r), 1, 3), r, w.expand(len(r), 1))), best)

    def test_better_ranges_win_the_comparison(self):
        c = load_config(); rng = np.random.default_rng(0); n = 2000; u = mh.units(c)
        scale = rng.uniform(0.1, 1.5, (n, mh.N_MEASURES)); error = np.abs(rng.normal(0, scale)) * u
        widths = {'informed': 1.96 * scale * u, 'constant': np.tile(np.quantile(error, 0.95, axis=0), (n, 1))}
        r = mh.compare_ranges(c, error, np.ones_like(error, bool), widths, np.arange(n) // 2, bootstrap=50)
        a, b = r['summary']['informed'], r['summary']['constant']
        self.assertAlmostEqual(a['coverage'], 0.95, delta=0.01); self.assertAlmostEqual(b['coverage'], 0.95, delta=0.01)
        self.assertLess(a['interval'], b['interval']); self.assertLess(a['keep50'], b['keep50']); self.assertGreater(a['spearman'], 0.4)
        self.assertLess(r['differences']['informed']['constant']['interval']['ci95'][1], 0)


class Pipeline(unittest.TestCase):
    def test_fit_evaluate_predict_and_binding(self):
        from safetensors.torch import save_file
        from flash import confidence, measure_confidence
        with tempfile.TemporaryDirectory() as d:
            c = tiny_config(d); c['measure_confidence'] = {'samples': 32}
            c['measure_head'] = {'epochs': 2, 'batch_people': 16, 'hidden': 16, 'image_dim': 4, 'folds': 2, 'members': 2}
            torch.manual_seed(0); m = build(c); ck = Path(d) / 'checkpoints'; ck.mkdir()
            save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(ck / 'best.safetensors'))
            roles = ('quality_train', 'quality_val', 'calibration_prob', 'calibration_set', 'test')
            data = {r: synthetic_role(d, 40, s) for s, r in enumerate(roles)}
            for r in roles:
                data[r]['xy'][:] = standing_person(40).astype(np.float32) * 0.25 + 10; data[r]['gt'][:, :61] = True
            confidence.train_quality(c, CPU, data); confidence.calibrate(c, CPU, data); measure_confidence.fit(c, CPU, data['calibration_prob'])
            info = mh.fit(c, CPU, data)
            self.assertTrue(any(r['multiplier'] is not None for r in info['measures']))
            self.assertTrue(all(r['multiplier'] is None for r in info['measures'] if r['measure'].startswith('gpa_')))
            res = mh.evaluate(c, 'test', CPU, data=data['test'])
            self.assertEqual(set(res['summary']), {'joint', 'propagation', 'constant'}); self.assertGreater(res['measures_compared'], 0)
            out = confidence.predict_image(c, CPU, Path(d) / data['test']['rel'][0], [10, 10, 70, 100])
            self.assertEqual(out['measure_range_method'], 'joint'); self.assertEqual(len(out['measures']), len(posture.NAMES))
            # A new point calibration must not reuse the old head.
            cal = confidence.paths(c)['calibration']; cal.write_text(cal.read_text() + ' ')
            with self.assertRaises(SystemExit):
                mh.load(c, CPU, confidence.load_all(c, CPU))


if __name__ == '__main__':
    unittest.main()
