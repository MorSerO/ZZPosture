"""Offline checks of the posture-measure ranges (CPU, tiny model, synthetic data; no real training)."""
import math, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flash import posture
from flash.measure_confidence import CHI2_95_2D, conformal, halfwidths, raw_halfwidth
from flash.model import build
from test_confidence import CPU, synthetic_role, tiny_config

K = posture.NAMES.index
IDS = {p['id']: i for i, p in enumerate(__import__('json').loads(
    (Path(__file__).resolve().parent.parent / 'schemas/target69.json').read_text(encoding='utf-8-sig'))['points'])}


def standing_person(n=1):
    """A plausible upright person in pixels so every measure is defined."""
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 1, (69, 2)) * 4 + 100.0
    def put(pid, x, y):
        xy[IDS[pid]] = (x, y)
    put('C5', 80, 100); put('C6', 120, 100); put('C11', 88, 200); put('C12', 112, 200)
    put('C13', 86, 260); put('C14', 114, 260); put('C15', 85, 320); put('C16', 115, 320)
    put('C7', 70, 150); put('C8', 130, 150); put('C9', 66, 195); put('C10', 134, 195)
    put('W19', 84, 330); put('W22', 116, 330); put('W17', 75, 335); put('W20', 125, 335)
    return np.repeat(xy[None], n, 0)


class Propagation(unittest.TestCase):
    def test_line_width_matches_the_analytic_value(self):
        xy = standing_person(); r = np.full((1, 69), 4.0)
        hw = raw_halfwidth(xy, r, samples=4000, seed=1)[0, K('shoulder_line')]
        sigma = 4.0 / CHI2_95_2D; length = 40.0
        expected = 1.96 * math.sqrt(2) * sigma / length    # perpendicular noise of both ends, small-angle
        self.assertAlmostEqual(hw / expected, 1.0, delta=0.08)

    def test_wider_point_radius_gives_wider_measure_range(self):
        xy = standing_person(); a = raw_halfwidth(xy, np.full((1, 69), 2.0), 2000, 3)[0]
        b = raw_halfwidth(xy, np.full((1, 69), 6.0), 2000, 3)[0]
        # Only body measures: the synthetic face and GPA points sit within a few pixels, where angles saturate.
        body = [k for k, m in enumerate(posture.MEASURES) if m['group'] in ('hip_leg', 'foot', 'arm')
                or m['name'] in ('shoulder_line', 'shoulder_vs_hip_line', 'trunk_axis', 'trunk_shift')]
        self.assertTrue(np.all(b[body] > a[body]))

    def test_zero_radius_gives_zero_width_and_missing_radius_gives_none(self):
        xy = standing_person(); r = np.zeros((1, 69))
        self.assertTrue(np.allclose(np.nan_to_num(raw_halfwidth(xy, r, 64, 0)), 0))
        r = np.full((1, 69), 3.0); r[0, 61:] = np.nan               # GPA 8 points have no confidence
        hw = raw_halfwidth(xy, r, 64, 0)[0]
        self.assertTrue(np.isnan(hw[K('gpa_trunk_axis')]) and np.isnan(hw[K('gpa_midline_offset')]))
        self.assertTrue(np.isfinite(hw[K('shoulder_line')]))
        r[0, IDS['C5']] = np.nan
        hw = raw_halfwidth(xy, r, 64, 0)[0]
        self.assertTrue(np.isnan(hw[K('shoulder_line')]) and np.isfinite(hw[K('hip_line')]))

    def test_same_seed_same_width(self):
        xy = standing_person(3); r = np.full((3, 69), 3.0)
        self.assertTrue(np.array_equal(raw_halfwidth(xy, r, 100, 7), raw_halfwidth(xy, r, 100, 7)))

    def test_conformal_multiplier_reaches_coverage_on_new_people(self):
        rng = np.random.default_rng(0)
        w = rng.uniform(0.5, 2.0, 4000); e = np.abs(rng.normal(0, w * 0.7))    # errors scale with the raw width
        k = conformal(e[:2000] / w[:2000], 0.95)
        cov = float((e[2000:] <= k * w[2000:]).mean())
        self.assertGreater(cov, 0.93); self.assertLess(cov, 0.97)
        self.assertIsNone(conformal(np.ones(10), 0.95))              # too few people for a 95% guarantee

    def test_uncalibrated_measure_stays_empty(self):
        mc = {'measures': [{'multiplier': None if i % 2 else 2.0} for i in range(len(posture.NAMES))]}
        hw = halfwidths(np.ones((2, len(posture.NAMES))), mc)
        self.assertTrue(np.isnan(hw[:, 1]).all() and np.allclose(hw[:, 0], 2.0))


class Pipeline(unittest.TestCase):
    def test_fit_evaluate_predict_and_binding(self):
        from safetensors.torch import save_file
        from flash import confidence, measure_confidence
        with tempfile.TemporaryDirectory() as d:
            c = tiny_config(d); c['measure_confidence'] = {'samples': 32}
            torch.manual_seed(0); m = build(c)
            ck = Path(d) / 'checkpoints'; ck.mkdir()
            save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(ck / 'best.safetensors'))
            roles = ('quality_train', 'quality_val', 'calibration_prob', 'calibration_set', 'test')
            data = {r: synthetic_role(d, 40, s) for s, r in enumerate(roles)}
            for r in roles:   # make every labelled point a plausible standing person so measures are defined
                data[r]['xy'][:] = standing_person(40).astype(np.float32) * 0.25 + 10; data[r]['gt'][:, :61] = True
            confidence.train_quality(c, CPU, data); confidence.calibrate(c, CPU, data)
            mc = measure_confidence.fit(c, CPU, data['calibration_prob'])
            self.assertTrue(any(r['multiplier'] is not None for r in mc['measures']))
            self.assertTrue(all(r['multiplier'] is None for r in mc['measures'] if r['measure'].startswith('gpa_')))
            res = measure_confidence.evaluate(c, 'test', CPU, data=data['test'])
            self.assertGreater(res['summary']['measures_with_range'], 0)
            out = confidence.predict_image(c, CPU, Path(d) / data['test']['rel'][0], [10, 10, 70, 100])
            self.assertEqual(len(out['measures']), len(posture.NAMES))
            # A new point calibration must not reuse the old measure ranges.
            cal = confidence.paths(c)['calibration']; cal.write_text(cal.read_text() + ' ')
            with self.assertRaises(SystemExit):
                measure_confidence.evaluate(c, 'test', CPU, data=data['test'])


if __name__ == '__main__':
    unittest.main()
