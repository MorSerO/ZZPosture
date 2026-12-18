import unittest
import sys
from pathlib import Path
import numpy as np
from score import angle, delta, bootstrap
from retake import shoulder_check


class ProtocolTests(unittest.TestCase):
    def test_batch_noise_matches_separate_calls(self):
        from run_flash import single_image_widths
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"Flash训练"/"huggingface"))
        try:
            from flash_pose.ranges import raw_halfwidth
        finally:
            sys.path.pop(0)
        rng = np.random.default_rng(42)
        xy = rng.normal(size=(3, 69, 2))*100
        radius = rng.uniform(1, 20, (3, 69))
        radius[:, 61:] = np.nan
        expected = np.concatenate([raw_halfwidth(x[None], r[None], 256, 0)
                                   for x, r in zip(xy, radius)])
        actual = single_image_widths(xy, radius, 256, 0)
        np.testing.assert_allclose(actual, expected, atol=1e-10, equal_nan=True)

    def test_wrap(self):
        self.assertEqual(delta(179, -1), 0)
        self.assertEqual(delta(-89, 89), 2)

    def test_degenerate(self):
        xy = np.zeros((2, 7, 2))
        xy[1, 6] = [1, 1]
        a = angle(xy)
        self.assertTrue(np.isnan(a[0]))
        self.assertAlmostEqual(delta(a[1], 45), 0)

    def test_paired(self):
        diff = np.array([[5., 100.], [5., 5.], [5., 5.]])
        self.assertEqual(bootstrap(np.array([0, 0, 1]), diff, diff == 5), [5, 5])

    def test_input(self):
        self.assertEqual(shoulder_check({})['action'], 'check_input')
        with self.assertRaises(ValueError):
            shoulder_check({}, 0)

    def test_rule(self):
        row = dict(measure='shoulder_line', value=179, halfwidth95=10, unit='deg')
        result = dict(measures=[row])
        self.assertEqual(shoulder_check(result)['value_deg'], -1)
        for width in (None, float('nan'), float('inf'), -1, 0, 10.01):
            row['halfwidth95'] = width
            check = shoulder_check(result)
            self.assertEqual(check['action'], 'retake')
            self.assertNotIn('value_deg', check)

    def test_units(self):
        row = dict(measure='shoulder_line', value=1, halfwidth95=3, unit='ratio')
        self.assertEqual(shoulder_check(dict(measures=[row]))['action'], 'check_input')


if __name__ == '__main__':
    unittest.main()
