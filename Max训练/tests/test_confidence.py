"""Offline checks of the confidence path, on CPU with a tiny model and synthetic images (no real training)."""
import copy, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pose69.common import load_config, write_json
from pose69.evaluate import predict
from pose69.model import build
from pose69.quality import (QualityHead, apply_calibration, fit_radii, fit_temperatures, infer, quality_loss, sigmoid)

CPU = torch.device('cpu')


def tiny_config(work):
    c = load_config()
    c['model'].update(input_hw=[64, 48], dim=64, layers=4, heads=2, head_channels=16, drop_path=0.0)
    c['train'].update(eval_batch=8, workers=0)
    c['quality'].update(epochs=3, batch_people=16, min_reference=5)
    c.update(workspace=str(work), data_dir=str(Path(work) / 'data'), local_images=str(work), gpa_images=str(work), _device='cpu')
    return c


def synthetic_role(folder, n, seed):
    from PIL import Image
    rng = np.random.default_rng(seed); Path(folder).mkdir(parents=True, exist_ok=True)
    rel = []
    for i in range(n):
        name = f'img_{seed}_{i}.png'
        Image.fromarray(rng.integers(0, 255, (120, 90, 3), dtype=np.uint8)).save(Path(folder) / name); rel.append(name)
    xy = rng.uniform(20, 80, (n, 69, 2)).astype(np.float32); gt = rng.random((n, 69)) < 0.6; gt[:, 61:] = False
    return {'ids': np.array([f's{seed}_{i}' for i in range(n)]), 'family': np.zeros(n, np.uint8), 'rel': np.array(rel),
            'size': np.tile([90, 120], (n, 1)), 'bbox': np.tile(np.array([10, 10, 70, 100], np.float32), (n, 1)),
            'xy': xy, 'gt': gt, 'pseudo': np.zeros((n, 69), bool)}


class Pieces(unittest.TestCase):
    def test_infer_features_and_same_coordinates_as_evaluation(self):
        torch.manual_seed(0); c = tiny_config('.'); m = build(c).eval()
        pixels = torch.randint(0, 255, (3, 64, 48, 3), dtype=torch.uint8)
        matrix = torch.eye(3).repeat(3, 1, 1); bbox = torch.tensor([[0, 0, 48, 64]] * 3, dtype=torch.float32)
        for flip in (True, False):
            xy, peak, f = infer(m, pixels, matrix, CPU, flip, 2.0, bbox=bbox, features=True)
            self.assertEqual(tuple(f.shape), (3, 69, 16 + 9)); self.assertTrue(torch.isfinite(f).all())
            xy2, _ = predict(m, pixels, matrix, CPU, flip)
            self.assertTrue(torch.allclose(xy, xy2))

    def test_head_learns_error_from_a_feature(self):
        torch.manual_seed(0); n = 600
        f = torch.randn(n, 69, 12); error = (f[..., 3].abs() * 1.5).clamp(max=5); mask = torch.ones(n, 69, dtype=torch.bool)
        head = QualityHead(12, 64); head.set_normalization(f, mask)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
        first = float(quality_loss(head(f), error, mask))
        for _ in range(300):
            loss = quality_loss(head(f), error, mask); opt.zero_grad(); loss.backward(); opt.step()
        out = head(f)
        self.assertLess(float(loss), first * 0.6)
        self.assertGreater(np.corrcoef(out['mean'].detach().flatten(), error.flatten())[0, 1], 0.8)
        self.assertTrue((out['q95'] >= out['q50']).all())

    def test_conformal_radius_reaches_coverage_on_new_people(self):
        rng = np.random.default_rng(1)
        def draw(n):
            scale = rng.uniform(0.2, 3, (n, 69)); return scale, scale * np.abs(rng.standard_normal((n, 69)))
        q95, err = draw(2000); mask = np.ones_like(err, bool)
        radii = fit_radii(q95, err, mask, 0.95, 100)
        q95b, errb = draw(20000); mult = np.array([r['multiplier'] for r in radii])
        coverage = (errb <= q95b * mult).mean()
        self.assertGreater(coverage, 0.94); self.assertLess(coverage, 0.97)
        few = fit_radii(q95[:50], err[:50], mask[:50], 0.95, 100)
        self.assertTrue(all(r['multiplier'] is None for r in few))

    def test_temperature_fixes_overconfident_logits(self):
        rng = np.random.default_rng(2); true_z = rng.normal(0, 2, (4000, 69))
        y = rng.random((4000, 69)) < sigmoid(true_z)
        error = np.where(y, 0.5, 2.0); mask = np.ones_like(y)
        cal = fit_temperatures(true_z * 3, error, mask, 100)
        self.assertAlmostEqual(cal[0]['temperature'], 3.0, delta=0.4)
        self.assertLess(cal[0]['brier_calibrated'], cal[0]['brier_raw'])

    def test_apply_calibration_leaves_uncalibrated_points_empty(self):
        raw = {k: np.ones((2, 69)) for k in ('mean', 'q50', 'q95', 'logit')}
        cal = {'probability': [{'point': j, 'temperature': 1.0 if j < 61 else None} for j in range(69)],
               'radius': [{'point': j, 'multiplier': 2.0 if j < 61 else None} for j in range(69)]}
        p, r, e = apply_calibration(raw, np.array([[0, 0, 30, 40]] * 2, float), cal, 0.05)
        self.assertTrue(np.isnan(p[:, 61:]).all() and np.isnan(r[:, 61:]).all())
        self.assertAlmostEqual(r[0, 0], 1 * 2.0 * 0.05 * 50)


class Pipeline(unittest.TestCase):
    def test_quality_calibrate_evaluate_predict(self):
        from safetensors.torch import save_file
        from pose69 import confidence
        with tempfile.TemporaryDirectory() as d:
            c = tiny_config(d); torch.manual_seed(0); m = build(c)
            ck = Path(d) / 'checkpoints'; ck.mkdir()
            save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(ck / 'best.safetensors'))
            data = {r: synthetic_role(d, 24, s) for s, r in enumerate(('quality_train', 'quality_val', 'calibration_prob', 'calibration_set', 'test'))}
            info = confidence.train_quality(c, CPU, data)
            self.assertEqual(info['in_dim'], 25)
            cal = confidence.calibrate(c, CPU, data)
            self.assertTrue(all(t['temperature'] is None for t in cal['probability'][61:]))   # GPA8 has no human references
            self.assertTrue(any(t['temperature'] is not None for t in cal['probability'][:61]))
            result = confidence.evaluate_confidence(c, 'test', CPU, data=data['test'])
            self.assertGreater(result['confidence']['all']['points'], 0)
            out = confidence.predict_image(c, CPU, Path(d) / data['test']['rel'][0], [10, 10, 70, 100])
            self.assertEqual(len(out['points']), 69); self.assertIsNone(out['points'][65]['radius95_px'])
            # Other locator weights must not reuse this head or calibration.
            m2 = copy.deepcopy(m); [p.data.add_(0.01) for p in m2.parameters()]
            save_file({k: v.contiguous() for k, v in m2.state_dict().items()}, str(ck / 'best.safetensors'))
            with self.assertRaises(SystemExit):
                confidence.load_all(c, CPU)


if __name__ == '__main__':
    unittest.main()
