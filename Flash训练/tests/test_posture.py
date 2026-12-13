"""Offline checks of the posture measures and the measure-loss fine-tuning stage (CPU, tiny model, synthetic data)."""
import math, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
torch.set_num_threads(2)
from flash import posture
from flash.codec import gaussian_targets
from flash.common import load_config

IDX = posture._IDS
CFG = {'angle_scale_deg': 5, 'ratio_scale': 0.05, 'min_segment_px': 8, 'window': 6}


def body(seed=0):
    """A plausible upright person in crop pixels with every point labelled."""
    rng = np.random.default_rng(seed); xy = np.zeros((69, 2))
    base = {'C0': (144, 60), 'C1': (138, 55), 'C2': (150, 55), 'C3': (130, 60), 'C4': (158, 60), 'C5': (115, 100), 'C6': (173, 102),
            'C7': (105, 150), 'C8': (183, 150), 'C9': (100, 195), 'C10': (188, 195), 'C11': (125, 200), 'C12': (163, 201),
            'C13': (122, 270), 'C14': (166, 270), 'C15': (120, 340), 'C16': (168, 340), 'W17': (110, 360), 'W18': (100, 358),
            'W19': (124, 352), 'W20': (178, 360), 'W21': (188, 358), 'W22': (164, 352)}
    for k, v in base.items():
        xy[IDX[k]] = v
    for j in range(23, 61):
        xy[j] = (125 + (j - 23) * 1.0, 40 + ((j * 7) % 30))
    xy[IDX['F36']] = (132, 50); xy[IDX['F45']] = (156, 51); xy[IDX['F30']] = (145, 62); xy[IDX['F8']] = (146, 80)
    xy[IDX['F48']] = (138, 70); xy[IDX['F54']] = (152, 70)
    for k, y in zip(['G0', 'G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7'], [200, 180, 160, 140, 120, 100, 70, 40]):
        xy[IDX[k]] = (144, y)
    return torch.tensor(xy + rng.normal(0, 0.5, xy.shape))


def transform(xy, angle_deg, scale, shift):
    t = math.radians(angle_deg); r = torch.tensor([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], dtype=xy.dtype)
    return xy @ r.T * scale + torch.tensor(shift, dtype=xy.dtype)


class Measures(unittest.TestCase):
    def test_known_values(self):
        xy = torch.zeros(69, 2, dtype=torch.float64)
        xy[IDX['C5']] = torch.tensor([0., 0.]); xy[IDX['C6']] = torch.tensor([10., 10 * math.tan(math.radians(10))])
        xy[IDX['C11']] = torch.tensor([0., 0.]); xy[IDX['C13']] = torch.tensor([0., 10.]); xy[IDX['C15']] = torch.tensor([10., 10.])
        m = dict(zip(posture.NAMES, posture.compute(xy).tolist()))
        self.assertAlmostEqual(math.degrees(m['shoulder_line']), 10, places=6)
        self.assertAlmostEqual(math.degrees(m['knee_left']), 90, places=6)

    def test_new_kinds_known_values(self):
        xy = torch.zeros(69, 2, dtype=torch.float64)
        def put(i, x, y): xy[IDX[i]] = torch.tensor([float(x), float(y)])
        # symmetric face: eye corners, jaw pairs, nose base mirrored about x = 0
        put('F36', -20, 0); put('F45', 20, 0); put('F39', -8, 0); put('F42', 8, 0)
        put('F0', -30, 10); put('F16', 30, 10); put('F4', -25, 30); put('F12', 25, 30); put('F8', 0, 45)
        put('F31', -6, 20); put('F33', 0, 21); put('F35', 6, 20)
        # straight GPA chain on x = 0, legs: left chain longer than right
        for k, y in zip(['G0', 'G1', 'G2', 'G3', 'G4', 'G5'], [100, 80, 60, 40, 20, 0]):
            put(k, 0, y)
        put('C11', -10, 100); put('C13', -10, 150); put('C15', -10, 200)
        put('C12', 10, 100); put('C14', 10, 140); put('C16', 10, 180)
        put('C5', -20, 0); put('C6', 20, 0)
        m = dict(zip(posture.NAMES, posture.compute(xy).tolist()))
        self.assertAlmostEqual(m['jaw_mirror_diff'], 0, places=9)
        self.assertAlmostEqual(m['nose_width_balance'], 0, places=9)
        self.assertAlmostEqual(m['eye_width_ratio'], 1, places=9)
        self.assertAlmostEqual(m['gpa_midline_offset'], 0, places=9); self.assertAlmostEqual(m['gpa_polyline_bend'], 0, places=9)
        self.assertAlmostEqual(m['leg_length_diff'], (100 - 80) / 90, places=9)
        self.assertAlmostEqual(m['trunk_shift'], 0, places=9)
        self.assertAlmostEqual(m['knee_offset_left'], 0, places=9)
        xy[IDX['G2']] += torch.tensor([10., 0.]); xy[IDX['F16']] += torch.tensor([4., 0.])
        m2 = dict(zip(posture.NAMES, posture.compute(xy).tolist()))
        self.assertAlmostEqual(abs(m2['gpa_midline_max_offset']), 0.1, places=9)
        self.assertGreater(m2['gpa_polyline_bend'], 0)
        self.assertAlmostEqual(m2['jaw_mirror_diff'], (4 / 2) / 40, places=9)
        self.assertFalse(posture.TRAIN_MASK[posture.NAMES.index('gpa_midline_max_offset')])

    def test_differences_are_unchanged_by_crop_rotation_scale_shift(self):
        a, b = body(0), body(1)
        d0 = posture.difference(posture.compute(a), posture.compute(b))
        d1 = posture.difference(posture.compute(transform(a, 37, 1.8, (20, -5))), posture.compute(transform(b, 37, 1.8, (20, -5))))
        self.assertLess((d0 - d1).abs().max().item(), 1e-9)

    def test_wrap_around(self):
        names = posture.NAMES
        pred = torch.zeros(len(names), dtype=torch.float64); target = torch.zeros(len(names), dtype=torch.float64)
        i = names.index('shoulder_line'); pred[i] = math.radians(179); target[i] = math.radians(1)
        j = names.index('trunk_axis'); pred[j] = math.radians(179); target[j] = math.radians(-179)
        d = posture.difference(pred, target)
        self.assertAlmostEqual(math.degrees(d[i].item()), -2, places=6)
        self.assertAlmostEqual(math.degrees(d[j].item()), -2, places=6)

    def test_validity(self):
        xy = body(0); w = torch.ones(69, dtype=torch.float64)
        mask, _ = posture.valid(xy, w, 8)
        self.assertTrue(mask.all())
        w[IDX['C13']] = 0; mask, _ = posture.valid(xy, w, 8)
        self.assertFalse(mask[posture.NAMES.index('knee_left')]); self.assertTrue(mask[posture.NAMES.index('knee_right')])
        short = xy.clone(); short[IDX['F45']] = short[IDX['F36']] + 2; mask, _ = posture.valid(short, torch.ones(69, dtype=torch.float64), 8)
        self.assertFalse(mask[posture.NAMES.index('eye_line')])


class Loss(unittest.TestCase):
    def test_soft_coordinates_and_gradient(self):
        pts = torch.tensor([[[30.3, 40.7], [10.0, 20.0]]])
        heat, _ = gaussian_targets(pts, torch.ones(1, 2), (96, 72), (96, 72), 2.0)
        heat.requires_grad_(True)
        xy = posture.soft_coordinates(heat, 6)
        self.assertLess((xy - pts).abs().max().item(), 0.02)
        xy.sum().backward(); self.assertGreater(heat.grad.abs().sum().item(), 0)

    def test_metric_loss_zero_when_equal_and_pulls_prediction_back(self):
        target = body(0).float()[None]; w = torch.ones(1, 69)
        zero, count = posture.metric_loss(target.clone(), target, w, CFG)
        mask, _ = posture.valid(target, w, CFG['min_segment_px'])
        self.assertAlmostEqual(zero.item(), 0, places=6); self.assertEqual(count, int((mask & posture.TRAIN_MASK).sum()))
        self.assertGreater(count, 30)
        pred = target.clone(); pred[0, IDX['C6'], 1] += 15
        pred.requires_grad_(True); loss, _ = posture.metric_loss(pred, target, w, CFG)
        loss.backward()
        self.assertGreater(loss.item(), 0)
        self.assertGreater(pred.grad[0, IDX['C6'], 1].item(), 0)   # shoulder was moved down (+y); descent moves it back up


class Stage(unittest.TestCase):
    def test_control_and_metric_runs_and_comparison(self):
        from safetensors.torch import save_file
        from flash import metric_tune
        from flash.model import build
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            c = load_config()
            c['model'].update(input_hw=[64, 48], dim=64, layers=4, heads=2, head_channels=16, drop_path=0.0)
            c['train'].update(batch_size=4, grad_accum=1, eval_batch=8, workers=0, compile=False, log_every_steps=2, eval_flip=False)
            c['metric_tune'].update(epochs=1, warmup_steps=2, min_segment_px=2)
            c.update(workspace=d, data_dir=str(Path(d) / 'data'), local_images=d, gpa_images=d, _device='cpu')
            (Path(d) / 'data').mkdir()
            rng = np.random.default_rng(0)
            for role, n in (('train', 12), ('val', 8)):
                rel = []
                for i in range(n):
                    Image.fromarray(rng.integers(0, 255, (120, 90, 3), dtype=np.uint8)).save(Path(d) / f'{role}{i}.png'); rel.append(f'{role}{i}.png')
                xy = (body(i).numpy() * 0.3).astype(np.float32)
                np.savez(Path(d) / 'data' / f'{role}.npz', ids=np.array([f'{role}{i}' for i in range(n)]), family=np.zeros(n, np.uint8),
                         rel=np.array(rel), size=np.tile([90, 120], (n, 1)), bbox=np.tile(np.array([5, 5, 80, 110], np.float32), (n, 1)),
                         xy=np.tile(xy, (n, 1, 1)), gt=np.ones((n, 69), bool), pseudo=np.zeros((n, 69), bool))
            from flash.common import write_json
            write_json(Path(d) / 'data' / 'build.json', {'index_fingerprint': 'x', 'teacher_runs_digest': 'x', 'teacher_plan_sha256': 'x', 'gating': {}})
            (Path(d) / 'checkpoints').mkdir(); torch.manual_seed(0)
            save_file({k: v.contiguous() for k, v in build(c).state_dict().items()}, str(Path(d) / 'checkpoints' / 'best.safetensors'))
            r0 = metric_tune.run(c, 'control', 0.0); r1 = metric_tune.run(c, 'metric', 0.001)
            self.assertFalse(r0['stopped']); self.assertFalse(r1['stopped'])
            with self.assertRaises(SystemExit):
                metric_tune.run(c, 'metric', 0.001)            # existing run is not overwritten
            table, differences = metric_tune.compare_runs(c, 'val', torch.device('cpu'))
            self.assertEqual(set(table), {'main_best', 'control', 'metric'})
            self.assertEqual(set(table['metric']['measures']), set(posture.NAMES))
            self.assertIn('pck05_body17', differences['metric']['control'])


if __name__ == '__main__':
    unittest.main()
