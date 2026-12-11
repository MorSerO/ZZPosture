"""Offline checks: python -m unittest discover -s tests -v   (run from the Flash训练 folder)."""
import math, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pose69.codec import decode, flip_heatmaps, from_heatmap, gaussian_targets, heatmap_loss, to_heatmap
from pose69.common import GROUPS, load_config
from pose69.dataset import FLIP, Crops, EpochSampler, crop_matrix
from pose69.model import PoseViT, load_mae, param_groups, sincos_2d


def tiny():
    return PoseViT(input_hw=(64, 48), patch=16, dim=64, layers=4, heads=2, drop_path=0.1, head_channels=16)


class Codec(unittest.TestCase):
    def test_decode_recovers_subpixel_target(self):
        pts = torch.tensor([[[20.3, 20.7], [33.9, 15.2], [150.4, 70.6], [260.2, 360.9]]])
        heat_hw = (96, 72)
        target, w = gaussian_targets(pts, torch.ones(1, 4), (384, 288), heat_hw, 2.0)
        xy, _ = decode(target, 2.0)
        back = from_heatmap(xy, (384, 288), heat_hw)
        err = (back - pts).abs().max().item()
        self.assertLess(err, 0.25, err)   # 0.25 input pixels = 1/16 heatmap cell
        edge, _ = gaussian_targets(torch.tensor([[[33.9, 3.2]]]), torch.ones(1, 1), (384, 288), heat_hw, 2.0)
        self.assertLess((from_heatmap(decode(edge, 2.0)[0], (384, 288), heat_hw) - torch.tensor([33.9, 3.2])).abs().max().item(), 2.0)   # within half a heatmap cell

    def test_round_trip_scale(self):
        p = torch.tensor([[[287.0, 383.0], [0.0, 0.0]]])
        self.assertTrue(torch.allclose(from_heatmap(to_heatmap(p, (384, 288), (96, 72)), (384, 288), (96, 72)), p))

    def test_outside_points_are_not_supervised(self):
        _, w = gaussian_targets(torch.tensor([[[-5.0, 10.0], [10.0, 10.0]]]), torch.ones(1, 2), (64, 48), (16, 12), 2.0)
        self.assertEqual(w.tolist(), [[0.0, 1.0]])

    def test_flip_heatmaps_match_flipped_points(self):
        pts = torch.zeros(1, 69, 2); pts[..., 0] = torch.linspace(10, 270, 69); pts[..., 1] = torch.linspace(20, 360, 69)
        heat, _ = gaussian_targets(pts, torch.ones(1, 69), (384, 288), (96, 72), 2.0)
        flipped_pts = pts.clone(); flipped_pts[..., 0] = 287 - pts[..., 0]; flipped_pts = flipped_pts[:, FLIP]
        heat_f, _ = gaussian_targets(flipped_pts, torch.ones(1, 69), (384, 288), (96, 72), 2.0)
        self.assertLess((flip_heatmaps(heat_f, torch.as_tensor(FLIP)) - heat).abs().max().item(), 1e-5)

    def test_loss_groups(self):
        pred = torch.zeros(2, 69, 4, 4); tgt = torch.ones(2, 69, 4, 4); w = torch.zeros(2, 69); w[:, :17] = 1
        self.assertAlmostEqual(heatmap_loss(pred, tgt, w, GROUPS).item(), 1.0)


class Model(unittest.TestCase):
    def test_shapes_and_full_size_parameters(self):
        m = tiny(); out = m(torch.randn(2, 3, 64, 48))
        self.assertEqual(tuple(out.shape), (2, 69, 16, 12))
        with torch.device('meta'):
            full = PoseViT()
        n = sum(p.numel() for p in full.parameters())
        self.assertTrue(85_000_000 < n < 95_000_000, n)

    def test_position_embedding_matches_mae_layout(self):
        # Square case of MAE's get_2d_sincos_pos_embed, written out independently.
        d, g = 16, 3
        omega = 1 / 10000 ** (np.arange(d // 4) / (d / 4))
        rows = []
        for h in range(g):
            for w in range(g):
                ew = np.concatenate([np.sin(w * omega), np.cos(w * omega)])
                eh = np.concatenate([np.sin(h * omega), np.cos(h * omega)])
                rows.append(np.concatenate([ew, eh]))
        self.assertTrue(np.allclose(sincos_2d(g, g, d).numpy(), np.array(rows), atol=1e-6))

    def test_mae_load_and_reject_mismatch(self):
        m = tiny(); state = {k: torch.randn_like(v) for k, v in m.state_dict().items() if k.startswith(('patch_embed.', 'blocks.', 'norm.'))}
        state['cls_token'] = torch.zeros(1, 1, 64); state['decoder_embed.weight'] = torch.zeros(1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mae.pth'; torch.save({'model': state}, path)
            info = load_mae(m, path)
            self.assertEqual(info['tensors'], len([k for k in state if not k.startswith(('cls', 'decoder'))]))
            self.assertTrue(torch.equal(m.blocks[3].mlp.fc2.weight, state['blocks.3.mlp.fc2.weight']))
            state['blocks.0.attn.qkv.weight'] = torch.zeros(10, 10); torch.save({'model': state}, path)
            with self.assertRaises(ValueError):
                load_mae(tiny(), path)

    def test_layer_decay(self):
        m = tiny(); groups = param_groups(m, 1.0, 0.1, 0.5)
        scales = {round(g['lr_scale'], 6) for g in groups}
        self.assertIn(1.0, scales); self.assertIn(round(0.5 ** 5, 6), scales)   # head and patch embedding
        nd = [g for g in groups if g['weight_decay'] == 0]
        self.assertTrue(all(p.ndim == 1 or p.shape == m.pos_embed.shape for g in nd for p in g['params']))


class Data(unittest.TestCase):
    def test_crop_matrix_centers_box(self):
        m = crop_matrix([100, 200], [75, 100], (384, 288))
        self.assertTrue(np.allclose(m @ [100, 200, 1], [143.5, 191.5, 1]))
        mf = crop_matrix([100, 200], [75, 100], (384, 288), flip=True)
        self.assertTrue(np.allclose(mf @ [100 - 10, 200, 1], [143.5 + 10 * 287 / 75, 191.5, 1]))

    def test_sampler_resumes_exactly(self):
        full = list(EpochSampler(50, 3, 2)); part = list(EpochSampler(50, 3, 2, start=17))
        self.assertEqual(full[17:], part); self.assertNotEqual(full, list(EpochSampler(50, 3, 3)))

    def test_crop_points_follow_pixels(self):
        """A bright dot drawn in the image must land on the transformed label in the crop."""
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            img = np.zeros((300, 400, 3), np.uint8); img[148:153, 218:223] = 255
            Image.fromarray(img).save(Path(d) / 'a.png')
            config = load_config(); config = {**config, 'local_images': d, 'gpa_images': d, 'augment': {**config['augment'], 'erase_prob': 0}}
            xy = np.zeros((1, 69, 2), np.float32); xy[0, 0] = (220, 150)
            gt = np.zeros((1, 69), bool); gt[0, 0] = True
            data = {'ids': np.array(['x']), 'family': np.zeros(1, np.uint8), 'rel': np.array(['a.png']), 'size': np.array([[400, 300]]),
                    'bbox': np.array([[150, 50, 150, 220]], np.float32), 'xy': xy, 'gt': gt, 'pseudo': np.zeros((1, 69), bool)}
            for train in (False, True):
                ds = Crops(config, 'x', train=train, data=data)
                for epoch in range(6):
                    item = ds[epoch * (1 << 32)]
                    p = item['points'].numpy(); px = item['pixels'].numpy().max(-1)
                    j = int(np.argmax(item['weights'].numpy()))   # flipped samples move the nose label? nose maps to itself
                    x, y = p[j]
                    if 2 <= x < 286 and 2 <= y < 382 and not train:
                        self.assertGreater(px[int(round(y)), int(round(x))], 100)
                    if train and 2 <= x < 286 and 2 <= y < 382:
                        self.assertGreater(px[int(round(y)) - 1:int(round(y)) + 2, int(round(x)) - 1:int(round(x)) + 2].max(), 60)


if __name__ == '__main__':
    unittest.main()


class ResumeSignature(unittest.TestCase):
    def test_epochs_may_change_and_old_checkpoints_still_match(self):
        import copy, json
        from pose69.common import digest
        from pose69.train import signature
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'build.json').write_text(json.dumps({'index_fingerprint': 'a', 'teacher_runs_digest': 'b',
                                                            'teacher_plan_sha256': 'c', 'gating': 'd'}))
            config = load_config(); config['data_dir'] = d; config['train']['epochs'] = 12
            # the form used before the epoch count was allowed to change
            free = ('workers', 'log_every_steps', 'save_every_minutes', 'eval_batch', 'compile', 'checkpointing')
            t = {k: v for k, v in config['train'].items() if k not in free}
            old = digest({'model': config['model'], 'labels': config['labels'], 'augment': config['augment'], 'train': t,
                          'seed': config['seed'], 'data': {'index_fingerprint': 'a', 'teacher_runs_digest': 'b',
                                                           'teacher_plan_sha256': 'c', 'gating': 'd'},
                          'mae': config['mae_checkpoint_sha256']})
            self.assertEqual(signature(config, legacy_epochs=12), old)
            longer = copy.deepcopy(config); longer['train']['epochs'] = 30
            self.assertEqual(signature(longer), signature(config))
            self.assertNotEqual(signature(longer, legacy_epochs=30), old)
            other = copy.deepcopy(config); other['train']['lr'] *= 2
            self.assertNotEqual(signature(other), signature(config))
