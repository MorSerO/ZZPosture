from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrabs_bench.data_metrics import (
    GPA_JOINT_NAMES, GPADataset, PoseSample, DataIntegrityError,
    InvalidPredictionError, IncompleteEvaluationError, MetricAccumulator,
    joint_order_indices, evaluate_pose, similarity_align_no_reflection,
    tight_bbox_xywh,
)


def sample(seed=0, annotation_id=10):
    rng = np.random.default_rng(seed)
    gt3d = rng.normal(0, 100, (34, 3)) + [0, 0, 3000]
    gt2d = rng.integers([0, 0], [60, 80], (34, 2)).astype(float)
    gt2d[:2] = [[0, 0], [60, 80]]
    box = tight_bbox_xywh(gt2d)
    return PoseSample(seed+1, annotation_id, Path('unused.png'), '00', 256, 256,
                      gt2d, gt3d, np.eye(3), box, float(np.linalg.norm(box[2:])))


def png_bytes(width=256, height=256):
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind+payload))
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    pixels = (b'\0' + bytes([30, 40, 50]) * width) * height
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')


def fixture(root, n=2):
    (root/'images').mkdir()
    rows, annotations, items = [], [], []
    rng = np.random.default_rng(9)
    for i in range(n):
        image_id, annotation_id = i+1, i+100
        name = f'images/{i+1:010d}.png'
        content = png_bytes()
        (root/name).write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        xyz = rng.normal(0, 100, (34, 3)) + [0, 0, 2000]
        f, c = np.array([150., 160.]), np.array([128., 128.])
        xy = xyz[:, :2] / xyz[:, 2:3] * f + c
        rows.append({'image_id': image_id, 'annotation_id': annotation_id, 'camera_id': f'{i:02d}',
                     'file_name': name, 'sha256': digest, 'width': 256, 'height': 256,
                     'split': 'official_test', 'source_variant': 'official_cropped',
                     'keypoints_2d': xy.tolist(), 'keypoints_3d_camera': xyz.tolist(),
                     'camera_intrinsics': {'f': f.tolist(), 'c': c.tolist()}})
        annotations.append({'id': annotation_id, 'image_id': image_id, 'istests': True, 'istrains': False,
                            'joint_cams': xyz.T.tolist(), 'joint_imgs': xy.tolist(),
                            'c_f': f.tolist(), 'c_c': c.tolist(), 'f': [9000., 9100.], 'c': [1900., 1000.]})
        items.append({k: rows[-1][k] for k in ['image_id', 'annotation_id', 'camera_id', 'file_name', 'sha256']})
    data = {'variant': 'official_cropped', 'split': 'official_test', 'joint_names': list(GPA_JOINT_NAMES),
            'images': rows, 'source_annotations': annotations}
    (root/'annotations.json').write_text(json.dumps(data), encoding='utf-8')
    (root/'sample_manifest.json').write_text(json.dumps({'images': n, 'items': items}), encoding='utf-8')
    refresh_checks(root)
    return data


def refresh_checks(root):
    checks = {}
    for p in root.rglob('*'):
        if p.is_file() and p.name != 'checksums.json':
            checks[p.relative_to(root).as_posix()] = {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    (root/'checksums.json').write_text(json.dumps(checks), encoding='utf-8')


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = Path(__file__).resolve().parents[1] / '.cache/tests'
        cls.temp_root.mkdir(parents=True, exist_ok=True)

    def test_joint_names_reorder_not_index_guess(self):
        permutation = np.random.default_rng(4).permutation(34)
        native = [(GPA_JOINT_NAMES[i]+'_gpa').encode() for i in permutation]
        order = joint_order_indices(native)
        self.assertTrue(np.array_equal(np.asarray(permutation)[order], np.arange(34)))
        native[0] = b'unknown_point'
        with self.assertRaises(DataIntegrityError):
            joint_order_indices(native)

    def test_explicit_aliases_and_collisions(self):
        names = list(GPA_JOINT_NAMES)
        names[0] = 'custom_root'
        order = joint_order_indices(names, aliases={'custom_root': 'pelv'})
        self.assertTrue(np.array_equal(order, np.arange(34)))
        names[1] = 'second_root'
        with self.assertRaises(DataIntegrityError):
            joint_order_indices(names, aliases={'custom_root': 'pelv', 'second_root': 'pelv'})

    def test_loader_checks_camera_hash_and_fixed_selection(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            root = Path(tmp)
            fixture(root)
            dataset = GPADataset(root, expected_images=2)
            self.assertEqual(len(dataset.samples), 2)
            self.assertEqual(dataset.samples[0].intrinsic[0, 0], 150.)
            self.assertEqual(dataset.select_samples(1)[0].camera_id, '00')
            self.assertTrue(dataset.audit['hashes_checked'])
            with self.assertRaises(DataIntegrityError):
                GPADataset(root)
            image = dataset.samples[0].image_path
            image.write_bytes(image.read_bytes() + b'changed')
            with self.assertRaisesRegex(DataIntegrityError, 'checksum mismatch'):
                GPADataset(root, expected_images=2)

    def test_loader_rejects_wrong_intrinsics_even_if_hashes_refreshed(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            root = Path(tmp)
            data = fixture(root)
            data['images'][0]['camera_intrinsics']['f'][0] += 50
            data['source_annotations'][0]['c_f'][0] += 50
            (root/'annotations.json').write_text(json.dumps(data), encoding='utf-8')
            refresh_checks(root)
            with self.assertRaisesRegex(DataIntegrityError, 'reference disagree'):
                GPADataset(root, expected_images=2)


class MetricTests(unittest.TestCase):
    def test_perfect_predictions(self):
        s = sample()
        r = evaluate_pose(s.gt2d, s.gt3d, s)
        self.assertEqual(r['pck_bboxdiag_005'], 1.)
        self.assertEqual(r['pck3d_150mm'], 1.)
        for key in ['mean_2d_error_px', 'root_relative_mpjpe_mm', 'absolute_mpjpe_mm', 'pa_mpjpe_mm']:
            self.assertAlmostEqual(r[key], 0., places=10)

    def test_pck_boundary_and_bbox_not_input_frame(self):
        s = sample()
        self.assertEqual(s.bbox_diag, 100.)
        pred = s.gt2d.copy()
        pred[2, 0] += 5.
        self.assertEqual(evaluate_pose(pred, s.gt3d, s)['pck_bboxdiag_005'], 1.)
        pred[2, 0] += 1e-5
        r = evaluate_pose(pred, s.gt3d, s)
        self.assertAlmostEqual(r['pck_bboxdiag_005'], 33/34)
        self.assertEqual(r['pck_bboxdiag_010'], 1.)

    def test_translation_separates_absolute_and_root_relative(self):
        s = sample()
        r = evaluate_pose(s.gt2d, s.gt3d + [300, 400, 0], s)
        self.assertAlmostEqual(r['absolute_mpjpe_mm'], 500., places=10)
        self.assertAlmostEqual(r['root_relative_mpjpe_mm'], 0., places=10)
        self.assertAlmostEqual(r['pa_mpjpe_mm'], 0., places=10)

    def test_procrustes_removes_proper_similarity_but_not_reflection(self):
        s = sample()
        angle = .7
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])
        predicted = 1.7 * s.gt3d @ rotation + [300, 20, -800]
        aligned = similarity_align_no_reflection(predicted, s.gt3d)
        self.assertLess(np.linalg.norm(aligned-s.gt3d, axis=1).mean(), 1e-9)
        reflected = s.gt3d * [-1, 1, 1]
        aligned = similarity_align_no_reflection(reflected, s.gt3d)
        self.assertGreater(np.linalg.norm(aligned-s.gt3d, axis=1).mean(), 10.)

    def test_nan_and_missing_results_are_not_silently_averaged(self):
        s = sample()
        accumulator = MetricAccumulator(expected_samples=[s])
        with self.assertRaises(IncompleteEvaluationError):
            accumulator.summary()
        predicted = s.gt3d.copy()
        predicted[1, 0] = np.nan
        with self.assertRaises(InvalidPredictionError):
            accumulator.add(s, s.gt2d, predicted)
        with self.assertRaises(IncompleteEvaluationError):
            accumulator.summary()

    def test_duplicate_and_degenerate_predictions_fail_closed(self):
        s = sample()
        accumulator = MetricAccumulator(expected_samples=[s])
        accumulator.add(s, s.gt2d, s.gt3d)
        self.assertEqual(accumulator.summary()['evaluated_points'], 34)
        self.assertEqual(len(accumulator.per_joint_rows()), 34)
        with self.assertRaises(DataIntegrityError):
            accumulator.add(s, s.gt2d, s.gt3d)
        with self.assertRaises(IncompleteEvaluationError):
            accumulator.summary()
        with self.assertRaises(InvalidPredictionError):
            evaluate_pose(s.gt2d, np.zeros((34, 3)), s)


if __name__ == '__main__':
    unittest.main()
