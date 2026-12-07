import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from pose_benchmark.data_metrics import MetricAccumulator, evaluate_coco, KEYPOINTS
from pose_benchmark.inference import crop_transform, dark_udp, decode_outputs
from pose_benchmark.download import external_requirements, ensure_external, sha256


class ProtocolTests(unittest.TestCase):
    def test_external_tensor_hashes_cover_data_not_only_graph(self):
        import onnx
        from onnx import helper, numpy_helper, TensorProto
        base = (Path(__file__).resolve().parent / "_temp").resolve()
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(base))
            tensor = numpy_helper.from_array(np.arange(4, dtype=np.float32), name="weights")
            x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
            y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
            graph = helper.make_graph([helper.make_node("Mul", ["x", "weights"], ["y"])], "external", [x], [y], [tensor])
            model = helper.make_model(graph)
            p = root / "model.onnx"
            onnx.save_model(model, str(p), save_as_external_data=True,
                            all_tensors_to_one_file=True, location="weights.bin", size_threshold=0)
            self.assertEqual(external_requirements(p), {"weights.bin": 16})
            spec = {"id": "test", "external_base_url": "https://example.com/weights/"}
            lock = {"sha256": sha256(p)}
            complete = ensure_external(spec, p, lock, root / "lock.json", offline=True)
            self.assertIn("package_sha256", complete)
            raw = bytearray((root / "weights.bin").read_bytes())
            raw[-1] ^= 1
            (root / "weights.bin").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                ensure_external(spec, p, complete, root / "lock.json", offline=True)

    def test_external_tensor_paths_cannot_escape_weight_folder(self):
        import onnx
        from onnx import helper, TensorProto
        base = (Path(__file__).resolve().parent / "_temp").resolve()
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(base))
            tensor = TensorProto(name="unsafe", data_type=TensorProto.FLOAT, dims=[1])
            tensor.data_location = TensorProto.EXTERNAL
            tensor.external_data.add(key="location", value="../escape.bin")
            model = helper.make_model(helper.make_graph([], "unsafe", [], [], [tensor]))
            p = root / "model.onnx"
            p.write_bytes(model.SerializeToString())
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                external_requirements(p)

    def test_crop_maps_box_center_and_edges_without_swapping_axes(self):
        for udp in [False, True]:
            matrix, center, scale = crop_transform([100, 50, 60, 120], [192, 256], udp)
            points = np.array([center, center - scale / 2, center + scale / 2], np.float32)
            mapped = cv2.transform(points[None], matrix)[0]
            extent = np.array([192, 256]) - int(udp)
            np.testing.assert_allclose(mapped, [extent / 2, [0, 0], extent], atol=2e-5)

    def test_udp_recovers_fractional_gaussian_center(self):
        yy, xx = np.mgrid[:64, :48]
        target = np.array([21.35, 31.7])
        heatmap = np.exp(-((xx - target[0]) ** 2 + (yy - target[1]) ** 2) / 8).astype(np.float32)
        coordinates, scores = dark_udp(heatmap[None, None])
        np.testing.assert_allclose(coordinates[0, 0], target, atol=.02)
        self.assertGreater(scores[0, 0], .9)

    def test_simcc_decodes_to_original_coordinates(self):
        sx, sy = np.zeros((1, 17, 384), np.float32), np.zeros((1, 17, 512), np.float32)
        sx[:, :, 192] = 2
        sy[:, :, 256] = 3
        xy, scores = decode_outputs([sx, sy], {"family": "rtmpose", "input_size": [192, 256]},
                                    np.array([300, 400]), np.array([150, 200]))
        np.testing.assert_allclose(xy, np.tile([300, 400], (17, 1)))
        np.testing.assert_allclose(scores, 2)

    def test_perfect_and_wrong_predictions_and_unlabelled_mask(self):
        truth = np.array([[20 + i, 25 + i, 2] for i in range(17)], dtype=float)
        truth[0, 2] = 0
        ann = {"bbox": [0, 0, 100, 100], "area": 10000, "keypoints": truth.ravel().tolist()}
        prediction = truth[:, :2].copy()
        prediction[0] = [-100000, -100000]  # Unlabelled nose must not affect metrics.
        metric = MetricAccumulator()
        metric.add(ann, prediction)
        self.assertEqual(metric.summary()["pck_bboxdiag_005_pct"], 100)
        self.assertEqual(metric.summary()["labelled_keypoints"], 16)
        metric = MetricAccumulator()
        metric.add(ann, prediction + 1000)
        self.assertEqual(metric.summary()["pck_bboxdiag_005_pct"], 0)

    def test_coco_evaluator_oracle(self):
        points = [[20 + i, 30 + i, 2] for i in range(17)]
        ann = {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 80, 120],
               "area": 9600, "iscrowd": 0, "num_keypoints": 17,
               "keypoints": np.array(points).ravel().tolist()}
        subset = {"images": [{"id": 1, "file_name": "test.jpg", "width": 200, "height": 200}],
                  "annotations": [ann], "categories": [{"id": 1, "name": "person", "keypoints": KEYPOINTS}]}
        prediction = {"image_id": 1, "category_id": 1, "keypoints": ann["keypoints"], "score": 1.}
        temp_root = (Path(__file__).resolve().parent / "_temp").resolve()
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            self.assertTrue(Path(directory).resolve().is_relative_to(temp_root))
            scores = evaluate_coco(subset, [prediction], Path(directory) / "coco.txt")
            self.assertAlmostEqual(scores["coco_AP_pct"], 100)


if __name__ == "__main__":
    unittest.main()
