import unittest
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from make_task import available_targets
from check_pilot import POINTS, check
from make_task import DEFAULT_POINTS


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.samples = [dict(file_name=str(i), width=80, height=100, bbox=[0, 0, 60, 80])
                        for i in range(20)]
        self.manifest = dict(samples=self.samples)

        def export(user, x):
            return dict(annotator=user, coordinate_space="original_pixel_xy",
                        points_def=DEFAULT_POINTS,
                        annotations={str(i): {p: [x, 10] for p in POINTS} for i in range(20)})
        self.a = export("a", 10)
        self.b = export("b", 12)

    def run_check(self):
        return check(self.manifest, self.a, self.b)

    def test_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "0").touch()
            largest = dict(self.samples[0], bbox=[0, 0, 80, 100])
            self.assertEqual(available_targets(self.samples + [largest], folder), [largest])

    def test_duplicate_export(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "sample.sqlite"
            out = Path(folder) / "teacher.json"
            con = sqlite3.connect(db)
            con.executescript("create table t(file_name, teacher, point, x, y);"
                              "insert into t values('x.jpg','a','nose',1,2),('x.jpg','a','nose',2,3);")
            con.close()
            cmd = [sys.executable, "-X", "utf8", str(Path(__file__).with_name("export_teacher_coords.py")),
                   "--db", db, "--sql", "select * from t", "--out", out]
            result = subprocess.run(cmd, capture_output=True, encoding="utf8")
            self.assertIn("重复", result.stderr)
            self.assertFalse(out.exists())
            subprocess.run(cmd[:-3] + ["select * from t limit 1", "--out", out],
                           check=True, capture_output=True)
            self.assertTrue(out.exists())

    def test_thresholds(self):
        for x, status in [(12, "平均差达标"), (14, "需统一口径"), (15, "暂停批量标注")]:
            for row in self.b["annotations"].values():
                for p in POINTS:
                    row[p][0] = x
            report = self.run_check()
            self.assertEqual(report["status"], status)
            self.assertEqual(report["overall"]["n"], 140)

    def test_visibility(self):
        self.a["annotations"]["0"]["nose"] = None
        self.b["annotations"]["0"]["nose"] = None
        self.b["annotations"]["1"]["nose"] = None
        report = self.run_check()
        self.assertEqual(report["both_na"]["nose"], 1)
        self.assertEqual(report["visibility_conflicts"], [["1", "nose", "b"]])
        self.assertEqual(report["overall"]["n"], 138)

    def test_incomplete(self):
        del self.a["annotations"]["0"]["nose"]
        with self.assertRaises(ValueError):
            self.run_check()

    def test_wrong_image_set(self):
        self.samples[0]["file_name"] = "1"
        with self.assertRaises(ValueError):
            self.run_check()

    def test_invalid_coordinates(self):
        for xy in ([80, 2], [1], [float("nan"), 1], [True, 3]):
            self.b["annotations"]["1"]["nose"] = xy
            with self.assertRaises(ValueError):
                self.run_check()

    def test_identity(self):
        self.b["annotator"] = " A "
        with self.assertRaises(ValueError):
            self.run_check()

    def test_copy(self):
        self.b["annotations"] = self.a["annotations"]
        self.assertIn("独立", self.run_check()["status"])

    def test_insufficient(self):
        for row in self.a["annotations"].values():
            row["nose"] = None
        self.assertEqual(self.run_check()["status"], "可比数据不足")


if __name__ == "__main__":
    unittest.main()
