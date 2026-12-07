"""Regression tests for exact cached pixels, provenance and input budgets."""
import hashlib
import io
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from pose69train.image_cache import decode_rgb, image_uri_key
from pose69train.storage import Budget, ImageStore
from pose69train.student_io import StudentImageStore, jpeg_without_metadata


def jpeg(progressive=True):
    raw = io.BytesIO()
    rgb = np.random.default_rng(4).integers(0, 256, (80, 96, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[270] = 'optional-header-test-sentinel'
    Image.fromarray(rgb).save(raw, format='JPEG', quality=88, progressive=progressive, exif=exif)
    return raw.getvalue()


class StudentInputTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT.parent / '.cache'
        parent.mkdir(exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(dir=parent, prefix='student_input_')
        self.addCleanup(self.folder.cleanup)
        self.work = Path(self.folder.name).resolve()
        self.assertTrue(self.work.is_relative_to(parent.resolve()))
        self.config = {'workspace': str(self.work), 'workspace_limit_gib': 1, 'minimum_free_gib': 0,
                       'image_cache_gib': .1, 'student_image_ram_mib': 0}
        self.raw = jpeg()
        self.sha = hashlib.sha256(self.raw).hexdigest()
        self.url = 'https://example.invalid/sample.jpg'

    def store(self):
        return StudentImageStore(self.config, lambda *args, **kwargs: None)

    def test_baseline_and_progressive_jpeg_remove_metadata_without_pixel_changes(self):
        for progressive in (False, True):
            raw = jpeg(progressive)
            marker = b'comment-after-scan'
            raw = raw[:-2] + b'\xff\xfe' + (len(marker)+2).to_bytes(2,'big') + marker + raw[-2:]
            compact = jpeg_without_metadata(raw + b'trailing-test-marker')
            self.assertIsNotNone(compact)
            self.assertNotIn(b'optional-header-test-sentinel', compact)
            self.assertNotIn(marker, compact)
            self.assertNotIn(b'trailing-test-marker', compact)
            self.assertEqual(decode_rgb(raw).tobytes(), decode_rgb(compact).tobytes())

    def test_compact_cache_hits_keep_original_identity_and_check_derivative_digest(self):
        for attempt in range(2):
            with self.store() as store, patch.object(store.http, '_fetch', return_value=self.raw) as fetch:
                self.assertEqual(store.get(self.url, self.sha).tobytes(), decode_rgb(self.raw).tobytes())
                self.assertEqual(store.get(self.url, self.sha).tobytes(), decode_rgb(self.raw).tobytes())
                if attempt == 0:
                    self.assertEqual(fetch.call_count, 1)
                    self.assertEqual(store.snapshot()['space_scans'], 1)
                else:
                    fetch.assert_not_called()
                    self.assertEqual(store.snapshot()['space_scans'], 0)
                self.assertEqual(store.budget.origin(image_uri_key(self.url)), self.sha)
                with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                    store.get(self.url, '0'*64)
        saved = next((self.work/'cache/student_images').rglob('*.image'))
        saved.write_bytes(b'corrupt cache')
        with self.store() as store, patch.object(store.http, '_fetch', return_value=self.raw) as fetch:
            self.assertEqual(store.get(self.url, self.sha).tobytes(), decode_rgb(self.raw).tobytes())
            fetch.assert_called_once()
            self.assertEqual(store.snapshot()['cache_rebuilds'], 1)

    def test_old_png_is_reused_and_small_image_budget_does_not_drop_sample(self):
        with patch('urllib.request.urlopen', side_effect=lambda *args, **kwargs: io.BytesIO(self.raw)):
            old = ImageStore(Budget(self.config)).get(self.url, self.sha)
        with self.store() as store, patch.object(store.http, '_fetch', side_effect=AssertionError('already cached')):
            self.assertEqual(store.get(self.url, self.sha).tobytes(), old.tobytes())
            self.assertEqual(store.snapshot()['legacy_cache_hits'], 1)
        self.config['image_cache_gib'] = 1/1024**3
        with self.store() as store, patch.object(store.http, '_fetch', return_value=self.raw):
            self.assertEqual(store.get(self.url + '?cold', self.sha).tobytes(), old.tobytes())
            self.assertEqual(store.snapshot()['cache_bypasses'], 1)

    def test_local_source_changes_still_fail(self):
        source = self.work / 'local.jpg'
        source.write_bytes(self.raw)
        with self.store() as store:
            store.get(str(source), self.sha)
            source.write_bytes(jpeg(False))
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                store.get(str(source), self.sha)

    def test_label_reader_reuses_readonly_connection_and_closes_it(self):
        database=self.work / 'labels.sqlite'
        with sqlite3.connect(database) as db:
            db.execute('CREATE TABLE fixture(number INTEGER)')
        db.close()
        with self.store() as store:
            row_reader = store.label_reader(database)
            self.assertIs(store.label_reader(database), row_reader)
            with self.assertRaisesRegex(sqlite3.OperationalError, 'readonly'):
                row_reader.execute('INSERT INTO fixture VALUES (1)')
        with self.assertRaisesRegex(sqlite3.ProgrammingError, 'closed'):
            row_reader.execute('SELECT * FROM fixture')

    def test_training_cache_churn_preserves_validation_cache(self):
        self.config['image_cache_gib']=2*len(self.raw)/1024**3
        self.config['validation_cache_gib']=.05
        with self.store() as store, patch.object(store.validation_http,'fetch',return_value=self.raw), \
                patch.object(store.http,'_fetch',return_value=self.raw):
            store.get(self.url,self.sha,validation=True,retain_for_epoch=True)
            for number in range(5):
                store.get(self.url+'?train='+str(number),self.sha)
            self.assertGreater(store.snapshot()['cache_evictions'],0)
        with self.store() as store, patch.object(store.validation_http,'fetch',side_effect=AssertionError('cached validation')):
            self.assertEqual(store.get(self.url,self.sha,validation=True,retain_for_epoch=True).tobytes(),decode_rgb(self.raw).tobytes())
            self.assertEqual(store.snapshot()['compact_cache_hits'],1)


if __name__ == '__main__':
    unittest.main()
