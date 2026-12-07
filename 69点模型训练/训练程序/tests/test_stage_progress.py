"""Regression checks for missing stage outputs and safe checkpoint diagnosis."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'cloud')]
import full_training_check as checker
from pose69train.common import artifact_root, exclusive, read, save, sha
from stage_progress import LOCK_MESSAGE, stage_progress


class StageProgressTests(unittest.TestCase):
    def setUp(self):
        self.qa = ROOT.parent / '.cache/stage_progress_tests'
        self.qa.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=self.qa)
        self.work = Path(self.tmp.name).resolve() / 'work'
        self.config = read(ROOT / 'full_training_config.json')
        self.config['workspace'] = str(self.work)
        self.stage = artifact_root(self.config, 'flash') / 'stages/pretrain'
        self.resume = artifact_root(self.config, 'flash') / 'resume'
        self.run = self.work / 'runs/flash/2026-11-18_flash_pretrain_001'

    def tearDown(self):
        assert Path(self.tmp.name).resolve().is_relative_to(self.qa.resolve())
        self.tmp.cleanup()

    def report(self):
        return stage_progress(self.config, 'flash', 'pretrain', 50)

    def recovery(self, epoch, updates):
        self.resume.mkdir(parents=True, exist_ok=True)
        path = self.resume / 'last.pt'
        path.write_bytes(b'test-only checkpoint bytes')
        save(self.resume / 'last.json', {'model': 'flash', 'stage': 'pretrain', 'epoch': epoch, 'global_step': updates,
              'run': self.run.name, 'sha256': sha(path), 'bytes': path.stat().st_size})

    def test_busy_check_does_not_change_lock_bytes(self):
        lock = self.work / 'locks/gpu.lock'
        with exclusive(lock):
            size = lock.stat().st_size
            self.assertEqual(self.report()['state'], 'workspace_busy')
            self.assertEqual(lock.stat().st_size, size)
        self.assertEqual(self.report()['state'], 'not_started')
        self.assertEqual(lock.read_bytes(), b'0')

    def test_blocked_worker_is_reported_before_missing_best(self):
        save(self.run / 'failure.json', {'type': 'RuntimeError', 'message': LOCK_MESSAGE})
        (self.run / 'process.log').write_text('ERROR: RuntimeError ' + LOCK_MESSAGE, encoding='utf-8')
        self.assertEqual(self.report()['state'], 'launch_blocked')
        with self.assertRaisesRegex(ValueError, LOCK_MESSAGE):
            checker.check_stage(self.config, 'flash', 'pretrain')
        self.assertFalse(self.stage.exists())

    def test_check_only_run_does_not_count_as_pretraining(self):
        check = self.work / 'runs/flash/2026-11-18_flash_check_001'
        save(check / 'summary.json', {'state': 'complete'})
        self.assertEqual(self.report()['state'], 'not_started')
        self.assertIsNone(self.report()['latest_attempt'])

    def test_mid_epoch_checkpoint_can_exist_before_any_best(self):
        self.recovery(epoch=0, updates=3)
        output = self.report()
        self.assertEqual(output['state'], 'resume_candidate')
        self.assertEqual(output['recovery']['optimizer_updates'], 3)
        with self.assertRaisesRegex(ValueError, 'written after stage validation'):
            checker.check_stage(self.config, 'flash', 'pretrain')
        self.assertFalse(self.stage.exists())

    def test_partial_best_or_finished_last_does_not_offer_blind_resume(self):
        self.recovery(epoch=1, updates=5180)
        self.assertEqual(self.report()['state'], 'incomplete_artifacts')
        self.recovery(epoch=0, updates=3)
        self.stage.mkdir(parents=True)
        (self.stage / 'best.safetensors').write_bytes(b'weights without their metadata')
        self.assertEqual(self.report()['state'], 'incomplete_artifacts')
        self.recovery(epoch=50, updates=259000)
        self.assertEqual(self.report()['state'], 'incomplete_artifacts')

    def test_finished_stage_keeps_all_digest_checks(self):
        self.recovery(epoch=50, updates=50)
        self.stage.mkdir(parents=True)
        best = self.stage / 'best.safetensors'
        best.write_bytes(b'test-only best weights')
        save(self.stage / 'best.json', {'training_complete': True, 'model': 'flash', 'stage': 'pretrain',
             'model_parameters': checker.PARAMETERS['flash'], 'input_hw': checker.INPUTS['flash'],
             'dataset_fingerprint': 'fixture', 'weights_sha256': sha(best)})
        save(self.run / 'summary.json', {'state': 'complete', 'epoch': 50, 'step': 50})
        save(self.run / 'request.json', {'config': {'validation_samples': None}, 'args': {'device': 'cuda'}})
        save(self.run / 'run.json', {'dataset_fingerprint': 'fixture', 'params': {'epochs': 50, 'batch_size': 8, 'grad_accum': 8}})

        class FixtureIndex:
            fingerprint = 'fixture'

            def count(self, *args):
                return 64

            def close(self):
                pass

        with patch.object(checker, 'Index', return_value=FixtureIndex()):
            self.assertEqual(checker.check_stage(self.config, 'flash', 'pretrain')['state'], 'complete')
            best.write_bytes(b'unrelated bytes')
            with self.assertRaisesRegex(ValueError, 'Best weight checksum failed'):
                checker.check_stage(self.config, 'flash', 'pretrain')


if __name__ == '__main__':
    unittest.main()
