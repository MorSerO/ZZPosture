"""Train from the old checkpoint in both versions and compare the resulting state."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from PIL import Image
import torch

BASE = Path(__file__).resolve().parents[1]
RELEASE = BASE / 'release'
RECORD = BASE / '验收记录/epoch_validation_2026-11-18_001'
OLD = RELEASE / 'archive/pose69-training_before_epoch_validation_001.zip'
PATCH = RELEASE / 'pose69-epoch-validation-fix.zip'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run(root, *args, expected=0):
    env = {**os.environ, 'POSE69_ROOT': str(root), 'PYTHONUTF8': '1'}
    result = subprocess.run([sys.executable, '-B', *args], cwd=root, env=env, capture_output=True,
                            encoding='utf-8', text=True, timeout=80)
    if result.returncode != expected:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout + result.stderr


def identical(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


def main():
    parent = BASE / '.cache'
    with tempfile.TemporaryDirectory(prefix='epoch_validation_resume_', dir=parent) as name:
        directory = Path(name).resolve()
        assert directory.is_relative_to(parent.resolve())
        with zipfile.ZipFile(OLD) as archive:
            assert all((directory / member).resolve().is_relative_to(directory) for member in archive.namelist())
            archive.extractall(directory)
        old = directory / 'pose69-training'
        config = read(old / 'full_training_config.json')
        config.update(workspace_limit_gib=1, minimum_free_gib=0, validation_samples=None, test_mode=True)
        config['models']['flash'].update(batch_size=2, grad_accum=2, eval_batch=2)
        config['stages']['pretrain']['epochs'] = 2
        (old / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        rows = []
        for i in range(12):
            image = directory / f'{i}.png'
            Image.new('RGB', (80, 96), (25+i, 80, 120)).save(image)
            rows.append({'sample_id': str(i), 'image_key': str(i), 'group_id': str(i), 'source_family': 'synthetic',
                         'role': 'train' if i < 9 else 'val', 'image_uri': str(image), 'width': 80, 'height': 96,
                         'bbox': [6, 6, 68, 84], 'keypoints': [[20, 20]]*69, 'reference_mask': [True]*69,
                         'reference_type': 'fixture'})
        index_file = directory / 'data.jsonl'
        index_file.write_text('\n'.join(json.dumps(row) for row in rows)+'\n', encoding='utf-8')
        run(old, 'train.py', 'index', '--manifest', str(index_file))
        command = ('train.py', 'pretrain', '--model', 'flash', '--tiny', '--device', 'cpu')
        run(old, *command, '--max-updates', '1')
        checkpoint = Path('work/artifacts/_test/flash/resume/last.pt')
        original = sha(old / checkpoint)
        assert read((old / checkpoint).with_suffix('.json'))['global_step'] == 1
        new = directory / 'replacement'
        shutil.copytree(old, new)
        shutil.copyfile(PATCH, new / PATCH.name)
        sys.path.insert(0, str(old / 'code'))
        from pose69train.common import exclusive
        with exclusive(new / 'work/locks/gpu.lock'):
            inspection = json.loads(run(new, PATCH.name, '--checkpoint'))
            assert inspection['source_supported'] is True
            busy = run(new, PATCH.name, expected=1)
            assert 'Another process owns this workspace operation' in busy
            assert sha(new / checkpoint) == original
        report = run(new, PATCH.name)
        assert 'EPOCH VALIDATION PATCH INSTALLED' in report
        assert sha(new / checkpoint) == original
        refused = run(new, *command, '--resume', '--epochs', '3', expected=1)
        assert 'Resume signature differs' in refused and sha(new / checkpoint) == original
        upgraded = run(new, *command, '--resume')
        assert 'Verified compatible source upgrade at saved optimizer step' in upgraded
        run(old, *command, '--resume')
        before = torch.load(old / checkpoint, map_location='cpu', weights_only=True)
        after = torch.load(new / checkpoint, map_location='cpu', weights_only=True)
        compared = ['student','optimizer','extra','rng','epoch','offset','global_step','supervised_counts','best_score']
        assert all(identical(before[name], after[name]) for name in compared)
        assert after['epoch'] == 2 and after['global_step'] == 6
        pointer = read(new / 'work/latest_flash.json')
        proof = read(new / 'work' / pointer['run'] / 'input_upgrade_resume.json')
        assert proof['checkpoint_step'] == 1
        result = {'date':'2026-11-18','restored_optimizer_step':1,'last_step_both_versions':6,
                  'equal_after_continuation':compared,'original_checkpoint_untouched_by_installer':True,
                  'modified_epochs_refused':True,'busy_install_refused':True,'readonly_preflight_visible_while_busy':True,
                  'patch_sha256':sha(PATCH),'scope':'isolated CPU fixture','platform':os.name}
        (RECORD/('resume_equivalence_'+os.name+'.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result), flush=True)


if __name__=='__main__':
    main()
