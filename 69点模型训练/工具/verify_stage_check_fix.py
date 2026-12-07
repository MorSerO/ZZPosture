"""Exercise the real blocked launcher, ZIP update and Bash short-circuit on Linux."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile

BASE = Path(__file__).resolve().parents[1]
AUDIT = BASE / '验收记录/stage_check_2026-11-18_001'
ARCHIVE = BASE / 'release/archive/pose69-training_before_stage_check_001.zip'
PATCH = BASE / 'release/pose69-stage-check-fix.zip'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, env, *args):
    return subprocess.run(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', timeout=30)


def verify_kernel_owner(root, env, holder_code):
    """Check the PID path on the Linux filesystem as well as the workspace mount."""
    with tempfile.TemporaryDirectory(prefix='pose69_stage_lock_') as name:
        scratch = Path(name).resolve()
        assert scratch.is_relative_to(Path(tempfile.gettempdir()).resolve())
        holder = subprocess.Popen([sys.executable, '-B', '-c', holder_code], cwd=scratch, env=env,
                                  text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            assert holder.stdout.readline().strip() == 'held'
            program = ('from stage_progress import workspace_lock\nimport json,sys\n'
                       "print(json.dumps(workspace_lock({'workspace':sys.argv[1]})))\n")
            inspected = run(root, {**env, 'PYTHONPATH': str(root / 'cloud') + os.pathsep + env['PYTHONPATH']},
                            sys.executable, '-B', '-c', program, str(scratch / 'work'))
            assert inspected.returncode == 0, inspected.stdout
            lock = json.loads(inspected.stdout)
            assert lock['busy'] is True and lock['owner']['pid'] == holder.pid, lock
        finally:
            holder.stdin.close()
            holder.wait(timeout=15)
            holder.stdout.close()
    return True


def main():
    assert os.name == 'posix', 'Use a Linux interpreter for the real lock-owner and Bash tests.'
    parent = BASE / '.cache'
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='stage_check_fix_', dir=parent) as name:
        folder = Path(name).resolve()
        assert folder.is_relative_to(parent.resolve())
        with zipfile.ZipFile(ARCHIVE) as archive:
            assert all((folder / path).resolve().is_relative_to(folder) for path in archive.namelist())
            archive.extractall(folder)
        root = folder / 'pose69-training'
        (root / 'config.json').write_bytes((root / 'full_training_config.json').read_bytes())
        shell = root / '.venv/bin/python'
        shell.parent.mkdir(parents=True)
        shell.write_text('#!/usr/bin/env bash\nexec ' + shlex.quote(sys.executable) + ' "$@"\n', encoding='utf-8')
        shell.chmod(0o755)
        shutil.copyfile(PATCH, root / PATCH.name)
        env = {**os.environ, 'POSE69_ROOT': str(root), 'PYTHONUTF8': '1', 'PYTHONPATH': str(root / 'code')}
        marker = root / 'work/artifacts/max/resume/last.pt'
        marker.parent.mkdir(parents=True)
        marker.write_bytes(b'fixture for detecting accidental checkpoint replacement')
        tracked = sorted((root / 'code').rglob('*.py')) + [root / 'config.json', marker]
        before = {path: sha(path) for path in tracked}
        active = root / 'work/runs/flash/2026-11-17_flash_pretrain_001'
        active.mkdir(parents=True)
        (active / 'process.log').write_text('fixture active run log\n', encoding='utf-8')
        holder_code = ('from pathlib import Path\nimport sys\nfrom pose69train.common import exclusive\n'
                       "with exclusive(Path('work/locks/gpu.lock')):\n print('held', flush=True)\n sys.stdin.readline()\n")
        holder = subprocess.Popen([sys.executable, '-B', '-c', holder_code, '_worker', '--run-dir', str(active)],
                                  cwd=root, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        checker = ('cloud/full_training_check.py', '--model', 'flash', '--stage', 'pretrain')
        try:
            assert holder.stdout.readline().strip() == 'held'
            install = run(root, env, sys.executable, '-B', PATCH.name)
            assert install.returncode == 0 and 'PATCH INSTALLED' in install.stdout, install.stdout
            manual = (root / 'docs/FULL_TRAINING_MANUAL.md').read_text(encoding='utf-8')
            block = re.search(r'```bash\n(bash run_stage.sh flash pretrain --epochs 50 &&\n[^\n]+)\n```', manual)[1]
            stopped = run(root, env, 'bash', '-c', block)
            assert stopped.returncode == 1 and 'Another process owns this workspace operation' in stopped.stdout, stopped.stdout
            assert 'FULL CHECK FAILED' not in stopped.stdout, stopped.stdout
            running_check = run(root, env, sys.executable, '-B', *checker, 'stage')
            assert running_check.returncode == 1 and 'workspace is busy' in running_check.stdout, running_check.stdout
            status = run(root, env, sys.executable, '-B', *checker, 'progress')
            assert status.returncode == 0, status.stdout
            active_report = json.loads(status.stdout)
            assert active_report['state'] == 'workspace_busy' and active_report['latest_attempt']['state'] == 'failed'
            owner = active_report['lock']['owner']
            if owner is not None:
                assert owner['pid'] == holder.pid and owner['run'] == active.name
                assert owner['log'] == (active / 'process.log').relative_to(root / 'work').as_posix()
            assert not (root / 'work/artifacts/flash/stages/pretrain/best.json').exists()
        finally:
            holder.stdin.close()
            holder.wait(timeout=15)
            holder.stdout.close()
        status = run(root, env, sys.executable, '-B', *checker, 'progress')
        assert status.returncode == 0, status.stdout
        idle_report = json.loads(status.stdout)
        # The unrelated max checkpoint must not interfere with an idle flash workspace.
        assert idle_report['state'] == 'launch_blocked' and idle_report['lock']['busy'] is False
        incomplete = run(root, env, sys.executable, '-B', *checker, 'stage')
        assert incomplete.returncode == 1 and 'Another process owns this workspace operation' in incomplete.stdout, incomplete.stdout
        assert 'Errno 2' not in incomplete.stdout
        no_changes = run(root, env, sys.executable, '-B', PATCH.name)
        assert no_changes.returncode == 0 and 'ALREADY INSTALLED' in no_changes.stdout
        assert before == {path: sha(path) for path in tracked}
        blocks = re.findall(r'```bash\n(.*?)```', manual, flags=re.S)
        syntax = run(root, env, 'bash', '-n', '-c', '\n'.join(blocks))
        assert syntax.returncode == 0, syntax.stdout
        owner_on_linux = verify_kernel_owner(root, env, holder_code)
        summary = {'date': '2026-11-18', 'passed': True, 'installed_while_workspace_locked': True,
                   'original_launcher_error_preserved': True, 'bash_did_not_start_failed_postcheck': True,
                   'busy_state': active_report['state'], 'idle_state': idle_report['state'],
                   'kernel_lock_owner_visible_on_workspace_mount': owner is not None,
                   'kernel_lock_owner_verified_on_linux_filesystem': owner_on_linux,
                   'runtime_sources_and_fixture_checkpoint_unchanged': True,
                   'bash_blocks_checked': len(blocks), 'patch_sha256': sha(PATCH), 'cloud_accessed': False}
        (AUDIT / 'linux_rehearsal.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        if owner is None:
            print('Linux reported the exact busy lock. This filesystem did not expose its PID in /proc/locks.')
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
