"""Inspect a student stage without starting work or modifying its files."""
from __future__ import annotations

import os
from pathlib import Path
import re

from pose69train.common import artifact_root, clean, read, workspace

LOCK_MESSAGE = 'Another process owns this workspace operation'


def lock_owner(path):
    """Read the holder of this exact flock when the kernel exposes it."""
    try:
        info = path.stat()
        major, minor = os.major(info.st_dev), os.minor(info.st_dev)
        lines = Path('/proc/locks').read_text(encoding='ascii').splitlines()
        for line in lines:
            parts = line.split()
            if len(parts) < 7 or parts[1] != 'FLOCK' or parts[3] != 'WRITE':
                continue
            device = parts[5].split(':')
            if len(device) != 3:
                continue
            if (int(device[0], 16), int(device[1], 16), int(device[2])) != (major, minor, info.st_ino):
                continue
            pid = int(parts[4])
            if pid <= 0:
                continue
            result = {'pid': pid}
            try:
                args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode('utf-8', 'replace').split('\x00')
            except OSError:
                return result
            if '_worker' in args and '--run-dir' in args:
                pos = args.index('--run-dir') + 1
                if pos < len(args) and args[pos]:
                    result.update(command='training_worker', run=Path(args[pos]).name)
            else:
                entries = {'student_handoff.py', 'teacher_coop.py', 'full_training_check.py', 'train.py', 'prepare_ready_data.py'}
                script = next((Path(a).name for a in args if Path(a).name in entries), None)
                if script:
                    result['command'] = script
            return result
    except (AttributeError, OSError, ValueError):
        pass
    return None


def workspace_lock(config):
    path = workspace(config, 'locks/gpu.lock')
    try:
        with path.open('rb') as handle:
            if os.name == 'nt':
                import msvcrt
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBRLCK, 1)
                except PermissionError:
                    return {'busy': True, 'owner': None}
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {'busy': True, 'owner': lock_owner(path)}
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except FileNotFoundError:
        pass
    except OSError as error:
        return {'busy': None, 'owner': None, 'error': clean(error)}
    return {'busy': False, 'owner': None}


def read_status(path):
    try:
        value = read(path)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def recent_attempt(config, model, stage):
    base = workspace(config, 'runs', model)
    pattern = re.compile(r'(\d{4}-\d{2}-\d{2})_' + re.escape(model + '_' + stage) + r'_(\d+)')
    found = []
    for path in base.glob(f'*_{model}_{stage}_*'):
        match = pattern.fullmatch(path.name)
        if match and path.is_dir() and not path.is_symlink():
            found.append((match[1], int(match[2]), path))
    return max(found)[-1] if found else None


def run_report(path, work):
    if path is None:
        return None
    value = {'id': path.name}
    state = read_status(path / 'state.json').get('state')
    summary = read_status(path / 'summary.json')
    failure = read_status(path / 'failure.json')
    if failure:
        value['state'] = 'failed'
        value['failure'] = {key: clean(failure[key]) for key in ('type', 'message', 'worker_exit_code') if key in failure}
    else:
        value['state'] = summary.get('state') or state or 'no_worker_state'
    log = path / 'process.log'
    if log.is_file():
        value['log'] = log.relative_to(work).as_posix()
    return value


def stage_progress(config, model, stage, expected_epochs, *, inspect_lock=True):
    work = Path(config['workspace'])
    lock = workspace_lock(config) if inspect_lock else {'busy': False, 'owner': None}
    artifact = artifact_root(config, model)
    best_folder = artifact / 'stages' / stage
    best_files = {name: (best_folder / name).is_file() for name in ('best.safetensors', 'best.json')}
    best = read_status(best_folder / 'best.json') if best_files['best.json'] else {}
    resume = artifact / 'resume'
    last = read_status(resume / 'last.json')
    matching = last.get('model') == model and last.get('stage') == stage
    complete_pair = (resume / 'last.pt').is_file() and (resume / 'last.json').is_file()
    pair_exists = (resume / 'last.pt').exists() or (resume / 'last.json').exists()
    recorded_epoch = last.get('epoch') if matching else None
    candidate = (complete_pair and matching and type(recorded_epoch) is int and 0 <= recorded_epoch < expected_epochs
                 and isinstance(last.get('sha256'), str) and bool(re.fullmatch('[0-9a-f]{64}', last['sha256']))
                 and (resume / 'last.pt').stat().st_size == last.get('bytes'))
    if type(recorded_epoch) is int and recorded_epoch > 0 and not all(best_files.values()):
        # A validated epoch should already have produced the best pair. Preserve the remaining state.
        candidate = False
    attempt = run_report(recent_attempt(config, model, stage), work)
    owner = lock['owner'] or {}
    active = owner.get('run')
    if active and re.fullmatch(r'\d{4}-\d{2}-\d{2}_' + re.escape(model + '_' + stage) + r'_\d+', active):
        owner_log = workspace(config, 'runs', model, active, 'process.log')
        if owner_log.is_file():
            owner['log'] = owner_log.relative_to(work).as_posix()
    failure_message = (attempt or {}).get('failure', {}).get('message', '')
    if lock['busy'] is True:
        state, action = 'workspace_busy', 'Follow the lock holder and wait for it to finish before starting another operation.'
    elif lock['busy'] is None:
        state, action = 'lock_unknown', 'Check the workspace lock access before starting a stage.'
    elif all(best_files.values()) and best.get('training_complete') is True:
        state, action = 'ready_for_stage_check', 'Run the stage check to verify the completed outputs and their digests.'
    elif (any(best_files.values()) and (not all(best_files.values()) or not best)) or (matching and complete_pair and not candidate):
        state, action = 'incomplete_artifacts', 'Preserve the artifacts and review the matching checkpoint and validation records.'
    elif candidate:
        state, action = 'resume_candidate', 'Review the last failure, then resume the same command with --resume and its original settings.'
    elif any(best_files.values()) or (pair_exists and (not complete_pair or not last.get('stage') or matching)):
        state, action = 'incomplete_artifacts', 'Preserve the artifacts and review the stage log before starting another attempt.'
    elif failure_message == LOCK_MESSAGE and not pair_exists:
        state, action = 'launch_blocked', 'The last attempt stopped before training. The workspace is idle now. Start the same stage once.'
    elif not attempt and not pair_exists:
        state, action = 'not_started', 'Start this stage after any required parent stage is complete.'
    else:
        state, action = 'review_attempt', 'Read the stage failure or log before starting another attempt.'
    return {'state': state, 'model': model, 'stage': stage, 'workspace': str(work), 'lock': lock,
            'latest_attempt': attempt, 'best': best_files,
            'recovery': {'exists': pair_exists, 'stage': last.get('stage'), 'epochs_completed': recorded_epoch,
                         'optimizer_updates': last.get('global_step') if matching else None, 'candidate': candidate},
            'next_step': action}


def incomplete_message(config, model, stage, epochs, reason):
    value = stage_progress(config, model, stage, epochs, inspect_lock=False)
    attempt = value['latest_attempt'] or {}
    failure = attempt.get('failure', {})
    details = ['Stage ' + model + '/' + stage + ': ' + reason]
    if failure:
        details.append('Training attempt ' + attempt['id'] + ' failed: ' +
                       ' '.join(failure[k] for k in ('type', 'message', 'worker_exit_code') if k in failure))
    if attempt.get('log'):
        details.append('Log in workspace: ' + attempt['log'])
    details.append('Inspect: .venv/bin/python -B cloud/full_training_check.py progress --model ' + model + ' --stage ' + stage)
    return '\n'.join(details)
