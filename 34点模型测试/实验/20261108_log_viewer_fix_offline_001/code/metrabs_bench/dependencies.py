"""Report all missing requirements before importing any scientific package."""
from __future__ import annotations

import argparse
from importlib import metadata, util
import json
import shlex
import subprocess
import sys

from .io_utils import PROGRAM, new_run, safe_log_line, save_json, sha256, source_snapshot


CORE = (
    ('numpy', 'numpy', '1.26.4'),
    ('Pillow', 'PIL', '13.0.0'),
    ('matplotlib', 'matplotlib', '3.10.3'),
    ('tensorflow', 'tensorflow', '2.21.0'),
)


def inspect_dependencies(gpu=False):
    rows = []
    for package, module, expected in CORE:
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = None
        available = util.find_spec(module) is not None
        state = ('missing' if installed is None or not available else
                 'version_mismatch' if installed != expected else 'present')
        rows.append({'package': package, 'module': module, 'expected': expected,
                     'installed': installed, 'module_found': available, 'state': state})
    cuda_state = 'not_requested'
    if gpu:
        tensorflow = next(r for r in rows if r['package'] == 'tensorflow')
        if tensorflow['state'] != 'present':
            cuda_state = 'pending_tensorflow_installation'
        else:
            # packaging is a dependency of the locked TensorFlow distribution.
            try:
                from packaging.requirements import Requirement
            except ImportError:
                rows.append({'package': 'packaging', 'expected': 'TensorFlow dependency',
                             'installed': None, 'module_found': False, 'state': 'missing'})
                cuda_state = 'metadata_parser_missing'
            else:
                cuda_state = 'checked_from_tensorflow_and_cuda_metadata'
                for text in metadata.requires('tensorflow') or []:
                    req = Requirement(text)
                    if not req.name.lower().startswith('nvidia-'):
                        continue
                    if req.marker is not None and not req.marker.evaluate({'extra': 'and-cuda'}):
                        continue
                    try:
                        installed = metadata.version(req.name)
                    except metadata.PackageNotFoundError:
                        installed = None
                    state = ('missing' if installed is None else
                             'present' if req.specifier.contains(installed) else 'version_mismatch')
                    rows.append({'package': req.name, 'expected': str(req.specifier),
                                 'installed': installed, 'state': state})
    return {'packages': rows, 'issues': [r for r in rows if r['state'] != 'present'],
            'cuda_dependency_check': cuda_state, 'tensorflow_imported': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    run = new_run('dependencies', 'gpu' if args.gpu else 'offline')
    save_json(run/'code_hashes.json', source_snapshot(run/'code'))
    save_json(run/'status.json', {'state': 'running', 'kind': 'dependency_metadata_check'})
    try:
        result = inspect_dependencies(args.gpu)
        result.update(python=sys.executable, python_version=sys.version.split()[0],
                      requirements=str(PROGRAM/'requirements-gpu.txt'),
                      gpu_execution_tested=False)
        print('Dependency interpreter:', sys.executable, flush=True)
        for row in result['packages']:
            print(f"  {row['package']}: {row['state']}; installed={row['installed']}; expected={row['expected']}", flush=True)
        if not result['issues']:
            check = subprocess.run([sys.executable, '-m', 'pip', 'check'],
                                   capture_output=True, text=True, encoding='utf-8', errors='replace')
            result['pip_check'] = {'exit_code': check.returncode,
                                  'output': safe_log_line(check.stdout + check.stderr)}
            if check.returncode:
                result['issues'].append({'package': 'dependency_relationships', 'state': 'pip_check_failed'})
                print(result['pip_check']['output'], flush=True)
        result['state'] = 'failed' if result['issues'] else 'passed'
        save_json(run/'dependencies.json', result)
        save_json(run/'status.json', {'state': 'failed' if result['issues'] else 'complete',
                                     'kind': 'dependency_metadata_check', 'issues': len(result['issues'])})
        print('Dependency record:', run, flush=True)
        if result['issues']:
            print('Install the full requirement file into this interpreter:', flush=True)
            print(shlex.join([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-r',
                              str(PROGRAM/'requirements-gpu.txt')]), flush=True)
            if result['cuda_dependency_check'] == 'pending_tensorflow_installation':
                print('NVIDIA dependencies will be selected by tensorflow[and-cuda]; not yet checked.', flush=True)
            return 1
        print('Dependency metadata passed; real GPU execution is checked next.', flush=True)
        return 0
    except Exception as exc:
        save_json(run/'failure.json', {'error_type': type(exc).__name__, 'message': safe_log_line(str(exc))})
        save_json(run/'status.json', {'state': 'failed', 'kind': 'dependency_metadata_check'})
        raise
    finally:
        save_json(run/'checksums.json', {p.relative_to(run).as_posix(): sha256(p) for p in run.rglob('*')
                                       if p.is_file() and p != run/'checksums.json'})


if __name__ == '__main__':
    raise SystemExit(main())
