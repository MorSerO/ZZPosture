"""Recheck the delivered offline evidence without importing TensorFlow."""
from __future__ import annotations

import ast
from datetime import date
import hashlib
import json
from pathlib import Path
import re


EXPERIMENT = Path(__file__).resolve().parents[1]
PROJECT = EXPERIMENT.parent
OUTPUT = EXPERIMENT / '文档/MeTRAbs程序交付核验.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def latest_completed(base, pattern, status_file):
    candidates = sorted(p for p in base.glob(pattern) if p.is_dir()
                        and (p/status_file).is_file()
                        and read_json(p/status_file).get('state') == 'complete')
    if not candidates:
        raise AssertionError('no completed offline evidence found')
    return candidates[-1]


def verify():
    program = EXPERIMENT / '实验程序'
    files = [p for p in program.rglob('*') if p.is_file()
             and not {'.cache', '__pycache__'}.intersection(p.relative_to(program).parts)]
    python_files = [p for p in files if p.suffix == '.py']
    json_files = [p for p in files if p.suffix == '.json']
    for path in python_files:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for path in json_files:
        read_json(path)
    documents = [EXPERIMENT/'README.md', program/'README.md'] + [
        EXPERIMENT/'文档'/name for name in [
            'MeTRAbs环境安装说明.md', 'MeTRAbs四模型调研与本地核对.md',
            'GPA34对齐与评测协议.md', '与既有COCO实验的指标对应.md',
            'MeTRAbs实验程序交付与验证记录.md']]
    links = 0
    for path in documents:
        for enclosed, plain in re.findall(r'\]\((?:<([^>]+)>|([^\)]+))\)', path.read_text(encoding='utf-8')):
            target = enclosed or plain
            if target.startswith(('https://', 'http://', '#')):
                continue
            target = target.split('#')[0]
            if re.match(r'^/[A-Za-z]:/', target):
                target = target[1:]
            candidate = Path(target)
            if not candidate.is_absolute():
                candidate = path.parent/candidate
            if not candidate.exists():
                raise AssertionError(f'broken link in {path.name}: {target}')
            links += 1
    static = latest_completed(EXPERIMENT/'实验', '*_static_offline_*', 'status.json')
    checksums = read_json(static/'checksums.json')
    for relative, expected in checksums.items():
        assert digest(static/relative) == expected, relative
    snapshots = read_json(static/'code_hashes.json')
    for relative, expected in snapshots.items():
        source = EXPERIMENT/Path(relative).name if relative.startswith('launchers/') else program/relative
        assert digest(source) == expected, relative
    startup = latest_completed(EXPERIMENT/'启动记录', '*_tests_offline_*', 'startup.json')
    assert read_json(startup/'startup.json')['exit_code'] == 0
    raw = (startup/'console.log').read_bytes()
    encoding = 'utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    log = raw.decode(encoding)
    test_match = re.search(r'Ran (\d+) tests', log)
    assert test_match and int(test_match.group(1)) >= 22 and re.search(r'\bOK\b', log)
    test_count = int(test_match.group(1))
    audit = read_json(static/'inputs/static_audit.json')
    assert len(audit['archives']) == 4
    settings = read_json(EXPERIMENT/'运行设置.json')
    assert settings['default_backend'] == 'wsl' and 'native_python' not in settings
    retired = ['启动CPU实验.cmd', '检查CPU环境.cmd', 'CPU预检5张.cmd',
               '实验程序/requirements-cpu.txt', '实验程序/metrabs_bench/native_geometry.py',
               '工具/probe_native_conversion.py', '.cache/native-export-env',
               '.cache/native-conversion-probe', '.cache/native-conversion-probe-binary']
    assert not any((EXPERIMENT/name).exists() for name in retired)
    old = PROJECT/'17点模型测试/pose_benchmark/results/benchmark_1000_with_h/summary.json'
    assert digest(old) == '2c34d2fc6048bcf2f6d821b1fae7c715b22300817e046796ff0c51941950035e'
    return {
        'date': date.today().isoformat(), 'state': 'passed_offline_only', 'tests': test_count,
        'test_record': startup.relative_to(EXPERIMENT).as_posix(),
        'static_record': static.relative_to(EXPERIMENT).as_posix(),
        'python_syntax_files': len(python_files), 'json_parse_files': len(json_files),
        'local_markdown_links_checked': links, 'static_output_files_verified': len(checksums),
        'code_and_launcher_snapshots_match_current': True,
        'dataset': audit['dataset'], 'archives': audit['archives'],
        'old_coco_summary_sha256': digest(old),
        'selected_inference_route': 'wsl2_gpu',
        'temporary_windows_tools_removed': True,
        's256_cpu_graph_probe_performed': True,
        'wsl2_gpu_environment_installed_by_assistant': False,
        'gpa_model_inference_performed': False, 'gpu_model_acceptance_performed': False,
        'document_sha256': {p.relative_to(EXPERIMENT).as_posix(): digest(p) for p in documents},
        'verification_tool_sha256': digest(Path(__file__)),
    }


if __name__ == '__main__':
    if not OUTPUT.exists():
        OUTPUT.write_text('{"state":"checking"}\n', encoding='utf-8')
    try:
        record = verify()
    except Exception as exc:
        record = {'date': date.today().isoformat(), 'state': 'failed',
                  'error_type': type(exc).__name__, 'message': str(exc)}
        OUTPUT.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        raise
    OUTPUT.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('Offline delivery evidence verified:', OUTPUT)
