"""Rehearse the cloud import with the real labels in an isolated workspace."""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import zipfile

BASE = Path(__file__).resolve().parents[1]
TRAIN = BASE / '训练程序'
LOCAL = BASE.parent / '本地教师标注/work'
RELEASE = BASE / 'release'
AUDIT = BASE / '验收记录/training_handoff_2026-11-18_001'
if os.name == 'nt':
    AUDIT /= 'windows_rehearsal'
ORIGINAL_CLOUD = RELEASE / 'archive/pose69-training_before_image_digest_001.zip'

sys.path[:0] = [str(TRAIN / 'cloud'), str(TRAIN / 'code')]
from student_handoff import read, save, sha
from pose69train import cooperation
from pose69train.common import exclusive
from pose69train.teacher_protocol import coordinates_digest


def run(root, logfile, *args, expected=0):
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1', 'POSE69_ROOT': str(root)}
    command = [sys.executable, '-u', '-B', *args]
    with logfile.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end='', flush=True)
        status = process.wait()
    assert status == expected, (args, status, logfile.name)
    return logfile.read_text(encoding='utf-8')


def setup_bank(work, cloud_fingerprint):
    work.mkdir()
    (work / 'data').mkdir()
    new_db = work / 'data/index.sqlite'
    with closing(cooperation.connect_ro(LOCAL / 'data/index.sqlite')) as original, closing(sqlite3.connect(new_db)) as target:
        original.backup(target)
        if os.name == 'nt':
            corrected = []
            for sample, payload in target.execute("SELECT id,payload FROM samples WHERE id LIKE 'gpa:%'"):
                row = json.loads(payload)
                mount = re.fullmatch(r'/mnt/([a-z])/(.*)', row['image_uri'])
                if mount:
                    row['image_uri'] = mount[1].upper() + ':/' + mount[2]
                    corrected.append((json.dumps(row, ensure_ascii=False, separators=(',', ':')), sample))
            target.executemany('UPDATE samples SET payload=? WHERE id=?', corrected)
        target.execute("UPDATE metadata SET value=? WHERE key='fingerprint'", (cloud_fingerprint,))
        target.execute("DELETE FROM pseudo WHERE teacher='metrabs-xl-384'")
        target.execute("DELETE FROM teacher_runs WHERE teacher='metrabs-xl-384'")
        target.execute("DELETE FROM teacher_camera_sources WHERE teacher='metrabs-xl-384'")
        target.execute("DELETE FROM pseudo WHERE teacher='vitpose-plus-h-133' AND id NOT IN "
                       "(SELECT id FROM pseudo WHERE teacher='vitpose-plus-h-133' ORDER BY id LIMIT 32)")
        target.execute("UPDATE teacher_runs SET completed=0 WHERE teacher='vitpose-plus-h-133'")
        for (teacher,) in target.execute('SELECT teacher FROM teacher_runs').fetchall():
            target.execute('UPDATE teacher_runs SET signature=? WHERE teacher=?', (cooperation.signature(teacher, cloud_fingerprint), teacher))
        target.execute('DELETE FROM teacher_transfer_receipts')
        # Model the cloud worker's original byte ledger before receiving any other worker's labels.
        target.execute('ATTACH DATABASE ? AS cache', (str(work / 'cache.sqlite'),))
        target.execute('CREATE TABLE cache.origins (key TEXT PRIMARY KEY, raw_sha TEXT)')
        target.execute('INSERT INTO cache.origins SELECT uri_key, raw_sha256 FROM teacher_image_sources')
        target.execute('DELETE FROM teacher_image_sources')
        target.commit()
    return new_db


def snapshot(path):
    with closing(cooperation.connect_ro(path)) as db:
        return {teacher: coordinates_digest(db, teacher) for (teacher,) in db.execute('SELECT teacher FROM teacher_runs').fetchall()}


def main():
    AUDIT.mkdir(exist_ok=True)
    test_parent = BASE / '.cache'
    test_parent.mkdir(exist_ok=True)
    temp = tempfile.TemporaryDirectory(prefix='student_handoff_', dir=test_parent)
    folder = Path(temp.name).resolve()
    assert folder.is_relative_to(test_parent.resolve())
    try:
        with zipfile.ZipFile(ORIGINAL_CLOUD) as archive:
            assert all((folder / name).resolve().is_relative_to(folder) for name in archive.namelist())
            archive.extractall(folder)
        root = folder / 'pose69-training'
        work = root / 'work'
        (root / 'config.json').write_bytes((root / 'full_training_config.json').read_bytes())
        config_before = (root / 'config.json').read_bytes()
        previous_program = (root / 'code/pose69train/data.py').read_bytes()
        manifest = read(TRAIN / 'cloud/student_handoff_manifest.json')
        cloud_identity = manifest['teachers']['sapiens2-5b']['source_native_fingerprint']
        path = setup_bank(work, cloud_identity)
        before = snapshot(path)
        filename = 'pose69-training-handoff.zip'
        with (RELEASE / filename).open('rb') as source, (root / filename).open('wb') as target:
            shutil.copyfileobj(source, target)
        store = root / 'training_input_probe.py'
        shutil.copyfile(Path(__file__).with_name('verify_student_lookup.py'), store)
        (root / 'data_before.py').write_bytes(previous_program)
        with exclusive(work / 'locks/gpu.lock'):
            blocked = run(root, AUDIT / 'install_locked.log', filename, expected=1)
            assert 'Another process owns this workspace operation' in blocked
        assert not (root / 'cloud/student_handoff.py').exists()
        assert 'PATCH INSTALLED' in run(root, AUDIT / 'install_rehearsal.log', filename)
        assert (root / 'config.json').read_bytes() == config_before
        assert snapshot(path) == before
        missing = run(root, AUDIT / 'prepare_missing_packet.log', 'cloud/student_handoff.py', 'prepare', expected=1)
        assert 'Place metrabs-xl-384.pose69.sqlite' in missing and snapshot(path) == before
        incoming = work / 'exchange/incoming'
        incoming.mkdir(parents=True)
        with zipfile.ZipFile(RELEASE / 'pose69-local-teacher-labels.zip') as archive:
            assert len(archive.namelist()) == 4 and all(Path(name).name == name for name in archive.namelist())
            archive.extractall(incoming)
        report = run(root, AUDIT / 'prepare_real_packets.log', 'cloud/student_handoff.py', 'prepare')
        assert 'STUDENT DATA READY | 5 teachers | 331506' in report
        assert snapshot(path) == {teacher: item['coordinate_sha256'] for teacher, item in manifest['teachers'].items()}
        summary = read(next((work / 'exchange/student_handoff').glob('*.json')))
        assert summary['imported_teachers'] == ['metrabs-xl-384', 'vitpose-plus-h-133']
        for report in (work / 'runs/shared').glob('*/summary.json'):
            payload = read(report)
            if payload['teacher'] == 'vitpose-plus-h-133':
                assert payload['identical_existing_rows'] == 32 and payload['new_rows'] == 331474
        status = run(root, AUDIT / 'recheck_real_packets.log', 'cloud/student_handoff.py', 'prepare')
        assert '"incomplete_teachers": []' in status and 'Importing ' not in status
        assert 'ALREADY INSTALLED' in run(root, AUDIT / 'install_repeat.log', filename)
        run(root, AUDIT / 'check_cloud_teacher_bank.log', 'cloud/full_training_check.py', 'teachers')
        probe = run(root, AUDIT / 'student_dataloader_probe.log', store.name, str(LOCAL))
        result = {'date': '2026-11-18', 'state': 'passed', 'verified_real_teacher_counts': summary['teachers'],
                  'verified_training_images': summary['images'], 'destination_native_fingerprint': cloud_identity,
                  'imported_teachers': summary['imported_teachers'], 'matching_partial_rows_reused': 32,
                  'preexisting_teacher_coordinate_files_preserved': True, 'config_bytes_preserved': True,
                  'missing_packet_stops_before_import': True, 'active_workspace_lock_rejected': True,
                  'retry_is_idempotent': True, 'data_probe': json.loads(probe.splitlines()[-1]),
                  'patch_sha256': sha(RELEASE / filename), 'data_zip_sha256': sha(RELEASE / 'pose69-local-teacher-labels.zip'),
                  'actual_cloud_used': False, 'formal_training_started': False}
        save(AUDIT / 'cloud_handoff_rehearsal.json', result)
    finally:
        assert folder.is_relative_to(test_parent.resolve())
        temp.cleanup()


if __name__ == '__main__':
    main()
