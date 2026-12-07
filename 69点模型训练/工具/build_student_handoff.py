"""Audit actual teacher outputs and build the two files needed on the training server."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import time
import zipfile

BASE = Path(__file__).resolve().parents[1]
TRAIN = BASE / '训练程序'
LOCAL = BASE.parent / '本地教师标注'
RELEASE = BASE / 'release'
RECORD = BASE / '验收记录/training_handoff_2026-11-18_001'
LOCAL_TEACHERS = {'metrabs-xl-384', 'vitpose-plus-h-133'}
PREVIOUS = RELEASE / 'archive/pose69-training_before_student_handoff_001.zip'
PATCH = 'pose69-training-handoff.zip'
LABELS = 'pose69-local-teacher-labels.zip'

sys.path[:0] = [str(TRAIN / 'cloud'), str(TRAIN / 'code')]
from student_handoff import ROLE_COUNTS, GT_COUNTS, image_inventory, image_digest, require
from pose69train import cooperation
from pose69train.common import digest, read, save, sha
from pose69train.teacher_protocol import CAMERA_POLICY, active_teachers, camera_source, coordinates_digest
from install_student_handoff import PREREQUISITES, RUNTIME, TARGETS


def packet_files(work):
    return {teacher: work / 'exchange' / ('outgoing' if teacher in LOCAL_TEACHERS else 'incoming') / (teacher + '.pose69.sqlite')
            for teacher in sorted(active_teachers())}


def audit():
    config = read(LOCAL / 'config.json')
    config['workspace'] = str((LOCAL / config['workspace']).resolve())
    work = Path(config['workspace'])
    schema = digest(read(TRAIN / 'schemas/target69.json'))
    assets = read(TRAIN / 'schemas/teacher_assets.json')['teachers']
    files = packet_files(work)
    with closing(cooperation.connect_ro(work / 'data/index.sqlite')) as bank:
        bank.execute('BEGIN')
        profile = cooperation.identity(bank)
        require(profile['roles'] == ROLE_COUNTS, 'Local dataset roles differ from the full protocol.')
        gt = dict(bank.execute('SELECT role, SUM(gt>0) FROM samples GROUP BY role'))
        require(gt == GT_COUNTS, 'Local GT counts differ from the full protocol.')
        count = profile['roles']['train']
        expected_rows = {}
        expected_cameras = {}
        for record in bank.execute("SELECT id, role, grp, bucket, gt, payload FROM samples WHERE role='train'"):
            expected_rows[record[0]] = cooperation.row_hash(record)
            expected_cameras[record[0]] = camera_source(json.loads(record[-1]))
        images = image_inventory(bank, config)
        images_sha = image_digest(images)
        bindings = {teacher: (signature, complete) for teacher, signature, complete in
                    bank.execute('SELECT teacher, signature, completed FROM teacher_runs')}
        reports = {}
        for teacher, path in files.items():
            started = time.perf_counter()
            sidecar = read(path.with_suffix('.sqlite.json'))
            require(path.stat().st_size == sidecar['bytes'] and sha(path) == sidecar['sha256'], 'Packet SHA differs: ' + teacher)
            require(bindings[teacher] == (cooperation.signature(teacher, profile['native_fingerprint']), 1),
                    'Local bank teacher signature differs: ' + teacher)
            with closing(cooperation.connect_ro(path)) as packet:
                require(packet.execute('PRAGMA quick_check').fetchone()[0] == 'ok', 'Packet integrity check failed: ' + teacher)
                metadata = json.loads(packet.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])
                plan = cooperation.mapping(teacher)
                selected = bytes(target for target, _ in plan)
                require(metadata['teacher'] == teacher == sidecar['teacher'] and metadata['format'] == sidecar['format'] == cooperation.FORMAT,
                        'Unexpected packet identity: ' + teacher)
                require(metadata['records'] == sidecar['records'] == count and metadata['source_complete_flag'] == 1,
                        'Packet not complete: ' + teacher)
                require(metadata['dataset']['portable_sha256'] == sidecar['portable_dataset_sha256'] == profile['portable_sha256'],
                        'Packet dataset differs: ' + teacher)
                require(metadata['mapping'] == [list(pair) for pair in plan] and metadata['target_schema_fingerprint'] == schema,
                        'Packet point mapping differs: ' + teacher)
                require(metadata['teacher_package_fingerprint'] == digest(assets[teacher]['files']) and
                        metadata['source_teacher_signature'] == cooperation.signature(teacher, metadata['dataset']['native_fingerprint']) and
                        metadata['byte_order'] == 'little' and metadata['requested_device'] == 'cuda', 'Packet teacher binding differs: ' + teacher)
                require(dict(packet.execute('SELECT image_key, raw_sha256 FROM image_sources')) == images,
                        'Packet raw source hashes differ: ' + teacher)
                if teacher == 'metrabs-xl-384':
                    require(metadata['camera_policy'] == CAMERA_POLICY and
                            {sample: (kind, fov) for sample, kind, fov in packet.execute('SELECT * FROM camera_sources')} == expected_cameras,
                            'MeTRAbs camera provenance differs.')
                coords, scores = struct.Struct('<' + 'f' * (2 * len(selected))), struct.Struct('<' + 'f' * len(selected))
                source_rows = packet.execute('SELECT id,indices,xy,scores,sample_hash FROM predictions ORDER BY id')
                bank_rows = bank.execute('SELECT id,indices,xy,scores FROM pseudo WHERE teacher=? ORDER BY id', (teacher,))
                total = 0
                for row, saved in zip(source_rows, bank_rows, strict=True):
                    require(row[:4] == saved and row[4] == expected_rows.get(row[0]), 'Packet sample or coordinate differs: ' + teacher + '/' + row[0])
                    # The MeTRAbs adapter explicitly marks its unavailable confidence as NaN.
                    score_check = math.isnan if teacher == 'metrabs-xl-384' else math.isfinite
                    require(row[1] == selected and all(map(math.isfinite, coords.unpack(row[2]))) and all(map(score_check, scores.unpack(row[3]))),
                            'Invalid teacher point data: ' + teacher + '/' + row[0])
                    total += 1
                require(total == count, 'Full packet coverage differs: ' + teacher)
            reports[teacher] = {'records': total, 'points_per_record': len(selected), 'coordinate_sha256': coordinates_digest(bank, teacher),
                                'native_scores_returned': teacher != 'metrabs-xl-384',
                                'packet_bytes': sidecar['bytes'], 'packet_sha256': sidecar['sha256'],
                                'source_native_fingerprint': metadata['dataset']['native_fingerprint'], 'source_teacher_signature': metadata['source_teacher_signature']}
            print('VERIFIED', teacher, total, 'records in', round(time.perf_counter() - started, 2), 's', flush=True)
        old_plan = bank.execute('EXPLAIN QUERY PLAN SELECT * FROM pseudo WHERE id=?', ('sample',)).fetchone()[-1]
        teachers = tuple(sorted(reports))
        new_plan = bank.execute('EXPLAIN QUERY PLAN SELECT teacher,indices,xy FROM pseudo WHERE teacher IN (?,?,?,?,?) AND id=?',
                                (*teachers, 'sample')).fetchone()[-1]
        require('teacher=? AND id=?' in new_plan, 'Distill lookups are not using the teacher and sample primary key.')
    manifest = {'handoff': 'student-handoff-2026-11-18-001', 'date': '2026-11-18', 'portable_dataset_sha256': profile['portable_sha256'],
                'training_images': len(images), 'image_sources_sha256': images_sha, 'teachers': reports}
    save(TRAIN / 'cloud/student_handoff_manifest.json', manifest)
    save(RECORD / 'actual_teacher_packets.json', {**manifest, 'index': profile, 'gt_counts': gt,
         'coordinates_verified': count * len(reports), 'camera_with_intrinsics': profile['train_with_intrinsics'],
         'camera_with_fov_prior': count - profile['train_with_intrinsics'], 'old_lookup_plan': old_plan, 'new_lookup_plan': new_plan})


def zip_info(name):
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def write_receipt(path):
    checksum = sha(path)
    path.with_suffix('.zip.sha256').write_text(checksum + '  ' + path.name + '\n', encoding='ascii')
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': checksum}


def package():
    manifest = read(TRAIN / 'cloud/student_handoff_manifest.json')
    files = packet_files(LOCAL / 'work')
    label_path = RELEASE / LABELS
    temporary = label_path.with_suffix('.writing')
    with zipfile.ZipFile(temporary, 'w') as archive:
        for teacher in sorted(LOCAL_TEACHERS):
            raw = files[teacher]
            for source in (raw, raw.with_suffix('.sqlite.json')):
                with source.open('rb') as original, archive.open(zip_info(source.name), 'w') as destination:
                    shutil.copyfileobj(original, destination, 4 * 1024**2)
    with zipfile.ZipFile(temporary) as archive:
        for teacher in sorted(LOCAL_TEACHERS):
            raw = files[teacher]
            with archive.open(raw.name) as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == manifest['teachers'][teacher]['packet_sha256'],
                        'Archived label file digest differs: ' + teacher)
            require(archive.read(raw.name + '.json') == raw.with_suffix('.sqlite.json').read_bytes(), 'Archived sidecar differs.')
    temporary.replace(label_path)
    # Two incoming cloud exports record the exact pre-image-retry runtime in use there.
    with closing(cooperation.connect_ro(files['sapiens2-5b'])) as db:
        previous_cloud = json.loads(db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0])['source_code']
    patch = {'patch': manifest['handoff'], 'date': '2026-11-18', 'prerequisites': {name: sha(TRAIN / name) for name in sorted(PREREQUISITES)}, 'files': {}}
    with zipfile.ZipFile(PREVIOUS) as old:
        old_names = set(old.namelist())
        for name in sorted(TARGETS):
            path = TRAIN / name
            previous_name = 'pose69-training/' + name
            accepted = [hashlib.sha256(old.read(previous_name)).hexdigest() if previous_name in old_names else None]
            leaf = path.name
            if name in RUNTIME and previous_cloud.get(leaf) not in accepted:
                accepted.append(previous_cloud.get(leaf))
            patch['files'][name] = {'bytes': path.stat().st_size, 'sha256': sha(path), 'accepted_before_sha256': accepted}
    path = RELEASE / PATCH
    temporary = path.with_suffix('.writing')
    with zipfile.ZipFile(temporary, 'w') as archive:
        archive.writestr(zip_info('__main__.py'), (BASE / '工具/install_student_handoff.py').read_bytes())
        archive.writestr(zip_info('patch_manifest.json'), (json.dumps(patch, indent=2) + '\n').encode())
        for name in sorted(TARGETS):
            archive.writestr(zip_info('payload/' + name), (TRAIN / name).read_bytes())
    from install_student_handoff import read_archive
    read_archive(temporary)
    temporary.replace(path)
    report = {'date': '2026-11-18', 'upload': [write_receipt(path), write_receipt(label_path)],
              'teachers_in_label_zip': sorted(LOCAL_TEACHERS), 'teacher_weight_files_included': False,
              'training_images_included': False, 'original_index_included': False,
              'cloud_operation_executed': False}
    save(RECORD / 'packaging.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'package'))
    args = parser.parse_args()
    (audit if args.command == 'audit' else package)()
