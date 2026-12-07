"""Verify and assemble the completed five-teacher bank before student training."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from full_training_check import GT_COUNTS, ROLE_COUNTS, check_config
from pose69train import cooperation
from pose69train.common import canonical, clean, configuration, exclusive, read, save, sha, workspace
from pose69train.image_cache import image_uri_key
from pose69train.teacher_protocol import BANK_PROTOCOL, DEFAULT_FOV, active_teachers, coordinates_digest

MANIFEST = ROOT / 'cloud/student_handoff_manifest.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def has_table(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def check_index(db, manifest):
    values = dict(db.execute('SELECT key, value FROM metadata'))
    require(values.get('teacher_bank_protocol') == BANK_PROTOCOL,
            'The current five-teacher bank was not found. Keep the original index and check the project/workspace setting.')
    require(values.get('test_only') != '1', 'A fixture index cannot be used for full training.')
    counts = db.execute('SELECT role, COUNT(*), SUM(gt > 0) FROM samples GROUP BY role').fetchall()
    require({role: count for role, count, _ in counts} == ROLE_COUNTS and
            {role: gt for role, _, gt in counts} == GT_COUNTS, 'Image/person roles or trusted-label counts differ from the full dataset.')
    profile = cooperation.identity(db)
    require(profile['portable_sha256'] == manifest['portable_dataset_sha256'],
            'Training index differs from the exported labels. Keep the original bank and choose its matching workspace.')
    return profile


def inspect_teachers(db, profile, manifest):
    index_count = profile['roles']['train']
    bindings = {teacher: (signature, complete) for teacher, signature, complete in
                db.execute('SELECT teacher, signature, completed FROM teacher_runs')}
    counts = {teacher: (rows, valid) for teacher, rows, valid in db.execute(
        'SELECT teacher, COUNT(*), SUM(length(indices)>0) FROM pseudo GROUP BY teacher')}
    results = {}
    for teacher, expected in sorted(manifest['teachers'].items()):
        require(expected['records'] == index_count, 'Handoff record count differs from the full dataset.')
        rows, valid = counts.get(teacher, (0, 0))
        if teacher in bindings:
            require(bindings[teacher][0] == cooperation.signature(teacher, profile['native_fingerprint']),
                    'Existing teacher binding differs: ' + teacher)
        require(not rows or teacher in bindings, 'Teacher coordinates have no saved binding: ' + teacher)
        require(rows <= index_count and valid == rows, 'Existing rows need review, including legacy empty labels: ' + teacher)
        ready = rows == index_count and bool(bindings.get(teacher, (None, 0))[1])
        if ready:
            require(coordinates_digest(db, teacher) == expected['coordinate_sha256'],
                    'Completed cloud coordinates differ from the checked local copy: ' + teacher)
        results[teacher] = {'saved': rows, 'expected': index_count, 'state': 'verified' if ready else 'needs_packet'}
    return results


def image_inventory(db, config, *, check_local_files=False):
    """Resolve one original byte identity per training image without fetching it."""
    bindings = dict(db.execute('SELECT uri_key, raw_sha256 FROM teacher_image_sources')) if has_table(db, 'teacher_image_sources') else {}
    cache_path = workspace(config, 'cache.sqlite')
    origins = {}
    if cache_path.is_file():
        with closing(cooperation.connect_ro(cache_path)) as cache:
            if has_table(cache, 'origins'):
                origins = dict(cache.execute('SELECT key, raw_sha FROM origins'))
    images = {}
    paths = {}
    for (payload,) in db.execute("SELECT payload FROM samples WHERE role='train'"):
        row = json.loads(payload)
        name, uri = row['image_key'], row['image_uri']
        previous = paths.get(name)
        if previous is not None:
            require(previous == uri, 'One training image has different source references: ' + name)
            continue
        paths[name] = uri
        local = not uri.startswith(('https://', 'http://'))
        if local and check_local_files:
            require(Path(uri).is_file(), 'Local source image is missing: ' + name)
        key = image_uri_key(uri)
        hashes = {value for value in (row.get('image_sha256'), bindings.get(key), origins.get(key)) if value}
        require(len(hashes) == 1, 'Original image identity is missing or conflicts: ' + name)
        value = hashes.pop()
        require(re.fullmatch('[0-9a-f]{64}', value) is not None, 'Invalid original image digest: ' + name)
        images[name] = value
    return images


def image_digest(images):
    state = hashlib.sha256()
    for name in sorted(images):
        state.update(canonical([name, images[name]]))
    return state.hexdigest()


def verify_images_and_cameras(db, config, profile, manifest):
    images = image_inventory(db, config, check_local_files=True)
    require(len(images) == manifest['training_images'] and image_digest(images) == manifest['image_sources_sha256'],
            'Training image hashes differ from the source teacher packets.')
    require(has_table(db, 'teacher_camera_sources'), 'MeTRAbs camera provenance is missing.')
    rows, known, assumed, valid = db.execute('''
        SELECT COUNT(*), COALESCE(SUM(c.kind='provided_intrinsics'), 0),
               COALESCE(SUM(c.kind='default_fov_prior'), 0),
               COALESCE(SUM(CASE WHEN s.role='train' AND (
                 (json_extract(s.payload,'$.intrinsic') IS NOT NULL AND c.kind='provided_intrinsics' AND c.fov_degrees IS NULL) OR
                 (json_extract(s.payload,'$.intrinsic') IS NULL AND c.kind='default_fov_prior' AND c.fov_degrees=?)
               ) THEN 1 ELSE 0 END), 0)
        FROM teacher_camera_sources c LEFT JOIN samples s ON s.id=c.id
        WHERE c.teacher='metrabs-xl-384'
    ''', (DEFAULT_FOV,)).fetchone()
    require(rows == valid == profile['roles']['train'] and known == profile['train_with_intrinsics'] and known + assumed == rows,
            'MeTRAbs camera provenance differs from the training samples.')
    return {'original_images': len(images), 'image_sources_sha256': manifest['image_sources_sha256'],
            'metrabs_camera_sources': {'provided_intrinsics': known, 'default_fov_prior': assumed}}


def packet_path(config, teacher, entry):
    file = teacher + '.pose69.sqlite'
    candidates = []
    for folder in ('incoming', 'outgoing'):
        path = workspace(config, 'exchange', folder, file)
        sidecar = path.with_suffix('.sqlite.json')
        if not path.is_file() or not sidecar.is_file():
            continue
        receipt = read(sidecar)
        if receipt.get('teacher') == teacher and receipt.get('records') == entry['records'] and (
                receipt.get('sha256') == entry['packet_sha256'] and path.stat().st_size == entry['packet_bytes'] and
                sha(path) == entry['packet_sha256']):
            return path
        candidates.append(folder)
    if candidates:
        raise ValueError('Packet differs from the checked copy in ' + ', '.join(candidates) + ': ' + file)
    raise FileNotFoundError('Place ' + file + ' and ' + file + '.json in work/exchange/incoming or keep the original in work/exchange/outgoing.')


def missing_teachers(results):
    return [teacher for teacher, item in results.items() if item['state'] == 'needs_packet']


def handoff(config, manifest, prepare=False):
    path = workspace(config, 'data/index.sqlite')
    require(path.is_file(), 'Existing work/data/index.sqlite is required. Check the project directory and workspace setting.')
    require(set(manifest['teachers']) == active_teachers(), 'Handoff manifest and active teacher plan differ.')
    check_config(config)
    with exclusive(workspace(config, 'locks/gpu.lock')):
        with closing(cooperation.connect_ro(path)) as db:
            print('Checking dataset identity and saved teacher coordinates...', flush=True)
            profile = check_index(db, manifest)
            results = inspect_teachers(db, profile, manifest)
            pending = missing_teachers(results)
            details = verify_images_and_cameras(db, config, profile, manifest) if not pending else {}
        print(json.dumps({'teachers': results, 'incomplete_teachers': pending}, ensure_ascii=False, indent=2), flush=True)
        if not prepare:
            return {'state': 'ready' if not pending else 'needs_packets', **details}
        # Validate every required transfer before writing the first teacher to the bank.
        packets = [(teacher, packet_path(config, teacher, manifest['teachers'][teacher])) for teacher in pending]
        for teacher, packet in packets:
            print('Importing ' + teacher + '...', flush=True)
            result = cooperation.import_labels(config, packet, lock_held=True)
            require(result['teacher_complete'], 'Teacher import remains incomplete: ' + teacher)
        if pending:
            with closing(cooperation.connect_ro(path)) as db:
                results = inspect_teachers(db, profile, manifest)
                require(not missing_teachers(results), 'Teacher bank remains incomplete.')
                details = verify_images_and_cameras(db, config, profile, manifest)
        report = {'date': date.today().isoformat(), 'state': 'ready', 'handoff': manifest['handoff'],
                  'portable_dataset_sha256': profile['portable_sha256'], 'native_fingerprint': profile['native_fingerprint'],
                  'teachers': results, 'imported_teachers': pending, 'images': details}
        target = workspace(config, 'exchange/student_handoff')
        target.mkdir(parents=True, exist_ok=True)
        for number in range(1, 10000):
            receipt = target / f"{report['date']}_{number:03d}.json"
            if not receipt.exists():
                save(receipt, report)
                break
        else:
            raise RuntimeError('No unused handoff receipt filename.')
        print('STUDENT DATA READY | 5 teachers | ' + str(profile['roles']['train']) + ' coordinate records per teacher', flush=True)
        print('Handoff receipt:', receipt.relative_to(Path(config['workspace'])), flush=True)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('status', 'prepare'))
    args = parser.parse_args(argv)
    try:
        config = configuration(ROOT / 'config.json')
        result = handoff(config, read(MANIFEST), prepare=args.command == 'prepare')
        if args.command == 'status':
            print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    except Exception as error:
        print('STUDENT HANDOFF FAILED:', type(error).__name__, clean(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
