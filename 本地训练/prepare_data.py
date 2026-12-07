"""Create an independent student index from the completed local teacher bank."""
from contextlib import closing
import json
from datetime import date
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '本地教师标注'
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'cloud')]
from pose69train.common import exclusive, read, save
from pose69train.teacher_protocol import active_teachers, binding, mapping
from full_training_check import ROLE_COUNTS, GT_COUNTS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(path, *, immutable=False):
    uri = path.as_uri() + '?mode=ro' + ('&immutable=1' if immutable else '')
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
        fingerprint, = db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
        counts = db.execute('SELECT role, COUNT(*), SUM(gt>0) FROM samples GROUP BY role').fetchall()
        require({role: n for role, n, _ in counts} == ROLE_COUNTS and {role: n for role, _, n in counts} == GT_COUNTS,
                'The existing dataset is not the complete prepared-data split.')
        manifest = read(ROOT / 'schemas/teacher_assets.json')['teachers']
        state = {row[0]: row[1:] for row in db.execute('SELECT teacher,signature,completed FROM teacher_runs')}
        labels = {}
        for teacher in sorted(active_teachers()):
            identity = binding(teacher, manifest[teacher]['files'], fingerprint, mapping(teacher))
            require(state.get(teacher) == (identity, 1), 'A complete matching label set is required: ' + teacher)
            count, valid = db.execute('SELECT COUNT(*), SUM(length(indices)>0) FROM pseudo WHERE teacher=?', (teacher,)).fetchone()
            require(count == valid == ROLE_COUNTS['train'], 'Label coverage differs: ' + teacher)
            labels[teacher] = valid
        identity_count, = db.execute('SELECT COUNT(*) FROM teacher_image_sources').fetchone()
        require(identity_count == 120814, 'The existing original-image bindings are incomplete.')
        payload, = db.execute("SELECT payload FROM samples WHERE id LIKE 'gpa:%' LIMIT 1").fetchone()
        uri = json.loads(payload)['image_uri']
        require(Path(uri).is_file(), 'The indexed GPA training images are not reachable from this WSL environment.')
        return {'dataset_fingerprint': fingerprint, 'records_by_role': ROLE_COUNTS, 'teacher_records': labels,
                'bound_training_images': identity_count}


def main():
    require(sys.platform == 'linux', 'Run the local preparation in the existing WSL environment.')
    source_work = (SOURCE / read(SOURCE / 'config.json').get('workspace', 'work')).resolve()
    config = read(ROOT / 'config.json')
    work = (ROOT / config.get('workspace', 'work')).resolve()
    require(work.is_relative_to(ROOT) and work != source_work, 'Local student work must be a separate directory.')
    source = source_work / 'data/index.sqlite'
    require(source.is_file(), 'The completed label database is missing.')
    destination = work / 'data/index.sqlite'
    with exclusive(work / 'locks/gpu.lock'):
        if destination.exists():
            require(not os.path.samefile(source, destination), 'The student index must not be a hard link to the label bank.')
            print(json.dumps({'state': 'already_prepared', **inspect(destination)}, ensure_ascii=False), flush=True)
            return
        with exclusive(source_work / 'locks/gpu.lock'):
            data = destination.parent
            data.mkdir(parents=True, exist_ok=True)
            reserve = int(config['minimum_free_gib'] * 1024**3)
            require(shutil.disk_usage(data).free >= source.stat().st_size + reserve, 'Not enough free space for a local label snapshot.')
            with tempfile.NamedTemporaryFile(dir=data, prefix='.student-index-', delete=False) as stream:
                incoming = Path(stream.name)
            try:
                sidecars = [source.with_name(source.name + suffix) for suffix in ('-wal', '-journal')]
                if not any(path.is_file() and path.stat().st_size for path in sidecars):
                    # Under the source lock a checkpointed database can be copied byte for byte.
                    shutil.copyfile(source, incoming)
                    require(source.stat().st_size == incoming.stat().st_size, 'Copied database size differs.')
                    method = 'checkpointed_sqlite_copy'
                else:
                    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=30)) as original, \
                         closing(sqlite3.connect(incoming, timeout=30)) as copy:
                        original.backup(copy)
                    method = 'sqlite_consistent_backup'
                print('标签库复制完成，核对样本、教师签名和本机图片路径。', flush=True)
                proof = inspect(incoming, immutable=True)
                os.replace(incoming, destination)
            finally:
                if incoming.exists():
                    incoming.unlink()
    receipt = {'date': date.today().isoformat(), 'state': 'ready', 'snapshot_method': method,
               'index_bytes': destination.stat().st_size, **proof}
    save(work / 'local_data_preparation.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        print('本机训练资料准备失败', error, file=sys.stderr)
        raise SystemExit(1)
