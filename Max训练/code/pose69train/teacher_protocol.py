"""Full-image 2D annotation policy and lossless migration of the old teacher bank."""
from __future__ import annotations
from contextlib import closing
from datetime import date
import hashlib,json,sqlite3
from pathlib import Path
from .common import ROOT,canonical,digest,read,save,sha,workspace

CAMERA_POLICY='provided-intrinsics-or-default-fov55-v1'
BANK_PROTOCOL='five-family-full-2d-v1'
DEFAULT_FOV=55.

def active_teachers(plan=None):
    plan=plan or read(ROOT/'schemas/teacher_plan.json')
    return {p[k] for p in plan['points'] for k in ('primary_teacher','review_teacher') if p.get(k)}

def mapping(teacher,plan=None):
    plan=plan or read(ROOT/'schemas/teacher_plan.json')
    return [(p['target_index'],p['primary_source_index'] if p['primary_teacher']==teacher else p['review_source_index'])
        for p in plan['points'] if teacher in (p['primary_teacher'],p.get('review_teacher'))]

def binding(teacher,files,fingerprint,selected,device='cuda'):
    value={'teacher':teacher,'files':files,'dataset':fingerprint,'mapping':selected,'device':device}
    if teacher.startswith('metrabs-'):value['camera_policy']=CAMERA_POLICY
    return digest(value)

def coordinates_digest(db,teacher):
    h=hashlib.sha256();cursor=db.execute('SELECT id,indices,xy,scores FROM pseudo WHERE teacher=? ORDER BY id',(teacher,))
    try:
        for row in cursor:
            for value in row:
                raw=value.encode() if isinstance(value,str) else value;h.update(len(raw).to_bytes(8,'little'));h.update(raw)
    finally:cursor.close()
    return h.hexdigest()

def ensure_bank(index,config):
    """Keep every compatible row, archive changed/retired rows before removing them."""
    db=index.db;marker=db.execute('SELECT value FROM metadata WHERE key=?',('teacher_bank_protocol',)).fetchone()
    if marker and marker[0]==BANK_PROTOCOL:return None
    if marker:raise ValueError('Unknown teacher-bank migration state; preserve the bank and review it')
    assets=read(ROOT/'schemas/teacher_assets.json')['teachers'];active=active_teachers();old=[tuple(r) for r in db.execute('SELECT teacher,signature,completed FROM teacher_runs ORDER BY teacher')]
    keep=[];reset=[]
    for teacher,signature,complete in old:
        expected=binding(teacher,assets[teacher]['files'],index.fingerprint,mapping(teacher)) if teacher in active else None
        if signature==expected:keep.append(teacher)
        elif teacher=='dwpose-l-384':raise ValueError('DWPose identity differs; no saved face labels were changed')
        else:reset.append(teacher)
    archive=None;archive_sha=None;before=coordinates_digest(db,'dwpose-l-384')
    db.commit();db.execute('PRAGMA synchronous=FULL')
    if reset:
        from .storage import Budget
        estimate=db.execute('SELECT COALESCE(SUM(length(id)+length(indices)+length(xy)+length(scores)+256),0) FROM pseudo').fetchone()[0]
        Budget(config).ensure(int(estimate*2)+16*1024**2)
        parent=workspace(config,'migrations');parent.mkdir(exist_ok=True)
        for number in range(1,10000):
            folder=parent/('five-teacher-001_'+str(number).zfill(3))
            try:folder.mkdir();break
            except FileExistsError:continue
        archive=folder/'legacy_teacher_bank.sqlite';temporary=folder/'legacy_teacher_bank.sqlite.writing'
        tables=['pseudo','teacher_runs','teacher_source_failures','teacher_transfer_receipts','teacher_image_sources','teacher_camera_sources']
        existing={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        with closing(sqlite3.connect(temporary)) as output:
            output.execute('PRAGMA journal_mode=DELETE');output.execute('PRAGMA synchronous=FULL')
            output.execute('CREATE TABLE archive_info(key TEXT PRIMARY KEY,value TEXT)')
            output.execute('INSERT INTO archive_info VALUES (?,?)',('dataset_fingerprint',index.fingerprint))
            output.execute('INSERT INTO archive_info VALUES (?,?)',('legacy_plan',json.dumps(read(ROOT/'schemas/teacher_plan_v0_2_legacy.json'))))
            for name in tables:
                if name not in existing:continue
                output.execute(db.execute('SELECT sql FROM sqlite_master WHERE type=? AND name=?',('table',name)).fetchone()[0])
                cursor=db.execute('SELECT * FROM '+name)
                try:
                    while True:
                        page=cursor.fetchmany(256)
                        if not page:break
                        output.executemany('INSERT INTO '+name+' VALUES ('+','.join('?' for _ in page[0])+')',[tuple(row) for row in page])
                finally:cursor.close()
            output.commit()
            if output.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise RuntimeError('Legacy teacher archive integrity failed; source labels retained')
        temporary.replace(archive);archive_sha=sha(archive)
        with closing(sqlite3.connect(archive)) as output:
            if output.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]!=db.execute('SELECT COUNT(*) FROM pseudo').fetchone()[0]:raise RuntimeError('Legacy archive row count differs; source labels retained')
            if coordinates_digest(output,'dwpose-l-384')!=before:raise RuntimeError('Legacy archive face bytes differ; source labels retained')
    result={'date':date.today().isoformat(),'protocol':BANK_PROTOCOL,'camera_policy':CAMERA_POLICY,'dataset_fingerprint':index.fingerprint,
        'preserved_teachers':keep,'archived_and_requeued_teachers':reset,'legacy_archive':str(archive.relative_to(Path(config['workspace']))) if archive else None,
        'legacy_archive_sha256':archive_sha,'dwpose_coordinates_sha256_before':before}
    try:
        db.execute('BEGIN IMMEDIATE')
        for teacher in reset:
            db.execute('DELETE FROM pseudo WHERE teacher=?',(teacher,));db.execute('DELETE FROM teacher_runs WHERE teacher=?',(teacher,))
            for name in ['teacher_source_failures','teacher_camera_sources']:
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",(name,)).fetchone():db.execute('DELETE FROM '+name+' WHERE teacher=?',(teacher,))
        if coordinates_digest(db,'dwpose-l-384')!=before:raise RuntimeError('Face label preservation check failed')
        result['dwpose_coordinates_sha256_after']=before
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('teacher_bank_protocol',BANK_PROTOCOL))
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('teacher_bank_migration',json.dumps(result)))
        db.commit()
    except BaseException:db.rollback();raise
    if archive:save(archive.parent/'migration.json',result)
    return result

def camera_tables(db):
    db.execute('CREATE TABLE IF NOT EXISTS teacher_camera_sources(teacher TEXT,id TEXT,kind TEXT,fov_degrees REAL,PRIMARY KEY(teacher,id))')

def camera_source(row):
    return ('provided_intrinsics',None) if row.get('intrinsic') is not None else ('default_fov_prior',DEFAULT_FOV)
