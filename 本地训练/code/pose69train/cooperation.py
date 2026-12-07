"""Validated single-teacher transfer between independent workspaces."""
from __future__ import annotations
from contextlib import closing, nullcontext
from datetime import date
import hashlib,json,math,os,re,sqlite3,struct,time
from pathlib import Path
from .common import ROOT,canonical,configuration,digest,exclusive,new_run,read,save,sha,workspace
from .storage import Budget
from .image_cache import image_uri_key
from .teacher_protocol import active_teachers,binding,ensure_bank,camera_tables,camera_source,CAMERA_POLICY

FORMAT='pose69-teacher-transfer-v1'
def require(value,message):
    if not value:raise ValueError(message)
def connect_ro(path):return sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
def mapping(teacher):
    points=read(ROOT/'schemas/teacher_plan.json')['points']
    result=[(p['target_index'],p['primary_source_index'] if p['primary_teacher']==teacher else p['review_source_index'])
            for p in points if teacher in (p['primary_teacher'],p['review_teacher'])]
    require(teacher in active_teachers() and result,'Teacher is outside the active five-family plan');return result
def signature(teacher,fingerprint):
    entry=read(ROOT/'schemas/teacher_assets.json')['teachers'][teacher]
    return binding(teacher,entry['files'],fingerprint,mapping(teacher))
def row_hash(record):
    sample_id,role,group,bucket,gt,payload=record;row=json.loads(payload)
    require(row['sample_id']==sample_id and row['role']==role,'Sample index and payload disagree')
    uri=row['image_uri']
    if not uri.startswith(('https://','http://')):
        content=row.get('image_sha256','')
        require(re.fullmatch('[0-9a-f]{64}',content) is not None,'A local image needs its fixed source SHA256 for portable exchange: '+sample_id)
        row['image_uri']={'content_sha256':content}
    return digest({'row':row,'index_role':role,'group':group,'bucket':bucket,'gt':gt})
def identity(db):
    fingerprint=db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()[0]
    h=hashlib.sha256();roles={};intrinsics=0;count=0
    for record in db.execute('SELECT id,role,grp,bucket,gt,payload FROM samples ORDER BY id'):
        sample_id,role,group,bucket,gt,payload=record
        h.update(canonical([sample_id,row_hash(record)]));count+=1;roles[role]=roles.get(role,0)+1
        if role=='train' and json.loads(payload).get('intrinsic') is not None:intrinsics+=1
    return {'portable_sha256':h.hexdigest(),'native_fingerprint':fingerprint,'records':count,'roles':roles,'train_with_intrinsics':intrinsics}
def cached_identity(db,config):
    fingerprint=db.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()[0]
    path=workspace(config,'exchange/identities',fingerprint+'.json')
    if path.exists():
        value=read(path);require(value['native_fingerprint']==fingerprint,'Identity cache mismatch');return value
    value=identity(db);save(path,value);return value
def lineage(db,teacher):
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")};result={}
    if 'teacher_transfer_receipts' in tables:
        for payload, in db.execute('SELECT payload FROM teacher_transfer_receipts WHERE teacher=?',(teacher,)):
            item=json.loads(payload)
            for parent in item.get('lineage',[]):result[parent['source_packet_sha256']]=parent
            parent={k:item[k] for k in ['source_packet_sha256','producer_id','source_native_fingerprint','source_teacher_signature','source_code']}
            result[parent['source_packet_sha256']]=parent
    return [result[k] for k in sorted(result)]
def export_labels(config,teacher,producer='worker-a'):
    require(re.fullmatch('[A-Za-z0-9_-]{1,40}',producer) is not None,'Use a neutral worker ID containing letters, digits, underscores or hyphens')
    with exclusive(workspace(config,'locks/gpu.lock')),closing(connect_ro(workspace(config,'data/index.sqlite'))) as db:
        from .data import Index
        upgrade=Index(config)
        try:ensure_bank(upgrade,config)
        finally:upgrade.close()
        db.execute('BEGIN');profile=cached_identity(db,config);binding=signature(teacher,profile['native_fingerprint'])
        previous=db.execute('SELECT signature,completed FROM teacher_runs WHERE teacher=?',(teacher,)).fetchone()
        require(previous and previous[0]==binding,'Teacher is absent or its native CUDA/model/data signature differs')
        count=db.execute('SELECT COUNT(*) FROM pseudo WHERE teacher=?',(teacher,)).fetchone()[0];require(count>0,'This teacher has no saved labels yet')
        target=workspace(config,'exchange/outgoing',teacher+'.pose69.sqlite');target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.writing');require(not temporary.exists(),'An unfinished export exists; preserve it for review before retrying')
        Budget(config).ensure(count*(len(mapping(teacher))*12+512)+8*1024**2)
        entry=read(ROOT/'schemas/teacher_assets.json')['teachers'][teacher]
        origins={}
        if workspace(config,'cache.sqlite').exists():
            with closing(connect_ro(workspace(config,'cache.sqlite'))) as cache_db:
                origins=dict(cache_db.execute('SELECT key,raw_sha FROM origins'))
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'teacher_image_sources' in tables:origins.update(dict(db.execute('SELECT uri_key,raw_sha256 FROM teacher_image_sources')))
        cameras={}
        if teacher.startswith('metrabs-'):
            require('teacher_camera_sources' in tables,'Full-image camera provenance is absent; finish the upgraded worker first')
            cameras={r[0]:(r[1],r[2]) for r in db.execute('SELECT id,kind,fov_degrees FROM teacher_camera_sources WHERE teacher=?',(teacher,))}
        manifest={'format':FORMAT,'date':date.today().isoformat(),'teacher':teacher,'producer_id':producer,'dataset':profile,
            'teacher_package_fingerprint':digest(entry['files']),'target_schema_fingerprint':digest(read(ROOT/'schemas/target69.json')),
            'mapping':mapping(teacher),'source_teacher_signature':binding,'source_complete_flag':int(previous[1]),'records':count,'teacher_recipe':'0.3',
            'camera_policy':CAMERA_POLICY if teacher.startswith('metrabs-') else None,
            'byte_order':'little','requested_device':'cuda','source_code':{p.name:sha(p) for p in (ROOT/'code/pose69train').glob('*.py')},'lineage':lineage(db,teacher)}
        try:
            with closing(sqlite3.connect(temporary)) as out:
                out.executescript('PRAGMA journal_mode=DELETE;PRAGMA synchronous=FULL;CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);'
                    'CREATE TABLE predictions(id TEXT PRIMARY KEY,indices BLOB,xy BLOB,scores BLOB,sample_hash TEXT);'
                    'CREATE TABLE image_sources(image_key TEXT PRIMARY KEY,raw_sha256 TEXT);CREATE TABLE camera_sources(id TEXT PRIMARY KEY,kind TEXT,fov_degrees REAL);')
                out.execute('INSERT INTO metadata VALUES (?,?)',('manifest',json.dumps(manifest,separators=(',',':'))))
                cursor=db.execute('SELECT p.id,p.indices,p.xy,p.scores,s.id,s.role,s.grp,s.bucket,s.gt,s.payload FROM pseudo p '
                    'JOIN samples s ON s.id=p.id WHERE p.teacher=? ORDER BY p.id',(teacher,))
                try:
                    while True:
                        page=cursor.fetchmany(256)
                        if not page:break
                        rows=[]
                        for item in page:
                            require(item[5]=='train','An exported label targets a non-training record')
                            rows.append((*item[:4],row_hash(item[4:])))
                            if teacher.startswith('metrabs-'):
                                require(bool(item[1]) and item[0] in cameras,'Empty legacy rows cannot be exported as complete bone labels')
                                require(cameras[item[0]]==camera_source(json.loads(item[-1])),'Camera provenance differs from source sample')
                                out.execute('INSERT INTO camera_sources VALUES (?,?,?)',(item[0],*cameras[item[0]]))
                            if item[1]:
                                sample=json.loads(item[-1]);expected=sample.get('image_sha256') or origins.get(image_uri_key(sample['image_uri']))
                                require(expected and re.fullmatch('[0-9a-f]{64}',expected),'Missing original image SHA for computed labels: '+item[0])
                                old=out.execute('SELECT raw_sha256 FROM image_sources WHERE image_key=?',(sample['image_key'],)).fetchone()
                                require(not old or old[0]==expected,'One source image has conflicting content hashes')
                                out.execute('INSERT OR IGNORE INTO image_sources VALUES (?,?)',(sample['image_key'],expected))
                        out.executemany('INSERT INTO predictions VALUES (?,?,?,?,?)',rows)
                finally:cursor.close()
                out.commit();require(out.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==count,'Export row count mismatch')
                require(out.execute('PRAGMA quick_check').fetchone()[0]=='ok','Export integrity failed')
            os.replace(temporary,target)
        except BaseException:
            if temporary.exists():temporary.unlink()
            raise
        receipt={'format':FORMAT,'date':date.today().isoformat(),'teacher':teacher,'producer_id':producer,'bytes':target.stat().st_size,
            'sha256':sha(target),'records':count,'portable_dataset_sha256':profile['portable_sha256'],'file':target.name}
        save(target.with_suffix(target.suffix+'.json'),receipt)
        from .cli import snapshot
        audit_run=new_run(config,'shared','label_export');source_signature=snapshot(audit_run)
        save(audit_run/'request.json',{'command':'label_export','teacher':teacher,'source_signature':source_signature,'config':config})
        save(audit_run/'summary.json',{'state':'complete',**receipt})
        print('LABEL EXPORT COMPLETE',json.dumps(receipt),flush=True);print('Download both:',str(target),str(target)+'.json',flush=True);return receipt
def _validate_prediction(teacher,indices,xy,scores,payload,expected):
    require(indices==expected,'Imported target indices differ from the active teacher mapping')
    require(len(xy)==len(indices)*8 and len(scores)==len(indices)*4,'Imported coordinate/response size mismatch')
    require(all(math.isfinite(x) for pair in struct.iter_unpack('<ff',xy) for x in pair),'Imported coordinates must be finite')
def import_labels(config,path,*,lock_held=False):
    path=Path(path).resolve();sidecar=path.with_suffix(path.suffix+'.json');require(sidecar.is_file(),'Upload the .sqlite.json checksum receipt together with the label file')
    receipt=read(sidecar);packet_hash=sha(path)
    require(path.stat().st_size==receipt['bytes'] and packet_hash==receipt['sha256'],'Transfer file checksum mismatch')
    # The batch handoff holds the same workspace lock across all packet imports.
    lock = nullcontext() if lock_held else exclusive(workspace(config, 'locks/gpu.lock'))
    with lock,closing(connect_ro(path)) as incoming:
        require(incoming.execute('PRAGMA quick_check').fetchone()[0]=='ok','Transfer database integrity failed')
        manifest=json.loads(incoming.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0]);teacher=manifest['teacher']
        require(teacher in active_teachers(),'Teacher is retired from the active five-family recipe')
        require(manifest['format']==FORMAT and receipt['format']==FORMAT and receipt['teacher']==teacher,'Transfer format/teacher mismatch')
        entry=read(ROOT/'schemas/teacher_assets.json')['teachers'][teacher];expected_indices=bytes(j for j,_ in mapping(teacher))
        require(manifest['teacher_package_fingerprint']==digest(entry['files']),'Transfer uses different model weights')
        require(manifest['mapping']==[list(p) for p in mapping(teacher)],'Transfer point mapping differs')
        require(manifest['target_schema_fingerprint']==digest(read(ROOT/'schemas/target69.json')),'Target point schema differs')
        require(manifest['byte_order']=='little' and manifest['requested_device']=='cuda','Only this CUDA/little-endian annotation protocol can be merged')
        require(manifest['source_teacher_signature']==signature(teacher,manifest['dataset']['native_fingerprint']),'Source teacher identity is not the original CUDA binding')
        count=incoming.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
        image_sources=dict(incoming.execute('SELECT image_key,raw_sha256 FROM image_sources'))
        imported_cameras={}
        if teacher.startswith('metrabs-'):
            require(manifest.get('camera_policy')==CAMERA_POLICY,'Old camera-skipping labels need an upgraded source worker')
            imported_cameras={r[0]:(r[1],r[2]) for r in incoming.execute('SELECT id,kind,fov_degrees FROM camera_sources')}
        require(count==manifest['records']==receipt['records'],'Transfer row count differs')
        from .data import Index
        upgrade=Index(config)
        try:ensure_bank(upgrade,config);profile=cached_identity(upgrade.db,config)
        finally:upgrade.close()
        require(profile['portable_sha256']==manifest['dataset']['portable_sha256']==receipt['portable_dataset_sha256'],'Training samples/splits/references differ; nothing imported')
        Budget(config).ensure(path.stat().st_size*4+16*1024**2)
        db=sqlite3.connect(workspace(config,'data/index.sqlite').as_uri()+'?mode=rw',uri=True,timeout=120);db.execute('PRAGMA synchronous=FULL');binding=signature(teacher,profile['native_fingerprint'])
        added=duplicates=0
        try:
            previous=db.execute('SELECT signature FROM teacher_runs WHERE teacher=?',(teacher,)).fetchone()
            require(not previous or previous[0]==binding,'Destination teacher binding differs; preserve existing labels')
            db.execute('ATTACH DATABASE ? AS transfer',(path.as_uri()+'?mode=ro',));db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS teacher_transfer_receipts(sha256 TEXT PRIMARY KEY,teacher TEXT,payload TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS teacher_image_sources(uri_key TEXT PRIMARY KEY,image_key TEXT,raw_sha256 TEXT)')
            if teacher.startswith('metrabs-'):camera_tables(db)
            known_origins={}
            if workspace(config,'cache.sqlite').exists():
                with closing(connect_ro(workspace(config,'cache.sqlite'))) as cache_db:known_origins=dict(cache_db.execute('SELECT key,raw_sha FROM origins'))
            bound_images=dict(db.execute('SELECT uri_key,raw_sha256 FROM teacher_image_sources'))
            after=None
            while True:
                params=[teacher]
                sql='SELECT p.id,p.indices,p.xy,p.scores,p.sample_hash,s.id,s.role,s.grp,s.bucket,s.gt,s.payload,old.indices,old.xy,old.scores '
                sql+='FROM transfer.predictions p LEFT JOIN samples s ON s.id=p.id LEFT JOIN pseudo old ON old.teacher=? AND old.id=p.id'
                if after is not None:sql+=' WHERE p.id>?';params.append(after)
                cursor=db.execute(sql+' ORDER BY p.id LIMIT 256',params)
                try:page=cursor.fetchall()
                finally:cursor.close()
                if not page:break
                after=page[-1][0]
                for item in page:
                    sample_id,indices,xy,scores,expected=item[:5]
                    require(item[5] is not None and item[6]=='train','Transfer contains an unknown/non-training sample')
                    require(row_hash(item[5:11])==expected,'Sample content differs: '+sample_id)
                    _validate_prediction(teacher,indices,xy,scores,item[10],expected_indices)
                    if teacher.startswith('metrabs-'):
                        expected_camera=camera_source(json.loads(item[10]));require(imported_cameras.get(sample_id)==expected_camera,'Imported camera-assumption provenance differs')
                        db.execute('INSERT OR REPLACE INTO teacher_camera_sources VALUES (?,?,?,?)',(teacher,sample_id,*expected_camera))
                    if indices:
                        sample=json.loads(item[10]);key=image_uri_key(sample['image_uri']);raw_sha=image_sources.get(sample['image_key'])
                        require(raw_sha and re.fullmatch('[0-9a-f]{64}',raw_sha),'Computed labels lack original image identity')
                        require(not sample.get('image_sha256') or sample['image_sha256']==raw_sha,'Imported source image bytes differ from fixed sample reference')
                        require(not known_origins.get(key) or known_origins[key]==raw_sha,'Destination cached image bytes differ from source teacher image')
                        require(not bound_images.get(key) or bound_images[key]==raw_sha,'Different teachers used different original image bytes')
                        if key not in bound_images:
                            db.execute('INSERT INTO teacher_image_sources VALUES (?,?,?)',(key,sample['image_key'],raw_sha));bound_images[key]=raw_sha
                    if item[11] is not None:
                        require(tuple(item[11:14])==(indices,xy,scores),'Conflicting existing label; transaction rolled back: '+sample_id);duplicates+=1
                    else:db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',(teacher,sample_id,indices,xy,scores));added+=1
            n=profile['roles'].get('train',0);covered,valid=db.execute('SELECT COUNT(*),COALESCE(SUM(length(indices)>0),0) FROM pseudo WHERE teacher=?',(teacher,)).fetchone()
            expected_valid=n
            complete=int(covered==n and valid==expected_valid)
            db.execute('INSERT OR REPLACE INTO teacher_runs VALUES (?,?,?)',(teacher,binding,complete))
            tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'teacher_source_failures' in tables:db.execute('DELETE FROM teacher_source_failures WHERE teacher=? AND id IN (SELECT id FROM transfer.predictions)',(teacher,))
            result={'date':date.today().isoformat(),'state':'complete','teacher':teacher,'source_packet_sha256':packet_hash,'producer_id':manifest['producer_id'],
                'source_native_fingerprint':manifest['dataset']['native_fingerprint'],'source_teacher_signature':manifest['source_teacher_signature'],
                'destination_native_fingerprint':profile['native_fingerprint'],'destination_teacher_signature':binding,'portable_dataset_sha256':profile['portable_sha256'],
                'new_rows':added,'identical_existing_rows':duplicates,'total_saved_rows':covered,'expected_rows':n,'teacher_complete':bool(complete),
                'all_existing_labels_preserved':True,'source_code':manifest['source_code'],'lineage':manifest.get('lineage',[])}
            db.execute('INSERT OR REPLACE INTO teacher_transfer_receipts VALUES (?,?,?)',(packet_hash,teacher,json.dumps(result)))
            db.commit();db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
        except BaseException:db.rollback();raise
        finally:db.close()
        from .cli import snapshot
        run=new_run(config,'shared','label_import');source_signature=snapshot(run)
        save(run/'request.json',{'command':'label_import','teacher':teacher,'packet_sha256':packet_hash,'source_signature':source_signature,'config':config})
        save(run/'summary.json',result)
        display={k:result[k] for k in ['teacher','new_rows','identical_existing_rows','total_saved_rows','expected_rows','teacher_complete']}
        print('LABEL IMPORT COMPLETE',json.dumps(display),flush=True);print('Import audit:',str(run),flush=True);return result
def pause(config,wait_seconds=60):
    pointer=workspace(config,'latest_shared.json');require(pointer.exists(),'No teacher run exists in this workspace')
    run=workspace(config,read(pointer)['run']);request=read(run/'request.json');require(request['args']['command']=='label','Latest shared run is not teacher labelling')
    state=read(run/'state.json').get('state') if (run/'state.json').exists() else 'starting'
    if state in ('paused','complete','probe_only','failed'):print('Teacher is already stopped:',state,run.name,flush=True);return 0
    save(run/'stop.request',{'reason':'user_requested_pause','teacher':request['args']['teacher']});start=time.perf_counter()
    while time.perf_counter()-start<wait_seconds:
        state=read(run/'state.json').get('state') if (run/'state.json').exists() else 'starting'
        if state in ('paused','complete','probe_only','failed'):print('TEACHER PAUSE CONFIRMED',state,run.name,flush=True);return 0
        time.sleep(.25)
    print('Pause requested; a current input/model operation is still finishing. Recheck status before export or another task.',flush=True);return 1
def status(config):
    with closing(connect_ro(workspace(config,'data/index.sqlite'))) as db:
        rows=db.execute('SELECT t.teacher,t.completed,COUNT(p.id),COALESCE(SUM(length(p.indices)>0),0) FROM teacher_runs t LEFT JOIN pseudo p ON p.teacher=t.teacher GROUP BY t.teacher,t.completed ORDER BY t.teacher').fetchall()
        total=db.execute("SELECT COUNT(*) FROM samples WHERE role='train'").fetchone()[0]
    saved={r[0]:r for r in rows};result=[]
    for teacher in sorted(active_teachers()):
        r=saved.get(teacher,(teacher,0,0,0))
        result.append({'teacher':teacher,'complete':bool(r[1]) and r[3]==total and r[2]==r[3],
            'valid_coordinate_records':r[3],'expected_records':total,'remaining_records':max(0,total-r[3]),'legacy_empty_records':r[2]-r[3]})
    print(json.dumps(result,indent=2),flush=True);return result
