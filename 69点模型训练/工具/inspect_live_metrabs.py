"""Read-only live audit; never interrupts or alters the annotation workspace."""
import json,math,sqlite3,struct,time
from contextlib import closing
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1];LOCAL=BASE.parent/'本地教师标注';WORK=LOCAL/'work'
def snapshot():
    pointer=json.loads((WORK/'latest_shared.json').read_text());run=WORK/pointer['run'];request=json.loads((run/'request.json').read_text());teacher=request['args']['teacher']
    with closing(sqlite3.connect((WORK/'data/index.sqlite').as_uri()+'?mode=ro',uri=True,timeout=10)) as db:
        db.execute('PRAGMA query_only=ON');db.execute('BEGIN')
        rows=db.execute('SELECT p.id,p.indices,p.xy,p.scores,c.kind,c.fov_degrees FROM pseudo p LEFT JOIN teacher_camera_sources c ON c.teacher=p.teacher AND c.id=p.id WHERE p.teacher=?',(teacher,)).fetchall()
        finite=shape=assumed=provided=bad_camera=0
        for sample_id,indices,xy,scores,kind,fov in rows:
            shape+=indices==bytes(range(61,69)) and len(xy)==64 and len(scores)==32
            finite+=len(xy)==64 and all(math.isfinite(v) for v in struct.unpack('<16f',xy))
            if kind=='default_fov_prior' and fov==55.:assumed+=1
            elif kind=='provided_intrinsics' and fov is None:provided+=1
            else:bad_camera+=1
        errors=[];normalized=[];gt_people=0
        for xy,payload in db.execute('SELECT p.xy,s.payload FROM pseudo p JOIN teacher_camera_sources c ON c.teacher=p.teacher AND c.id=p.id JOIN samples s ON s.id=p.id WHERE p.teacher=? AND c.kind=?',(teacher,'provided_intrinsics')):
            row=json.loads(payload);mask=np.asarray(row['reference_mask'][61:69],bool)
            if not mask.any():continue
            pred=np.frombuffer(xy,dtype='<f4').reshape(8,2);truth=np.asarray(row['keypoints'][61:69],float);distance=np.linalg.norm(pred-truth,axis=1)[mask]
            box=row['bbox'];diag=math.hypot(box[2],box[3]);errors.extend(distance.tolist());normalized.extend((distance/diag).tolist());gt_people+=1
        failed=db.execute('SELECT COUNT(*) FROM teacher_source_failures WHERE teacher=?',(teacher,)).fetchone()[0]
        dwpose=db.execute('SELECT COUNT(*) FROM pseudo WHERE teacher=? AND length(indices)>0',('dwpose-l-384',)).fetchone()[0]
    result={'run':run.name,'teacher':teacher,'state':json.loads((run/'state.json').read_text())['state'],'saved_coordinate_records':len(rows),
        'all_have_exact_8x2_float32_coordinates':shape==len(rows),'all_coordinates_finite':finite==len(rows),
        'assumed_camera_records':assumed,'provided_camera_records':provided,'bad_camera_provenance_records':bad_camera,
        'empty_coordinate_records':sum(not r[1] for r in rows),'pending_source_records':failed,'dwpose_records_retained':dwpose,
        'commit_every':request['config'].get('teacher_commit_every'),'sqlite_synchronous':request['config'].get('teacher_sqlite_synchronous')}
    if errors:result['gpa_training_reference_consistency']={'people':gt_people,'valid_points':len(errors),'mean_error_px':float(np.mean(errors)),
        'pck_bboxdiag_005_pct':float(np.mean(np.asarray(normalized)<=.05)*100),'not_independent_test_accuracy':True}
    return result
def main():
    audit=BASE/'验收记录'
    for n in range(1,10000):
        folder=audit/('live_metrabs_2026-11-15_'+str(n).zfill(3))
        try:folder.mkdir();break
        except FileExistsError:continue
    first=snapshot();print('FIRST',json.dumps(first),flush=True)
    time.sleep(12)
    second=snapshot();growth=second['saved_coordinate_records']-first['saved_coordinate_records']
    result={'date':'2026-11-15','audit':'read_only_live_annotation','first':first,'second':second,'new_committed_rows_between_checks':growth,
        'workspace_mutated':False,'process_interrupted':False,'no_new_inference_requested':True}
    (folder/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print('FINAL',json.dumps(result),flush=True)
if __name__=='__main__':main()
