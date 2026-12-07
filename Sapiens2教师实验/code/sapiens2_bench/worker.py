from __future__ import annotations
from datetime import date
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import ImageDraw
from .io_utils import ROOT,read,save,sha,identity,csv_write,Log,seal,clean_line
from .runtime import configure_cache,dependencies,gpu_check
from .assets import verify_model
from .dataset import Dataset
from .metrics import Metrics
from .inference import load_session
from .ap_metrics import prediction,evaluate
from .reporting import evaluate_baselines,write_report
from .target69 import project69,evaluate69,json_coordinates

PROTOCOL='sapiens2-target69-public23-hf-v1'

def load_resume(path,signature,environment):
    if not path:return []
    path=Path(path).resolve();record=read(path/'run.json')
    seals=read(path/'checksums.json')
    for name in ['run.json','predictions308.jsonl']:
        if name not in seals or sha(path/name)!=seals[name]:raise ValueError('Resume source integrity check failed: '+name)
    if record['prediction_signature']!=signature:raise ValueError('Resume source model/data/code/protocol does not match')
    keys=['python','gpu_name','compute_capability','torch_cuda','packages','dtype']
    if any(record['environment'].get(k)!=environment.get(k) for k in keys):raise ValueError('Resume source environment differs; timings cannot be mixed')
    lines=(path/'predictions308.jsonl').read_text(encoding='utf-8').splitlines();rows=[]
    for index,line in enumerate(lines):
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index!=len(lines)-1:raise ValueError('Corrupt prediction journal')
    ids=[r['annotation_id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate resume prediction')
    return rows

def run(run_dir,config,images,warmup,resume_from=None):
    run_dir=Path(run_dir).resolve()
    if not run_dir.is_relative_to(ROOT/'runs'):raise ValueError('Run directory leaves the experiment')
    if Path(__file__).resolve()!=(run_dir/'code/code/sapiens2_bench/worker.py').resolve():
        raise RuntimeError('Use the public run/all command so the archived worker snapshot is executed')
    save(run_dir/'execution.json',{'worker_relative_path':Path(__file__).resolve().relative_to(run_dir).as_posix(),
                                 'worker_sha256':sha(__file__),'source_is_archived_snapshot':True})
    log=Log(run_dir/'console.log');started=perf_counter();state={'state':'running','date':date.today().isoformat()}
    save(run_dir/'state.json',state)
    try:
        configure_cache();dependencies();log('Dependencies accepted; verifying cohort and pinned model files.')
        dataset=Dataset(ROOT/config['data_dir']);schema=read(ROOT/'schema/public23.json')
        source_schema=read(ROOT/'schema/keypoints308.json');model_dir=ROOT/config['model_dir']
        target_alignment=read(ROOT/'schema/target69_alignment.json')
        model_lock=verify_model(model_dir,log);environment=gpu_check(config)
        image_ids=dataset.select(images);expected=dataset.expected(image_ids);expected_by_id={p.annotation_id:p for p in expected}
        source_hashes=read(run_dir/'source_hashes.json')
        signature=identity({'protocol':PROTOCOL,'config':config,'image_ids':image_ids,'annotation_ids':[p.annotation_id for p in expected],
                 'model':model_lock,'manifest':sha(dataset.root/'manifest.json'),'schema':sha(ROOT/'schema/public23.json'),
                 'target69':sha(ROOT/'schema/target69_alignment.json'),
                 'code':{k:v for k,v in source_hashes.items() if k.startswith('code/')}})
        record={'protocol':PROTOCOL,'images':images,'persons':len(expected),'dtype':config['dtype'],'flip':config['flip'],
                'environment':environment,'prediction_signature':signature,'config':config,'model_lock':model_lock,
                'public_mapping':schema,'native_schema_sha256':sha(ROOT/'schema/keypoints308.json'),
                'resume_from':Path(resume_from).name if resume_from else None}
        save(run_dir/'run.json',record);save(run_dir/'environment.json',environment)
        previous=load_resume(resume_from,signature,environment)
        record['resumed_persons']=len(previous);save(run_dir/'run.json',record)
        if any(r['annotation_id'] not in expected_by_id for r in previous):raise ValueError('Resume journal includes unexpected persons')
        session,model_details=load_session(model_dir,config,log)
        import torch
        first=expected[0];first_image=dataset.load_image(first.image_id)
        log('Running CUDA heavy-operation profiling on the first real person.')
        save(run_dir/'gpu_evidence.json',session.probe(first_image,first.bbox))
        log('GPU execution accepted; warmup count='+str(warmup))
        for step in range(warmup):
            session.infer(first_image,first.bbox)
            if (step+1)%10==0 or step+1==warmup:log(f'Warmup {step+1}/{warmup}')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        metrics=Metrics(expected,schema['names']);rows=[];ap_predictions=[];native_xy=[];native_scores=[]
        completed=set();mapping=np.array(schema['model_indices'],dtype=int)
        target_by_id={};target_xy_rows=[];target_score_rows=[];target_available_rows=[]
        def accept(row):
            person=expected_by_id[row['annotation_id']]
            if row['image_id']!=person.image_id:raise ValueError('Prediction image/person pairing mismatch')
            xy=np.asarray(row['keypoints_2d'],np.float32);scores=np.asarray(row['responses'],np.float32)
            if xy.shape!=(308,2) or scores.shape!=(308,) or not np.isfinite(xy).all() or not np.isfinite(scores).all():raise ValueError('Invalid native prediction journal')
            if person.annotation_id in completed:raise ValueError('Duplicate predicted person')
            timing=row['timing']
            for key in ['preprocess_ms','forward_ms','decode_ms','pipeline_ms','cuda_forward_ms']:
                if not isinstance(timing[key],(int,float)) or not np.isfinite(timing[key]) or timing[key]<0:raise ValueError('Invalid saved timing')
            if abs(sum(timing[k] for k in ['preprocess_ms','forward_ms','decode_ms'])-timing['pipeline_ms'])>1e-3:raise ValueError('Timing components do not sum to the pipeline')
            accuracy=metrics.add(person,xy[mapping]);ap_predictions.append(prediction(person,xy[mapping],scores[mapping]))
            rows.append({'image_id':person.image_id,'annotation_id':person.annotation_id,**accuracy,**timing,'prediction_source':row['prediction_source']})
            native_xy.append(xy);native_scores.append(scores);completed.add(person.annotation_id)
            projected,projected_scores,available=project69(xy,scores,target_alignment)
            target_by_id[person.annotation_id]=projected;target_xy_rows.append(projected);target_score_rows.append(projected_scores);target_available_rows.append(available)
        with (run_dir/'predictions308.jsonl').open('x',encoding='utf-8') as journal:
            for row in previous:
                accept(row);journal.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            journal.flush();loop_started=perf_counter();read_seconds=0.;first_saved=False;saved_faces=0
            face_indices=[p['target_index'] for p in target_alignment['points'] if p['target_id'].startswith('F')]
            for number,image_id in enumerate(image_ids,1):
                pending=[p for p in dataset.by_image[image_id] if p.annotation_id not in completed]
                if not pending:continue
                read_start=perf_counter();image=dataset.load_image(image_id);read_seconds+=perf_counter()-read_start
                for person in pending:
                    xy,scores,timing,raw=session.infer(image,person.bbox,retain_heatmap=not first_saved)
                    row={'image_id':image_id,'annotation_id':person.annotation_id,'bbox_xywh':person.bbox.tolist(),
                         'keypoints_2d':xy.tolist(),'responses':scores.tolist(),'timing':timing,'prediction_source':run_dir.name}
                    accept(row);journal.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');journal.flush()
                    if saved_faces<5 and person.mask69[face_indices].any():
                        review=image.copy();drawer=ImageDraw.Draw(review)
                        projected=target_by_id[person.annotation_id]
                        for point in target_alignment['points']:
                            i=point['target_index']
                            if not point['target_id'].startswith('F'):continue
                            if person.mask69[i]:
                                a,b=person.reference69[i];drawer.ellipse([a-1,b-1,a+1,b+1],fill='lime')
                            if point['model_index'] is not None:
                                a,b=map(float,projected[i]);drawer.ellipse([a-1,b-1,a+1,b+1],outline='blue',width=1)
                        ref=person.reference69[np.asarray(face_indices)[person.mask69[face_indices]]]
                        low=ref.min(axis=0);high=ref.max(axis=0);span=np.maximum(high-low,8)
                        box=(max(0,int(low[0]-span[0]*.3)),max(0,int(low[1]-span[1]*.3)),
                             min(image.width,int(high[0]+span[0]*.3)+1),min(image.height,int(high[1]+span[1]*.3)+1))
                        crop=review.crop(box);crop=crop.resize((crop.width*4,crop.height*4))
                        folder=run_dir/'alignment_checks';folder.mkdir(exist_ok=True)
                        crop.save(folder/f'face_{saved_faces+1:03d}.png');saved_faces+=1
                    if not first_saved:
                        np.savez_compressed(run_dir/'first_sample_heatmaps.npz',**raw)
                        overlay=image.copy();draw=ImageDraw.Draw(overlay)
                        for (x,y),valid in zip(person.reference,person.mask):
                            if valid:draw.ellipse([x-2,y-2,x+2,y+2],fill='lime')
                        for x,y in xy[mapping]:draw.ellipse([float(x)-2,float(y)-2,float(x)+2,float(y)+2],outline='orange',width=2)
                        overlay.save(run_dir/'first_sample_overlay.png');first_saved=True
                if number%config.get('log_every_images',5)==0 or number==images:
                    log(f'Images {number}/{images}; persons {len(completed)}/{len(expected)}; elapsed model loop {perf_counter()-loop_started:.1f}s')
            loop_seconds=perf_counter()-loop_started
        metrics.complete();csv_write(run_dir/'per_instance.csv',rows)
        np.savez_compressed(run_dir/'predictions308.npz',annotation_ids=np.array([r['annotation_id'] for r in rows]),
            image_ids=np.array([r['image_id'] for r in rows]),keypoints=np.stack(native_xy),responses=np.stack(native_scores))
        np.savez_compressed(run_dir/'predictions69.npz',annotation_ids=np.array([r['annotation_id'] for r in rows]),
             image_ids=np.array([r['image_id'] for r in rows]),keypoints=np.stack(target_xy_rows),responses=np.stack(target_score_rows),
             mapping_available=np.stack(target_available_rows))
        save(run_dir/'target69_alignment.json',target_alignment)
        save(run_dir/'target69.json',read(ROOT/'schema/target69.json'))
        with (run_dir/'predictions69.jsonl').open('w',encoding='utf-8') as stream:
            for row,xy,scores,available in zip(rows,target_xy_rows,target_score_rows,target_available_rows):
                stream.write(json.dumps({'image_id':row['image_id'],'annotation_id':row['annotation_id'],'keypoints_2d':json_coordinates(xy),
                   'responses':[float(v) if ok else None for v,ok in zip(scores,available)],'mapping_available':available.tolist()},allow_nan=False)+'\n')
        target_rows,target_groups=evaluate69(expected,target_by_id,target_alignment)
        csv_write(run_dir/'target69_per_point.csv',target_rows);csv_write(run_dir/'target69_groups.csv',target_groups)
        save(run_dir/'keypoints308.json',source_schema)
        save(run_dir/'teacher_cache.json',{'model_repo':model_lock['repo_id'],'model_revision':model_lock['revision'],
             'keypoints':69,'coordinate_space':'original image pixels','prediction_file':'predictions69.npz',
             'index_file':'target69_alignment.json','native_audit_file':'predictions308.npz','native_keypoints':308,
             'strict_mappings':23,'provisional_face_mappings':18,'unsupported_targets':28,
             'face_mappings_confirmed':False,'mapping_availability_is_not_visibility_or_correctness':True,
             'response_semantics':'raw model heatmap peak; not calibrated probability',
             'cohort_role':'evaluation and teacher selection; exclude from a new independent student training pool'})
        save(run_dir/'predictions.public23.coco.json',ap_predictions)
        log('Scoring body17 and foot6 AP; full-308 accuracy is not available from this reference set.')
        ap_rows,ap_text=evaluate(dataset.gt_for(image_ids),ap_predictions,schema['oks_sigmas'])
        (run_dir/'official_cocoeval.txt').write_text(ap_text,encoding='utf-8')
        baselines=evaluate_baselines(dataset,image_ids,schema,log)
        result=write_report(run_dir,metrics,ap_rows,rows,record,baselines,log,target_rows,target_groups)
        result.update({'state':'complete','images':images,'persons':len(expected),'protocol':PROTOCOL,
                       'model_details':model_details,'loop_seconds_this_invocation':loop_seconds,
                       'image_read_seconds_this_invocation':read_seconds,'resumed_persons':len(previous),
                       'peak_allocated_MiB':torch.cuda.max_memory_allocated()/1024**2,
                       'peak_reserved_MiB':torch.cuda.max_memory_reserved()/1024**2,'wall_seconds':perf_counter()-started})
        total_persons=len(dataset.persons);mean_ms=result['runtime']['pipeline_ms']['mean']
        save(run_dir/'runtime_estimate.json',{'scope':'model pipeline only; excludes loading, scoring and output',
             'target_images':len(dataset.image_ids),'target_persons':total_persons,'projected_pipeline_seconds':total_persons*mean_ms/1000,
             'observed_persons':len(rows),'same_gpu_dtype_flip_required':True})
        save(run_dir/'summary.json',result);save(run_dir/'state.json',{'state':'complete','date':date.today().isoformat()})
        seal(run_dir);log('Completed '+run_dir.name+'; model-only full-cohort estimate '+f'{total_persons*mean_ms/60000:.1f} minutes')
        return result
    except BaseException as error:
        log('FAILED: '+type(error).__name__+' '+clean_line(str(error)))
        save(run_dir/'failure.json',{'state':'failed','date':date.today().isoformat(),'error_type':type(error).__name__,'message':clean_line(str(error)),
             'partial_predictions_are_not_a_complete_score':True})
        save(run_dir/'state.json',{'state':'failed','date':date.today().isoformat()});seal(run_dir)
        raise
