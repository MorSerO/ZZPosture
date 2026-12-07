"""Frozen teacher workers; one framework/model per process, never a student max prerequisite."""
from __future__ import annotations
import json,math,os,signal,sqlite3,threading,time
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,sha,digest,Log,workspace
from .data import Index
from .teacher_io import TeacherBudget as Budget,TeacherImageStore as ImageStore,existing_pages,prepared_events
from .teacher_sources import SourceFailures
from .teacher_protocol import binding,ensure_bank,camera_tables,camera_source,DEFAULT_FOV

def verify_files(root,entry,log):
    root=Path(root).resolve()
    for item in entry['files']:
        path=(root/item['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size!=item['bytes']:
            raise ValueError('Missing/incomplete teacher file: '+item['path'])
        log('Verifying teacher file',file=item['path'])
        if sha(path)!=item['sha256']:raise ValueError('Teacher file hash mismatch: '+item['path'])

class OnnxTeacher:
    def __init__(self,root,entry,run_dir,device='cuda',cpu_threads=4):
        import onnxruntime as ort
        from . import teacher_codec
        self.codec=teacher_codec;self.spec=entry['spec'];teacher_codec.cv2.setNumThreads(1)
        if device=='cuda':ort.preload_dlls(directory='')
        providers=[('CUDAExecutionProvider',{'use_tf32':0,'cudnn_conv_algo_search':'HEURISTIC','cudnn_conv_use_max_workspace':'0'}),'CPUExecutionProvider'] if device=='cuda' else ['CPUExecutionProvider']
        if device=='cuda' and 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('Teacher ONNX CUDA provider missing')
        opts=ort.SessionOptions();opts.intra_op_num_threads=int(cpu_threads);opts.inter_op_num_threads=1;opts.enable_profiling=device=='cuda';opts.profile_file_prefix=str(run_dir/'ort_temporary')
        self.session=ort.InferenceSession(str(Path(root)/entry['model_file']),sess_options=opts,providers=providers)
        self.session.disable_fallback();self.input=self.session.get_inputs()[0].name;self.probed=False;self.device=device;self.run_dir=run_dir
    def predict(self,image,box,intrinsic=None):
        # The verified codec accepts BGR input, then performs its declared RGB conversion.
        bgr=np.asarray(image,dtype=np.uint8)[:,:,::-1].copy()
        tensor,matrix,center,scale=self.codec.prepare_input(bgr,box,self.spec)
        raw=self.session.run(None,{self.input:tensor})
        if self.device=='cuda' and not self.probed:
            path=Path(self.session.end_profiling());events=read(path)
            result=self.codec.inspect_profile(events);path.unlink()
            result.pop('trace_file',None);result['raw_trace_retained']=False
            save(self.run_dir/'teacher_gpu_acceptance.json',result)
            if result['state']!='passed':raise RuntimeError('Teacher heavy operations were not fully verified on CUDA')
            self.probed=True
        return self.codec.decode(raw,self.spec,center,scale)

class SapiensTeacher:
    def __init__(self,root,entry,run_dir,device='cuda',cpu_threads=4):
        import torch
        from transformers import Sapiens2ForPoseEstimation,Sapiens2ImageProcessor
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Sapiens2 teacher requires CUDA')
        self.torch=torch;self.device='cuda:0' if device=='cuda' else 'cpu';self.run_dir=run_dir;torch.set_num_threads(int(cpu_threads))
        torch.backends.cuda.matmul.allow_tf32=False
        self.model=Sapiens2ForPoseEstimation.from_pretrained(str(root),local_files_only=True,use_safetensors=True,
             dtype=torch.bfloat16 if device=='cuda' else torch.float32,device_map={'':self.device},attn_implementation='sdpa').eval().requires_grad_(False)
        self.processor=Sapiens2ImageProcessor.from_pretrained(str(root),local_files_only=True)
        if self.processor.size!={'height':1024,'width':768}:raise ValueError('Wrong Sapiens2 teacher processor')
    def predict(self,image,box,intrinsic=None):
        torch=self.torch
        with torch.inference_mode():
            inputs=self.processor(images=image,boxes=[[list(map(float,box))]],return_tensors='pt')
            tensor=inputs['pixel_values'].to(self.device,dtype=next(self.model.parameters()).dtype)
            outputs=self.model(pixel_values=tensor)
            item=self.processor.post_process_pose_estimation(outputs,boxes=[[list(map(float,box))]],kernel_size=11,threshold=None)[0][0]
            xy=item['keypoints'].float().cpu().numpy();scores=item['scores'].float().cpu().numpy()
        if xy.shape!=(308,2):raise ValueError('Expected 308 native Sapiens2 points')
        return xy,scores

class MetrabsTeacher:
    def __init__(self,root,entry,run_dir,device='cuda',cpu_threads=4):
        os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
        import tensorflow as tf
        self.tf=tf;self.target='/GPU:0' if device=='cuda' else '/CPU:0'
        tf.config.threading.set_intra_op_parallelism_threads(int(cpu_threads));tf.config.threading.set_inter_op_parallelism_threads(1)
        gpus=tf.config.list_physical_devices('GPU')
        if device=='cuda' and not gpus:raise RuntimeError('TensorFlow GPU missing; explicit CPU mode is required to use CPU')
        if device=='cuda':tf.config.experimental.set_memory_growth(gpus[0],True)
        tf.config.experimental.enable_tensor_float_32_execution(False)
        with tf.device(self.target):self.model=tf.saved_model.load(str(root))
        names=self.model.per_skeleton_joint_names['gpa_34'].numpy().tolist()
        names=[p.decode() if isinstance(p,bytes) else str(p) for p in names]
        target='pelv,spin,spi1,spi2,spi3,neck,head,htop,rcla,rsho,relb,rwri,rhan,rfin,rthu,rthu2,lcla,lsho,lelb,lwri,lhan,lfin,lthu,lthu2,rhip,rkne,rank,rfoo,rtoe,lhip,lkne,lank,lfoo,ltoe'.split(',')
        aliases={n+'_gpa':n for n in target};names=[aliases.get(n,n) for n in names]
        if len(names)!=34 or set(names)!=set(target):raise ValueError('Teacher GPA34 semantics mismatch')
        self.indices=[names.index(n) for n in target]
        if int(self.model.crop_model.input_resolution.numpy())!=entry['input_hw'][0]:raise ValueError('Wrong teacher crop size')
        save(run_dir/'teacher_device.json',{'tensorflow':tf.__version__,'requested_device':device,'gpu_visible':bool(gpus),
                  'heavy_gpu_trace_verified':False,'note':'This label worker does not claim a TensorFlow speed benchmark'})
    def predict(self,image,box,intrinsic=None):
        tf=self.tf;box=np.array(box,float).copy();box[:2]-=box[2:]*.125;box[2:]*=1.25
        with tf.device(self.target):
            kwargs=dict(image=tf.convert_to_tensor(np.asarray(image),tf.uint8),boxes=tf.convert_to_tensor(box[None],tf.float32),distortion_coeffs=tf.zeros([5],tf.float32),
               extrinsic_matrix=tf.eye(4,dtype=tf.float32),world_up_vector=tf.constant([0.,-1.,0.]),default_fov_degrees=tf.constant(DEFAULT_FOV),
               internal_batch_size=tf.constant(1),antialias_factor=tf.constant(1),num_aug=tf.constant(1),average_aug=tf.constant(True),skeleton=tf.constant('gpa_34'))
            if intrinsic is not None:kwargs['intrinsic_matrix']=tf.convert_to_tensor(intrinsic,tf.float32)
            result=self.model.estimate_poses(**kwargs)
            value=result['poses2d'];value=value.to_tensor(float('nan')) if isinstance(value,tf.RaggedTensor) else value
            xy=np.asarray(value.numpy())[0,self.indices]
        return xy,np.full(34,np.nan,np.float32)

def label(request,run_dir):
    config=request['config'];args=request['args'];teacher=args['teacher'];log=Log(run_dir/'label.log')
    registry=read(ROOT/'schemas/teacher_assets.json');entry=registry['teachers'][teacher]
    locations=read(workspace(config,'teacher_locations.json'))
    if teacher not in locations:raise ValueError('Configure this teacher path with configure-teacher first')
    root=Path(locations[teacher]['root']);budget=Budget(config);index=None;store=None;stream=None;teacher_keys=[];old_signals={}
    if threading.current_thread() is threading.main_thread():
        def stop_requested(number,frame):raise KeyboardInterrupt('Teacher stop requested')
        for number in (signal.SIGINT,signal.SIGTERM):old_signals[number]=signal.getsignal(number);signal.signal(number,stop_requested)
    if root.resolve().is_relative_to((budget.cache/'teachers').resolve()):
        teacher_keys=['teacher:'+teacher+'/'+item['path'] for item in entry['files']];budget.pinned.update(teacher_keys)
    try:
        index=Index(config);migration=ensure_bank(index,config)
        if migration:save(run_dir/'teacher_bank_migration.json',migration)
        verify_files(root,entry,log);device=args.get('teacher_device','cuda')
        cls={'onnx':OnnxTeacher,'sapiens2':SapiensTeacher,'metrabs':MetrabsTeacher}[entry['backend']]
        model=cls(root,entry,run_dir,device,config.get('cpu_threads',4));budget.prime();store=ImageStore(budget)
        commit_every=int(config.get('teacher_commit_every',100));sync=config.get('teacher_sqlite_synchronous','NORMAL')
        if commit_every<1 or sync not in ('NORMAL','FULL','EXTRA'):raise ValueError('Invalid teacher persistence settings')
        index.db.execute('PRAGMA synchronous='+sync)
        plan=read(ROOT/'schemas/teacher_plan.json')['points'];selected=[]
        for p in plan:
            if p['primary_teacher']==teacher or p['review_teacher']==teacher:
                source=p['primary_source_index'] if p['primary_teacher']==teacher else p['review_source_index'];selected.append((p['target_index'],source))
        if not selected:raise ValueError('This teacher has no selected points in these groups')
        signature=binding(teacher,entry['files'],index.fingerprint,selected,device)
        previous=index.db.execute('SELECT * FROM teacher_runs WHERE teacher=?',(teacher,)).fetchone()
        if previous and previous['signature']!=signature:raise ValueError('Teacher cache identity changed; use a new workspace/index instead of mixing labels')
        total=index.count('train');completed=0;probe=int(args.get('probe') or 0)
        if not probe:index.db.execute('INSERT OR REPLACE INTO teacher_runs VALUES (?,?,0)',(teacher,signature));index.db.commit()
        def events():
            for row,saved in existing_pages(index,teacher,probe):
                yield row,'cached' if saved else 'image'
        workers=max(1,min(8,int(config.get('teacher_image_workers',config.get('image_workers',4)))))
        depth=max(workers,min(16,int(config.get('teacher_prefetch_depth',workers*2))))
        failures=SourceFailures(index,teacher if not probe else teacher+':probe:'+run_dir.name);start=time.perf_counter();last=start
        if entry['backend']=='metrabs':camera_tables(index.db);index.db.commit()
        counts={'new_labels':0,'cached_labels':0,'provided_camera_labels':0,'assumed_camera_labels':0,'source_failure_events':0};wait_s=predict_s=write_s=0.;window_new=0
        visited=0;consecutive_failures=set();circuit_open=False;paused=False
        log('Teacher input pipeline ready',teacher=teacher,image_workers=workers,prefetch_depth=depth,cpu_threads=config.get('cpu_threads',4),model_batch=1,models_parallel=1)
        for sweep in range(3):
            if sweep and not failures.count():break
            if sweep:log('Retrying deferred source images',teacher=teacher,retry_sweep=sweep,pending=failures.count())
            stream=prepared_events(events() if sweep==0 else failures.rows(),store,workers,depth,keep_open=True,stop_requested=lambda:(run_dir/'stop.request').exists())
            for row,status,image,wait in stream:
                if status=='paused':paused=True;break
                wait_s+=wait;visited+=1
                if status=='image_error':
                    details=failures.record(row,image);counts['source_failure_events']+=1;consecutive_failures.add(image.uri_sha256)
                    budget.note_label_write(len(json.dumps(details))+len(row['sample_id'])+len(teacher))
                    with (run_dir/'source_failure_events.jsonl').open('a',encoding='utf-8') as output:output.write(json.dumps(details)+'\n')
                    if counts['source_failure_events']<=10 or counts['source_failure_events']%100==0:log('Source image deferred; other samples continue',teacher=teacher,**details)
                else:
                    consecutive_failures.clear()
                    if status=='cached':counts['cached_labels']+=1
                    else:
                        box=row.get('bbox')
                        if box is None:
                            b=row['bbox_norm'];box=[b[0]*image.width,b[1]*image.height,b[2]*image.width,b[3]*image.height]
                        t=time.perf_counter();xy,scores=model.predict(image,box,row.get('intrinsic'));predict_s+=time.perf_counter()-t
                        xy=np.asarray(xy,np.float32);scores=np.asarray(scores,np.float32);indices=np.array([j for j,_ in selected],np.uint8);native=[j for _,j in selected];projected=xy[native]
                        if not np.isfinite(projected).all():raise ValueError('Non-finite teacher coordinates')
                        t=time.perf_counter()
                        if probe:
                            with (run_dir/'probe_predictions.jsonl').open('a',encoding='utf-8') as output:output.write(json.dumps({'sample_id':row['sample_id'],'target_indices':indices.tolist(),'xy':projected.tolist()},allow_nan=False)+'\n')
                        else:
                            values=(teacher,row['sample_id'],indices.tobytes(),projected.tobytes(),scores[native].tobytes())
                            index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?) ON CONFLICT(teacher,id) DO UPDATE SET indices=excluded.indices,xy=excluded.xy,scores=excluded.scores WHERE length(pseudo.indices)=0',values)
                            if entry['backend']=='metrabs':
                                kind,fov=camera_source(row);index.db.execute('INSERT OR REPLACE INTO teacher_camera_sources VALUES (?,?,?,?)',(teacher,row['sample_id'],kind,fov))
                            budget.note_label_write(sum(len(v) for v in values))
                            if (counts['new_labels']+1)%commit_every==0:index.db.commit()
                        failures.resolve(row['sample_id']);write_s+=time.perf_counter()-t;counts['new_labels']+=1;window_new+=1
                        if entry['backend']=='metrabs':counts['provided_camera_labels' if row.get('intrinsic') is not None else 'assumed_camera_labels']+=1
                    completed+=1
                if visited%100==0 or len(consecutive_failures)>=20:
                    index.db.commit();index.db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
                    budget.tick();now=time.perf_counter();new=max(1,counts['new_labels'])
                    stats={'teacher':teacher,'completed':completed,'valid_coordinate_records':completed,'total':total,'visited':visited,'pending_source_images':failures.count(),**counts,'new_people_per_second':window_new/max(now-last,1e-6),
                        'image_wait_ms':1000*wait_s/new,'pose_pipeline_ms':1000*predict_s/new,'label_write_ms':1000*write_s/new,**store.snapshot()}
                    log('Teacher progress',**stats);save(run_dir/'performance.json',stats);last=now;window_new=0
                if len(consecutive_failures)>=20:circuit_open=True;break
            stream.close();stream=None
            index.db.commit()
            if failures.count():budget.ensure(failures.count()*1024)
            failures.export(run_dir/'pending_sources.jsonl')
            if circuit_open or paused:break
        pending=failures.count();complete=not paused and not pending and not circuit_open and completed==(min(probe,total) if probe else total)
        if not probe:index.db.execute('INSERT OR REPLACE INTO teacher_runs VALUES (?,?,?)',(teacher,signature,int(complete)))
        index.db.commit();index.db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
        budget.tick(force=True)
        performance={'elapsed_seconds':time.perf_counter()-start,'image_wait_seconds':wait_s,'pose_pipeline_seconds':predict_s,'label_write_seconds':write_s,**counts,**store.snapshot()}
        save(run_dir/'performance.json',performance)
        save(run_dir/'summary.json',{'state':'paused' if paused else ('probe_only' if probe else 'complete') if complete else 'incomplete_source_images','teacher':teacher,'processed':completed,'total':total,
            'pending_source_images':pending,'source_circuit_open':circuit_open,'all_sample_ids_preserved':True,
            'mapping':selected,'cache_signature':signature,'unknown_camera_images_are_predicted':True,'performance':performance})
        if paused:log('Teacher paused; committed labels retained',teacher=teacher,processed=completed);return
        if not complete:raise RuntimeError('Teacher labels retained; '+str(pending)+' source records unresolved. See pending_sources.jsonl in this run. Re-run the same label command to resume; dataset was not reduced.')
        log('Teacher job finished',teacher=teacher,probe_only=bool(probe),processed=completed)
    except BaseException:
        if index is not None:
            try:index.db.commit()
            except sqlite3.Error:pass
        raise
    finally:
        try:
            if stream is not None:stream.close()
            if store is not None:store.close()
            if index is not None:index.close()
            budget.pinned.difference_update(teacher_keys);budget.close()
        finally:
            for number,handler in old_signals.items():signal.signal(number,handler)
