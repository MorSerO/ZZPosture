"""Frozen teacher workers; one framework/model per process, never a student max prerequisite."""
from __future__ import annotations
import json,math,os,sqlite3,time
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,sha,digest,Log,workspace
from .data import Index
from .storage import Budget,ImageStore

def verify_files(root,entry,log):
    root=Path(root).resolve()
    for item in entry['files']:
        path=(root/item['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size!=item['bytes']:
            raise ValueError('Missing/incomplete teacher file: '+item['path'])
        log('Verifying teacher file',file=item['path'])
        if sha(path)!=item['sha256']:raise ValueError('Teacher file hash mismatch: '+item['path'])

class OnnxTeacher:
    def __init__(self,root,entry,run_dir,device='cuda'):
        import onnxruntime as ort
        from . import teacher_codec
        self.codec=teacher_codec;self.spec=entry['spec']
        if device=='cuda':ort.preload_dlls(directory='')
        providers=[('CUDAExecutionProvider',{'use_tf32':0,'cudnn_conv_algo_search':'HEURISTIC','cudnn_conv_use_max_workspace':'0'}),'CPUExecutionProvider'] if device=='cuda' else ['CPUExecutionProvider']
        if device=='cuda' and 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('Teacher ONNX CUDA provider missing')
        opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.enable_profiling=device=='cuda';opts.profile_file_prefix=str(run_dir/'ort_temporary')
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
    def __init__(self,root,entry,run_dir,device='cuda'):
        import torch
        from transformers import Sapiens2ForPoseEstimation,Sapiens2ImageProcessor
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Sapiens2 teacher requires CUDA')
        self.torch=torch;self.device='cuda:0' if device=='cuda' else 'cpu';self.run_dir=run_dir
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
    def __init__(self,root,entry,run_dir,device='cuda'):
        os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
        import tensorflow as tf
        self.tf=tf;self.target='/GPU:0' if device=='cuda' else '/CPU:0'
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
        if intrinsic is None:raise ValueError('GPA pseudo-labels require supplied camera intrinsics; unknown-camera transfer is not silently assumed')
        tf=self.tf;box=np.array(box,float).copy();box[:2]-=box[2:]*.125;box[2:]*=1.25
        with tf.device(self.target):
            result=self.model.estimate_poses(image=tf.convert_to_tensor(np.asarray(image),tf.uint8),boxes=tf.convert_to_tensor(box[None],tf.float32),
               intrinsic_matrix=tf.convert_to_tensor(intrinsic,tf.float32),distortion_coeffs=tf.zeros([5],tf.float32),
               extrinsic_matrix=tf.eye(4,dtype=tf.float32),world_up_vector=tf.constant([0.,-1.,0.]),default_fov_degrees=tf.constant(55.),
               internal_batch_size=tf.constant(1),antialias_factor=tf.constant(1),num_aug=tf.constant(1),average_aug=tf.constant(True),skeleton=tf.constant('gpa_34'))
            value=result['poses2d'];value=value.to_tensor(float('nan')) if isinstance(value,tf.RaggedTensor) else value
            xy=np.asarray(value.numpy())[0,self.indices]
        return xy,np.full(34,np.nan,np.float32)

def label(request,run_dir):
    config=request['config'];args=request['args'];teacher=args['teacher'];log=Log(run_dir/'label.log')
    registry=read(ROOT/'schemas/teacher_assets.json');entry=registry['teachers'][teacher]
    locations=read(workspace(config,'teacher_locations.json'))
    if teacher not in locations:raise ValueError('Configure this teacher path with configure-teacher first')
    root=Path(locations[teacher]['root']);budget=Budget(config)
    if root.resolve().is_relative_to((budget.cache/'teachers').resolve()):
        budget.pinned.update('teacher:'+teacher+'/'+item['path'] for item in entry['files'])
    verify_files(root,entry,log)
    device=args.get('teacher_device','cuda')
    cls={'onnx':OnnxTeacher,'sapiens2':SapiensTeacher,'metrabs':MetrabsTeacher}[entry['backend']]
    model=cls(root,entry,run_dir,device);index=Index(config);store=ImageStore(Budget(config))
    plan=read(ROOT/'schemas/teacher_plan.json')['points'];mode=args.get('label_mode','reviewed')
    selected=[]
    for p in plan:
        if p['primary_teacher']==teacher or p['review_teacher']==teacher:
            source=p['primary_source_index'] if p['primary_teacher']==teacher else p['review_source_index']
            selected.append((p['target_index'],source))
    if not selected:raise ValueError('This teacher has no selected points in these groups')
    signature=digest({'teacher':teacher,'files':entry['files'],'dataset':index.fingerprint,'mapping':selected,'device':device})
    previous=index.db.execute('SELECT * FROM teacher_runs WHERE teacher=?',(teacher,)).fetchone()
    if previous and previous['signature']!=signature:raise ValueError('Teacher cache identity changed; use a new workspace/index instead of mixing labels')
    total=index.count('train');completed=0;probe=int(args.get('probe') or 0)
    if not probe:
        index.db.execute('INSERT OR REPLACE INTO teacher_runs VALUES (?,?,0)',(teacher,signature));index.db.commit()
    for row in index.rows('train',shuffle=False):
        if not probe and index.db.execute('SELECT 1 FROM pseudo WHERE teacher=? AND id=?',(teacher,row['sample_id'])).fetchone():completed+=1;continue
        if entry['backend']=='metrabs' and row.get('intrinsic') is None:
            # Keep this group's supervision absent for unsupported camera/domain records.
            if not probe:index.db.execute('INSERT OR IGNORE INTO pseudo VALUES (?,?,?,?,?)',(teacher,row['sample_id'],b'',b'',b''))
            completed+=1
            if completed%100==0 and not probe:index.db.commit()
            if probe and completed>=probe:break
            continue
        image=store.get(row['image_uri'],row.get('image_sha256'))
        box=row.get('bbox')
        if box is None:
            b=row['bbox_norm'];box=[b[0]*image.width,b[1]*image.height,b[2]*image.width,b[3]*image.height]
        xy,scores=model.predict(image,box,row.get('intrinsic'));xy=np.asarray(xy,np.float32);scores=np.asarray(scores,np.float32)
        indices=np.array([j for j,_ in selected],np.uint8);native=[j for _,j in selected]
        projected=xy[native]
        if not np.isfinite(projected).all():raise ValueError('Non-finite teacher coordinates')
        if probe:
            path=run_dir/'probe_predictions.jsonl'
            with path.open('a',encoding='utf-8') as stream:stream.write(json.dumps({'sample_id':row['sample_id'],'target_indices':indices.tolist(),'xy':projected.tolist()},allow_nan=False)+'\n')
        else:index.db.execute('INSERT INTO pseudo VALUES (?,?,?,?,?)',(teacher,row['sample_id'],indices.tobytes(),projected.tobytes(),scores[native].tobytes()))
        completed+=1
        if completed%100==0:
            index.db.commit();index.db.execute('PRAGMA wal_checkpoint(PASSIVE)');Budget(config).ensure(1024**2);log('Teacher progress',teacher=teacher,completed=completed,total=total)
        if probe and completed>=probe:break
    if not probe:
        index.db.execute('INSERT OR REPLACE INTO teacher_runs VALUES (?,?,1)',(teacher,signature));index.db.commit();index.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    save(run_dir/'summary.json',{'state':'probe_only' if probe else 'complete','teacher':teacher,'processed':completed,'total':total,
      'mapping':selected,'cache_signature':signature,'gpa_unknown_camera_records_have_missing_supervision':True})
    log('Teacher job finished',teacher=teacher,probe_only=bool(probe),processed=completed)
