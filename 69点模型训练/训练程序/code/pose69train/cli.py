from __future__ import annotations
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from .common import ROOT,read,save,sha,digest,configuration,workspace,new_run,clean,exclusive

STAGES=('pretrain','warmup','distill','finetune','quality')
def snapshot(run_dir):
    hashes={}
    for source in sorted((ROOT/'code').rglob('*.py')):
        if '__pycache__' in source.parts:continue
        rel=source.relative_to(ROOT/'code');target=run_dir/'code'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        hashes[rel.as_posix()]=sha(source)
    save(run_dir/'source_hashes.json',hashes);return digest(hashes)

def launch(config,args):
    command=args['command'];model=args.get('model','shared');tiny=bool(args.get('tiny'))
    run_dir=new_run(config,model,command,tiny);source=snapshot(run_dir)
    save(run_dir/'request.json',{'config':config,'args':args,'source_signature':source})
    save(workspace(config,'latest_'+model+'.json'),{'run':str(run_dir.relative_to(Path(config['workspace']))),'log':'process.log','command':command})
    env={**os.environ,'POSE69_ROOT':str(ROOT),'PYTHONPATH':str(run_dir/'code'),'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1',
         'CUDA_CACHE_PATH':str(workspace(config,'runtime_cache/cuda')),'CUDA_CACHE_MAXSIZE':str(256*1024**2),
         'MPLCONFIGDIR':str(workspace(config,'runtime_cache/matplotlib')),
         'HF_HUB_DISABLE_TELEMETRY':'1','DO_NOT_TRACK':'1','HF_HUB_OFFLINE':'1'}
    executable=sys.executable
    if command=='label':
        locations=read(workspace(config,'teacher_locations.json'));executable=locations[args['teacher']].get('python') or executable
        if os.name!='nt':
            probe=subprocess.run([executable,'-c','import glob,site,os,json; print(json.dumps([p for r in site.getsitepackages() for p in glob.glob(r+"/nvidia/*/lib")]))'],capture_output=True,text=True,check=True)
            libraries=json.loads(probe.stdout)
            env['LD_LIBRARY_PATH']=os.pathsep.join(libraries+([os.environ['LD_LIBRARY_PATH']] if os.environ.get('LD_LIBRARY_PATH') else []))
    cmd=[executable,'-u','-B','-m','pose69train','_worker','--request',str(run_dir/'request.json'),'--run-dir',str(run_dir)]
    with (run_dir/'process.log').open('w',encoding='utf-8') as stream:
        process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in process.stdout:
                line=clean(line);print(line,flush=True);stream.write(line+'\n');stream.flush()
            code=process.wait()
        except KeyboardInterrupt:
            # Only this directly spawned worker receives the requested interruption.
            if command=='label':save(run_dir/'stop.request',{'reason':'user_requested_pause'})
            else:process.send_signal(__import__('signal').SIGINT)
            process.wait();raise
    if code:
        if not (run_dir/'failure.json').exists():save(run_dir/'failure.json',{'state':'failed','worker_exit_code':code})
        print('Run failed; retained records:',run_dir,file=sys.stderr);return code
    if (run_dir/'summary.json').exists() and read(run_dir/'summary.json').get('state')=='paused':
        print('Teacher paused. Re-run the same teacher command to resume. Run records:',run_dir,flush=True);return 130
    print('Run records:',run_dir,flush=True);return 0

def parser():
    p=argparse.ArgumentParser(description='Independent flash/max streaming training stages')
    p.add_argument('--config',default=str(ROOT/'config.json'));sub=p.add_subparsers(dest='command',required=True)
    for stage in STAGES:
        s=sub.add_parser(stage);s.add_argument('--model',choices=['flash','max'],required=True);s.add_argument('--config',dest='sub_config')
        s.add_argument('--init',default='auto');s.add_argument('--resume',action='store_true');s.add_argument('--replace-stage',action='store_true')
        s.add_argument('--epochs',type=int);s.add_argument('--batch-size',type=int);s.add_argument('--grad-accum',type=int);s.add_argument('--lr',type=float)
        s.add_argument('--max-samples',type=int);s.add_argument('--max-updates',type=int);s.add_argument('--optimizer',choices=['adamw','cpu-adam'])
        s.add_argument('--allow-gt-only',action='store_true');s.add_argument('--tiny',action='store_true',help=argparse.SUPPRESS);s.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    for name in ['calibrate','evaluate','predict','export','bundle','check']:
        s=sub.add_parser(name);s.add_argument('--model',choices=['flash','max'],required=True);s.add_argument('--config',dest='sub_config');s.add_argument('--init',default='auto')
        s.add_argument('--device',choices=['cuda','cpu'],default='cuda');s.add_argument('--tiny',action='store_true',help=argparse.SUPPRESS)
        if name=='calibrate':s.add_argument('--kind',choices=['probability','radius','both'],default='both');s.add_argument('--min-reference',type=int)
        if name in ('calibrate','evaluate'):s.add_argument('--max-samples',type=int)
        if name=='evaluate':s.add_argument('--split',choices=['val','quality_val','test'],default='test')
        if name=='predict':s.add_argument('--image',required=True);s.add_argument('--bbox',nargs=4,type=float)
        if name in ('export','bundle'):s.add_argument('--include-resume',action='store_true')
        if name=='check':s.add_argument('--backward',action='store_true')
    s=sub.add_parser('prepare');ss=s.add_subparsers(dest='kind',required=True)
    for kind in ['coco','halpe','gpa','openimages']:
        q=ss.add_parser(kind);q.add_argument('--output',required=True);q.add_argument('--role',choices=['auto','train','val','quality_train','quality_val','calibration_prob','calibration_set','test'],default='auto');q.add_argument('--seed',type=int,default=20261113);q.add_argument('--max-samples',type=int)
        if kind in ('coco','halpe'):q.add_argument('--annotations',required=True);q.add_argument('--image-base',required=True)
        if kind=='gpa':q.add_argument('--directory',required=True)
        if kind=='openimages':q.add_argument('--boxes',required=True);q.add_argument('--descriptions',required=True);q.add_argument('--image-base',default='https://open-images-dataset.s3.amazonaws.com/train')
    q=ss.add_parser('gpa-stream');q.add_argument('--output',required=True);q.add_argument('--images',type=int,default=30000)
    q.add_argument('--storage-gib',type=float,default=8);q.add_argument('--network-gib',type=float,default=128)
    q.add_argument('--role',choices=['train','auto','val','quality_train','quality_val','calibration_prob','calibration_set','test'],default='train')
    q.add_argument('--group-map');q.add_argument('--seed',type=int,default=20261113);q.add_argument('--annotations-url');q.add_argument('--images-url')
    s=sub.add_parser('index');s.add_argument('--manifest',action='append',required=True);s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('configure-teacher');s.add_argument('--teacher',required=True);s.add_argument('--root',required=True);s.add_argument('--python');s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('cache-teacher');s.add_argument('--teacher',required=True);s.add_argument('--source');s.add_argument('--base-url');s.add_argument('--python');s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('label');s.add_argument('--teacher',default='all');s.add_argument('--label-mode',choices=['primary','reviewed'],default='reviewed');s.add_argument('--groups',default='body,feet,face');s.add_argument('--probe',type=int);s.add_argument('--teacher-device',choices=['cuda','cpu'],default='cuda');s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('import-labels');s.add_argument('--input',required=True);s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('status');s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('logs');s.add_argument('--model',choices=['flash','max','shared'],default='flash');s.add_argument('--follow',action='store_true');s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('storage');s.add_argument('--set-limit-gib',type=float);s.add_argument('--evict',choices=['image','feature','teacher']);s.add_argument('--config',dest='sub_config')
    s=sub.add_parser('_worker');s.add_argument('--request',required=True);s.add_argument('--run-dir',required=True)
    return p

def import_labels(config,path):
    import numpy as np
    from .data import Index
    index=Index(config);h=sha(path);teachers=set();count=0
    assets=read(ROOT/'schemas/teacher_assets.json')['teachers']
    plan=read(ROOT/'schemas/teacher_plan.json')['points']
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            row=json.loads(line)
            if row['teacher'] not in assets:raise ValueError('Imported teacher ID is not in the frozen plan')
            allowed={p['target_index'] for p in plan if row['teacher'] in (p['primary_teacher'],p['review_teacher'])}
            if not (config.get('test_mode') and row.get('synthetic_fixture')):
                if row.get('teacher_package_fingerprint')!=digest(assets[row['teacher']]['files']):raise ValueError('Imported teacher package identity is missing or mismatched')
            if row['dataset_fingerprint']!=index.fingerprint:raise ValueError('Imported labels belong to another dataset')
            if not index.db.execute('SELECT 1 FROM samples WHERE id=? AND role=?',(row['sample_id'],'train')).fetchone():raise ValueError('Labels may only target indexed training samples')
            ids=np.asarray(row['target_indices'],np.uint8);xy=np.asarray(row['xy'],np.float32)
            if len(set(map(int,ids)))!=len(ids) or (ids>=69).any() or xy.shape!=(len(ids),2) or not np.isfinite(xy).all():raise ValueError('Invalid imported teacher prediction')
            if not set(map(int,ids)).issubset(allowed):raise ValueError('Imported target indices are not assigned to this teacher')
            scores=np.asarray(row.get('responses',[float('nan')]*len(ids)),np.float32)
            index.db.execute('INSERT OR REPLACE INTO pseudo VALUES (?,?,?,?,?)',(row['teacher'],row['sample_id'],ids.tobytes(),xy.tobytes(),scores.tobytes()))
            teachers.add(row['teacher']);count+=1
    for teacher in teachers:index.db.execute('INSERT OR REPLACE INTO teacher_runs VALUES (?,?,1)',(teacher,digest({'import_sha':h,'teacher':teacher,'data':index.fingerprint})))
    index.db.commit();print('Imported label records:',count)

def main(argv=None):
    args=vars(parser().parse_args(argv));command=args['command']
    if command=='_worker':
        from .worker import run
        return run(args['request'],args['run_dir'])
    try:
        config_path=args.get('sub_config') or args.get('config');config=configuration(config_path)
        if command=='label' and args['teacher']!='all':
            from .teacher_protocol import active_teachers
            if args['teacher'] not in active_teachers():raise ValueError('This teacher version is retired; choose one of the five active family representatives')
        if command=='prepare':
            if args['kind']=='gpa-stream':
                from .gpa_stream import acquire
                with exclusive(workspace(config,'locks/gpu.lock')):print('GPA training records acquired:',acquire(config,args))
                return 0
            from .data import prepare_coco,prepare_gpa,prepare_openimages
            kw={'seed':args['seed'],'max_samples':args['max_samples']}
            if args['kind'] in ('coco','halpe'):n=prepare_coco(args['annotations'],args['image_base'],args['output'],args['kind'],args['role'],**kw)
            elif args['kind']=='gpa':n=prepare_gpa(args['directory'],args['output'],args['role'],**kw)
            else:n=prepare_openimages(args['boxes'],args['descriptions'],args['image_base'],args['output'],**kw)
            print('Prepared person records:',n);return 0
        if command=='index':
            from .data import Index
            from .storage import Budget
            with exclusive(workspace(config,'locks/gpu.lock')):
                index=Index(config)
                try:counts=index.build(args['manifest'])
                finally:index.close()
                Budget(config).ensure(0)
            print(json.dumps(counts));return 0
        if command=='configure-teacher':
            registry=read(ROOT/'schemas/teacher_assets.json')['teachers']
            if args['teacher'] not in registry:raise ValueError('Unknown teacher')
            path=workspace(config,'teacher_locations.json');locations=read(path) if path.exists() else {}
            locations[args['teacher']]={'root':str(Path(args['root']).resolve()),'python':args.get('python')}
            with exclusive(workspace(config,'locks/gpu.lock')):save(path,locations)
            print('Teacher location saved:',args['teacher']);return 0
        if command=='cache-teacher':
            from .teacher_cache import cache_teacher
            cache_teacher(config,args);return 0
        if command=='label' and args['teacher']=='all':
            plan=read(ROOT/'schemas/teacher_plan.json')['points'];groups=set(args['groups'].split(','));needed=set()
            for point in plan:
                j=point['target_index'];group='body' if j<17 else 'feet' if j<23 else 'face' if j<61 else 'gpa'
                if group in groups:
                    needed.add(point['primary_teacher'])
                    if args['label_mode']=='reviewed' and point.get('review_teacher'):needed.add(point['review_teacher'])
            locations=read(workspace(config,'teacher_locations.json'))
            missing=needed-set(locations)
            if missing:raise ValueError('Configure teacher paths first: '+','.join(sorted(missing)))
            for teacher in sorted(needed):
                code=launch(config,{**args,'teacher':teacher})
                if code:return code
            return 0
        if command=='import-labels':
            with exclusive(workspace(config,'locks/gpu.lock')):import_labels(config,args['input'])
            return 0
        if command in ('status','storage'):
            from .storage import Budget
            budget=Budget(config)
            if command=='storage' and args.get('set_limit_gib') is not None:
                if args['set_limit_gib']<1:raise ValueError('Workspace limit must be at least one GiB')
                with exclusive(workspace(config,'locks/gpu.lock')):
                    original=read(config_path);original['workspace_limit_gib']=args['set_limit_gib'];save(config_path,original);config=configuration(config_path);budget=Budget(config)
            if command=='storage' and args.get('evict'):
                with exclusive(workspace(config,'locks/gpu.lock')):budget.cleanup(args['evict'])
            value=budget.usage()
            if workspace(config,'data/index.sqlite').exists():
                from .data import Index
                index=Index(config);value['dataset_fingerprint']=index.fingerprint;value['roles']={r:index.count(r) for r in __import__('pose69train.data',fromlist=['ROLES']).ROLES}
            print(json.dumps(value,indent=2));return 0
        if command=='logs':
            pointer=workspace(config,'latest_'+args['model']+'.json');position=0;last=None
            while True:
                if pointer.exists():
                    entry=read(pointer);path=workspace(config,entry['run'],entry['log'])
                    if str(path)!=last:position=0;last=str(path);print('Reading:',entry['run'])
                    if path.exists():
                        with path.open(encoding='utf-8',errors='replace') as f:f.seek(position);text=f.read();position=f.tell()
                        if text:print(text,end='',flush=True)
                elif not args.get('follow'):print('No run log yet.')
                if not args.get('follow'):return 0
                time.sleep(.5)
        return launch(config,args)
    except KeyboardInterrupt:return 130
    except Exception as error:print('ERROR:',type(error).__name__,clean(error),file=sys.stderr);return 1
