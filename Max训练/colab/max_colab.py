"""Colab VM helpers for max v2 training.

Runs inside the Colab runtime (Linux). The small entry scripts next to this file are sent with
`colab exec -s max -f colab/<entry>.py` from the local machine; they add this folder to sys.path
and call one function here.

Layout on the VM
  /content/max_train/               program (unpacked from max_code.zip), ROOT of pose69train
  /content/max_train/work/          workspace: index, cache ledger, artifacts, runs
  /content/max_train/local_images/  COCO + Open Images mirror (manifest marks it complete)
  GPA_PARENT/datasets/gpa_train     the 30,000 GPA crops at the same absolute path the index records
Google Drive keeps everything that must survive a session:
  pose69_max/base/        index.sqlite, cache.sqlite, gpa_datasets.tar, SHA256SUMS.json (uploaded once)
  pose69_max/images/      coco2017.tar, openimages.tar, local_images_meta.tar (uploaded from the PC with
                          upload_to_drive.py, otherwise built on the first session)
  pose69_max/pretrained/  MAE ViT-L/16 checkpoint and its recorded SHA-256 (downloaded on the first session)
  pose69_max/state/work/  artifacts, run records and cache ledger, synced during training
"""
from __future__ import annotations
import gc,hashlib,json,os,shutil,signal,sqlite3,subprocess,sys,tarfile,time,urllib.request
from contextlib import closing
from pathlib import Path

ROOT=Path('/content/max_train')
WORK=ROOT/'work'
DRIVE=Path('/content/drive/MyDrive/pose69_max')
BASE=DRIVE/'base';IMAGES=DRIVE/'images';PRETRAINED=DRIVE/'pretrained';STATE=DRIVE/'state'/'work';BENCH=DRIVE/'bench'
GPA_PARENT=Path('/mnt/d/Personal Documents/2026个人项目/69点模型训练/训练程序/work')
STATUS=Path('/content/max_status.txt');CONSOLE=Path('/content/max_console.log');SESSION_LOG=Path('/content/max_session.log');SETUP_MARK=Path('/content/max_setup_ok.json');STOP=Path('/content/max_stop.request')
MAE_URL='https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_large.pth'
MAE_BYTES=1213314565
MAE_NAME='mae_pretrain_vit_large.pth'
GPA_COUNT=30000
# Written over the shipped config.json in every session. Keep them fixed once training has started.
CONFIG_OVERRIDES={'workspace':'work','workspace_limit_gib':60,'minimum_free_gib':10,'image_workers':8,'cpu_threads':8}
SYNC_MINUTES=20
STAGES=('warmup','distill','finetune','quality')
PY=sys.executable

def say(*parts):
    line=time.strftime('%H:%M:%SZ ',time.gmtime())+' '.join(str(p) for p in parts)
    print(line,flush=True)
    with open(SESSION_LOG,'a',encoding='utf-8') as f:f.write(line+'\n')

def sha256(path,chunk=16*1024**2):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(chunk),b''):h.update(block)
    return h.hexdigest()

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,path)

def copy_file(src,dst,expected_sha=None):
    """Copy through a temporary name; optionally verify the copy before it becomes visible."""
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_name(dst.name+'.tmp')
    shutil.copyfile(src,tmp)
    if expected_sha and sha256(tmp)!=expected_sha:
        tmp.unlink(missing_ok=True);return False
    os.replace(tmp,dst);return True

def sqlite_copy(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_name(dst.name+'.tmp')
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(Path(src).resolve().as_uri()+'?mode=ro',uri=True,timeout=120)) as a,closing(sqlite3.connect(tmp)) as b:a.backup(b)
    os.replace(tmp,dst)

def pose69():
    os.environ.setdefault('POSE69_ROOT',str(ROOT))
    if str(ROOT/'code') not in sys.path:sys.path.insert(0,str(ROOT/'code'))

# ---------------------------------------------------------------- setup

def check_drive():
    if not DRIVE.parent.is_dir():
        raise SystemExit('Google Drive is not mounted. Run: colab drivemount -s <session name>')
    for folder in (BASE,IMAGES,PRETRAINED,STATE,BENCH):folder.mkdir(parents=True,exist_ok=True)
    sums=BASE/'SHA256SUMS.json'
    if not sums.is_file():raise SystemExit('Missing '+str(sums)+'; upload the drive_upload files to MyDrive/pose69_max/base first')
    return read_json(sums)

def restore_base(sums):
    files=sums['files'];target=WORK/'data/index.sqlite';marker=WORK/'data/.index_verified'
    if not (target.is_file() and marker.is_file() and marker.read_text()==files['index.sqlite']['sha256']):
        say('Copying index.sqlite from Drive ...')
        if not copy_file(BASE/'index.sqlite',target,files['index.sqlite']['sha256']):raise SystemExit('index.sqlite SHA-256 differs from SHA256SUMS.json')
        marker.write_text(files['index.sqlite']['sha256'])
    if not (WORK/'cache.sqlite').is_file():
        say('Copying cache.sqlite (image source digests) ...')
        if not copy_file(BASE/'cache.sqlite',WORK/'cache.sqlite',files['cache.sqlite']['sha256']):raise SystemExit('cache.sqlite SHA-256 differs')
    gpa=GPA_PARENT/'datasets/gpa_train'
    present=sum(1 for _ in gpa.glob('*.png')) if gpa.is_dir() else 0
    if present<GPA_COUNT:
        say('Extracting GPA crops from Drive ...',f'({present} present)')
        GPA_PARENT.mkdir(parents=True,exist_ok=True)
        with tarfile.open(BASE/'gpa_datasets.tar') as tar:
            for member in tar:
                if member.isfile() and member.name.startswith('datasets/gpa_train/') and '..' not in member.name:
                    tar.extract(member,GPA_PARENT,filter='data')
        present=sum(1 for _ in gpa.glob('*.png'))
    if present<GPA_COUNT:raise SystemExit(f'GPA crops incomplete: {present}/{GPA_COUNT}')
    say('Base data ready: index',files['index.sqlite']['bytes'],'bytes; GPA',present,'files')

def restore_state():
    """Bring back artifacts, run records and the cache ledger saved by earlier sessions."""
    if not (STATE/'artifacts').exists():
        say('No saved training state on Drive yet (first session).');return
    for name in ('artifacts','runs'):
        if (STATE/name).is_dir():shutil.copytree(STATE/name,WORK/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp'))
    if (STATE/'latest_max.json').is_file():shutil.copyfile(STATE/'latest_max.json',WORK/'latest_max.json')
    if (STATE/'cache.sqlite').is_file():copy_file(STATE/'cache.sqlite',WORK/'cache.sqlite')
    receipt=WORK/'artifacts/max/resume/last.json'
    if receipt.is_file():
        info=read_json(receipt)
        if sha256(WORK/'artifacts/max/resume/last.pt')!=info['sha256']:
            raise SystemExit('Restored last.pt does not match last.json; keep the Drive state and inspect it')
        say('Restored resume point:',info['stage'],'epoch',info['epoch'],'step',info['global_step'])

def prepare_images():
    local=ROOT/'local_images'
    if (local/'manifest.json').is_file() and read_json(local/'manifest.json').get('complete'):
        say('Image mirror already present on this VM.')
    else:
        packs=[IMAGES/'coco2017.tar',IMAGES/'openimages.tar',IMAGES/'local_images_meta.tar']
        if all(p.is_file() for p in packs) and (IMAGES/'PACKED.json').is_file():
            packed=read_json(IMAGES/'PACKED.json')
            for pack in packs:
                expected=packed.get('packs',{}).get(pack.name,{}).get('bytes')
                if expected is not None and pack.stat().st_size!=expected:
                    raise SystemExit(pack.name+' on Drive is '+str(pack.stat().st_size)+' bytes, PACKED.json says '+str(expected))
            for pack in packs:
                say('Extracting',pack.name,'from Drive ...');t=time.time()
                with tarfile.open(pack) as tar:tar.extractall(local,filter='data')
                say('  done in',round(time.time()-t),'s')
        else:
            say('First session: downloading COCO and Open Images from the official sources (SHA-256 checked) ...')
            subprocess.run([PY,'-u','-B','download_local_images.py','--workers','64','--min-free-gib','10'],cwd=ROOT,check=True)
            pack_images(local)
    code=subprocess.run([PY,'-B','download_local_images.py','--verify-only'],cwd=ROOT).returncode
    if code!=0:raise SystemExit('Local image mirror verification failed (exit '+str(code)+')')

def pack_images(local):
    say('Saving the image mirror to Drive for later sessions ...')
    for name,members in (('coco2017.tar',['coco2017']),('openimages.tar',['openimages']),
                         ('local_images_meta.tar',['manifest.json','download_state.sqlite'])):
        tmp=IMAGES/(name+'.tmp');t=time.time()
        with tarfile.open(tmp,'w') as tar:
            for m in members:tar.add(local/m,arcname=m)
        os.replace(tmp,IMAGES/name);say('  wrote',name,round((IMAGES/name).stat().st_size/1024**3,2),'GiB in',round(time.time()-t),'s')
    packs={name:{'bytes':(IMAGES/name).stat().st_size} for name in ('coco2017.tar','openimages.tar','local_images_meta.tar')}
    write_json(IMAGES/'PACKED.json',{'date':time.strftime('%Y-%m-%d'),'source':'downloaded on a Colab VM',
                                     'manifest':read_json(local/'manifest.json'),'packs':packs})

def ensure_mae():
    target=ROOT/'pretrained'/MAE_NAME;stored=PRETRAINED/MAE_NAME;record=PRETRAINED/(MAE_NAME+'.sha256')
    if not (stored.is_file() and record.is_file() and stored.stat().st_size==MAE_BYTES):
        say('Downloading MAE ViT-L/16 weights from the official Meta release ...')
        tmp=Path('/content')/(MAE_NAME+'.download')
        with urllib.request.urlopen(MAE_URL,timeout=60) as response,open(tmp,'wb') as f:shutil.copyfileobj(response,f,16*1024**2)
        if tmp.stat().st_size!=MAE_BYTES:raise SystemExit('MAE download size differs from the official file')
        digest=sha256(tmp)
        if not copy_file(tmp,stored,digest):raise SystemExit('Copy of the MAE weights to Drive failed verification')
        record.write_text(digest+'\n');tmp.unlink()
        say('  MAE SHA-256 recorded:',digest)
    digest=record.read_text().strip()
    if not (target.is_file() and target.stat().st_size==MAE_BYTES):
        if not copy_file(stored,target,digest):raise SystemExit('MAE weights on Drive no longer match the recorded SHA-256')
    return digest

def write_config(mae_sha):
    shipped=ROOT/'config.shipped.json'
    if not shipped.is_file():shutil.copyfile(ROOT/'config.json',shipped)
    config=read_json(shipped);config.update(CONFIG_OVERRIDES)
    config['models']['max'].update(mae_checkpoint='pretrained/'+MAE_NAME,mae_checkpoint_sha256=mae_sha)
    write_json(ROOT/'config.json',config);return config

def install_packages():
    missing=[]
    for module,package in (('safetensors','safetensors==0.8.0'),('ijson','ijson==3.4.0.post0'),('PIL','Pillow'),('requests','requests')):
        try:__import__(module)
        except ImportError:missing.append(package)
    if missing:subprocess.run([PY,'-m','pip','install','-q',*missing],check=True)

def install_deps():
    install_packages()
    import torch
    if not torch.cuda.is_available():raise SystemExit('No GPU on this session; create it with: colab new -s max --gpu L4')
    if not torch.cuda.is_bf16_supported():raise SystemExit('This GPU lacks BF16 support')
    return {'python':sys.version.split()[0],'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),
            'vram_gib':round(torch.cuda.get_device_properties(0).total_memory/1024**3,1),'cpus':os.cpu_count(),
            'disk_free_gib':round(shutil.disk_usage('/content').free/1024**3,1)}

def dry_load_mae():
    pose69()
    from pose69train.models import build_model
    from pose69train import mae_init
    model=build_model('max');info=mae_init.load_encoder(model,ROOT/'pretrained'/MAE_NAME)
    parameters=sum(p.numel() for p in model.parameters());del model;gc.collect()
    return {**info,'model_parameters':parameters}

def run_checks():
    for kind in ('config','data','teachers'):
        result=subprocess.run([PY,'-B','cloud/full_training_check.py',kind],cwd=ROOT,capture_output=True,text=True)
        if result.returncode:raise SystemExit('full_training_check '+kind+' failed:\n'+result.stdout+result.stderr)
        say('Check passed:',kind)

def setup():
    started=time.time()
    if not (ROOT/'train.py').is_file():raise SystemExit('Program missing: upload max_code.zip and unzip it to /content/max_train first')
    sums=check_drive();env=install_deps();say('Runtime:',env)
    restore_base(sums);restore_state();prepare_images()
    mae_sha=ensure_mae();write_config(mae_sha)
    loaded=dry_load_mae();say('MAE encoder load check:',loaded)
    run_checks()
    write_json(SETUP_MARK,{'date':time.strftime('%Y-%m-%d'),'runtime':env,'mae_sha256':mae_sha,'mae_load':loaded,
                           'setup_seconds':round(time.time()-started)})
    say('SETUP COMPLETE in',round((time.time()-started)/60,1),'min')

def prefetch():
    """CPU-only session: put the image mirror and the MAE weights on Drive so GPU sessions only extract them."""
    started=time.time()
    if not (ROOT/'train.py').is_file():raise SystemExit('Program missing: upload max_code.zip and unzip it to /content/max_train first')
    sums=check_drive();install_packages()
    say('Runtime:',{'python':sys.version.split()[0],'cpus':os.cpu_count(),
                    'disk_free_gib':round(shutil.disk_usage(ROOT.parent).free/1024**3,1)})
    restore_base(sums);prepare_images();mae_sha=ensure_mae()
    say('Drive now holds:',sorted(p.name for p in IMAGES.iterdir()),'and MAE SHA-256',mae_sha)
    say('PREFETCH COMPLETE in',round((time.time()-started)/60,1),'min. Stop this session: colab stop -s prep')

# ---------------------------------------------------------------- benchmark

def _gpu_trial(batch,checkpointing,steps):
    import torch
    pose69()
    from pose69train.models import build_model
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    entry={'micro_batch':batch,'checkpointing':checkpointing}
    try:
        model=build_model('max').cuda();model.use_gradient_checkpointing=checkpointing;model.train()
        opt=torch.optim.AdamW([p for n,p in model.named_parameters() if not n.startswith('quality.')],lr=1e-5,foreach=False)
        x=torch.randn(batch,3,512,384,device='cuda')
        def step():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(x);loss=out['heatmaps'].float().pow(2).mean()+out['offsets'].float().pow(2).mean()
            loss.backward();opt.step();opt.zero_grad(set_to_none=True)
        for _ in range(2):step()
        torch.cuda.synchronize();t=time.time()
        for _ in range(steps):step()
        torch.cuda.synchronize();dt=(time.time()-t)/steps
        entry.update(seconds_per_microbatch=round(dt,4),people_per_second=round(batch/dt,2),
                     peak_allocated_gib=round(torch.cuda.max_memory_allocated()/1024**3,2),
                     peak_reserved_gib=round(torch.cuda.max_memory_reserved()/1024**3,2))
    except torch.cuda.OutOfMemoryError:entry['out_of_memory']=True
    return entry

def bench(steps=8,loader_batches=24):
    if not SETUP_MARK.is_file():raise SystemExit('Run setup first in this session')
    import torch
    pose69()
    from pose69train.common import Log,configuration
    from pose69train.data import Index,Loader
    from pose69train.student_io import StudentImageStore
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    results={'runtime':read_json(SETUP_MARK)['runtime'],'gpu_steps':[],'input':None}
    for batch,checkpointing in ((8,True),(8,False),(16,True)):
        entry=_gpu_trial(batch,checkpointing,steps);gc.collect();torch.cuda.empty_cache()
        say('GPU',entry);results['gpu_steps'].append(entry)
    config=configuration(ROOT/'config.json');index=Index(config)
    with StudentImageStore(config,Log(Path('/content/max_bench_input.log'))) as store:
        loader=Loader(index,config,[512,384],True,True,store=store);people=0;t=time.time()
        for number,batch in enumerate(loader.batches('train',8,0,False),1):
            people+=len(batch)
            if number>=loader_batches:break
        dt=time.time()-t
    results['input']={'image_workers':config['image_workers'],'people':people,'people_per_second':round(people/dt,2)}
    say('Input pipeline',results['input'])
    usable=[e for e in results['gpu_steps'] if e.get('people_per_second')]
    if usable:
        best=max(usable,key=lambda e:e['people_per_second'])
        rate=min(best['people_per_second'],results['input']['people_per_second'])
        work={'warmup':158701*3,'distill':331506*16,'finetune':158701*8}
        hours={k:round(v/rate/3600,1) for k,v in work.items()}
        results['estimate']={'chosen':best,'effective_people_per_second':rate,'hours_by_stage':hours,
                             'total_hours':round(sum(hours.values()),1),
                             'note':'pose stages only; validation, saving and session restarts add time'}
        say('Estimate',results['estimate'])
    name='bench_'+results['runtime']['gpu'].replace(' ','_')+'_'+time.strftime('%Y-%m-%d_%H%MZ',time.gmtime())+'.json'
    write_json(BENCH/name,results);say('Saved',BENCH/name)
    return results

# ---------------------------------------------------------------- training and sync

def _sync_pair(src_dir,dst_dir,data_name,meta_name,sha_key):
    """Copy a weight/receipt pair; the receipt is written only after the weight copy verifies."""
    src_meta=src_dir/meta_name
    if not src_meta.is_file():return False
    meta=read_json(src_meta);dst_meta=dst_dir/meta_name
    if dst_meta.is_file() and read_json(dst_meta).get(sha_key)==meta.get(sha_key):
        if read_json(dst_meta)!=meta:write_json(dst_meta,meta)
        return False
    if not copy_file(src_dir/data_name,dst_dir/data_name,meta[sha_key]):return False
    write_json(dst_meta,meta);return True

def sync_state(reason='periodic'):
    started=time.time();changed=[];art=WORK/'artifacts/max'
    if (art/'resume').is_dir() and _sync_pair(art/'resume',STATE/'artifacts/max/resume','last.pt','last.json','sha256'):changed.append('last.pt')
    for stage_dir in sorted((art/'stages').glob('*')) if (art/'stages').is_dir() else []:
        if _sync_pair(stage_dir,STATE/'artifacts/max/stages'/stage_dir.name,'best.safetensors','best.json','weights_sha256'):
            changed.append(stage_dir.name+'/best')
    for folder in ('calibration','export','validation_baselines'):
        if (art/folder).is_dir():shutil.copytree(art/folder,STATE/'artifacts/max'/folder,dirs_exist_ok=True)
    if (WORK/'runs/max').is_dir():
        shutil.copytree(WORK/'runs/max',STATE/'runs/max',dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.tmp','__pycache__'))
    if (WORK/'latest_max.json').is_file():shutil.copyfile(WORK/'latest_max.json',STATE/'latest_max.json')
    if (WORK/'cache.sqlite').is_file():sqlite_copy(WORK/'cache.sqlite',STATE/'cache.sqlite')
    write_json(STATE.parent/'last_sync.json',{'time':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'reason':reason,'changed':changed})
    say('Drive sync',reason,'changed:',changed or 'nothing new','in',round(time.time()-started),'s')

def _latest_training_line():
    pointer=WORK/'latest_max.json'
    if not pointer.is_file():return '(no run yet)'
    log=WORK/read_json(pointer)['run']/'process.log'
    if not log.is_file():return '(starting)'
    last=''
    with open(log,encoding='utf-8',errors='replace') as f:
        for line in f:
            if 'Training {' in line or 'Validation {' in line or 'Stage finished' in line or 'ERROR' in line:last=line.strip()
    return last[:400]

def _write_status(label,process,last_sync,note=''):
    try:gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],
                           capture_output=True,text=True,timeout=20).stdout.strip()
    except (OSError,subprocess.SubprocessError):gpu='unavailable'
    STATUS.write_text('\n'.join([time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'task: '+label,
        'process: '+('running' if process.poll() is None else 'exited '+str(process.returncode)),
        'gpu: '+gpu,'last drive sync: '+last_sync,*( ['note: '+note] if note else []),
        'latest: '+_latest_training_line()])+'\n',encoding='utf-8')

def supervise(args,label):
    """Run one train.py command while this kernel stays busy; write status and sync Drive periodically.

    To stop cleanly, upload any file to /content/max_stop.request: the trainer is interrupted right
    after its next saved recovery checkpoint, so no computed steps are lost.
    """
    if not SETUP_MARK.is_file():raise SystemExit('Run setup first in this session')
    STOP.unlink(missing_ok=True)
    receipt=WORK/'artifacts/max/resume/last.json'
    def current():return receipt.read_text() if receipt.is_file() else None
    console=open(CONSOLE,'a',encoding='utf-8')
    say('Starting',label,':',' '.join(args))
    process=subprocess.Popen([PY,'-u','-B','train.py',*args],cwd=ROOT,stdout=console,stderr=subprocess.STDOUT)
    last_sync='never';next_sync=time.time()+SYNC_MINUTES*60;synced=None;stop_after=None;note=''
    try:
        while process.poll() is None:
            time.sleep(15)
            if STOP.is_file() and stop_after is None:
                stop_after=current();note='stop requested; waiting for the next saved checkpoint';say(note)
            if stop_after is not None and current()!=stop_after:
                say('New checkpoint saved; interrupting the trainer.');process.send_signal(signal.SIGINT);process.wait();break
            if time.time()>=next_sync:
                if current()!=synced:
                    sync_state();synced=current();last_sync=time.strftime('%H:%M:%SZ',time.gmtime())
                next_sync=time.time()+SYNC_MINUTES*60
            _write_status(label,process,last_sync,note)
    except KeyboardInterrupt:
        say('Kernel interrupt received; stopping the trainer now (steps after the last save are recomputed later).')
        process.send_signal(signal.SIGINT);process.wait()
    finally:
        console.close();STOP.unlink(missing_ok=True)
        sync_state('final');_write_status(label,process,time.strftime('%H:%M:%SZ',time.gmtime()),note)
    say(label,'finished with exit code',process.returncode,'| latest:',_latest_training_line())
    return process.returncode

def train(stage):
    if stage not in STAGES:raise SystemExit('Stage must be one of '+', '.join(STAGES))
    receipt=WORK/'artifacts/max/resume/last.json'
    resume=receipt.is_file() and read_json(receipt).get('stage')==stage
    args=[stage,'--model','max']+(['--resume'] if resume else [])
    code=supervise(args,'train '+stage+(' (resume)' if resume else ' (new)'))
    if code==0:
        check=subprocess.run([PY,'-B','cloud/full_training_check.py','stage','--model','max','--stage',stage],
                             cwd=ROOT,capture_output=True,text=True)
        say('Stage check:',(check.stdout+check.stderr).strip()[-600:])
    return code

def finish():
    """Calibration, full test evaluation and export after the quality stage."""
    for args,label in ((['calibrate','--model','max'],'calibrate'),(['evaluate','--model','max'],'evaluate test'),
                       (['export','--model','max'],'export')):
        if supervise(args,label)!=0:raise SystemExit(label+' failed; see '+str(CONSOLE))

def status():
    print(STATUS.read_text(encoding='utf-8') if STATUS.is_file() else 'No status yet')
    print(_latest_training_line())
