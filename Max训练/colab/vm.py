"""Colab VM helpers for Max training (ViT-L/16 + ViTPose-style head, one training stage).

Runs inside the Colab runtime. The entry scripts next to this file are sent from the local machine with
`colab exec -s max --timeout 0 -f colab/<entry>.py`; they add this folder to sys.path and call one function.

Layout on the VM
  /content/max/                   program (unpacked from max_code.zip): pose69/, schemas/, colab/, config.json
  /content/max/work/data/         label arrays built on the PC (train.npz, val.npz, ... and build.json)
  /content/max/work/checkpoints/  last.pt (resume point) and best.safetensors / best.json (EMA weights)
  /content/max/local_images/      COCO + Open Images mirror, extracted from the image packs on Drive
  /content/max/gpa/datasets/gpa_train/  the 30,000 GPA crops, extracted from the GPA pack on Drive
  /content/max/pretrained/        MAE ViT-L/16 checkpoint
Google Drive (pose69_max/)
  images/, base/gpa_datasets.tar, pretrained/   inputs, only read here
  data/                           label arrays and SUMS.json (uploaded once from the PC with upload_data.sh)
  state/                          resume point and best weights, copied right after each checkpoint save so a new
                                  session can continue (the Drive mount then uploads them in the background)
"""
from __future__ import annotations
import gc, hashlib, json, os, shutil, signal, subprocess, sys, tarfile, time
from pathlib import Path

ROOT = Path('/content/max')
WORK = ROOT / 'work'
DRIVE = Path('/content/drive/MyDrive/pose69_max')
BASE = DRIVE / 'base'; IMAGES = DRIVE / 'images'; PRETRAINED = DRIVE / 'pretrained'
DATA = DRIVE / 'data'; STATE = DRIVE / 'state'
STATUS = Path('/content/max_status.txt'); CONSOLE = Path('/content/max_console.log')
SESSION_LOG = Path('/content/max_session.log'); STOP = Path('/content/max_stop.request')
SETUP_MARK = Path('/content/max_setup_ok.json')
MAE_NAME = 'mae_pretrain_vit_large.pth'; MAE_BYTES = 1213314565
GPA_COUNT = 30000
POLL_SECONDS = 15           # how often the supervisor looks for a new checkpoint
FALLBACK_SYNC_MINUTES = 30  # safety net in case a save is missed; a sync with nothing new only compares file stats
PY = sys.executable


def say(*parts):
    line = time.strftime('%H:%M:%SZ ', time.gmtime()) + ' '.join(str(p) for p in parts)
    print(line, flush=True)
    with open(SESSION_LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(path, chunk=16 * 1024 ** 2):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8'); os.replace(tmp, path)


def copy_verified(src, dst, expected_sha):
    """Copy through a temporary name and keep it only if its SHA-256 matches."""
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    if sha256(tmp) != expected_sha:
        tmp.unlink(); return False
    os.replace(tmp, dst); return True


def config():
    return read_json(ROOT / 'config.json')


# ---------------------------------------------------------------- setup

def check_drive():
    if not DRIVE.parent.is_dir():
        raise SystemExit('Google Drive is not mounted. Run: colab drivemount -s max')
    STATE.mkdir(parents=True, exist_ok=True)
    sums = DATA / 'SUMS.json'
    if not sums.is_file():
        raise SystemExit('Missing ' + str(sums) + '; upload the label arrays first (upload_data.sh)')
    return read_json(sums)


def check_gpu():
    try:
        import safetensors  # noqa: F401
    except ImportError:
        subprocess.run([PY, '-m', 'pip', 'install', '-q', 'safetensors==0.8.0'], check=True)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('No GPU on this session; create it with: colab new -s max --gpu L4')
    if not torch.cuda.is_bf16_supported():
        raise SystemExit('This GPU lacks BF16 support')
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
            'vram_gib': round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1), 'cpus': os.cpu_count(),
            'disk_free_gib': round(shutil.disk_usage('/content').free / 1024 ** 3, 1)}


def restore_data(sums):
    target = WORK / 'data'
    for name, info in sums['files'].items():
        dst = target / name; marker = target / ('.' + name + '.sha256')
        if dst.is_file() and marker.is_file() and marker.read_text() == info['sha256']:
            continue
        say('Copying label file', name, 'from Drive ...')
        if not copy_verified(DATA / name, dst, info['sha256']):
            raise SystemExit(name + ' SHA-256 differs from SUMS.json')
        marker.write_text(info['sha256'])
    build = read_json(target / 'build.json')
    say('Label arrays ready: train', build['roles']['train']['people'], 'people, val', build['roles']['val']['people'])


def restore_state():
    """Bring back the resume point and best weights saved by earlier sessions."""
    src = STATE / 'checkpoints'; dst = WORK / 'checkpoints'
    receipt = src / 'last.json'
    if receipt.is_file():
        info = read_json(receipt)
        local = dst / 'last.pt'
        if not (local.is_file() and sha256(local) == info['sha256']):
            say('Copying resume point from Drive (epoch', info.get('epoch'), 'step', str(info.get('step')) + ') ...')
            if not copy_verified(src / 'last.pt', local, info['sha256']):
                raise SystemExit('last.pt on Drive does not match last.json; keep the Drive state and inspect it')
        shutil.copyfile(receipt, dst / 'last.json')
    best = src / 'best.json'
    if best.is_file():
        info = read_json(best)
        if not ((dst / 'best.safetensors').is_file() and sha256(dst / 'best.safetensors') == info['weights_sha256']):
            if not copy_verified(src / 'best.safetensors', dst / 'best.safetensors', info['weights_sha256']):
                raise SystemExit('best.safetensors on Drive does not match best.json')
        shutil.copyfile(best, dst / 'best.json')
    if receipt.is_file():
        say('Restored resume point: epoch', read_json(receipt).get('epoch'), 'step', read_json(receipt).get('step'))
    else:
        say('No saved training state on Drive yet (first session).')


def prepare_images():
    local = ROOT / 'local_images'
    manifest = local / 'manifest.json'
    if manifest.is_file() and read_json(manifest).get('complete'):
        say('Image mirror already present on this VM.')
    else:
        packs = [IMAGES / 'coco2017.tar', IMAGES / 'openimages.tar', IMAGES / 'local_images_meta.tar']
        if not (all(p.is_file() for p in packs) and (IMAGES / 'PACKED.json').is_file()):
            raise SystemExit('Image packs missing on Drive under pose69_max/images')
        packed = read_json(IMAGES / 'PACKED.json')
        for pack in packs:
            expected = packed.get('packs', {}).get(pack.name, {}).get('bytes')
            if expected is not None and pack.stat().st_size != expected:
                raise SystemExit(pack.name + ' on Drive is ' + str(pack.stat().st_size) + ' bytes, PACKED.json says ' + str(expected))
        for pack in packs:
            say('Extracting', pack.name, 'from Drive ...'); t = time.time()
            with tarfile.open(pack) as tar:
                tar.extractall(local, filter='data')
            say('  done in', round(time.time() - t), 's')
    gpa = ROOT / 'gpa' / 'datasets' / 'gpa_train'
    present = sum(1 for _ in gpa.glob('*.png')) if gpa.is_dir() else 0
    if present < GPA_COUNT:
        say('Extracting GPA crops from Drive ...', f'({present} present)')
        with tarfile.open(BASE / 'gpa_datasets.tar') as tar:
            for member in tar:
                if member.isfile() and member.name.startswith('datasets/gpa_train/') and '..' not in member.name:
                    tar.extract(member, ROOT / 'gpa', filter='data')
        present = sum(1 for _ in gpa.glob('*.png'))
    if present < GPA_COUNT:
        raise SystemExit(f'GPA crops incomplete: {present}/{GPA_COUNT}')


def check_image_files():
    """Every image the label arrays point to must exist under the configured roots."""
    import numpy as np
    c = config()
    roots = {0: ROOT / c['local_images'], 1: ROOT / c['local_images'], 2: ROOT / c['gpa_images']}
    counts = {}
    for role in ('train', 'val', 'test', 'quality_train', 'quality_val', 'calibration_prob', 'calibration_set'):
        data = np.load(WORK / 'data' / (role + '.npz'))
        paths = {str(roots[int(f)] / str(r)) for f, r in zip(data['family'], data['rel'])}
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f'{role}: {len(missing)} of {len(paths)} image files missing, e.g. {missing[0]}')
        counts[role] = len(paths)
    say('Image files present for every role:', counts)


def ensure_mae():
    stored = PRETRAINED / MAE_NAME; record = PRETRAINED / (MAE_NAME + '.sha256')
    if not (stored.is_file() and record.is_file() and stored.stat().st_size == MAE_BYTES):
        raise SystemExit('MAE ViT-L weights missing on Drive (pose69_max/pretrained)')
    digest = record.read_text().strip()
    if digest != config()['mae_checkpoint_sha256']:
        raise SystemExit('MAE SHA-256 recorded on Drive differs from config.json')
    target = ROOT / config()['mae_checkpoint']
    if not (target.is_file() and target.stat().st_size == MAE_BYTES):
        say('Copying MAE ViT-L weights from Drive ...')
        if not copy_verified(stored, target, digest):
            raise SystemExit('MAE weights on Drive no longer match the recorded SHA-256')
    return digest


def dry_load():
    sys.path.insert(0, str(ROOT))
    from pose69.common import load_config
    from pose69.model import build, count_parameters, load_mae
    c = load_config(ROOT / 'config.json')
    model = build(c); info = load_mae(model, ROOT / c['mae_checkpoint'])
    result = {**info, 'model_parameters': count_parameters(model)}
    del model; gc.collect()
    return result


def setup():
    started = time.time()
    if not (ROOT / 'pose69' / '__main__.py').is_file():
        raise SystemExit('Program missing: upload max_code.zip first')
    sums = check_drive(); env = check_gpu(); say('Runtime:', env)
    restore_data(sums); restore_state(); prepare_images(); check_image_files()
    mae = ensure_mae(); loaded = dry_load(); say('MAE ViT-L load check:', loaded)
    if loaded['tensors'] != 292:
        raise SystemExit('Expected 292 MAE encoder tensors, loaded ' + str(loaded['tensors']))
    write_json(SETUP_MARK, {'date': time.strftime('%Y-%m-%d'), 'runtime': env, 'mae_sha256': mae, 'mae_load': loaded,
                            'setup_seconds': round(time.time() - started)})
    say('SETUP COMPLETE in', round((time.time() - started) / 60, 1), 'min')


# ---------------------------------------------------------------- benchmark

def bench(variants=((8, False, True), (12, False, True), (16, True, True), (8, False, False)), steps=30):
    """Speed and memory on real crops for (micro-batch, gradient checkpointing, torch.compile) settings."""
    if not SETUP_MARK.is_file():
        raise SystemExit('Run setup first in this session')
    results = []
    for batch, ckpt, comp in variants:
        args = [PY, '-u', '-B', '-m', 'pose69', 'bench', '--steps', str(steps), '--batch-size', str(batch)]
        args += (['--checkpointing'] if ckpt else []) + (['--compile'] if comp else [])
        say('Bench: micro-batch', batch, 'checkpointing', ckpt, 'compile', comp, '...')
        run = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
        text = run.stdout.strip()
        if run.returncode or '{' not in text:
            tail = (run.stdout + run.stderr).strip()[-400:]
            say('  failed:', 'out of memory' if 'out of memory' in tail.lower() else tail)
            results.append({'batch_size': batch, 'checkpointing': ckpt, 'compile': comp, 'failed': tail}); continue
        r = json.loads(text[text.rfind('{'):]); r['compile'] = comp   # bench prints one flat JSON object last
        say('  ', json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
        results.append(r)
    say('BENCH COMPLETE:', json.dumps(results))


# ---------------------------------------------------------------- training

def _checkpoint_event():
    """Epoch/step of the most recent saved checkpoint, read from the latest train.log."""
    pointer = WORK / 'latest_run.json'
    if not pointer.is_file():
        return {}
    log = WORK / read_json(pointer)['run'] / 'train.log'
    found = {}
    if log.is_file():
        with open(log, encoding='utf-8', errors='replace') as f:
            for line in f:
                if '"Checkpoint saved"' in line:
                    found = json.loads(line)
    return {k: found.get(k) for k in ('epoch', 'position', 'step', 'reason')}


def sync_state(reason='periodic'):
    """Copy the resume point and best weights to Drive. A hard link freezes last.pt while it is copied."""
    started = time.time(); changed = []
    src = WORK / 'checkpoints'; dst = STATE / 'checkpoints'; dst.mkdir(parents=True, exist_ok=True)
    last = src / 'last.pt'
    if last.is_file():
        snap = src / 'last.pt.sync'
        snap.unlink(missing_ok=True); os.link(last, snap)
        try:
            stat = snap.stat(); old = read_json(dst / 'last.json') if (dst / 'last.json').is_file() else {}
            if (old.get('bytes'), old.get('mtime_ns')) != (stat.st_size, stat.st_mtime_ns):
                digest = sha256(snap)
                if copy_verified(snap, dst / 'last.pt', digest):
                    write_json(dst / 'last.json', {'sha256': digest, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                                                   **_checkpoint_event()})
                    changed.append('last.pt')
        finally:
            snap.unlink(missing_ok=True)
    if (src / 'best.json').is_file():
        info = read_json(src / 'best.json')
        old = read_json(dst / 'best.json') if (dst / 'best.json').is_file() else {}
        if old.get('weights_sha256') != info['weights_sha256']:
            if copy_verified(src / 'best.safetensors', dst / 'best.safetensors', info['weights_sha256']):
                write_json(dst / 'best.json', info); changed.append('best')
    say('Drive sync', reason, 'changed:', changed or 'nothing new', 'in', round(time.time() - started), 's')


class SaveWatch:
    """Notices new "Checkpoint saved" lines in the current run's train.log, reading only the bytes added since last time.

    The trainer writes that line only after last.pt has been atomically replaced, so a new line means a complete
    checkpoint is on disk. Lines already in the log when the watch starts are not counted.
    """

    def __init__(self):
        self.log = self._current_log()
        self.offset = self.log.stat().st_size if self.log is not None and self.log.is_file() else 0
        self.tail = b''

    @staticmethod
    def _current_log():
        try:
            return WORK / read_json(WORK / 'latest_run.json')['run'] / 'train.log'
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def new_saves(self):
        log = self._current_log()
        if log is None:
            return 0
        if log != self.log:                       # the trainer started a new run folder
            self.log, self.offset, self.tail = log, 0, b''
        try:
            with open(log, 'rb') as f:
                f.seek(self.offset); data = f.read()
        except OSError:
            return 0
        self.offset += len(data)
        *complete, self.tail = (self.tail + data).split(b'\n')
        return sum(b'"Checkpoint saved"' in line for line in complete)


def _latest_line():
    pointer = WORK / 'latest_run.json'
    if not pointer.is_file():
        return '(no run yet)'
    log = WORK / read_json(pointer)['run'] / 'train.log'
    if not log.is_file():
        return '(starting)'
    last = ''
    with open(log, encoding='utf-8', errors='replace') as f:
        for line in f:
            if '"Training"' in line or '"Validation"' in line or '"Training finished"' in line or '"New best weights"' in line:
                last = line.strip()
    return last[:400]


def _write_status(label, process, last_sync, note=''):
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = 'unavailable'
    text = '\n'.join([time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'task: ' + label,
                      'process: ' + ('running' if process.poll() is None else 'exited ' + str(process.returncode)),
                      'gpu: ' + gpu, 'last drive sync: ' + last_sync, *(['note: ' + note] if note else []),
                      'latest: ' + _latest_line()]) + '\n'
    tmp = STATUS.with_name(STATUS.name + '.tmp')
    tmp.write_text(text, encoding='utf-8'); os.replace(tmp, STATUS)   # readers never see a half-written file


def supervise(args, label):
    """Run one `python -m pose69` command while this kernel stays busy; write status, and copy each new checkpoint
    to Drive as soon as the trainer has saved it (plus a fallback sync every FALLBACK_SYNC_MINUTES).

    To stop cleanly, upload any file to /content/max_stop.request: it is passed on as work/STOP, so the
    trainer saves a checkpoint after the current step and exits.
    """
    if not SETUP_MARK.is_file():
        raise SystemExit('Run setup first in this session')
    STOP.unlink(missing_ok=True); (WORK / 'STOP').unlink(missing_ok=True)
    console = open(CONSOLE, 'a', encoding='utf-8')
    say('Starting', label, ':', ' '.join(args))
    watch = SaveWatch()
    process = subprocess.Popen([PY, '-u', '-B', '-m', 'pose69', *args], cwd=ROOT, stdout=console, stderr=subprocess.STDOUT)
    last_sync = 'never'; next_sync = time.time() + FALLBACK_SYNC_MINUTES * 60; note = ''
    try:
        while process.poll() is None:
            time.sleep(POLL_SECONDS)
            if STOP.is_file() and not note:
                (WORK / 'STOP').write_text('stop\n'); note = 'stop requested; the trainer saves a checkpoint and exits'; say(note)
            saved = watch.new_saves()
            if saved or time.time() >= next_sync:
                sync_state('after save' if saved else 'fallback')
                last_sync = time.strftime('%H:%M:%SZ', time.gmtime()); next_sync = time.time() + FALLBACK_SYNC_MINUTES * 60
            _write_status(label, process, last_sync, note)
    except KeyboardInterrupt:
        say('Kernel interrupt received; asking the trainer to save and exit.')
        process.send_signal(signal.SIGINT); process.wait()
    finally:
        console.close(); STOP.unlink(missing_ok=True)
        sync_state('final'); _write_status(label, process, time.strftime('%H:%M:%SZ', time.gmtime()), note)
    say(label, 'finished with exit code', process.returncode, '| latest:', _latest_line())
    return process.returncode


def train():
    resume = (WORK / 'checkpoints' / 'last.pt').is_file()
    return supervise(['resume' if resume else 'train'], 'train pose69' + (' (resume)' if resume else ' (new)'))


def status():
    print(STATUS.read_text(encoding='utf-8') if STATUS.is_file() else 'No status yet')
