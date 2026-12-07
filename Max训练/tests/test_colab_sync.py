"""Offline checks for colab/max_colab.py sync, restore and supervision logic (no Colab, no GPU)."""
import hashlib,json,os,sys,tempfile,textwrap,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'colab'))
import max_colab as mc

def write(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);return hashlib.sha256(data).hexdigest()

class ColabSync(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();t=Path(self.tmp.name)
        mc.ROOT=t/'vm/max_train';mc.WORK=mc.ROOT/'work';mc.DRIVE=t/'drive/pose69_max';mc.STATE=mc.DRIVE/'state/work'
        mc.STATUS=t/'vm/status.txt';mc.SETUP_MARK=t/'vm/setup_ok.json';mc.STOP=t/'vm/stop.request';mc.CONSOLE=t/'vm/console.log';mc.SESSION_LOG=t/'vm/session.log'
        self.session_log=t/'vm/session.log'
        mc.say=lambda *a:None
        mc.WORK.mkdir(parents=True);mc.STATE.mkdir(parents=True)
    def tearDown(self):self.tmp.cleanup()

    def make_checkpoint(self,step,payload):
        art=mc.WORK/'artifacts/max'
        digest=write(art/'resume/last.pt',payload)
        mc.write_json(art/'resume/last.json',{'model':'max','stage':'warmup','run':'r1','epoch':0,'offset':step,'global_step':step,'phase':'training','bytes':len(payload),'sha256':digest})
        best=write(art/'stages/warmup/best.safetensors',b'best'+payload)
        mc.write_json(art/'stages/warmup/best.json',{'weights_sha256':best,'epoch':0})
        mc.write_json(mc.WORK/'latest_max.json',{'run':'runs/max/r1','log':'process.log','command':'warmup'})
        write(mc.WORK/'runs/max/r1/process.log',b'[ 1.0s] Training {"global_step": %d}\n'%step)
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(mc.WORK/'cache.sqlite')) as db:
            db.execute('CREATE TABLE IF NOT EXISTS origins (key TEXT PRIMARY KEY,raw_sha TEXT)');db.execute('INSERT OR IGNORE INTO origins VALUES (?,?)',(str(step),'x'));db.commit()

    def test_sync_and_restore_roundtrip(self):
        self.make_checkpoint(200,b'A'*1000);mc.sync_state('test')
        drive_receipt=mc.read_json(mc.STATE/'artifacts/max/resume/last.json')
        self.assertEqual(drive_receipt['global_step'],200)
        self.assertEqual(hashlib.sha256((mc.STATE/'artifacts/max/resume/last.pt').read_bytes()).hexdigest(),drive_receipt['sha256'])
        self.assertTrue((mc.STATE/'artifacts/max/stages/warmup/best.safetensors').is_file())
        self.assertFalse(list(mc.STATE.rglob('*.tmp')))
        import shutil;shutil.rmtree(mc.WORK);mc.WORK.mkdir()
        mc.restore_state()
        self.assertEqual(mc.read_json(mc.WORK/'artifacts/max/resume/last.json')['global_step'],200)
        self.assertEqual((mc.WORK/'artifacts/max/resume/last.pt').read_bytes(),b'A'*1000)

    def test_changed_weight_during_copy_is_not_published(self):
        self.make_checkpoint(200,b'A'*1000);mc.sync_state('first')
        art=mc.WORK/'artifacts/max/resume'
        receipt=mc.read_json(art/'last.json');receipt['global_step']=400;receipt['sha256']='0'*64
        mc.write_json(art/'last.json',receipt);(art/'last.pt').write_bytes(b'B'*1000)
        mc.sync_state('mismatch')
        self.assertEqual(mc.read_json(mc.STATE/'artifacts/max/resume/last.json')['global_step'],200)
        self.assertEqual((mc.STATE/'artifacts/max/resume/last.pt').read_bytes(),b'A'*1000)

    def test_restore_rejects_corrupt_pair(self):
        self.make_checkpoint(200,b'A'*1000);mc.sync_state('first')
        (mc.STATE/'artifacts/max/resume/last.pt').write_bytes(b'corrupt')
        import shutil;shutil.rmtree(mc.WORK);mc.WORK.mkdir()
        with self.assertRaises(SystemExit):mc.restore_state()

    def test_stop_request_waits_for_next_checkpoint(self):
        self.make_checkpoint(200,b'A'*1000);mc.write_json(mc.SETUP_MARK,{'ok':True})
        fake=mc.ROOT/'train.py'
        fake.write_text(textwrap.dedent(f'''
            import json,hashlib,signal,sys,time
            from pathlib import Path
            art=Path({str(mc.WORK/'artifacts/max/resume')!r})
            def stop(*a):Path({str(mc.ROOT/'interrupted.txt')!r}).write_text(json.loads((art/'last.json').read_text())['sha256']);sys.exit(1)
            signal.signal(signal.SIGINT,stop)
            time.sleep(2)
            data=b'C'*1000;(art/'last.pt').write_bytes(data)
            r=json.loads((art/'last.json').read_text());r.update(global_step=400,sha256=hashlib.sha256(data).hexdigest())
            (art/'last.json').write_text(json.dumps(r))
            time.sleep(120)
        '''),encoding='utf-8')
        import threading
        threading.Timer(1.0,lambda:mc.STOP.write_text('stop')).start()  # requested while training runs
        original=mc.time.sleep;mc.time.sleep=lambda s:original(min(s,0.5))
        try:code=mc.supervise(['warmup'],'test')
        finally:mc.time.sleep=original
        self.assertNotEqual(code,0)
        self.assertEqual((mc.ROOT/'interrupted.txt').read_text(),hashlib.sha256(b'C'*1000).hexdigest())
        self.assertEqual(mc.read_json(mc.STATE/'artifacts/max/resume/last.json')['global_step'],400)
        self.assertFalse(mc.STOP.exists())

    def test_config_merge_pins_mae(self):
        shipped=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
        mc.write_json(mc.ROOT/'config.json',shipped)
        config=mc.write_config('f'*64)
        self.assertEqual(config['models']['max']['mae_checkpoint_sha256'],'f'*64)
        self.assertEqual(config['models']['max']['batch_size'],8)
        self.assertEqual(config['image_workers'],mc.CONFIG_OVERRIDES['image_workers'])
        self.assertEqual(json.loads((mc.ROOT/'config.shipped.json').read_text()),shipped)

    def test_prefetch_needs_no_gpu_and_runs_in_order(self):
        calls=[];saved={k:getattr(mc,k) for k in ('check_drive','install_packages','install_deps','restore_base','prepare_images','ensure_mae')}
        try:
            mc.check_drive=lambda:calls.append('drive') or {'files':{}}
            mc.install_packages=lambda:calls.append('packages')
            def gpu():raise AssertionError('prefetch must not require a GPU')
            mc.install_deps=gpu
            mc.restore_base=lambda sums:calls.append('base')
            mc.prepare_images=lambda:calls.append('images')
            mc.ensure_mae=lambda:calls.append('mae') or 'sha'
            mc.IMAGES=mc.DRIVE/'images';mc.IMAGES.mkdir(parents=True,exist_ok=True)
            write(mc.ROOT/'train.py',b'')
            mc.prefetch()
        finally:
            for k,v in saved.items():setattr(mc,k,v)
        self.assertEqual(calls,['drive','packages','base','images','mae'])

    def test_pack_images_records_pack_sizes(self):
        local=mc.ROOT/'local_images';mc.IMAGES=mc.DRIVE/'images';mc.IMAGES.mkdir(parents=True,exist_ok=True)
        write(local/'coco2017/00/a.jpg',b'a'*100);write(local/'openimages/00/b.jpg',b'b'*100)
        write(local/'download_state.sqlite',b's');mc.write_json(local/'manifest.json',{'complete':True})
        mc.pack_images(local)
        packed=mc.read_json(mc.IMAGES/'PACKED.json')
        for name in ('coco2017.tar','openimages.tar','local_images_meta.tar'):
            self.assertEqual(packed['packs'][name]['bytes'],(mc.IMAGES/name).stat().st_size)

if __name__=='__main__':unittest.main(verbosity=2)
