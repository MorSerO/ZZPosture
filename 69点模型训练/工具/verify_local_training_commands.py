"""Exercise the Bash launch chain without running a full epoch."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
LOCAL = BASE.parent / '本地训练'
AUDIT = BASE / '验收记录/local_batch_2026-11-19_001'

TRAIN_STUB = '''
import json,sys
from pathlib import Path
args=sys.argv[1:]; stage=args[0]; root=Path('work/artifacts/flash')
with Path('calls.jsonl').open('a') as log:log.write(json.dumps(['train',*args])+'\\n')
if Path('simulate_failure').exists():raise SystemExit(17)
if stage in {'pretrain','warmup','distill','finetune','quality'}:
    parent=root/'stages'/stage;parent.mkdir(parents=True,exist_ok=True)
    (parent/'best.json').write_text(json.dumps({'training_complete':True}))
    (parent/'best.safetensors').touch()
    last=root/'resume';last.mkdir(parents=True,exist_ok=True)
    run_id='2026-11-19_flash_'+stage+'_001'
    run=Path('work/runs/flash')/run_id;run.mkdir(parents=True,exist_ok=True)
    batch=int(args[args.index('--batch-size')+1]) if '--batch-size' in args else 128
    accum=int(args[args.index('--grad-accum')+1]) if '--grad-accum' in args else 1
    (run/'run.json').write_text(json.dumps({'params':{'batch_size':batch,'grad_accum':accum}}))
    (last/'last.json').write_text(json.dumps({'stage':stage,'run':run_id}));(last/'last.pt').touch()
'''

CHECK_STUB = '''
import json,sys
from pathlib import Path
with Path('calls.jsonl').open('a') as log:log.write(json.dumps(['check',*sys.argv[1:]])+'\\n')
'''


def main():
    assert sys.platform == 'linux'
    parent = BASE / '.cache'
    with tempfile.TemporaryDirectory(dir=parent, prefix='local_commands_') as name:
        folder = Path(name).resolve()
        assert folder.is_relative_to(parent.resolve())
        root = folder / '本地训练'
        root.mkdir()
        teacher = folder / '本地教师标注'
        python = teacher / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\nexec ' + shlex.quote(sys.executable) + ' "$@"\n', encoding='utf-8')
        python.chmod(0o755)
        (teacher / 'config.json').write_text('{}', encoding='utf-8')
        shutil.copyfile(LOCAL / 'run_local.sh', root / 'run_local.sh')
        package = root / 'code/pose69train'; package.mkdir(parents=True)
        shutil.copyfile(LOCAL / 'code/pose69train/batching.py', package / 'batching.py')
        (root / 'config.json').write_text('{"models":{"flash":{"batch_size":8}}}', encoding='utf-8')
        (root / 'work/data').mkdir(parents=True)
        (root / 'work/data/index.sqlite').touch()
        (root / 'train.py').write_text(TRAIN_STUB, encoding='utf-8')
        (root / 'cloud').mkdir()
        (root / 'cloud/full_training_check.py').write_text(CHECK_STUB, encoding='utf-8')

        def call(*args, expected=0):
            result = subprocess.run(['bash', 'run_local.sh', *args], cwd=root,
                                    capture_output=True, text=True, encoding='utf-8', timeout=20)
            assert result.returncode == expected, (args, result.stdout, result.stderr)
            return result.stderr

        def calls():
            path = root / 'calls.jsonl'
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

        assert '完成前一阶段 pretrain' in call('warmup', expected=1)
        assert not any(row[0] == 'train' for row in calls())
        (root / 'simulate_failure').touch()
        before = len(calls())
        call('pretrain', expected=17)
        pretrain = ['train','pretrain','--model','flash','--epochs','50']
        batch8 = ['--batch-size','8','--grad-accum','8']
        batch32 = ['--batch-size','32','--grad-accum','2']
        assert calls()[before:] == [['check', 'config'], pretrain+batch8]
        (root / 'simulate_failure').unlink()
        assert '可选 1' in call('pretrain','--batch-size','3',expected=2)
        call('pretrain')
        assert '已有同阶段断点' in call('pretrain', expected=1)
        call('resume','pretrain')
        assert pretrain+batch8+['--resume'] in calls()
        call('resume','pretrain','--batch-size','32')
        assert calls()[-2] == pretrain+batch32+['--resume']
        call('resume','pretrain')
        assert calls()[-2] == pretrain+batch32+['--resume']
        for stage, epochs, previous in [('warmup','5','pretrain'),('distill','30','warmup'),
                                         ('finetune','20','distill'),('quality','30','finetune')]:
            batch = [] if stage == 'quality' else ['--batch-size','16','--grad-accum','4']
            call(stage, *batch[:2])
            assert ['train',stage,'--model','flash','--epochs',epochs,*batch,'--init',previous] in calls()
            assert calls()[-1] == ['check','stage','--model','flash','--stage',stage]
        assert '特征批次' in call('resume','quality','--batch-size','32',expected=2)
        assert ['check','teachers'] in calls()
        for operation in ('calibrate','evaluate','export'):
            call(operation)
            assert any(row[:6]==['train',operation,'--model','flash','--init','quality'] for row in calls())
        result = {'date':'2026-11-19','state':'passed','flash_stages':5,'calibrate_test_export':3,
                  'failed_training_does_not_start_validation':True,'guards_reject_restarting_saved_stage':True,
                  'first_stage_dependency_checked':True,'resume_flags_verified':True,'scope':'isolated Bash argument fixture'}
        result.update(batch_flags_verified=True, no_flag_retains_saved_batch=True, invalid_batch_rejected=True)
        (AUDIT/'local_commands.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
