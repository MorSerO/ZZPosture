"""Check the handbook's real CLI commands without executing training."""
import argparse,importlib.util,json,math,re,shlex,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';sys.path.insert(0,str(TRAIN/'code'))
from pose69train.cli import parser

def main():
    options=argparse.ArgumentParser();options.add_argument('--report',type=Path);output=options.parse_args().report
    manual=BASE/'完整训练操作手册.md';body=manual.read_text(encoding='utf-8')
    assert manual.read_bytes()==(TRAIN/'docs/FULL_TRAINING_MANUAL.md').read_bytes()
    spec=importlib.util.spec_from_file_location('full_checker',TRAIN/'cloud/full_training_check.py');checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
    config=json.loads((TRAIN/'full_training_config.json').read_text());checker.check_config(config)
    blocks=re.findall(r'```bash\n(.*?)```',body,re.S);lines=[];count=0;stages=set();par=parser()
    for block in blocks:
        joined=block.replace('\\\n',' ')
        lines.append(block)
        for raw in joined.splitlines():
            if 'run_stage.sh ' not in raw and ' train.py ' not in raw:continue
            tokens=shlex.split(raw,comments=True)
            for marker in ('>','2>&1','&','&&'):
                if marker in tokens:tokens=tokens[:tokens.index(marker)]
            if 'run_stage.sh' in tokens:
                i=tokens.index('run_stage.sh');variant,stage=tokens[i+1:i+3];args=[stage,'--model',variant,*tokens[i+3:]]
            elif 'train.py' in tokens and any(t.endswith('/python') or t=='python' for t in tokens[:tokens.index('train.py')]):args=tokens[tokens.index('train.py')+1:]
            else:continue
            parsed=vars(par.parse_args(args));count+=1
            if parsed['command'] in checker.EPOCHS:
                assert parsed.get('epochs')==checker.EPOCHS[parsed['command']]
                assert not parsed.get('tiny') and not parsed.get('max_samples') and not parsed.get('max_updates')
                assert parsed.get('device','cuda')=='cuda'
                stages.add((parsed['model'],parsed['command']))
    assert stages=={(m,s) for m in ('flash','max') for s in checker.EPOCHS}
    shell=BASE/'.cache/full_manual_checks';shell.mkdir(parents=True,exist_ok=True)
    (shell/'manual_commands.sh').write_bytes(('\n'.join(lines)+'\n').encode())
    plan=json.loads((TRAIN/'schemas/teacher_plan.json').read_text());ids={p[k] for p in plan['points'] for k in ('primary_teacher','review_teacher') if p.get(k)}
    source=(TRAIN/'label_full_teachers.sh').read_text();list_line=next(line for line in source.splitlines() if line.startswith('for teacher in '))
    selected=set(list_line.removeprefix('for teacher in ').removesuffix('; do').split())
    assert selected==ids and len(ids)==5 and '--probe' not in source
    steps={s:math.ceil(n/b)*checker.EPOCHS[s] for s,n,b in [('pretrain',331506,64),('warmup',158701,64),('distill',331506,64),('finetune',158701,64),('quality',5974,128)]}
    assert all(f'{n:,}' in body for n in steps.values())
    report={'date':'2026-11-18','state':'passed','manual_bytes':manual.stat().st_size,'manual_lines':len(body.splitlines()),
       'cli_command_examples_checked':count,'bash_code_blocks':len(blocks),'complete_model_stage_pairs':len(stages),'expected_steps':steps,
       'teacher_plan_count':len(ids),'unlimited_epoch_validation':config['validation_samples'] is None,'formal_training_executed':False}
    path=output or BASE/'验收记录/training_handoff_2026-11-18_001/manual_checks.json';path.write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
