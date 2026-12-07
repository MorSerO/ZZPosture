"""Parse published commands against the real CLI parsers without executing jobs."""
import argparse,ast,hashlib,json,re,shlex
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';LOCAL=BASE.parent/'本地教师标注';AUDIT=BASE/'验收记录/teacher_command_cards_001'
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def parser_from(path,variable='parser'):
    tree=ast.parse(path.read_text(encoding='utf-8'));function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main');prefix=[]
    env={'argparse':argparse,'ROOT':TRAIN,'read':read,'EPOCHS':{'pretrain':50,'warmup':5,'distill':30,'finetune':20,'quality':30},
        'active_teachers':lambda:{p[k] for p in read(TRAIN/'schemas/teacher_plan.json')['points'] for k in ('primary_teacher','review_teacher') if p.get(k)}}
    for node in function.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='args' for t in node.targets):break
        prefix.append(node)
    exec(compile(ast.Module(body=prefix,type_ignores=[]),str(path),'exec'),env)
    return env[variable]
def main():
    guide=BASE/'本地与云端教师标注协作指南.md';body=guide.read_text(encoding='utf-8');records=read(AUDIT/'command_cards.json')['teachers']
    active={p[k] for p in read(TRAIN/'schemas/teacher_plan.json')['points'] for k in ('primary_teacher','review_teacher') if p.get(k)}
    assert {r['teacher'] for r in records}==active and len(records)==5
    parsers={'teacher_coop.py':parser_from(TRAIN/'teacher_coop.py'),'cloud/download_teacher.py':parser_from(TRAIN/'cloud/download_teacher.py'),
        'cloud/full_training_check.py':parser_from(TRAIN/'cloud/full_training_check.py','p')}
    parsed_commands=0;bash_blocks=re.findall(r'^```bash\n(.*?)^```',body,re.M|re.S)
    for block in bash_blocks:
        for line in block.splitlines():
            for marker,parser in parsers.items():
                if marker+' ' not in line:continue
                args=shlex.split(line.split(marker+' ',1)[1])
                for i,token in enumerate(args):
                    if token in ('>','>>','2>&1','&'):args=args[:i];break
                values=vars(parser.parse_args(args));parsed_commands+=1
                if 'teacher' in values and values['teacher'] is not None:assert values['teacher'] in active
    ps_commands=0;local_starts=0
    for index,record in enumerate(records,1):
        teacher=record['teacher'];assert f'### 9.{index} {teacher}' in body
        assert f'](#9{index}-{teacher})' in body
        if teacher=='sapiens2-5b':assert record['local_start'] is None
        else:assert record['local_start'] is not None;local_starts+=1
        assert 'nohup bash -c' in record['cloud_start'] and 'set -e' in record['cloud_start']
        assert f'touch launch_{teacher}.log' in record['cloud_start'] and f'>> launch_{teacher}.log' in record['cloud_start']
        assert '--probe' not in record['cloud_start'] and '--max-samples' not in record['cloud_start']
        for key in ['local_start','local_export','local_import']:
            command=record[key]
            if command is None:continue
            tokens=shlex.split(command);assert tokens[0]=='powershell.exe' and tokens[tokens.index('-ExecutionPolicy')+1]=='Bypass'
            script=Path(tokens[tokens.index('-File')+1]);assert script==LOCAL/'local_teacher.ps1' and script.is_file()
            action=tokens[tokens.index('-Action')+1];assert action in ('run','export','import')
            if action in ('run','export'):assert tokens[tokens.index('-Teacher')+1]==teacher
            else:assert Path(tokens[tokens.index('-InputFile')+1])==LOCAL/'work/exchange/incoming'/(teacher+'.pose69.sqlite')
            assert command in body;ps_commands+=1
        for key in ['cloud_start','cloud_export','cloud_import']:assert record[key] in body
        assert f'{teacher}.pose69.sqlite.json' in body
    assert local_starts==4
    mirrors=[TRAIN/'docs/TEACHER_COLLABORATION.md',LOCAL/'本地与云端教师标注协作指南.md',LOCAL/'docs/TEACHER_COLLABORATION.md']
    for path in mirrors:assert path.read_bytes()==guide.read_bytes()
    script=AUDIT/'all_bash_commands.sh';script.write_text('\n'.join(bash_blocks)+'\n',encoding='utf-8',newline='\n')
    result={'date':'2026-11-15','state':'passed','teacher_cards':5,'local_start_cards':4,'cloud_start_cards':5,
        'powershell_teacher_commands_checked':ps_commands,'real_cli_commands_parsed':parsed_commands,'bash_code_blocks':len(bash_blocks),
        'guide_lines':len(body.splitlines()),'guide_bytes':guide.stat().st_size,'guide_sha256':hashlib.sha256(guide.read_bytes()).hexdigest(),
        'all_four_guide_copies_identical':True,'sapiens2_5b_local_start_omitted':True,'training_download_or_import_commands_executed':False}
    (AUDIT/'command_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
