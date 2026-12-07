"""Expand runnable command cards in the collaboration guide; no jobs are executed."""
import json,shutil
from pathlib import Path,PureWindowsPath
BASE=Path(__file__).resolve().parents[1];TRAIN=BASE/'训练程序';LOCAL=BASE.parent/'本地教师标注'
GUIDE=BASE/'本地与云端教师标注协作指南.md';MARKER='## 9. 各教师本地与云端完整命令'
TEACHERS=[('dwpose-l-384','DWPose-L384'),('rtmw-l-384','RTMW-L384'),('vitpose-plus-h-133','ViTPose++-H133'),
    ('metrabs-xl-384','MeTRAbs-XL384'),('sapiens2-5b','Sapiens2-5B')]
PS_SCRIPT=r'D:\Personal Documents\2026个人项目\本地教师标注\local_teacher.ps1'
def ps(*args):return "powershell.exe -NoProfile -ExecutionPolicy Bypass -File '"+PS_SCRIPT+"' "+' '.join(args)
def block(language,body):return '```'+language+'\n'+body.rstrip()+'\n```\n'
def cloud(*commands):return 'if cd ~/pose69-training; then\n'+'\n'.join('  '+line for command in commands for line in command.splitlines())+'\nfi'
def main():
    plan=json.loads((TRAIN/'schemas/teacher_plan.json').read_text())['points'];active={p[k] for p in plan for k in ('primary_teacher','review_teacher') if p[k]}
    assert active=={t for t,_ in TEACHERS}
    body=GUIDE.read_text(encoding='utf-8').split(MARKER,1)[0].rstrip()+'\n\n'
    text=[MARKER,'','以下各块已固定教师ID和文件名。选择要做的那个教师即可，不要把5个启动块同时执行。正式启动均不带probe或样本上限；再次执行相同启动块就是续跑，会复用已保存标签。DWPose已完成则无需再启动，直接保留或导出。',
        '', '本地代码块使用完整脚本路径并给当前子进程设置执行策略，无需预先切目录或激活环境。云端启动块以`~/pose69-training`为原项目目录；如果实际路径不同，应先按第5.1节定位并修改该块的第一行。',
        '', '云端一组命令会把“准备当前教师权重→标注”全部放到后台，写同一份追加日志。出现后台PID只表示任务已启动，具体进展看日志。末尾tail按Ctrl+C只退出查看器，不停止后台教师。服务器关机后，需要再次执行相同代码块。',
        '', '日志里的任务退出提示出现后，tail仍可能停留等待新日志，这是查看器的正常行为。按Ctrl+C退出查看，再执行该教师的完整性检查；确认通过后再导出或切换任务。',
        '', '导出和导入代码块在该侧任务结束或暂停确认后使用。传输时必须将`.pose69.sqlite`和同名`.pose69.sqlite.json`两个文件一起放到接收端`work/exchange/incoming/`，然后执行接收端导入命令。',
        '', '| 模型 | 直接跳转 |','| --- | --- |']
    for i,(teacher,label) in enumerate(TEACHERS,1):text.append(f'| {label} | [{teacher}](#9{i}-{teacher}) |')
    text.extend(['','### 9.0 通用暂停与查看','','本地暂停（任意PowerShell窗口，等待TEACHER PAUSE CONFIRMED）：','',block('powershell',ps('-Action','pause')),
        '本地查看进度和实时日志（日志查看用Ctrl+C退出）：','',block('powershell',ps('-Action','status')+'\n'+ps('-Action','logs')),
        '云端暂停并查看已保存记录：','',block('bash',cloud('.venv/bin/python -B teacher_coop.py pause','.venv/bin/python -B teacher_coop.py status')),
        '暂停针对已进入标注的任务；若日志仍在下载权重，等待下载结束进入标注后再使用暂停命令。导入/导出前以实际暂停确认和工作锁释放为准。',
        '', '云端首次接收标签包前建立目录：','',block('bash',cloud('mkdir -p work/exchange/incoming')),
        '任一教师完成后，可复制其小节中的完整性检查。若提示尚未完成或teacher_complete:false，继续同一教师；若提示模型/数据身份或文件校验不一致，保留输出并核对，不覆盖旧数据。',''])
    records=[]
    for i,(teacher,label) in enumerate(TEACHERS,1):
        text.extend([f'### 9.{i} {teacher}','',f'模型：{label}。',''])
        local_start=ps('-Action','run','-Teacher',teacher) if teacher!='sapiens2-5b' else None
        if local_start:text.extend(['本地启动 / 暂停后续跑：','',block('powershell',local_start)])
        else:text.extend(['本机不启动5B。它由云端标注，本机使用本节下方的导入命令接收标签；不提供会触发本机加载5B的启动命令。',''])
        cloud_start='\n'.join(['if cd ~/pose69-training; then',f'  touch launch_{teacher}.log',"  nohup bash -c '",'set -e',
            f'.venv/bin/python -u -B cloud/download_teacher.py --teacher {teacher} --hf-endpoint https://hf-mirror.com',
            f'.venv/bin/python -u -B teacher_coop.py run --teacher {teacher}',f"' >> launch_{teacher}.log 2>&1 &",f'  tail -n 40 -f launch_{teacher}.log','fi'])
        text.extend(['云端准备权重并后台启动 / 关机后续跑：','',block('bash',cloud_start)])
        local_export=ps('-Action','export','-Teacher',teacher)
        cloud_export=cloud(f'.venv/bin/python -B teacher_coop.py export --teacher {teacher} --producer worker-b')
        # PureWindowsPath handles the absolute Windows script path on any build host.
        local_import=ps('-Action','import','-InputFile',"'"+str(PureWindowsPath(PS_SCRIPT).parent/'work'/'exchange'/'incoming'/(teacher+'.pose69.sqlite'))+"'")
        cloud_import=cloud(f'.venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/{teacher}.pose69.sqlite')
        text.extend(['标签文件（导出端outgoing → 接收端incoming，两个一起传）：','',f'- `{teacher}.pose69.sqlite`',f'- `{teacher}.pose69.sqlite.json`','',
            '本地导出（也可将已导入的云端标签再次转交）：','',block('powershell',local_export),
            '云端导出：','',block('bash',cloud_export),
            '本地导入（先把两个文件下载到本地incoming）：','',block('powershell',local_import),
            '云端导入（先把两个文件上传到云端incoming）：','',block('bash',cloud_import),
            '云端检查该教师是否完整（退出当前任务后执行）：','',block('bash',cloud(f'.venv/bin/python -B cloud/full_training_check.py teacher --teacher {teacher}'))])
        records.append({'teacher':teacher,'local_start':local_start,'cloud_start':cloud_start,'local_export':local_export,'cloud_export':cloud_export,'local_import':local_import,'cloud_import':cloud_import})
    text.extend(['','5个教师结果合并后，云端检查完整教师库：','',block('bash',cloud('.venv/bin/python -B cloud/full_training_check.py teachers')),
        '本地查看各教师已保存记录（5B导入后也会显示）：','',block('powershell',ps('-Action','status'))])
    result=body+'\n'.join(text).rstrip()+'\n';GUIDE.write_text(result,encoding='utf-8',newline='\n')
    mirrors=[TRAIN/'docs/TEACHER_COLLABORATION.md',LOCAL/'本地与云端教师标注协作指南.md',LOCAL/'docs/TEACHER_COLLABORATION.md']
    for target in mirrors:shutil.copyfile(GUIDE,target)
    (BASE/'验收记录/teacher_command_cards_001/command_cards.json').write_text(json.dumps({'date':'2026-11-15','teachers':records},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'date':'2026-11-15','teacher_cards':len(records),'local_start_commands':sum(r['local_start'] is not None for r in records),'cloud_start_commands':len(records),'guide_lines':len(result.splitlines()),'guide_bytes':GUIDE.stat().st_size},ensure_ascii=False))
if __name__=='__main__':main()
