"""Select one teacher, pause/resume, and exchange verified annotation records."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import read,configuration,clean
from pose69train import cooperation

def main(argv=None):
    teachers={p[k] for p in read(ROOT/'schemas/teacher_plan.json')['points'] for k in ('primary_teacher','review_teacher')}
    parser=argparse.ArgumentParser();parser.add_argument('--config',default=str(ROOT/'config.json'));sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('list');sub.add_parser('status')
    run=sub.add_parser('run');run.add_argument('--teacher',choices=sorted(teachers),required=True);run.add_argument('--probe',type=int)
    stop=sub.add_parser('pause');stop.add_argument('--wait-seconds',type=int,default=60)
    out=sub.add_parser('export');out.add_argument('--teacher',choices=sorted(teachers),required=True);out.add_argument('--producer',default='worker-a')
    load=sub.add_parser('import');load.add_argument('--input',required=True)
    args=parser.parse_args(argv);config=configuration(args.config)
    if args.command=='list':
        assets=read(ROOT/'schemas/teacher_assets.json')['teachers'];points=read(ROOT/'schemas/teacher_plan.json')['points']
        for teacher in sorted(teachers):
            print(json.dumps({'teacher':teacher,'backend':assets[teacher]['backend'],'input_hw':assets[teacher]['input_hw'],
                'primary_points':sum(p['primary_teacher']==teacher for p in points),'review_points':sum(p['review_teacher']==teacher for p in points)},ensure_ascii=False))
        return 0
    if args.command=='run':
        if config.get('annotation_worker_profile')=='local' and args.teacher=='sapiens2-5b':raise ValueError('This local profile reserves Sapiens2-5B for the cloud worker')
        locations=read(Path(config['workspace'])/'teacher_locations.json')
        if args.teacher not in locations:raise ValueError('Configure/download this exact teacher before running: '+args.teacher)
        from pose69train.cli import launch
        config.update(teacher_commit_every=1,teacher_sqlite_synchronous='FULL')
        return launch(config,{'command':'label','teacher':args.teacher,'teacher_device':'cuda','label_mode':'reviewed','probe':args.probe})
    if args.command=='pause':return cooperation.pause(config,args.wait_seconds)
    if args.command=='status':cooperation.status(config);return 0
    if args.command=='export':cooperation.export_labels(config,args.teacher,args.producer);return 0
    if args.command=='import':cooperation.import_labels(config,args.input);return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:raise SystemExit(130)
    except Exception as error:print('COOPERATION ERROR:',type(error).__name__,clean(error),file=sys.stderr);raise SystemExit(1)
