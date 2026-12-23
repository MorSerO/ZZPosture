"""Controlled A-F shoulder/hip study. No Flash inference, only public COCO image crops."""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
from PIL import Image

from ablate import HARNESS, LINES, SEED, decisions, label, samples, score, widths
from posture_harness import config, consent

TASK = """只判断图中目标人物的肩线、髋线。以画面坐标为准，右端低为 1，左端低为 -1。
倾角绝对值小于 1.5 度记 0。无法可靠判断用 null。仅返回 JSON 对象，键为 shoulders 和 hips。
不得推断健康状况。只用这一次提供的证据。"""
KEYS = list(LINES)


def cases(project, count):
    rows, sources = samples(project)
    folder = project / '133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001'
    info = json.loads((folder / 'annotations.json').read_text(encoding='utf-8'))
    files = {row['id']: row['file_name'] for row in info['images']}
    boxes = {row['id']: row['bbox'] for row in info['annotations']}
    with np.load(project/'Flash训练/work/reports/flash_test133_predictions.npz', allow_pickle=False) as data:
        points = dict(zip(data['people'], data['flash_flip'], strict=True))
    radii = {k: widths([r for r in rows if r['item']==k]) for k in KEYS}
    by_id = {}
    for r in rows:
        if not r['calibration']:
            by_id.setdefault(r['person'], {})[r['item']] = r
    ids = sorted(k for k,v in by_id.items() if len(v)==2)
    seen = set()
    for sample in np.random.default_rng(SEED).permutation(ids):
        aid=int(sample)
        pair=by_id[aid]
        image=pair['hips']['image']
        if image in seen:
            continue
        x,y,w,h=boxes[aid]
        file = folder/'images'/files[image]
        if file.resolve().parent != (folder/'images').resolve():
            raise ValueError('Expected one selected public image')
        with Image.open(file) as src:
            left,top=max(0,round(x-.1*w)),max(0,round(y-.1*h))
            crop=src.convert('RGB').crop((left,top,min(src.width,round(x+1.1*w)),min(src.height,round(y+1.1*h))))
        buf=io.BytesIO()
        crop.save(buf,format='JPEG',quality=94)
        coords={k:(points[aid][list(LINES[k])] - [left,top]).round(2).tolist() for k in KEYS}
        angles={k:round(pair[k]['predicted'],2) for k in KEYS}
        truth={k:label(pair[k]['truth'],1.5) for k in KEYS}
        approved={k:decisions(k,angles[k],radii[k])['new'] for k in KEYS}
        seen.add(image)
        yield aid, buf.getvalue(), [coords,angles,radii], truth, approved, sources
        if len(seen)==count:
            return


def ask(client, model, photo, evidence, previous=None):
    texts=['图块中的两端像素坐标（x 向右、y 向下）','程序测得的有向角度','按部位估计的固定误差半宽（度）']
    prompt=TASK+'\n'+'\n'.join(f'{name} {json.dumps(item)}' for name,item in zip(texts,evidence))
    if previous is not None:
        prompt+='\n'+previous
    uri='data:image/jpeg;base64,'+base64.b64encode(photo).decode('ascii')
    start=time.monotonic()
    response=client.chat.completions.create(model=model, temperature=0, max_tokens=256,
        extra_body={'thinking': {'type':'disabled'}}, response_format={'type':'json_object'},
        messages=[{'role':'user','content':[{'type':'text','text':prompt},{'type':'image_url','image_url':{'url':uri}}]}])
    raw=response.choices[0].message.content or ''
    try:
        parsed=json.loads(raw.strip().removeprefix('```json').removesuffix('```'))
        if not isinstance(parsed,dict) or set(parsed)!=set(KEYS) or any(
                v is not None and (type(v) is not int or v not in (-1,0,1)) for v in parsed.values()):
            parsed=None
    except ValueError:
        parsed=None
    return {'answer':parsed,'finish':response.choices[0].finish_reason,'seconds':round(time.monotonic()-start,3),
            'tokens':response.usage.total_tokens if response.usage else None}


def audit(answer, allowed):
    return {k:answer[k] if answer and answer[k]==v else None for k,v in allowed.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=HARNESS.parent)
    parser.add_argument('--count',type=int,default=10,choices=range(1,201))
    parser.add_argument('--skip', type=int, default=0, choices=range(0,201))
    parser.add_argument('--out',type=Path,default=HARNESS/'work/visual')
    parser.add_argument('--send-public-crops',action='store_true')
    args=parser.parse_args()
    cfg=config.load()['llm']
    model=cfg['model']
    if args.send_public_crops:
        consent.require()
        if cfg['provider']!='openai_compatible' or cfg['base_url'].rstrip('/') not in ('https://api.deepseek.com','https://api.deepseek.com/v1'):
            raise SystemExit('Expected configured DeepSeek endpoint')
        if not os.environ.get(cfg['api_key_env']):
            raise SystemExit('Missing configured API key')
        import openai
        client=openai.OpenAI(api_key=os.environ[cfg['api_key_env']],base_url=cfg['base_url'],max_retries=0,timeout=90)
    args.out.mkdir(parents=True,exist_ok=True)
    def process(case):
        aid,photo,evidence,truth,allowed,sources = case
        identity={'id':aid,'image_sha256':hashlib.sha256(photo).hexdigest(),'sources':sources,
                  'prompt':TASK,'model':model,'evidence':evidence,'allowed':allowed,'truth':truth,
                  'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        record=args.out/f'{aid}.json'
        state={'case':identity,'arms':{}}
        if record.exists():
            state=json.loads(record.read_text(encoding='utf8'))
            if state['case']!=identity:
                raise SystemExit('Configuration differs. Use a new output folder.')
        if not args.send_public_crops:
            return identity
        arms=state['arms']
        def save():
            tmp=record.with_suffix('.tmp')
            tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf8')
            tmp.replace(record)
        for i,arm in enumerate('ABCD'):
            if arm not in arms:
                arms[arm]=ask(client,model,photo,evidence[:i])
                save()
        initial=arms['D']['answer']
        arms['E']={'answer':audit(initial,allowed)}
        if 'F' not in arms:
            wrong=[k for k in KEYS if not initial or initial[k] is not None and initial[k]!=allowed[k]]
            if wrong:
                retry=ask(client,model,photo,evidence,'上次输出格式或以下项目与证据不符，请复核。证据不足填 null。'+','.join(wrong))
                arms['F']={'answer':audit(retry['answer'],allowed),'retry':retry}
            else:
                arms['F']={'answer':arms['E']['answer']}
            save()
        print(f'Completed {aid}', flush=True)
        return state

    selected=list(cases(args.project,args.skip + args.count))[args.skip:]
    if len(selected) != args.count:
        raise SystemExit('Insufficient distinct images for the requested split')
    if args.send_public_crops and selected:
        # Confirm a valid response before sending any remaining cases.
        first=process(selected[0])
        results=[first]
        if all(first['arms'][arm]['answer'] is None for arm in 'ABCD'):
            raise SystemExit('Pilot produced no valid JSON responses; check the model before continuing')
        with ThreadPoolExecutor(max_workers=3) as pool:
            results.extend(pool.map(process,selected[1:]))
    else:
        results=[process(case) for case in selected]
    if not results:
        raise SystemExit('No eligible public images')
    if not args.send_public_crops:
        (args.out/'public_cases.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print('Offline sample check:',len(results),'images, 0 API requests')
        return
    y=np.asarray([r['case']['truth'][k] for r in results for k in KEYS])
    summary={}
    for arm in 'ABCDEF':
        guesses=[(r['arms'][arm]['answer'] or {}).get(k) for r in results for k in KEYS]
        summary[arm]=score(y,np.array(guesses,float))
    summary['cases']=len(results)
    summary['totals']={}
    for arm in 'ABCDF':
        calls=[r['arms'][arm] for r in results]
        if arm=='F':
            calls=[r['retry'] for r in calls if 'retry' in r]
        summary['totals'][arm] = {'seconds':round(sum(row['seconds'] for row in calls),2),
                                  'tokens':sum(row['tokens'] or 0 for row in calls),
                                  'calls':len(calls),'invalid':sum(row['answer'] is None for row in calls)}
    text=json.dumps(summary,indent=2)
    (args.out/'summary.json').write_text(text,encoding='utf8')
    print(text)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        # Do not print provider response bodies, headers or credentials.
        print('Experiment stopped:',type(error).__name__,getattr(error,'status_code',''))
        raise SystemExit(1) from None
